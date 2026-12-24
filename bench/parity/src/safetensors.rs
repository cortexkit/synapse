//! Minimal safetensors reader and the canonical package writer.
//!
//! The writer is deliberately not a general serializer: it produces exactly
//! one byte layout (see `write_package`) so that a converted package's SHA-256
//! is reproducible from the pinned checkpoint alone.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::{perr, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StDType {
    F16,
    Bf16,
    F32,
    I64,
}

impl StDType {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "F32" => Ok(Self::F32),
            "I64" => Ok(Self::I64),
            other => Err(perr!("unsupported safetensors dtype `{other}`")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::I64 => "I64",
        }
    }

    pub fn size(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: StDType,
    pub shape: Vec<u64>,
    pub data_offsets: (usize, usize),
}

impl TensorInfo {
    pub fn elements(&self) -> usize {
        self.shape.iter().product::<u64>() as usize
    }
}

/// A parsed safetensors header: tensors by name, the metadata map, and the
/// order tensor entries appear in the header JSON.
#[derive(Clone, Debug)]
pub struct Header {
    pub tensors: BTreeMap<String, TensorInfo>,
    pub metadata: Option<Map<String, Value>>,
    pub key_order: Vec<String>,
}

/// Parse a raw header JSON (the bytes between the length prefix and the data).
pub fn parse_header_json(bytes: &[u8]) -> Result<Header> {
    // Parse with key order preserved by walking the raw object ourselves, so
    // the writer's lexicographic-order rule can be checked on real files.
    let text = std::str::from_utf8(bytes).map_err(|_| perr!("safetensors header is not UTF-8"))?;
    let value: Value = serde_json::from_str(text.trim_end())
        .map_err(|error| perr!("safetensors header: {error}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| perr!("safetensors header is not an object"))?;
    let mut tensors = BTreeMap::new();
    let mut metadata = None;
    for (name, entry) in object {
        if name == "__metadata__" {
            metadata = Some(
                entry
                    .as_object()
                    .cloned()
                    .ok_or_else(|| perr!("__metadata__ is not an object"))?,
            );
            continue;
        }
        let dtype = StDType::parse(
            entry
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| perr!("tensor `{name}` has no dtype"))?,
        )?;
        let shape = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| perr!("tensor `{name}` has no shape"))?
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .ok_or_else(|| perr!("tensor `{name}` shape is not integral"))
            })
            .collect::<Result<Vec<u64>>>()?;
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| perr!("tensor `{name}` has no data_offsets"))?;
        let [start, end] = offsets.as_slice() else {
            return Err(perr!("tensor `{name}` data_offsets is not a pair"));
        };
        let start = start.as_u64().ok_or_else(|| perr!("bad offset"))? as usize;
        let end = end.as_u64().ok_or_else(|| perr!("bad offset"))? as usize;
        let info = TensorInfo {
            dtype,
            shape,
            data_offsets: (start, end),
        };
        if end - start != info.elements() * dtype.size() {
            return Err(perr!(
                "tensor `{name}` byte length does not match its shape"
            ));
        }
        tensors.insert(name.clone(), info);
    }
    let key_order = header_key_order(text)?;
    Ok(Header {
        tensors,
        metadata,
        key_order,
    })
}

/// Top-level keys of a JSON object in the order they appear in the text.
fn header_key_order(text: &str) -> Result<Vec<String>> {
    let mut stream = serde_json::Deserializer::from_str(text.trim_end()).into_iter::<OrderedKeys>();
    match stream.next() {
        Some(Ok(keys)) => Ok(keys.0),
        _ => Err(perr!("safetensors header key order could not be read")),
    }
}

struct OrderedKeys(Vec<String>);

impl<'de> serde::Deserialize<'de> for OrderedKeys {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = OrderedKeys;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<OrderedKeys, A::Error> {
                let mut keys = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    map.next_value::<serde::de::IgnoredAny>()?;
                    keys.push(key);
                }
                Ok(OrderedKeys(keys))
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

/// Split a whole safetensors file into its raw header bytes and data section.
pub fn split_file(bytes: &[u8]) -> Result<(&[u8], &[u8])> {
    if bytes.len() < 8 {
        return Err(perr!("safetensors file is shorter than its length prefix"));
    }
    let length = u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes")) as usize;
    let header_end = 8usize
        .checked_add(length)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| perr!("safetensors header length runs past the file"))?;
    Ok((&bytes[8..header_end], &bytes[header_end..]))
}

/// Read only the raw header bytes of a safetensors file on disk.
pub fn read_header_bytes(path: &std::path::Path) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut file =
        std::fs::File::open(path).map_err(|error| perr!("open {}: {error}", path.display()))?;
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)
        .map_err(|error| perr!("read {}: {error}", path.display()))?;
    let mut header = vec![0u8; u64::from_le_bytes(prefix) as usize];
    file.read_exact(&mut header)
        .map_err(|error| perr!("read {}: {error}", path.display()))?;
    Ok(header)
}

/// An opened checkpoint: header plus data, with element access widened to f32
/// (exact for f16, bf16 and f32 sources).
pub struct Checkpoint {
    pub header: Header,
    /// The whole file, either read into memory or mapped.
    file: Box<dyn AsRef<[u8]> + Send + Sync>,
    data_start: usize,
}

impl Checkpoint {
    /// Map a checkpoint file read-only. The operating system brings in the
    /// pages as they are read and can drop them again, so a checkpoint of
    /// several gigabytes needs no memory of its own.
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let file =
            std::fs::File::open(path).map_err(|error| perr!("open {}: {error}", path.display()))?;
        // SAFETY: the mapping is read-only, and a checkpoint is not written to
        // or truncated while it is open: the model cache and the Hugging Face
        // cache name files by content and only add, replace or delete them.
        let map = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|error| perr!("map {}: {error}", path.display()))?;
        Self::from_file(Box::new(map))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_file(Box::new(bytes))
    }

    fn from_file(file: Box<dyn AsRef<[u8]> + Send + Sync>) -> Result<Self> {
        let (header_bytes, data) = split_file((*file).as_ref())?;
        let header = parse_header_json(header_bytes)?;
        let data_start = 8 + header_bytes.len();
        for (name, info) in &header.tensors {
            if info.data_offsets.1 > data.len() {
                return Err(perr!("tensor `{name}` runs past the end of the file"));
            }
        }
        Ok(Self {
            header,
            file,
            data_start,
        })
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.header
            .tensors
            .get(name)
            .ok_or_else(|| perr!("checkpoint has no tensor `{name}`"))
    }

    pub fn raw(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let info = self.info(name)?;
        let data = &(*self.file).as_ref()[self.data_start..];
        Ok((info, &data[info.data_offsets.0..info.data_offsets.1]))
    }

    /// Values widened to f32. Every source dtype here widens exactly.
    pub fn values_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (info, raw) = self.raw(name)?;
        let mut values = Vec::with_capacity(info.elements());
        widen(name, info.dtype, raw, &mut values)?;
        Ok(values)
    }
}

/// Replace `values` with the elements of `raw`, a whole number of `dtype`
/// elements of tensor `name`, widened to f32.
pub(crate) fn widen(name: &str, dtype: StDType, raw: &[u8], values: &mut Vec<f32>) -> Result<()> {
    values.clear();
    match dtype {
        StDType::I64 => {
            return Err(perr!(
                "integer tensor `{name}` is not a floating-point weight"
            ))
        }
        StDType::F32 => values.extend(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        ),
        StDType::F16 => values.extend(
            raw.chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()),
        ),
        StDType::Bf16 => values.extend(
            raw.chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()),
        ),
    }
    Ok(())
}

/// One tensor of a package, already encoded.
#[derive(Clone, Debug, PartialEq)]
pub struct PackageTensor {
    pub dtype: StDType,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

/// Name, dtype, shape and byte length of one package tensor, which is all the
/// header needs.
pub(crate) type HeaderEntry<'a> = (&'a str, StDType, &'a [u64], usize);

/// The canonical package bytes, for packages small enough to hold in memory.
/// See `package_header` for the layout; `convert` streams the same layout.
pub fn write_package(profile: &str, tensors: &BTreeMap<String, PackageTensor>) -> Vec<u8> {
    write_package_with(&package_metadata(profile), tensors.iter().collect())
}

pub(crate) fn package_metadata(profile: &str) -> [(&str, &str); 2] {
    [("conversion_rule", "v1"), ("profile", profile)]
}

/// Shared by `write_package` and the mutation tests, which pass a different
/// metadata set or tensor order to prove the verifier and digest catch them.
pub(crate) fn write_package_with(
    metadata: &[(&str, &str)],
    tensors: Vec<(&String, &PackageTensor)>,
) -> Vec<u8> {
    let entries: Vec<HeaderEntry> = tensors
        .iter()
        .map(|(name, t)| (name.as_str(), t.dtype, t.shape.as_slice(), t.bytes.len()))
        .collect();
    let mut out = package_header(metadata, &entries);
    for (_, tensor) in tensors {
        out.extend(&tensor.bytes);
    }
    out
}

/// Everything in a canonical package that precedes the tensor data.
///
/// Layout: the 8-byte little-endian header length; a compact JSON header whose
/// first key is `__metadata__` (exactly `conversion_rule` then `profile`) and
/// whose remaining keys are tensor names in lexicographic byte order, each
/// `{"dtype","shape","data_offsets"}`; the header padded with ASCII spaces to a
/// multiple of 8 bytes. Each tensor's bytes follow, contiguous, in that same
/// order.
pub(crate) fn package_header(metadata: &[(&str, &str)], tensors: &[HeaderEntry]) -> Vec<u8> {
    let mut header = String::from("{\"__metadata__\":{");
    for (index, (key, value)) in metadata.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        header.push_str(&serde_json::to_string(key).expect("string"));
        header.push(':');
        header.push_str(&serde_json::to_string(value).expect("string"));
    }
    header.push('}');
    let mut offset = 0usize;
    for (name, dtype, shape, length) in tensors {
        let end = offset + length;
        let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
        header.push_str(&format!(
            ",{}:{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
            serde_json::to_string(name).expect("string"),
            dtype.as_str(),
            shape.join(","),
        ));
        offset = end;
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header.as_bytes());
    out
}

/// Structural rules every converted package must meet, independent of its
/// values: metadata is exactly `{profile, conversion_rule: "v1"}`, tensor keys
/// appear in lexicographic order, and the data is laid out contiguously in
/// that order with no gaps. Value-level faults (a wrong rounding mode) are
/// caught by comparing the reconverted digest instead.
pub fn verify_package_structure(bytes: &[u8], profile: &str) -> Result<()> {
    let (header_bytes, data) = split_file(bytes)?;
    if header_bytes.len() % 8 != 0 {
        return Err(perr!("package header is not padded to 8 bytes"));
    }
    let header = parse_header_json(header_bytes)?;
    let metadata = header
        .metadata
        .as_ref()
        .ok_or_else(|| perr!("package has no __metadata__"))?;
    let mut expected = Map::new();
    expected.insert("conversion_rule".into(), Value::from("v1"));
    expected.insert("profile".into(), Value::from(profile));
    if metadata != &expected {
        return Err(perr!(
            "package __metadata__ must be exactly {{profile, conversion_rule: v1}}, found {}",
            Value::Object(metadata.clone())
        ));
    }
    let names: Vec<&String> = header
        .key_order
        .iter()
        .filter(|k| *k != "__metadata__")
        .collect();
    let mut sorted = names.clone();
    sorted.sort();
    if names != sorted {
        return Err(perr!("package tensors are not in lexicographic order"));
    }
    let mut offset = 0usize;
    for name in names {
        let info = &header.tensors[name];
        if info.data_offsets.0 != offset {
            return Err(perr!(
                "package tensor `{name}` is not laid out in key order"
            ));
        }
        offset = info.data_offsets.1;
    }
    if offset != data.len() {
        return Err(perr!("package data section has trailing or missing bytes"));
    }
    Ok(())
}
