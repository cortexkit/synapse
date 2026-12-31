//! Reads tensors out of a GGUF file: 32-bit numbers and the 8-bit format Q8_0.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

/// Q8_0 keeps 32 numbers as one 16-bit factor and 32 small integers.
const BLOCK: usize = 32;
const BLOCK_BYTES: usize = 2 + BLOCK;

const TYPE_F32: u32 = 0;
const TYPE_Q8_0: u32 = 8;

#[derive(Debug)]
pub(crate) struct Gguf {
    map: memmap2::Mmap,
    numbers: HashMap<String, f64>,
    tensors: HashMap<String, Tensor>,
}

/// Where a tensor lies. `width` is the length of its rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tensor {
    kind: u32,
    start: usize,
    pub(crate) width: usize,
    pub(crate) rows: usize,
}

impl Tensor {
    fn row_bytes(self) -> usize {
        match self.kind {
            TYPE_F32 => self.width * 4,
            _ => self.width / BLOCK * BLOCK_BYTES,
        }
    }
}

impl Gguf {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the bytes must not change while they are mapped. The model cache
        // renames finished files into place, never writes into them, and unloads a
        // model before it deletes its files.
        let map = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("map {}", path.display()))?;
        let (numbers, tensors) =
            read_header(&map).with_context(|| format!("read {}", path.display()))?;
        Ok(Self {
            map,
            numbers,
            tensors,
        })
    }

    /// A number of the model's description, such as its count of layers.
    pub(crate) fn number(&self, key: &str) -> Result<f64> {
        self.numbers
            .get(key)
            .copied()
            .with_context(|| format!("the model file has no {key}"))
    }

    pub(crate) fn tensor(&self, name: &str, rows: usize, width: usize) -> Result<Tensor> {
        let tensor = *self
            .tensors
            .get(name)
            .with_context(|| format!("the model file has no tensor {name}"))?;
        ensure!(
            (tensor.rows, tensor.width) == (rows, width),
            "tensor {name} has {} rows of {}, expected {rows} of {width}",
            tensor.rows,
            tensor.width
        );
        Ok(tensor)
    }

    pub(crate) fn read_row(&self, tensor: Tensor, row: usize, out: &mut [f32]) {
        assert!(row < tensor.rows && out.len() == tensor.width);
        let start = tensor.start + row * tensor.row_bytes();
        let bytes = &self.map[start..start + tensor.row_bytes()];
        if tensor.kind == TYPE_F32 {
            for (value, bytes) in out.iter_mut().zip(bytes.as_chunks().0) {
                *value = f32::from_le_bytes(*bytes);
            }
            return;
        }
        let (blocks, _) = bytes.as_chunks::<BLOCK_BYTES>();
        for (values, block) in out.as_chunks_mut::<BLOCK>().0.iter_mut().zip(blocks) {
            let factor = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            for (value, &byte) in values.iter_mut().zip(&block[2..]) {
                *value = f32::from(byte as i8) * factor;
            }
        }
    }

    pub(crate) fn read(&self, tensor: Tensor) -> Vec<f32> {
        let mut out = vec![0.0; tensor.rows * tensor.width];
        for (row, values) in out.chunks_exact_mut(tensor.width).enumerate() {
            self.read_row(tensor, row, values);
        }
        out
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(count)
            .context("a length is too large")?;
        let taken = self
            .bytes
            .get(self.at..end)
            .context("the file ends in the middle of its header")?;
        self.at = end;
        Ok(taken)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn length(&mut self) -> Result<usize> {
        Ok(usize::try_from(u64::from_le_bytes(
            self.take(8)?.try_into()?,
        ))?)
    }

    fn text(&mut self) -> Result<String> {
        let length = self.length()?;
        Ok(String::from_utf8_lossy(self.take(length)?).into_owned())
    }

    /// Skips one value and returns it if it is a single number.
    fn value(&mut self, kind: u32) -> Result<Option<f64>> {
        Ok(match kind {
            0 | 1 | 7 => Some(f64::from(self.take(1)?[0])),
            2 | 3 => {
                self.take(2)?;
                None
            }
            4 => Some(f64::from(self.u32()?)),
            5 => Some(f64::from(self.u32()? as i32)),
            6 => Some(f64::from(f32::from_bits(self.u32()?))),
            8 => {
                self.text()?;
                None
            }
            9 => {
                let kind = self.u32()?;
                ensure!(kind != 9, "a list of lists");
                for _ in 0..self.length()? {
                    self.value(kind)?;
                }
                None
            }
            10..=12 => {
                self.take(8)?;
                None
            }
            _ => bail!("unknown kind of value {kind}"),
        })
    }
}

type Header = (HashMap<String, f64>, HashMap<String, Tensor>);

fn read_header(bytes: &[u8]) -> Result<Header> {
    let mut reader = Reader { bytes, at: 0 };
    ensure!(reader.take(4)? == b"GGUF", "not a GGUF file");
    let version = reader.u32()?;
    ensure!(version == 3, "GGUF version {version} instead of 3");
    let tensor_count = reader.length()?;
    let value_count = reader.length()?;
    let mut numbers = HashMap::new();
    for _ in 0..value_count {
        let key = reader.text()?;
        let kind = reader.u32()?;
        if let Some(number) = reader.value(kind)? {
            numbers.insert(key, number);
        }
    }
    let mut tensors = HashMap::new();
    for _ in 0..tensor_count {
        let name = reader.text()?;
        let dimensions = reader.u32()?;
        ensure!(
            (1..=2).contains(&dimensions),
            "tensor {name} has {dimensions} dimensions"
        );
        let width = reader.length()?;
        let rows = if dimensions == 2 { reader.length()? } else { 1 };
        let kind = reader.u32()?;
        let start = reader.length()?;
        ensure!(
            kind == TYPE_F32 || (kind == TYPE_Q8_0 && width.is_multiple_of(BLOCK)),
            "tensor {name} has a format that isn't supported ({kind})"
        );
        tensors.insert(
            name,
            Tensor {
                kind,
                start,
                width,
                rows,
            },
        );
    }
    let alignment = numbers.get("general.alignment").map_or(32, |&n| n as usize);
    ensure!(alignment > 0, "an alignment of 0");
    let data = reader.at.next_multiple_of(alignment);
    for (name, tensor) in &mut tensors {
        let end = tensor
            .width
            .checked_mul(4)
            .and_then(|_| tensor.row_bytes().checked_mul(tensor.rows))
            .and_then(|length| {
                tensor.start = tensor.start.checked_add(data)?;
                tensor.start.checked_add(length)
            });
        ensure!(
            end.is_some_and(|end| end <= bytes.len()),
            "the file ends before tensor {name} does"
        );
    }
    Ok((numbers, tensors))
}
