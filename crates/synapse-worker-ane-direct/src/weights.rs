//! Weights read out of a read-only mapping of the converted package.
//!
//! A layer needs its weights only while its graph is built, and a request needs
//! only a few rows of the token table. Keeping every tensor as f32 for that
//! would hold more memory than the file is long, which a computer with 8 GB does
//! not have. The mapping's pages belong to the file, so the system drops them
//! when it needs the space and reads them again on the next access.

use anyhow::Result;
use half::f16;
use safetensors::Dtype;
use std::borrow::Cow;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// One package file, mapped read-only for as long as this value lives.
#[derive(Debug)]
pub struct PackageFile(memmap2::Mmap);

impl PackageFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the bytes must not change, and the file must not get shorter,
        // while it is mapped. The model cache guarantees both: it creates a file
        // under another name, renames it into place and never writes into it
        // again. A later rename or deletion leaves the mapped contents intact.
        // A file outside the cache, which a `preload` entry names by path, is in
        // its owner's hands: it may be replaced by a rename while it is loaded,
        // but not written into.
        let map = unsafe { memmap2::Mmap::map(&file) }?;
        Ok(Self(map))
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

/// The two formats in which a package stores its weights.
#[derive(Clone, Copy, Debug)]
pub enum Stored {
    F32,
    F16,
}

impl Stored {
    pub fn dtype(self) -> Dtype {
        match self {
            Self::F32 => Dtype::F32,
            Self::F16 => Dtype::F16,
        }
    }

    fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// Widen the stored elements to f32. The values are put together from
    /// bytes, because a tensor can start at any address in the file.
    fn widen(self, bytes: &[u8], values: &mut [f32]) {
        assert_eq!(bytes.len(), values.len() * self.size());
        match self {
            Self::F32 => {
                for (value, bytes) in values.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*bytes);
                }
            }
            Self::F16 => {
                for (value, bytes) in values.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *value = f16::from_bits(u16::from_le_bytes(*bytes)).to_f32();
                }
            }
        }
    }
}

/// One tensor of a loaded model.
#[derive(Clone, Debug)]
pub enum Weight {
    /// Kept in memory, for the few tensors the CPU reads on every request.
    Held(Vec<f32>),
    /// Left in the file, which stays mapped as long as any of its tensors lives.
    Mapped {
        file: Arc<PackageFile>,
        range: Range<usize>,
        stored: Stored,
    },
}

impl Weight {
    /// The tensor whose bytes are `data`, a part of `file`'s bytes.
    pub fn mapped(file: &Arc<PackageFile>, data: &[u8], stored: Stored) -> Self {
        let start = data.as_ptr().addr() - file.bytes().as_ptr().addr();
        Self::Mapped {
            file: Arc::clone(file),
            range: start..start + data.len(),
            stored,
        }
    }

    pub fn elements(&self) -> usize {
        match self {
            Self::Held(values) => values.len(),
            Self::Mapped { range, stored, .. } => range.len() / stored.size(),
        }
    }

    /// Every element as f32. For a mapped tensor this is a new copy, which the
    /// caller drops as soon as the graph has its own.
    pub fn values(&self) -> Cow<'_, [f32]> {
        match self {
            Self::Held(values) => Cow::Borrowed(values.as_slice()),
            Self::Mapped {
                file,
                range,
                stored,
            } => {
                let mut values = vec![0.0; self.elements()];
                stored.widen(&file.bytes()[range.clone()], &mut values);
                Cow::Owned(values)
            }
        }
    }

    /// Copy row `index` of a table into `row`, whose length is the row width.
    /// `None` means that the table has no such row.
    pub fn row(&self, index: usize, row: &mut [f32]) -> Option<()> {
        let start = index.checked_mul(row.len())?;
        let end = start.checked_add(row.len())?;
        if end > self.elements() {
            return None;
        }
        match self {
            Self::Held(values) => row.copy_from_slice(&values[start..end]),
            Self::Mapped {
                file,
                range,
                stored,
            } => {
                let start = range.start + start * stored.size();
                let end = range.start + end * stored.size();
                stored.widen(&file.bytes()[start..end], row);
            }
        }
        Some(())
    }

    /// The values of a made-up model, for a test to change.
    #[cfg(test)]
    pub fn held_mut(&mut self) -> &mut [f32] {
        match self {
            Self::Held(values) => values,
            Self::Mapped { .. } => panic!("a mapped tensor is read-only"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Model, Profile};
    use crate::multirow::tight;
    use ane::{Graph, Shape};
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;

    /// Loads a small Qwen3 package and compares it with a model whose tensors
    /// were all widened from the same numbers before the first graph was built.
    #[test]
    fn a_loaded_package_stays_in_its_file_and_gives_the_same_graphs() {
        const F32_TENSORS: [&str; 3] = [
            "embed_tokens.weight",
            "layers.0.self_attn.q_proj.weight",
            "norm.weight",
        ];
        let mut profile =
            Profile::select("qwen3-embedding-0.6b.ane-direct-worker", "embed").unwrap();
        for (key, value) in [
            ("hidden_size", 8),
            ("num_attention_heads", 2),
            ("num_key_value_heads", 1),
            ("head_dim", 4),
            ("intermediate_size", 16),
            ("num_hidden_layers", 1),
        ] {
            profile.model["architecture"]["params"][key] = json!(value);
        }
        profile.numeric["fp32_tensors"] = json!(F32_TENSORS);

        let shapes: [(&str, usize); 13] = [
            ("embed_tokens.weight", 5 * 8),
            ("layers.0.input_layernorm.weight", 8),
            ("layers.0.self_attn.q_proj.weight", 8 * 8),
            ("layers.0.self_attn.k_proj.weight", 4 * 8),
            ("layers.0.self_attn.v_proj.weight", 4 * 8),
            ("layers.0.self_attn.q_norm.weight", 4),
            ("layers.0.self_attn.k_norm.weight", 4),
            ("layers.0.self_attn.o_proj.weight", 8 * 8),
            ("layers.0.post_attention_layernorm.weight", 8),
            ("layers.0.mlp.gate_proj.weight", 16 * 8),
            ("layers.0.mlp.up_proj.weight", 16 * 8),
            ("layers.0.mlp.down_proj.weight", 8 * 16),
            ("norm.weight", 8),
        ];
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), json!({ "profile": profile.id }));
        let mut data: Vec<u8> = Vec::new();
        let mut widened = BTreeMap::new();
        for (seed, (name, count)) in shapes.into_iter().enumerate() {
            let start = data.len();
            let (dtype, values): (&str, Vec<f32>) = if F32_TENSORS.contains(&name) {
                let values: Vec<f32> = (0..count)
                    .map(|i| (i * i + seed) as f32 * 0.0137 - 1.1)
                    .collect();
                data.extend(values.iter().flat_map(|value| value.to_le_bytes()));
                ("F32", values)
            } else {
                // Finite values of both signs, subnormal ones included.
                let bits: Vec<u16> = (0..count)
                    .map(|i| ((i * 977 + seed * 131) % 0x7c00 + (i % 2) * 0x8000) as u16)
                    .collect();
                data.extend(bits.iter().flat_map(|bits| bits.to_le_bytes()));
                let values = bits.iter().map(|bits| f16::from_bits(*bits).to_f32());
                ("F16", values.collect())
            };
            header.insert(
                name.into(),
                json!({"dtype": dtype, "shape": [count], "data_offsets": [start, data.len()]}),
            );
            widened.insert(name.to_owned(), Weight::Held(values));
        }
        // A header of odd length puts every tensor at an odd address.
        let mut header = serde_json::to_vec(&header).unwrap();
        if header.len().is_multiple_of(2) {
            header.push(b' ');
        }
        let mut package = (header.len() as u64).to_le_bytes().to_vec();
        package.extend(header);
        package.extend(data);
        let digest = format!("sha256:{:x}", Sha256::digest(&package));
        profile.numeric["converted_package_digest"] = json!(digest);
        let path = std::env::temp_dir().join(format!(
            "synapse-ane-weights-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, package).unwrap();
        let model = Model::load(profile.clone(), &path, &digest);
        std::fs::remove_file(&path).unwrap();
        let model = model.unwrap();
        let expected = Model {
            profile,
            tensors: widened,
            resident: BTreeMap::new(),
        };

        let held: Vec<&str> = model
            .tensors
            .iter()
            .filter(|(_, weight)| matches!(weight, Weight::Held(_)))
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(held, ["norm.weight"], "only the CPU's norm stays in memory");

        let sources = |model: &Model| {
            let shape = |channels, height, width| Shape {
                batch: 1,
                channels,
                height,
                width,
            };
            let mut single = Graph::new();
            let input = single.placeholder(shape(8, 1, 128));
            let mask = single.placeholder(shape(1, 1, 128));
            crate::qwen::layer_graph(&mut single, input, mask, model, 0, 128).unwrap();
            let mut packed = Graph::new();
            let inputs = [
                shape(8, 1, 256),
                shape(1, 256, 256),
                shape(1, 4, 256),
                shape(1, 4, 256),
            ]
            .map(|shape| packed.placeholder(shape));
            tight::layer_graph(&mut packed, inputs, model, 0, 256).unwrap();
            [single.source_payload(), packed.source_payload()]
        };
        let expected_sources = sources(&expected);
        for build in ["first", "repeated"] {
            assert!(
                sources(&model) == expected_sources,
                "{build} build: the graph text or its constants differ"
            );
        }

        let gather = |model: &Model, rows: &[&[u32]]| {
            tight::pack_tight(rows, 256, 8, 0, model.token_table().unwrap())
        };
        assert_eq!(
            gather(&model, &[&[1, 4], &[3]]).unwrap(),
            gather(&expected, &[&[1, 4], &[3]]).unwrap()
        );
        assert!(gather(&model, &[&[5]]).is_err(), "the table has five rows");
    }
}
