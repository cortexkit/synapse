use anyhow::{Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{AsrError, VOCAB};

pub(super) const ENCODER_LAYERS: usize = 24;
const DECODER_LAYERS: usize = 28;
const HIDDEN: usize = 2048;
const KV: usize = 1024;
const FF: usize = 6144;
const HEAD_DIM: usize = 128;
const AUDIO_HIDDEN: usize = 1024;
const AUDIO_FF: usize = 4096;
const CONV: usize = 480;

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct Matrix {
    name: String,
    shape: [usize; 2],
    byte_offset: usize,
    byte_length: usize,
}

fn q8_inventory() -> (Vec<Matrix>, usize) {
    let mut offset = 0;
    let mut matrices = Vec::new();
    let mut insert = |name, rows, cols| {
        let bytes = rows * (cols / 32) * 34;
        matrices.push(Matrix {
            name,
            shape: [rows, cols],
            byte_offset: offset,
            byte_length: bytes,
        });
        offset += bytes;
    };
    for i in 0..DECODER_LAYERS {
        for (name, rows, cols) in [
            ("self_attn.q_proj", HIDDEN, HIDDEN),
            ("self_attn.k_proj", KV, HIDDEN),
            ("self_attn.v_proj", KV, HIDDEN),
            ("self_attn.o_proj", HIDDEN, HIDDEN),
            ("mlp.gate_proj", FF, HIDDEN),
            ("mlp.up_proj", FF, HIDDEN),
            ("mlp.down_proj", HIDDEN, FF),
        ] {
            insert(
                format!("thinker.model.layers.{i}.{name}.weight"),
                rows,
                cols,
            );
        }
    }
    // This profile supplies a separate head even though the nested config marks
    // it tied. The derivation uses the stored head when it is present.
    insert("thinker.lm_head.weight".into(), VOCAB, HIDDEN);
    (matrices, offset)
}

type TensorShape = (String, Vec<usize>);

fn f16_inventory() -> Vec<TensorShape> {
    let mut tensors = vec![];
    let mut audio = |name, shape| tensors.push((format!("thinker.audio_tower.{name}"), shape));
    for i in 1..=3 {
        let inputs = if i == 1 { 1 } else { CONV };
        audio(format!("conv2d{i}.weight"), vec![CONV, inputs, 3, 3]);
        audio(format!("conv2d{i}.bias"), vec![CONV]);
    }
    audio("conv_out.weight".into(), vec![AUDIO_HIDDEN, CONV * 16]);
    for i in 0..ENCODER_LAYERS {
        for norm in ["self_attn_layer_norm", "final_layer_norm"] {
            for suffix in ["weight", "bias"] {
                audio(format!("layers.{i}.{norm}.{suffix}"), vec![AUDIO_HIDDEN]);
            }
        }
        for (name, rows, cols) in [
            ("self_attn.q_proj", AUDIO_HIDDEN, AUDIO_HIDDEN),
            ("self_attn.k_proj", AUDIO_HIDDEN, AUDIO_HIDDEN),
            ("self_attn.v_proj", AUDIO_HIDDEN, AUDIO_HIDDEN),
            ("self_attn.out_proj", AUDIO_HIDDEN, AUDIO_HIDDEN),
            ("fc1", AUDIO_FF, AUDIO_HIDDEN),
            ("fc2", AUDIO_HIDDEN, AUDIO_FF),
        ] {
            audio(format!("layers.{i}.{name}.weight"), vec![rows, cols]);
            audio(format!("layers.{i}.{name}.bias"), vec![rows]);
        }
    }
    audio("ln_post.weight".into(), vec![AUDIO_HIDDEN]);
    audio("ln_post.bias".into(), vec![AUDIO_HIDDEN]);
    for (name, rows) in [("proj1", AUDIO_HIDDEN), ("proj2", HIDDEN)] {
        audio(format!("{name}.weight"), vec![rows, AUDIO_HIDDEN]);
        audio(format!("{name}.bias"), vec![rows]);
    }
    tensors.push((
        "thinker.model.embed_tokens.weight".into(),
        vec![VOCAB, HIDDEN],
    ));
    tensors.push(("thinker.model.norm.weight".into(), vec![HIDDEN]));
    for i in 0..DECODER_LAYERS {
        for (name, cols) in [
            ("input_layernorm", HIDDEN),
            ("post_attention_layernorm", HIDDEN),
            ("self_attn.q_norm", HEAD_DIM),
            ("self_attn.k_norm", HEAD_DIM),
        ] {
            tensors.push((
                format!("thinker.model.layers.{i}.{name}.weight"),
                vec![cols],
            ));
        }
    }
    tensors
}

#[derive(Deserialize)]
struct Lineage {
    format: String,
    family: String,
    source_manifest_digest: String,
    quantizer_revision: String,
    derived_digest: String,
    object_file: String,
    tensors: Vec<Matrix>,
}

fn bare(digest: &str) -> &str {
    digest.strip_prefix("sha256:").unwrap_or(digest)
}

fn verify_lineage(lineage: &Lineage, matrices: &[Matrix]) -> Result<()> {
    let model = &crate::manifest::MANIFEST["models"]["qwen3-asr-1.7b"];
    if lineage.format != "synapse-owned-decode-q8_0-v1"
        || lineage.family != "qwen3-asr-1.7b"
        || bare(&lineage.source_manifest_digest)
            != bare(model["checkpoint_digest"].as_str().unwrap())
        || lineage.quantizer_revision != model["derived_artifacts"]["quantizer_revision"]
        || bare(&lineage.derived_digest)
            != bare(model["derived_artifacts"]["q8_0_digest"].as_str().unwrap())
        || lineage.object_file != "weights.q8_0"
        || lineage.tensors != matrices
    {
        return Err(AsrError::PackageDigestMismatch("lineage").into());
    }
    Ok(())
}

fn pinned_digest(key: &'static str) -> Result<&'static str> {
    crate::manifest::MANIFEST["models"]["qwen3-asr-1.7b"]["derived_artifacts"][key]
        .as_str()
        .context("missing embedded ASR pin")
}

fn verify_digest(bytes: &[u8], key: &'static str) -> Result<()> {
    if format!("{:x}", Sha256::digest(bytes)) != bare(pinned_digest(key)?) {
        return Err(AsrError::PackageDigestMismatch(key).into());
    }
    Ok(())
}

#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub(super) fn with_weights<T>(
    paths: super::AsrArtifacts<'_>,
    upload: impl FnOnce(&[&[u8]], &[&[u8]]) -> Result<T>,
) -> Result<T> {
    use anyhow::ensure;
    use memmap2::Mmap;
    use safetensors::{Dtype, SafeTensors};
    use std::{fs::File, path::Path};

    let map_pinned = |path: &Path, key: &'static str| -> Result<Mmap> {
        // The artifacts must remain immutable while mapped. Check and upload
        // through the same open file rather than reopening the verified one.
        let file = File::open(path)?;
        let map = unsafe { Mmap::map(&file)? };
        if !paths.checked.knows(&file, pinned_digest(key)?) {
            verify_digest(&map, key)?;
        }
        Ok(map)
    };

    let file = File::open(paths.lineage)?;
    ensure!(
        file.metadata()?.len() <= 256 * 1024,
        "invalid ASR lineage size"
    );
    let lineage = serde_json::from_reader(std::io::BufReader::new(file))?;
    let (matrices, length) = q8_inventory();
    verify_lineage(&lineage, &matrices)?;
    let q8 = map_pinned(paths.q8_0, "q8_0_digest")?;
    ensure!(q8.len() == length, "ASR Q8 inventory length mismatch");
    let blocks: Vec<_> = matrices
        .iter()
        .map(|w| &q8[w.byte_offset..w.byte_offset + w.byte_length])
        .collect();

    let f16 = map_pinned(paths.f16, "f16_digest")?;
    let safe = SafeTensors::deserialize(&f16)?;
    let inventory = f16_inventory();
    ensure!(
        safe.len() == inventory.len(),
        "ASR f16 inventory length mismatch"
    );
    let halves = inventory
        .iter()
        .map(|(name, shape)| {
            let tensor = safe.tensor(name)?;
            ensure!(
                tensor.dtype() == Dtype::F16 && tensor.shape() == shape,
                "invalid ASR tensor {name}"
            );
            Ok(tensor.data())
        })
        .collect::<Result<Vec<_>>>()?;
    upload(&blocks, &halves)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_asr_matrix_inventory_matches_pinned_shapes() {
        let index: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../bench/parity/checkpoints/qwen3-asr-1.7b/tensor-index.json"
        ))
        .unwrap();
        let (matrices, bytes) = q8_inventory();
        assert_eq!(bytes, 1_827_979_264);
        let halves = f16_inventory();
        let names = matrices
            .iter()
            .map(|m| (&m.name, m.shape.as_slice()))
            .chain(halves.iter().map(|(name, shape)| (name, shape.as_slice())));
        assert_eq!(
            index.as_object().unwrap().len() - 1,
            matrices.len() + halves.len()
        );
        for (name, shape) in names {
            assert_eq!(index[name]["shape"], serde_json::json!(shape), "{name}");
        }
    }

    #[test]
    fn qwen3_asr_refuses_changed_lineage_even_if_the_weight_digests_are_pinned() {
        let model = &crate::manifest::MANIFEST["models"]["qwen3-asr-1.7b"];
        let mut lineage = Lineage {
            format: "synapse-owned-decode-q8_0-v1".into(),
            family: "qwen3-asr-1.7b".into(),
            source_manifest_digest: model["checkpoint_digest"].as_str().unwrap().into(),
            quantizer_revision: model["derived_artifacts"]["quantizer_revision"]
                .as_str()
                .unwrap()
                .into(),
            derived_digest: model["derived_artifacts"]["q8_0_digest"]
                .as_str()
                .unwrap()
                .into(),
            object_file: "weights.q8_0".into(),
            tensors: q8_inventory().0,
        };
        let (expected, _) = q8_inventory();
        verify_lineage(&lineage, &expected).unwrap();
        lineage.tensors[3].byte_offset += 34;
        assert!(verify_lineage(&lineage, &expected).is_err());
    }

    #[test]
    fn qwen3_asr_rejects_foreign_weight_bytes_for_both_pins() {
        for key in ["q8_0_digest", "f16_digest"] {
            let err = verify_digest(b"untrusted contents", key).unwrap_err();
            assert!(
                matches!(err.downcast::<AsrError>().unwrap(), AsrError::PackageDigestMismatch(pin) if pin == key)
            );
        }
    }
}
