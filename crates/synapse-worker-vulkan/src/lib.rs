pub mod admission;
pub mod allocation;
#[cfg(feature = "vulkan")]
mod asr;
#[cfg(feature = "vulkan")]
mod driver_failure;
pub mod protocol;
#[cfg(feature = "vulkan")]
pub mod runtime;
pub mod transcribe;
#[cfg(feature = "vulkan")]
mod transcribe_gemv;
#[cfg(all(test, feature = "vulkan"))]
mod transcribe_layers;

use synapse_parity::manifest::Manifest;

pub const MANIFEST_DIGEST: &str = env!("VULKAN_MANIFEST_DIGEST");
pub const KERNEL_REVISION: &str = env!("VULKAN_KERNEL_REVISION");
/// Separate LOAD identity for Qwen3-ASR; not part of legacy HELLO.
pub const ASR_REVISION: &str = env!("VULKAN_ASR_REVISION");
include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

/// Canonical ASR LOAD manifest for the embedded worker pins.
#[cfg(feature = "vulkan")]
pub fn asr_load_manifest() -> synapse_core::AsrLoadManifest {
    asr::artifacts::pinned_manifest()
}

#[cfg(any(feature = "vulkan", test))]
pub(crate) fn norm_epsilon(model: &synapse_parity::manifest::Model) -> synapse_parity::Result<f32> {
    model
        .architecture
        .float("norm_eps")
        .map(|value| value as f32)
}

pub fn manifest() -> Manifest {
    Manifest::from_slice(include_bytes!(concat!(env!("OUT_DIR"), "/manifest.json")))
        .expect("build-validated embedded manifest")
}

pub fn enumerate() -> Result<Vec<admission::Adapter>, String> {
    #[cfg(feature = "vulkan")]
    {
        runtime::enumerate()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        Err("vulkan_no_device".into())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Padded {
    pub ids: Vec<i32>,
    pub mask: Vec<i32>,
    pub lengths: Vec<usize>,
    pub width: usize,
}

fn padding_width(sequences: &[Vec<i32>]) -> Result<usize, String> {
    let width = sequences.iter().map(Vec::len).max().unwrap_or(0);
    if width > 8192 {
        return Err("sequence_too_long".into());
    }
    if width == 0 || sequences.iter().any(Vec::is_empty) {
        return Err("invalid_tokens".into());
    }
    Ok(width)
}

pub fn pad(sequences: &[Vec<i32>], pad_id: i32) -> Result<Padded, String> {
    let width = padding_width(sequences)?;
    let mut ids = Vec::new();
    let mut mask = Vec::new();
    for sequence in sequences {
        ids.extend_from_slice(sequence);
        ids.resize(ids.len() + width - sequence.len(), pad_id);
        mask.extend(std::iter::repeat_n(1, sequence.len()));
        mask.resize(mask.len() + width - sequence.len(), 0);
    }
    Ok(Padded {
        ids,
        mask,
        lengths: sequences.iter().map(Vec::len).collect(),
        width,
    })
}

#[cfg(any(feature = "vulkan", test))]
fn for_each_inference_row(
    sequences: &[Vec<i32>],
    pad_id: i32,
    mut run_row: impl FnMut(&Padded) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    // Reject malformed batches before running any rows.
    padding_width(sequences).map_err(anyhow::Error::msg)?;
    for sequence in sequences {
        let row = pad(std::slice::from_ref(sequence), pad_id).map_err(anyhow::Error::msg)?;
        run_row(&row)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn mixed_lengths_dispatch_at_each_rows_own_width() {
        let sequences = [vec![1; 7], vec![2; 1_000], vec![3; 300]];
        let mut dispatched = Vec::new();
        for_each_inference_row(&sequences, 0, |row| {
            dispatched.push(row.width);
            Ok(())
        })
        .unwrap();
        assert_eq!(dispatched, [7, 1_000, 300]);
    }

    #[test]
    fn embedded_binding_is_derived_from_bytes() {
        assert_eq!(
            MANIFEST_DIGEST,
            format!(
                "{:x}",
                Sha256::digest(include_bytes!(concat!(env!("OUT_DIR"), "/manifest.json")))
            )
        );
        let mut hash = Sha256::new();
        for (name, bytes) in SHADERS {
            if !name.starts_with("transcribe") && !name.starts_with("asr_") {
                hash.update(bytes);
            }
        }
        assert_eq!(KERNEL_REVISION, format!("{:x}", hash.finalize()));
        let original = Sha256::digest(b"shader-set-a");
        assert_ne!(original, Sha256::digest(b"shader-set-b"));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn asr_kernels_do_not_change_embedding_and_reranking_revision() {
        assert_eq!(
            KERNEL_REVISION,
            synapse_core::worker_engine_names::VULKAN_KERNEL_REVISION
        );
        let mut hash = Sha256::new();
        hash.update(b"synapse-qwen3-asr-vulkan-v1\0");
        for (_, bytes) in SHADERS.iter().filter(|(name, _)| name.starts_with("asr_")) {
            hash.update(bytes);
        }
        assert_eq!(ASR_REVISION, format!("{:x}", hash.finalize()));
    }
    #[test]
    fn every_model_uses_manifest_norm_epsilon_without_config_defaults() {
        let manifest = manifest();
        for slug in synapse_parity::manifest::MODEL_SLUGS {
            let model = &manifest.models[slug];
            let expected =
                if model.architecture.family == synapse_parity::manifest::Family::Modernbert {
                    1e-5f32
                } else {
                    1e-6f32
                };
            assert_eq!(norm_epsilon(model).unwrap(), expected, "{slug}");
            let mut missing = model.clone();
            missing.architecture.params.remove("norm_eps");
            assert!(
                norm_epsilon(&missing).is_err(),
                "{slug} must not supply an engine default"
            );
        }
    }

    #[test]
    fn batch_longest_padding_golden() {
        #[derive(serde::Deserialize)]
        struct Golden {
            sequences: Vec<Vec<i32>>,
            pad_id: i32,
            ids: Vec<i32>,
            mask: Vec<i32>,
            lengths: Vec<usize>,
            width: usize,
        }
        let fixtures: Vec<Golden> =
            serde_json::from_str(include_str!("../tests/fixtures/padded-vulkan.json")).unwrap();
        for golden in fixtures {
            let padded = pad(&golden.sequences, golden.pad_id).unwrap();
            assert_eq!(
                padded,
                Padded {
                    ids: golden.ids,
                    mask: golden.mask,
                    lengths: golden.lengths,
                    width: golden.width
                }
            );
        }
    }
}
