pub mod admission;
pub mod allocation;
#[cfg(feature = "vulkan")]
mod asr;
// Rules that need no device are also tested in builds without the Vulkan SDK.
#[cfg(any(feature = "vulkan", test))]
mod driver_failure;
pub mod protocol;
#[cfg(feature = "vulkan")]
pub mod runtime;
#[cfg(any(feature = "vulkan", test))]
mod speech_batch_policy;
#[cfg(any(feature = "vulkan", test))]
mod speech_memory;
#[cfg(any(feature = "vulkan", test))]
mod staging;
pub mod transcribe;
#[cfg(feature = "vulkan")]
mod transcribe_gemv;
#[cfg(all(test, feature = "vulkan"))]
mod transcribe_layers;

use synapse_parity::manifest::Manifest;

pub const MANIFEST_DIGEST: &str = env!("VULKAN_MANIFEST_DIGEST");
pub const KERNEL_REVISION: &str = synapse_core::worker_engine_names::VULKAN_KERNEL_REVISION;
/// SHA-256 of the compiled embedding and reranking shaders.
pub const SHADER_SET: &str = env!("VULKAN_SHADER_SET");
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

/// The model manifest. Every request reads its limits, so it is parsed only once.
pub fn manifest() -> &'static Manifest {
    &synapse_parity::manifest::compiled()
        .expect("build-validated embedded manifest")
        .typed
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

/// The most tokens, padding included, that share the steps of one forward pass.
#[cfg(any(feature = "vulkan", test))]
const GROUP_TOKENS: usize = 2048;

/// Which sequences run together, as positions in `sequences`.
///
/// Every step takes a minimum time, however few rows it has, and a card is only
/// busy with a few thousand. So short sequences share a pass, padded to the longest
/// of them; longer ones run alone. Padding doesn't change the bits of a result.
#[cfg(any(feature = "vulkan", test))]
fn inference_groups(sequences: &[Vec<i32>]) -> Vec<Vec<usize>> {
    let mut order: Vec<_> = (0..sequences.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(sequences[index].len()));
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for index in order {
        match groups.last_mut() {
            Some(group) if (group.len() + 1) * sequences[group[0]].len() <= GROUP_TOKENS => {
                group.push(index);
            }
            _ => groups.push(vec![index]),
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn short_sequences_share_a_pass_and_long_ones_run_alone() {
        let sequences = [7, 4_000, 800, 1_200, 900, 10, 400].map(|length| vec![1; length]);
        assert_eq!(
            inference_groups(&sequences),
            [vec![1], vec![3], vec![4, 2], vec![6, 5, 0]]
        );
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
        assert_eq!(SHADER_SET, format!("{:x}", hash.finalize()));
    }

    #[test]
    fn requests_share_one_parsed_manifest() {
        let (first, second): (&Manifest, &Manifest) = (manifest(), manifest());
        assert!(std::ptr::eq(first, second));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn asr_revision_is_the_hash_of_the_asr_shaders() {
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
