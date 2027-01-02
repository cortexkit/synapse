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
pub const ASR_REVISION: &str = "061904b3ff88477e9bfd467072cd45e1353fd4c487531cd1fb2a2fb390e96b50";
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

/// The tokens of one forward pass, as rows one behind the other without padding.
#[cfg(any(feature = "vulkan", test))]
#[derive(Debug, Default, PartialEq, Eq)]
struct Pass {
    ids: Vec<i32>,
    /// What the kernels must know about the rows, in one buffer: for each row its
    /// position in the sequence and, from bit 13 on, the length of the sequence.
    /// If several sequences share the pass, the first row of each attention tile
    /// and then the first and the last row (exclusive) of each sequence follow.
    places: Vec<i32>,
    /// How many tokens at the beginning stand there once for all sequences.
    shared: usize,
    tiles: usize,
    /// Where the rows of the sequences stand in `places`, 0 for a single sequence.
    table: usize,
    longest: usize,
}

/// Lay out `sequences`, which all begin with the same `shared` tokens, with
/// `queries` rows to an attention tile.
///
/// A causal model gives equal beginnings equal results, so these tokens are
/// calculated only once.
#[cfg(any(feature = "vulkan", test))]
fn lay_out(sequences: &[&[i32]], shared: usize, queries: usize) -> Pass {
    let longest = sequences.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut pass = Pass {
        longest,
        ..Pass::default()
    };
    if let &[alone] = sequences {
        pass.ids.extend_from_slice(alone);
        pass.places.extend((0..longest).map(|k| place(k, longest)));
        pass.tiles = longest.div_ceil(queries);
        return pass;
    }
    pass.shared = shared;
    let mut tiles = Vec::new();
    let mut ends = Vec::new();
    let beginning = (shared > 0).then(|| &sequences[0][..shared]);
    for (from, sequence) in beginning
        .map(|tokens| (0, tokens))
        .into_iter()
        .chain(sequences.iter().map(|&tokens| (shared, tokens)))
    {
        let first = pass.ids.len();
        pass.ids.extend_from_slice(&sequence[from..]);
        pass.places
            .extend((from..sequence.len()).map(|k| place(k, sequence.len())));
        tiles.extend(
            (first..pass.ids.len())
                .step_by(queries)
                .map(|row| row as i32),
        );
        ends.extend([first as i32, pass.ids.len() as i32]);
    }
    if shared > 0 {
        ends.drain(..2);
    }
    pass.tiles = tiles.len();
    pass.table = pass.ids.len() + tiles.len();
    pass.places.extend(tiles);
    pass.places.extend(ends);
    pass
}

#[cfg(any(feature = "vulkan", test))]
fn place(position: usize, length: usize) -> i32 {
    (position | length << 13) as i32
}

/// How many tokens all sequences begin with, leaving each at least one of its own.
#[cfg(any(feature = "vulkan", test))]
fn shared_beginning(sequences: &[Vec<i32>]) -> usize {
    let [first, others @ ..] = sequences else {
        return 0;
    };
    if others.is_empty() {
        return 0;
    }
    others
        .iter()
        .fold(first.len().saturating_sub(1), |shared, other| {
            let equal = first.iter().zip(other).take_while(|(a, b)| a == b).count();
            shared.min(equal).min(other.len().saturating_sub(1))
        })
}

/// The most tokens that share the steps of one forward pass.
#[cfg(any(feature = "vulkan", test))]
const GROUP_TOKENS: usize = 2048;

/// Which sequences run together, as positions in `sequences`, which all begin with
/// the same `shared` tokens.
///
/// Every step takes a minimum time, however few rows it has, and a card is only
/// busy with a few thousand. So short sequences share a pass; longer ones run alone.
/// Who else is in the pass doesn't change the bits of a result.
#[cfg(any(feature = "vulkan", test))]
fn inference_groups(sequences: &[Vec<i32>], shared: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<_> = (0..sequences.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(sequences[index].len()));
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for index in order {
        let length = sequences[index].len();
        match groups
            .iter_mut()
            .find(|(rows, _)| rows + length - shared <= GROUP_TOKENS)
        {
            Some((rows, group)) => {
                *rows += length - shared;
                group.push(index);
            }
            None => groups.push((length, vec![index])),
        }
    }
    groups.into_iter().map(|(_, group)| group).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn short_sequences_share_a_pass_and_long_ones_run_alone() {
        let sequences = [7, 4_000, 800, 1_200, 900, 10, 400].map(|length| vec![1; length]);
        assert_eq!(
            inference_groups(&sequences, 0),
            [vec![1], vec![3, 2, 5, 0], vec![4, 6]]
        );
        // Three times 800 tokens fit if 200 of them are the same.
        let sequences = [800, 800, 800].map(|length| vec![1; length]);
        assert_eq!(inference_groups(&sequences, 200), [vec![0, 1, 2]]);
        assert_eq!(inference_groups(&sequences, 0), [vec![0, 1], vec![2]]);
    }

    #[test]
    fn a_shared_beginning_leaves_each_sequence_a_token() {
        let shared = |sequences: &[&[i32]]| {
            shared_beginning(&sequences.iter().map(|s| s.to_vec()).collect::<Vec<_>>())
        };
        assert_eq!(shared(&[&[1, 2, 3, 4], &[1, 2, 5]]), 2);
        assert_eq!(shared(&[&[1, 2, 3], &[1, 2, 3]]), 2);
        assert_eq!(shared(&[&[1, 2, 3], &[1]]), 0);
        assert_eq!(shared(&[&[7, 2], &[1, 2]]), 0);
        assert_eq!(shared(&[&[1, 2, 3]]), 0);
    }

    #[test]
    fn a_pass_holds_the_shared_beginning_once_and_no_padding() {
        let pass = lay_out(&[&[5, 6, 1, 2, 3], &[5, 6, 4]], 2, 2);
        assert_eq!(pass.ids, [5, 6, 1, 2, 3, 4]);
        let places = [(0, 2), (1, 2), (2, 5), (3, 5), (4, 5), (2, 3)].map(|(k, n)| place(k, n));
        assert_eq!(pass.places[..6], places);
        // Tiles begin at each sequence, so that a tile never holds two of them.
        assert_eq!(pass.places[6..10], [0, 2, 4, 5]);
        assert_eq!((pass.tiles, pass.table), (4, 10));
        assert_eq!(pass.places[10..], [2, 5, 5, 6]);

        // The longest sequence fills the buffer, so it has no tables behind it.
        let alone = lay_out(&[&vec![1; 8192]], 0, 16);
        assert_eq!(
            (alone.places.len(), alone.tiles, alone.table),
            (8192, 512, 0)
        );
        assert_eq!(alone.places[8191], place(8191, 8192));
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
}
