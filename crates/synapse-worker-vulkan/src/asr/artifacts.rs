use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use synapse_core::{checked_files::CheckedFiles, AsrLoadArtifact, AsrLoadManifest};

const CHECKPOINT: &str = "sha256:e015d5d8e894becc138716575bf026c2f38e23e17d5c49f78bffb7009502f7a0";
const Q8: &str = "sha256:c7555f746972f0433121e05ed9accf2f69d8d15cbf32b5ca0b46e9727c1db1e9";
const INDEX: &str = "sha256:4ea013542ae50902a197fe07413f830a81b7df6b5c3388d283491a5be4e40a08";
const F16: &str = "sha256:a51f2c7bf8ecca63e25d74e5b7044cfaa2cd65d7ecb9a3e480dc2ea7a7f29bf3";
const MAX_METADATA: u64 = 1024 * 1024;
const BLOCK_BYTES: u64 = 34;
pub(crate) const BLOCK_ELEMENTS: u32 = 32;

pub(crate) fn pinned_manifest() -> AsrLoadManifest {
    fn artifact(path: &str, digest: &str) -> AsrLoadArtifact {
        AsrLoadArtifact {
            path: path.into(),
            digest: digest.into(),
        }
    }
    AsrLoadManifest {
        q8_0: artifact("weights.q8_0", Q8),
        tensor_index: artifact("lineage.json", INDEX),
        f16: artifact("remaining.f16.safetensors", F16),
    }
}

fn digest(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

// Keep the verified descriptors open for upload. Reopening by path would let
// a replacement between verification and upload change the weights.
fn verified_file(
    directory: &Path,
    artifact: &AsrLoadArtifact,
    checked: &CheckedFiles,
) -> Result<File> {
    let mut file = File::open(directory.join(&artifact.path))?;
    ensure!(
        file.metadata()?.is_file(),
        "ASR artifact must be a regular file"
    );
    ensure!(
        checked.verify(&mut file, &artifact.digest)?,
        "ASR artifact {} differs from its profile pin",
        artifact.path
    );
    Ok(file)
}

fn metadata(file: &mut File) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    file.take(MAX_METADATA + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_METADATA,
        "ASR metadata exceeds maximum size"
    );
    Ok(bytes)
}

pub(crate) struct Artifacts {
    pub q8: Package,
    pub half: Package,
}

impl Artifacts {
    pub(crate) fn verify(path: &Path, claimed: &str, checked: &CheckedFiles) -> Result<Self> {
        let expected = pinned_manifest();
        let bytes = metadata(&mut File::open(path)?)?;
        verify_manifest(&bytes, claimed, &expected)?;
        let dir = path.parent().context("missing ASR artifact directory")?;
        let q8 = verified_file(dir, &expected.q8_0, checked)?;
        let half = verified_file(dir, &expected.f16, checked)?;
        let index = metadata(&mut verified_file(dir, &expected.tensor_index, checked)?)?;
        Ok(Self {
            q8: Package::q8(q8, &index)?,
            half: Package::half(half)?,
        })
    }
}

fn verify_manifest(bytes: &[u8], claimed: &str, pinned: &AsrLoadManifest) -> Result<()> {
    let canonical = serde_json::to_vec(pinned)?;
    ensure!(
        claimed == digest(&canonical) && digest(bytes) == claimed,
        "ASR LOAD manifest differs from its profile pin"
    );
    Ok(())
}

#[derive(Debug)]
pub(crate) struct Region {
    pub shape: Vec<u32>,
    pub offset: u64,
    pub bytes: u64,
}

pub(crate) struct Package {
    pub file: File,
    pub tensors: BTreeMap<String, Region>,
}

#[derive(Deserialize)]
struct Lineage {
    format: String,
    family: String,
    source_manifest_digest: String,
    derived_digest: String,
    quantizer_revision: String,
    tensors: Vec<Q8Tensor>,
}

#[derive(Deserialize)]
struct Q8Tensor {
    name: String,
    shape: [u32; 2],
    byte_offset: u64,
    byte_length: u64,
}

#[derive(Deserialize)]
struct HalfTensor {
    dtype: String,
    shape: Vec<u32>,
    data_offsets: [u64; 2],
}

impl Package {
    fn q8(file: File, index: &[u8]) -> Result<Self> {
        let lineage: Lineage = serde_json::from_slice(index)?;
        ensure!(
            lineage.format == "synapse-owned-decode-q8_0-v1"
                && lineage.family == "qwen3-asr-1.7b"
                && lineage.source_manifest_digest == CHECKPOINT
                && lineage.derived_digest == Q8[7..]
                && lineage.quantizer_revision == "q8-ingest-v1",
            "ASR lineage disagrees with profile"
        );
        let mut tensors = BTreeMap::new();
        let mut cursor = 0u64;
        for item in lineage.tensors {
            let [rows, width] = item.shape;
            ensure!(
                width > 0 && rows > 0 && width.is_multiple_of(BLOCK_ELEMENTS),
                "invalid Q8_0 shape"
            );
            let bytes = u64::from(rows) * u64::from(width / BLOCK_ELEMENTS) * BLOCK_BYTES;
            ensure!(
                item.byte_offset == cursor && item.byte_length == bytes,
                "invalid Q8_0 range"
            );
            let region = Region {
                shape: item.shape.to_vec(),
                offset: cursor,
                bytes,
            };
            ensure!(
                tensors.insert(item.name, region).is_none(),
                "duplicate Q8_0 tensor"
            );
            cursor = cursor.checked_add(bytes).context("Q8_0 offset overflow")?;
        }
        ensure!(file.metadata()?.len() == cursor, "invalid Q8_0 size");
        Ok(Self { file, tensors })
    }

    fn half(mut file: File) -> Result<Self> {
        let mut header_len = [0; 8];
        file.read_exact(&mut header_len)?;
        let header_len = u64::from_le_bytes(header_len);
        let len = file.metadata()?.len();
        ensure!(
            header_len <= MAX_METADATA && header_len <= len - 8,
            "invalid f16 header size"
        );
        let mut header = vec![0; header_len as usize];
        file.read_exact(&mut header)?;
        let start = header_len + 8;
        let mut fields: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
        fields.remove("__metadata__");
        let mut tensors = BTreeMap::new();
        for (name, value) in fields {
            let tensor: HalfTensor = serde_json::from_value(value)?;
            let bytes = tensor
                .shape
                .iter()
                .try_fold(2u64, |n, &axis| n.checked_mul(axis.into()));
            let [lo, hi] = tensor.data_offsets;
            ensure!(
                tensor.dtype == "F16"
                    && hi > lo
                    && hi.checked_sub(lo) == bytes
                    && hi <= len - start,
                "invalid ASR f16 tensor {name}"
            );
            tensors.insert(
                name,
                Region {
                    shape: tensor.shape,
                    offset: start + lo,
                    bytes: hi - lo,
                },
            );
        }
        Ok(Self { file, tensors })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_pins_match_checkpoint_profile() {
        let manifest = crate::manifest();
        let model = manifest.model("qwen3-asr-1.7b").unwrap();
        let pinned = model.derived_artifacts.as_ref().unwrap();
        assert_eq!(model.checkpoint_digest, CHECKPOINT);
        assert_eq!(pinned.q8_0_digest, Q8);
        assert_eq!(pinned.f16_digest, F16);
    }

    #[test]
    fn asr_self_consistent_manifest_cannot_select_an_outside_artifact() {
        let pins = pinned_manifest();
        let good = serde_json::to_vec(&pins).unwrap();
        assert!(verify_manifest(&good, &digest(&good), &pins).is_ok());
        let mut substitution = pins.clone();
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(outside.path(), b"different Q8_0 payload").unwrap();
        substitution.q8_0.path = outside.path().to_str().unwrap().into();
        substitution.q8_0.digest = digest(b"different Q8_0 payload");
        let bad = serde_json::to_vec(&substitution).unwrap();
        let path = dir.path().join("load.json");
        std::fs::write(&path, &bad).unwrap();
        assert!(Artifacts::verify(&path, &digest(&bad), &CheckedFiles::default()).is_err());
    }

    #[test]
    fn asr_hash_checks_file_contents_not_just_manifest_claims() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("one");
        let artifact = AsrLoadArtifact {
            path: "one".into(),
            digest: digest(b"ok"),
        };
        std::fs::write(&path, b"ok").unwrap();
        assert!(verified_file(dir.path(), &artifact, &CheckedFiles::default()).is_ok());
        std::fs::write(&path, b"no").unwrap();
        assert!(verified_file(dir.path(), &artifact, &CheckedFiles::default()).is_err());
    }

    #[test]
    #[ignore = "requires the pinned public checkpoint and the workspace q8-derive CLI"]
    fn asr_real_quantizer_reproduces_embedded_lineage_pin() {
        let checkpoint =
            std::env::var_os("SYNAPSE_ASR_CHECKPOINT").expect("pinned checkpoint directory");
        let binary = std::env::var_os("SYNAPSE_ASR_Q8_DERIVE").expect("q8-derive binary");
        let output = tempfile::tempdir().unwrap();
        let run = std::process::Command::new(binary)
            .arg("qwen3-asr-1.7b")
            .arg(checkpoint)
            .arg(output.path())
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let receipt: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(receipt["source_digest"], CHECKPOINT);
        let cache = output.path().join("owned-decode-q8");
        let dirs: Vec<_> = cache
            .read_dir()
            .unwrap()
            .collect::<std::io::Result<_>>()
            .unwrap();
        assert_eq!(dirs.len(), 1);
        let path = dirs[0].path().join("load.json");
        let manifest = serde_json::to_vec(&pinned_manifest()).unwrap();
        std::fs::write(&path, &manifest).unwrap();
        let verified =
            Artifacts::verify(&path, &digest(&manifest), &CheckedFiles::default()).unwrap();
        crate::runtime::asr::validate_inventory(&verified).unwrap();
    }
}
