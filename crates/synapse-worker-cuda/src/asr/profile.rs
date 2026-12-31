use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use synapse_core::{
    checked_files::CheckedFiles, AsrLoadArtifact, AsrLoadManifest, ASR_ENCODER_WIDTH,
};
use synapse_engine_cuda::qwen3_asr::AsrArtifacts;
use synapse_speech::qwen::{audio_tokens, mel_frames};

pub(crate) const MODEL: &str = "qwen3-asr-1.7b";
pub(super) const PROFILE: &str = "qwen3-asr-1.7b.owned-cuda";
pub(super) const REVISION: &str = "qwen3-asr-cuda-v2";
const MAX_DURATION_MS: u64 = 600_000;
const MAX_MANIFEST_BYTES: u64 = 4096;
const LINEAGE_DIGEST: &str =
    "sha256:4ea013542ae50902a197fe07413f830a81b7df6b5c3388d283491a5be4e40a08";

pub(super) fn check_runtime(
    config: &BTreeMap<String, String>,
    max_frame: u32,
) -> Result<usize, &'static str> {
    let value = |key| config.get(key).map(String::as_str);
    if value("profile") != Some(PROFILE) {
        return Err(synapse_core::ERR_MODEL_UNSUPPORTED);
    }
    if value("operation") != Some("transcribe") {
        return Err("operation_mismatch");
    }
    if value("asr_revision") != Some(REVISION) {
        return Err("asr_revision_mismatch");
    }
    let frames = value("max_duration_ms")
        .and_then(|ms| ms.parse::<u64>().ok())
        .filter(|&ms| ms <= MAX_DURATION_MS)
        .map(|ms| mel_frames(ms * 16))
        .filter(|&frames| frames > 0)
        .ok_or("asr_profile_invalid")?;
    if audio_tokens(frames) * (ASR_ENCODER_WIDTH * 4) as u64 > u64::from(max_frame) {
        return Err("asr_frame_limit");
    }
    Ok(frames as usize)
}

pub(super) fn pinned_manifest() -> AsrLoadManifest {
    let pins = &synapse_engine_cuda::manifest::MANIFEST["models"][MODEL]["derived_artifacts"];
    let artifact = |path: &str, digest: &str| AsrLoadArtifact {
        path: path.into(),
        digest: digest.into(),
    };
    AsrLoadManifest {
        q8_0: artifact("weights.q8_0", pins["q8_0_digest"].as_str().unwrap()),
        tensor_index: artifact("lineage.json", LINEAGE_DIGEST),
        f16: artifact(
            "remaining.f16.safetensors",
            pins["f16_digest"].as_str().unwrap(),
        ),
    }
}

pub(super) struct VerifiedArtifacts {
    q8_0: PathBuf,
    lineage: PathBuf,
    f16: PathBuf,
    checked: CheckedFiles,
}

impl VerifiedArtifacts {
    pub(super) fn paths(&self) -> AsrArtifacts<'_> {
        AsrArtifacts {
            q8_0: &self.q8_0,
            lineage: &self.lineage,
            f16: &self.f16,
            checked: &self.checked,
        }
    }
}

pub(super) fn verify_package(
    path: &Path,
    digest: &str,
    pinned: &AsrLoadManifest,
    checked: CheckedFiles,
) -> Result<VerifiedArtifacts> {
    // Hash the canonical bytes of the embedded profile, never a caller's
    // proposed set of digests. Relative names make this pin cache-root independent.
    let expected = hash(&serde_json::to_vec(pinned)?);
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_MANIFEST_BYTES || hash(&bytes) != expected || digest != expected {
        bail!("ASR LOAD manifest differs from the embedded profile");
    }
    // The pinned manifest fixes all three relative names. Resolve those names
    // rather than taking independent file paths from runtime_config.
    let root = path.parent().context("missing ASR manifest parent")?;
    let verify = |entry: &AsrLoadArtifact| -> Result<PathBuf> {
        let path = root.join(&entry.path);
        let mut file = File::open(&path).with_context(|| format!("open {}", entry.path))?;
        let right = checked
            .verify(&mut file, &entry.digest)
            .with_context(|| format!("hash {}", entry.path))?;
        if !right {
            bail!(
                "ASR artifact {} differs from the embedded profile",
                entry.path
            );
        }
        Ok(path)
    };
    Ok(VerifiedArtifacts {
        q8_0: verify(&pinned.q8_0)?,
        lineage: verify(&pinned.tensor_index)?,
        f16: verify(&pinned.f16)?,
        checked,
    })
}

pub(super) fn hash(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}
