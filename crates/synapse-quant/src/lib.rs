//! Deterministic Q8 model artifact conversion and verification.

pub mod q8artifact;
pub mod q8asr;
pub mod q8ingest;
mod tensor_source;

/// A failure to verify a quantized artifact against its expected digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ArtifactError {
    #[error("artifact_poisoned")]
    ArtifactPoisoned,
    // Keep the existing diagnostic identifier for unregistered digests.
    #[error("owned_decode_not_certified")]
    NotCertified,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}
