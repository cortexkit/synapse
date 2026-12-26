//! Deterministic Q8 model artifact conversion and verification.

pub mod q8artifact;
pub mod q8asr;
mod tensor_source;

/// A failure to verify a quantized artifact against its expected digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ArtifactError {
    #[error("artifact_poisoned")]
    ArtifactPoisoned,
}

/// The error of a file or of the disk behind a failed conversion or load. Such
/// an error says nothing about the model itself.
pub fn io_cause(error: &anyhow::Error) -> Option<&std::io::Error> {
    error.chain().find_map(|cause| cause.downcast_ref())
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}
