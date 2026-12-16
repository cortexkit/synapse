use std::io;

use synapse_core::{
    engine::SPEECH_MEMORY_RETRY_AFTER_MS, EngineError, EngineErrorStage, EngineRiskClass,
};

const MIN_GRAPH_ALLOWANCE_BYTES: u64 = 256 << 20;

pub(crate) type ReadFreeBytes = fn() -> io::Result<u64>;
pub(crate) const READ_FREE_BYTES: ReadFreeBytes =
    synapse_native_probe::apple::available_unified_memory_bytes;

#[derive(Debug, thiserror::Error)]
#[error("device memory exhausted: {needed_bytes} bytes needed, {free_bytes} bytes free")]
pub(crate) struct MemoryRefusal {
    pub(crate) needed_bytes: u64,
    pub(crate) free_bytes: u64,
}

impl From<MemoryRefusal> for EngineError {
    fn from(error: MemoryRefusal) -> Self {
        Self {
            stage: EngineErrorStage::DeviceMemoryExhausted,
            risk_class: EngineRiskClass::AbortSafe,
            message: error.to_string(),
            retry_after_ms: Some(SPEECH_MEMORY_RETRY_AFTER_MS),
            safe_to_retry_same_request: true,
        }
    }
}

pub(crate) fn require(
    lane: &str,
    needed_bytes: u64,
    read_free: ReadFreeBytes,
) -> Result<(), MemoryRefusal> {
    let reading = read_free();
    if reading
        .as_ref()
        .is_ok_and(|&available| available >= needed_bytes)
    {
        return Ok(());
    }
    let free_bytes = reading.as_ref().copied().unwrap_or(0);
    tracing::warn!(
        target: "media", lane_id = lane, needed_bytes, free_bytes,
        probe_error = ?reading.err(),
        "Metal speech memory admission refused"
    );
    Err(MemoryRefusal {
        needed_bytes,
        free_bytes,
    })
}

/// Estimate graph scratch from the padded frame count; Metal does not expose
/// MPSGraph's internal allocation sizes before execution.
pub(crate) fn graph_allowance(
    measured_peak: u64,
    resident: u64,
    rung: usize,
    max_rung: usize,
) -> u64 {
    ((measured_peak - resident) * rung as u64)
        .div_ceil(max_rung as u64)
        .max(MIN_GRAPH_ALLOWANCE_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_memory_admission_fails_closed_when_reading_is_unavailable() {
        let refusal = require("metal", 12, || Err(io::Error::other("probe failed"))).unwrap_err();
        let error = EngineError::from(refusal);
        assert_eq!(error.stage, EngineErrorStage::DeviceMemoryExhausted);
        assert_eq!(error.retry_after_ms, Some(30_000));
        assert!(error.safe_to_retry_same_request);
    }
}
