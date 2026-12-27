use super::{
    artifact_invalid_error, causes, now_ms, transcribe_host::TranscribeHostError, worker_host,
    WireOperationError,
};
use serde_json::json;
use synapse_core::{EngineError, EngineErrorStage, StableError};

// WorkerCrash denotes quarantine in the generic host. Ordinary transport
// failures use the operation's inference or load stage.
pub(super) fn worker_error_to_wire(
    error: EngineError,
    catalog_lane: Option<&str>,
) -> WireOperationError {
    if error.stage == EngineErrorStage::WorkerCrash {
        let until = error
            .retry_after_ms
            .map(|left| now_ms().saturating_add(left));
        let retry_after_ms = error
            .retry_after_ms
            .unwrap_or(worker_host::QUARANTINE_COOLDOWN.as_millis() as u64);
        let mut wire = WireOperationError::from_stable(
            StableError::engine_crashed(Some(retry_after_ms)),
            error.message,
        );
        wire.details = Some(match catalog_lane {
            Some(lane_id) => json!({ "lane_id": lane_id, "quarantined": true }),
            None => json!({ "quarantined": true }),
        });
        return wire.because(causes::model_resting(None, until));
    }
    engine_error_to_wire(error)
}

pub(super) fn engine_error_to_wire(error: EngineError) -> WireOperationError {
    if error.stage == EngineErrorStage::DeviceMemoryExhausted {
        return device_memory_exhausted(error.message, error.retry_after_ms);
    }
    if error.stage == EngineErrorStage::Load {
        return artifact_invalid_error(error.message);
    }
    WireOperationError::from_stable(
        StableError::engine_crashed(error.retry_after_ms),
        error.message,
    )
}

pub(crate) fn device_memory_exhausted(
    message: String,
    retry_after_ms: Option<u64>,
) -> WireOperationError {
    let mut wire =
        WireOperationError::from_stable(StableError::engine_crashed(retry_after_ms), message);
    wire.details = Some(json!({"reason": "device_memory_exhausted"}));
    wire
}

pub(crate) fn transcribe_worker_memory_error(
    error: &TranscribeHostError,
) -> Option<WireOperationError> {
    if let TranscribeHostError::Worker(
        worker @ worker_host::WorkerHostError::DeviceMemoryExhausted { .. },
    ) = error
    {
        return Some(
            engine_error_to_wire(worker.to_engine_error(EngineErrorStage::Load))
                .because(causes::memory_full(None, causes::Memory::Unspecified)),
        );
    }
    None
}

pub(super) fn transcribe_load_error_to_wire(error: TranscribeHostError) -> WireOperationError {
    if let Some(wire) = transcribe_worker_memory_error(&error) {
        return wire;
    }
    if let TranscribeHostError::StorageFull(message) = error {
        return crate::storage_full_error(None, message);
    }
    WireOperationError::from_stable(StableError::engine_crashed(Some(1000)), error.to_string())
}
