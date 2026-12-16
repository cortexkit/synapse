use super::{ane_residency, WorkerHost, WorkerHostError};
use synapse_core::{
    EngineError, EngineErrorStage, EngineRiskClass, WorkerResponse,
    VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED,
};

impl WorkerHost {
    pub(super) fn speech_memory_refusal(
        &self,
        response: &WorkerResponse,
    ) -> Option<WorkerHostError> {
        let WorkerResponse::Err {
            code,
            msg,
            memory_admission: Some(refusal),
            ..
        } = response
        else {
            return None;
        };
        if code != VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED {
            return None;
        }
        let lane = self
            .config
            .catalog_lane
            .as_deref()
            .unwrap_or(&self.config.worker_id);
        tracing::warn!(target: "media", lane_id = lane, needed_bytes = refusal.needed_bytes,
            free_bytes = refusal.free_bytes, "speech device memory admission refused");
        Some(WorkerHostError::DeviceMemoryExhausted {
            msg: msg.clone(),
            admission: true,
        })
    }

    pub(super) fn load_refusal(&self, response: WorkerResponse) -> WorkerHostError {
        if let Some(refusal) = self.speech_memory_refusal(&response) {
            return refusal;
        }
        let WorkerResponse::Err { code, msg, .. } = response else {
            unreachable!("load refusal requires a worker error");
        };
        if code == VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED {
            WorkerHostError::DeviceMemoryExhausted {
                msg,
                admission: false,
            }
        } else {
            WorkerHostError::WorkerErr { code, msg }
        }
    }
}

impl WorkerHostError {
    pub fn to_engine_error(&self, stage: EngineErrorStage) -> EngineError {
        EngineError {
            stage: match self {
                Self::Quarantined { .. } => EngineErrorStage::WorkerCrash,
                Self::DeviceMemoryExhausted { .. } => EngineErrorStage::DeviceMemoryExhausted,
                _ => stage,
            },
            risk_class: EngineRiskClass::AbortCapable,
            message: self.to_string(),
            retry_after_ms: match self {
                Self::WorkerErr { code, .. }
                    if code == ane_residency::ERR_ANE_RESOURCES_EXHAUSTED =>
                {
                    Some(ane_residency::ANE_RESOURCES_RETRY_AFTER_MS)
                }
                Self::Quarantined { retry_after_ms, .. } => *retry_after_ms,
                Self::DeviceMemoryExhausted {
                    admission: true, ..
                } => Some(synapse_core::engine::SPEECH_MEMORY_RETRY_AFTER_MS),
                Self::WorkerErr { .. } | Self::HelloRefused { .. } => None,
                _ => Some(250),
            },
            safe_to_retry_same_request: matches!(
                self,
                Self::EngineCrashed { .. }
                    | Self::DeviceMemoryExhausted { .. }
                    | Self::Quarantined {
                        retry_after_ms: Some(_),
                        ..
                    }
            ) || matches!(self, Self::WorkerErr {code, ..} if code == ane_residency::ERR_ANE_RESOURCES_EXHAUSTED),
        }
    }

    /// The typed code of a worker `ERR` or of a HELLO refusal.
    pub fn code(&self) -> Option<&str> {
        match self {
            Self::WorkerErr { code, .. } | Self::HelloRefused { code, .. } => Some(code),
            Self::DeviceMemoryExhausted { .. } => Some(VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED),
            _ => None,
        }
    }
}
