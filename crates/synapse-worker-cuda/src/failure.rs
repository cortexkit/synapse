//! Answers to a failed CUDA call.
//!
//! An `Err` from these functions ends the worker's session without a reply.
//! The host then starts a new process, which can use CUDA again, and counts
//! the crash, so that a GPU that keeps failing puts the lane to rest instead of
//! failing one request after another.

use anyhow::{Context, Result};
use synapse_core::{WorkerResponse, VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED};
use synapse_engine_cuda::CudaFailure;

use crate::error_response;

pub(crate) fn load_reply(req_id: String, failure: &CudaFailure) -> Result<WorkerResponse> {
    match failure {
        CudaFailure::OutOfMemory(message) => Ok(full_gpu(req_id, "load", message)),
        CudaFailure::ProcessUnusable(_) => end_session(failure, "load"),
    }
}

/// The answer to a recording. The module can unload the other speech model and
/// repeat the request, so it has to know that the GPU was full.
pub(crate) fn speech_reply(req_id: String, failure: &CudaFailure) -> Result<WorkerResponse> {
    match failure {
        CudaFailure::OutOfMemory(message) => Ok(full_gpu(req_id, "transcription", message)),
        CudaFailure::ProcessUnusable(_) => end_session(failure, "inference"),
    }
}

fn full_gpu(req_id: String, stage: &str, message: &str) -> WorkerResponse {
    eprintln!("CUDA {stage} ran out of GPU memory: {message}");
    error_response(
        Some(req_id),
        VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED,
        "the GPU has too little free memory for this model; close other programs that use it and try again",
    )
}

pub(crate) fn inference_reply(req_id: String, failure: &CudaFailure) -> Result<WorkerResponse> {
    match failure {
        CudaFailure::OutOfMemory(message) => {
            Ok(error_response(Some(req_id), "engine_crashed", message))
        }
        CudaFailure::ProcessUnusable(_) => end_session(failure, "inference"),
    }
}

fn end_session(failure: &CudaFailure, stage: &str) -> Result<WorkerResponse> {
    Err(failure.clone())
        .with_context(|| format!("CUDA can't be used again in this process after a failed {stage}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_gpu_memory_at_load_is_reported_as_such_and_never_as_a_bad_file() {
        let full = CudaFailure::OutOfMemory("cudaMalloc failed at a.cu:1: out of memory".into());
        assert!(
            matches!(load_reply("load".into(), &full).unwrap(), WorkerResponse::Err { code, .. }
            if code == VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED)
        );
        assert!(
            matches!(inference_reply("embed".into(), &full).unwrap(), WorkerResponse::Err { code, .. }
            if code == "engine_crashed")
        );
    }

    #[test]
    fn a_failure_that_breaks_cuda_ends_the_session_at_load_and_inference() {
        let lost = CudaFailure::ProcessUnusable("the launch timed out and was terminated".into());
        for reply in [
            load_reply("load".into(), &lost),
            inference_reply("embed".into(), &lost),
        ] {
            assert_eq!(reply.unwrap_err().downcast_ref(), Some(&lost));
        }
    }
}
