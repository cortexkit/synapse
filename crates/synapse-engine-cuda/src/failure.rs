//! What a failed CUDA call means for the process that made it.
//!
//! NVIDIA documents that after most errors (a GPU reset, a launch timeout, a
//! fault inside a kernel) every later CUDA call in the same process fails too,
//! until the process is started again. A refused memory allocation is the
//! exception: it leaves CUDA usable.

use std::{error::Error, fmt};

use synapse_core::{EngineError, EngineErrorStage};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaFailure {
    /// The GPU had no room. The process can go on and try again later.
    OutOfMemory(String),
    /// CUDA can't be used again in this process.
    ProcessUnusable(String),
}

impl fmt::Display for CudaFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::OutOfMemory(message) | Self::ProcessUnusable(message)) = self;
        f.write_str(message)
    }
}

impl Error for CudaFailure {}

/// `CUDA_ERROR_OUT_OF_MEMORY` and `cudaErrorMemoryAllocation`.
#[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
const OUT_OF_MEMORY: i32 = 2;

impl CudaFailure {
    /// A failed driver or runtime call that reported `status`.
    #[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
    pub(crate) fn from_status(status: i32, message: String) -> Self {
        if status == OUT_OF_MEMORY {
            Self::OutOfMemory(message)
        } else {
            Self::ProcessUnusable(message)
        }
    }

    /// The error a kernel source reported as text.
    ///
    /// Their checks of CUDA and cuBLAS calls write `<call> failed at
    /// <file>:<line>: <CUDA's text>` or `... with cuBLAS status <number>`.
    /// Their checks of our own arguments and state never contain ` failed at `;
    /// those say nothing about the GPU and stay ordinary errors. The kernel
    /// sources are pinned byte for byte, so the text is read here instead of
    /// adding a status to their interface.
    #[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
    pub(crate) fn from_native(message: String) -> anyhow::Error {
        if !message.contains(" failed at ") {
            return anyhow::anyhow!(message);
        }
        // `CUBLAS_STATUS_ALLOC_FAILED` is 3.
        if message.ends_with(": out of memory") || message.ends_with(" with cuBLAS status 3") {
            Self::OutOfMemory(message).into()
        } else {
            Self::ProcessUnusable(message).into()
        }
    }

    /// The stage that carries this failure through an [`EngineError`].
    #[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
    pub(crate) fn stage(&self) -> EngineErrorStage {
        match self {
            Self::OutOfMemory(_) => EngineErrorStage::DeviceMemoryExhausted,
            Self::ProcessUnusable(_) => EngineErrorStage::WorkerCrash,
        }
    }

    /// The CUDA failure behind an error of the embedding engine, if there is one.
    pub fn from_engine_error(error: &EngineError) -> Option<Self> {
        match error.stage {
            EngineErrorStage::DeviceMemoryExhausted => {
                Some(Self::OutOfMemory(error.message.clone()))
            }
            EngineErrorStage::WorkerCrash => Some(Self::ProcessUnusable(error.message.clone())),
            _ => None,
        }
    }
}

/// The hardware-check code for a driver call that failed before CUDA was in
/// use. `name` is the driver's own name for the status.
#[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
pub(crate) fn driver_check_code(status: i32, name: &str) -> String {
    match status {
        // A stub instead of the driver library, no GPU, or no GPU with that number.
        34 | 100 | 101 => "cuda_no_driver".into(),
        // The library is newer or older than the loaded kernel module. After a
        // driver update without a restart the driver reports one of these two:
        // CUDA_ERROR_SYSTEM_DRIVER_MISMATCH, or, because the newer library
        // tries its forward-compatible mode,
        // CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE.
        803 | 804 => "cuda_driver_mismatch".into(),
        _ => format!("cuda_probe_failed:{name}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_refused_allocation_leaves_cuda_usable() {
        assert!(matches!(
            CudaFailure::from_status(2, "cudaSetDevice".into()),
            CudaFailure::OutOfMemory(_)
        ));
        // cudaErrorLaunchTimeout, after Windows reset the GPU.
        assert!(matches!(
            CudaFailure::from_status(702, "cudaSetDevice".into()),
            CudaFailure::ProcessUnusable(_)
        ));
        let native = |text: &str| CudaFailure::from_native(text.into());
        for text in [
            "cudaMalloc(reinterpret_cast<void **>(&pointer), count * sizeof(T)) failed at src/port/cuda_family_common.cuh:73: out of memory",
            "cublasCreate(&blas) failed at src/port/cuda_parakeet.cu:169 with cuBLAS status 3",
        ] {
            assert_eq!(
                native(text).downcast_ref(),
                Some(&CudaFailure::OutOfMemory(text.into()))
            );
        }
        for text in [
            "cudaStreamSynchronize(stream) failed at src/port/cuda_qwen3.cu:560: the launch timed out and was terminated",
            "cublasLtMatmul(handle, plan.operation, &alpha, a, plan.a_layout, b, plan.b_layout, &beta, c, plan.c_layout, c, plan.c_layout, &plan.algorithm, workspace, plan.workspace_bytes, stream) failed at src/port/cuda_family_common.cuh:385 with cuBLAS status 13",
        ] {
            assert_eq!(
                native(text).downcast_ref(),
                Some(&CudaFailure::ProcessUnusable(text.into()))
            );
        }
        // A refused argument says nothing about the GPU.
        assert!(!native("ASR KV capacity exceeded").is::<CudaFailure>());
    }

    #[test]
    fn only_a_missing_driver_or_device_is_reported_as_missing() {
        assert_eq!(
            driver_check_code(100, "CUDA_ERROR_NO_DEVICE"),
            "cuda_no_driver"
        );
        assert_eq!(
            driver_check_code(803, "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH"),
            "cuda_driver_mismatch"
        );
        assert_eq!(
            driver_check_code(804, "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE"),
            "cuda_driver_mismatch"
        );
        assert_eq!(
            driver_check_code(999, "CUDA_ERROR_UNKNOWN"),
            "cuda_probe_failed:CUDA_ERROR_UNKNOWN"
        );
    }
}
