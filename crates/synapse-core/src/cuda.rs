use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{worker_engine_names::CUDA_WORKER_ENGINE, EngineIdentity};

/// The stable engine name used by the module and every owned-CUDA record.
pub const OWNED_CUDA_ENGINE: &str = CUDA_WORKER_ENGINE;
/// Names the backend in fingerprints. The worker also carries ready-made code.
pub const OWNED_CUDA_BACKEND: &str = "cuda-ptx";
pub const OWNED_CUDA_PTX_VIRTUAL_ARCH: &str = "compute_75";
pub const OWNED_CUDA_MINIMUM_DEVICE_CC: f32 =
    build_floor_integer(env!("SYNAPSE_CUDA_MIN_COMPUTE_MAJOR")) as f32
        + build_floor_integer(env!("SYNAPSE_CUDA_MIN_COMPUTE_MINOR")) as f32 / 10.0;
pub const OWNED_CUDA_MINIMUM_DRIVER_API: u32 =
    build_floor_integer(env!("SYNAPSE_CUDA_MIN_DRIVER_API"));

/// The driver version named in the identity, and so in fingerprints and stored
/// lanes. It stays as it was when those were fixed: accepting older drivers, as
/// [`OWNED_CUDA_MINIMUM_DRIVER_API`] may, changes no result.
pub const OWNED_CUDA_IDENTITY_DRIVER_API: u32 = 13_020;

// The build script validates JSON and agreement across every CUDA profile.
// This conversion only reads its decimal environment values, keeping the
// public numeric constants usable in const contexts without reading JSON again.
const fn build_floor_integer(value: &str) -> u32 {
    let bytes = value.as_bytes();
    assert!(!bytes.is_empty(), "empty build floor integer");
    let mut number = 0u32;
    let mut i = 0;
    while i < bytes.len() {
        assert!(
            bytes[i] >= b'0' && bytes[i] <= b'9',
            "invalid build floor integer"
        );
        number = match number.checked_mul(10) {
            Some(n) => n,
            None => panic!("build floor integer overflow"),
        };
        number = match number.checked_add((bytes[i] - b'0') as u32) {
            Some(n) => n,
            None => panic!("build floor integer overflow"),
        };
        i += 1;
    }
    number
}
pub const OWNED_CUDA_IDENTITY_REVISION: &str = "owned-cuda-identity-v1";
pub const MACHINE_PROFILE_HASH_REVISION: &str = "machine-profile-v2";

/// Hardware values observed by the capability probe before an owned worker is
/// created. Keeping the observed values separate from the package floor makes
/// below-floor refusal evidence auditable and deterministic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CudaMachineInfo {
    pub driver_api: u32,
    pub compute_capability: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packaging_driver: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaUnsupportedReason {
    DriverApiBelowFloor,
    ComputeCapabilityBelowFloor,
    HardwareUnavailable,
}

impl CudaUnsupportedReason {
    pub const fn code(self) -> &'static str {
        match self {
            Self::DriverApiBelowFloor => "cuda_driver_too_old",
            Self::ComputeCapabilityBelowFloor => "cuda_compute_capability_too_low",
            Self::HardwareUnavailable => "cuda_no_driver",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CudaFloorDecision {
    Supported {
        observed: CudaMachineInfo,
    },
    Unsupported {
        reason: CudaUnsupportedReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        observed: Option<CudaMachineInfo>,
    },
}

impl CudaFloorDecision {
    #[must_use]
    pub fn is_supported(&self) -> bool {
        matches!(self, Self::Supported { .. })
    }

    #[must_use]
    pub fn refusal_code(&self) -> Option<&'static str> {
        match self {
            Self::Supported { .. } => None,
            Self::Unsupported { reason, .. } => Some(reason.code()),
        }
    }
}

/// Apply both hardware predicates. A worker must not be spawned before this
/// function returns `Supported`.
#[must_use]
pub fn evaluate_cuda_floor(
    driver_api: u32,
    compute_major: u32,
    compute_minor: u32,
    packaging_driver: Option<String>,
) -> CudaFloorDecision {
    let observed = CudaMachineInfo {
        driver_api,
        compute_capability: compute_major as f32 + (compute_minor as f32 / 10.0),
        packaging_driver,
    };
    if driver_api < OWNED_CUDA_MINIMUM_DRIVER_API {
        return CudaFloorDecision::Unsupported {
            reason: CudaUnsupportedReason::DriverApiBelowFloor,
            observed: Some(observed),
        };
    }
    if observed.compute_capability < OWNED_CUDA_MINIMUM_DEVICE_CC {
        return CudaFloorDecision::Unsupported {
            reason: CudaUnsupportedReason::ComputeCapabilityBelowFloor,
            observed: Some(observed),
        };
    }
    CudaFloorDecision::Supported { observed }
}

/// Build the immutable identity carried in manifests, fingerprints, and the
/// worker handshake. The stable model family and dtype remain separate from
/// the backend so two CUDA cells cannot be mistaken for an in-process lane.
#[must_use]
pub fn owned_cuda_engine_identity(
    family: &str,
    dtype: &str,
    kernel_revision: &str,
) -> EngineIdentity {
    let mut build_flags = BTreeMap::new();
    build_flags.insert("backend".to_string(), OWNED_CUDA_BACKEND.to_string());
    build_flags.insert("family".to_string(), family.to_string());
    build_flags.insert("dtype".to_string(), dtype.to_string());
    build_flags.insert("kernel_revision".to_string(), kernel_revision.to_string());
    build_flags.insert(
        "ptx_virtual_arch".to_string(),
        OWNED_CUDA_PTX_VIRTUAL_ARCH.to_string(),
    );
    build_flags.insert("minimum_device_cc".to_string(), "7.5".to_string());
    build_flags.insert(
        "minimum_cuda_driver_api".to_string(),
        OWNED_CUDA_IDENTITY_DRIVER_API.to_string(),
    );
    build_flags.insert("risk_class".to_string(), "abort_capable".to_string());
    build_flags.insert(
        "identity_revision".to_string(),
        OWNED_CUDA_IDENTITY_REVISION.to_string(),
    );
    EngineIdentity {
        engine: CUDA_WORKER_ENGINE.to_string(),
        version: kernel_revision.to_string(),
        build_flags,
    }
}

/// Sanitize an engine identifier for generic environment-variable construction.
/// The compatibility exception for llama is intentionally handled by the two
/// explicit helper branches below, not by a second ad-hoc sanitizer.
#[must_use]
pub fn sanitize_engine_env_component(engine: &str) -> String {
    engine
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

#[must_use]
pub fn worker_binary_env_var(engine: &str) -> String {
    if engine == "llama" {
        "SYNAPSE_LLAMA_WORKER_BIN".to_string()
    } else {
        format!(
            "SYNAPSE_{}_WORKER_BIN",
            sanitize_engine_env_component(engine)
        )
    }
}

#[must_use]
pub fn worker_runtime_dir_env_var(engine: &str) -> String {
    if engine == "llama" {
        "SYNAPSE_LLAMA_WORKER_RUNTIME_DIR".to_string()
    } else {
        format!(
            "SYNAPSE_{}_WORKER_RUNTIME_DIR",
            sanitize_engine_env_component(engine)
        )
    }
}

#[must_use]
pub fn revisioned_machine_profile_hash(stable_profile_bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(MACHINE_PROFILE_HASH_REVISION.as_bytes());
    hasher.update([0]);
    hasher.update(stable_profile_bytes);
    hex::encode(hasher.finalize())
}

/// Whether NVIDIA's driver is on this computer, answered from files alone.
/// `ck setup` leaves the CUDA worker out by the same test, so on a computer
/// without the driver it isn't missing. The CUDA worker loads just these files.
pub fn nvidia_driver_installed() -> bool {
    #[cfg(target_os = "linux")]
    {
        // The list of libraries that the system's loader finds by name.
        std::fs::read("/etc/ld.so.cache").is_ok_and(|cache| lists_cuda_driver(&cache))
            || std::path::Path::new("/usr/lib/wsl/lib/libcuda.so.1").exists()
    }
    #[cfg(windows)]
    {
        std::env::var_os("SystemRoot").is_some_and(|root| {
            std::path::Path::new(&root)
                .join("System32")
                .join("nvcuda.dll")
                .is_file()
        })
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        false
    }
}

#[cfg(any(target_os = "linux", test))]
fn lists_cuda_driver(cache: &[u8]) -> bool {
    const NAME: &[u8] = b"libcuda.so.1\0";
    cache.windows(NAME.len()).any(|bytes| bytes == NAME)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_rejects_driver_boundary_and_accepts_it_at_the_floor() {
        assert_eq!(
            evaluate_cuda_floor(12090, 7, 5, None).refusal_code(),
            Some("cuda_driver_too_old")
        );
        assert!(evaluate_cuda_floor(13000, 7, 5, None).is_supported());
    }

    #[test]
    fn floor_rejects_compute_boundary_and_accepts_above_it() {
        assert_eq!(
            evaluate_cuda_floor(13000, 7, 4, None).refusal_code(),
            Some("cuda_compute_capability_too_low")
        );
        assert!(evaluate_cuda_floor(13000, 7, 5, None).is_supported());
        assert!(evaluate_cuda_floor(13000, 8, 0, None).is_supported());
    }

    #[test]
    fn identity_is_canonical_and_contains_distribution_floor() {
        let identity = owned_cuda_engine_identity("qwen3", "f16", "kernel-v1");
        assert_eq!(identity.engine, OWNED_CUDA_ENGINE);
        assert_eq!(identity.build_flags["backend"], OWNED_CUDA_BACKEND);
        assert_eq!(identity.build_flags["ptx_virtual_arch"], "compute_75");
        assert_eq!(identity.build_flags["minimum_device_cc"], "7.5");
        assert_eq!(identity.build_flags["minimum_cuda_driver_api"], "13020");
        assert_eq!(identity.build_flags["risk_class"], "abort_capable");
    }

    #[test]
    fn environment_names_sanitize_every_non_alphanumeric_character() {
        assert_eq!(
            sanitize_engine_env_component("owned-cuda.v1/ptx"),
            "OWNED_CUDA_V1_PTX"
        );
        assert_eq!(
            worker_binary_env_var("owned-cuda"),
            "SYNAPSE_OWNED_CUDA_WORKER_BIN"
        );
        assert_eq!(
            worker_runtime_dir_env_var("owned-cuda"),
            "SYNAPSE_OWNED_CUDA_WORKER_RUNTIME_DIR"
        );
        assert_eq!(worker_binary_env_var("llama"), "SYNAPSE_LLAMA_WORKER_BIN");
        assert_eq!(
            worker_runtime_dir_env_var("llama"),
            "SYNAPSE_LLAMA_WORKER_RUNTIME_DIR"
        );
    }

    #[test]
    fn the_loaders_list_names_the_driver_only_by_its_whole_name() {
        assert!(lists_cuda_driver(
            b"libc.so.6\0/lib/libc.so.6\0libcuda.so.1\0/usr/lib/libcuda.so.1\0"
        ));
        for without in [
            &b"libc.so.6\0/lib/libc.so.6\0"[..],
            b"libcuda.so\0/usr/lib/libcuda.so\0libcuda.so.10\0",
            b"",
        ] {
            assert!(!lists_cuda_driver(without));
        }
    }

    #[test]
    fn revisioned_hash_changes_when_revision_changes() {
        let first = revisioned_machine_profile_hash(b"profile");
        assert_eq!(first, revisioned_machine_profile_hash(b"profile"));
        assert_ne!(first, hex::encode(Sha256::digest(b"profile")));
    }
}
