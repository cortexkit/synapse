//! Qwen3-ASR release lanes use quantized artifacts, not Parakeet conversion profiles.

use serde::{Deserialize, Serialize};
use synapse_core::{AsrLoadArtifact, AsrLoadManifest, Fingerprint};

use super::{Catalog, CatalogBackend, CatalogEntry, CatalogError};

pub(crate) mod host;
pub(crate) use host::ensure_host;

pub(crate) const MODEL: &str = "qwen3-asr-1.7b";
const PARAKEET: &str = "parakeet-tdt-0.6b-v3";
const WEIGHTS_BYTES: u64 = 3_085_573_840;
const MEMORY_BUCKET: u64 = 256 * 1024 * 1024;
const LINEAGE: &str = "sha256:4ea013542ae50902a197fe07413f830a81b7df6b5c3388d283491a5be4e40a08";

pub(super) const fn frozen_backend(
    backend: &'static str,
    engine: &'static str,
    profile: &'static str,
    execution: &'static str,
) -> super::FrozenBackend {
    super::FrozenBackend {
        backend,
        engine,
        profile: Some(profile),
        family: "qwen3-asr",
        dtype: "q8_0",
        execution,
        attention_units: None,
        max_tokens: None,
        pooling: None,
        normalize: None,
        dims: None,
        max_duration_ms: Some(600_000),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Declaration {
    pub revision: String,
    pub companion: String,
    pub q8_0_digest: String,
    pub f16_digest: String,
    pub lineage_digest: String,
    pub resident_device: MemoryBound,
    pub peak_device: MemoryBound,
    pub resident_host: MemoryBound,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_host: Option<MemoryBound>,
    pub derivation_peak_host_bytes: u64,
    pub derivation_wall_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MemoryBound {
    pub measured_bytes: u64,
    pub bound_bytes: u64,
}

impl MemoryBound {
    fn valid(&self) -> bool {
        self.measured_bytes > 0
            && u128::from(self.bound_bytes)
                == (115 * u128::from(self.measured_bytes)).div_ceil(100 * u128::from(MEMORY_BUCKET))
                    * u128::from(MEMORY_BUCKET)
    }
}

impl Declaration {
    pub(crate) fn load_manifest(&self) -> AsrLoadManifest {
        let artifact = |path: &str, digest: &str| AsrLoadArtifact {
            path: path.into(),
            digest: digest.into(),
        };
        AsrLoadManifest {
            q8_0: artifact("weights.q8_0", &self.q8_0_digest),
            tensor_index: artifact("lineage.json", &self.lineage_digest),
            f16: artifact("remaining.f16.safetensors", &self.f16_digest),
        }
    }

    pub(crate) fn fingerprint(&self, backend: &CatalogBackend) -> Fingerprint {
        let signature = serde_json::json!([
            "synapse-qwen3-asr-lane-v1",
            backend.profile,
            self.revision,
            self.q8_0_digest,
            self.f16_digest,
            self.lineage_digest,
            synapse_speech::qwen::FRONTEND_REVISION,
            backend.max_duration_ms,
        ]);
        Fingerprint(crate::sha256_hex(
            &serde_json::to_vec(&signature).expect("lane signature"),
        ))
    }
}

pub(super) fn validate_backend(
    id: &str,
    task: &str,
    row: &CatalogBackend,
) -> Result<(), CatalogError> {
    let invalid = |field, value: &str| CatalogError::InvalidBackendField {
        id: id.into(),
        backend: row.backend.clone(),
        field,
        value: value.into(),
    };
    let profile = row
        .profile
        .as_deref()
        .ok_or_else(|| CatalogError::MissingBackendField {
            id: id.into(),
            backend: row.backend.clone(),
            field: "profile",
        })?;
    let asr = row
        .asr
        .as_ref()
        .ok_or_else(|| CatalogError::MissingBackendField {
            id: id.into(),
            backend: row.backend.clone(),
            field: "asr",
        })?;
    if id != MODEL
        || task != "transcribe"
        || row.family.as_deref() != Some("qwen3-asr")
        || !matches!(row.backend.as_str(), "metal" | "cuda" | "vulkan")
        || row.engine != format!("owned-{}", row.backend)
        || profile != format!("{MODEL}.{}", row.engine)
        || row.dtype.as_deref() != Some("q8_0")
    {
        return Err(invalid("profile", profile));
    }
    if row.execution.as_deref()
        != Some(if row.backend == "metal" {
            "explicit"
        } else {
            "supervised"
        })
        || row.variant.is_some()
        || row.preferred
        || row.attention_units.is_some()
        || row.max_tokens.is_some()
        || row.pooling.is_some()
        || row.normalize.is_some()
        || row.dims.is_some()
        || !matches!(row.max_duration_ms, Some(1..=600_000))
        || row
            .certified_max_duration_ms
            .is_some_and(|n| n == 0 || Some(n) > row.max_duration_ms)
    {
        return Err(invalid(
            "asr",
            "Qwen3-ASR backend parameters disagree with the engine",
        ));
    }
    if asr.companion != PARAKEET
        || asr.revision.is_empty()
        || asr.lineage_digest != LINEAGE
        || ![&asr.q8_0_digest, &asr.f16_digest].into_iter().all(|d| {
            d.strip_prefix("sha256:")
                .is_some_and(|d| super::is_lower_hex(d, 64))
        })
    {
        return Err(invalid(
            "asr",
            "Qwen3-ASR companion, revision or artifact pin is invalid",
        ));
    }
    if !asr.resident_device.valid()
        || !asr.peak_device.valid()
        || !asr.resident_host.valid()
        || asr.resident_device.bound_bytes < WEIGHTS_BYTES
        || asr.resident_device.measured_bytes > asr.peak_device.measured_bytes
        || asr.peak_host.as_ref().is_some_and(|bound| {
            !bound.valid() || bound.measured_bytes < asr.resident_host.measured_bytes
        })
        || asr.derivation_peak_host_bytes == 0
        || asr.derivation_wall_ms == 0
    {
        return Err(invalid(
            "asr",
            "Qwen3-ASR memory declarations are inconsistent",
        ));
    }
    if asr.fingerprint(row).0 != row.fingerprint {
        return Err(invalid(
            "fingerprint",
            "Qwen3-ASR fingerprint differs from its lane declaration",
        ));
    }
    Ok(())
}

pub(super) fn validate_companions(
    catalog: &Catalog,
    entry: &CatalogEntry,
) -> Result<(), CatalogError> {
    if entry.backends.iter().any(|backend| backend.asr.is_some()) {
        let valid = entry.languages.as_ref().is_some_and(|languages| {
            !languages.is_empty()
                && languages.iter().all(|language| {
                    synapse_speech::qwen::LANGUAGES
                        .iter()
                        .any(|(code, _)| *code == language)
                })
        });
        if !valid {
            return Err(CatalogError::SelfCheckShape {
                id: entry.id.clone(),
                reason: "languages must list known Qwen3-ASR language codes".into(),
            });
        }
    }
    for backend in &entry.backends {
        let Some(asr) = &backend.asr else { continue };
        let compatible = catalog
            .entry(&asr.companion)
            .filter(|entry| entry.task == "transcribe")
            .and_then(|entry| entry.backend(&backend.backend))
            .is_some_and(|companion| companion.family.as_deref() == Some("parakeet-tdt"));
        if !compatible {
            return Err(CatalogError::InvalidBackendField {
                id: entry.id.clone(),
                backend: backend.backend.clone(),
                field: "companion",
                value: "expected a Parakeet lane of the same backend for optional word times"
                    .into(),
            });
        }
    }
    Ok(())
}

pub(super) fn validate_source_pins(
    entry: &CatalogEntry,
    backend: &CatalogBackend,
) -> Result<(), CatalogError> {
    let invalid = |reason| CatalogError::SelfCheckShape {
        id: entry.id.clone(),
        reason,
    };
    super::package::validate_source_pins(entry, backend).map_err(|error| invalid(error.message))?;
    let manifest =
        synapse_parity::manifest::compiled().map_err(|error| invalid(error.to_string()))?;
    let pins = &manifest.json["models"][MODEL]["derived_artifacts"];
    let asr = backend.asr.as_ref().expect("validated ASR declaration");
    if pins["q8_0_digest"] != asr.q8_0_digest || pins["f16_digest"] != asr.f16_digest {
        return Err(invalid("ASR artifacts differ from parity pins".into()));
    }
    Ok(())
}
