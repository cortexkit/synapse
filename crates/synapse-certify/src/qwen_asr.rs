//! Release record for the Qwen3-ASR quantized transcribe class.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use synapse_parity::qwen_asr_certification::{
    self as parity, Direct, Limits, Memory, Served, Voice,
};

use crate::{refuse, Artifact, Catalog, Result};

pub const SCHEMA: u32 = 4;
pub const ROWS: [&str; 7] = [
    "metal-m5",
    "cuda-linux-nvidia",
    "cuda-windows-nvidia",
    "vulkan-linux-nvidia",
    "vulkan-windows-nvidia",
    "vulkan-linux-amd",
    "vulkan-windows-amd",
];

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub schema: u32,
    pub row_id: String,
    pub source_commit: String,
    pub machine: Value,
    pub executed_artifacts: Vec<Artifact>,
    pub model: String,
    pub lane_id: String,
    pub operation: String,
    pub family: String,
    pub precision_class: String,
    pub fingerprint: String,
    pub engine_revision: String,
    pub quant_profile_sha256: String,
    pub teacher_sha256: String,
    pub corpus_sha256: String,
    pub served: Served,
    pub direct: Direct,
    pub memory: Memory,
    pub owner_voice: Option<Voice>,
}

pub struct Pin {
    pub lane_id: String,
    pub fingerprint: String,
    pub engine_revision: String,
    pub limits: Limits,
}

pub fn reference_sha256() -> Result<String> {
    crate::self_check::source_index()?
        .as_object()
        .into_iter()
        .flatten()
        .map(|(_, v)| v)
        .find(|v| v["model"] == parity::MODEL)
        .and_then(|v| v["sha256"].as_str())
        .map(str::to_owned)
        .ok_or_else(|| refuse("missing embedded ASR reference index"))
}

pub fn validate_machine(row: &str, machine: &Value) -> Result<()> {
    let gpu = &machine["gpu"];
    let digest = if row == "metal-m5" {
        &machine["platform_uuid_sha256"]
    } else {
        &gpu["uuid_sha256"]
    };
    if machine.get("platform_uuid").is_some()
        || gpu.get("uuid").is_some()
        || !digest.as_str().is_some_and(|s| crate::hex(s, 64))
    {
        return Err(refuse("invalid Qwen3-ASR hardware identity"));
    }
    if row != "metal-m5" {
        let vendor = gpu["vendor_id"].as_u64().or_else(|| {
            u64::from_str_radix(gpu["vendor_id"].as_str()?.strip_prefix("0x")?, 16).ok()
        });
        let expected = if row.ends_with("-amd") {
            0x1002
        } else {
            0x10de
        };
        if vendor != Some(expected) {
            return Err(refuse("Qwen3-ASR GPU does not match the certification row"));
        }
    }
    Ok(())
}

pub fn pin(row: &str) -> Result<Pin> {
    if !ROWS.contains(&row) {
        return Err(refuse("undeclared Qwen3-ASR release row"));
    }
    let backend = crate::row_backend(row).ok_or_else(|| refuse("unknown row"))?;
    let catalog: Value =
        serde_json::from_str(include_str!("../../synapse-module/src/catalog/models.json"))
            .map_err(|e| refuse(e.to_string()))?;
    let lane = catalog["models"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m["id"] == parity::MODEL && m["task"] == "transcribe")
        .and_then(|m| m["backends"].as_array())
        .and_then(|lanes| {
            lanes
                .iter()
                .find(|l| l["backend"] == backend && l["dtype"] == "q8_0")
        })
        .ok_or_else(|| refuse("missing Qwen3-ASR catalog lane"))?;
    let text = |v: &Value| {
        v.as_str()
            .map(str::to_owned)
            .ok_or_else(|| refuse("missing Qwen3-ASR catalog identity"))
    };
    let count = |v: &Value| {
        v.as_u64()
            .filter(|n| *n > 0)
            .ok_or_else(|| refuse("missing Qwen3-ASR catalog limit"))
    };
    Ok(Pin {
        lane_id: format!("{}-{backend}", parity::MODEL),
        fingerprint: text(&lane["fingerprint"])?,
        engine_revision: text(&lane["asr"]["revision"])?,
        limits: Limits {
            duration_ms: count(&lane["max_duration_ms"])?,
            resident_device_bytes: count(&lane["asr"]["resident_device"]["bound_bytes"])?,
            resident_host_bytes: count(&lane["asr"]["resident_host"]["bound_bytes"])?,
            peak_device_bytes: count(&lane["asr"]["peak_device"]["bound_bytes"])?,
        },
    })
}

impl Record {
    pub fn path(&self, checkout: &Path) -> PathBuf {
        checkout
            .join("docs/evidence/certification")
            .join(&self.source_commit)
            .join(&self.row_id)
            .join(format!("{}.json", self.model))
    }

    /// Checks the claims and that the record ran exactly the programs in `assets`.
    pub fn validate(&self, assets: &Path, catalog: &Catalog) -> Result<()> {
        self.validate_claims(catalog)?;
        for a in &self.executed_artifacts {
            if crate::digest(assets, &a.file)? != a.sha256 {
                return Err(refuse(format!(
                    "executed artifact digest mismatch: {}",
                    a.file
                )));
            }
        }
        Ok(())
    }

    pub fn validate_claims(&self, catalog: &Catalog) -> Result<()> {
        let pin = pin(&self.row_id)?;
        let profile = parity::profile().map_err(|e| refuse(e.to_string()))?;
        if self.schema != SCHEMA
            || self.model != parity::MODEL
            || self.family != "qwen3-asr"
            || self.operation != "transcribe"
            || self.precision_class != "quantized"
            || !crate::hex(&self.source_commit, 40)
            || self.lane_id != pin.lane_id
            || self.fingerprint != pin.fingerprint
            || self.engine_revision != pin.engine_revision
            || self.quant_profile_sha256
                != synapse_parity::canonical::sha256_hex(parity::PROFILE_BYTES)
            || self.teacher_sha256 != profile["teacher_sha256"]
            || self.corpus_sha256 != parity::CORPUS_SHA256
            || catalog.tasks.get(&self.model).map(String::as_str) != Some("transcribe")
            || !crate::derive_cells(&catalog.lanes).iter().any(|c| {
                c.row_id == self.row_id
                    && c.model == self.model
                    && c.fingerprint == self.fingerprint
            })
        {
            return Err(refuse("Qwen3-ASR record identity mismatch"));
        }
        self.validate_measurements(&pin)?;
        let backend = crate::row_backend(&self.row_id).expect("validated row");
        validate_machine(&self.row_id, &self.machine)?;
        let worker = match backend {
            "cuda" => Some("ck-synapse-worker-cuda"),
            "vulkan" => Some("ck-synapse-worker-vulkan"),
            _ => None,
        };
        let (os_arch, suffix) = if self.row_id == "metal-m5" {
            ("darwin-arm64", "")
        } else if self.row_id.contains("-windows-") {
            ("windows-x64", ".exe")
        } else {
            ("linux-x64", "")
        };
        for role in std::iter::once("ck-synapse").chain(worker) {
            let file = format!("{os_arch}/{role}{suffix}");
            if self
                .executed_artifacts
                .iter()
                .filter(|a| a.role == role && a.file == file)
                .count()
                != 1
            {
                return Err(refuse(format!("missing executed artifact: {role}")));
            }
        }
        Ok(())
    }

    pub fn validate_measurements(&self, pin: &Pin) -> Result<()> {
        parity::validate(
            &self.served,
            &self.direct,
            &self.memory,
            self.owner_voice.as_ref(),
            matches!(
                self.row_id.as_str(),
                "metal-m5" | "cuda-windows-nvidia" | "vulkan-windows-nvidia"
            ),
            &pin.limits,
        )
        .map_err(|e| refuse(e.to_string()))
    }
}
