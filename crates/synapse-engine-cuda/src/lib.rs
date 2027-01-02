#![cfg_attr(
    not(all(feature = "cuda", not(target_os = "macos"))),
    forbid(unsafe_code)
)]

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use synapse_core::{
    checked_files::CheckedFiles, worker_engine_names::CUDA_WORKER_ENGINE, EmbedEngine, EngineError,
    EngineErrorStage, EngineIdentity, EngineRiskClass, LoadedModel, RuntimeConfig, TokenBatch,
    TokenIds, ValidatedArtifact, Vector, Vectors,
};

mod cuda;
mod failure;
mod layout;
pub mod manifest;
mod model;
pub mod qwen3_asr;
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
mod speech_memory;
pub mod transcribe;

#[cfg(all(feature = "cuda", windows))]
pub use cuda::load_only_beside_program;
pub use cuda::{driver_identity, load_math_libraries, probe_hardware_floor};
pub use failure::CudaFailure;

pub const ENGINE_VERSION: &str = "owned-cuda-v1";
/// A fixed part of the engine identity, named after the revision the kernels
/// were first ported from. It does not change when the source files change.
pub const KERNEL_REVISION: &str = "4d0ded67c30286fe2be37cc7413359ad745dd751";
pub const PTX_VIRTUAL_ARCH: &str = "compute_75";
pub const MINIMUM_CUDA_DRIVER_API: u32 = synapse_core::cuda::OWNED_CUDA_MINIMUM_DRIVER_API;
pub const RISK_CLASS: EngineRiskClass = EngineRiskClass::AbortCapable;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFamily {
    GteModernBert,
    Qwen3,
}

impl ModelFamily {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GteModernBert => "gte-modernbert",
            Self::Qwen3 => "qwen3-0.6b",
        }
    }

    pub fn parse(value: &str) -> Result<Self, CudaEngineError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "gte-modernbert" | "modernbert" => Ok(Self::GteModernBert),
            "qwen3" | "qwen3-0.6b" | "qwen3-embedding-0.6b" => Ok(Self::Qwen3),
            other => Err(CudaEngineError::UnsupportedFamily(other.to_owned())),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StorageDType {
    F16,
    F32,
}

impl StorageDType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    pub fn parse(value: &str) -> Result<Self, CudaEngineError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "f32" | "fp32" => Ok(Self::F32),
            other => Err(CudaEngineError::UnsupportedDType(other.to_owned())),
        }
    }
}

/// Resolved serving dtypes used by the v1 manifests.
#[must_use]
pub const fn resolved_storage_dtype(family: ModelFamily) -> StorageDType {
    match family {
        ModelFamily::GteModernBert | ModelFamily::Qwen3 => StorageDType::F16,
    }
}

pub const C2_STORAGE_DTYPE: StorageDType = StorageDType::F16;
pub const C3_STORAGE_DTYPE: StorageDType = StorageDType::F16;

#[must_use]
pub fn resolved_cell_id(family: ModelFamily) -> String {
    format!(
        "owned-cuda/{}/{}",
        family.as_str(),
        resolved_storage_dtype(family).as_str()
    )
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CudaBuildIdentity {
    pub backend: String,
    pub family: String,
    pub storage_dtype: String,
    pub kernel_revision: String,
    pub ptx_virtual_arch: String,
    pub minimum_device_cc: String,
    pub minimum_cuda_driver_api: u32,
    pub risk_class: EngineRiskClass,
}

#[must_use]
pub fn build_identity(family: ModelFamily, dtype: StorageDType) -> CudaBuildIdentity {
    CudaBuildIdentity {
        backend: "cuda-ptx".to_owned(),
        family: family.as_str().to_owned(),
        storage_dtype: dtype.as_str().to_owned(),
        kernel_revision: KERNEL_REVISION.to_owned(),
        ptx_virtual_arch: PTX_VIRTUAL_ARCH.to_owned(),
        minimum_device_cc: synapse_core::cuda::OWNED_CUDA_MINIMUM_DEVICE_CC.to_string(),
        minimum_cuda_driver_api: MINIMUM_CUDA_DRIVER_API,
        risk_class: RISK_CLASS,
    }
}

/// A hardware-floor reading taken before any owned-CUDA worker is spawned.
///
/// Carried separately from [`device_meets_floor`] so the caller can log or
/// refuse on the observed values rather than on a bare boolean.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HardwareFloorProbe {
    pub driver_api: u32,
    pub compute_major: u32,
    pub compute_minor: u32,
}

/// The GPU and the exact driver release that serves it.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DriverIdentity {
    pub device_name: String,
    pub driver_version: String,
}

/// Hardware-floor predicate used by capability probes before worker creation.
#[must_use]
pub fn device_meets_floor(driver_api: u32, compute_major: u32, compute_minor: u32) -> bool {
    manifest::default_floor().accepts(HardwareFloorProbe {
        driver_api,
        compute_major,
        compute_minor,
    })
}

#[derive(Debug, thiserror::Error)]
pub enum CudaEngineError {
    #[error("unsupported owned-cuda family '{0}'")]
    UnsupportedFamily(String),
    #[error("unsupported owned-cuda storage dtype '{0}'")]
    UnsupportedDType(String),
    #[error("owned-cuda is unavailable in this build")]
    Unavailable,
    #[error("owned-cuda model package: {0}")]
    InvalidPackage(String),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenizerPolicy {
    pub pad_token_id: u32,
    pub terminal_token_id: Option<u32>,
}

enum LoadedFamily {
    GteModernBert {
        model: model::ModernBertModel,
        context: cuda::ModernBertContext,
    },
    Qwen3 {
        model: model::Qwen3Model,
        context: cuda::Qwen3Context,
    },
}

pub struct OwnedCudaEmbedEngine {
    family: ModelFamily,
    dtype: StorageDType,
    graphs: bool,
    models: HashMap<String, Mutex<LoadedFamily>>,
    next_model: u64,
}

impl OwnedCudaEmbedEngine {
    #[must_use]
    pub fn new(family: ModelFamily, dtype: StorageDType) -> Self {
        Self {
            family,
            dtype,
            graphs: true,
            models: HashMap::new(),
            next_model: 0,
        }
    }

    #[must_use]
    pub fn serving(family: ModelFamily) -> Self {
        Self::new(family, resolved_storage_dtype(family))
    }

    #[must_use]
    pub const fn family(&self) -> ModelFamily {
        self.family
    }

    #[must_use]
    pub const fn storage_dtype(&self) -> StorageDType {
        self.dtype
    }

    pub fn set_graphs(&mut self, enabled: bool) {
        self.graphs = enabled;
    }

    #[must_use]
    pub fn dimensions(&self, model: &LoadedModel) -> Option<usize> {
        self.models.get(&model.model_id).and_then(|entry| {
            let entry = entry.lock().ok()?;
            Some(match &*entry {
                LoadedFamily::GteModernBert { model, .. } => model.hidden,
                LoadedFamily::Qwen3 { model, .. } => model.hidden,
            })
        })
    }

    #[must_use]
    pub fn tokenizer_policy(&self, model: &LoadedModel) -> Option<TokenizerPolicy> {
        self.models.get(&model.model_id).and_then(|entry| {
            let entry = entry.lock().ok()?;
            Some(match &*entry {
                LoadedFamily::GteModernBert { model, .. } => TokenizerPolicy {
                    pad_token_id: model.pad_token_id,
                    terminal_token_id: None,
                },
                LoadedFamily::Qwen3 { model, .. } => TokenizerPolicy {
                    pad_token_id: 0,
                    terminal_token_id: Some(model.eos_token_id()),
                },
            })
        })
    }

    fn error(stage: EngineErrorStage, message: impl Into<String>) -> EngineError {
        EngineError {
            stage,
            risk_class: RISK_CLASS,
            message: message.into(),
            retry_after_ms: None,
            safe_to_retry_same_request: matches!(stage, EngineErrorStage::Inference),
        }
    }

    /// Like [`Self::error`], but keep what a failed CUDA call means for this
    /// process (see [`CudaFailure`]).
    fn cuda_error(stage: EngineErrorStage, error: &anyhow::Error) -> EngineError {
        #[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
        let stage = error
            .downcast_ref::<CudaFailure>()
            .map_or(stage, CudaFailure::stage);
        Self::error(stage, error.to_string())
    }

    fn model_path(cfg: &RuntimeConfig) -> Result<PathBuf, EngineError> {
        cfg.values
            .get("model_path")
            .or_else(|| cfg.values.get("artifact_path"))
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| {
                Self::error(
                    EngineErrorStage::Load,
                    "owned-cuda requires model_path or artifact_path",
                )
            })
    }

    fn parse_graphs(cfg: &RuntimeConfig) -> Result<bool, EngineError> {
        cfg.values
            .get("cuda_graphs")
            .map_or(Ok(true), |value| match value.as_str() {
                "1" | "true" => Ok(true),
                "0" | "false" => Ok(false),
                other => Err(Self::error(
                    EngineErrorStage::Load,
                    format!("invalid cuda_graphs '{other}'"),
                )),
            })
    }

    fn load_cuda(&mut self, path: &Path, cfg: &RuntimeConfig) -> Result<LoadedModel, EngineError> {
        cuda::ensure_available()
            .map_err(|error| Self::cuda_error(EngineErrorStage::Load, &error))?;
        let profile = cfg
            .values
            .get("profile")
            .map(|id| {
                manifest::Profile::select(id, cfg.values.get("operation").map(String::as_str))
            })
            .transpose()
            .map_err(|e| Self::error(EngineErrorStage::Load, e.to_string()))?;
        let detected = if let Some(profile) = &profile {
            match profile.model["architecture"]["family"].as_str() {
                Some("modernbert") => ModelFamily::GteModernBert,
                Some("qwen3") => ModelFamily::Qwen3,
                _ => return Err(Self::error(EngineErrorStage::Load, "model_unsupported")),
            }
        } else {
            detect_family(path)
                .map_err(|error| Self::error(EngineErrorStage::Load, error.to_string()))?
        };
        if detected != self.family {
            return Err(Self::error(
                EngineErrorStage::Load,
                format!(
                    "configured family {} does not match detected family {}",
                    self.family.as_str(),
                    detected.as_str()
                ),
            ));
        }
        self.graphs = Self::parse_graphs(cfg)?;
        let loaded = match self.family {
            ModelFamily::GteModernBert => {
                let precision = precision(self.dtype);
                let (model, weights) =
                    model::ModernBertModel::load(path, profile.as_ref(), precision)
                        .map_err(|error| Self::error(EngineErrorStage::Load, error.to_string()))?;
                let context = cuda::ModernBertContext::new(self.graphs, precision)
                    .and_then(|mut context| context.load(&weights).map(|()| context))
                    .map_err(|error| Self::cuda_error(EngineErrorStage::Load, &error))?;
                LoadedFamily::GteModernBert { model, context }
            }
            ModelFamily::Qwen3 => {
                if self.dtype != StorageDType::F16 {
                    return Err(Self::error(
                        EngineErrorStage::Load,
                        "Qwen3 owned CUDA requires f16 storage",
                    ));
                }
                let (model, weights) = model::Qwen3Model::load(path, profile.as_ref())
                    .map_err(|error| Self::error(EngineErrorStage::Load, error.to_string()))?;
                let context = cuda::Qwen3Context::new(self.graphs, precision(self.dtype))
                    .and_then(|mut context| context.load(&weights).map(|()| context))
                    .map_err(|error| Self::cuda_error(EngineErrorStage::Load, &error))?;
                LoadedFamily::Qwen3 { model, context }
            }
        };
        let model_id = format!("owned-cuda:{}:{}", self.family.as_str(), self.next_model);
        self.next_model += 1;
        self.models.insert(model_id.clone(), Mutex::new(loaded));
        Ok(LoadedModel { model_id })
    }
}

impl EmbedEngine for OwnedCudaEmbedEngine {
    fn identity(&self) -> EngineIdentity {
        let build = build_identity(self.family, self.dtype);
        let mut build_flags = BTreeMap::new();
        build_flags.insert("backend".to_owned(), build.backend);
        build_flags.insert("family".to_owned(), build.family);
        build_flags.insert("storage_dtype".to_owned(), build.storage_dtype);
        build_flags.insert("kernel_revision".to_owned(), build.kernel_revision);
        build_flags.insert("ptx_virtual_arch".to_owned(), build.ptx_virtual_arch);
        build_flags.insert("minimum_device_cc".to_owned(), build.minimum_device_cc);
        build_flags.insert(
            "minimum_cuda_driver_api".to_owned(),
            build.minimum_cuda_driver_api.to_string(),
        );
        build_flags.insert("risk_class".to_owned(), "abort_capable".to_owned());
        EngineIdentity {
            engine: CUDA_WORKER_ENGINE.to_owned(),
            version: ENGINE_VERSION.to_owned(),
            build_flags,
        }
    }

    fn load(
        &mut self,
        artifact: &ValidatedArtifact,
        cfg: &RuntimeConfig,
    ) -> Result<LoadedModel, EngineError> {
        if artifact.format != "safetensors-package" {
            return Err(Self::error(
                EngineErrorStage::Load,
                format!(
                    "owned-cuda requires safetensors-package, got {}",
                    artifact.format
                ),
            ));
        }
        let path = Self::model_path(cfg)?;
        if let Some(id) = cfg.values.get("profile") {
            let profile =
                manifest::Profile::select(id, cfg.values.get("operation").map(String::as_str))
                    .map_err(|e| Self::error(EngineErrorStage::Load, e.to_string()))?;
            let envelope = manifest::floor_envelope_for_profile(probe_hardware_floor(), &profile);
            if envelope["status"] != "ok" {
                return Err(Self::error(
                    EngineErrorStage::Load,
                    envelope["code"].as_str().unwrap(),
                ));
            }
            let path = profile
                .validate_header(&path, &artifact.digest)
                .map_err(|e| Self::error(EngineErrorStage::Load, e.to_string()))?;
            profile
                .verify_package(&path, &CheckedFiles::from_load(&cfg.values))
                .map_err(|e| Self::error(EngineErrorStage::Load, e.to_string()))?;
            return self.load_cuda(&path, cfg);
        }
        if !artifact.digest.trim().is_empty() && path.is_file() {
            verify_digest(
                &path,
                &artifact.digest,
                &CheckedFiles::from_load(&cfg.values),
            )?;
        }
        self.load_cuda(&path, cfg)
    }

    fn embed_batch(
        &self,
        model_ref: &LoadedModel,
        batch: TokenBatch,
    ) -> Result<Vectors, EngineError> {
        if batch.items.is_empty() {
            return Ok(Vec::new());
        }
        let entry = self.models.get(&model_ref.model_id).ok_or_else(|| {
            Self::error(
                EngineErrorStage::Inference,
                format!("unknown owned-cuda model ref '{}'", model_ref.model_id),
            )
        })?;
        let mut entry = entry.lock().map_err(|_| {
            Self::error(
                EngineErrorStage::Inference,
                "owned-cuda model mutex was poisoned",
            )
        })?;
        let shared = match &*entry {
            LoadedFamily::GteModernBert { .. } => 0,
            LoadedFamily::Qwen3 { model, .. } => model.shared_beginning(&batch.items),
        };
        embed_in_groups(batch.items, shared, |rows| match &mut *entry {
            LoadedFamily::GteModernBert { model, context } => model.embed(context, rows),
            LoadedFamily::Qwen3 { model, context } => model.embed(context, rows, shared),
        })
        .map_err(|error| Self::cuda_error(EngineErrorStage::Inference, &error))
    }

    fn embed_one(&self, model: &LoadedModel, ids: TokenIds) -> Result<Vector, EngineError> {
        let mut vectors = self.embed_batch(model, TokenBatch { items: vec![ids] })?;
        vectors.pop().ok_or_else(|| {
            Self::error(EngineErrorStage::Inference, "owned-cuda returned no vector")
        })
    }

    fn unload(&mut self, model: &LoadedModel) {
        self.models.remove(&model.model_id);
    }
}

/// The most padded attention cells (rows x longest length squared) that one
/// forward of several rows may have: those of a single 4,096-token row. Their
/// scores take 512 MiB with 16 heads in f16. 16 rows of 1,024 tokens and 64 rows
/// of 512 just fit.
const MAX_PADDED_CELLS: usize = 4096 * 4096;

/// The work that attention does for this many cells of scores (length squared) is
/// that of all matrix products and norms for one row, as measured on an RTX 3060.
const CELLS_PER_ROW: usize = 1800;
/// What a forward costs however small it is, in rows.
const FORWARD_ROWS: usize = 256;

/// Cuts a batch into the groups of sequences that run together, as positions in the
/// caller's batch. All sequences begin with the same `shared` tokens.
///
/// Attention pads the sequences of a forward to its longest one and works on the
/// square of that length, so one long text among short ones would make all of them
/// cost as much as itself. Everything else sees real tokens only, but each forward
/// has to calculate the shared beginning again. So the sequences are cut, in the order
/// of their length, where the whole costs least. A single sequence always gets its
/// forward, whatever its length.
fn forward_groups(lengths: &[usize], shared: usize) -> Vec<Vec<usize>> {
    let mut positions: Vec<usize> = (0..lengths.len()).collect();
    // Stable, so sequences of equal length stay in the caller's order.
    positions.sort_by_key(|&position| std::cmp::Reverse(lengths[position]));
    // For the sequences from each one on: the least cost, and where its group ends.
    let mut best = vec![(0, 0); positions.len() + 1];
    for first in (0..positions.len()).rev() {
        let longest = lengths[positions[first]];
        let mut rows = shared;
        best[first].0 = usize::MAX;
        for end in first + 1..=positions.len() {
            let cells = (end - first) * longest.pow(2);
            if end > first + 1 && cells > MAX_PADDED_CELLS {
                break;
            }
            rows += lengths[positions[end - 1]] - shared;
            let cost = FORWARD_ROWS + rows + cells / CELLS_PER_ROW + best[end].0;
            if cost <= best[first].0 {
                best[first] = (cost, end);
            }
        }
    }
    let mut groups = Vec::new();
    let mut first = 0;
    while first < positions.len() {
        let end = best[first].1;
        groups.push(positions[first..end].to_vec());
        first = end;
    }
    groups
}

/// Runs `forward` once per group of `items` and returns the answers in the
/// caller's order. The first group that fails ends the call.
fn embed_in_groups(
    mut items: Vec<TokenIds>,
    shared: usize,
    mut forward: impl FnMut(&[TokenIds]) -> anyhow::Result<Vectors>,
) -> anyhow::Result<Vectors> {
    let lengths: Vec<usize> = items.iter().map(Vec::len).collect();
    let groups = forward_groups(&lengths, shared);
    if groups.len() == 1 {
        // Not sorted by length: a matrix product may round a row differently at
        // another place in the batch, and stored vectors came from this order.
        return forward(&items);
    }
    let mut answers = vec![Vec::new(); items.len()];
    for group in groups {
        let rows: Vec<TokenIds> = group
            .iter()
            .map(|&position| std::mem::take(&mut items[position]))
            .collect();
        let vectors = forward(&rows)?;
        anyhow::ensure!(
            vectors.len() == rows.len(),
            "owned-cuda returned {} vectors for {} rows",
            vectors.len(),
            rows.len()
        );
        for (position, vector) in group.into_iter().zip(vectors) {
            answers[position] = vector;
        }
    }
    Ok(answers)
}

fn precision(dtype: StorageDType) -> Precision {
    match dtype {
        StorageDType::F16 => Precision::F16,
        StorageDType::F32 => Precision::F32,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Precision {
    F16,
    F32,
}

impl Precision {
    /// How many bytes one value takes.
    pub(crate) const fn bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }
}

pub fn detect_family(model_path: impl AsRef<Path>) -> Result<ModelFamily, CudaEngineError> {
    let path = model_path.as_ref();
    let root = model::resolve_model_root(path)
        .map_err(|error| CudaEngineError::InvalidPackage(error.to_string()))?;
    let bytes = std::fs::read(root.join("config.json"))
        .map_err(|error| CudaEngineError::InvalidPackage(error.to_string()))?;
    let config: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| CudaEngineError::InvalidPackage(error.to_string()))?;
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    if model_type == "modernbert" {
        Ok(ModelFamily::GteModernBert)
    } else if model_type.starts_with("qwen3")
        || config
            .get("architectures")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|items| {
                items.iter().any(|item| {
                    item.as_str()
                        .is_some_and(|name| name.to_ascii_lowercase().contains("qwen3"))
                })
            })
    {
        Ok(ModelFamily::Qwen3)
    } else {
        Err(CudaEngineError::UnsupportedFamily(model_type.to_owned()))
    }
}

fn verify_digest(path: &Path, expected: &str, checked: &CheckedFiles) -> Result<(), EngineError> {
    let right = std::fs::File::open(path)
        .and_then(|mut file| checked.verify(&mut file, expected))
        .map_err(|error| OwnedCudaEmbedEngine::error(EngineErrorStage::Load, error.to_string()))?;
    if right {
        Ok(())
    } else {
        Err(OwnedCudaEmbedEngine::error(
            EngineErrorStage::Load,
            format!("artifact digest mismatch: expected {expected}"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_exposes_ptx_and_resolved_dtype() {
        let identity = build_identity(ModelFamily::Qwen3, C3_STORAGE_DTYPE);
        assert_eq!(identity.backend, "cuda-ptx");
        assert_eq!(identity.storage_dtype, "f16");
        assert_eq!(identity.ptx_virtual_arch, "compute_75");
        assert_eq!(identity.minimum_device_cc, "7.5");
        assert_eq!(identity.minimum_cuda_driver_api, 13_000);
    }

    #[test]
    fn floor_includes_driver_and_compute_capability_boundaries() {
        assert!(!device_meets_floor(12_090, 7, 5));
        assert!(!device_meets_floor(13_000, 7, 4));
        assert!(device_meets_floor(13_000, 7, 5));
        assert!(device_meets_floor(13_000, 8, 0));
    }

    #[test]
    fn engine_identity_separates_family_and_dtype() {
        let gte = OwnedCudaEmbedEngine::serving(ModelFamily::GteModernBert).identity();
        let gte_f32 =
            OwnedCudaEmbedEngine::new(ModelFamily::GteModernBert, StorageDType::F32).identity();
        let qwen = OwnedCudaEmbedEngine::serving(ModelFamily::Qwen3).identity();
        assert_ne!(gte.build_flags["family"], qwen.build_flags["family"]);
        assert_ne!(
            gte.build_flags["storage_dtype"],
            gte_f32.build_flags["storage_dtype"]
        );
        assert_eq!(gte.engine, "owned-cuda");
    }

    #[test]
    fn one_long_row_among_short_ones_runs_alone() {
        let mut lengths = vec![40; 16];
        lengths[5] = 4096;
        let short = (0..16).filter(|&position| position != 5).collect();
        assert_eq!(forward_groups(&lengths, 0), [vec![5], short]);
    }

    #[test]
    fn batches_up_to_the_padded_bound_stay_whole() {
        for (rows, length) in [(1, 4096), (16, 1024), (64, 512)] {
            let whole: Vec<usize> = (0..rows).collect();
            assert_eq!(forward_groups(&vec![length; rows], 0), [whole]);
            let split = forward_groups(&vec![length; rows + 1], 0);
            assert_eq!(split.iter().map(Vec::len).collect::<Vec<_>>(), [rows, 1]);
        }
    }

    #[test]
    fn a_batch_is_cut_where_padding_costs_more_than_another_forward() {
        // 2 x 700^2 cells are worth 544 rows, 20 x 700^2 more than 5,000.
        let lengths = [[700; 2].as_slice(), &[100; 18]].concat();
        let (long, short) = ((0..2).collect::<Vec<_>>(), (2..20).collect::<Vec<_>>());
        assert_eq!(forward_groups(&lengths, 0), [long, short]);
        let whole = [(0..20).collect::<Vec<_>>()];
        assert_eq!(forward_groups(&[100; 20], 0), whole);
        // Another forward would calculate the 90 shared tokens once more.
        let lengths = [[130; 2].as_slice(), &[100; 18]].concat();
        assert_eq!(forward_groups(&lengths, 90), whole);
    }

    #[test]
    fn a_row_above_the_padded_bound_still_runs() {
        assert_eq!(forward_groups(&[8192], 0), [[0]]);
        assert_eq!(forward_groups(&[7, 8192, 7], 0), [vec![1], vec![0, 2]]);
    }

    /// A stand-in for the model: each row's answer names its first token and
    /// the padded length and row count of the forward it ran in.
    fn traced(rows: &[TokenIds]) -> anyhow::Result<Vectors> {
        let longest = rows.iter().map(Vec::len).max().unwrap();
        Ok(rows
            .iter()
            .map(|ids| vec![ids[0] as f32, longest as f32, rows.len() as f32])
            .collect())
    }

    #[test]
    fn answers_of_a_split_batch_return_in_the_callers_order() {
        let items = [40, 4096, 30, 3000, 40]
            .iter()
            .zip(1..)
            .map(|(&length, first)| vec![first; length])
            .collect();
        assert_eq!(
            embed_in_groups(items, 0, traced).unwrap(),
            [
                [1., 40., 3.],
                [2., 4096., 1.],
                [3., 40., 3.],
                [4., 3000., 1.],
                [5., 40., 3.],
            ]
        );
    }

    #[test]
    fn a_batch_that_stays_whole_reaches_the_model_in_the_callers_row_order() {
        let items = vec![vec![1; 3], vec![2; 9], vec![3; 5]];
        let mut seen = Vec::new();
        embed_in_groups(items.clone(), 0, |rows| {
            seen.push(rows.to_vec());
            traced(rows)
        })
        .unwrap();
        assert_eq!(seen, [items]);
    }

    #[test]
    fn one_failed_group_fails_the_whole_batch() {
        let items = vec![vec![1; 40], vec![2; 4096]];
        let result = embed_in_groups(items, 0, |rows| {
            anyhow::ensure!(rows[0].len() == 4096, "short group failed");
            traced(rows)
        });
        assert_eq!(result.unwrap_err().to_string(), "short group failed");
    }

    #[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
    #[test]
    fn default_disabled_stub_refuses_load() {
        let mut engine = OwnedCudaEmbedEngine::serving(ModelFamily::GteModernBert);
        let mut config = RuntimeConfig::default();
        config
            .values
            .insert("model_path".into(), "unused.safetensors".into());
        let result = engine.load(
            &ValidatedArtifact {
                digest: String::new(),
                format: "safetensors-package".to_owned(),
            },
            &config,
        );
        assert!(result.unwrap_err().message.contains("cargo feature `cuda`"));
    }
}
