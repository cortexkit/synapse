#![cfg_attr(not(any(target_os = "macos", test)), forbid(unsafe_code))]

use std::collections::{BTreeMap, HashMap};
#[cfg(any(target_os = "macos", test))]
use std::env;
use std::path::Path;
#[cfg(target_os = "macos")]
use std::path::PathBuf;
#[cfg(target_os = "macos")]
use std::sync::{Arc, Mutex};
#[cfg(target_os = "macos")]
use std::time::Instant;

use serde::{Deserialize, Serialize};
use synapse_core::{
    EmbedEngine, EngineError, EngineErrorStage, EngineIdentity, EngineRiskClass, LoadedModel,
    RerankEngine, RerankRequest, RerankScores, RuntimeConfig, TokenBatch, TokenIds,
    ValidatedArtifact, Vector, Vectors,
};

mod catalog;
pub mod gpu_wake;
mod memory_relief;
#[cfg(target_os = "macos")]
mod metal_residency;
#[cfg(any(target_os = "macos", test))]
pub mod qwen3_asr;
// The tests that need no GPU also run where there is no Metal.
#[cfg(any(target_os = "macos", test))]
mod runtime;
#[cfg(target_os = "macos")]
mod speech_memory;
#[cfg(all(feature = "test-support", target_os = "macos"))]
mod token_capture_test_model;
pub mod transcribe;

pub use memory_relief::release_freed_memory;

pub const ENGINE_VERSION: &str = "owned-metal-v1";
// Names the numerical results of the graphs. It is part of the engine identity and so of
// every stored vector's fingerprint, which has to stay as it is for a released lane:
// a graph with other results is a new lane. Raising this doesn't invalidate compiled
// graphs in the package cache; `PACKAGE_REVISION` does.
pub const GRAPH_REVISION: u32 = 4;
// Graph revision of the f16 ModernBERT graph whose weight projections (QKV, attention
// output, MLP) multiply in f16. Only lanes that opt in with `projection_dtype = f16`
// build it; every other lane keeps the revision-4 graph, which widens those
// projections to f32.
const F16_PROJECTION_GRAPH_REVISION: u32 = 5;
const F16_ATTENTION_GRAPH_REVISION: u32 = 6;
/// Runtime config key that selects the ModernBERT weight-projection precision.
pub const PROJECTION_DTYPE_CONFIG_KEY: &str = "projection_dtype";
/// Runtime config key that selects the precision of fused ModernBERT attention.
pub const FUSED_ATTENTION_DTYPE_CONFIG_KEY: &str = "fused_attention_dtype";
pub const BUCKET_POLICY_VERSION: u32 = 2;
pub const DEFAULT_ATTENTION_UNITS: usize = 4_000_000;
#[cfg(target_os = "macos")]
const MAX_SEQUENCE_BUCKETS: usize = 18;
#[cfg(target_os = "macos")]
const MAX_CACHED_BUCKET_SHAPES: usize = 36;
#[cfg(any(target_os = "macos", test))]
const EMBED_PROFILE_ENV: &str = "SYNAPSE_EMBED_PROFILE";

#[cfg(any(target_os = "macos", test))]
pub(crate) fn embed_profile_enabled() -> bool {
    env::var_os(EMBED_PROFILE_ENV).is_some_and(|value| value.to_string_lossy() != "0")
}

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

    pub fn parse(value: &str) -> Result<Self, OwnedEngineError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "gte-modernbert" | "modernbert" => Ok(Self::GteModernBert),
            "qwen3" | "qwen3-0.6b" | "qwen3-embedding-0.6b" => Ok(Self::Qwen3),
            other => Err(OwnedEngineError::UnsupportedFamily(other.to_string())),
        }
    }

    #[must_use]
    pub const fn recommended_dtype(self) -> OwnedDType {
        match self {
            Self::Qwen3 => OwnedDType::F16,
            Self::GteModernBert => OwnedDType::F32,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OwnedDType {
    F16,
    F32,
}

impl OwnedDType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    pub fn parse(value: &str) -> Result<Self, OwnedEngineError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "f32" | "fp32" => Ok(Self::F32),
            other => Err(OwnedEngineError::UnsupportedDType(other.to_string())),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenizerPolicy {
    pub add_special_tokens: bool,
    pub pad_token_id: u32,
    pub terminal_token_id: Option<u32>,
}

#[derive(Debug, thiserror::Error)]
pub enum OwnedEngineError {
    #[error("unsupported owned-metal family '{0}'")]
    UnsupportedFamily(String),
    #[error("unsupported owned-metal dtype '{0}'")]
    UnsupportedDType(String),
    #[error("owned-metal is available only on macOS")]
    UnsupportedPlatform,
    #[error("owned-metal model package: {0}")]
    InvalidPackage(String),
}

pub fn detect_family(model_dir: impl AsRef<Path>) -> Result<ModelFamily, OwnedEngineError> {
    let config = read_model_config(model_dir.as_ref())?;
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    if model_type == "modernbert" {
        Ok(ModelFamily::GteModernBert)
    } else if model_type.starts_with("qwen3") {
        Ok(ModelFamily::Qwen3)
    } else {
        Err(OwnedEngineError::UnsupportedFamily(model_type.to_string()))
    }
}

fn read_model_config(model_dir: &Path) -> Result<serde_json::Value, OwnedEngineError> {
    let root = if model_dir.is_dir() {
        model_dir
    } else {
        model_dir.parent().unwrap_or_else(|| Path::new("."))
    };
    let config_path = root.join("config.json");
    let bytes = std::fs::read(&config_path).map_err(|error| {
        OwnedEngineError::InvalidPackage(format!("read {}: {error}", config_path.display()))
    })?;
    serde_json::from_slice(&bytes).map_err(|error| {
        OwnedEngineError::InvalidPackage(format!("parse {}: {error}", config_path.display()))
    })
}

/// Precision of ModernBERT's weight-projection matmuls (QKV, attention output, MLP).
///
/// `F32` widens both f16 operands to f32 and narrows the product: the graph every
/// existing lane was certified on. `F16` multiplies in f16, about 2x faster on
/// Apple GPUs, with a different numeric result. It is an explicit opt-in, never
/// implied by family and dtype, so a lane's fingerprint only moves when its
/// configuration asks for the new graph.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ProjectionDtype {
    #[default]
    F32,
    F16,
}

impl ProjectionDtype {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    /// Reads the projection precision from a runtime config. Absent means `F32`.
    /// `f16` is accepted only for f16 ModernBERT, the one graph that has the option.
    pub fn from_config(
        cfg: &RuntimeConfig,
        family: ModelFamily,
        dtype: OwnedDType,
    ) -> Result<Self, OwnedEngineError> {
        let projections = match cfg
            .values
            .get(PROJECTION_DTYPE_CONFIG_KEY)
            .map(String::as_str)
        {
            None | Some("f32") => Self::F32,
            Some("f16") => Self::F16,
            Some(other) => {
                return Err(OwnedEngineError::InvalidPackage(format!(
                    "unsupported {PROJECTION_DTYPE_CONFIG_KEY} '{other}'"
                )))
            }
        };
        if projections == Self::F16
            && (family != ModelFamily::GteModernBert || dtype != OwnedDType::F16)
        {
            return Err(OwnedEngineError::InvalidPackage(format!(
                "{PROJECTION_DTYPE_CONFIG_KEY}=f16 applies only to f16 gte-modernbert, not {} {}",
                family.as_str(),
                dtype.as_str()
            )));
        }
        Ok(projections)
    }
}

/// Graph revision for the given projection precision. It goes into the engine
/// identity's `graph_revision` build flag.
#[must_use]
pub const fn graph_revision(projections: ProjectionDtype) -> u32 {
    match projections {
        ProjectionDtype::F32 => GRAPH_REVISION,
        ProjectionDtype::F16 => F16_PROJECTION_GRAPH_REVISION,
    }
}

/// Kernel revision string, for example `owned-metal-graph-4-bucket-2`: the graph
/// revision for `projections` and `BUCKET_POLICY_VERSION`, the version of the
/// sequence-bucket ladder. The module records it in the numeric profile of
/// owned-metal catalog profile lanes, so it is part of their fingerprints.
#[must_use]
pub fn metal_kernel_revision(projections: ProjectionDtype) -> String {
    metal_kernel_revision_with_attention(projections, false)
}

#[must_use]
pub fn metal_kernel_revision_with_attention(
    projections: ProjectionDtype,
    f16_attention: bool,
) -> String {
    format!(
        "owned-metal-graph-{}-bucket-{}",
        if f16_attention {
            F16_ATTENTION_GRAPH_REVISION
        } else {
            graph_revision(projections)
        },
        BUCKET_POLICY_VERSION
    )
}

/// Engine identity of a lane that uses the default f32-widened projections.
#[must_use]
pub fn engine_identity(family: ModelFamily, dtype: OwnedDType) -> EngineIdentity {
    let mut build_flags = BTreeMap::new();
    build_flags.insert("backend".to_string(), "metal-mpsgraph".to_string());
    build_flags.insert("family".to_string(), family.as_str().to_string());
    build_flags.insert("dtype".to_string(), dtype.as_str().to_string());
    build_flags.insert("graph_revision".to_string(), GRAPH_REVISION.to_string());
    build_flags.insert(
        "bucket_policy".to_string(),
        format!("v{BUCKET_POLICY_VERSION}"),
    );
    build_flags.insert("risk_class".to_string(), "abort_safe".to_string());
    EngineIdentity {
        engine: "owned-metal".to_string(),
        version: ENGINE_VERSION.to_string(),
        build_flags,
    }
}

/// Engine identity for an explicit projection precision. With `F32` it is exactly
/// `engine_identity`: no extra build flag, so existing lanes hash the same bytes.
/// With `F16` it records `projection_dtype = f16` and graph revision 5.
#[must_use]
pub fn engine_identity_with_projections(
    family: ModelFamily,
    dtype: OwnedDType,
    projections: ProjectionDtype,
) -> EngineIdentity {
    engine_identity_with_attention(family, dtype, projections, false)
}

/// Only an opted-in lane records a fused attention precision and new revision.
#[must_use]
pub fn engine_identity_with_attention(
    family: ModelFamily,
    dtype: OwnedDType,
    projections: ProjectionDtype,
    f16_attention: bool,
) -> EngineIdentity {
    let mut identity = engine_identity(family, dtype);
    if projections == ProjectionDtype::F16 {
        identity.build_flags.insert(
            "graph_revision".to_string(),
            graph_revision(projections).to_string(),
        );
        identity.build_flags.insert(
            PROJECTION_DTYPE_CONFIG_KEY.to_string(),
            projections.as_str().to_string(),
        );
    }
    if f16_attention {
        identity.build_flags.insert(
            "graph_revision".into(),
            F16_ATTENTION_GRAPH_REVISION.to_string(),
        );
        identity
            .build_flags
            .insert(FUSED_ATTENTION_DTYPE_CONFIG_KEY.into(), "f16".into());
    }
    identity
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedModelInfo {
    pub dims: usize,
    pub buckets: Vec<usize>,
    pub dtype: OwnedDType,
}

/// Row-major, final-normalized token states, without pooling or a task head.
#[derive(Debug)]
pub struct HiddenStates {
    pub batch: usize,
    pub seq: usize,
    pub hidden: usize,
    pub data: Vec<f32>,
    pub attention_mask: Vec<u8>,
}

pub struct OwnedMetalEmbedEngine {
    family: ModelFamily,
    dtype: OwnedDType,
    models: HashMap<String, OwnedModelHandle>,
    // Only the macOS runtime mints model handles; other targets keep the field
    // for struct-shape parity but never read it.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    next_model: u64,
}

#[cfg(target_os = "macos")]
type OwnedModelHandle = Arc<Mutex<OwnedLoadedModel>>;
#[cfg(not(target_os = "macos"))]
type OwnedModelHandle = ();

#[cfg(target_os = "macos")]
struct OwnedLoadedModel {
    family: Box<dyn runtime::ModelFamily>,
    provider: runtime::MetalProvider,
    buckets: Vec<runtime::BatchShape>,
    tokenizer_policy: TokenizerPolicy,
    idle_sweeper: Option<std::sync::mpsc::Sender<()>>,
}

impl OwnedMetalEmbedEngine {
    /// Encode tokens without pooling. An explicit `(batch, seq)` must fit a loaded
    /// bucket's capacity; otherwise the smallest covering bucket is selected.
    /// ModernBERT returns states after final_norm and needs no classification head.
    #[cfg(target_os = "macos")]
    pub fn encode_hidden(
        &self,
        model: &LoadedModel,
        sequences: &[Vec<u32>],
        shape: Option<(usize, usize)>,
    ) -> Result<HiddenStates, EngineError> {
        let fail = |message| Self::error(EngineErrorStage::Inference, message);
        let loaded = self
            .models
            .get(&model.model_id)
            .ok_or_else(|| fail("unknown owned-metal model"))?;
        let mut loaded = loaded
            .lock()
            .map_err(|_| fail("owned-metal model mutex was poisoned"))?;
        if sequences.is_empty() || sequences.iter().any(Vec::is_empty) {
            return Err(fail("hidden-state input must be nonempty"));
        }
        let real_seq = sequences.iter().map(Vec::len).max().unwrap();
        let (batch, seq) = shape.unwrap_or_else(|| {
            loaded
                .buckets
                .iter()
                .filter(|s| s.batch >= sequences.len() && s.seq >= real_seq)
                .min_by_key(|s| s.seq)
                .map(|s| (sequences.len(), s.seq))
                .unwrap_or((0, 0))
        });
        if batch < sequences.len()
            || seq < real_seq
            || !loaded
                .buckets
                .iter()
                .any(|s| s.batch >= batch && s.seq >= seq)
        {
            return Err(fail("hidden-state shape exceeds loaded bucket capacity"));
        }
        let OwnedLoadedModel {
            family, provider, ..
        } = &mut *loaded;
        family
            .encode_hidden(provider, sequences, runtime::BatchShape { batch, seq })
            .map_err(|error| Self::error(EngineErrorStage::Inference, error.to_string()))
    }

    #[must_use]
    pub fn new(family: ModelFamily, dtype: OwnedDType) -> Self {
        Self {
            family,
            dtype,
            models: HashMap::new(),
            next_model: 0,
        }
    }

    #[must_use]
    pub const fn family(&self) -> ModelFamily {
        self.family
    }

    #[must_use]
    pub const fn dtype(&self) -> OwnedDType {
        self.dtype
    }

    #[cfg(target_os = "macos")]
    pub fn model_info(&self, model: &LoadedModel) -> Option<OwnedModelInfo> {
        let loaded = self.models.get(&model.model_id)?;
        let loaded = loaded.lock().ok()?;
        let mut buckets = loaded.buckets.iter().map(|b| b.seq).collect::<Vec<_>>();
        buckets.sort_unstable();
        buckets.dedup();
        Some(OwnedModelInfo {
            dims: loaded.family.output_dim(),
            buckets,
            dtype: self.dtype,
        })
    }

    #[cfg(not(target_os = "macos"))]
    pub fn model_info(&self, _model: &LoadedModel) -> Option<OwnedModelInfo> {
        None
    }

    #[cfg(feature = "test-support")]
    pub fn insert_test_model(
        &mut self,
        model_id: String,
        dims: usize,
        bucket_seqs: Vec<usize>,
    ) -> LoadedModel {
        #[cfg(target_os = "macos")]
        {
            struct TestModelFamily(usize);
            impl runtime::ModelFamily for TestModelFamily {
                fn family_name(&self) -> &'static str {
                    "test"
                }
                fn output_dim(&self) -> usize {
                    self.0
                }
                fn tokenizer_policy(&self) -> runtime::FamilyTokenizerPolicy {
                    runtime::FamilyTokenizerPolicy {
                        pad_token_id: 0,
                        terminal_token_id: None,
                    }
                }
                fn embed_batch(
                    &self,
                    _provider: &mut dyn runtime::KernelProvider,
                    _sequences: &[Vec<u32>],
                    _shape: Option<runtime::BatchShape>,
                ) -> anyhow::Result<Vec<Vec<f32>>> {
                    Ok(Vec::new())
                }
            }

            let config = runtime::MetalExecutionConfig::new(runtime::Execution::Explicit, None)
                .expect("test metal config");
            let provider = runtime::MetalProvider::new(precision(self.dtype), config);
            let buckets = bucket_seqs
                .into_iter()
                .map(|seq| runtime::BatchShape { batch: 1, seq })
                .collect();
            self.models.insert(
                model_id.clone(),
                Arc::new(Mutex::new(OwnedLoadedModel {
                    family: Box::new(TestModelFamily(dims)),
                    provider,
                    buckets,
                    tokenizer_policy: TokenizerPolicy {
                        add_special_tokens: false,
                        pad_token_id: 0,
                        terminal_token_id: None,
                    },
                    idle_sweeper: None,
                })),
            );
            LoadedModel { model_id }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (dims, bucket_seqs);
            LoadedModel { model_id }
        }
    }

    fn error(stage: EngineErrorStage, message: impl Into<String>) -> EngineError {
        EngineError {
            stage,
            risk_class: EngineRiskClass::AbortSafe,
            message: message.into(),
            retry_after_ms: None,
            safe_to_retry_same_request: false,
        }
    }

    /// `embeds` says whether the model is loaded to embed or only to score pairs.
    /// It is no part of the engine identity, because it changes no result.
    fn load_for(
        &mut self,
        artifact: &ValidatedArtifact,
        cfg: &RuntimeConfig,
        embeds: bool,
    ) -> Result<LoadedModel, EngineError> {
        if artifact.format != "safetensors-package" {
            return Err(Self::error(
                EngineErrorStage::Load,
                format!(
                    "owned-metal requires safetensors-package, got {}",
                    artifact.format
                ),
            ));
        }
        #[cfg(target_os = "macos")]
        {
            self.load_macos(cfg, embeds)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (cfg, embeds);
            Err(Self::error(
                EngineErrorStage::Load,
                OwnedEngineError::UnsupportedPlatform.to_string(),
            ))
        }
    }

    #[cfg(target_os = "macos")]
    fn load_macos(
        &mut self,
        cfg: &RuntimeConfig,
        embeds: bool,
    ) -> Result<LoadedModel, EngineError> {
        let model_path = required_path(cfg, "model_path")?;
        let catalog_model = cfg
            .values
            .get("profile")
            .map(|profile| catalog::model(profile))
            .transpose()
            .map_err(|e| Self::error(EngineErrorStage::Load, e))?;
        if let Some((_, dtype, model)) = &catalog_model {
            if *dtype != self.dtype
                || cfg.values.get("operation").map(String::as_str) != model["operation"].as_str()
            {
                return Err(Self::error(
                    EngineErrorStage::Load,
                    "operation or dtype mismatch",
                ));
            }
        }
        let detected = if let Some((family, _, _)) = &catalog_model {
            *family
        } else {
            detect_family(&model_path)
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
        let max_length = parse_usize(cfg, "max_tokens", 512)?;
        let attention_units = parse_usize(cfg, "attention_units", DEFAULT_ATTENTION_UNITS)?;
        if max_length == 0 || attention_units < max_length.saturating_mul(max_length) {
            return Err(Self::error(
                EngineErrorStage::Load,
                "bucket attention budget cannot cover max_tokens",
            ));
        }
        let cache_root = required_path(cfg, "package_cache_root")?;
        let execution = match cfg
            .values
            .get("execution")
            .map(String::as_str)
            .unwrap_or("explicit")
        {
            "explicit" => runtime::Execution::Explicit,
            "lazy" => runtime::Execution::Lazy,
            other => {
                return Err(Self::error(
                    EngineErrorStage::Load,
                    format!("unsupported Metal execution mode '{other}'"),
                ))
            }
        };
        let projections = ProjectionDtype::from_config(cfg, self.family, self.dtype)
            .map_err(|error| Self::error(EngineErrorStage::Load, error.to_string()))?;
        let f16_attention = match cfg
            .values
            .get(FUSED_ATTENTION_DTYPE_CONFIG_KEY)
            .map(String::as_str)
        {
            None => false,
            Some("f16") if projections == ProjectionDtype::F16 => true,
            Some(_) => return Err(Self::error(
                EngineErrorStage::Load,
                "fused attention override requires f16 attention and f16 ModernBERT projections",
            )),
        };
        let package_root = package_root(
            &cache_root,
            &model_path,
            self.family,
            self.dtype,
            projections,
            f16_attention,
        )
        .map_err(|error| Self::error(EngineErrorStage::Load, error))?;
        let config = runtime::MetalExecutionConfig::new(execution, Some(package_root))
            .map_err(|error| Self::error(EngineErrorStage::Load, error.to_string()))?
            .with_f16_projections(projections == ProjectionDtype::F16)
            .with_f16_attention(f16_attention);
        let mut family = if let Some((_, _, model)) = &catalog_model {
            runtime::load_catalog_family(&model_path, model)
        } else {
            runtime::load_model_family(&model_path)
        }
        .map_err(|error| Self::error(EngineErrorStage::Load, error.to_string()))?;
        let buckets = runtime::bucket_shapes(
            max_length,
            attention_units,
            family.longest_grouped_sequence(),
        );
        if buckets.len() > MAX_SEQUENCE_BUCKETS {
            return Err(Self::error(
                EngineErrorStage::Load,
                format!("bucket policy produced {} sequence buckets", buckets.len()),
            ));
        }
        let cache_shapes = runtime::cache_shapes(&buckets);
        if cache_shapes.len() > MAX_CACHED_BUCKET_SHAPES {
            return Err(Self::error(
                EngineErrorStage::Load,
                format!("bucket policy produced {} cache shapes", cache_shapes.len()),
            ));
        }
        let mut provider = runtime::MetalProvider::new(precision(self.dtype), config);
        let resident = family
            .prepare_resident_weights(&mut provider)
            .map_err(|error| Self::error(EngineErrorStage::Load, error.to_string()))?;
        if !resident {
            family.load_host_weights(precision(self.dtype));
        }
        let model = start_serving(family, provider, buckets, embeds)?;
        let model_id = format!("owned-metal:{}:{}", self.family.as_str(), self.next_model);
        self.next_model += 1;
        self.models.insert(model_id.clone(), model);
        release_freed_memory();
        Ok(LoadedModel { model_id })
    }

    #[cfg(all(target_os = "macos", feature = "test-support"))]
    #[doc(hidden)]
    pub fn test_sweep_idle_plans(&self, model: &LoadedModel, advance: std::time::Duration) -> u64 {
        self.models[&model.model_id]
            .lock()
            .expect("owned-metal model mutex was poisoned")
            .provider
            .sweep_idle_plans(metal_residency::idle_ms(advance))
    }

    #[cfg(target_os = "macos")]
    pub fn tokenizer_policy(&self, model: &LoadedModel) -> Result<TokenizerPolicy, EngineError> {
        let loaded = self.models.get(&model.model_id).ok_or_else(|| {
            Self::error(
                EngineErrorStage::Inference,
                format!("unknown owned-metal model ref '{}'", model.model_id),
            )
        })?;
        let loaded = loaded.lock().map_err(|_| {
            Self::error(
                EngineErrorStage::Inference,
                "owned-metal model mutex was poisoned",
            )
        })?;
        Ok(loaded.tokenizer_policy)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn tokenizer_policy(&self, _model: &LoadedModel) -> Result<TokenizerPolicy, EngineError> {
        Err(Self::error(
            EngineErrorStage::Load,
            OwnedEngineError::UnsupportedPlatform.to_string(),
        ))
    }

    #[cfg(target_os = "macos")]
    pub fn validate_rerank(&self, model: &LoadedModel) -> Result<(), EngineError> {
        let loaded = self.models.get(&model.model_id).ok_or_else(|| {
            Self::error(
                EngineErrorStage::Load,
                format!("unknown owned-metal model ref '{}'", model.model_id),
            )
        })?;
        let loaded = loaded.lock().map_err(|_| {
            Self::error(
                EngineErrorStage::Load,
                "owned-metal model mutex was poisoned during rerank validation",
            )
        })?;
        if loaded.family.supports_rerank() {
            Ok(())
        } else {
            Err(Self::error(
                EngineErrorStage::Load,
                format!(
                    "owned-metal family '{}' has no sequence-classification head for reranking",
                    loaded.family.family_name()
                ),
            ))
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn validate_rerank(&self, _model: &LoadedModel) -> Result<(), EngineError> {
        Err(Self::error(
            EngineErrorStage::Load,
            OwnedEngineError::UnsupportedPlatform.to_string(),
        ))
    }

    #[cfg(target_os = "macos")]
    pub fn rerank_pairs(
        &self,
        model: &LoadedModel,
        pairs: Vec<TokenIds>,
    ) -> Result<RerankScores, EngineError> {
        gpu_wake::ranking_begins();
        let loaded = self.models.get(&model.model_id).ok_or_else(|| {
            Self::error(
                EngineErrorStage::Inference,
                format!("unknown owned-metal model ref '{}'", model.model_id),
            )
        })?;
        let mut loaded = loaded.lock().map_err(|_| {
            Self::error(
                EngineErrorStage::Inference,
                "owned-metal model mutex was poisoned during rerank",
            )
        })?;
        run_rerank_bucketed(&mut loaded, pairs)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn rerank_pairs(
        &self,
        _model: &LoadedModel,
        _pairs: Vec<TokenIds>,
    ) -> Result<RerankScores, EngineError> {
        Err(Self::error(
            EngineErrorStage::Inference,
            OwnedEngineError::UnsupportedPlatform.to_string(),
        ))
    }
}

impl EmbedEngine for OwnedMetalEmbedEngine {
    fn identity(&self) -> EngineIdentity {
        engine_identity(self.family, self.dtype)
    }

    fn load(
        &mut self,
        artifact: &ValidatedArtifact,
        cfg: &RuntimeConfig,
    ) -> Result<LoadedModel, EngineError> {
        self.load_for(artifact, cfg, true)
    }

    fn embed_batch(&self, model: &LoadedModel, batch: TokenBatch) -> Result<Vectors, EngineError> {
        #[cfg(target_os = "macos")]
        {
            let loaded = self.models.get(&model.model_id).ok_or_else(|| {
                Self::error(
                    EngineErrorStage::Inference,
                    format!("unknown owned-metal model ref '{}'", model.model_id),
                )
            })?;
            let mut loaded = loaded.lock().map_err(|_| {
                Self::error(
                    EngineErrorStage::Inference,
                    "owned-metal model mutex was poisoned",
                )
            })?;
            run_bucketed(&mut loaded, batch)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (model, batch);
            Err(Self::error(
                EngineErrorStage::Inference,
                OwnedEngineError::UnsupportedPlatform.to_string(),
            ))
        }
    }

    fn embed_one(&self, model: &LoadedModel, ids: TokenIds) -> Result<Vector, EngineError> {
        let mut vectors = self.embed_batch(model, TokenBatch { items: vec![ids] })?;
        vectors.pop().ok_or_else(|| {
            Self::error(
                EngineErrorStage::Inference,
                "owned-metal returned no vector",
            )
        })
    }

    fn unload(&mut self, model: &LoadedModel) {
        self.models.remove(&model.model_id);
        release_freed_memory();
    }
}

impl RerankEngine for OwnedMetalEmbedEngine {
    fn identity(&self) -> EngineIdentity {
        <Self as EmbedEngine>::identity(self)
    }

    fn load(
        &mut self,
        artifact: &ValidatedArtifact,
        cfg: &RuntimeConfig,
    ) -> Result<LoadedModel, EngineError> {
        self.load_for(artifact, cfg, false)
    }

    fn rerank(
        &self,
        model: &LoadedModel,
        request: RerankRequest,
    ) -> Result<RerankScores, EngineError> {
        if !request.query.is_empty() {
            return Err(Self::error(
                EngineErrorStage::Inference,
                "owned-metal rerank requires module-framed token-id pairs",
            ));
        }
        self.rerank_pairs(model, request.candidates)
    }

    fn unload(&mut self, model: &LoadedModel) {
        <Self as EmbedEngine>::unload(self, model);
    }
}

/// Take a model into service whose weights are in place.
#[cfg(target_os = "macos")]
fn start_serving(
    family: Box<dyn runtime::ModelFamily>,
    mut provider: runtime::MetalProvider,
    buckets: Vec<runtime::BatchShape>,
    embeds: bool,
) -> Result<OwnedModelHandle, EngineError> {
    let fail = |message| OwnedMetalEmbedEngine::error(EngineErrorStage::Load, message);
    let policy = family.tokenizer_policy();
    // Embedding calls find their short graphs compiled. Long graphs and those for a
    // single text compile on first use, so a process never pays for lengths it never
    // serves. A reranker starts with none: ModernBERT scores with graphs of its own,
    // which these wouldn't warm, and the self-check compiles the first ones it needs.
    if embeds {
        let preload_ids = vec![vec![policy
            .terminal_token_id
            .unwrap_or(policy.pad_token_id)]];
        for &shape in runtime::eager_shapes(&buckets) {
            family
                .embed_batch(&mut provider, &preload_ids, Some(shape))
                .map_err(|error| {
                    fail(format!("precompile {}x{}: {error}", shape.batch, shape.seq))
                })?;
        }
    }
    let model = Arc::new(Mutex::new(OwnedLoadedModel {
        family,
        provider,
        buckets,
        tokenizer_policy: TokenizerPolicy {
            add_special_tokens: true,
            pad_token_id: policy.pad_token_id,
            terminal_token_id: policy.terminal_token_id,
        },
        idle_sweeper: None,
    }));
    let sweeper =
        metal_residency::start_idle_sweeper(&model).map_err(|error| fail(error.to_string()))?;
    model.lock().expect("model not yet published").idle_sweeper = Some(sweeper);
    Ok(model)
}

#[cfg(target_os = "macos")]
fn run_bucketed(loaded: &mut OwnedLoadedModel, batch: TokenBatch) -> Result<Vectors, EngineError> {
    let profile = embed_profile_enabled();
    let started = Instant::now();
    if batch.items.is_empty() {
        return Ok(Vec::new());
    }
    for (index, ids) in batch.items.iter().enumerate() {
        if ids.is_empty() {
            return Err(OwnedMetalEmbedEngine::error(
                EngineErrorStage::Inference,
                format!("token batch item {index} is empty"),
            ));
        }
        if let Some(terminal) = loaded.tokenizer_policy.terminal_token_id {
            if ids.last() != Some(&terminal) {
                return Err(OwnedMetalEmbedEngine::error(
                    EngineErrorStage::Inference,
                    format!(
                        "token batch item {index} is missing required terminal token {terminal}"
                    ),
                ));
            }
        }
    }
    let lengths = batch.items.iter().map(Vec::len).collect::<Vec<_>>();
    let plans = runtime::plan_batches(&lengths, &loaded.buckets).map_err(|length| {
        OwnedMetalEmbedEngine::error(
            EngineErrorStage::Inference,
            format!("sequence length {length} exceeds certified bucket envelope"),
        )
    })?;
    let mut vectors = vec![Vec::new(); batch.items.len()];
    let mut bucket_calls = 0_usize;
    for plan in plans {
        let bucket_started = Instant::now();
        bucket_calls += 1;
        let sequences = plan
            .indices
            .iter()
            .map(|&index| batch.items[index].clone())
            .collect::<Vec<_>>();
        if profile {
            eprintln!(
                "[synapse-embed-profile] bucket_select call={} items={} max_tokens={} shape={}x{} select_ms={:.3}",
                bucket_calls,
                sequences.len(),
                plan.max_tokens,
                plan.shape.batch,
                plan.shape.seq,
                bucket_started.elapsed().as_secs_f64() * 1_000.0
            );
        }
        let inference_started = Instant::now();
        let produced = loaded
            .family
            .embed_batch(&mut loaded.provider, &sequences, Some(plan.shape))
            .map_err(|error| {
                OwnedMetalEmbedEngine::error(EngineErrorStage::Inference, error.to_string())
            })?;
        if profile {
            eprintln!(
                "[synapse-embed-profile] family_return call={} inference_ms={:.3}",
                bucket_calls,
                inference_started.elapsed().as_secs_f64() * 1_000.0
            );
        }
        for (&original, vector) in plan.indices.iter().zip(produced) {
            vectors[original] = vector;
        }
    }
    if profile {
        eprintln!(
            "[synapse-embed-profile] bucket_total items={} bucket_calls={} total_ms={:.3}",
            batch.items.len(),
            bucket_calls,
            started.elapsed().as_secs_f64() * 1_000.0
        );
    }
    Ok(vectors)
}

#[cfg(target_os = "macos")]
fn run_rerank_bucketed(
    loaded: &mut OwnedLoadedModel,
    pairs: Vec<TokenIds>,
) -> Result<RerankScores, EngineError> {
    if pairs.is_empty() {
        return Ok(RerankScores::default());
    }
    for (index, ids) in pairs.iter().enumerate() {
        if ids.is_empty() {
            return Err(OwnedMetalEmbedEngine::error(
                EngineErrorStage::Inference,
                format!("rerank pair {index} is empty"),
            ));
        }
    }
    let lengths = pairs.iter().map(Vec::len).collect::<Vec<_>>();
    let plans = runtime::plan_ranking(&lengths, &loaded.buckets).map_err(|length| {
        OwnedMetalEmbedEngine::error(
            EngineErrorStage::Inference,
            format!("sequence length {length} exceeds certified bucket envelope"),
        )
    })?;
    let mut scores = vec![0.0; pairs.len()];
    for plan in plans {
        let sequences = plan
            .indices
            .iter()
            .map(|&index| pairs[index].clone())
            .collect::<Vec<_>>();
        let produced = loaded
            .family
            .rerank_batch(&mut loaded.provider, &sequences, Some(plan.shape))
            .map_err(|error| {
                OwnedMetalEmbedEngine::error(EngineErrorStage::Inference, error.to_string())
            })?;
        if produced.len() != sequences.len() {
            return Err(OwnedMetalEmbedEngine::error(
                EngineErrorStage::Inference,
                format!(
                    "owned-metal rerank returned {} scores for {} pairs",
                    produced.len(),
                    sequences.len()
                ),
            ));
        }
        for (&original, score) in plan.indices.iter().zip(produced) {
            scores[original] = score;
        }
    }
    Ok(RerankScores { scores })
}

#[cfg(target_os = "macos")]
fn precision(dtype: OwnedDType) -> runtime::Precision {
    match dtype {
        OwnedDType::F16 => runtime::Precision::F16,
        OwnedDType::F32 => runtime::Precision::F32,
    }
}

#[cfg(target_os = "macos")]
fn required_path(cfg: &RuntimeConfig, key: &str) -> Result<PathBuf, EngineError> {
    cfg.values
        .get(key)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| {
            OwnedMetalEmbedEngine::error(
                EngineErrorStage::Load,
                format!("runtime config missing {key}"),
            )
        })
}

#[cfg(target_os = "macos")]
fn parse_usize(cfg: &RuntimeConfig, key: &str, default: usize) -> Result<usize, EngineError> {
    cfg.values.get(key).map_or(Ok(default), |value| {
        value.parse::<usize>().map_err(|error| {
            OwnedMetalEmbedEngine::error(
                EngineErrorStage::Load,
                format!("invalid {key} '{value}': {error}"),
            )
        })
    })
}

#[cfg(target_os = "macos")]
fn canonical_model_hash(model_path: &Path) -> String {
    let canonical = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let hash = canonical
        .to_string_lossy()
        .bytes()
        .fold(1469598103934665603u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(1099511628211)
        });
    format!("{hash:016x}")
}

#[cfg(target_os = "macos")]
fn package_root(
    cache_root: &Path,
    model_path: &Path,
    family: ModelFamily,
    dtype: OwnedDType,
    projections: ProjectionDtype,
    f16_attention: bool,
) -> Result<PathBuf, String> {
    let model_hash = canonical_model_hash(model_path);
    let os_build = synapse_core::without_launch_nonce(std::process::Command::new("sw_vers"))
        .arg("-buildVersion")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .filter(|build| !build.is_empty())
        .unwrap_or_else(|| UNKNOWN_OS_BUILD.to_string());
    resolve_package_root(
        cache_root,
        &package_family(family, projections, f16_attention),
        PACKAGE_REVISION,
        &model_hash,
        dtype.as_str(),
        &os_build,
    )
}

/// Revision of the compiled graphs in the package cache. Raise it when a graph
/// changes but its results don't: the graph revision in the engine identity is
/// part of every stored vector's fingerprint and must then stay as it is, while
/// the graphs compiled before the change have to go.
#[cfg(any(target_os = "macos", test))]
const PACKAGE_REVISION: u32 = 6;

/// Give each precision variant its own package namespace, so neither loading
/// nor stale-package pruning can mistake one graph for another.
#[cfg(any(target_os = "macos", test))]
fn package_family(
    family: ModelFamily,
    projections: ProjectionDtype,
    f16_attention: bool,
) -> String {
    let mut name = match projections {
        ProjectionDtype::F32 => family.as_str().to_string(),
        ProjectionDtype::F16 => format!("{}-f16-projections", family.as_str()),
    };
    if f16_attention {
        name.push_str("-f16-attention");
    }
    name
}

/// OS build recorded when `sw_vers` cannot be read. Pruning is skipped under it,
/// because without the real build this process cannot tell which keys are stale.
#[cfg(target_os = "macos")]
const UNKNOWN_OS_BUILD: &str = "unknown-os-build";

/// The parts of a package directory name that decide whether it is stale.
#[cfg(target_os = "macos")]
struct PackageKey<'a> {
    graph_revision: u32,
    bucket_policy: u32,
    model_hash: &'a str,
    dtype: &'a str,
    os_build: &'a str,
}

/// Directory name of one compiled-package cache entry. Every component that
/// can make a serialized MPSGraph package unusable is part of the name.
#[cfg(any(target_os = "macos", test))]
fn package_key_name(
    family: &str,
    graph_revision: u32,
    bucket_policy: u32,
    model_hash: &str,
    dtype: &str,
    os_build: &str,
) -> String {
    format!("{family}-graph-v{graph_revision}-bucket-policy-v{bucket_policy}-{model_hash}-{dtype}-{os_build}")
}

/// Split a package directory name produced by `package_key_name` for `family`
/// into its parts. Names of other families (including families whose name
/// merely starts with `family`) and names that do not follow the layout return
/// `None`, so they are never treated as a sibling.
#[cfg(target_os = "macos")]
fn parse_package_key<'a>(name: &'a str, family: &str) -> Option<PackageKey<'a>> {
    let rest = name.strip_prefix(family)?.strip_prefix("-graph-v")?;
    let (graph_revision, rest) = rest.split_once("-bucket-policy-v")?;
    let mut parts = rest.splitn(4, '-');
    let bucket_policy = parts.next()?;
    let model_hash = parts.next()?;
    let dtype = parts.next()?;
    let os_build = parts.next()?;
    let is_number = |value: &str| !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit());
    if !(is_number(graph_revision)
        && is_number(bucket_policy)
        && model_hash.len() == 16
        && model_hash.bytes().all(|b| b.is_ascii_hexdigit())
        && !dtype.is_empty()
        && !os_build.is_empty())
    {
        return None;
    }
    Some(PackageKey {
        graph_revision: graph_revision.parse().ok()?,
        bucket_policy: bucket_policy.parse().ok()?,
        model_hash,
        dtype,
        os_build,
    })
}

/// Create the package directory for the given graph revision, the current bucket
/// policy and OS build, then prune stale keys of the same model and dtype.
#[cfg(target_os = "macos")]
fn resolve_package_root(
    cache_root: &Path,
    family: &str,
    graph_revision: u32,
    model_hash: &str,
    dtype: &str,
    os_build: &str,
) -> Result<PathBuf, String> {
    let name = package_key_name(
        family,
        graph_revision,
        BUCKET_POLICY_VERSION,
        model_hash,
        dtype,
        os_build,
    );
    let root = cache_root.join(&name);
    std::fs::create_dir_all(&root)
        .map_err(|error| format!("create package root {}: {error}", root.display()))?;
    if os_build != UNKNOWN_OS_BUILD {
        prune_stale_package_siblings(
            cache_root,
            &name,
            family,
            graph_revision,
            model_hash,
            dtype,
            os_build,
        );
    }
    Ok(root)
}

/// Remove package directories of the same family, model and dtype that no
/// binary on this machine can load again: those compiled on a different OS
/// build, and those of an OLDER graph revision or bucket policy.
///
/// Serialized MPSGraph packages are specific to the OS build and to the graph
/// that built them, so without pruning every OS update or revision bump leaves
/// a full stale set per model behind. Keys of a NEWER revision are kept: they
/// belong to a newer binary sharing this cache root (for example a test run
/// from a tree ahead of the deployed module), and pruning in both directions
/// would make the two binaries delete and recompile each other's packages on
/// every load.
///
/// Pruning is best effort: failures are logged and never fail the load.
///
/// Several processes can resolve packages for the same model at once (the
/// module, a certification probe, a bench or a test sharing the cache root),
/// and one of them may be an older binary still compiling into the key this
/// one considers stale. A stale directory is therefore first renamed to a
/// private hidden name and only then deleted. The rename is atomic, so a
/// package at a live key path is never observed half-deleted: an older
/// writer either finds its directory gone (its package load falls back to
/// compiling) or keeps writing into the renamed tree, which is then removed.
/// The current key and keys of other models or dtypes are never touched.
#[cfg(target_os = "macos")]
fn prune_stale_package_siblings(
    cache_root: &Path,
    current: &str,
    family: &str,
    graph_revision: u32,
    model_hash: &str,
    dtype: &str,
    os_build: &str,
) {
    let entries = match std::fs::read_dir(cache_root) {
        Ok(entries) => entries,
        Err(error) => {
            eprintln!(
                "owned-metal: skip stale package pruning, cannot list {}: {error}",
                cache_root.display()
            );
            return;
        }
    };
    let is_stale_sibling = |name: &str| {
        name != current
            && parse_package_key(name, family).is_some_and(|key| {
                key.model_hash == model_hash
                    && key.dtype == dtype
                    && (key.os_build != os_build
                        || key.graph_revision < graph_revision
                        || key.bucket_policy < BUCKET_POLICY_VERSION)
            })
    };
    for entry in entries.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        // A hidden `.<key>.pruning-*` directory is a stale key whose deletion
        // was interrupted after the rename below; finish removing it.
        let pruning_leftover = name
            .strip_prefix('.')
            .and_then(|hidden| hidden.split_once(".pruning-"))
            .is_some_and(|(key, _)| is_stale_sibling(key));
        if pruning_leftover {
            remove_package_tree(&entry.path());
            continue;
        }
        if !is_stale_sibling(&name) {
            continue;
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let trash = cache_root.join(format!(".{name}.pruning-{}-{nonce}", std::process::id()));
        match std::fs::rename(entry.path(), &trash) {
            Ok(()) => remove_package_tree(&trash),
            // Another process pruned the same key first.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => eprintln!(
                "owned-metal: failed to retire stale package {}: {error}",
                entry.path().display()
            ),
        }
    }
}

#[cfg(target_os = "macos")]
fn remove_package_tree(path: &Path) {
    match std::fs::remove_dir_all(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => eprintln!(
            "owned-metal: failed to remove stale package {}: {error}",
            path.display()
        ),
    }
}

/// Extract the model hash component from a compiled package directory name or
/// leftover pruning/removing directory name.
#[cfg(target_os = "macos")]
fn package_model_hash(name: &str) -> Option<&str> {
    let unhidden = if let Some(stripped) = name.strip_prefix('.') {
        if let Some((k, _)) = stripped.split_once(".pruning-") {
            k
        } else if let Some((k, _)) = stripped.split_once(".removing-") {
            k
        } else {
            return None;
        }
    } else {
        name
    };
    let (family, rest) = unhidden.split_once("-graph-v")?;
    if family.is_empty() {
        return None;
    }
    let (graph_revision, rest) = rest.split_once("-bucket-policy-v")?;
    let mut parts = rest.splitn(4, '-');
    let bucket_policy = parts.next()?;
    let model_hash = parts.next()?;
    let dtype = parts.next()?;
    let os_build = parts.next()?;
    let is_number = |value: &str| !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit());
    if is_number(graph_revision)
        && is_number(bucket_policy)
        && model_hash.len() == 16
        && model_hash.bytes().all(|b| b.is_ascii_hexdigit())
        && !dtype.is_empty()
        && !os_build.is_empty()
    {
        Some(model_hash)
    } else {
        None
    }
}

/// Sum of on-disk file bytes within a directory tree.
#[cfg(target_os = "macos")]
fn directory_bytes(path: &Path) -> u64 {
    let mut total = 0_u64;
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    for entry in entries.flatten() {
        let entry_path = entry.path();
        let Ok(metadata) = std::fs::symlink_metadata(&entry_path) else {
            continue;
        };
        if metadata.is_dir() {
            total = total.saturating_add(directory_bytes(&entry_path));
        } else if metadata.is_file() || metadata.is_symlink() {
            total = total.saturating_add(metadata.len());
        }
    }
    total
}

/// Remove every compiled package directory under `cache_root` whose key's
/// model hash matches the canonical `model_path`, and return the total bytes removed.
///
/// On macOS, compiled Metal MPSGraph packages are keyed on the FNV-1a hash
/// of the canonical model path. When a model is unlinked, its compiled packages
/// become orphans unless cleaned up.
#[cfg(target_os = "macos")]
pub fn remove_compiled_packages(cache_root: &Path, model_path: &Path) -> u64 {
    let target_model_hash = canonical_model_hash(model_path);
    let Ok(entries) = std::fs::read_dir(cache_root) else {
        return 0;
    };
    let mut total_freed = 0_u64;
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !package_model_hash(&name)
            .is_some_and(|hash| hash.eq_ignore_ascii_case(&target_model_hash))
        {
            continue;
        }

        let is_leftover = name.starts_with('.');
        let path_to_remove = if is_leftover {
            entry.path()
        } else {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_nanos());
            let trash = cache_root.join(format!(".{name}.removing-{}-{nonce}", std::process::id()));
            match std::fs::rename(entry.path(), &trash) {
                Ok(()) => trash,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => {
                    eprintln!(
                        "owned-metal: failed to rename package directory for removal {}: {error}",
                        entry.path().display()
                    );
                    entry.path()
                }
            }
        };

        let bytes = directory_bytes(&path_to_remove);
        match std::fs::remove_dir_all(&path_to_remove) {
            Ok(()) => {
                total_freed = total_freed.saturating_add(bytes);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                eprintln!(
                    "owned-metal: failed to remove package directory {}: {error}",
                    path_to_remove.display()
                );
            }
        }
    }
    total_freed
}

/// Remove every compiled package directory under `cache_root` whose key's
/// model hash matches the canonical `model_path`, and return the total bytes removed.
///
/// Off macOS, compiled Metal packages are not generated or cached, so this is a no-op returning 0.
#[cfg(not(target_os = "macos"))]
pub fn remove_compiled_packages(_cache_root: &Path, _model_path: &Path) -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_separates_family_dtype_graph_and_policy() {
        #[cfg(target_os = "macos")]
        {
            assert_eq!(BUCKET_POLICY_VERSION, runtime::BUCKET_POLICY_VERSION);
            assert_eq!(GRAPH_REVISION, runtime::GRAPH_REVISION);
        }
        let gte_f16 = engine_identity(ModelFamily::GteModernBert, OwnedDType::F16);
        let gte_f32 = engine_identity(ModelFamily::GteModernBert, OwnedDType::F32);
        let qwen_f16 = engine_identity(ModelFamily::Qwen3, OwnedDType::F16);
        assert_ne!(gte_f16, gte_f32);
        assert_ne!(gte_f16, qwen_f16);
        assert_eq!(
            gte_f16.build_flags["graph_revision"],
            GRAPH_REVISION.to_string()
        );
        for family in [ModelFamily::GteModernBert, ModelFamily::Qwen3] {
            assert_eq!(
                engine_identity(family, family.recommended_dtype()).build_flags["bucket_policy"],
                "v2"
            );
        }
    }

    #[test]
    fn identities_without_the_opt_in_are_unchanged_and_the_opt_in_is_visible() {
        // Lanes that do not ask for f16 projections keep the identity production
        // lanes were fingerprinted with: graph revision 4 and no projection_dtype
        // flag, so their fingerprints cannot change.
        for (family, dtype, name) in [
            (
                ModelFamily::GteModernBert,
                OwnedDType::F16,
                "gte-modernbert",
            ),
            (
                ModelFamily::GteModernBert,
                OwnedDType::F32,
                "gte-modernbert",
            ),
            (ModelFamily::Qwen3, OwnedDType::F16, "qwen3-0.6b"),
        ] {
            let identity = engine_identity(family, dtype);
            assert_eq!(identity.engine, "owned-metal");
            assert_eq!(identity.version, "owned-metal-v1");
            assert_eq!(
                identity.build_flags,
                BTreeMap::from([
                    ("backend".to_string(), "metal-mpsgraph".to_string()),
                    ("bucket_policy".to_string(), "v2".to_string()),
                    ("dtype".to_string(), dtype.as_str().to_string()),
                    ("family".to_string(), name.to_string()),
                    ("graph_revision".to_string(), "4".to_string()),
                    ("risk_class".to_string(), "abort_safe".to_string()),
                ])
            );
            assert_eq!(
                engine_identity_with_projections(family, dtype, ProjectionDtype::F32),
                identity
            );
        }
        let opted_in = engine_identity_with_projections(
            ModelFamily::GteModernBert,
            OwnedDType::F16,
            ProjectionDtype::F16,
        );
        let mut expected = engine_identity(ModelFamily::GteModernBert, OwnedDType::F16);
        expected
            .build_flags
            .insert("graph_revision".to_string(), "5".to_string());
        expected
            .build_flags
            .insert("projection_dtype".to_string(), "f16".to_string());
        assert_eq!(opted_in, expected);
        assert_eq!(
            metal_kernel_revision(ProjectionDtype::F32),
            "owned-metal-graph-4-bucket-2"
        );
        assert_eq!(
            metal_kernel_revision(ProjectionDtype::F16),
            "owned-metal-graph-5-bucket-2"
        );
    }

    #[test]
    fn projection_dtype_defaults_to_f32_and_f16_is_only_for_f16_modernbert() {
        let config = |value: Option<&str>| {
            let mut config = RuntimeConfig::default();
            if let Some(value) = value {
                config
                    .values
                    .insert(PROJECTION_DTYPE_CONFIG_KEY.to_string(), value.to_string());
            }
            config
        };
        let gte = ModelFamily::GteModernBert;
        // A lane whose config never mentions the key keeps the f32 projections.
        assert_eq!(
            ProjectionDtype::from_config(&config(None), gte, OwnedDType::F16).unwrap(),
            ProjectionDtype::F32
        );
        assert_eq!(
            ProjectionDtype::from_config(&config(Some("f32")), gte, OwnedDType::F16).unwrap(),
            ProjectionDtype::F32
        );
        assert_eq!(
            ProjectionDtype::from_config(&config(Some("f16")), gte, OwnedDType::F16).unwrap(),
            ProjectionDtype::F16
        );
        for (family, dtype) in [
            (gte, OwnedDType::F32),
            (ModelFamily::Qwen3, OwnedDType::F16),
        ] {
            assert!(ProjectionDtype::from_config(&config(Some("f16")), family, dtype).is_err());
        }
        assert!(ProjectionDtype::from_config(&config(Some("bf16")), gte, OwnedDType::F16).is_err());
    }

    #[test]
    fn recommendations_match_certified_serving_profiles() {
        assert_eq!(
            ModelFamily::GteModernBert.recommended_dtype(),
            OwnedDType::F32
        );
        assert_eq!(ModelFamily::Qwen3.recommended_dtype(), OwnedDType::F16);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resolving_a_package_key_prunes_only_stale_keys_of_the_same_model_and_dtype() {
        let cache_root = std::env::temp_dir().join(format!(
            "synapse-owned-package-prune-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&cache_root).unwrap();
        let family = ModelFamily::GteModernBert.as_str();
        let model = "6b82e782f001347b";
        let other_model = "fb2726a2bfc119cb";
        let key = |graph, policy, hash, dtype, os| {
            let name = package_key_name(family, graph, policy, hash, dtype, os);
            let path = cache_root.join(&name);
            std::fs::create_dir_all(path.join("8x128.mpsgraphpackage")).unwrap();
            std::fs::write(path.join("8x128.mpsgraphpackage/data"), b"package").unwrap();
            path
        };
        let current_policy = BUCKET_POLICY_VERSION;
        let current_graph = GRAPH_REVISION;
        let older_os = key(current_graph, current_policy, model, "f16", "25G72");
        let older_policy = key(current_graph, current_policy - 1, model, "f16", "26A428");
        let older_graph = key(current_graph - 1, current_policy, model, "f16", "26A428");
        let interrupted_prune = cache_root.join(format!(
            ".{}.pruning-1-2",
            package_key_name(family, current_graph, current_policy, model, "f16", "25F84")
        ));
        std::fs::create_dir_all(&interrupted_prune).unwrap();
        let current_populated = key(current_graph, current_policy, model, "f16", "26A428");
        let other_dtype = key(current_graph, current_policy, model, "f32", "25G72");
        let other_model_key = key(current_graph, current_policy, other_model, "f16", "25G72");
        let newer_graph = key(current_graph + 1, current_policy, model, "f16", "26A428");
        let newer_policy = key(current_graph, current_policy + 1, model, "f16", "26A428");
        let other_family = cache_root.join(package_key_name(
            ModelFamily::Qwen3.as_str(),
            current_graph,
            current_policy,
            model,
            "f16",
            "25G72",
        ));
        std::fs::create_dir_all(&other_family).unwrap();
        let unrelated = cache_root.join("unrelated-directory");
        std::fs::create_dir_all(&unrelated).unwrap();

        let resolved =
            resolve_package_root(&cache_root, family, current_graph, model, "f16", "26A428")
                .unwrap();

        assert_eq!(resolved, current_populated);
        assert!(
            resolved.join("8x128.mpsgraphpackage/data").is_file(),
            "the resolved key keeps its compiled packages"
        );
        for stale in [&older_os, &older_policy, &older_graph, &interrupted_prune] {
            assert!(!stale.exists(), "stale key survived: {}", stale.display());
        }
        for kept in [
            &other_dtype,
            &other_model_key,
            &other_family,
            &unrelated,
            &newer_graph,
            &newer_policy,
        ] {
            assert!(
                kept.is_dir(),
                "unrelated key was removed: {}",
                kept.display()
            );
        }
        let leftovers = std::fs::read_dir(&cache_root)
            .unwrap()
            .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
            .filter(|name| name.starts_with('.'))
            .collect::<Vec<_>>();
        assert!(leftovers.is_empty(), "pruning left {leftovers:?}");
        std::fs::remove_dir_all(&cache_root).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resolving_under_an_unknown_os_build_prunes_nothing() {
        let cache_root = std::env::temp_dir().join(format!(
            "synapse-owned-package-unknown-os-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let family = ModelFamily::GteModernBert.as_str();
        let model = "6b82e782f001347b";
        let real = cache_root.join(package_key_name(
            family,
            GRAPH_REVISION,
            BUCKET_POLICY_VERSION,
            model,
            "f16",
            "26A428",
        ));
        std::fs::create_dir_all(&real).unwrap();

        resolve_package_root(
            &cache_root,
            family,
            GRAPH_REVISION,
            model,
            "f16",
            UNKNOWN_OS_BUILD,
        )
        .unwrap();

        assert!(
            real.is_dir(),
            "a failed sw_vers read must not prune the real OS build's packages"
        );
        std::fs::remove_dir_all(&cache_root).unwrap();
    }

    #[test]
    fn fused_attention_precision_separates_modernbert_package_paths() {
        use std::path::PathBuf;

        let package_path = |f16_attention| {
            let family = package_family(
                ModelFamily::GteModernBert,
                ProjectionDtype::F16,
                f16_attention,
            );
            PathBuf::from(package_key_name(
                &family,
                PACKAGE_REVISION,
                BUCKET_POLICY_VERSION,
                "0123456789abcdef",
                "f16",
                "26A428",
            ))
            .join("8x512.mpsgraphpackage")
        };
        assert_eq!(
            package_path(false),
            Path::new("gte-modernbert-f16-projections-graph-v6-bucket-policy-v2-0123456789abcdef-f16-26A428")
                .join("8x512.mpsgraphpackage")
        );
        assert_ne!(package_path(false), package_path(true));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn f16_and_f32_projection_graphs_never_share_or_prune_package_keys() {
        let temp = std::env::temp_dir().join(format!(
            "synapse-package-projection-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let cache_root = temp.join("cache");
        std::fs::create_dir_all(&cache_root).unwrap();
        let model = temp.join("model.safetensors");
        std::fs::write(&model, b"weights").unwrap();
        let name = |family, dtype, projections| {
            package_root(&cache_root, &model, family, dtype, projections, false)
                .unwrap()
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        };
        let f32_projections = name(
            ModelFamily::GteModernBert,
            OwnedDType::F16,
            ProjectionDtype::F32,
        );
        let f16_projections = name(
            ModelFamily::GteModernBert,
            OwnedDType::F16,
            ProjectionDtype::F16,
        );
        let qwen = name(ModelFamily::Qwen3, OwnedDType::F16, ProjectionDtype::F32);
        // Same weights, same dtype: the two ModernBERT graphs still get separate
        // directories.
        assert!(f32_projections.starts_with("gte-modernbert-graph-v6-bucket-policy-v2-"));
        assert!(f16_projections
            .starts_with("gte-modernbert-f16-projections-graph-v6-bucket-policy-v2-"));
        // The graphs were rebuilt with the same results: the compiled ones have a
        // newer revision than the engine identity, and the older ones are pruned.
        assert!(qwen.starts_with("qwen3-0.6b-graph-v6-bucket-policy-v2-"));
        let rebuilt = cache_root.join(qwen.replace("-graph-v6-", "-graph-v4-"));
        std::fs::create_dir_all(&rebuilt).unwrap();
        name(ModelFamily::Qwen3, OwnedDType::F16, ProjectionDtype::F32);
        assert!(
            !rebuilt.exists(),
            "graphs compiled before the rebuild survived"
        );
        assert_ne!(f32_projections, f16_projections);

        // Resolving either graph's key, in either order, prunes neither.
        for projections in [
            ProjectionDtype::F16,
            ProjectionDtype::F32,
            ProjectionDtype::F16,
        ] {
            name(ModelFamily::GteModernBert, OwnedDType::F16, projections);
            assert!(
                cache_root.join(&f32_projections).is_dir(),
                "f32-projection packages were pruned"
            );
            assert!(
                cache_root.join(&f16_projections).is_dir(),
                "f16-projection packages were pruned"
            );
        }

        // An older revision of the f16-projection graph itself is still stale.
        let stale = cache_root.join(f16_projections.replace("-graph-v6-", "-graph-v5-"));
        std::fs::create_dir_all(&stale).unwrap();
        name(
            ModelFamily::GteModernBert,
            OwnedDType::F16,
            ProjectionDtype::F16,
        );
        assert!(!stale.exists(), "stale f16-projection key survived");
        std::fs::remove_dir_all(&temp).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn remove_compiled_packages_removes_matching_model_and_preserves_other() {
        let temp = std::env::temp_dir().join(format!(
            "synapse-remove-packages-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&temp).unwrap();
        let cache_root = temp.join("cache");
        std::fs::create_dir_all(&cache_root).unwrap();

        let model_a = temp.join("model_a.safetensors");
        let model_b = temp.join("model_b.safetensors");
        std::fs::write(&model_a, b"model-a-weights").unwrap();
        std::fs::write(&model_b, b"model-b-weights").unwrap();

        // Create package directories for model_a across two dtypes and an older revision
        let root_a1 = package_root(
            &cache_root,
            &model_a,
            ModelFamily::GteModernBert,
            OwnedDType::F16,
            ProjectionDtype::F32,
            false,
        )
        .unwrap();
        let root_a2 = package_root(
            &cache_root,
            &model_a,
            ModelFamily::GteModernBert,
            OwnedDType::F32,
            ProjectionDtype::F32,
            false,
        )
        .unwrap();

        let hash_a = canonical_model_hash(&model_a);
        let older_a = cache_root.join(package_key_name(
            ModelFamily::GteModernBert.as_str(),
            GRAPH_REVISION - 1,
            BUCKET_POLICY_VERSION,
            &hash_a,
            "f16",
            "25G72",
        ));
        std::fs::create_dir_all(&older_a).unwrap();

        // Create package directories for model_b
        let root_b1 = package_root(
            &cache_root,
            &model_b,
            ModelFamily::GteModernBert,
            OwnedDType::F16,
            ProjectionDtype::F32,
            false,
        )
        .unwrap();
        let root_b2 = package_root(
            &cache_root,
            &model_b,
            ModelFamily::Qwen3,
            OwnedDType::F16,
            ProjectionDtype::F32,
            false,
        )
        .unwrap();

        // An unrelated directory in cache_root that should not be touched
        let unrelated = cache_root.join("unrelated-directory");
        std::fs::create_dir_all(&unrelated).unwrap();
        let unrelated_file = unrelated.join("some-file");
        std::fs::write(&unrelated_file, b"leave-me-alone").unwrap();

        // Write packages with known byte sizes
        let file_a1 = root_a1.join("8x128.mpsgraphpackage").join("data");
        std::fs::create_dir_all(file_a1.parent().unwrap()).unwrap();
        std::fs::write(&file_a1, b"package-data-for-model-a1").unwrap();

        let file_a2 = root_a2.join("1x512.mpsgraphpackage").join("data");
        std::fs::create_dir_all(file_a2.parent().unwrap()).unwrap();
        std::fs::write(&file_a2, b"package-data-for-model-a2-longer").unwrap();

        let older_a_file = older_a.join("data");
        std::fs::write(&older_a_file, b"older-revision-data").unwrap();

        let file_b1 = root_b1.join("8x128.mpsgraphpackage").join("data");
        std::fs::create_dir_all(file_b1.parent().unwrap()).unwrap();
        std::fs::write(&file_b1, b"package-data-for-model-b1").unwrap();

        let file_b2 = root_b2.join("1x128.mpsgraphpackage").join("data");
        std::fs::create_dir_all(file_b2.parent().unwrap()).unwrap();
        std::fs::write(&file_b2, b"package-data-for-model-b2").unwrap();

        let expected_freed_a = b"package-data-for-model-a1".len() as u64
            + b"package-data-for-model-a2-longer".len() as u64
            + b"older-revision-data".len() as u64;

        let freed_a = remove_compiled_packages(&cache_root, &model_a);
        assert_eq!(freed_a, expected_freed_a);

        // Model A directories must all be removed
        assert!(!root_a1.exists(), "root_a1 should be removed");
        assert!(!root_a2.exists(), "root_a2 should be removed");
        assert!(!older_a.exists(), "older_a should be removed");

        // Model B directories and files must be completely intact
        assert!(root_b1.exists(), "root_b1 should still exist");
        assert!(root_b2.exists(), "root_b2 should still exist");
        assert_eq!(
            std::fs::read(&file_b1).unwrap(),
            b"package-data-for-model-b1"
        );
        assert_eq!(
            std::fs::read(&file_b2).unwrap(),
            b"package-data-for-model-b2"
        );

        // Unrelated directory must be intact
        assert!(unrelated.is_dir());
        assert_eq!(std::fs::read(&unrelated_file).unwrap(), b"leave-me-alone");

        // Removing model_a again is a no-op returning 0
        assert_eq!(remove_compiled_packages(&cache_root, &model_a), 0);

        // Now remove model_b and verify it cleans up its directories
        let expected_freed_b =
            b"package-data-for-model-b1".len() as u64 + b"package-data-for-model-b2".len() as u64;
        let freed_b = remove_compiled_packages(&cache_root, &model_b);
        assert_eq!(freed_b, expected_freed_b);
        assert!(!root_b1.exists(), "root_b1 should be removed");
        assert!(!root_b2.exists(), "root_b2 should be removed");
        assert!(unrelated.is_dir());

        std::fs::remove_dir_all(&temp).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn remove_compiled_packages_returns_zero_for_missing_cache_root() {
        let temp = std::env::temp_dir().join(format!(
            "synapse-missing-cache-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let model = temp.join("model.safetensors");
        assert_eq!(
            remove_compiled_packages(&temp.join("no-such-cache"), &model),
            0
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn remove_compiled_packages_is_noop_off_macos() {
        let cache_root = Path::new("/any/cache/path");
        let model_path = Path::new("/any/model/path");
        assert_eq!(remove_compiled_packages(cache_root, model_path), 0);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod metal_capture_tests {
    use super::*;
    use serde_json::Value;
    struct Capture {
        fixture: Value,
    }
    impl runtime::ModelFamily for Capture {
        fn family_name(&self) -> &'static str {
            "capture"
        }
        fn output_dim(&self) -> usize {
            1
        }
        fn tokenizer_policy(&self) -> runtime::FamilyTokenizerPolicy {
            runtime::FamilyTokenizerPolicy {
                pad_token_id: self.fixture["pad"].as_u64().unwrap() as u32,
                terminal_token_id: None,
            }
        }
        fn embed_batch(
            &self,
            _: &mut dyn runtime::KernelProvider,
            _: &[Vec<u32>],
            _: Option<runtime::BatchShape>,
        ) -> anyhow::Result<Vec<Vec<f32>>> {
            unreachable!()
        }
        fn supports_rerank(&self) -> bool {
            true
        }
        fn rerank_batch(
            &self,
            _: &mut dyn runtime::KernelProvider,
            sequences: &[Vec<u32>],
            shape: Option<runtime::BatchShape>,
        ) -> anyhow::Result<Vec<f32>> {
            assert_eq!(
                serde_json::to_value(sequences).unwrap(),
                self.fixture["bucket_pairs"]
            );
            let (ids, mask) = runtime::pad_sequences(
                sequences,
                shape.unwrap(),
                self.tokenizer_policy().pad_token_id,
            )?;
            assert_eq!(serde_json::to_value(ids).unwrap(), self.fixture["ids"]);
            assert_eq!(serde_json::to_value(mask).unwrap(), self.fixture["mask"]);
            let pairs: Vec<Vec<u32>> =
                serde_json::from_value(self.fixture["pairs"].clone()).unwrap();
            Ok(sequences
                .iter()
                .map(|s| if *s == pairs[0] { 0.25 } else { 0.75 })
                .collect())
        }
    }
    #[test]
    fn metal_composed_pairs_and_bucket_mask_match_golden() {
        for bytes in [
            include_bytes!("../tests/fixtures/gte-reranker-modernbert-base.metal.json").as_slice(),
            include_bytes!("../tests/fixtures/qwen3-reranker-0.6b.metal.json").as_slice(),
        ] {
            let fixture: Value = serde_json::from_slice(bytes).unwrap();
            let pairs = serde_json::from_value(fixture["pairs"].clone()).unwrap();
            let shape = runtime::BatchShape { batch: 2, seq: 128 };
            let mut loaded = OwnedLoadedModel {
                family: Box::new(Capture { fixture }),
                provider: runtime::MetalProvider::new(
                    runtime::Precision::F32,
                    runtime::MetalExecutionConfig::new(runtime::Execution::Lazy, None).unwrap(),
                ),
                buckets: vec![shape],
                tokenizer_policy: TokenizerPolicy {
                    add_special_tokens: false,
                    pad_token_id: 0,
                    terminal_token_id: None,
                },
                idle_sweeper: None,
            };
            assert_eq!(
                run_rerank_bucketed(&mut loaded, pairs).unwrap().scores,
                vec![0.25, 0.75]
            );
        }
    }

    struct CountedEmbeds(Arc<Mutex<usize>>);
    impl runtime::ModelFamily for CountedEmbeds {
        fn family_name(&self) -> &'static str {
            "counted-embeds"
        }
        fn output_dim(&self) -> usize {
            1
        }
        fn tokenizer_policy(&self) -> runtime::FamilyTokenizerPolicy {
            runtime::FamilyTokenizerPolicy {
                pad_token_id: 0,
                terminal_token_id: None,
            }
        }
        fn embed_batch(
            &self,
            _: &mut dyn runtime::KernelProvider,
            sequences: &[Vec<u32>],
            _: Option<runtime::BatchShape>,
        ) -> anyhow::Result<Vec<Vec<f32>>> {
            *self.0.lock().unwrap() += 1;
            Ok(vec![vec![1.0]; sequences.len()])
        }
    }

    #[test]
    fn only_an_embedder_is_warmed_and_every_model_drops_its_idle_graphs() {
        for (embeds, warmed) in [(true, 10), (false, 0)] {
            let calls = Arc::new(Mutex::new(0));
            let model = start_serving(
                Box::new(CountedEmbeds(Arc::clone(&calls))),
                runtime::MetalProvider::new(
                    runtime::Precision::F16,
                    runtime::MetalExecutionConfig::new(runtime::Execution::Lazy, None).unwrap(),
                ),
                runtime::bucket_shapes(8192, 8192 * 8192, usize::MAX),
                embeds,
            )
            .unwrap();
            assert_eq!(*calls.lock().unwrap(), warmed);
            assert!(model.lock().unwrap().idle_sweeper.is_some());
        }
    }
}
