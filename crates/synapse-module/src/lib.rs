#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    env,
    ffi::OsString,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, LazyLock, Mutex, OnceLock,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
mod backend_availability;
mod backend_check;
mod battery;
mod catalog;
mod catalog_default;
mod catalog_migration;
mod catalog_probe;
#[cfg(test)]
mod cause_baseline_tests;
mod causes;
mod cpu_host;
mod diagnostics_findings;
mod doctor;
pub use doctor::run as run_doctor;
mod embed_job;
mod engine_start;
mod engram_catalog;
mod event_outbox;
mod health;
mod lane_certification;
mod lane_pause;
mod slot_wait;
mod store_recovery;
pub mod tls;
pub use backend_check::check_backend;
use backend_check::{
    backend_reason, catalog_floor_answers, detected_catalog_backends, resolve_worker_binary_sibling,
};
mod settings;
mod shared_tokenizers;
use catalog_migration::migrate_compiled_catalog_digests;
use shared_tokenizers::shared_tokenizer;
#[cfg(test)]
mod detection_tests;
#[cfg(test)]
mod embed_request_tests;
mod inline_budget;
mod request_tokenization;
use request_tokenization::{
    catalog_embed_batch, compose_catalog_embed, owned_rerank_pairs, preflight_catalog,
    prepare_embed_batch, reused_rerank_disclosures, tokenize_blocking, tokenize_rerank_reply,
};
#[cfg(test)]
mod rerank_readout_tests;
#[cfg(all(test, unix))]
mod store_integration_tests;
pub use synapse_store as store;
#[cfg(test)]
mod test_binaries;
pub use store::{
    SynapseStore, SynapseStoreError, RECLAIM_FREELIST_MIN_BYTES,
    RECLAIM_FREELIST_PAGE_RATIO_DIVISOR,
};
mod certify_observations;
mod media_jobs;
pub mod transcribe_host;
pub use synapse_worker_host::worker_host;
mod worker_error;
use worker_error::{engine_error_to_wire, transcribe_load_error_to_wire, worker_error_to_wire};
#[cfg(test)]
mod catalog_runtime_tests;
#[cfg(test)]
#[path = "startup_config_tests.rs"]
mod tests;
#[cfg(all(test, unix))]
mod worker_host_integration_tests;
// Catalog/media integration supplies lane identity and a host-loading closure.
// Keep speech checking separate from embedding's token-count admission runtime.
#[allow(dead_code)]
mod transcribe_self_check;

#[cfg(all(test, target_os = "macos"))]
mod catalog_token_identity_tests;
mod sqlite_integer;

use cortexkit_lease::{FileLeaseStore, LeaseHandle, LeaseKey, LeaseStore};
use cortexkit_store_types::{sqlite_store_path, Isolation, StorageBackend, StorageDescriptor};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use store::{
    JobAdmission, JobAttemptClaim, JobRecord, ModelAssetLocator, ModelCatalogEntry,
    RecommendedBatch, StorageHealthInputs, StoredModelConfig, JOB_STATE_DONE,
    JOB_STATE_FAILED_PERMANENT, JOB_STATE_FAILED_TRANSIENT, JOB_STATE_QUEUED, JOB_STATE_RUNNING,
};
use subc_client_rs::{
    async_trait,
    config::{
        ConfigDeclareRequest, ConfigReviewReply, ConfigReviewRequest, ConfigState, ConfigView,
    },
    BindDecision, ConnectionEnd, HandlerOutcome, HealthAnswer, ModuleHandler, RequestCtx,
    RouteBindRequest, RouteHandle, SubcModuleError,
};
use subc_protocol::{
    manifest::{
        build_provenance_from_source, BuildGitShaSource, Concurrency, GitTreeState, IdentityScope,
        ManagementOperation, ManagementOperationKind, ModuleManifest, ProviderRole,
    },
    ModuleHelloAckBody, Principal, PROTOCOL_VERSION, SUBC_MODULE_ID_ENV,
};
#[cfg(test)]
use synapse_core::worker_binary_file_name;
use synapse_core::{
    evaluate_cuda_floor, owned_cuda_engine_identity, worker_binary_env_var,
    worker_engine_names::{LLAMA_ENGINE, LLAMA_WORKER_ENGINE},
    worker_runtime_dir_env_var, AdmissionDecision, AdmissionRequest, CacheGcOutcome,
    CertifiedShapeEnvelope, Clock, CudaFloorDecision, EmbedEngine, EngineError, EngineErrorStage,
    EngineIdentity, ErrorClass, Fingerprint, FlashAttentionSetting, GenerateOutput,
    GenerateRequest, LaneBudgetSnapshot, LoadedModel, MachineProfile, ModelCache, ModelCacheError,
    NormalizationMode, NumericDType, NumericProfile, PoolingStrategy, QueueClass, RerankRequest,
    ResponseEnvelope, ResponseProvenance, RuntimeConfig, SanitizedTokenizer, StableError,
    SystemMachineProfileCollector, ThreadPolicyClass, TokenBatch, TokenizationError,
    TokenizedBatch, TokenizerConfig, TruncationDisclosure, Turnstile, ValidatedArtifact, Vectors,
    WorkerPooling, CUDA_WORKER_ENGINE, OWNED_CUDA_IDENTITY_DRIVER_API,
    OWNED_CUDA_MINIMUM_DEVICE_CC, OWNED_CUDA_PTX_VIRTUAL_ARCH,
};
use synapse_engine_owned::{
    engine_identity_with_projections, release_freed_memory, ModelFamily as OwnedFamily, OwnedDType,
    OwnedMetalEmbedEngine, ProjectionDtype, TokenizerPolicy as OwnedTokenizerPolicy,
    DEFAULT_ATTENTION_UNITS as OWNED_DEFAULT_ATTENTION_UNITS, FUSED_ATTENTION_DTYPE_CONFIG_KEY,
    PROJECTION_DTYPE_CONFIG_KEY,
};
use thiserror::Error;
use tokio::sync::{Notify, Semaphore};
use tracing::Instrument;
use url::Url;

pub const DEFAULT_MODULE_ID: &str = "synapse";

/// The components this module logs under, one per `tracing` target it emits.
///
/// The fleet logger derives a line's logger name from the target, rooted at the
/// module id: an event sent to target `perf` renders as `synapse.perf`, and
/// that dotted name is what the `CK_LOG` filter matches on
/// (`CK_LOG=error,synapse.perf=info`). Nothing registers this list at runtime —
/// the logger accepts any target, because refusing one inside a logging call
/// would be a worse failure than an undeclared name. The list is therefore
/// documentation, and the source of the manifest's `--loggers` declaration when
/// that lands.
pub const LOG_LOGGERS: &[&str] = &[
    "perf",        // Periodic activity and per-request completion metrics.
    "worker",      // Lines forwarded from supervised worker processes.
    "admission",   // Job admission, refusal, and completion decisions.
    "cert",        // Certification, staleness, and profile rotation events.
    "maintenance", // Garbage collection and temporary-data sweeps.
    "config",      // Configuration loading and validation failures.
];

const DEFAULT_TRANSIENT_RETRY_AFTER_MS: u64 = 100;

#[derive(Clone)]
struct SynapseHandler {
    inner: Arc<SynapseHandlerInner>,
}

struct SynapseHandlerInner {
    module_id: String,
    state: OnceLock<Arc<ModuleState>>,
    startup: engine_start::Startup,
    singleton: Mutex<startup::Singleton>,
    /// The latest settings that count without a restart. The lock orders a change
    /// of them and the end of a start, so that neither overwrites the other.
    live_settings: Mutex<settings::LiveSettings>,
    #[cfg(feature = "test-support")]
    initialize_count: std::sync::atomic::AtomicUsize,
    media_principals: Mutex<HashMap<RouteHandle, String>>,
    /// The `flow_id` from each bound route's scope, for routes the daemon
    /// opened on behalf of a flow (an automation acting for its owner).
    /// Recorded at bind; `flow_refusal` uses it to refuse methods on such
    /// routes.
    flow_routes: Mutex<HashMap<RouteHandle, String>>,
    diagnostics_routes: Mutex<HashMap<RouteHandle, bool>>,
    /// How the daemon connection ended, set once by the SDK's end-of-connection
    /// callback and read by the `synapse stopped` log line.
    connection_end: Arc<OnceLock<ConnectionEnd>>,
    /// When the handler was built, just before serving; the stop line reports
    /// uptime from it.
    started: std::time::Instant,
}

fn module_state_machine_profile_hashes(profile: &MachineProfile) -> (String, String) {
    (profile.hash(), profile.revisioned_hash())
}

struct ModuleState {
    module_id: String,
    store: Arc<SynapseStore>,
    module_generation: u64,
    machine_profile: MachineProfile,
    /// `MachineProfile::hash()`, for the health field of that name.
    machine_profile_hash: String,
    /// Revisioned hash used by catalog self-checks and rotation health.
    revisioned_machine_profile_hash: String,
    profile_activation_epoch: u64,
    runtime: Arc<RuntimeState>,
    model_cache: Arc<ModelCache>,
}

#[derive(Debug, Deserialize)]
struct MethodEnvelope {
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct WireOperationError {
    code: String,
    class: ErrorClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retry_after_ms: Option<u64>,
    safe_to_retry_same_request: bool,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    details: Option<Value>,
}

impl WireOperationError {
    fn because(mut self, cause: impl Into<Option<cortexkit_causes::Cause>>) -> Self {
        if let Some(cause) = cause.into() {
            causes::attach_to_detail(&mut self.details, cause);
        }
        self
    }

    fn before_start(mut self) -> Self {
        causes::mark_not_started(&mut self.details);
        self
    }

    fn from_stable(error: StableError, message: impl Into<String>) -> Self {
        let retry_after_ms = match error.class {
            ErrorClass::Transient => Some(
                error
                    .retry_after_ms
                    .unwrap_or(DEFAULT_TRANSIENT_RETRY_AFTER_MS),
            ),
            ErrorClass::Permanent => error.retry_after_ms,
        };
        Self {
            code: serde_json::to_value(error.code)
                .expect("stable error code serializes")
                .as_str()
                .expect("stable error code is a string")
                .to_string(),
            class: error.class,
            retry_after_ms,
            safe_to_retry_same_request: error.safe_to_retry_same_request,
            message: message.into(),
            details: error.details.map(Value::Object),
        }
    }
}

/// Bytes published by `ck-synapse --causes` and in the release assets.
pub fn causes_json() -> &'static [u8] {
    include_bytes!("../causes.json")
}

struct RuntimeState {
    findings_changed: Arc<Notify>,
    findings_recompute: Mutex<()>,
    certify_observation: bool,
    media: media_jobs::Runtime,
    ane_direct: AneDirectConfig,
    hf_endpoint: String,
    release_catalog: catalog::Catalog,
    certified_lanes: lane_certification::CertifiedLanes,
    battery: battery::Battery,
    backends: backend_availability::BackendAvailability,
    catalog_locks: Mutex<BTreeMap<String, Arc<tokio::sync::Mutex<()>>>>,
    serving_gates: Mutex<BTreeMap<String, Arc<tokio::sync::RwLock<()>>>>,
    lane_execution_locks: Mutex<BTreeMap<String, Arc<LaneExecutionLock>>>,
    /// Each lane's in-flight numerical self-check, for callers to join.
    lane_checks: Mutex<BTreeMap<String, tokio::sync::watch::Receiver<LaneCheckOutcome>>>,
    validated_readiness: Mutex<ValidatedReadinessCache>,
    #[cfg(test)]
    profile_check_passes_for_test: Mutex<bool>,
    #[cfg(test)]
    lane_check_tasks: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    model_load_tasks: std::sync::atomic::AtomicUsize,
    /// Holds a certification caller between its fast-path miss and joining
    /// the lane's check.
    #[cfg(test)]
    fast_path_gate: Mutex<Option<(Arc<Notify>, Arc<Notify>)>>,
    #[cfg(test)]
    resolver_ready_delay: Mutex<Option<Duration>>,
    /// Fails the next model load instead of starting an engine.
    #[cfg(test)]
    injected_load_failure: Mutex<Option<WireOperationError>>,
    /// Holds a request between tokenizing for its catalog lane and resolving
    /// the lane's model.
    #[cfg(test)]
    tokenized_gate: Mutex<Option<(Arc<Notify>, Arc<Notify>)>>,
    download_locks: Mutex<BTreeMap<String, Arc<Mutex<()>>>>,
    download_bytes: Mutex<BTreeMap<String, (u64, u64)>>,
    download_timing: catalog_fetch::Timing,
    /// Serializes bookkeeping on the model folder: checking or changing which
    /// catalog models are installed, publishing and deleting their files.
    /// Hold it only for that. Hashing, converting, starting a worker and loading
    /// happen after it is released, under a `CatalogLoadLease` that removal and
    /// `cache.gc` respect (see `catalog_disk`), so a load that takes minutes
    /// never blocks another caller here.
    ///
    /// Lock order, outermost first:
    /// 1. A lane's guards. A speech lane: `lane_serving_gate`, then its host
    ///    owner (`media.lanes`), then `catalog_lane_lock`, the order a running
    ///    recording takes them in. Any other lane: `catalog_lane_lock`, then
    ///    `lane_serving_gate`.
    /// 2. The preparation lock of the model (`catalog_preparations`).
    /// 3. A download's publish fence (`download_locks`).
    /// 4. `catalog_disk`.
    /// 5. The short maps below and SQLite.
    ///
    /// The locks of a model run (see `lane_serving_gate`) and their turnstiles
    /// come after a lane's serving guard. Never wait for one of them while
    /// holding a lock of steps 2 to 5: a Qwen3-ASR recording loads its engines
    /// while it holds an execution permit, and that load takes those locks.
    ///
    /// Code holding `catalog_disk` may try a guard of step 1 but never waits
    /// for one. The media gate and `catalog_disk` are never held together: every
    /// speech call needs that gate. Both locks block their thread, so an async
    /// handler takes them inside `spawn_blocking`.
    catalog_disk: Mutex<()>,
    /// Loads per lane between their install check and the end of loading.
    catalog_loads: Mutex<BTreeMap<String, usize>>,
    /// One lock per catalog model whose files are being checked or converted.
    catalog_preparations: Mutex<BTreeMap<String, Arc<Mutex<()>>>>,
    self_check_holders: Mutex<BTreeMap<String, String>>,
    catalog_jobs: Mutex<BTreeMap<String, String>>,
    embed_digest_writers: embed_job::DigestWriters,
    embed_job_texts: embed_job::JobTexts,
    inline: InlineConfig,
    jobs: JobConfig,
    log: LogConfig,
    microllm_max_tokens: u32,
    cache_max_bytes: u64,
    scheduler: Arc<Mutex<InlineScheduler>>,
    execution: Arc<Semaphore>,
    /// Where bulk work queues before it joins the queue for `execution`.
    execution_turnstile: Arc<Turnstile>,
    execution_stats: Arc<Mutex<InlineExecutionStats>>,
    control_loads: Arc<Semaphore>,
    ane_supervisor: Mutex<Option<worker_host::ane_residency::AneResidencySupervisor>>,
    /// Captured at startup for production; unit tests must configure a path in
    /// their store fixture instead of falling back to the machine-wide lock.
    #[cfg(unix)]
    ane_lane_lock_path: Option<PathBuf>,
    #[cfg(all(test, unix))]
    ane_lane_test_root: Option<PathBuf>,
    unwritten_embed_failures: embed_job::UnwrittenFailures,
    unwritten_download_failures: catalog_download_job::UnwrittenFailures,
    lane_pause: lane_pause::LanePause,
    catalog: Arc<Mutex<BTreeMap<String, ModelSlot>>>,
    /// Until when a model from the settings isn't loaded again, for models
    /// whose last load failed with an error that may be retried.
    failed_load_waits: Mutex<BTreeMap<String, tokio::time::Instant>>,
    /// Catalog lanes with a failed load that a request has been told of.
    told_load_failures: Mutex<BTreeSet<String>>,
    /// The worker crashes of each lane. They must outlive its engine, which
    /// ends with a load that fails.
    lane_crashes: Mutex<BTreeMap<String, worker_host::LaneCrashes>>,
    admission_telemetry: Arc<AdmissionTelemetry>,
    activity_telemetry: Arc<ActivityTelemetry>,
}

struct ModelSlot {
    spec: StoredModelConfig,
    loaded: Option<Arc<EmbeddingModel>>,
    state: ModelRuntimeState,
    notify: Arc<Notify>,
    last_cold_load_ms: Option<f64>,
}

#[derive(Clone)]
struct ModelSlotSnapshot {
    spec: StoredModelConfig,
    loaded: Option<Arc<EmbeddingModel>>,
    state: ModelRuntimeState,
    notify: Arc<Notify>,
    last_cold_load_ms: Option<f64>,
}

#[derive(Default)]
struct ValidatedReadinessCache {
    revision: u64,
    models: BTreeMap<String, ValidatedReadiness>,
}

struct ValidatedReadiness {
    model: std::sync::Weak<EmbeddingModel>,
    check_id: String,
    generation: u64,
    install_validated: bool,
}

#[derive(Clone, Debug)]
enum ModelRuntimeState {
    Unloaded,
    Validating,
    Loading,
    Ready,
    Failed(WireOperationError),
}

struct InlineScheduler {
    in_flight_bytes: u64,
}

const EXECUTION_WAIT_SAMPLE_LIMIT: usize = 256;

struct InlineExecutionStats {
    waiters: u64,
    in_flight: u64,
    wait_samples_ms: VecDeque<f64>,
}

#[derive(Default)]
struct ActivityTelemetry {
    by_model: Mutex<BTreeMap<String, u64>>,
    completed_tokens: AtomicU64,
    inline_sequence: AtomicU64,
    #[cfg(unix)]
    packed_preparations: Mutex<BTreeMap<String, Arc<PackedPreparation>>>,
}

#[cfg(unix)]
struct PackedPreparation {
    runtime: std::sync::Weak<RuntimeState>,
    model: std::sync::Weak<EmbeddingModel>,
    executor: tokio::runtime::Handle,
    state: Mutex<PackedPreparationState>,
}

#[cfg(unix)]
#[derive(Default)]
struct PackedPreparationState {
    running: bool,
    retry: bool,
    finished: bool,
}

struct InlineExecutionPermit {
    _permit: tokio::sync::OwnedSemaphorePermit,
    stats: Arc<Mutex<InlineExecutionStats>>,
}

impl Drop for InlineExecutionPermit {
    fn drop(&mut self) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.in_flight = stats.in_flight.saturating_sub(1);
        }
    }
}

struct InlineAdmission {
    scheduler: Arc<Mutex<InlineScheduler>>,
    request_bytes: u64,
    deadline: tokio::time::Instant,
}

impl InlineAdmission {
    fn deadline(&self) -> tokio::time::Instant {
        self.deadline
    }
}

struct InlineWorkBudget {
    deadline: Option<tokio::time::Instant>,
    job_id: String,
    started: Instant,
}

impl Drop for InlineAdmission {
    fn drop(&mut self) {
        if let Ok(mut scheduler) = self.scheduler.lock() {
            scheduler.in_flight_bytes =
                scheduler.in_flight_bytes.saturating_sub(self.request_bytes);
        }
    }
}

struct EmbeddingModel {
    model_id: String,
    task: ModelTask,
    loaded_model: LoadedModel,
    backend: EmbedBackend,
    /// The same tokenizer as in every other loaded lane with the same tokenizer
    /// file and settings.
    tokenizer: Arc<SanitizedTokenizer>,
    fingerprint: Fingerprint,
    engine_identity: EngineIdentity,
    owned_tokenizer_policy: Option<OwnedTokenizerPolicy>,
    view: EngineView,
}

#[derive(Clone, Debug, Default)]
struct ExecutionModelInfo {
    dims: Option<usize>,
    buckets: Option<Vec<usize>>,
    dtype: Option<String>,
}

#[cfg(feature = "test-support")]
mod test_deterministic;

fn dtype_for_slot(spec: &StoredModelConfig, exec_dtype: Option<String>) -> Option<String> {
    if let Some(dtype) = exec_dtype {
        return Some(dtype);
    }
    if let Some(owned_dtype) = &spec.owned_dtype {
        return Some(owned_dtype.clone());
    }
    match spec.engine.as_str() {
        CUDA_WORKER_ENGINE => Some("f16".to_string()),
        _ => None,
    }
}

fn device_class_for_engine(engine: &str) -> Option<String> {
    match engine {
        "owned-metal" => Some("metal".to_string()),
        CUDA_WORKER_ENGINE | "cuda" => Some("cuda".to_string()),
        "owned-cpu" | LLAMA_ENGINE | LLAMA_WORKER_ENGINE => Some("cpu".to_string()),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ModelTask {
    Embed,
    Rerank,
    Generate,
    ReadPage,
}

impl ModelTask {
    fn as_str(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::Rerank => "rerank",
            Self::Generate => "generate",
            Self::ReadPage => "read_page",
        }
    }
}

fn execution_lane(model: &EmbeddingModel) -> &'static str {
    execution_lane_for_engine(&model.engine_identity.engine)
}

/// The lane name operators see in `job done` log lines for each engine.
fn execution_lane_for_engine(engine: &str) -> &'static str {
    match engine {
        "owned-metal" => "metal",
        synapse_core::ANE_DIRECT_WORKER_ENGINE => "ane-direct",
        CUDA_WORKER_ENGINE => "cuda",
        synapse_core::VULKAN_WORKER_ENGINE => "vulkan",
        "owned-cpu" => "cpu",
        LLAMA_ENGINE | LLAMA_WORKER_ENGINE => "llama",
        _ => "unknown",
    }
}

#[derive(Clone)]
enum EmbedBackend {
    #[cfg(feature = "test-support")]
    TestDeterministic(Arc<test_deterministic::TestDeterministic>),
    #[cfg(unix)]
    DirectAne(Arc<worker_host::ane_residency::DirectAneEngine>),
    Owned(Arc<Mutex<OwnedMetalEmbedEngine>>),
    Cpu(Arc<cpu_host::CpuHost>),
    Worker(Arc<Mutex<worker_host::WorkerEngine>>),
}

struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        now_ms()
    }
}

#[cfg(test)]
#[path = "catalog_lane_tests.rs"]
mod catalog_lane_tests;

mod catalog_disk;
mod catalog_remove;
#[cfg(test)]
mod catalog_remove_tests;
use catalog_remove::models_remove;

#[cfg(test)]
mod request_path_tests;
#[cfg(test)]
mod search_priority_tests;

fn request_bytes_for_texts<'text>(texts: impl IntoIterator<Item = &'text str>) -> u64 {
    texts.into_iter().map(|text| text.len() as u64 + 128).sum()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

mod startup;
#[cfg(test)]
use startup::*;
pub use startup::{run_from_env, ModuleError};
mod module_config;
use module_config::*;
mod admission;
use admission::*;
mod execution;
use execution::*;
mod dispatch;
mod page_read;
pub use dispatch::manifest_json;
use dispatch::*;
mod embed_requests;
use embed_requests::*;
mod rerank_requests;
use rerank_requests::*;
mod generate_requests;
use generate_requests::*;
mod embed_job_runtime;
use embed_job_runtime::*;
mod model_operations;
use model_operations::*;
mod model_inventory;
use model_inventory::*;
mod model_loading;
pub use model_loading::llama_backend_contract_runtime_config;
use model_loading::*;
mod model_cache_operations;
use health::module_health;
use model_cache_operations::*;
mod catalog_model_config;
use catalog_model_config::*;
mod catalog_runtime;
pub use catalog_runtime::certification_catalog;
use catalog_runtime::*;
mod catalog_downloads;
use catalog_downloads::*;
mod catalog_download_job;
use catalog_download_job::*;
mod catalog_fetch;
mod catalog_storage;
use catalog_storage::*;
mod catalog_readiness;
use catalog_readiness::*;
use certify_observations::attach_certify_observation;
mod integrity;
use integrity::*;
