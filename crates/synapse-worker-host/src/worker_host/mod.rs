use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use synapse_core::{
    decode_f32_frame, encode_i32_frame, worker_engine_names::LLAMA_WORKER_ENGINE, EmbedEngine,
    EngineError, EngineErrorStage, EngineIdentity, EngineRiskClass, ExpectedHelloBinding,
    GenerateEngine, GenerateOutput, GenerateRequest, LoadedModel, RerankEngine, RerankRequest,
    RerankScores, RuntimeConfig, TokenBatch, TokenIds, TransportError, ValidatedArtifact, Vector,
    Vectors, WorkerCandidate, WorkerPooling, WorkerRequest, WorkerResponse, WorkerSequence,
    WorkerTokenItem, WorkerTransportStream, DEFAULT_MAX_FRAME_BYTES,
};
use thiserror::Error;
use tokio::process::{Child, Command};
use tokio::runtime::Runtime;

pub mod ane_residency;
mod asr;
pub use asr::{AsrTranscribeInput, AsrTranscription};
mod engine;
mod recovery;
mod request;
mod spawn;
#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;
mod worker_logs;
use worker_logs::{spawn_pipe_reader, LogRing, WorkerForwardLimiter, WorkerLogContext};
#[cfg(all(test, unix))]
mod quarantine_tests;

// A finite cool-down lets a quarantined lane recover unattended. There is no
// manual re-check to lift a quarantine, so every lane gets the same cool-down.
pub const QUARANTINE_COOLDOWN: Duration = Duration::from_secs(600);
mod errors;
mod exit_fence;
mod liveness;
mod silence;
#[cfg(all(unix, any(test, feature = "test-support")))]
pub mod test_support;
mod transcribe;
#[cfg(all(unix, any(test, feature = "test-support")))]
use synapse_core::{read_json, read_raw, write_json, write_raw};
#[cfg(all(test, unix))]
mod framing_tests;
#[cfg(all(test, unix))]
mod progress_tests;

#[derive(Clone, Debug)]
pub struct CrashBudget {
    pub max_crashes: usize,
}

impl Default for CrashBudget {
    fn default() -> Self {
        Self { max_crashes: 2 }
    }
}

#[derive(Clone, Debug)]
pub struct WorkerHostConfig {
    /// Signals diagnostic readers when a crash quarantine is entered or released.
    pub findings_changed: Option<Arc<tokio::sync::Notify>>,
    pub worker_bin: PathBuf,
    pub runtime_dir: PathBuf,
    pub worker_id: String,
    pub max_frame: u32,
    pub handshake_timeout: Duration,
    /// Direct-ANE request timeout; catalog exchanges use fixed idle windows.
    pub request_timeout: Duration,
    pub crash_budget: CrashBudget,
    pub extra_args: Vec<String>,
    pub pooling: WorkerPooling,
    pub normalize: bool,
    /// Stable catalog model identity attached to forwarded worker diagnostics.
    pub model_id: Option<String>,
    /// Selected lane ID from the release catalog's reserved-ID lookup, not a
    /// profile flag or arbitrary model-name convention. None for free-form models.
    pub catalog_lane: Option<String>,
    /// Shared stdout/stderr forwarding budget for this worker process.
    pub worker_forward_lines_per_sec: u32,
    /// Optional catalog identity used by engines that share this generic host.
    pub engine_identity: Option<EngineIdentity>,
    /// Owned-CUDA has one process per stable model specification. Including
    /// the worker id in the crash key keeps equal artifacts isolated.
    pub isolate_crash_key_by_worker_id: bool,
    /// Manifest digest and kernel revision an owned worker's HELLO must carry.
    /// Set only for lanes bound to the model manifest; `None` keeps the
    /// handshake that accepts a HELLO without either field.
    pub expected_hello_binding: Option<ExpectedHelloBinding>,
    /// Direct-ANE lane lock the spawned worker inherits as its stdin, so the
    /// lock stays held until this worker has exited too. See
    /// [`ane_residency::AneDirectLaneLock`].
    pub inherited_lane_lock: Option<Arc<std::fs::File>>,
}

impl WorkerHostConfig {
    pub fn new(worker_bin: impl Into<PathBuf>, runtime_dir: impl Into<PathBuf>) -> Self {
        Self {
            findings_changed: None,
            worker_bin: worker_bin.into(),
            runtime_dir: runtime_dir.into(),
            worker_id: "default".to_string(),
            max_frame: DEFAULT_MAX_FRAME_BYTES,
            handshake_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(30),
            crash_budget: CrashBudget::default(),
            extra_args: Vec::new(),
            pooling: WorkerPooling::Mean,
            normalize: true,
            model_id: None,
            catalog_lane: None,
            worker_forward_lines_per_sec: 50,
            engine_identity: None,
            isolate_crash_key_by_worker_id: false,
            expected_hello_binding: None,
            inherited_lane_lock: None,
        }
    }
}

#[derive(Debug, Error)]
pub enum WorkerHostError {
    #[error("worker I/O: {0}")]
    Io(#[from] io::Error),
    #[error("worker JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("worker protocol: {0}")]
    Protocol(String),
    #[error("worker protocol version {advertised:?} is unsupported; required {required}")]
    ProtocolVersion {
        advertised: Option<u8>,
        required: u8,
    },
    #[error("worker returned {code}: {msg}")]
    WorkerErr { code: String, msg: String },
    #[error("worker refused for lack of device memory: {msg}")]
    DeviceMemoryExhausted { msg: String, admission: bool },
    /// The worker's HELLO was refused because its manifest digest or kernel
    /// revision differs from the lane's (`manifest_mismatch`,
    /// `kernel_revision_mismatch`). Distinct from a worker `ERR` at LOAD.
    #[error("worker HELLO refused with {code}: {msg}")]
    HelloRefused { code: String, msg: String },
    #[error("engine_crashed at {stage}: {detail}")]
    EngineCrashed {
        stage: String,
        detail: String,
        stderr_tail: String,
    },
    #[error("model/config is quarantined after repeated worker crashes: {key}")]
    Quarantined {
        key: String,
        retry_after_ms: Option<u64>,
    },
}

struct WorkerConnection {
    stream: WorkerTransportStream,
    child: Child,
    logs: LogRing,
    worker_generation: u64,
    packed: Option<synapse_core::PackedCapability>,
    /// Frame limit agreed in the handshake: the smaller of ours and the worker's.
    max_frame: u32,
    unusable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerModelInfo {
    pub dims: usize,
    pub cold_load_ms: u64,
    pub buckets: Option<Vec<usize>>,
}

#[derive(Clone, Debug)]
struct LoadedWorkerModel {
    asr_residency: Option<synapse_core::worker_protocol::AsrResidency>,
    crash_key: String,
    artifact: ValidatedArtifact,
    runtime_config: RuntimeConfig,
    worker_model_ref: Option<String>,
    dims: usize,
    cold_load_ms: u64,
    buckets: Option<Vec<usize>>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WorkerHostHealth {
    pub worker_connected: bool,
    pub tracked_models: usize,
    pub loaded_worker_models: usize,
    pub crash_count_window: usize,
    pub quarantined_models: usize,
    pub degraded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub placement_share: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WorkerPing {
    pub rss_mb: u64,
    pub models_loaded: usize,
    pub placement_share: Option<f64>,
}

pub struct WorkerHost {
    config: WorkerHostConfig,
    connection: Option<WorkerConnection>,
    loaded_models: HashMap<String, LoadedWorkerModel>,
    quarantined: HashSet<String>,
    quarantine_until: HashMap<String, Instant>,
    #[cfg(any(test, feature = "test-support"))]
    clock: Option<Instant>,
    #[cfg(any(test, feature = "test-support"))]
    test_idle_window: Option<Duration>,
    #[cfg(any(test, feature = "test-support"))]
    test_setup_window: Option<Duration>,
    // Consecutive compute faults survive reloads and health PINGs. Only a
    // fully drained successful serving call clears them, never caller expiry.
    crashes: HashMap<String, usize>,
    last_placement_share: Option<f64>,
    request_counter: u64,
    model_counter: u64,
    log_context: Arc<Mutex<WorkerLogContext>>,
    forward_limiter: Arc<Mutex<WorkerForwardLimiter>>,
    exit_fence: exit_fence::ExitFence,
}

impl WorkerHost {
    pub fn new(config: WorkerHostConfig) -> Self {
        let forward_limiter = Arc::new(Mutex::new(WorkerForwardLimiter::new(
            config.worker_forward_lines_per_sec,
        )));
        Self {
            config,
            connection: None,
            loaded_models: HashMap::new(),
            quarantined: HashSet::new(),
            quarantine_until: HashMap::new(),
            #[cfg(any(test, feature = "test-support"))]
            clock: None,
            #[cfg(any(test, feature = "test-support"))]
            test_idle_window: None,
            #[cfg(any(test, feature = "test-support"))]
            test_setup_window: None,
            crashes: HashMap::new(),
            last_placement_share: None,
            request_counter: 0,
            model_counter: 0,
            log_context: Arc::new(Mutex::new(WorkerLogContext::default())),
            forward_limiter,
            exit_fence: Default::default(),
        }
    }

    pub fn request_count(&self) -> u64 {
        self.request_counter
    }

    /// Capability from the currently connected worker's validated HELLO.
    pub fn packed_capability(&self) -> Option<&synapse_core::PackedCapability> {
        self.connection
            .as_ref()
            .and_then(|connection| connection.packed.as_ref())
    }

    fn set_log_job_id(&self, job_id: Option<&str>) {
        if let Ok(mut context) = self.log_context.lock() {
            context.job_id = job_id.map(str::to_owned);
        }
    }

    pub async fn load_model(
        &mut self,
        artifact: &ValidatedArtifact,
        cfg: &RuntimeConfig,
    ) -> Result<LoadedModel, WorkerHostError> {
        let artifact_path = artifact_path(cfg)?;
        let crash_key = crash_key(
            &artifact_path,
            cfg,
            self.config
                .isolate_crash_key_by_worker_id
                .then_some(self.config.worker_id.as_str()),
        );
        if let Some(error) = self.quarantine_error(&crash_key) {
            return Err(error);
        }

        let (worker_model_ref, dims, cold_load_ms, buckets, asr_residency) = self
            .load_worker_model_ref(artifact, cfg, &crash_key)
            .await?;
        let stable_model_id = format!("host-model-{}", self.model_counter);
        self.model_counter = self.model_counter.saturating_add(1);
        self.loaded_models.insert(
            stable_model_id.clone(),
            LoadedWorkerModel {
                crash_key,
                artifact: artifact.clone(),
                runtime_config: cfg.clone(),
                worker_model_ref: Some(worker_model_ref),
                dims,
                cold_load_ms,
                buckets,
                asr_residency,
            },
        );
        Ok(LoadedModel {
            model_id: stable_model_id,
        })
    }

    pub async fn unload(&mut self, model: &LoadedModel) -> Result<(), WorkerHostError> {
        self.close_unusable_connection().await;
        let Some(loaded) = self.loaded_models.remove(&model.model_id) else {
            return Ok(());
        };
        if self.quarantined.remove(&loaded.crash_key) {
            if let Some(notify) = &self.config.findings_changed {
                notify.notify_one();
            }
        }
        self.quarantine_until.remove(&loaded.crash_key);
        self.crashes.remove(&loaded.crash_key);
        let Some(worker_model_ref) = loaded.worker_model_ref else {
            return Ok(());
        };
        let req_id = self.next_req_id("unload");
        let request = WorkerRequest::Unload {
            req_id: req_id.clone(),
            model_ref: worker_model_ref,
        };
        match self.send_request(request, None, false).await {
            Ok((WorkerResponse::Unloaded { req_id: got }, _)) => {
                ensure_req_id(&req_id, &got)?;
                Ok(())
            }
            Ok((WorkerResponse::Err { code, msg, .. }, _)) => {
                Err(WorkerHostError::WorkerErr { code, msg })
            }
            Ok((other, _)) => Err(WorkerHostError::Protocol(format!(
                "UNLOAD returned unexpected response {other:?}"
            ))),
            Err(error @ WorkerHostError::EngineCrashed { .. }) => {
                self.record_crash_and_maybe_restart(loaded.crash_key).await;
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    pub async fn ping(&mut self) -> Result<WorkerPing, WorkerHostError> {
        self.exit_fence_check()?;
        let req_id = self.next_req_id("ping");
        let response = self
            .send_request(
                WorkerRequest::Ping {
                    req_id: req_id.clone(),
                },
                None,
                false,
            )
            .await;
        let (response, _) = match response {
            Ok(response) => response,
            Err(error @ WorkerHostError::EngineCrashed { .. }) => {
                // Charge a dead worker to the same crash budget as serving requests.
                let crash_keys = self
                    .loaded_models
                    .values()
                    .map(|model| model.crash_key.clone())
                    .collect::<Vec<_>>();
                for key in crash_keys {
                    self.record_crash_and_maybe_restart(key).await;
                }
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        match response {
            WorkerResponse::Pong {
                req_id: got,
                rss_mb,
                models_loaded,
                placement_share,
                ..
            } => {
                ensure_req_id(&req_id, &got)?;
                self.last_placement_share = placement_share;
                Ok(WorkerPing {
                    rss_mb,
                    models_loaded,
                    placement_share,
                })
            }
            WorkerResponse::Err { code, msg, .. } => Err(WorkerHostError::WorkerErr { code, msg }),
            other => Err(WorkerHostError::Protocol(format!(
                "PING returned unexpected response {other:?}"
            ))),
        }
    }

    fn next_req_id(&mut self, prefix: &str) -> String {
        let req_id = format!("{prefix}-{}", self.request_counter);
        self.request_counter += 1;
        req_id
    }

    pub fn model_info(&self, model_id: &str) -> Option<WorkerModelInfo> {
        self.loaded_models.get(model_id).map(|m| WorkerModelInfo {
            dims: m.dims,
            cold_load_ms: m.cold_load_ms,
            buckets: m.buckets.clone(),
        })
    }

    pub fn health_snapshot(&mut self) -> WorkerHostHealth {
        let crash_count_window = self.crashes.values().sum();
        let loaded_worker_models = self
            .loaded_models
            .values()
            .filter(|loaded| loaded.worker_model_ref.is_some())
            .count();
        WorkerHostHealth {
            worker_connected: self
                .connection
                .as_ref()
                .is_some_and(|connection| !connection.unusable),
            tracked_models: self.loaded_models.len(),
            loaded_worker_models,
            crash_count_window,
            quarantined_models: self.quarantined.len(),
            degraded: crash_count_window > 0 || !self.quarantined.is_empty(),
            placement_share: self.last_placement_share,
        }
    }

    fn model_quarantined(&self, model: &LoadedModel) -> bool {
        self.loaded_models
            .get(&model.model_id)
            .is_some_and(|loaded| {
                self.quarantined.contains(&loaded.crash_key)
                    && self
                        .quarantine_until
                        .get(&loaded.crash_key)
                        .is_none_or(|until| self.now() < *until)
            })
    }

    pub(super) async fn ensure_worker_model(
        &mut self,
        model: &LoadedModel,
    ) -> Result<(String, String), WorkerHostError> {
        self.close_unusable_connection().await;
        let loaded = self
            .loaded_models
            .get(&model.model_id)
            .cloned()
            .ok_or_else(|| {
                WorkerHostError::Protocol(format!("unknown loaded model {}", model.model_id))
            })?;
        if let Some(error) = self.quarantine_error(&loaded.crash_key) {
            return Err(error);
        }
        if self.connection.is_some() {
            if let Some(worker_model_ref) = loaded.worker_model_ref {
                return Ok((worker_model_ref, loaded.crash_key));
            }
        }

        let (worker_model_ref, dims, cold_load_ms, buckets, asr_residency) = self
            .load_worker_model_ref(&loaded.artifact, &loaded.runtime_config, &loaded.crash_key)
            .await?;
        if let Some(entry) = self.loaded_models.get_mut(&model.model_id) {
            entry.worker_model_ref = Some(worker_model_ref.clone());
            entry.dims = dims;
            entry.cold_load_ms = cold_load_ms;
            entry.buckets = buckets;
            entry.asr_residency = asr_residency;
        }
        Ok((worker_model_ref, loaded.crash_key))
    }

    async fn load_worker_model_ref(
        &mut self,
        artifact: &ValidatedArtifact,
        cfg: &RuntimeConfig,
        crash_key: &str,
    ) -> Result<
        (
            String,
            usize,
            u64,
            Option<Vec<usize>>,
            Option<synapse_core::worker_protocol::AsrResidency>,
        ),
        WorkerHostError,
    > {
        if let Some(error) = self.quarantine_error(crash_key) {
            return Err(error);
        }
        self.exit_fence_check()?;
        let artifact_path = artifact_path(cfg)?;
        let req_id = self.next_req_id("load");
        let request = WorkerRequest::Load {
            req_id: req_id.clone(),
            artifact_path: artifact_path.to_string_lossy().to_string(),
            artifact_digest: artifact.digest.clone(),
            format: artifact.format.clone(),
            runtime_config: cfg.values.clone(),
        };
        match self.send_request(request, None, false).await {
            Ok((
                WorkerResponse::Loaded {
                    req_id: got,
                    model_ref,
                    dims,
                    cold_load_ms,
                    buckets,
                    transcribe_revision,
                    asr_revision,
                    asr_residency,
                    ..
                },
                _,
            )) => {
                ensure_req_id(&req_id, &got)?;
                if artifact.format == synapse_core::QWEN3_ASR_FORMAT {
                    if let Err(error) = asr::validate_loaded(&cfg.values, asr_revision.as_deref()) {
                        // The worker may have replaced its model arena even with a bad revision.
                        self.kill_current().await;
                        return Err(error);
                    }
                } else {
                    crate::exchange::validate_worker_load(
                        cfg,
                        self.connection
                            .as_ref()
                            .map_or(self.config.max_frame, |connection| connection.max_frame),
                        transcribe_revision.as_ref(),
                    )?;
                }
                Ok((model_ref, dims, cold_load_ms, buckets, asr_residency))
            }
            Ok((response @ WorkerResponse::Err { .. }, _)) => Err(self.load_refusal(response)),
            Ok((other, _)) => Err(WorkerHostError::Protocol(format!(
                "LOAD returned unexpected response {other:?}"
            ))),
            Err(error @ WorkerHostError::EngineCrashed { .. }) => {
                self.record_crash_and_maybe_restart(crash_key.to_string())
                    .await;
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
}
pub struct WorkerEngine {
    /// Present from construction until [`Drop`], which moves the runtime to a
    /// teardown thread: both `Runtime::block_on` and `Runtime::drop` panic on
    /// a thread that is currently driving another tokio runtime, and engine
    /// values dropped from module state teardown are dropped on exactly such
    /// a thread.
    runtime: Option<Runtime>,
    host: Arc<Mutex<WorkerHost>>,
    /// How long [`Drop`] waits for the teardown thread. Always
    /// [`TEARDOWN_BUDGET`] in production; a field only so a test can prove the
    /// wait happens without spending the real budget to do it.
    teardown_budget: Duration,
}

impl WorkerEngine {
    pub fn new(config: WorkerHostConfig) -> Result<Self, WorkerHostError> {
        let runtime = synapse_core::thread_guard::protected_multi_thread_runtime()
            .map_err(|error| WorkerHostError::Protocol(format!("create tokio runtime: {error}")))?;
        Ok(Self {
            runtime: Some(runtime),
            host: Arc::new(Mutex::new(WorkerHost::new(config))),
            teardown_budget: TEARDOWN_BUDGET,
        })
    }

    /// The engine runtime. Present until `Drop` takes it; unreachable after,
    /// since every caller holds `&self` to a live (not-yet-dropped) engine.
    fn runtime(&self) -> &Runtime {
        self.runtime
            .as_ref()
            .expect("worker engine runtime is present until drop")
    }

    fn lock_host(&self) -> Result<std::sync::MutexGuard<'_, WorkerHost>, WorkerHostError> {
        self.host
            .lock()
            .map_err(|_| WorkerHostError::Protocol("worker host mutex poisoned".to_string()))
    }

    pub fn request_count(&self) -> Result<(String, u64), WorkerHostError> {
        let host = self.lock_host()?;
        Ok((host.config.worker_id.clone(), host.request_count()))
    }

    pub fn health_snapshot(&self) -> Result<WorkerHostHealth, WorkerHostError> {
        let mut host = self.lock_host()?;
        Ok(host.health_snapshot())
    }

    /// Like [`Self::health_snapshot`], but `None` instead of waiting while a
    /// request or teardown holds the host.
    pub fn try_health_snapshot(&self) -> Option<WorkerHostHealth> {
        self.host
            .try_lock()
            .ok()
            .map(|mut host| host.health_snapshot())
    }

    /// Reads this model's crash fence without expiring it or restarting a worker.
    pub fn model_quarantined(&self, model: &LoadedModel) -> Result<bool, WorkerHostError> {
        Ok(self.lock_host()?.model_quarantined(model))
    }

    /// Like [`Self::model_quarantined`], but `None` instead of waiting while a
    /// request or teardown holds the host.
    pub fn try_model_quarantined(&self, model: &LoadedModel) -> Option<bool> {
        self.host
            .try_lock()
            .ok()
            .map(|host| host.model_quarantined(model))
    }

    pub fn ping(&self) -> Result<WorkerPing, WorkerHostError> {
        let mut host = self.lock_host()?;
        self.runtime().block_on(host.ping())
    }

    pub fn model_info(&self, model: &LoadedModel) -> Option<WorkerModelInfo> {
        let host = self.lock_host().ok()?;
        host.model_info(&model.model_id)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn insert_loaded_model_for_test(
        &self,
        model_id: String,
        dims: usize,
        cold_load_ms: u64,
        buckets: Option<Vec<usize>>,
    ) -> LoadedModel {
        let mut host = self.lock_host().expect("worker host locks");
        host.loaded_models.insert(
            model_id.clone(),
            LoadedWorkerModel {
                crash_key: "test-crash-key".to_string(),
                asr_residency: None,
                artifact: ValidatedArtifact {
                    digest: "sha256:test".to_string(),
                    format: "test-artifact".to_string(),
                },
                runtime_config: RuntimeConfig::default(),
                worker_model_ref: Some("worker-ref-0".to_string()),
                dims,
                cold_load_ms,
                buckets,
            },
        );
        LoadedModel { model_id }
    }

    #[cfg(all(unix, any(test, feature = "test-support")))]
    pub fn attach_mock_worker_for_test<F>(&self, respond: F)
    where
        F: Fn(&WorkerRequest, Option<&[u8]>) -> (WorkerResponse, Option<Vec<u8>>) + Send + 'static,
    {
        // Not `block_on`: an async test calls this on a thread that drives its runtime.
        let _runtime = self.runtime().enter();
        test_support::attach_mock_worker(&mut self.lock_host().unwrap(), respond);
    }

    #[cfg(all(unix, any(test, feature = "test-support")))]
    pub fn attach_mock_worker_frames_for_test<F>(&self, respond: F)
    where
        F: Fn(&WorkerRequest, Option<&[u8]>) -> Vec<(WorkerResponse, Option<Vec<u8>>)>
            + Send
            + 'static,
    {
        let _runtime = self.runtime().enter();
        test_support::attach_mock_worker_frames(&mut self.lock_host().unwrap(), respond);
    }

    pub fn embed_batch_with_job(
        &self,
        model: &LoadedModel,
        batch: TokenBatch,
        job_id: Option<&str>,
    ) -> Result<Vectors, EngineError> {
        let mut host = self
            .lock_host()
            .map_err(|error| error.to_engine_error(EngineErrorStage::Inference))?;
        host.set_log_job_id(job_id);
        let result = self.runtime().block_on(host.embed_batch(model, batch));
        host.set_log_job_id(None);
        result.map_err(|error| error.to_engine_error(EngineErrorStage::Inference))
    }

    pub fn rerank_with_job(
        &self,
        model: &LoadedModel,
        request: RerankRequest,
        job_id: Option<&str>,
    ) -> Result<RerankScores, EngineError> {
        let mut host = self
            .lock_host()
            .map_err(|error| error.to_engine_error(EngineErrorStage::Inference))?;
        host.set_log_job_id(job_id);
        let result = self.runtime().block_on(host.rerank(model, request));
        host.set_log_job_id(None);
        result.map_err(|error| error.to_engine_error(EngineErrorStage::Inference))
    }

    pub fn generate_with_job(
        &self,
        model: &LoadedModel,
        request: GenerateRequest,
        job_id: Option<&str>,
    ) -> Result<GenerateOutput, EngineError> {
        let mut host = self
            .lock_host()
            .map_err(|error| error.to_engine_error(EngineErrorStage::Inference))?;
        host.set_log_job_id(job_id);
        let result = self.runtime().block_on(host.generate(model, request));
        host.set_log_job_id(None);
        result.map_err(|error| error.to_engine_error(EngineErrorStage::Inference))
    }

    /// Pause draining has already fenced inference. Confirm process exit before
    /// releasing the inherited hardware lock; an UNLOAD acknowledgement alone
    /// leaves the worker process (and its descriptor) alive. An exit not
    /// confirmed in time keeps the lock and fails this attempt; a retry
    /// succeeds once the background reaper has confirmed it.
    pub fn shutdown_for_pause(&self) -> Result<(), WorkerHostError> {
        let mut host = self.lock_host()?;
        self.runtime().block_on(async {
            host.kill_current().await;
            host.exit_fence_check()?;
            host.config.inherited_lane_lock.take();
            Ok(())
        })
    }
}

/// How long a drop waits for its worker child to be killed and reaped.
///
/// A drop sends a kill and awaits the child's exit, which a live worker
/// completes in milliseconds. The budget exists so a wedged child or a held host
/// mutex cannot stall shutdown indefinitely, not to accommodate a slow one.
const TEARDOWN_BUDGET: Duration = Duration::from_secs(5);

impl Drop for WorkerEngine {
    fn drop(&mut self) {
        let Some(runtime) = self.runtime.take() else {
            return;
        };
        let host = Arc::clone(&self.host);
        let (finished_tx, finished) = std::sync::mpsc::sync_channel(1);
        let budget = self.teardown_budget;
        let teardown = move || {
            // Wait at most the teardown budget for the child to exit. Past
            // that, a detached thread keeps this runtime (and so the reaper
            // task) and the host, with any inherited lane lock, alive until
            // the exit is confirmed, without blocking the dropping thread.
            let pending = host.lock().map_or_else(
                |_| Vec::new(),
                |mut host| {
                    if let Some(connection) = host.connection.take() {
                        runtime.block_on(host.reap_child(connection.child, Some(budget)));
                    }
                    host.exit_fence.take_pending()
                },
            );
            if pending.is_empty() {
                drop(runtime);
                let _ = finished_tx.send(());
            } else {
                let _ = finished_tx.send(());
                std::thread::spawn(move || {
                    synapse_core::thread_guard::protect_current_thread_or_abort();
                    for reaper in pending {
                        let _ = runtime.block_on(reaper);
                    }
                    drop(host);
                });
            }
        };
        if tokio::runtime::Handle::try_current().is_ok() {
            // Dropped on a thread that is driving a tokio runtime (module
            // state teardown): block_on here — or even dropping the engine
            // runtime — panics, and a panic in Drop aborts the rest of the
            // state teardown. Hand the blocking kill to a dedicated thread.
            std::thread::spawn(move || {
                synapse_core::thread_guard::protect_current_thread_or_abort();
                teardown()
            });
            // Then WAIT for that thread, bounded. Spawning without waiting made
            // shutdown depend on the process outliving a thread nothing joins:
            // on an orderly exit the kill raced `main` returning, and the child
            // was reaped only because it independently exits on socket EOF.
            // That backstop works and is measured, but it leaves our own
            // teardown unobservable and reports nothing when it does not fire.
            // The teardown thread drives its OWN runtime, so waiting here cannot
            // deadlock against the runtime this thread is driving.
            if finished.recv_timeout(budget).is_err() {
                tracing::warn!(
                    target: "synapse.worker",
                    budget_ms = budget.as_millis() as u64,
                    "worker teardown did not finish within its budget; the child is left to exit on socket EOF"
                );
            }
        } else {
            teardown();
        }
    }
}

impl From<TransportError> for WorkerHostError {
    fn from(error: TransportError) -> Self {
        match error {
            TransportError::Io(error) => Self::Io(error),
            TransportError::Protocol(message) => Self::Protocol(message),
            TransportError::UnsupportedProtocolVersion {
                advertised,
                required,
            } => Self::ProtocolVersion {
                advertised,
                required,
            },
            TransportError::HelloBindingMismatch(mismatch) => Self::HelloRefused {
                code: mismatch.code.to_string(),
                msg: mismatch.to_string(),
            },
        }
    }
}

fn ensure_req_id(expected: &str, got: &str) -> Result<(), WorkerHostError> {
    if expected == got {
        Ok(())
    } else {
        Err(WorkerHostError::Protocol(format!(
            "response req_id mismatch: expected {expected}, got {got}"
        )))
    }
}

fn artifact_path(cfg: &RuntimeConfig) -> Result<PathBuf, WorkerHostError> {
    cfg.values
        .get("artifact_path")
        .or_else(|| cfg.values.get("model_path"))
        .map(PathBuf::from)
        .ok_or_else(|| {
            WorkerHostError::Protocol(
                "worker load requires runtime_config artifact_path or model_path".to_string(),
            )
        })
}

fn crash_key(path: &Path, cfg: &RuntimeConfig, worker_id: Option<&str>) -> String {
    let mut values = cfg.values.clone();
    values.insert(
        "artifact_path".to_string(),
        path.to_string_lossy().to_string(),
    );
    if let Some(worker_id) = worker_id {
        values.insert("stable_model_worker_id".to_string(), worker_id.to_string());
    }
    serde_json::to_string(&values).unwrap_or_else(|_| path.to_string_lossy().to_string())
}

fn nonce_hex16() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let value = now ^ u64::from(std::process::id()) ^ COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{value:016x}")
}
