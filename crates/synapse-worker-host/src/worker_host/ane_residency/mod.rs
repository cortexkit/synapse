//! Direct-ANE shape residency: the module-side budget for compiled shapes
//! across every direct-ANE worker, and the lock that keeps the lane to one
//! module process.
//!
//! A direct-ANE worker compiles one executable set per (model, ladder shape)
//! and keeps it resident on the Neural Engine. Too many resident shapes
//! exhaust the ANE, so the supervisor owns a budget of
//! [`ANE_RESIDENT_SHAPES_PER_MODEL`] shapes per model ref and
//! [`ANE_RESIDENT_SHAPES_TOTAL`] overall, plus a module-wide
//! [`ANE_RESIDENT_EXECUTABLES_TOTAL`] layer-executable budget, enforced with
//! `ANE_ADMIT_SHAPE` and `ANE_EVICT_SHAPE`. A shape counts against both budgets
//! from its admit request until its `EVICTED` ack. While a request runs on a shape it holds a lease,
//! and a leased shape is never evicted.
//!
//! A request runs its rungs one at a time in ascending order and releases each
//! rung's lease before asking for the next one ([`AneResidencySupervisor::run_by_rung`]),
//! so no request holds a lease while it waits. A request whose shape needs a
//! cold compile waits in the compile queue: at most one shape compiles at a
//! time across all workers, and the queued compile with the smallest start
//! key (arrival plus predicted cost) goes next. When the budget is full, the
//! request at the head of that queue evicts a shape that has no lease, chosen
//! by `State::eviction_rank`.
//!
//! Worker connections must not be held while waiting for admission: the
//! request at the head may need to evict a shape on another worker. That is why
//! workers are driven through [`AneShapeWorker`], whose connection is held only
//! for a single exchange ([`AneWorkerChannel`]).

#[cfg(all(test, unix))]
mod abandonment_tests;
#[cfg(any(test, feature = "test-support"))]
pub mod ane_quarantine_support;
#[cfg(test)]
mod quarantine_tests;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::io;
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

#[cfg(any(test, feature = "test-support"))]
use synapse_core::{read_json, read_raw, write_json, write_raw};
use synapse_core::{
    AnePlacementInventory, QueueClass, TransportError, Turnstile, WorkerRequest, WorkerResponse,
    ERR_ANE_LANE_BUSY,
};
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::Notify;

/// Padded sequence shapes a direct-ANE worker compiles; a sequence runs on
/// the smallest rung at least its length.
pub const ANE_SHAPE_LADDER: [usize; 7] = [128, 256, 512, 1024, 2048, 4096, 8192];
pub const ANE_RESIDENT_SHAPES_PER_MODEL: usize = 4;
pub const ANE_RESIDENT_SHAPES_TOTAL: usize = 8;
/// Only M5 Max was measured: Mac17,6, OS build 26A434 failed at 115-118
/// loaded layer executables across processes, including gte-modernbert-base
/// at sequence lengths 4096 and 8192.
/// Reserve 15 slots below the lowest observed failure; other ANE users can
/// still exhaust resources, so the worker's transient refusal remains a backstop.
pub const ANE_RESIDENT_EXECUTABLES_TOTAL: usize = 100;
/// Bound admission queue waits; worker admit/evict exchanges finish separately
/// so a timed-out waiter cannot leave an unaccounted partially admitted shape.
pub const ANE_ADMISSION_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

// A closed cohort of single-flight joiners gets a scheduling turn, not an
// indefinite residency pin. Late requests cannot renew this 250 ms grace.
const ADMISSION_HANDOFF: std::time::Duration = std::time::Duration::from_millis(250);
/// For this long after a search used a shape, eviction prefers another one, so
/// that a batch of long texts doesn't throw out the short shape the next search
/// needs. Only a preference: a searched shape still goes when no other
/// candidate is left.
const SEARCHED_SHAPE_PREFERENCE: std::time::Duration = std::time::Duration::from_secs(600);
#[cfg(test)]
mod admission_trace;
mod load_metadata;
mod scheduler;
mod transcribe;
pub const ERR_ANE_RESOURCES_EXHAUSTED: &str = "ane_resources_exhausted";
pub const ANE_RESOURCES_RETRY_AFTER_MS: u64 = 250;
/// The worker refused a cold compile because the temp volume is short of
/// space. Transient: retryable with the resource retry delay.
pub const ERR_ANE_TEMP_SPACE_LOW: &str = "ane_temp_space_low";
/// A request is blocked on a shape compile: its deadline expired while it
/// waited for one, or the compile queue predicts its shape will be ready
/// only after that deadline. The model is loaded; a retry joins the same
/// compile or finds the shape resident.
pub const ERR_ANE_SHAPE_COMPILING: &str = "shape_compiling";
/// The smallest `retry_after_ms` a `shape_compiling` answer carries; the
/// answer otherwise carries the predicted time until the shape is ready.
pub const ANE_SHAPE_COMPILING_RETRY_AFTER_MS: u64 = 1000;
/// The wire code for a direct-ANE lane whose compile scheduler stopped.
pub const ERR_ANE_SCHEDULER_STOPPED: &str = "engine_crashed";
/// A queued cold compile with a known cost waits this long before it may
/// start, so compiles requested together are started cheapest first
/// instead of in the order their requests happened to arrive.
const COMPILE_GATHER: std::time::Duration = std::time::Duration::from_millis(50);
/// A queued compile that no request is waiting for any more is dropped
/// once this multiple of the retry delay it last promised has passed.
/// Otherwise demand from a caller that never retries keeps compiling and
/// evicting shapes that other requests use.
const ORPHAN_EXPIRY_FACTOR: u32 = 2;
/// Lock file, relative to the home directory, held by the one module
/// process allowed to run direct-ANE workers.
pub const ANE_DIRECT_LOCK_HOME_PATH: &str = "Library/Caches/ck-synapse/ane-direct.lock";

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Whatever the module holds while one inference exchange runs (its
/// execution permit); dropped when the exchange ends.
pub type ExchangePermit = Box<dyn std::any::Any + Send>;
/// Grants an [`ExchangePermit`] by the given request deadline. The serving
/// task calls it once per inference exchange, after taking the worker
/// stream, never while waiting for admission.
pub type PermitSource = Arc<
    dyn Fn(
            Option<tokio::time::Instant>,
        ) -> BoxFuture<'static, Result<ExchangePermit, AneResidencyError>>
        + Send
        + Sync,
>;

/// What a serving request is waiting for right now. When its deadline
/// expires, the answer is decided by the wait that actually expired, not
/// by whatever the worker happens to be doing when the error is mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitPhase {
    /// Budget queue, eviction, execution permit or inference I/O.
    Other,
    /// The request waited for its own shape's compile, by this request or
    /// by another one it joined.
    Compile(usize),
    /// Waiting for the compile scheduler's answer to request `id`; when
    /// the caller's own deadline expires, the scheduler decides the answer.
    Scheduled { id: u64, shape: usize },
    /// Waiting for the worker stream since the given instant. The wait was
    /// on a compile if an admit exchange held the stream at any moment
    /// between that instant and the deadline.
    Stream(tokio::time::Instant),
    /// The deadline already expired; `Some(shape)` means on a compile.
    Expired(Option<usize>),
}

#[derive(Debug)]
struct RequestWaits {
    phase: Mutex<WaitPhase>,
    /// The supervisor and worker this request leases from, so an expiry
    /// on the worker stream can ask for the running compile's remaining
    /// time.
    link: Mutex<Option<(std::sync::Weak<Inner>, String)>>,
    abandoned: std::sync::atomic::AtomicBool,
    abandonment: Notify,
}

impl RequestWaits {
    fn new() -> Self {
        Self {
            phase: Mutex::new(WaitPhase::Other),
            link: Mutex::new(None),
            abandoned: std::sync::atomic::AtomicBool::new(false),
            abandonment: Notify::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, WaitPhase> {
        self.phase
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn link(&self) -> Option<(Arc<Inner>, String)> {
        let link = self
            .link
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()?;
        Some((link.0.upgrade()?, link.1))
    }

    /// When the compile now running on this request's worker is predicted
    /// to finish, if one is running.
    fn running_compile_ready(&self) -> Option<tokio::time::Instant> {
        let (inner, worker_id) = self.link()?;
        let now = tokio::time::Instant::now();
        let state = inner.lock();
        state
            .slots
            .values()
            .filter(|slot| {
                slot.worker.worker_id() == worker_id && slot.state == SlotState::Admitting
            })
            .map(|slot| now + slot.compile_remaining(now))
            .max()
    }
}

tokio::task_local! {
    /// The wait phase of the serving request whose task this is.
    static REQUEST_WAITS: Arc<RequestWaits>;
}

tokio::task_local! {
    /// Where the worker channel reports the moment a compile operation's
    /// admission was written to the worker, after any wait for the
    /// worker stream. The scheduler counts the running compile and learns
    /// compile times from that moment.
    static COMPILE_DISPATCHED: Arc<scheduler::DispatchCell>;
}

// The caller may disappear while dispatched I/O drains in its detached task.
// Only work that has not reached the wire is cancelled by this signal.
struct RequestAbandonment(Arc<RequestWaits>);
impl Drop for RequestAbandonment {
    fn drop(&mut self) {
        self.0.abandoned.store(true, Ordering::Release);
        self.0.abandonment.notify_waiters();
    }
}
#[cfg(unix)]
struct AbortOnDrop(tokio::task::AbortHandle);
#[cfg(unix)]
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn ensure_request_live() -> Result<(), AneResidencyError> {
    if REQUEST_WAITS
        .try_with(|waits| waits.abandoned.load(Ordering::Acquire))
        .unwrap_or(false)
    {
        return Err(AneResidencyError::Abandoned);
    }
    Ok(())
}

async fn cancellable_wait<F: Future>(future: F) -> Result<F::Output, AneResidencyError> {
    let cancellation = async {
        if let Ok(waits) = REQUEST_WAITS.try_with(Arc::clone) {
            let notified = waits.abandonment.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if !waits.abandoned.load(Ordering::Acquire) {
                notified.await;
            }
        } else {
            std::future::pending::<()>().await;
        }
    };
    tokio::select! { result = future => Ok(result), _ = cancellation => Err(AneResidencyError::Abandoned) }
}

/// `shape_compiling` for `shape`, whose retry delay is the time left until
/// the predicted `ready` instant, but never below the documented minimum.
fn shape_compiling(shape: usize, ready: Option<tokio::time::Instant>) -> AneResidencyError {
    let predicted_ms = ready.map_or(0, |ready| {
        let left = ready.saturating_duration_since(tokio::time::Instant::now());
        u64::try_from(left.as_millis()).unwrap_or(u64::MAX)
    });
    AneResidencyError::ShapeCompiling {
        shape,
        retry_after_ms: predicted_ms.max(ANE_SHAPE_COMPILING_RETRY_AFTER_MS),
    }
}

/// Records the current wait of this task's serving request, unless its
/// deadline has already been classified.
fn enter_wait(phase: WaitPhase) {
    let _ = REQUEST_WAITS.try_with(|waits| {
        let mut current = waits.lock();
        if !matches!(*current, WaitPhase::Expired(_)) {
            *current = phase;
        }
    });
}

/// The deadline expired during a wait whose cause is `cause`. The first
/// classification recorded for the request wins. A compile cause carries
/// the predicted time until the compile now running on the request's
/// worker finishes.
fn deadline_expired(cause: Option<usize>) -> AneResidencyError {
    let recorded = REQUEST_WAITS
        .try_with(|waits| {
            let mut current = waits.lock();
            match *current {
                WaitPhase::Expired(first) => first,
                _ => {
                    *current = WaitPhase::Expired(cause);
                    cause
                }
            }
        })
        .unwrap_or(cause);
    match recorded {
        Some(shape) => shape_compiling(
            shape,
            REQUEST_WAITS
                .try_with(|waits| waits.running_compile_ready())
                .unwrap_or(None),
        ),
        None => AneResidencyError::DeadlineExceeded,
    }
}

/// The deadline expired during the last recorded lease wait.
fn lease_deadline_expired() -> AneResidencyError {
    let cause = REQUEST_WAITS
        .try_with(|waits| match *waits.lock() {
            WaitPhase::Compile(shape) | WaitPhase::Scheduled { shape, .. } => Some(shape),
            WaitPhase::Expired(first) => first,
            _ => None,
        })
        .unwrap_or(None);
    deadline_expired(cause)
}

/// The smallest ladder rung that holds `n_tokens`, or `None` above 8192.
pub fn ladder_rung(n_tokens: usize) -> Option<usize> {
    ANE_SHAPE_LADDER
        .iter()
        .copied()
        .find(|rung| *rung >= n_tokens)
}

#[derive(Debug, Error)]
pub enum AneResidencyError {
    #[error("direct-ANE request abandoned by its caller")]
    Abandoned,
    #[error("direct-ANE request deadline exceeded")]
    DeadlineExceeded,
    #[error(
        "model/config is quarantined after repeated worker crashes; retry after {retry_after_ms}ms"
    )]
    Quarantined { retry_after_ms: u64 },
    #[error("sequence of {n_tokens} tokens exceeds the largest direct-ANE shape {max}")]
    SequenceTooLong { n_tokens: usize, max: usize },
    /// The worker answered `ERR`.
    #[error("worker returned {code}: {msg}")]
    WorkerErr { code: String, msg: String },
    #[error("ane_resources_exhausted: {msg}; retry after {retry_after_ms}ms")]
    ResourcesExhausted { msg: String, retry_after_ms: u64 },
    #[error("direct-ANE worker channel: {0}")]
    Channel(String),
    #[error("ane_lane_busy: another live process holds {}", path.display())]
    LaneBusy { path: PathBuf },
    #[error("direct-ANE lane lock: {0}")]
    Io(#[from] io::Error),
    #[error("shape_compiling: the direct-ANE worker is compiling shape {shape}")]
    ShapeCompiling { shape: usize, retry_after_ms: u64 },
    /// The module's execution permit could not be granted for a reason
    /// other than the request deadline (the executor is shutting down).
    #[error("execution permit unavailable: {0}")]
    PermitUnavailable(String),
    /// The compile scheduler's loop ended (a bug: it panicked or was
    /// stopped). Direct-ANE lanes stay closed until the module restarts.
    #[error("engine_crashed: the direct-ANE compile scheduler stopped; the lane is closed until the module restarts")]
    SchedulerStopped,
    /// The worker's old process could not be confirmed to have exited, so
    /// it may still own the Neural Engine: the worker stays closed until
    /// the module restarts, and its requests are refused at once.
    #[error("engine_crashed: direct-ANE worker {worker_id} could not confirm that its old process exited; it is closed until the module restarts")]
    WorkerClosed { worker_id: String },
    /// A compile, eviction or recovery task panicked or was cancelled.
    #[error("direct-ANE worker operation failed: {0}")]
    Panicked(String),
}

impl AneResidencyError {
    pub fn to_engine_error(
        &self,
        stage: synapse_core::EngineErrorStage,
    ) -> synapse_core::EngineError {
        synapse_core::EngineError {
            stage,
            risk_class: synapse_core::EngineRiskClass::AbortCapable,
            message: self.to_string(),
            retry_after_ms: match self {
                Self::Quarantined { retry_after_ms }
                | Self::ResourcesExhausted { retry_after_ms, .. }
                | Self::ShapeCompiling { retry_after_ms, .. } => Some(*retry_after_ms),
                _ if self.code() == Some(ERR_ANE_TEMP_SPACE_LOW) => {
                    Some(ANE_RESOURCES_RETRY_AFTER_MS)
                }
                _ => None,
            },
            safe_to_retry_same_request: matches!(
                self,
                Self::ResourcesExhausted { .. }
                    | Self::ShapeCompiling { .. }
                    | Self::Quarantined { .. }
            ) || self.code() == Some(ERR_ANE_TEMP_SPACE_LOW),
        }
    }
    pub fn code(&self) -> Option<&str> {
        match self {
            Self::WorkerErr { code, .. } => Some(code),
            Self::LaneBusy { .. } => Some(ERR_ANE_LANE_BUSY),
            Self::ResourcesExhausted { .. } => Some(ERR_ANE_RESOURCES_EXHAUSTED),
            Self::ShapeCompiling { .. } => Some(ERR_ANE_SHAPE_COMPILING),
            Self::SchedulerStopped => Some(ERR_ANE_SCHEDULER_STOPPED),
            _ => None,
        }
    }
}

impl From<TransportError> for AneResidencyError {
    fn from(error: TransportError) -> Self {
        Self::Channel(error.to_string())
    }
}

/// One direct-ANE worker the supervisor admits and evicts shapes on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum AneProgram {
    #[default]
    Single,
    Packed {
        program_revision: u32,
    },
}

pub trait AneShapeWorker: Send + Sync {
    /// Stable id of this worker; shapes are dropped per worker on restart.
    fn worker_id(&self) -> &str;
    /// A scheduling hint only: the stream remains locked for the full RPC.
    /// Unknown transports conservatively report busy and remain fallbacks.
    fn stream_idle(&self) -> bool {
        false
    }
    fn admit_program<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
        program: AneProgram,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>> {
        match program {
            AneProgram::Single => self.admit_shape_at_generation(generation, model_ref, shape),
            AneProgram::Packed { .. } => Box::pin(async {
                Err(AneResidencyError::WorkerErr {
                    code: "unsupported_request".into(),
                    msg: "packed program unavailable".into(),
                })
            }),
        }
    }
    fn evict_program<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
        program: AneProgram,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        match program {
            AneProgram::Single => self.evict_shape_at_generation(generation, model_ref, shape),
            AneProgram::Packed { .. } => Box::pin(async {
                Err(AneResidencyError::WorkerErr {
                    code: "unsupported_request".into(),
                    msg: "packed program unavailable".into(),
                })
            }),
        }
    }
    /// The test hold on expired-wait classification for this worker.
    #[cfg(test)]
    fn classify_gate(&self) -> Option<Arc<ClassifyGate>> {
        None
    }
    /// Identifies the owning process, not just the stable worker name.
    fn generation(&self) -> u64 {
        0
    }
    /// Whether a restart could not confirm that the old worker process
    /// exited. Its hardware ownership is then unknown, so the worker
    /// stays closed rather than being retried.
    fn exit_unconfirmed(&self) -> bool {
        false
    }
    /// The worker process's id, for logs, when known.
    fn process_id(&self) -> Option<u32> {
        None
    }
    /// Restarts the worker and sends on `exited` as soon as the old
    /// process's exit is confirmed, before the replacement starts, so the
    /// scheduler can release what the old process held. This default
    /// signals only once the whole restart has finished with the exit
    /// confirmed.
    fn restart_with_exit_signal<'a>(
        &'a self,
        exited: tokio::sync::oneshot::Sender<()>,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        Box::pin(async move {
            let result = self.restart().await;
            if result.is_ok() || !self.exit_unconfirmed() {
                let _ = exited.send(());
            }
            result
        })
    }
    fn evict_shape_at_generation<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        if self.generation() != generation {
            Box::pin(async { Err(AneResidencyError::Channel("stale worker generation".into())) })
        } else {
            self.evict_shape(model_ref, shape)
        }
    }
    /// Full layer count reserved before compilation, from the model profile in
    /// the repository's versioned bench/parity/models.json manifest.
    fn executable_count(&self, model_ref: &str) -> Result<usize, AneResidencyError> {
        let layers = pinned_model_param(model_ref, "num_hidden_layers")
            .and_then(|layers| usize::try_from(layers).ok())
            .filter(|layers| *layers > 0);
        layers.ok_or_else(|| AneResidencyError::WorkerErr {
            code: "model_unsupported".into(),
            msg: "no pinned layer count for direct-ANE model reference".into(),
        })
    }
    /// Expected standalone compile time of `shape` with `layers` layers,
    /// before the module has measured any compile. It only orders the
    /// compile queue and seeds its predictions; zero means unknown, and
    /// such compiles are queued in arrival order and never refused early.
    fn compile_cost_seed(
        &self,
        model_ref: &str,
        shape: usize,
        layers: usize,
    ) -> std::time::Duration {
        pinned_compile_cost_seed(model_ref, shape, layers)
    }
    /// Expected time to load `shape` from aned's compiled copy when aned
    /// already holds its programs: building and hashing each layer's
    /// program on the CPU, then aned's load. Used only for shapes the
    /// worker reported cached; zero means unknown, and such shapes are
    /// predicted as a compile.
    fn load_cost_seed(&self, model_ref: &str, shape: usize, layers: usize) -> std::time::Duration {
        let _ = model_ref;
        seed_load_cost(layers, shape)
    }
    fn admit_shape_at_generation<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>> {
        if self.generation() != generation {
            Box::pin(async { Err(AneResidencyError::Channel("stale worker generation".into())) })
        } else {
            self.admit_shape(model_ref, shape)
        }
    }
    /// Sends `ANE_ADMIT_SHAPE` and waits for `ADMITTED`.
    fn admit_shape<'a>(
        &'a self,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>>;
    /// Sends `ANE_EVICT_SHAPE` and waits for `EVICTED`.
    fn evict_shape<'a>(
        &'a self,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>>;
    /// Replaces the worker process with a fresh one that has no shapes.
    fn restart(&self) -> BoxFuture<'_, Result<(), AneResidencyError>>;
}

/// The seed estimate for a model in the pinned manifest: its layer count
/// times the measured per-layer time for its hidden size and `shape`.
fn pinned_compile_cost_seed(model_ref: &str, shape: usize, layers: usize) -> std::time::Duration {
    let hidden = pinned_model_param(model_ref, "hidden_size")
        .and_then(|hidden| usize::try_from(hidden).ok());
    seed_compile_cost(hidden, layers, shape)
}

/// One architecture parameter of the model behind a direct-ANE model
/// reference, from the repository's pinned bench/parity/models.json.
fn pinned_model_param(model_ref: &str, name: &str) -> Option<u64> {
    static MANIFEST: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    let manifest = MANIFEST.get_or_init(|| {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../bench/parity/models.json"
        )))
        .expect("pinned parity manifest")
    });
    let profile = model_ref
        .strip_prefix("ane-direct:")
        .and_then(|value| value.split(':').next())?;
    let model = manifest["profiles"][profile]["model"].as_str()?;
    manifest["models"][model]["architecture"]["params"][name].as_u64()
}

/// Median compile-and-load seconds per layer, by hidden size and ladder
/// width, measured with nothing else compiling on an M4 Mac mini (macOS
/// 27.0, October 2026). The 768-wide row at 4096 and 8192 and the
/// 1024-wide row at 8192 were not measured on the M4: they are M5 Max
/// standalone times divided by 1.27, the M5/M4 ratio measured for the
/// 1024-wide model at 4096. The 1024-wide 8192 value on the M5 was itself
/// an estimate. The compile queue corrects all of these with measured
/// compiles; they only need to rank shapes and give a first prediction.
const SEED_SECONDS_PER_LAYER: [(usize, [(usize, f64); 5]); 2] = [
    (
        768,
        [
            (128, 0.21),
            (512, 0.37),
            (2048, 0.86),
            (4096, 2.03),
            (8192, 4.13),
        ],
    ),
    (
        1024,
        [
            (128, 0.38),
            (512, 0.76),
            (2048, 1.49),
            (4096, 3.02),
            (8192, 6.47),
        ],
    ),
];

/// `layers` times the table's per-layer seconds for the nearest measured
/// hidden size (the wider row when the size is unknown), interpolated
/// linearly between measured widths and clamped at both ends.
fn seed_compile_cost(hidden: Option<usize>, layers: usize, width: usize) -> std::time::Duration {
    let (_, row) = SEED_SECONDS_PER_LAYER
        .iter()
        .min_by_key(|(size, _)| hidden.map_or(usize::MAX - size, |hidden| size.abs_diff(hidden)))
        .expect("the seed table has rows");
    let per_layer = match row.iter().position(|(rung, _)| *rung >= width) {
        Some(0) => row[0].1,
        None => row[row.len() - 1].1,
        Some(upper) => {
            let (low_width, low) = row[upper - 1];
            let (high_width, high) = row[upper];
            let fraction = (width - low_width) as f64 / (high_width - low_width) as f64;
            low + (high - low) * fraction
        }
    };
    std::time::Duration::from_secs_f64(per_layer * layers as f64)
}

/// Seconds per layer to load a program aned already holds compiled, by
/// ladder width, rounded up. Most of it is CPU work in the worker: on an
/// M5 Max, building one Qwen3 layer's graph and computing aned's
/// identifier for it took 56–67 ms up to width 2048, 97 ms at 4096 and
/// 191 ms at 8192. aned's own load added 3.5–45 ms per layer on an M6
/// mini. Measured loads replace these values.
const SEED_LOAD_SECONDS_PER_LAYER: [(usize, f64); 3] = [(2048, 0.10), (4096, 0.15), (8192, 0.30)];

/// `layers` times the per-layer load time for `width`, interpolated
/// linearly between the table's widths and clamped at both ends.
fn seed_load_cost(layers: usize, width: usize) -> std::time::Duration {
    let row = &SEED_LOAD_SECONDS_PER_LAYER;
    let per_layer = match row.iter().position(|(rung, _)| *rung >= width) {
        Some(0) => row[0].1,
        None => row[row.len() - 1].1,
        Some(upper) => {
            let (low_width, low) = row[upper - 1];
            let (high_width, high) = row[upper];
            let fraction = (width - low_width) as f64 / (high_width - low_width) as f64;
            low + (high - low) * fraction
        }
    };
    std::time::Duration::from_secs_f64(per_layer * layers as f64)
}

/// An admission predicted as a cached load that runs longer than twice
/// that prediction plus this grace is treated as the compile it has
/// evidently become: aned no longer held the program, or its copy
/// failed to load and the worker compiles it.
const CACHED_LOAD_MISS_GRACE: std::time::Duration = std::time::Duration::from_secs(1);

/// How many of an admitted shape's layers the worker loaded from aned's
/// compiled copy and how many it compiled, as reported in `ADMITTED`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdmissionOrigins {
    pub cache_hit_layers: u32,
    pub compiled_layers: u32,
}

/// The ladder rungs a newly ready direct-ANE catalog lane loads in the
/// background, at the lowest priority, so the common short lengths are
/// usually resident before requests need them. They are loaded only while
/// no request waits and only into free budget.
pub const ANE_PREWARM_SHAPES: [usize; 3] = [128, 256, 512];

/// Called by the compile scheduler after a prewarm admission ends and
/// when a lane's prewarm ends, outside its state lock.
pub type PrewarmNotify = Arc<dyn Fn() + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AneResidencyLimits {
    pub per_model: usize,
    pub total: usize,
}

impl Default for AneResidencyLimits {
    fn default() -> Self {
        Self {
            per_model: ANE_RESIDENT_SHAPES_PER_MODEL,
            total: ANE_RESIDENT_SHAPES_TOTAL,
        }
    }
}

/// Counters sampled after every `ADMITTED` and every `EVICTED`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AneResidencyStats {
    pub admitted: u64,
    pub evicted: u64,
    pub samples: u64,
    pub max_resident_per_model: usize,
    pub max_resident_total: usize,
    pub restarts: u64,
}

// Test-only observation separates complete lease latency from the compile RPC,
// which starts after the connection lock and excludes queued inference work.
#[cfg(test)]
#[derive(Clone, serde::Serialize)]
struct AdmissionWait {
    shape: usize,
    elapsed_ms: f64,
    admitted: bool,
}
#[cfg(test)]
type AdmissionWaits = Arc<Mutex<Vec<AdmissionWait>>>;
#[cfg(test)]
tokio::task_local! {
    static ADMISSION_WAITS: AdmissionWaits;
    static COMPILE_RPC_MS: Arc<Mutex<Option<f64>>>;
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ShapeKey {
    worker_id: String,
    model_ref: String,
    shape: usize,
    program: AneProgram,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Admitting,
    Resident,
    Evicting,
    /// The compile failed with an unknown outcome (transport fault,
    /// timeout or panic): it may still be running in the old process, so
    /// the slot holds the compile gate until that process's exit is
    /// confirmed.
    Failed,
    /// The worker answered the admission with an error: nothing is
    /// compiling, so the gate is free, but the reservation stays charged
    /// until the worker's recovery confirms its exit.
    Rejected,
    /// The worker's exit could not be confirmed: the reservation stays
    /// charged, but no longer holds the compile gate.
    Abandoned,
}

struct Slot {
    /// Distinguishes this residency from an earlier one of the same shape,
    /// so a lease or ack from before a restart never touches the new slot.
    id: u64,
    worker: Arc<dyn AneShapeWorker>,
    state: SlotState,
    leases: u32,
    last_used: u64,
    /// When the last search that ran on this shape released it.
    searched_at: Option<tokio::time::Instant>,
    inventory: Option<Arc<AnePlacementInventory>>,
    executables: usize,
    generation: u64,
    packed_qualified: bool,
    joined: BTreeSet<u64>,
    handoff_until: Option<tokio::time::Instant>,
    /// The predicted duration of the compile behind an `Admitting` slot,
    /// and the worker's seed estimate for it.
    compile_cost: std::time::Duration,
    compile_seed: std::time::Duration,
    /// The worker's load estimate, kept so a withdrawn compile is queued
    /// again with it.
    load_seed: std::time::Duration,
    /// The queue entry this compile came from, so an admission withdrawn
    /// before it reached the worker can be queued again in its old place.
    queued_as: Option<QueuedPlace>,
    /// The request whose turn reserved this slot; it gets the compile's
    /// error if the compile fails.
    owner: Option<u64>,
    /// The retry delay promised while this compile ran, so a withdrawn
    /// compile goes back into the queue with it.
    promise: Option<(tokio::time::Instant, std::time::Duration)>,
    /// When the compile's admission reached the worker.
    dispatched_at: Option<tokio::time::Instant>,
    /// Set when `compile_cost` is a cached load's: the compile estimate
    /// the admission is repriced to if it runs well past that load.
    miss_cost: Option<std::time::Duration>,
    /// A background prewarm admission, which nobody asked for: it is
    /// never withdrawn for a request that left, and a refusal for lack
    /// of Neural Engine resources ends it without evicting anything.
    prewarm: bool,
}

/// Where a compile stood in the queue: its creation order and start key.
#[derive(Clone, Copy, Debug)]
struct QueuedPlace {
    seq: u64,
    enqueued_at: tokio::time::Instant,
    start_key: tokio::time::Instant,
}

impl Slot {
    /// Whether the 250 ms handoff to the requests that waited for this
    /// shape's compile is open at `now`.
    fn handing_off(&self, now: tokio::time::Instant) -> bool {
        self.state == SlotState::Resident
            && !self.joined.is_empty()
            && self.handoff_until.is_some_and(|until| now < until)
    }

    /// Predicted time left in this slot's compile, counted from the moment
    /// it reached the worker (all of it until then). A compile running past
    /// its prediction, or failed with an unknown outcome, is still given
    /// one more layer's worth of time.
    fn compile_remaining(&self, now: tokio::time::Instant) -> std::time::Duration {
        if self.compile_cost.is_zero() {
            return std::time::Duration::ZERO;
        }
        let layers = u32::try_from(self.executables.max(1)).unwrap_or(u32::MAX);
        let layer = self.compile_cost / layers;
        match (self.state, self.dispatched_at) {
            (SlotState::Admitting, None) => self.compile_cost,
            (SlotState::Admitting, Some(dispatched)) => {
                let elapsed = now.saturating_duration_since(dispatched);
                match self.miss_cost {
                    // Predicted as a cached load but still running long
                    // after it: aned is compiling, so count the compile.
                    Some(compile) if self.missed_load_at(dispatched) <= now => {
                        compile.saturating_sub(elapsed).max(compile / layers)
                    }
                    _ => self.compile_cost.saturating_sub(elapsed).max(layer),
                }
            }
            (SlotState::Failed, _) => layer,
            _ => std::time::Duration::ZERO,
        }
    }

    /// When an admission predicted as a cached load and dispatched at
    /// `dispatched` is taken to have turned into a compile.
    fn missed_load_at(&self, dispatched: tokio::time::Instant) -> tokio::time::Instant {
        dispatched + self.compile_cost * 2 + CACHED_LOAD_MISS_GRACE
    }
}

/// A cold compile waiting for its turn. At most one compile runs at a
/// time across all direct-ANE workers: Apple's compiler serves one layer
/// at a time machine-wide, so compiles run side by side gain no
/// throughput, and a small shape beside a wide one waits one wide layer
/// per layer of its own. The entry with the smallest `start_key` starts
/// next.
struct QueuedCompile {
    /// Creation order; breaks ties between equal start keys.
    seq: u64,
    enqueued_at: tokio::time::Instant,
    /// `enqueued_at + cost`, fixed at creation: cheapest first, with
    /// aging. An entry of cost C can only be passed by entries that
    /// arrive less than C after it, so a wide compile still gets a turn.
    start_key: tokio::time::Instant,
    /// The worker's seed estimate. The duration used in predictions is
    /// recomputed from it on every read ([`State::estimate`]), so an
    /// entry queued before the first measured compile is repriced once
    /// the machine factor is known; only `start_key` stays fixed.
    seed: std::time::Duration,
    /// The worker's load estimate, used instead of `seed` while the shape
    /// is known to be in aned's compile cache.
    load_seed: std::time::Duration,
    worker: Arc<dyn AneShapeWorker>,
    executables: usize,
    /// When the last request waiting for this entry left, and the retry
    /// delay it was given. The entry outlives its requests so a retry
    /// finds the shape compiled, but only for [`ORPHAN_EXPIRY_FACTOR`]
    /// times that delay unless another request attaches.
    promise: Option<(tokio::time::Instant, std::time::Duration)>,
}

impl QueuedCompile {
    fn order(&self) -> (tokio::time::Instant, u64) {
        (self.start_key, self.seq)
    }

    /// When this entry may start: compiles with a known cost wait a short
    /// gathering window so compiles requested together start cheapest first.
    fn gathered_at(&self) -> tokio::time::Instant {
        if self.seed.is_zero() {
            self.enqueued_at
        } else {
            self.enqueued_at + COMPILE_GATHER
        }
    }

    /// The instant after which an entry no request waits for is dropped.
    fn orphan_expiry(&self) -> Option<tokio::time::Instant> {
        self.promise
            .map(|(promised_at, retry)| promised_at + retry * ORPHAN_EXPIRY_FACTOR)
    }

    fn place(&self) -> QueuedPlace {
        QueuedPlace {
            seq: self.seq,
            enqueued_at: self.enqueued_at,
            start_key: self.start_key,
        }
    }
}

#[derive(Default)]
struct State {
    slots: BTreeMap<ShapeKey, Slot>,
    recovering: BTreeSet<String>,
    retired: BTreeSet<String>,
    waiters: VecDeque<u64>,
    /// The shape each queued request asked for, recorded on its first
    /// decision. A request whose shape already has a slot (resident,
    /// being admitted or being evicted) needs no budget, so it neither
    /// holds nor waits for the head of the FIFO.
    waiter_keys: BTreeMap<u64, ShapeKey>,
    /// Set while the queue head waits for an eviction victim and none is
    /// free: the id of its earliest request (or of the last request seen,
    /// for a compile kept only for a promise). Later requests then lease
    /// resident shapes in queue order through the scheduler, so a stream
    /// of short leases cannot starve the head.
    starved_head: Option<u64>,
    /// Each model's smallest published ladder rung. Eviction picks it only
    /// when no other unleased resident shape can be evicted, which keeps
    /// short requests (queries) from recompiling after a long one.
    smallest_rungs: BTreeMap<String, usize>,
    next_slot: u64,
    clock: u64,
    stats: AneResidencyStats,
    /// Cold compiles waiting for their turn, one per shape key.
    entries: BTreeMap<ShapeKey, QueuedCompile>,
    next_entry: u64,
    /// The latest bound (request deadline or wait timeout) of each queued
    /// request that was told its compile would be ready in time. A newer
    /// compile is not started ahead of it if that would break the bound.
    waiter_bounds: BTreeMap<u64, tokio::time::Instant>,
    /// Measured compile time per (model, shape, program).
    measured_costs: BTreeMap<(String, usize, AneProgram), std::time::Duration>,
    /// Moving average of measured compile time over the worker's seed
    /// estimate, so a slower machine corrects shapes not measured yet.
    machine_factor: Option<f64>,
    /// Whether aned holds a shape's compiled programs, per (model, shape):
    /// filled from the worker's `LOADED` report and set after every
    /// admission the worker reported. Absent means unknown, predicted as
    /// a compile.
    cached: BTreeMap<(String, usize), bool>,
    /// When an admission last showed each (model, shape) cached in aned,
    /// so a cache check that began earlier does not overwrite it.
    cached_learned_at: BTreeMap<(String, usize), tokio::time::Instant>,
    /// Requests answered with a handoff membership that have not leased
    /// or left yet, per worker.
    live_members: BTreeMap<String, u32>,
    /// Measured time to load a shape from aned's compiled copy, per
    /// (model, shape). Kept apart from compile times, and never used for
    /// the machine factor.
    measured_loads: BTreeMap<(String, usize), std::time::Duration>,
    // Kept outside residency slots so eviction and confirmed-exit recovery
    // cannot erase certification evidence. Disabled supervisors retain nothing.
    inventory_sink: Option<Vec<(ShapeKey, Arc<AnePlacementInventory>)>>,
    #[cfg(test)]
    recorded_samples: Vec<BTreeMap<String, Vec<usize>>>,
}

impl State {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn reserved_executables(&self) -> usize {
        // Admitting and evicting shapes retain their full reservation until the worker ack.
        self.slots.values().map(|slot| slot.executables).sum()
    }

    fn model_count(&self, model_ref: &str) -> usize {
        self.slots
            .keys()
            .filter(|key| key.model_ref == model_ref)
            .count()
    }

    fn is_pinned(&self, key: &ShapeKey) -> bool {
        key.program == AneProgram::Single
            && self.smallest_rungs.get(&key.model_ref) == Some(&key.shape)
    }

    /// Removes a request from the queue, wherever it is.
    fn leave_queue(&mut self, ticket: u64) -> bool {
        let queued = self.waiters.len();
        self.waiters.retain(|waiter| *waiter != ticket);
        self.waiter_keys.remove(&ticket);
        self.waiter_bounds.remove(&ticket);
        for slot in self.slots.values_mut() {
            slot.joined.remove(&ticket);
        }
        if self.starved_head == Some(ticket) {
            self.starved_head = None;
        }
        self.waiters.len() != queued
    }

    /// Whether `worker_id` cannot compile now: it is being recovered (a
    /// retiring worker is too, until its exit is confirmed). Its queued
    /// compiles keep their place but are not elected, so they cannot hold
    /// up other workers' compiles. A retired worker's queued compiles are
    /// dropped when it retires, and the scheduler answers its later
    /// requests with the retirement before queuing anything.
    fn worker_unavailable(&self, worker_id: &str) -> bool {
        self.recovering.contains(worker_id)
    }

    /// Predicted admission time of `key`: a load from aned's compiled copy
    /// when the shape is known to be cached there, a compile otherwise.
    fn estimate(
        &self,
        key: &ShapeKey,
        seed: std::time::Duration,
        load_seed: std::time::Duration,
    ) -> std::time::Duration {
        match self.load_estimate(key, seed, load_seed) {
            Some(load) => load,
            None => self.compile_estimate(key, seed),
        }
    }

    /// The predicted cached load of `key`, when aned is known to hold its
    /// programs and both costs are known: what it took last time, else
    /// the worker's load seed.
    fn load_estimate(
        &self,
        key: &ShapeKey,
        seed: std::time::Duration,
        load_seed: std::time::Duration,
    ) -> Option<std::time::Duration> {
        let cached = key.program == AneProgram::Single
            && self.cached.get(&(key.model_ref.clone(), key.shape)) == Some(&true);
        if !cached || seed.is_zero() || load_seed.is_zero() {
            return None;
        }
        Some(
            self.measured_loads
                .get(&(key.model_ref.clone(), key.shape))
                .copied()
                .unwrap_or(load_seed),
        )
    }

    /// Predicted compile time of `key`: what it took last time on this
    /// machine, else the worker's seed scaled by the machine factor.
    fn compile_estimate(&self, key: &ShapeKey, seed: std::time::Duration) -> std::time::Duration {
        if seed.is_zero() {
            return seed;
        }
        if let Some(measured) =
            self.measured_costs
                .get(&(key.model_ref.clone(), key.shape, key.program))
        {
            return *measured;
        }
        seed.mul_f64(self.machine_factor.unwrap_or(1.0))
    }

    /// Records a finished admission so later predictions use it, measured
    /// from the moment it reached the worker. With the worker's report of
    /// where each layer came from, an admission that loaded every layer
    /// from aned's cache is learned as that shape's load time, one that
    /// compiled every layer as a compile, and a mix as neither; the shape
    /// is cached afterwards either way. Without the report (an older
    /// worker), every admission is learned as a compile, as before.
    fn learn_admission(
        &mut self,
        key: &ShapeKey,
        seed: std::time::Duration,
        took: Option<std::time::Duration>,
        origins: Option<AdmissionOrigins>,
        finished: tokio::time::Instant,
    ) {
        let Some(origins) = origins else {
            if let Some(took) = took {
                self.learn(key, seed, took);
            }
            return;
        };
        if key.program != AneProgram::Single {
            return;
        }
        self.cached.insert((key.model_ref.clone(), key.shape), true);
        self.cached_learned_at
            .insert((key.model_ref.clone(), key.shape), finished);
        let Some(took) = took.filter(|took| !took.is_zero()) else {
            return;
        };
        match (origins.cache_hit_layers, origins.compiled_layers) {
            (0, 0) => {}
            (_, 0) => {
                self.measured_loads
                    .insert((key.model_ref.clone(), key.shape), took);
            }
            (0, _) => self.learn(key, seed, took),
            _ => {}
        }
    }

    /// Records a standalone compile so later predictions use it. Only
    /// single-shape programs are learned: the seed describes one shape,
    /// so a packed program measured against it would skew the factor.
    fn learn(&mut self, key: &ShapeKey, seed: std::time::Duration, took: std::time::Duration) {
        if seed.is_zero() || took.is_zero() || key.program != AneProgram::Single {
            return;
        }
        self.measured_costs
            .insert((key.model_ref.clone(), key.shape, key.program), took);
        let ratio = took.as_secs_f64() / seed.as_secs_f64();
        self.machine_factor = Some(match self.machine_factor {
            Some(factor) => (factor + ratio) / 2.0,
            None => ratio,
        });
    }

    /// Whether the module-wide compile gate is held: a compile is
    /// running, or one failed and its worker's exit is not confirmed yet
    /// (that compile may still be running in the old process). A failed
    /// slot is removed only by recovery or retirement after confirmed exit.
    fn compile_running(&self) -> bool {
        self.slots
            .values()
            .any(|slot| matches!(slot.state, SlotState::Admitting | SlotState::Failed))
    }

    /// Whether the compile gate is held only by a background prewarm
    /// admission.
    fn only_prewarm_running(&self) -> bool {
        let mut running = self
            .slots
            .values()
            .filter(|slot| matches!(slot.state, SlotState::Admitting | SlotState::Failed))
            .peekable();
        running.peek().is_some() && running.all(|slot| slot.prewarm)
    }

    /// Whether `worker_id`'s lane is serving: a shape of it is leased,
    /// or a request answered with a handoff membership has not leased or
    /// left yet. A member keeps its membership from that answer until it
    /// leases or leaves, so an open handoff cohort with a member still to
    /// lease always counts here.
    fn worker_serving(&self, worker_id: &str) -> bool {
        self.live_members.contains_key(worker_id)
            || self
                .slots
                .values()
                .any(|slot| slot.worker.worker_id() == worker_id && slot.leases != 0)
    }

    fn running_remaining(&self, now: tokio::time::Instant) -> std::time::Duration {
        self.slots
            .values()
            .map(|slot| slot.compile_remaining(now))
            .sum()
    }

    /// The tightest bound of the requests waiting for `key`'s entry.
    fn entry_bound(&self, key: &ShapeKey) -> Option<tokio::time::Instant> {
        self.waiter_keys
            .iter()
            .filter(|(_, waiting)| *waiting == key)
            .filter_map(|(ticket, _)| self.waiter_bounds.get(ticket).copied())
            .min()
    }

    /// Whether a request is queued for `key`.
    fn requested(&self, key: &ShapeKey) -> bool {
        self.waiter_keys.values().any(|waiting| waiting == key)
    }

    /// When `key` is predicted to be resident: the rest of the running
    /// compile, then every queued compile ordered before it, then its own,
    /// each at its current estimate. Entries of workers that cannot compile
    /// now are not elected, so they are not counted ahead. `None` when
    /// `key` is neither compiling nor queued.
    fn predicted_ready(
        &self,
        key: &ShapeKey,
        now: tokio::time::Instant,
    ) -> Option<tokio::time::Instant> {
        if let Some(slot) = self.slots.get(key) {
            return (slot.state == SlotState::Admitting).then(|| now + slot.compile_remaining(now));
        }
        let entry = self.entries.get(key)?;
        let ahead: std::time::Duration = self
            .entries
            .iter()
            .filter(|(other, queued)| {
                queued.order() < entry.order() && !self.worker_unavailable(&other.worker_id)
            })
            .map(|(other, queued)| self.estimate(other, queued.seed, queued.load_seed))
            .sum();
        Some(
            now + self.running_remaining(now)
                + ahead
                + self.estimate(key, entry.seed, entry.load_seed),
        )
    }

    /// The shape freed to retry an admission the worker refused for lack
    /// of Neural Engine resources: any unleased resident shape outside a
    /// handoff and outside a recovering worker, by eviction preference.
    fn resource_victim(
        &self,
        now: tokio::time::Instant,
    ) -> Option<(ShapeKey, u64, Arc<dyn AneShapeWorker>, u64)> {
        self.slots
            .iter()
            .filter(|(_, slot)| {
                slot.state == SlotState::Resident
                    && slot.leases == 0
                    && !slot.handing_off(now)
                    && !self.recovering.contains(slot.worker.worker_id())
            })
            .min_by_key(|(candidate, slot)| self.eviction_rank(candidate, slot, now))
            .map(|(candidate, slot)| {
                (
                    candidate.clone(),
                    slot.id,
                    slot.worker.clone(),
                    slot.generation,
                )
            })
    }

    /// A worker's queued compiles rejoin the queue when its recovery
    /// ends. They keep their start keys, but, like a newcomer, one is moved
    /// behind any queued compile whose accepted bound it would otherwise
    /// break. The returning compiles are placed together, in their order:
    /// each one is checked with the cost of those already placed ahead of
    /// the same compile, so several cannot together break a bound that
    /// each alone would keep. Call while the worker is still marked
    /// recovering, so the predictions it checks do not count these
    /// entries yet.
    fn rejoin(&mut self, worker_id: &str, now: tokio::time::Instant) {
        let mut keys: Vec<ShapeKey> = self
            .entries
            .keys()
            .filter(|key| key.worker_id == worker_id)
            .cloned()
            .collect();
        keys.sort_by_key(|key| self.entries[key].order());
        let mut placed: Vec<((tokio::time::Instant, u64), std::time::Duration)> = Vec::new();
        for key in keys {
            let entry = &self.entries[&key];
            let cost = self.estimate(&key, entry.seed, entry.load_seed);
            let mut order = entry.order();
            let mut others: Vec<(ShapeKey, (tokio::time::Instant, u64))> = self
                .entries
                .iter()
                .filter(|(other, _)| other.worker_id != worker_id)
                .map(|(other, queued)| (other.clone(), queued.order()))
                .collect();
            others.sort_by_key(|(_, other_order)| *other_order);
            let mut moved = false;
            for (other, other_order) in others {
                if order >= other_order {
                    continue;
                }
                let promised = self.entry_bound(&other);
                let ready = self.predicted_ready(&other, now);
                if let (Some(bound), Some(ready)) = (promised, ready) {
                    let returned_ahead: std::time::Duration = placed
                        .iter()
                        .filter(|(placed_order, _)| *placed_order < other_order)
                        .map(|(_, placed_cost)| *placed_cost)
                        .sum();
                    if ready + returned_ahead + cost > bound {
                        self.next_entry += 1;
                        order = (other_order.0, self.next_entry);
                        moved = true;
                    }
                }
            }
            if moved {
                let entry = self.entries.get_mut(&key).expect("listed above");
                entry.start_key = order.0;
                entry.seq = order.1;
            }
            placed.push((order, cost));
        }
    }

    /// Queues a cold compile for `key`. Its start key is `now + cost`,
    /// unless starting it ahead of an entry would push that entry past
    /// the bound its requests were promised; then it goes behind it.
    fn create_entry(
        &mut self,
        key: &ShapeKey,
        worker: &Arc<dyn AneShapeWorker>,
        executables: usize,
        now: tokio::time::Instant,
    ) {
        let seed = worker.compile_cost_seed(&key.model_ref, key.shape, executables);
        let load_seed = worker.load_cost_seed(&key.model_ref, key.shape, executables);
        let cost = self.estimate(key, seed, load_seed);
        let mut start_key = now + cost;
        let mut queued: Vec<_> = self.entries.iter().collect();
        queued.sort_by_key(|(_, entry)| entry.order());
        for (other, entry) in queued {
            if start_key >= entry.start_key {
                continue;
            }
            let promised = self.entry_bound(other);
            let ready = self.predicted_ready(other, now);
            if let (Some(bound), Some(ready)) = (promised, ready) {
                if ready + cost > bound {
                    start_key = entry.start_key;
                }
            }
        }
        self.next_entry += 1;
        self.entries.insert(
            key.clone(),
            QueuedCompile {
                seq: self.next_entry,
                enqueued_at: now,
                start_key,
                seed,
                load_seed,
                worker: worker.clone(),
                executables,
                promise: None,
            },
        );
    }

    /// Orders eviction candidates; the smallest goes first.
    fn eviction_rank(
        &self,
        key: &ShapeKey,
        slot: &Slot,
        now: tokio::time::Instant,
    ) -> (bool, bool, bool, bool, u64) {
        (
            !slot.worker.stream_idle(),
            self.waiter_keys.values().any(|waiting| waiting == key),
            self.is_pinned(key),
            slot.searched_at
                .is_some_and(|at| now.saturating_duration_since(at) < SEARCHED_SHAPE_PREFERENCE),
            slot.last_used,
        )
    }

    fn sample(&mut self) {
        self.stats.samples += 1;
        #[cfg(test)]
        {
            let mut map: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for key in self.slots.keys() {
                map.entry(key.model_ref.clone())
                    .or_default()
                    .push(key.shape);
            }
            self.recorded_samples.push(map);
        }
        let mut per_model: BTreeMap<&str, usize> = BTreeMap::new();
        for key in self.slots.keys() {
            *per_model.entry(key.model_ref.as_str()).or_default() += 1;
        }
        let largest = per_model.values().copied().max().unwrap_or(0);
        self.stats.max_resident_per_model = self.stats.max_resident_per_model.max(largest);
        self.stats.max_resident_total = self.stats.max_resident_total.max(self.slots.len());
    }
}

struct Inner {
    limits: AneResidencyLimits,
    executable_budget: usize,
    wait_timeout: std::time::Duration,
    state: Mutex<State>,
    changed: Notify,
    /// The scheduler's mailbox, created when the supervisor is first used.
    scheduler: Mutex<Option<tokio::sync::mpsc::UnboundedSender<scheduler::Msg>>>,
    /// Run the scheduler on a thread of its own (the production
    /// supervisor, shared by every direct-ANE engine, each of which has its
    /// own runtime) rather than on the first caller's runtime (tests, whose
    /// paused clocks the scheduler must share).
    dedicated_scheduler: bool,
    /// Set when the scheduler's loop ends: every request then gets
    /// `SchedulerStopped` (the lane is closed) instead of hanging.
    closed: std::sync::atomic::AtomicBool,
    next_waiter: AtomicU64,
    /// Whether the scheduler wants to hear about dropped leases (a starved
    /// head, a draining recovery or retirement, or an open handoff).
    watch_leases: std::sync::atomic::AtomicBool,
    /// Lets a test abort the scheduler task to check that its requests
    /// fail fast.
    #[cfg(test)]
    scheduler_task: Mutex<Option<tokio::task::AbortHandle>>,
    #[cfg(test)]
    admission_gate: Option<Arc<tokio::sync::Mutex<()>>>,
    #[cfg(test)]
    lease_decision_gate: Mutex<Option<(Arc<Notify>, Arc<Notify>)>>,
    /// Holds the scheduler once, right after a pass's decisions and before
    /// it arms its wake-up timer, so a test can move the clock between the
    /// two.
    #[cfg(test)]
    wait_decision_gate: Mutex<Option<(Arc<Notify>, Arc<Notify>)>>,
    /// Makes the scheduler take this long over each `Nudge` message, so a
    /// test can keep its mailbox busier than it can drain.
    #[cfg(test)]
    slow_nudges: Mutex<Option<std::time::Duration>>,
    /// Given to the scheduler when it starts; it is dropped with the
    /// scheduler, so a test can see the scheduler end.
    #[cfg(test)]
    scheduler_exit_signal: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    #[cfg(unix)]
    lane_lock: Mutex<Option<AneDirectLaneLock>>,
    #[cfg(unix)]
    lane_path: Option<PathBuf>,
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn new(limits: AneResidencyLimits, dedicated_scheduler: bool) -> Self {
        Self {
            limits,
            executable_budget: ANE_RESIDENT_EXECUTABLES_TOTAL,
            wait_timeout: ANE_ADMISSION_WAIT_TIMEOUT,
            state: Mutex::new(State::default()),
            changed: Notify::new(),
            scheduler: Mutex::new(None),
            dedicated_scheduler,
            closed: std::sync::atomic::AtomicBool::new(false),
            next_waiter: AtomicU64::new(0),
            watch_leases: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            scheduler_task: Mutex::new(None),
            #[cfg(test)]
            admission_gate: None,
            #[cfg(test)]
            lease_decision_gate: Mutex::new(None),
            #[cfg(test)]
            wait_decision_gate: Mutex::new(None),
            #[cfg(test)]
            slow_nudges: Mutex::new(None),
            #[cfg(test)]
            scheduler_exit_signal: Mutex::new(None),
            #[cfg(unix)]
            lane_lock: Mutex::new(None),
            #[cfg(unix)]
            lane_path: None,
        }
    }

    /// Sends `message` to the scheduler, starting it on first use.
    fn send(self: &Arc<Self>, message: scheduler::Msg) -> Result<(), AneResidencyError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(AneResidencyError::SchedulerStopped);
        }
        let mut mailbox = self
            .scheduler
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if mailbox.is_none() {
            let (task, sender) = scheduler::Scheduler::new(self);
            if self.dedicated_scheduler || tokio::runtime::Handle::try_current().is_err() {
                let started = std::thread::Builder::new()
                    .name("ane-compile-scheduler".into())
                    .spawn(move || {
                        synapse_core::thread_guard::protect_current_thread_or_abort();
                        match tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .on_thread_start(
                                synapse_core::thread_guard::protect_current_thread_or_abort,
                            )
                            .build()
                        {
                            Ok(runtime) => runtime.block_on(task.run()),
                            Err(error) => tracing::error!(
                                target: "worker",
                                error = %error,
                                "direct-ANE compile scheduler could not start a runtime"
                            ),
                        }
                    });
                if let Err(error) = started {
                    self.closed.store(true, Ordering::Release);
                    return Err(AneResidencyError::Io(error));
                }
            } else {
                let handle = tokio::spawn(task.run());
                #[cfg(test)]
                {
                    *self.scheduler_task.lock().unwrap() = Some(handle.abort_handle());
                }
                #[cfg(not(test))]
                drop(handle);
            }
            *mailbox = Some(sender);
        }
        let sender = mailbox.as_ref().expect("started above");
        if sender.send(message).is_err() {
            self.closed.store(true, Ordering::Release);
            return Err(AneResidencyError::SchedulerStopped);
        }
        Ok(())
    }

    /// Wakes the scheduler for a change requests do not report in
    /// detail. Does nothing before the scheduler has started.
    fn nudge(&self) {
        if let Some(sender) = self
            .scheduler
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            let _ = sender.send(scheduler::Msg::Nudge);
        }
    }
}

/// A request's place in the handoff cohort of a shape it waited for.
/// Dropping it removes the request from the cohort if it has not leased
/// through it (leasing removes it already), and wakes the scheduler when
/// that leaves the cohort empty, so the handoff barrier ends at once.
struct CohortMembership {
    inner: Arc<Inner>,
    key: ShapeKey,
    id: u64,
}

impl CohortMembership {
    /// A membership for request `id`, counted against its worker until it
    /// is dropped (the request leased, or left), so background prewarm
    /// does not take the worker stream while a member is on its way from
    /// its answer to its lease. Call with the state lock held.
    fn new(inner: &Arc<Inner>, state: &mut State, key: &ShapeKey, id: u64) -> Self {
        *state.live_members.entry(key.worker_id.clone()).or_default() += 1;
        Self {
            inner: inner.clone(),
            key: key.clone(),
            id,
        }
    }
}

impl Drop for CohortMembership {
    fn drop(&mut self) {
        let wake = {
            let mut state = self.inner.lock();
            let emptied = state
                .slots
                .get_mut(&self.key)
                .is_some_and(|slot| slot.joined.remove(&self.id) && slot.joined.is_empty());
            let last_member = match state.live_members.get_mut(&self.key.worker_id) {
                Some(count) => {
                    *count = count.saturating_sub(1);
                    *count == 0
                }
                None => false,
            };
            if last_member {
                state.live_members.remove(&self.key.worker_id);
            }
            emptied || last_member
        };
        if wake {
            self.inner.nudge();
        }
    }
}

/// Wakes the scheduler when a request stops waiting for its answer, so a
/// compile or eviction nobody needs any more can be withdrawn promptly.
struct DepartureNudge {
    inner: Arc<Inner>,
    armed: bool,
}

impl Drop for DepartureNudge {
    fn drop(&mut self) {
        if self.armed {
            self.inner.nudge();
        }
    }
}

/// Lets a serving request's expiry find the supervisor and worker it
/// waits on, for a fresh prediction.
fn link_request(inner: &Arc<Inner>, worker_id: &str) {
    let _ = REQUEST_WAITS.try_with(|waits| {
        *waits
            .link
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some((Arc::downgrade(inner), worker_id.to_owned()));
    });
}

/// Owns the direct-ANE residency budget. Cheap to clone; clones share it.
#[derive(Clone)]
pub struct AneResidencySupervisor {
    inner: Arc<Inner>,
}

impl AneResidencySupervisor {
    /// A supervisor that holds no lane lock (the caller holds it, or tests).
    pub fn new(limits: AneResidencyLimits) -> Self {
        Self {
            inner: Arc::new(Inner::new(limits, false)),
        }
    }

    /// A supervisor that initially owns the lane lock; a drained pause may
    /// release it and re-acquire it before admitting new work. This is the
    /// module's supervisor, shared by engines with runtimes of their own,
    /// so its scheduler runs on a thread of its own.
    #[cfg(unix)]
    pub fn with_lane_lock(limits: AneResidencyLimits, lock: AneDirectLaneLock) -> Self {
        let mut inner = Inner::new(limits, true);
        inner.lane_path = Some(lock.path().to_path_buf());
        inner.lane_lock = Mutex::new(Some(lock));
        Self {
            inner: Arc::new(inner),
        }
    }

    /// Takes the lane lock at `~/Library/Caches/ck-synapse/ane-direct.lock`;
    /// fails with `ane_lane_busy` while another process or its workers hold it.
    #[cfg(unix)]
    pub fn acquire_lane(limits: AneResidencyLimits) -> Result<Self, AneResidencyError> {
        let path = AneDirectLaneLock::default_path().ok_or_else(|| {
            AneResidencyError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                "HOME is not set, so the direct-ANE lane lock has no location",
            ))
        })?;
        Ok(Self::with_lane_lock(
            limits,
            AneDirectLaneLock::acquire(&path)?,
        ))
    }

    /// The held lane lock; spawned direct-ANE workers must inherit it
    /// (see [`inheritable_lock_stdio`]).
    #[cfg(unix)]
    pub fn inherited_lane_lock(&self) -> Result<Option<Arc<std::fs::File>>, AneResidencyError> {
        let lock = self.inner.lane_lock.lock().expect("lane lock");
        if lock.is_none() {
            if let Some(path) = &self.inner.lane_path {
                return Err(AneResidencyError::LaneBusy { path: path.clone() });
            }
        }
        Ok(lock.as_ref().map(AneDirectLaneLock::inheritable))
    }

    /// Release only after every owner has confirmed shutdown. A retained
    /// parent-side descriptor means shutdown has not yet freed the hardware.
    #[cfg(unix)]
    pub fn release_lane(&self) -> Result<(), AneResidencyError> {
        let mut lock = self.inner.lane_lock.lock().expect("lane lock");
        if let Some(held) = lock.as_ref() {
            if Arc::strong_count(&held.file) != 1 {
                return Err(AneResidencyError::LaneBusy {
                    path: held.path.clone(),
                });
            }
        }
        lock.take();
        Ok(())
    }

    /// Reopen the lane lock path through a fresh file description before new loads.
    #[cfg(unix)]
    pub fn reacquire_lane(&self) -> Result<(), AneResidencyError> {
        let mut lock = self.inner.lane_lock.lock().expect("lane lock");
        if lock.is_none() {
            if let Some(path) = &self.inner.lane_path {
                *lock = Some(AneDirectLaneLock::acquire(path)?);
            }
        }
        Ok(())
    }

    /// Enable capture before the first admission; existing events are not reconstructed.
    pub fn enable_observations(&mut self) {
        self.inner
            .lock()
            .inventory_sink
            .get_or_insert_with(Vec::new);
    }

    #[cfg(any(unix, test))]
    pub(crate) fn transcribe_shapes(
        &self,
        worker_id: &str,
        model_ref: &str,
    ) -> Vec<serde_json::Value> {
        let state = self.inner.lock();
        let mut shapes = BTreeMap::new();
        if let Some(sink) = &state.inventory_sink {
            for (key, inventory) in sink {
                if key.worker_id == worker_id && key.model_ref == model_ref {
                    shapes.insert(
                        key.shape,
                        serde_json::json!({"encoder_frames":key.shape,
                            "executables":inventory.executables,"cpu_stages":inventory.cpu_stages}),
                    );
                }
            }
        }
        shapes.into_values().collect()
    }

    /// Retained ADMITTED events and the independently maintained admission total.
    pub fn observations(&self) -> Option<(Vec<AnePlacementInventory>, u64)> {
        let state = self.inner.lock();
        state.inventory_sink.as_ref().map(|sink| {
            (
                sink.iter()
                    .map(|(_, inventory)| (**inventory).clone())
                    .collect(),
                state.stats.admitted,
            )
        })
    }

    /// Recover a transport-faulted owner after the inference task releases its
    /// lease. The scheduler drains the worker's leases and in-flight compile
    /// (bounded by the admission wait timeout), restarts it, and answers
    /// whether the replacement came up, or why not.
    pub async fn recover(&self, worker: &Arc<dyn AneShapeWorker>) -> Result<(), AneResidencyError> {
        self.recover_at_generation(worker, worker.generation())
            .await
    }

    /// Ignore faults from an owner generation that has already been replaced.
    ///
    /// The wait is bounded end to end: the drain (admission wait timeout),
    /// the scheduler's wait for the old process's exit
    /// (`EXIT_CONFIRMATION_GIVE_UP`, after which it answers that the worker
    /// is closed), and the replacement's start and model restore (another
    /// admission wait timeout).
    pub async fn recover_at_generation(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        generation: u64,
    ) -> Result<(), AneResidencyError> {
        let (reply, answer) = tokio::sync::oneshot::channel();
        if self
            .inner
            .send(scheduler::Msg::Recover {
                worker: worker.clone(),
                generation,
                reply,
            })
            .is_err()
        {
            return Err(AneResidencyError::SchedulerStopped);
        }
        let bound = self.inner.wait_timeout * 2 + scheduler::EXIT_CONFIRMATION_GIVE_UP;
        match tokio::time::timeout(bound, answer).await {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(_)) => Err(AneResidencyError::SchedulerStopped),
            Err(_) => Err(AneResidencyError::Channel(format!(
                "worker recovery did not finish within {} s",
                bound.as_secs()
            ))),
        }
    }

    /// Stop new leases and retain reservations until the owner has confirmed
    /// exit. If `shutdown` fails, the reservations stay charged but no
    /// longer hold the compile gate.
    pub async fn retire<F>(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        shutdown: F,
    ) -> Result<(), AneResidencyError>
    where
        F: Future<Output = Result<(), AneResidencyError>>,
    {
        let (reply, drained) = tokio::sync::oneshot::channel();
        if self
            .inner
            .send(scheduler::Msg::Retire {
                worker: worker.clone(),
                reply,
            })
            .is_ok()
        {
            let _ = drained.await;
        }
        let result = shutdown.await;
        let (reply, done) = tokio::sync::oneshot::channel();
        if self
            .inner
            .send(scheduler::Msg::RetireDone {
                worker_id: worker.worker_id().to_owned(),
                exit_confirmed: result.is_ok(),
                reply,
            })
            .is_ok()
        {
            let _ = done.await;
        }
        result
    }

    /// Records what a worker's `LOAD` found in aned's compile cache: of the
    /// `checked` rungs of `model_ref`, those in `cached` load from aned's
    /// compiled copy and are predicted as loads, the others as compiles.
    /// `checked_at` is when the check began (before `LOAD` was sent). For a
    /// rung an admission found cached after that instant, the admission's
    /// result is kept instead of this check's.
    pub fn record_compile_cache(
        &self,
        model_ref: &str,
        checked: &[usize],
        cached: &[usize],
        checked_at: tokio::time::Instant,
    ) -> Result<(), AneResidencyError> {
        self.inner.send(scheduler::Msg::CacheKnown {
            model_ref: model_ref.to_owned(),
            checked: checked.to_vec(),
            cached: cached.to_vec(),
            checked_at,
        })
    }

    /// Loads `shapes` of `model_ref` on `worker` in the background, at the
    /// lowest priority: one at a time, only while no request waits, never
    /// evicting and only within the free budget. Retiring the worker
    /// cancels what has not started. `lane` names the lane in the log line
    /// written when the prewarm ends. `notify` is called after each
    /// prewarm admission ends and when the prewarm finishes, but not when
    /// retirement cancels it. A worker is prewarmed at most once.
    pub fn prewarm(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
        lane: &str,
        shapes: &[usize],
        notify: Option<PrewarmNotify>,
    ) -> Result<(), AneResidencyError> {
        self.inner.send(scheduler::Msg::Prewarm {
            worker: worker.clone(),
            model_ref: model_ref.to_owned(),
            lane: lane.to_owned(),
            shapes: shapes.to_vec(),
            notify,
        })
    }

    pub fn limits(&self) -> AneResidencyLimits {
        self.inner.limits
    }

    pub fn stats(&self) -> AneResidencyStats {
        self.inner.lock().stats.clone()
    }

    /// Executables reserved against the budget, and leases currently held.
    #[cfg(all(unix, any(test, feature = "test-support")))]
    pub fn reservation_snapshot(&self) -> (usize, u32) {
        let state = self.inner.lock();
        (
            state.reserved_executables(),
            state.slots.values().map(|slot| slot.leases).sum(),
        )
    }

    /// Shapes counted against the budget, per model ref.
    pub fn resident_shapes(&self) -> BTreeMap<String, Vec<usize>> {
        let state = self.inner.lock();
        let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for key in state.slots.keys() {
            shapes
                .entry(key.model_ref.clone())
                .or_default()
                .push(key.shape);
        }
        shapes
    }

    /// Waits for `shape` of `model_ref` to be resident on `worker` and
    /// leases it. The lease must be dropped before the caller waits for
    /// anything else in the supervisor.
    pub async fn lease(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
        shape: usize,
    ) -> Result<AneShapeLease, AneResidencyError> {
        self.lease_until(worker, model_ref, shape, None).await
    }

    /// Deadline expiry stops queued admissions; active RPCs finish accounting
    /// before their late result is discarded.
    pub async fn lease_until(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
        shape: usize,
        request_deadline: Option<tokio::time::Instant>,
    ) -> Result<AneShapeLease, AneResidencyError> {
        self.lease_for(worker, model_ref, shape, QueueClass::Bulk, request_deadline)
            .await
    }

    /// [`Self::lease_until`] for a request of the given class. A search's lease
    /// protects its shape for a while (see [`SEARCHED_SHAPE_PREFERENCE`]).
    async fn lease_for(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
        shape: usize,
        class: QueueClass,
        request_deadline: Option<tokio::time::Instant>,
    ) -> Result<AneShapeLease, AneResidencyError> {
        // Tokio's clock, so that tests on a paused clock measure the same time
        // as the admission deadline.
        #[cfg(test)]
        let started = tokio::time::Instant::now();
        let result = self
            .lease_inner(
                worker,
                model_ref,
                shape,
                AneProgram::Single,
                request_deadline,
            )
            .await
            .map(|mut lease| {
                lease.class = class;
                lease
            });
        #[cfg(test)]
        let _ = ADMISSION_WAITS.try_with(|waits| {
            waits.lock().unwrap().push(AdmissionWait {
                shape,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                admitted: result.is_ok(),
            })
        });
        result
    }

    async fn lease_inner(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
        shape: usize,
        program: AneProgram,
        request_deadline: Option<tokio::time::Instant>,
    ) -> Result<AneShapeLease, AneResidencyError> {
        let key = ShapeKey {
            worker_id: worker.worker_id().to_owned(),
            model_ref: model_ref.to_string(),
            shape,
            program,
        };
        let executables = if matches!(program, AneProgram::Packed { .. }) {
            28
        } else {
            worker.executable_count(model_ref)?
        };
        if executables > self.inner.executable_budget {
            return Err(resource_refusal(AneResidencyError::Channel(
                "shape exceeds executable budget".into(),
            )));
        }
        let deadline = tokio::time::Instant::now() + self.inner.wait_timeout;
        // The latest moment this request can still use its shape.
        let bound = request_deadline.map_or(deadline, |request| request.min(deadline));
        link_request(&self.inner, worker.worker_id());
        let mut cohort = None;
        // Leaves the handoff cohort if this request stops before leasing
        // through it, so the barrier does not wait for a member that left.
        let mut membership: Option<CohortMembership> = None;
        loop {
            if request_deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
                #[cfg(test)]
                pass_worker_gate(worker).await;
                return Err(lease_deadline_expired());
            }
            ensure_request_live()?;
            #[cfg(test)]
            {
                let gate = self.inner.lease_decision_gate.lock().unwrap().take();
                if let Some((checked, continue_grant)) = gate {
                    checked.notify_one();
                    continue_grant.notified().await;
                }
            }
            ensure_request_live()?;
            let member = membership.take();
            let leased = self.try_lease(&key, worker, cohort.take());
            drop(member);
            if let Some(lease) = leased? {
                #[cfg(test)]
                admission_trace::event("lease_grant", model_ref, shape);
                return Ok(lease);
            }
            // Not resident (or a barrier applies): ask the scheduler and
            // wait for its one answer. Going away just drops the receiver.
            let id = self.inner.next_waiter.fetch_add(1, Ordering::Relaxed) + 1;
            let (reply, answer) = tokio::sync::oneshot::channel();
            self.inner.send(scheduler::Msg::Want(scheduler::Want {
                id,
                key: key.clone(),
                worker: worker.clone(),
                executables,
                bound: Some(bound),
                deadline: request_deadline,
                reply: scheduler::Reply::Lease(reply),
                trace: scheduler::Trace::current(),
            }))?;
            enter_wait(WaitPhase::Scheduled { id, shape });
            let left = DepartureNudge {
                inner: self.inner.clone(),
                armed: true,
            };
            let mut answer = answer;
            let answer = match cancellable_wait(&mut answer).await {
                // A request whose turn started the compile keeps its serving
                // task (and with it the lane's serving gate) until the
                // compile's reply has drained, even after its caller went
                // away; it then discards the result.
                Err(AneResidencyError::Abandoned) if self.owns_running_compile(&key, id) => {
                    let _ = answer.await;
                    Err(AneResidencyError::Abandoned)
                }
                other => other,
            };
            let mut left = left;
            left.armed = matches!(answer, Err(_) | Ok(Err(_)));
            match answer {
                Err(error) => return Err(error),
                Ok(Err(_)) => return Err(AneResidencyError::SchedulerStopped),
                Ok(Ok(scheduler::Answer::Lease { lease, compiled })) => {
                    enter_wait(if compiled {
                        WaitPhase::Compile(shape)
                    } else {
                        WaitPhase::Other
                    });
                    #[cfg(test)]
                    admission_trace::event("lease_grant", model_ref, shape);
                    return Ok(lease);
                }
                Ok(Ok(scheduler::Answer::Ready)) => {
                    enter_wait(WaitPhase::Compile(shape));
                    cohort = Some(id);
                }
                Ok(Ok(scheduler::Answer::Joined(member))) => {
                    enter_wait(WaitPhase::Compile(shape));
                    cohort = Some(id);
                    membership = Some(member);
                }
                Ok(Ok(scheduler::Answer::Failed(error))) => {
                    #[cfg(test)]
                    if matches!(
                        error,
                        AneResidencyError::ShapeCompiling { .. }
                            | AneResidencyError::DeadlineExceeded
                    ) {
                        pass_worker_gate(worker).await;
                    }
                    return Err(error);
                }
            }
        }
    }

    fn packed_key(worker: &Arc<dyn AneShapeWorker>, model_ref: &str) -> ShapeKey {
        ShapeKey {
            worker_id: worker.worker_id().into(),
            model_ref: model_ref.into(),
            shape: synapse_core::PACKED_WIDTH,
            program: AneProgram::Packed {
                program_revision: synapse_core::PACKED_PROGRAM_REVISION,
            },
        }
    }

    /// Borrow only an already compiled program whose output matched standalone
    /// output bit-for-bit on the qualification fixtures. A missing program
    /// returns None instead of triggering compilation. A stopped scheduler
    /// closes the lane for packed requests too, as for `try_lease`.
    fn try_packed_lease(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
        class: QueueClass,
    ) -> Result<Option<AneShapeLease>, AneResidencyError> {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(AneResidencyError::SchedulerStopped);
        }
        let key = Self::packed_key(worker, model_ref);
        let mut state = self.inner.lock();
        // Packed arrivals have no budget-queue ticket. Do not let their fast
        // path repeatedly lease the only program a starved admission can evict.
        if state.starved_head.is_some() {
            return Ok(None);
        }
        if state.recovering.contains(worker.worker_id())
            || state.retired.contains(worker.worker_id())
        {
            return Ok(None);
        }
        let now = state.tick();
        let Some(slot) = state.slots.get_mut(&key) else {
            return Ok(None);
        };
        if slot.state != SlotState::Resident
            || !slot.packed_qualified
            || slot.generation != worker.generation()
        {
            return Ok(None);
        }
        slot.leases += 1;
        slot.last_used = now;
        Ok(Some(AneShapeLease {
            inner: self.inner.clone(),
            key,
            slot_id: slot.id,
            class,
            inventory: slot.inventory.clone(),
        }))
    }

    fn packed_resident(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
    ) -> Result<bool, AneResidencyError> {
        // Only a question, so not a search's use of the program.
        let lease = self.try_packed_lease(worker, model_ref, QueueClass::Bulk)?;
        Ok(lease.is_some())
    }

    fn preparation_possible(&self, worker: &Arc<dyn AneShapeWorker>) -> bool {
        let state = self.inner.lock();
        if !state.waiters.is_empty()
            || state.recovering.contains(worker.worker_id())
            || state.retired.contains(worker.worker_id())
        {
            return false;
        }
        // A background prewarm admission does not hold preparation off:
        // preparation outranks it (see the scheduler's `admit_want`).
        if state.slots.values().any(|slot| {
            slot.worker.worker_id() == worker.worker_id()
                && (slot.leases != 0 || (slot.state == SlotState::Admitting && !slot.prewarm))
        }) {
            return false;
        }
        let reclaimable: usize = state
            .slots
            .values()
            .filter(|slot| {
                // A running prewarm admission counts too: its shape is
                // unleased and evictable as soon as it is resident, and
                // the scheduler makes preparation wait for that.
                (slot.state == SlotState::Resident
                    || (slot.state == SlotState::Admitting && slot.prewarm))
                    && slot.leases == 0
                    && !state.recovering.contains(slot.worker.worker_id())
            })
            .map(|slot| slot.executables)
            .sum();
        state.reserved_executables().saturating_add(28)
            <= self.inner.executable_budget.saturating_add(reclaimable)
    }

    /// Preparation does not wait for the shared executable budget behind live
    /// requests or for this worker's own work: the scheduler answers `None`
    /// at once unless the packed program can be compiled now (evicting if
    /// needed), and retry happens after the lane's last in-flight request
    /// completes.
    async fn prepare_packed_lease(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
    ) -> Result<Option<AneShapeLease>, AneResidencyError> {
        let key = Self::packed_key(worker, model_ref);
        let id = self.inner.next_waiter.fetch_add(1, Ordering::Relaxed) + 1;
        let (reply, answer) = tokio::sync::oneshot::channel();
        self.inner.send(scheduler::Msg::Want(scheduler::Want {
            id,
            key,
            worker: worker.clone(),
            executables: 28,
            bound: None,
            deadline: None,
            reply: scheduler::Reply::Prepare(reply),
            trace: scheduler::Trace::current(),
        }))?;
        answer
            .await
            .map_err(|_| AneResidencyError::SchedulerStopped)?
    }

    fn qualify_packed(&self, lease: &AneShapeLease) {
        if let Some(slot) = self
            .inner
            .lock()
            .slots
            .get_mut(&lease.key)
            .filter(|slot| slot.id == lease.slot_id)
        {
            slot.packed_qualified = true;
        }
    }

    /// Runs a request whose sequences have `lengths` tokens, one ladder
    /// rung at a time in ascending order. `run` receives the rung and the
    /// indices of the sequences padded to it, and must return one output
    /// per index; it runs while that rung's lease is held, and the lease is
    /// released before the next rung is requested. Outputs come back in
    /// the order of `lengths`.
    pub async fn run_by_rung<T, F, Fut>(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
        lengths: &[usize],
        run: F,
    ) -> Result<Vec<T>, AneResidencyError>
    where
        F: FnMut(usize, Vec<usize>) -> Fut,
        Fut: Future<Output = Result<Vec<T>, AneResidencyError>>,
    {
        self.run_by_published_rung(worker, model_ref, lengths, &ANE_SHAPE_LADDER, run)
            .await
    }

    /// Runs against the ladder advertised by the loaded worker, preserving
    /// the same lease lifetime and output ordering as `run_by_rung`.
    pub async fn run_by_published_rung<T, F, Fut>(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
        lengths: &[usize],
        ladder: &[usize],
        run: F,
    ) -> Result<Vec<T>, AneResidencyError>
    where
        F: FnMut(usize, Vec<usize>) -> Fut,
        Fut: Future<Output = Result<Vec<T>, AneResidencyError>>,
    {
        self.run_by_published_rung_until(
            worker,
            model_ref,
            lengths,
            ladder,
            QueueClass::Bulk,
            None,
            run,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn run_by_published_rung_until<T, F, Fut>(
        &self,
        worker: &Arc<dyn AneShapeWorker>,
        model_ref: &str,
        lengths: &[usize],
        ladder: &[usize],
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        mut run: F,
    ) -> Result<Vec<T>, AneResidencyError>
    where
        F: FnMut(usize, Vec<usize>) -> Fut,
        Fut: Future<Output = Result<Vec<T>, AneResidencyError>>,
    {
        if ladder.is_empty() || ladder[0] == 0 || ladder.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(AneResidencyError::Channel(
                "invalid published bucket ladder".into(),
            ));
        }
        self.inner
            .lock()
            .smallest_rungs
            .insert(model_ref.to_string(), ladder[0]);
        let mut rungs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (index, &n_tokens) in lengths.iter().enumerate() {
            let rung = ladder
                .iter()
                .copied()
                .find(|rung| *rung >= n_tokens)
                .ok_or(AneResidencyError::SequenceTooLong {
                    n_tokens,
                    max: ladder[ladder.len() - 1],
                })?;
            rungs.entry(rung).or_default().push(index);
        }
        let mut outputs: Vec<Option<T>> = (0..lengths.len()).map(|_| None).collect();
        for (rung, indices) in rungs {
            ensure_request_live()?;
            let lease = self
                .lease_for(worker, model_ref, rung, class, deadline)
                .await?;
            if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
                drop(lease);
                return Err(lease_deadline_expired());
            }
            ensure_request_live()?;
            let results = run(rung, indices.clone()).await;
            drop(lease);
            let results = results?;
            if results.len() != indices.len() {
                return Err(AneResidencyError::Channel(format!(
                    "rung {rung} returned {} outputs for {} sequences",
                    results.len(),
                    indices.len()
                )));
            }
            for (index, value) in indices.into_iter().zip(results) {
                outputs[index] = Some(value);
            }
        }
        Ok(outputs
            .into_iter()
            .map(|value| value.expect("every sequence belongs to exactly one rung"))
            .collect())
    }

    /// The lease fast path: one lock of the state, no message. Leases
    /// `key` if it is resident, of the worker's current generation, and
    /// no scheduler barrier applies. A barrier applies while a starved
    /// head waits for a victim (requests then lease in queue order through
    /// the scheduler), except for `cohort`, a request the scheduler told
    /// its compile is ready, which may lease during the 250 ms handoff.
    fn try_lease(
        &self,
        key: &ShapeKey,
        worker: &Arc<dyn AneShapeWorker>,
        cohort: Option<u64>,
    ) -> Result<Option<AneShapeLease>, AneResidencyError> {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(AneResidencyError::SchedulerStopped);
        }
        let mut state = self.inner.lock();
        // A retired worker is also marked recovering until its exit is
        // confirmed, and has no slots after; the scheduler then answers
        // its requests with the retirement.
        if state.recovering.contains(worker.worker_id()) {
            return Ok(None);
        }
        let now = tokio::time::Instant::now();
        let starved = state.starved_head.is_some();
        let tick = state.tick();
        let Some(slot) = state.slots.get_mut(key) else {
            return Ok(None);
        };
        if slot.state != SlotState::Resident || slot.generation != worker.generation() {
            return Ok(None);
        }
        let member = cohort.is_some_and(|id| slot.joined.contains(&id) && slot.handing_off(now));
        if !member && starved {
            return Ok(None);
        }
        slot.leases += 1;
        slot.last_used = tick;
        if let Some(id) = cohort.filter(|_| member) {
            slot.joined.remove(&id);
        }
        let lease = AneShapeLease {
            inner: self.inner.clone(),
            key: key.clone(),
            slot_id: slot.id,
            class: QueueClass::Bulk,
            inventory: slot.inventory.clone(),
        };
        let handoff_ended = member && slot.joined.is_empty();
        drop(state);
        if handoff_ended {
            // The last cohort member leased: the head waiting behind the
            // handoff may take its turn now.
            self.inner.nudge();
        }
        Ok(Some(lease))
    }

    /// Whether request `id` reserved the compile of `key` and that compile
    /// has already reached the worker. Before then a cancelled owner simply
    /// leaves, and the scheduler withdraws the compile if nobody else waits
    /// for it and no promise is live, so nothing reaches the wire.
    fn owns_running_compile(&self, key: &ShapeKey, id: u64) -> bool {
        self.inner.lock().slots.get(key).is_some_and(|slot| {
            slot.state == SlotState::Admitting
                && slot.owner == Some(id)
                && slot.dispatched_at.is_some()
        })
    }

    /// Test only: evicts a slot the test has marked `Evicting`, through
    /// the scheduler; returns whether the worker acknowledged it.
    #[cfg(test)]
    async fn evict(&self, _owner: Arc<dyn AneShapeWorker>, key: ShapeKey, slot_id: u64) -> bool {
        let (reply, answer) = tokio::sync::oneshot::channel();
        if self
            .inner
            .send(scheduler::Msg::Evict {
                key,
                slot_id,
                reply,
            })
            .is_err()
        {
            return false;
        }
        answer.await.unwrap_or(false)
    }
}

fn resource_refusal(error: AneResidencyError) -> AneResidencyError {
    AneResidencyError::ResourcesExhausted {
        msg: error.to_string(),
        retry_after_ms: ANE_RESOURCES_RETRY_AFTER_MS,
    }
}

/// Recovers `worker` through the supervisor's scheduler (see
/// [`AneResidencySupervisor::recover`]).
#[cfg(test)]
async fn recover_worker(inner: &Arc<Inner>, worker: &Arc<dyn AneShapeWorker>) -> bool {
    AneResidencySupervisor {
        inner: inner.clone(),
    }
    .recover(worker)
    .await
    .is_ok()
}

/// A held lease on one resident shape; dropping it releases the lease.
pub struct AneShapeLease {
    inner: Arc<Inner>,
    key: ShapeKey,
    slot_id: u64,
    /// Whose lease this is. Leases are granted as `Bulk`; `lease_for` then
    /// records the class of the request.
    class: QueueClass,
    inventory: Option<Arc<AnePlacementInventory>>,
}

impl AneShapeLease {
    pub fn model_ref(&self) -> &str {
        &self.key.model_ref
    }

    pub fn shape(&self) -> usize {
        self.key.shape
    }

    /// The placement inventory the worker reported when it admitted the shape.
    pub fn inventory(&self) -> Option<&AnePlacementInventory> {
        self.inventory.as_deref()
    }
}

impl Drop for AneShapeLease {
    fn drop(&mut self) {
        let mut state = self.inner.lock();
        let now = state.tick();
        if let Some(slot) = state
            .slots
            .get_mut(&self.key)
            .filter(|slot| slot.id == self.slot_id)
        {
            slot.leases = slot.leases.saturating_sub(1);
            slot.last_used = now;
            if self.class == QueueClass::Interactive {
                slot.searched_at = Some(tokio::time::Instant::now());
            }
        }
        drop(state);
        self.inner.changed.notify_waiters();
        // Only a scheduler waiting on leases (a starved head, a draining
        // recovery or retirement, an open handoff) needs to hear about
        // this; the inference hot path sends nothing otherwise.
        if self.inner.watch_leases.load(Ordering::Acquire) {
            self.inner.nudge();
        }
    }
}

/// Opens a fresh connection to a direct-ANE worker process (spawning it
/// and completing its HELLO).
pub type AneWorkerConnector<S> = Box<
    dyn Fn() -> BoxFuture<'static, Result<AneWorkerSession<S>, AneResidencyError>> + Send + Sync,
>;

/// A stream plus its owning process's exit confirmation. After the stream
/// closes, `confirm_exit` must wait for the child's exit status, not merely
/// send a termination signal. In-memory tests model a process with a server
/// task and confirm that task ended instead.
pub struct AneWorkerSession<S> {
    /// The worker process's id, for logs, when known.
    pub pid: Option<u32>,
    pub stream: S,
    pub packed: Option<synapse_core::PackedCapability>,
    /// Frame limit agreed in this worker's handshake, when the connector
    /// knows it; otherwise the channel's configured limit applies.
    pub max_frame: Option<u32>,
    pub confirm_exit: BoxFuture<'static, Result<(), AneResidencyError>>,
}

#[cfg(test)]
struct CompileRpcClock(std::time::Instant);
#[cfg(test)]
impl Drop for CompileRpcClock {
    fn drop(&mut self) {
        let _ = COMPILE_RPC_MS.try_with(|elapsed| {
            *elapsed.lock().unwrap() = Some(self.0.elapsed().as_secs_f64() * 1000.0)
        });
    }
}

// Dropping a partially completed exchange leaves unread framing on the socket.
// Fault it before the stream mutex is released so no next request can consume it.
struct ExchangeFaultGuard<'a> {
    faulted: &'a std::sync::atomic::AtomicBool,
    completed: bool,
}
impl Drop for ExchangeFaultGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.faulted.store(true, Ordering::Relaxed);
        }
    }
}

/// Where a test may hold an expired wait before it is classified.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateSite {
    /// The caller of `infer_permitted`, after its own timer expired.
    Caller,
    /// The serving task's own lease, stream or permit wait.
    Inner,
}

/// Holds expired waits at each `GateSite` until the test releases it, and
/// counts how many have arrived there.
#[cfg(test)]
pub struct ClassifyGate {
    arrived: [AtomicU64; 2],
    changed: Notify,
    open: [tokio::sync::Semaphore; 2],
}

#[cfg(test)]
impl ClassifyGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            arrived: [AtomicU64::new(0), AtomicU64::new(0)],
            changed: Notify::new(),
            open: [
                tokio::sync::Semaphore::new(0),
                tokio::sync::Semaphore::new(0),
            ],
        })
    }

    fn index(site: GateSite) -> usize {
        match site {
            GateSite::Caller => 0,
            GateSite::Inner => 1,
        }
    }

    async fn pass(&self, site: GateSite) {
        self.arrived[Self::index(site)].fetch_add(1, Ordering::SeqCst);
        self.changed.notify_waiters();
        // Closed means released: every waiter at this site proceeds.
        let _ = self.open[Self::index(site)].acquire().await;
    }

    /// Lets every wait held (now or later) at `site` be classified.
    fn release(&self, site: GateSite) {
        self.open[Self::index(site)].close();
    }

    /// Waits until at least `count` expired waits have reached `site`.
    async fn reached(&self, site: GateSite, count: u64) {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.arrived[Self::index(site)].load(Ordering::SeqCst) >= count {
                return;
            }
            changed.await;
        }
    }
}

#[cfg(test)]
async fn pass_worker_gate(worker: &Arc<dyn AneShapeWorker>) {
    if let Some(gate) = worker.classify_gate() {
        gate.pass(GateSite::Inner).await;
    }
}

/// Admission exchanges kept in a channel's history. Admits are rare and
/// each holds the stream for a whole compile, so 16 covers far more than
/// any request's stream wait in practice.
const ADMIT_HISTORY: usize = 16;

/// One admission exchange's hold on the worker stream.
#[derive(Clone, Copy, Debug)]
struct AdmitHold {
    id: u64,
    shape: usize,
    start: tokio::time::Instant,
    /// `None` while the admit still holds the stream.
    end: Option<tokio::time::Instant>,
}

/// When admission (compile) exchanges held the worker stream, so a stream
/// wait that expires can be classified by what it actually waited behind.
#[derive(Default)]
struct StreamHolder {
    /// The shape an admission exchange holding the stream now is compiling.
    compiling: Option<usize>,
    /// The most recent admit holds, oldest first; at most `ADMIT_HISTORY`.
    admits: VecDeque<AdmitHold>,
    /// The latest end, and its shape, among holds already dropped from
    /// `admits`. A wait that began before this instant may have overlapped
    /// a forgotten hold.
    forgotten: Option<(tokio::time::Instant, usize)>,
    next_id: u64,
}

impl StreamHolder {
    /// Records an admit that took the stream at `start`.
    fn begin_admit(&mut self, shape: usize, start: tokio::time::Instant) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.admits.push_back(AdmitHold {
            id,
            shape,
            start,
            end: None,
        });
        if self.admits.len() > ADMIT_HISTORY {
            // Only the newest hold can still be open: the stream has one
            // holder at a time, so the dropped hold has ended.
            if let Some(old) = self.admits.pop_front() {
                let end = old.end.unwrap_or(old.start);
                if self.forgotten.is_none_or(|(latest, _)| end >= latest) {
                    self.forgotten = Some((end, old.shape));
                }
            }
        }
        id
    }

    fn end_admit(&mut self, id: u64, end: tokio::time::Instant) {
        if let Some(hold) = self.admits.iter_mut().find(|hold| hold.id == id) {
            hold.end = Some(end);
        }
    }

    /// The shape of an admit that held the stream at some moment of
    /// `[start, deadline]`, if any. When the history no longer reaches back
    /// to `start`, the answer is unknown and errs towards a compile. Both
    /// possible answers tell the client its request was not run; erring
    /// this way gives it `shape_compiling`, which says the same request may
    /// be sent again, instead of `deadline_exceeded`, which says it may not.
    fn compile_during(
        &self,
        start: tokio::time::Instant,
        deadline: tokio::time::Instant,
    ) -> Option<usize> {
        let now = tokio::time::Instant::now();
        self.admits
            .iter()
            .rev()
            .find(|hold| hold.start <= deadline && hold.end.unwrap_or(now) >= start)
            .map(|hold| hold.shape)
            .or_else(|| {
                self.forgotten
                    .filter(|(end, _)| *end >= start)
                    .map(|(_, shape)| shape)
            })
    }
}

/// Marks one exchange as the stream holder for as long as it runs,
/// including when it is dropped part way through, and records admit holds.
struct HolderMark<'a> {
    holder: &'a Mutex<StreamHolder>,
    admit: Option<u64>,
}
impl<'a> HolderMark<'a> {
    fn hold(holder: &'a Mutex<StreamHolder>, compiling: Option<usize>) -> Self {
        let mut state = holder
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.compiling = compiling;
        let admit = compiling.map(|shape| state.begin_admit(shape, tokio::time::Instant::now()));
        Self { holder, admit }
    }
}
impl Drop for HolderMark<'_> {
    fn drop(&mut self) {
        let mut state = self
            .holder
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.compiling = None;
        if let Some(id) = self.admit {
            state.end_admit(id, tokio::time::Instant::now());
        }
    }
}

#[derive(Default)]
struct ChannelFaults {
    strikes: usize,
    last_generation: Option<u64>,
    until: Option<std::time::Instant>,
    #[cfg(test)]
    clock: Option<std::time::Instant>,
}

impl ChannelFaults {
    fn now(&self) -> std::time::Instant {
        #[cfg(test)]
        if let Some(now) = self.clock {
            return now;
        }
        std::time::Instant::now()
    }
    fn remaining(&mut self) -> Option<u64> {
        let until = self.until?;
        let now = self.now();
        if now >= until {
            self.strikes = 0;
            self.last_generation = None;
            self.until = None;
            None
        } else {
            Some(
                u64::try_from(until.duration_since(now).as_millis())
                    .unwrap_or(u64::MAX)
                    .max(1),
            )
        }
    }
}

/// A serial direct-ANE connection. Waiting for residency capacity must not
/// lock the stream and block runnable inference; only wire exchanges and
/// recovery that waits for the old process to exit hold that lock.
pub struct AneWorkerChannel<S> {
    worker_id: String,
    max_frame: u32,
    stream: tokio::sync::Mutex<Option<AneWorkerSession<S>>>,
    /// Where bulk inference queues before it joins the queue for `stream`.
    /// Admissions, evictions and recovery take the stream directly, because
    /// requests wait for them.
    stream_turnstile: Turnstile,
    connect: AneWorkerConnector<S>,
    loaded_models: Mutex<BTreeMap<String, WorkerRequest>>,
    faulted: std::sync::atomic::AtomicBool,
    // Successful LOAD/PING/compile cannot hide broken serving. Only a
    // drained serving result clears consecutive faults on this generation.
    faults: Mutex<ChannelFaults>,
    exit_unconfirmed: std::sync::atomic::AtomicBool,
    retired: std::sync::atomic::AtomicBool,
    packed_enabled: std::sync::atomic::AtomicBool,
    packed_reason_logged: std::sync::atomic::AtomicBool,
    request_counter: AtomicU64,
    stop_exchanges: Notify,
    generation: AtomicU64,
    shape_rpc_timeout: std::time::Duration,
    owner_exit_timeout: std::time::Duration,
    holder: Mutex<StreamHolder>,
    /// The current worker process's id, when the connector reports it.
    pid: Mutex<Option<u32>>,
    #[cfg(test)]
    classify_gate: Mutex<Option<Arc<ClassifyGate>>>,
    /// Replaces the pinned compile-cost seed in tests. Mock workers compile
    /// instantly, so test channels start with a zero seed (no early
    /// refusals, arrival order); the real-hardware stress clears it.
    #[cfg(any(test, feature = "test-support"))]
    test_compile_seed: Mutex<Option<std::time::Duration>>,
}

impl<S> AneWorkerChannel<S>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    pub async fn connect(
        worker_id: impl Into<String>,
        max_frame: u32,
        connect: AneWorkerConnector<S>,
    ) -> Result<Self, AneResidencyError> {
        let stream = connect().await?;
        let stream_pid = stream.pid;
        let packed_enabled =
            stream.packed.as_ref() == Some(&synapse_core::PackedCapability::tight256());
        Ok(Self {
            worker_id: worker_id.into(),
            max_frame,
            stream: tokio::sync::Mutex::new(Some(stream)),
            stream_turnstile: Turnstile::default(),
            connect,
            loaded_models: Mutex::new(BTreeMap::new()),
            faulted: std::sync::atomic::AtomicBool::new(false),
            faults: Mutex::new(ChannelFaults::default()),
            exit_unconfirmed: std::sync::atomic::AtomicBool::new(false),
            retired: std::sync::atomic::AtomicBool::new(false),
            packed_enabled: std::sync::atomic::AtomicBool::new(packed_enabled),
            packed_reason_logged: std::sync::atomic::AtomicBool::new(false),
            request_counter: AtomicU64::new(0),
            stop_exchanges: Notify::new(),
            generation: AtomicU64::new(0),
            // Compiling/loading all 22 GTE layers at length 8192 took 115.495s
            // in debug; 600s leaves headroom for that but bounds a silent worker.
            shape_rpc_timeout: std::time::Duration::from_secs(600),
            owner_exit_timeout: super::exit_fence::OWNER_EXIT_TIMEOUT,
            holder: Mutex::new(StreamHolder::default()),
            pid: Mutex::new(stream_pid),
            #[cfg(test)]
            classify_gate: Mutex::new(None),
            #[cfg(any(test, feature = "test-support"))]
            test_compile_seed: Mutex::new(if cfg!(test) {
                Some(std::time::Duration::ZERO)
            } else {
                None
            }),
        })
    }

    /// Prevent replacement spawning while retirement drains existing leases.
    fn charge_fault(&self, generation: u64) {
        let mut faults = self.faults.lock().unwrap_or_else(|p| p.into_inner());
        if faults.last_generation != Some(generation) {
            faults.last_generation = Some(generation);
            faults.strikes += 1;
            if faults.strikes >= 2 {
                faults.until = Some(faults.now() + super::QUARANTINE_COOLDOWN);
            }
        }
    }

    fn cooldown_remaining(&self) -> Option<u64> {
        self.faults
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remaining()
    }

    pub fn begin_retirement(&self) {
        self.retired.store(true, Ordering::Release);
    }

    /// Permanently close this channel and confirm the process has exited.
    pub async fn shutdown(&self) -> Result<(), AneResidencyError> {
        self.begin_retirement();
        self.faulted.store(true, Ordering::Relaxed);
        self.stop_exchanges.notify_waiters();
        let mut guard = self.stream.lock().await;
        if self.exit_unconfirmed.load(Ordering::Relaxed) {
            return Err(AneResidencyError::Channel(
                "owner exit remains unconfirmed".into(),
            ));
        }
        if let Some(old) = guard.take() {
            self.exit_unconfirmed.store(true, Ordering::Relaxed);
            drop(old.stream);
            tokio::time::timeout(self.owner_exit_timeout, old.confirm_exit)
                .await
                .map_err(|_| {
                    AneResidencyError::Channel("owner exit confirmation deadline exceeded".into())
                })??;
            self.exit_unconfirmed.store(false, Ordering::Relaxed);
        }
        Ok(())
    }

    pub fn request_count(&self) -> u64 {
        self.request_counter.load(Ordering::Relaxed)
    }

    pub fn next_req_id(&self, prefix: &str) -> String {
        format!(
            "{prefix}-{}",
            self.request_counter.fetch_add(1, Ordering::Relaxed)
        )
    }

    fn packing_available(&self) -> bool {
        let available = self.packed_enabled.load(Ordering::Acquire);
        if !available && !self.packed_reason_logged.swap(true, Ordering::AcqRel) {
            tracing::info!(target: "worker", worker_id = %self.worker_id, "tight packing disabled: worker has no compatible HELLO capability or refused packed execution");
        }
        available
    }

    fn disable_packing(&self, reason: &str) {
        if self.packed_enabled.swap(false, Ordering::AcqRel) {
            self.packed_reason_logged.store(true, Ordering::Release);
            tracing::warn!(target: "worker", worker_id = %self.worker_id, reason, "tight packing disabled; standalone serving remains available");
        }
    }

    /// Sends one request (and its raw frame) and reads the response (and
    /// its raw frame). A transport failure marks the connection unusable; the
    /// worker is unusable until [`AneShapeWorker::restart`].
    pub async fn exchange(
        &self,
        request: &WorkerRequest,
        raw: Option<&[u8]>,
    ) -> Result<(WorkerResponse, Option<Vec<u8>>), AneResidencyError> {
        self.exchange_in_generation(request, raw, self.generation())
            .await
    }

    async fn exchange_in_generation(
        &self,
        request: &WorkerRequest,
        raw: Option<&[u8]>,
        generation: u64,
    ) -> Result<(WorkerResponse, Option<Vec<u8>>), AneResidencyError> {
        // Waiting for a stream already used by another request is not
        // worker inactivity. The background shape-admission task owns the
        // exchange through its reply even if the waiting caller cancels.
        let mut guard = cancellable_wait(self.stream.lock()).await?;
        #[cfg(test)]
        admission_trace::rpc_event("stream_grant", request);
        self.exchange_locked(&mut guard, request, raw, generation, None)
            .await
    }

    /// Answers a caller whose deadline expired while its serving task was
    /// still waiting: the cause is that task's current wait, unless the
    /// task already classified its own expiry.
    async fn expired_wait(
        &self,
        waits: &RequestWaits,
        deadline: tokio::time::Instant,
    ) -> AneResidencyError {
        let scheduled = match *waits.lock() {
            WaitPhase::Scheduled { id, .. } => Some(id),
            _ => None,
        };
        if let Some(id) = scheduled {
            // The request waits on the compile scheduler: it decides the
            // answer, once, with its current prediction, and keeps the
            // compile queued for exactly the delay it gives.
            let answer = match waits.link() {
                Some((inner, _)) => {
                    let (reply, answer) = tokio::sync::oneshot::channel();
                    match inner.send(scheduler::Msg::Expired { id, reply }) {
                        Ok(()) => answer
                            .await
                            .map(scheduler::AnswerKind::into_error)
                            .unwrap_or(AneResidencyError::SchedulerStopped),
                        Err(error) => error,
                    }
                }
                None => AneResidencyError::DeadlineExceeded,
            };
            let cause = match &answer {
                AneResidencyError::ShapeCompiling { shape, .. } => Some(*shape),
                _ => None,
            };
            let mut phase = waits.lock();
            if !matches!(*phase, WaitPhase::Expired(_)) {
                *phase = WaitPhase::Expired(cause);
            }
            return answer;
        }
        let mut phase = waits.lock();
        let cause = match *phase {
            WaitPhase::Expired(first) => first,
            WaitPhase::Compile(shape) => Some(shape),
            WaitPhase::Scheduled { shape, .. } => Some(shape),
            WaitPhase::Stream(start) => self.compile_during(start, deadline),
            WaitPhase::Other => None,
        };
        *phase = WaitPhase::Expired(cause);
        drop(phase);
        match cause {
            Some(shape) => shape_compiling(shape, waits.running_compile_ready()),
            None => AneResidencyError::DeadlineExceeded,
        }
    }

    /// Lets a test hold an expired wait between its deadline expiring and
    /// the expiry being classified, separately for the caller and for the
    /// serving task's own waits.
    #[cfg(test)]
    async fn pass_classify_gate(&self, site: GateSite) {
        let gate = self.classify_gate.lock().unwrap().clone();
        if let Some(gate) = gate {
            gate.pass(site).await;
        }
    }

    fn stream_holder(&self) -> MutexGuard<'_, StreamHolder> {
        self.holder
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The shape being compiled while an admission exchange holds the stream.
    pub fn compiling_shape(&self) -> Option<usize> {
        self.stream_holder().compiling
    }

    /// The shape of an admit that held this stream at some moment of a
    /// stream wait `[start, deadline]` (see `StreamHolder::compile_during`).
    fn compile_during(
        &self,
        start: tokio::time::Instant,
        deadline: tokio::time::Instant,
    ) -> Option<usize> {
        self.stream_holder().compile_during(start, deadline)
    }

    /// One bulk inference exchange. Waiting for the stream (which an admission
    /// may hold for a whole compile) is bounded only by the request
    /// deadline: giving up before anything is written leaves the
    /// connection healthy, so it must not count as a transport fault. The
    /// execution permit is taken after the stream lock, so a request
    /// waiting behind a compile holds no permit. `io_timeout` bounds the
    /// write and read only.
    pub async fn exchange_inference<P>(
        &self,
        request: &WorkerRequest,
        raw: Option<&[u8]>,
        deadline: Option<tokio::time::Instant>,
        io_timeout: std::time::Duration,
        permit: P,
    ) -> Result<(WorkerResponse, Option<Vec<u8>>), AneResidencyError>
    where
        P: Future<Output = Result<ExchangePermit, AneResidencyError>>,
    {
        self.exchange_inference_checked(
            request,
            raw,
            QueueClass::Bulk,
            deadline,
            io_timeout,
            None,
            permit,
        )
        .await
        .map(|(response, raw, _)| (response, raw))
    }

    /// [`Self::exchange_inference`] for a request of either class, also
    /// returning a serving reply's decoded values, already checked to be
    /// finite, so the caller does not decode and scan the frame a second time.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    async fn exchange_inference_checked<P>(
        &self,
        request: &WorkerRequest,
        raw: Option<&[u8]>,
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        io_timeout: std::time::Duration,
        expected_dims: Option<usize>,
        permit: P,
    ) -> Result<(WorkerResponse, Option<Vec<u8>>, Option<Vec<f32>>), AneResidencyError>
    where
        P: Future<Output = Result<ExchangePermit, AneResidencyError>>,
    {
        let generation = self.generation();
        let expired = |deadline: Option<tokio::time::Instant>| {
            deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
        };
        let stream_wait = tokio::time::Instant::now();
        enter_wait(WaitPhase::Stream(stream_wait));
        let stream = cancellable_wait(self.stream_turnstile.wait(class, self.stream.lock()));
        let mut guard = match deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline, stream).await {
                Ok(guard) => guard?,
                Err(_) => {
                    #[cfg(test)]
                    self.pass_classify_gate(GateSite::Inner).await;
                    return Err(deadline_expired(self.compile_during(stream_wait, deadline)));
                }
            },
            None => stream.await?,
        };
        // A timer can expire in the same poll that grants the lock. Nothing
        // may be written after the deadline, and the admits that held the
        // stream during this wait decide whether it was blocked on a compile.
        if let Some(deadline) = deadline.filter(|_| expired(deadline)) {
            drop(guard);
            #[cfg(test)]
            self.pass_classify_gate(GateSite::Inner).await;
            return Err(deadline_expired(self.compile_during(stream_wait, deadline)));
        }
        enter_wait(WaitPhase::Other);
        let _permit = match deadline {
            Some(deadline) => {
                match tokio::time::timeout_at(deadline, cancellable_wait(permit)).await {
                    Ok(permit) => permit??,
                    Err(_) => {
                        drop(guard);
                        #[cfg(test)]
                        self.pass_classify_gate(GateSite::Inner).await;
                        return Err(deadline_expired(None));
                    }
                }
            }
            None => cancellable_wait(permit).await??,
        };
        if expired(deadline) {
            return Err(deadline_expired(None));
        }
        let result = self
            .exchange_locked(&mut guard, request, raw, generation, Some(io_timeout))
            .await;
        let result = result.and_then(|(response, raw)| {
            let serving = match &response {
                WorkerResponse::Vectors { dims, .. } => {
                    if expected_dims.is_some_and(|expected| expected != *dims) {
                        return Err(AneResidencyError::Channel(
                            "inference output dimensions do not match the model".into(),
                        ));
                    }
                    true
                }
                WorkerResponse::Scores { .. } => true,
                _ => false,
            };
            let mut decoded = None;
            if serving {
                let values = synapse_core::decode_f32_frame(raw.as_deref().ok_or_else(|| {
                    AneResidencyError::Channel("missing inference raw frame".into())
                })?)
                .map_err(|error| AneResidencyError::Channel(error.to_string()))?;
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(AneResidencyError::Channel(
                        "nonfinite inference output".into(),
                    ));
                }
                // Validation remains inside the stream lock: a later request
                // or recovery cannot turn this generation's rejected result
                // into a healthy completion and erase its preceding fault.
                if self.generation() == generation && !self.faulted.load(Ordering::Acquire) {
                    let mut faults = self.faults.lock().unwrap_or_else(|p| p.into_inner());
                    faults.strikes = 0;
                    faults.last_generation = None;
                    faults.until = None;
                }
                decoded = Some(values);
            }
            Ok((response, raw, decoded))
        });
        if matches!(&result, Err(AneResidencyError::Channel(_)))
            && self.generation() == generation
            && !self.faulted.swap(true, Ordering::AcqRel)
        {
            self.charge_fault(generation);
        }
        result
    }

    async fn exchange_locked(
        &self,
        guard: &mut Option<AneWorkerSession<S>>,
        request: &WorkerRequest,
        raw: Option<&[u8]>,
        generation: u64,
        idle_override: Option<std::time::Duration>,
    ) -> Result<(WorkerResponse, Option<Vec<u8>>), AneResidencyError> {
        self.exchange_locked_collect(guard, request, raw, generation, idle_override, None)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn exchange_locked_collect(
        &self,
        guard: &mut Option<AneWorkerSession<S>>,
        request: &WorkerRequest,
        raw: Option<&[u8]>,
        generation: u64,
        idle_override: Option<std::time::Duration>,
        collection: Option<&mut super::liveness::TranscribeFrames>,
    ) -> Result<(WorkerResponse, Option<Vec<u8>>), AneResidencyError> {
        if let Some(retry_after_ms) = self.cooldown_remaining() {
            return Err(AneResidencyError::Quarantined { retry_after_ms });
        }
        let _holder = HolderMark::hold(
            &self.holder,
            match request {
                WorkerRequest::AneAdmitShape { shape, .. } => Some(*shape),
                WorkerRequest::AneAdmitPacked { .. } => Some(synapse_core::PACKED_WIDTH),
                _ => None,
            },
        );
        if self.generation() != generation {
            return Err(AneResidencyError::Channel("stale worker generation".into()));
        }
        let stopped = self.stop_exchanges.notified();
        tokio::pin!(stopped);
        stopped.as_mut().enable();
        if self.faulted.load(Ordering::Relaxed) {
            return Err(AneResidencyError::Channel(
                "worker connection requires confirmed-exit restart".into(),
            ));
        }
        let session = guard.as_mut().ok_or_else(|| {
            AneResidencyError::Channel(format!("worker {} is not connected", self.worker_id))
        })?;
        if matches!(
            request,
            WorkerRequest::AneAdmitPacked { .. }
                | WorkerRequest::AneEvictPacked { .. }
                | WorkerRequest::EmbedPacked { .. }
        ) && session.packed.as_ref() != Some(&synapse_core::PackedCapability::tight256())
        {
            return Err(AneResidencyError::WorkerErr {
                code: "unsupported_request".into(),
                msg: "HELLO lacks packed capability".into(),
            });
        }
        let max_frame = session.max_frame.unwrap_or(self.max_frame);
        super::liveness::preflight(request, raw, max_frame).map_err(|error| match error {
            super::WorkerHostError::WorkerErr { code, msg } => {
                AneResidencyError::WorkerErr { code, msg }
            }
            other => AneResidencyError::Channel(other.to_string()),
        })?;
        let stream = &mut session.stream;
        ensure_request_live()?;
        let mut exchange_guard = ExchangeFaultGuard {
            faulted: &self.faulted,
            completed: false,
        };
        if matches!(
            request,
            WorkerRequest::AneAdmitShape { .. } | WorkerRequest::AneAdmitPacked { .. }
        ) {
            scheduler::mark_compile_dispatched();
        }
        #[cfg(test)]
        let compile_clock = matches!(request, WorkerRequest::AneAdmitShape { .. })
            .then(|| CompileRpcClock(std::time::Instant::now()));
        #[cfg(test)]
        let rpc_clock = admission_trace::Rpc::start(request);
        let result = tokio::select! {
            _=stopped=>Err(AneResidencyError::Channel("worker recovery interrupted an active exchange".into())),
            result=async {
                let test_idle = idle_override.or_else(|| matches!(request,
                    WorkerRequest::AneAdmitShape { .. } | WorkerRequest::AneAdmitPacked { .. }
                    | WorkerRequest::AneEvictShape { .. } | WorkerRequest::AneEvictPacked { .. })
                    .then_some(self.shape_rpc_timeout));
                super::liveness::exchange_collect(stream, request, raw, max_frame, false, test_idle.map(|window| (window, window)), collection).await
                    .map_err(|error| AneResidencyError::Channel(error.to_string()))
            }=>result
        };
        #[cfg(test)]
        drop(compile_clock);
        #[cfg(test)]
        drop(rpc_clock);
        match result {
            Ok((response, raw)) => {
                transcribe::validate_loaded_request(request, &response, max_frame)?;
                exchange_guard.completed = true;
                if matches!(
                    request,
                    WorkerRequest::AneAdmitPacked { .. } | WorkerRequest::EmbedPacked { .. }
                ) && matches!(&response, WorkerResponse::Err { code, .. } if code == "unsupported_request")
                {
                    self.disable_packing("worker answered unsupported_request");
                }
                let mut models = self.loaded_models.lock().unwrap_or_else(|p| p.into_inner());
                match (request, &response) {
                    (
                        WorkerRequest::Load { req_id, .. },
                        WorkerResponse::Loaded {
                            req_id: got,
                            model_ref,
                            ..
                        },
                    ) if req_id == got => {
                        models.insert(model_ref.clone(), request.clone());
                    }
                    (
                        WorkerRequest::Unload { req_id, model_ref },
                        WorkerResponse::Unloaded { req_id: got },
                    ) if req_id == got => {
                        models.remove(model_ref);
                    }
                    _ => {}
                }
                Ok((response, raw))
            }
            Err(error) => {
                if self.generation() == generation && !self.faulted.swap(true, Ordering::AcqRel) {
                    self.charge_fault(generation);
                }
                Err(error)
            }
        }
    }
}

impl<S> AneShapeWorker for AneWorkerChannel<S>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    fn worker_id(&self) -> &str {
        &self.worker_id
    }
    fn stream_idle(&self) -> bool {
        self.stream.try_lock().is_ok()
    }
    #[cfg(test)]
    fn classify_gate(&self) -> Option<Arc<ClassifyGate>> {
        self.classify_gate.lock().unwrap().clone()
    }
    fn compile_cost_seed(
        &self,
        model_ref: &str,
        shape: usize,
        layers: usize,
    ) -> std::time::Duration {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(seed) = *self.test_compile_seed.lock().unwrap() {
            return seed;
        }
        pinned_compile_cost_seed(model_ref, shape, layers)
    }
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
    fn exit_unconfirmed(&self) -> bool {
        self.exit_unconfirmed.load(Ordering::Acquire)
    }

    fn admit_shape<'a>(
        &'a self,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>> {
        self.admit_shape_at_generation(self.generation(), model_ref, shape)
    }
    fn admit_shape_at_generation<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>> {
        Box::pin(async move {
            let req_id = self.next_req_id("admit");
            let request = WorkerRequest::AneAdmitShape {
                req_id: req_id.clone(),
                model_ref: model_ref.to_string(),
                shape,
            };
            match self
                .exchange_in_generation(&request, None, generation)
                .await?
            {
                (
                    WorkerResponse::Admitted {
                        req_id: got,
                        inventory,
                        cache_hit_layers,
                        compiled_layers,
                    },
                    _,
                ) if got == req_id => {
                    if let (Some(cache_hit_layers), Some(compiled_layers)) =
                        (cache_hit_layers, compiled_layers)
                    {
                        scheduler::report_admission_origins(AdmissionOrigins {
                            cache_hit_layers,
                            compiled_layers,
                        });
                    }
                    Ok(inventory)
                }
                (WorkerResponse::Err { code, msg, .. }, _) => {
                    Err(AneResidencyError::WorkerErr { code, msg })
                }
                (other, _) => Err(AneResidencyError::Channel(format!(
                    "ANE_ADMIT_SHAPE returned unexpected response {other:?}"
                ))),
            }
        })
    }

    fn admit_program<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
        program: AneProgram,
    ) -> BoxFuture<'a, Result<AnePlacementInventory, AneResidencyError>> {
        if program == AneProgram::Single {
            return self.admit_shape_at_generation(generation, model_ref, shape);
        }
        Box::pin(async move {
            if !self.packing_available() {
                return Err(AneResidencyError::WorkerErr {
                    code: "unsupported_request".into(),
                    msg: "packed capability unavailable".into(),
                });
            }
            let AneProgram::Packed { program_revision } = program else {
                unreachable!()
            };
            let req_id = self.next_req_id("admit-packed");
            match self
                .exchange_in_generation(
                    &WorkerRequest::AneAdmitPacked {
                        req_id: req_id.clone(),
                        model_ref: model_ref.into(),
                        program_revision,
                    },
                    None,
                    generation,
                )
                .await?
            {
                (
                    WorkerResponse::Admitted {
                        req_id: got,
                        inventory,
                        ..
                    },
                    _,
                ) if got == req_id => Ok(inventory),
                (WorkerResponse::Err { code, msg, .. }, _) => {
                    Err(AneResidencyError::WorkerErr { code, msg })
                }
                (other, _) => Err(AneResidencyError::Channel(format!(
                    "unexpected packed admission: {other:?}"
                ))),
            }
        })
    }

    fn evict_program<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
        program: AneProgram,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        if program == AneProgram::Single {
            return self.evict_shape_at_generation(generation, model_ref, shape);
        }
        Box::pin(async move {
            let AneProgram::Packed { program_revision } = program else {
                unreachable!()
            };
            let req_id = self.next_req_id("evict-packed");
            match self
                .exchange_in_generation(
                    &WorkerRequest::AneEvictPacked {
                        req_id: req_id.clone(),
                        model_ref: model_ref.into(),
                        program_revision,
                    },
                    None,
                    generation,
                )
                .await?
            {
                (WorkerResponse::Evicted { req_id: got }, _) if got == req_id => Ok(()),
                (WorkerResponse::Err { code, msg, .. }, _) => {
                    Err(AneResidencyError::WorkerErr { code, msg })
                }
                (other, _) => Err(AneResidencyError::Channel(format!(
                    "unexpected packed eviction: {other:?}"
                ))),
            }
        })
    }

    fn evict_shape<'a>(
        &'a self,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        self.evict_shape_at_generation(self.generation(), model_ref, shape)
    }

    fn evict_shape_at_generation<'a>(
        &'a self,
        generation: u64,
        model_ref: &'a str,
        shape: usize,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        Box::pin(async move {
            let req_id = self.next_req_id("evict");
            let request = WorkerRequest::AneEvictShape {
                req_id: req_id.clone(),
                model_ref: model_ref.to_string(),
                shape,
            };
            match self
                .exchange_in_generation(&request, None, generation)
                .await?
            {
                (WorkerResponse::Evicted { req_id: got }, _) if got == req_id => Ok(()),
                (WorkerResponse::Err { code, msg, .. }, _) => {
                    Err(AneResidencyError::WorkerErr { code, msg })
                }
                (other, _) => Err(AneResidencyError::Channel(format!(
                    "ANE_EVICT_SHAPE returned unexpected response {other:?}"
                ))),
            }
        })
    }

    fn restart(&self) -> BoxFuture<'_, Result<(), AneResidencyError>> {
        let (exited, _) = tokio::sync::oneshot::channel();
        self.restart_with_exit_signal(exited)
    }

    fn process_id(&self) -> Option<u32> {
        *self
            .pid
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn restart_with_exit_signal<'a>(
        &'a self,
        exited: tokio::sync::oneshot::Sender<()>,
    ) -> BoxFuture<'a, Result<(), AneResidencyError>> {
        Box::pin(async move {
            // Stop active I/O before taking the stream lock. A lease or a
            // nonresponsive request cannot prevent escalation after drain timeout.
            self.faulted.store(true, Ordering::Relaxed);
            self.stop_exchanges.notify_waiters();
            let mut guard = self.stream.lock().await;
            if self.retired.load(Ordering::Acquire) {
                return Err(AneResidencyError::Channel("worker is retired".into()));
            }
            if self.exit_unconfirmed.load(Ordering::Relaxed) {
                return Err(AneResidencyError::Channel(
                    "old owner exit remains unconfirmed".into(),
                ));
            }
            self.generation.fetch_add(1, Ordering::AcqRel);
            if let Some(old) = guard.take() {
                self.exit_unconfirmed.store(true, Ordering::Relaxed);
                drop(old.stream);
                tokio::time::timeout(self.owner_exit_timeout, old.confirm_exit)
                    .await
                    .map_err(|_| {
                        AneResidencyError::Channel(
                            "owner exit confirmation deadline exceeded; ownership remains closed"
                                .into(),
                        )
                    })??;
                self.exit_unconfirmed.store(false, Ordering::Relaxed);
            }
            if self.retired.load(Ordering::Acquire) {
                return Err(AneResidencyError::Channel(
                    "worker retired during owner exit confirmation".into(),
                ));
            }
            // The old process is gone: what it held can be released before
            // the replacement starts.
            let _ = exited.send(());
            if self.cooldown_remaining().is_some() {
                // The old process has exited, so the supervisor may release
                // its executable reservations. During the fault cool-down,
                // stop here instead of spawning and recompiling a replacement.
                return Ok(());
            }
            let mut fresh = tokio::time::timeout(self.shape_rpc_timeout, (self.connect)())
                .await
                .map_err(|_| {
                    AneResidencyError::Channel("replacement connection deadline exceeded".into())
                })??;
            let models = self
                .loaded_models
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            let reload = async {
                let max_frame = fresh.max_frame.unwrap_or(self.max_frame);
                for (model_ref, mut request) in models {
                    let req_id = self.next_req_id("reload");
                    if let WorkerRequest::Load { req_id: id, .. } = &mut request {
                        *id = req_id.clone();
                    }
                    let (response, _) = super::liveness::exchange(
                        &mut fresh.stream,
                        &request,
                        None,
                        max_frame,
                        false,
                        None,
                    )
                    .await
                    .map_err(|error| AneResidencyError::Channel(error.to_string()))?;
                    match &response {
                        WorkerResponse::Loaded {
                            req_id: got,
                            model_ref: got_ref,
                            ..
                        } if got == &req_id && got_ref == &model_ref => {
                            transcribe::validate_loaded_request(&request, &response, max_frame)?;
                        }
                        other => {
                            return Err(AneResidencyError::Channel(format!(
                                "model reload returned {other:?}"
                            )))
                        }
                    }
                }
                Ok::<_, AneResidencyError>(())
            }
            .await;
            if let Err(error) = reload {
                if matches!(
                    error,
                    AneResidencyError::Channel(_) | AneResidencyError::Io(_)
                ) {
                    self.charge_fault(self.generation());
                }
                self.exit_unconfirmed.store(true, Ordering::Relaxed);
                drop(fresh.stream);
                tokio::time::timeout(self.owner_exit_timeout, fresh.confirm_exit)
                    .await
                    .map_err(|_| {
                        AneResidencyError::Channel("replacement owner exit unconfirmed".into())
                    })??;
                self.exit_unconfirmed.store(false, Ordering::Relaxed);
                return Err(error);
            }
            self.packed_enabled.store(
                fresh.packed.as_ref() == Some(&synapse_core::PackedCapability::tight256()),
                Ordering::Release,
            );
            self.packed_reason_logged.store(false, Ordering::Release);
            *self
                .pid
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = fresh.pid;
            *guard = Some(fresh);
            self.faulted.store(false, Ordering::Relaxed);
            Ok(())
        })
    }
}

/// A `Stdio` for a direct-ANE worker's stdin that duplicates the locked
/// descriptor. The duplicate shares the lock, so the lock is released only
/// when every copy of the open file description has been closed, including
/// worker stdin and unrelated forked children's copies before exec.
pub fn inheritable_lock_stdio(lock: &std::fs::File) -> io::Result<Stdio> {
    Ok(Stdio::from(lock.try_clone()?))
}

/// The advisory lock (`flock`) that allows one module process at a time to
/// run direct-ANE workers.
#[cfg(unix)]
#[derive(Debug)]
pub struct AneDirectLaneLock {
    file: Arc<std::fs::File>,
    path: PathBuf,
}

/// Unit tests may inspect the production path to check this guard, but must
/// never open it: another process may be using the machine's Neural Engine.
#[cfg(all(unix, any(test, feature = "test-support")))]
pub fn assert_test_ane_lock_path(path: &Path) {
    fn resolved(path: &Path) -> PathBuf {
        path.parent()
            .and_then(|parent| parent.canonicalize().ok())
            .zip(path.file_name())
            .map(|(parent, name)| parent.join(name))
            .unwrap_or_else(|| path.to_path_buf())
    }
    if let Some(production) = AneDirectLaneLock::default_path() {
        assert_ne!(
            resolved(path),
            resolved(&production),
            "module tests must not open the production ANE lane lock"
        );
    }
}

#[cfg(unix)]
impl AneDirectLaneLock {
    /// `~/Library/Caches/ck-synapse/ane-direct.lock`.
    pub fn default_path() -> Option<PathBuf> {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(ANE_DIRECT_LOCK_HOME_PATH))
    }

    /// Takes the lock without waiting. Fails with `ane_lane_busy` while an
    /// open file description holds the lock, including copies inherited by
    /// direct-ANE workers or unrelated children between fork and exec.
    // `File::try_lock` is a `flock` and avoids the unsafe code a direct call would need.
    pub fn acquire(path: &Path) -> Result<Self, AneResidencyError> {
        #[cfg(test)]
        assert_test_ane_lock_path(path);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        match file.try_lock() {
            Ok(()) => Ok(Self {
                file: Arc::new(file),
                path: path.to_path_buf(),
            }),
            Err(std::fs::TryLockError::WouldBlock) => Err(AneResidencyError::LaneBusy {
                path: path.to_path_buf(),
            }),
            Err(std::fs::TryLockError::Error(error)) => Err(error.into()),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The locked file, for [`super::WorkerHostConfig::inherited_lane_lock`].
    pub fn inheritable(&self) -> Arc<std::fs::File> {
        self.file.clone()
    }
}

/// Spawns and connects a direct-ANE worker process for a worker channel.
/// The connector lives as long as its channel, and the channel lives in
/// the supervisor's slots, so it holds the supervisor only weakly: a
/// strong reference made a cycle that kept the supervisor, its lane lock
/// and its scheduler thread alive after the last engine was dropped.
#[cfg(unix)]
fn direct_worker_connector(
    config: super::WorkerHostConfig,
    supervisor: &AneResidencySupervisor,
) -> AneWorkerConnector<tokio::net::UnixStream> {
    let supervisor = Arc::downgrade(&supervisor.inner);
    Box::new(move || {
        let mut config = config.clone();
        let inherited = match supervisor.upgrade() {
            Some(inner) => AneResidencySupervisor { inner }.inherited_lane_lock(),
            None => Err(AneResidencyError::SchedulerStopped),
        };
        Box::pin(async move {
            config.inherited_lane_lock = inherited?;
            let mut host = super::WorkerHost::new(config);
            host.ping()
                .await
                .map_err(|error| AneResidencyError::Channel(error.to_string()))?;
            let super::WorkerConnection {
                stream,
                mut child,
                packed,
                max_frame,
                ..
            } = host.connection.take().ok_or_else(|| {
                AneResidencyError::Channel("spawned worker has no connection".into())
            })?;
            Ok(AneWorkerSession {
                pid: child.id(),
                packed,
                max_frame: Some(max_frame),
                stream,
                confirm_exit: Box::pin(async move {
                    match tokio::time::timeout(std::time::Duration::from_secs(2), child.wait())
                        .await
                    {
                        Ok(status) => {
                            status.map_err(AneResidencyError::Io)?;
                        }
                        Err(_) => {
                            child.start_kill().map_err(AneResidencyError::Io)?;
                            child.wait().await.map_err(AneResidencyError::Io)?;
                        }
                    }
                    Ok(())
                }),
            })
        })
    })
}

/// The production owner of one direct-ANE worker and its I/O runtime.
#[cfg(unix)]
pub struct DirectAneEngine {
    pub serving: Arc<AneServing<tokio::net::UnixStream>>,
    runtime: Option<Arc<tokio::runtime::Runtime>>,
}

#[cfg(unix)]
impl DirectAneEngine {
    pub fn load(
        mut config: super::WorkerHostConfig,
        supervisor: AneResidencySupervisor,
        artifact: &synapse_core::ValidatedArtifact,
        runtime_config: &synapse_core::RuntimeConfig,
    ) -> Result<Self, AneResidencyError> {
        let artifact_path = runtime_config
            .values
            .get("artifact_path")
            .cloned()
            .ok_or_else(|| AneResidencyError::Channel("missing artifact path".into()))?;
        config.worker_id = format!("{}-{}", config.worker_id, super::nonce_hex16());
        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .on_thread_start(synapse_core::thread_guard::protect_current_thread_or_abort)
                .build()
                .map_err(AneResidencyError::Io)?,
        );
        let id = config.worker_id.clone();
        let max_frame = config.max_frame;
        let pooling = config.pooling;
        let normalize = config.normalize;
        let timeout = config.request_timeout;
        let connector = direct_worker_connector(config, &supervisor);
        let channel =
            Arc::new(runtime.block_on(AneWorkerChannel::connect(id, max_frame, connector))?);
        let request = WorkerRequest::Load {
            req_id: channel.next_req_id("load"),
            artifact_path,
            artifact_digest: artifact.digest.clone(),
            format: artifact.format.clone(),
            runtime_config: runtime_config.values.clone(),
        };
        let loaded = runtime.block_on(channel.load_serving(
            &supervisor,
            &request,
            pooling,
            normalize,
            timeout,
        ));
        match loaded {
            Ok(serving) => Ok(Self {
                serving: Arc::new(serving),
                runtime: Some(runtime),
            }),
            Err(error) => {
                runtime.block_on(channel.shutdown())?;
                Err(error)
            }
        }
    }

    pub async fn infer(
        &self,
        sequences: Vec<Vec<u32>>,
        rerank: bool,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        self.infer_guarded(sequences, rerank, deadline, ()).await
    }

    pub async fn infer_guarded<G: Send + 'static>(
        &self,
        sequences: Vec<Vec<u32>>,
        rerank: bool,
        deadline: Option<tokio::time::Instant>,
        guards: G,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        self.infer_permitted(sequences, rerank, QueueClass::Bulk, deadline, guards, None)
            .await
    }

    /// Like `infer_guarded`, but each inference exchange first takes a
    /// permit from `permits`, after the worker stream is held.
    pub async fn infer_permitted<G: Send + 'static>(
        &self,
        sequences: Vec<Vec<u32>>,
        rerank: bool,
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        guards: G,
        permits: Option<PermitSource>,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        let serving = self.serving.clone();
        let task = self
            .runtime
            .as_ref()
            .expect("live ANE runtime")
            .spawn(async move {
                serving
                    .infer_permitted(sequences, rerank, class, deadline, guards, permits)
                    .await
            });
        // The request's abandonment guard lives in that task. Abort it when
        // this caller goes away, so queued work that has not reached the
        // wire is withdrawn; dispatched work drains in its own task.
        let _abort_on_drop = AbortOnDrop(task.abort_handle());
        task.await
            .map_err(|error| AneResidencyError::Channel(error.to_string()))?
    }

    pub fn unload(&self) -> Result<(), AneResidencyError> {
        self.runtime
            .as_ref()
            .expect("live ANE runtime")
            .block_on(self.serving.retire())
    }

    /// Starts the background prewarm of this lane's common short shapes;
    /// see [`AneServing::prewarm`].
    pub fn prewarm(
        &self,
        lane: &str,
        notify: Option<PrewarmNotify>,
    ) -> Result<(), AneResidencyError> {
        self.serving.prewarm(lane, notify)
    }
}

#[cfg(unix)]
impl Drop for DirectAneEngine {
    fn drop(&mut self) {
        let Some(runtime) = self.runtime.take() else {
            return;
        };
        let serving = self.serving.clone();
        let (done, wait) = std::sync::mpsc::sync_channel(1);
        // Runtime teardown and child reaping cannot block a Tokio executor.
        std::thread::spawn(move || {
            synapse_core::thread_guard::protect_current_thread_or_abort();
            serving.channel.begin_retirement();
            if let Err(error) = runtime.block_on(serving.retire()) {
                tracing::error!(target: "worker", %error, "direct-ANE teardown could not confirm exit");
            }
            drop(serving);
            drop(runtime);
            let _ = done.send(());
        });
        let _ = wait.recv_timeout(std::time::Duration::from_secs(5));
    }
}

/// Metadata returned by LOAD, with the request policy supplied by the module.
pub struct AneServingMetadata {
    pub model_ref: String,
    pub buckets: Vec<usize>,
    pub dims: usize,
    pub pooling: synapse_core::WorkerPooling,
    pub normalize: bool,
    pub timeout: std::time::Duration,
}

/// A serving connection whose inference tasks own their leases through the
/// entire response read, even when their callers abandon the result.
pub struct AneServing<S> {
    pub channel: Arc<AneWorkerChannel<S>>,
    pub supervisor: AneResidencySupervisor,
    pub metadata: AneServingMetadata,
    active_requests: Arc<std::sync::atomic::AtomicUsize>,
    preparing_packed: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    recovery_gate: Mutex<Option<(Arc<Notify>, Arc<Notify>)>>,
}

struct RequestActivity(Arc<std::sync::atomic::AtomicUsize>);
impl Drop for RequestActivity {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct PreparationActivity<'a>(&'a std::sync::atomic::AtomicBool);
impl Drop for PreparationActivity<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn packed_subset(passes: &[Vec<usize>]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut indices = passes.iter().flatten().copied().collect::<Vec<_>>();
    indices.sort_unstable();
    let remapped = passes
        .iter()
        .map(|pass| {
            pass.iter()
                .map(|i| indices.binary_search(i).expect("planned row"))
                .collect()
        })
        .collect();
    (indices, remapped)
}

impl<S: AsyncRead + AsyncWrite + Unpin + Send + 'static> AneServing<S> {
    #[cfg(test)]
    async fn hold_before_recovery(&self) {
        let gate = self.recovery_gate.lock().unwrap().take();
        if let Some((fault_observed, continue_recovery)) = gate {
            fault_observed.notify_one();
            continue_recovery.notified().await;
        }
    }

    pub async fn retire(&self) -> Result<(), AneResidencyError> {
        self.channel.begin_retirement();
        let worker: Arc<dyn AneShapeWorker> = self.channel.clone();
        self.supervisor
            .retire(&worker, self.channel.shutdown())
            .await
    }

    /// Asks the supervisor to load [`ANE_PREWARM_SHAPES`] of this lane's
    /// ladder in the background, at the lowest priority. Call it once the
    /// lane is ready (its self-check passed), so the check never waits
    /// behind a prewarm admission.
    pub fn prewarm(
        &self,
        lane: &str,
        notify: Option<PrewarmNotify>,
    ) -> Result<(), AneResidencyError> {
        let shapes: Vec<usize> = ANE_PREWARM_SHAPES
            .into_iter()
            .filter(|shape| self.metadata.buckets.contains(shape))
            .collect();
        let worker: Arc<dyn AneShapeWorker> = self.channel.clone();
        self.supervisor
            .prewarm(&worker, &self.metadata.model_ref, lane, &shapes, notify)
    }

    pub async fn infer(
        self: &Arc<Self>,
        sequences: Vec<Vec<u32>>,
        rerank: bool,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        self.infer_guarded(sequences, rerank, None, ()).await
    }

    /// The detached task retains module scheduling guards until I/O and recovery finish.
    pub async fn infer_guarded<G: Send + 'static>(
        self: &Arc<Self>,
        sequences: Vec<Vec<u32>>,
        rerank: bool,
        deadline: Option<tokio::time::Instant>,
        guards: G,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        self.infer_permitted(sequences, rerank, QueueClass::Bulk, deadline, guards, None)
            .await
    }

    /// The detached task retains `guards` until I/O and recovery finish.
    /// Each inference exchange takes a permit from `permits` only once it
    /// holds the worker stream. A deadline that expires while the worker
    /// is compiling a shape is reported as `ShapeCompiling`.
    pub async fn infer_permitted<G: Send + 'static>(
        self: &Arc<Self>,
        sequences: Vec<Vec<u32>>,
        rerank: bool,
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        guards: G,
        permits: Option<PermitSource>,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        self.infer_mode(sequences, rerank, class, deadline, guards, permits, false)
            .await
    }

    /// Explicit packed-inference entry point. Only programs prepared by
    /// prepare_packed are eligible; requests never compile or run qualification.
    pub async fn infer_packed(
        self: &Arc<Self>,
        sequences: Vec<Vec<u32>>,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        self.infer_packed_permitted(sequences, QueueClass::Bulk, None, (), None)
            .await
    }

    pub async fn infer_packed_permitted<G: Send + 'static>(
        self: &Arc<Self>,
        sequences: Vec<Vec<u32>>,
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        guards: G,
        permits: Option<PermitSource>,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        self.infer_mode(sequences, false, class, deadline, guards, permits, true)
            .await
    }

    /// Compile the packed program and compare fixed fixtures with independent
    /// standalone output at each row's smallest fitting shape. False means
    /// contention prevented preparation or packing was disabled; standalone
    /// serving remains usable.
    pub async fn prepare_packed(self: &Arc<Self>) -> Result<bool, AneResidencyError> {
        let serving = self.clone();
        tokio::spawn(async move { serving.prepare_packed_inner().await })
            .await
            .map_err(|e| {
                AneResidencyError::Channel(format!("packed preparation task failed: {e}"))
            })?
    }

    async fn prepare_packed_inner(self: &Arc<Self>) -> Result<bool, AneResidencyError> {
        if !self
            .metadata
            .model_ref
            .starts_with("ane-direct:qwen3-embedding-0.6b.ane-direct-worker:")
        {
            return Ok(false);
        }
        if !self.channel.packing_available()
            || self.active_requests.load(Ordering::Acquire) != 0
            || self.preparing_packed.swap(true, Ordering::AcqRel)
        {
            return Ok(false);
        }
        let _preparing = PreparationActivity(&self.preparing_packed);
        let worker: Arc<dyn AneShapeWorker> = self.channel.clone();
        if self
            .supervisor
            .packed_resident(&worker, &self.metadata.model_ref)?
        {
            return Ok(true);
        }
        if !self.supervisor.preparation_possible(&worker) {
            return Ok(false);
        }
        let fixtures = synapse_core::packed_qualification_fixtures_v1();
        let mut references = Vec::new();
        for fixture in &fixtures {
            match self.infer(fixture.clone(), false).await {
                Ok(vectors) => references.push(vectors),
                Err(error) if error.code() == Some(ERR_ANE_RESOURCES_EXHAUSTED) => {
                    return Ok(false)
                }
                Err(error) => return Err(error),
            }
        }
        if self.active_requests.load(Ordering::Acquire) != 0 {
            return Ok(false);
        }
        let lease = match self
            .supervisor
            .prepare_packed_lease(&worker, &self.metadata.model_ref)
            .await
        {
            Ok(Some(lease)) => lease,
            Ok(None) => return Ok(false),
            Err(error) if error.code() == Some("unsupported_request") => {
                self.channel
                    .disable_packing("worker refused packed admission");
                return Ok(false);
            }
            Err(error) => return Err(error),
        };
        for (fixture, reference) in fixtures.iter().zip(&references) {
            let lengths = fixture.iter().map(Vec::len).collect::<Vec<_>>();
            let plan = synapse_core::plan_packed(&lengths)
                .map_err(|e| AneResidencyError::Channel(e.to_string()))?;
            let (indices, passes) = packed_subset(&plan.passes);
            let selected = indices.iter().map(|&i| fixture[i].clone()).collect();
            let fault_generation = worker.generation();
            let vectors = match self
                .exchange_sequences_mode(
                    selected,
                    false,
                    QueueClass::Bulk,
                    None,
                    None,
                    Some(passes),
                )
                .await
            {
                Ok(vectors) => vectors,
                Err(error) if error.code() == Some("unsupported_request") => {
                    self.channel
                        .disable_packing("worker refused packed qualification");
                    return Ok(false);
                }
                Err(error @ AneResidencyError::Channel(_)) => {
                    // Recovery waits for leases to drain. Release qualification's
                    // own lease before joining the generation-scoped recovery.
                    drop(lease);
                    #[cfg(test)]
                    self.hold_before_recovery().await;
                    let _ = self
                        .supervisor
                        .recover_at_generation(&worker, fault_generation)
                        .await;
                    return Err(error);
                }
                Err(error) => return Err(error),
            };
            for (&index, vector) in indices.iter().zip(&vectors) {
                if !vector
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(reference[index].iter().map(|v| v.to_bits()))
                {
                    self.channel.disable_packing(&format!(
                        "qualification-v1 mismatch at row {index}, length {}",
                        lengths[index]
                    ));
                    return Ok(false);
                }
            }
        }
        self.supervisor.qualify_packed(&lease);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    async fn infer_mode<G: Send + 'static>(
        self: &Arc<Self>,
        sequences: Vec<Vec<u32>>,
        rerank: bool,
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        guards: G,
        permits: Option<PermitSource>,
        packing: bool,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        if self.channel.retired.load(Ordering::Acquire) {
            return Err(AneResidencyError::Channel("worker is retired".into()));
        }
        // Validate the entire request before either admission or transport I/O.
        if let Some(sequence) = sequences.iter().find(|sequence| sequence.len() > 8192) {
            return Err(AneResidencyError::SequenceTooLong {
                n_tokens: sequence.len(),
                max: 8192,
            });
        }
        if sequences.iter().any(Vec::is_empty) {
            return Err(AneResidencyError::WorkerErr {
                code: "invalid_request".into(),
                msg: "empty token sequence".into(),
            });
        }
        let serving = self.clone();
        self.active_requests.fetch_add(1, Ordering::AcqRel);
        let activity = RequestActivity(self.active_requests.clone());
        let waits = Arc::new(RequestWaits::new());
        let _abandonment = RequestAbandonment(waits.clone());
        let task = tokio::spawn(REQUEST_WAITS.scope(waits.clone(), async move {
            let _guards = guards;
            let _activity = activity;
            let lengths: Vec<_> = sequences.iter().map(Vec::len).collect();
            let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
            if let Some(retry_after_ms) = serving.channel.cooldown_remaining() {
                return Err(AneResidencyError::Quarantined { retry_after_ms });
            }
            if serving.channel.faulted.load(Ordering::Acquire) {
                match serving.supervisor.recover(&worker).await {
                    Ok(()) => {}
                    Err(
                        error @ (AneResidencyError::WorkerClosed { .. }
                        | AneResidencyError::SchedulerStopped),
                    ) => return Err(error),
                    Err(_) => {
                        return Err(AneResidencyError::Channel(
                            "worker recovery could not confirm exit".into(),
                        ))
                    }
                }
            }
            let fault_generation = Arc::new(AtomicU64::new(worker.generation()));
            let result = if packing && !rerank {
                serving
                    .run_mixed(
                        &worker,
                        sequences,
                        class,
                        deadline,
                        permits,
                        &fault_generation,
                    )
                    .await
            } else {
                serving
                    .supervisor
                    .run_by_published_rung_until(
                        &worker,
                        &serving.metadata.model_ref,
                        &lengths,
                        &serving.metadata.buckets,
                        class,
                        deadline,
                        |_, indices| {
                            fault_generation.store(worker.generation(), Ordering::Release);
                            let serving = serving.clone();
                            let permits = permits.clone();
                            let selected: Vec<_> = indices
                                .iter()
                                .map(|&index| sequences[index].clone())
                                .collect();
                            async move {
                                serving
                                    .exchange_sequences(selected, rerank, class, deadline, permits)
                                    .await
                            }
                        },
                    )
                    .await
            };
            if matches!(&result, Err(AneResidencyError::Channel(_))) {
                #[cfg(test)]
                serving.hold_before_recovery().await;
                let _ = serving
                    .supervisor
                    .recover_at_generation(&worker, fault_generation.load(Ordering::Acquire))
                    .await;
            }
            result
        }));
        let joined = match deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline, task).await {
                Ok(joined) => joined,
                Err(_) => {
                    #[cfg(test)]
                    self.channel.pass_classify_gate(GateSite::Caller).await;
                    return Err(self.channel.expired_wait(&waits, deadline).await);
                }
            },
            None => task.await,
        };
        joined.map_err(|error| {
            AneResidencyError::Channel(format!("inference task failed: {error}"))
        })?
    }

    async fn exchange_sequences(
        &self,
        sequences: Vec<Vec<u32>>,
        rerank: bool,
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        permits: Option<PermitSource>,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        self.exchange_sequences_mode(sequences, rerank, class, deadline, permits, None)
            .await
    }

    async fn run_mixed(
        self: &Arc<Self>,
        worker: &Arc<dyn AneShapeWorker>,
        sequences: Vec<Vec<u32>>,
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        permits: Option<PermitSource>,
        fault_generation: &AtomicU64,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        let lengths = sequences.iter().map(Vec::len).collect::<Vec<_>>();
        ensure_request_live()?;
        let mut output = vec![Vec::new(); sequences.len()];
        let mut singles: Vec<_> = (0..sequences.len()).collect();
        if self.channel.packing_available()
            && self
                .supervisor
                .packed_resident(worker, &self.metadata.model_ref)?
        {
            let plan = synapse_core::plan_packed(&lengths)
                .map_err(|e| AneResidencyError::Channel(e.to_string()))?;
            // Recheck that the packed program is still resident when borrowing it.
            // If it was evicted after planning, run its planned rows individually
            // instead of compiling another packed program on the request path.
            if !plan.passes.is_empty() {
                #[cfg(test)]
                {
                    let gate = self
                        .supervisor
                        .inner
                        .lease_decision_gate
                        .lock()
                        .unwrap()
                        .take();
                    if let Some((planned, continue_lease)) = gate {
                        planned.notify_one();
                        continue_lease.notified().await;
                    }
                }
                ensure_request_live()?;
                if let Some(lease) =
                    self.supervisor
                        .try_packed_lease(worker, &self.metadata.model_ref, class)?
                {
                    fault_generation.store(worker.generation(), Ordering::Release);
                    let (indices, passes) = packed_subset(&plan.passes);
                    let selected = indices.iter().map(|&i| sequences[i].clone()).collect();
                    let result = self
                        .exchange_sequences_mode(
                            selected,
                            false,
                            class,
                            deadline,
                            permits.clone(),
                            Some(passes),
                        )
                        .await;
                    drop(lease);
                    match result {
                        Ok(vectors) => {
                            for (&index, vector) in indices.iter().zip(vectors) {
                                output[index] = vector;
                            }
                            singles = plan.singles;
                        }
                        Err(error) if error.code() == Some("unsupported_request") => {
                            self.channel
                                .disable_packing("worker refused packed execution");
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
        }
        if !singles.is_empty() {
            let selected_lengths = singles.iter().map(|&i| lengths[i]).collect::<Vec<_>>();
            let vectors = self
                .supervisor
                .run_by_published_rung_until(
                    worker,
                    &self.metadata.model_ref,
                    &selected_lengths,
                    &self.metadata.buckets,
                    class,
                    deadline,
                    |_, indices| {
                        fault_generation.store(worker.generation(), Ordering::Release);
                        let selected = indices
                            .iter()
                            .map(|&i| sequences[singles[i]].clone())
                            .collect();
                        let permits = permits.clone();
                        async move {
                            self.exchange_sequences(selected, false, class, deadline, permits)
                                .await
                        }
                    },
                )
                .await?;
            for (index, vector) in singles.into_iter().zip(vectors) {
                output[index] = vector;
            }
        }
        Ok(output)
    }

    async fn exchange_sequences_mode(
        &self,
        sequences: Vec<Vec<u32>>,
        rerank: bool,
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        permits: Option<PermitSource>,
        passes: Option<Vec<Vec<usize>>>,
    ) -> Result<Vec<Vec<f32>>, AneResidencyError> {
        if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
            return Err(lease_deadline_expired());
        }
        use synapse_core::{encode_i32_frame, WorkerSequence, WorkerTokenItem};
        let ids: Vec<i32> = sequences
            .iter()
            .flatten()
            .map(|&id| {
                i32::try_from(id).map_err(|_| AneResidencyError::WorkerErr {
                    code: "invalid_request".into(),
                    msg: "token ID exceeds i32".into(),
                })
            })
            .collect::<Result<_, _>>()?;
        let req_id = self
            .channel
            .next_req_id(if rerank { "rerank" } else { "embed" });
        let request = if let Some(passes) = passes {
            WorkerRequest::EmbedPacked {
                req_id: req_id.clone(),
                model_ref: self.metadata.model_ref.clone(),
                program_revision: synapse_core::PACKED_PROGRAM_REVISION,
                items: sequences
                    .iter()
                    .enumerate()
                    .map(|(i, s)| WorkerTokenItem {
                        id: i.to_string(),
                        n_tokens: s.len(),
                    })
                    .collect(),
                passes,
            }
        } else if rerank {
            WorkerRequest::RerankSequences {
                req_id: req_id.clone(),
                model_ref: self.metadata.model_ref.clone(),
                sequences: sequences
                    .iter()
                    .map(|s| WorkerSequence { n_tokens: s.len() })
                    .collect(),
            }
        } else {
            WorkerRequest::EmbedBatch {
                req_id: req_id.clone(),
                model_ref: self.metadata.model_ref.clone(),
                pooling: self.metadata.pooling,
                normalize: self.metadata.normalize,
                items: sequences
                    .iter()
                    .enumerate()
                    .map(|(index, s)| WorkerTokenItem {
                        id: index.to_string(),
                        n_tokens: s.len(),
                    })
                    .collect(),
            }
        };
        let raw = encode_i32_frame(&ids);
        let permit = async move {
            match permits {
                Some(permits) => permits(deadline).await,
                None => Ok(Box::new(()) as ExchangePermit),
            }
        };
        let (response, _, values) = self
            .channel
            .exchange_inference_checked(
                &request,
                Some(&raw),
                class,
                deadline,
                self.metadata.timeout,
                Some(if rerank { 1 } else { self.metadata.dims }),
                permit,
            )
            .await?;
        let dims = if rerank { 1 } else { self.metadata.dims };
        match response {
            WorkerResponse::Vectors {
                req_id: got,
                n,
                dims: got_dims,
            } if !rerank && got == req_id && n == sequences.len() && got_dims == dims => {}
            WorkerResponse::Scores { req_id: got } if rerank && got == req_id => {}
            WorkerResponse::Err {
                req_id: Some(got),
                code,
                msg,
                ..
            } if got == req_id => return Err(AneResidencyError::WorkerErr { code, msg }),
            other => {
                return Err(AneResidencyError::Channel(format!(
                    "unexpected inference response: {other:?}"
                )))
            }
        }
        // The checked exchange decoded the reply and found every value
        // finite; only the count is left to check.
        let values = values
            .ok_or_else(|| AneResidencyError::Channel("missing inference raw frame".into()))?;
        if values.len() != sequences.len().saturating_mul(dims) {
            return Err(AneResidencyError::Channel(
                "invalid inference output count or value".into(),
            ));
        }
        if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
            return Err(deadline_expired(None));
        }
        Ok(values.chunks_exact(dims).map(<[f32]>::to_vec).collect())
    }
}

#[cfg(all(unix, any(test, feature = "test-support")))]
pub use test_support::{
    module_mock_engine, module_mock_engine_admission, module_mock_engine_controlled,
    module_mock_engine_resident, ModuleMockControl,
};

#[cfg(any(test, all(unix, feature = "test-support")))]
mod test_support;

#[cfg(all(test, target_os = "macos"))]
mod hardware_tests;
#[cfg(test)]
#[path = "residency_tests.rs"]
mod tests;
