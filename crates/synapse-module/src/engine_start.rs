//! The engine's start after its settings are accepted: attempts, retries and
//! what callers and health hear meanwhile.
//!
//! The daemon records a refused settings change as bad settings and never
//! delivers it again, and a module that exits three times in ten minutes stays
//! down for up to an hour. So trouble that isn't in the settings (a full disk,
//! a locked store) neither refuses them nor ends the process: the engine stays
//! connected, says why it can't start, and tries the whole start again.

use super::*;
use crate::startup::resolve_storage_descriptor;
use cortexkit_causes::Cause;
use subc_client_rs::{
    config::{ConfigState, CONFIG_GATE_CAPABILITY},
    Causes, HealthReport, HealthStatus,
};
use tokio::sync::watch;

#[cfg(test)]
mod tests;

/// Pause between the end of a failed attempt and the next one.
const RETRY_EVERY: Duration = Duration::from_secs(30);
/// With the next attempt this close, a caller is better off asking again soon
/// than hearing about the last failure.
const NEARLY_DUE: Duration = Duration::from_secs(3);

const WARMING: &str = "module_warming";
const START_FAILED: &str = "start_failed";
pub(super) const RECORDINGS_FOLDER_REASON: &str = "its folder for recordings can't be used";

#[derive(Clone)]
enum Phase {
    /// The settings haven't arrived, or the first attempt is still running.
    Starting,
    Failed(Failure),
    Ready,
}

#[derive(Clone)]
struct Failure {
    /// The one plain sentence for people: health and refusals both show it.
    sentence: String,
    causes: Vec<Cause>,
    /// The technical error, for the log and for a daemon without settings.
    error: String,
    next: Next,
}

#[derive(Clone, Copy)]
enum Next {
    Running,
    At(tokio::time::Instant),
    /// Waiting can't cure this failure.
    Never,
}

/// How a bind or a request is refused while the engine isn't ready.
pub(super) struct Refusal {
    code: &'static str,
    message: String,
    detail: Option<Value>,
}

impl Refusal {
    pub(super) fn bind(self) -> BindDecision {
        match self.detail {
            Some(detail) => BindDecision::reject_with_detail(self.code, self.message, detail),
            None => BindDecision::reject(self.code, self.message),
        }
    }

    pub(super) fn request(self) -> HandlerOutcome {
        match self.detail {
            Some(detail) => HandlerOutcome::ErrorWithDetail {
                code: self.code.into(),
                message: self.message,
                detail,
            },
            None => channel_error(self.code, self.message),
        }
    }
}

pub(super) struct Startup {
    pub(super) ack: OnceLock<ModuleHelloAckBody>,
    /// The settings the start uses, set when it begins. `None` inside means a
    /// daemon without managed settings.
    pub(super) effective: OnceLock<Option<Value>>,
    phase: watch::Sender<Phase>,
    last_status: Mutex<Option<&'static str>>,
}

impl Default for Startup {
    fn default() -> Self {
        Self {
            ack: OnceLock::new(),
            effective: OnceLock::new(),
            phase: watch::Sender::new(Phase::Starting),
            last_status: Mutex::new(None),
        }
    }
}

impl Startup {
    pub(super) fn managed(&self) -> bool {
        self.ack.get().is_some_and(|ack| {
            ack.subc_capabilities
                .iter()
                .any(|capability| capability == CONFIG_GATE_CAPABILITY)
        })
    }

    pub(super) fn observe(&self, state: ConfigState) {
        let status = state.as_str();
        let mut last = self.last_status.lock().expect("config state");
        if last.replace(status) != Some(status)
            && matches!(
                state,
                ConfigState::Failed { .. }
                    | ConfigState::ConfigGated { .. }
                    | ConfigState::NotDeliveryTarget { .. }
                    | ConfigState::AnchorPending { .. }
            )
        {
            tracing::warn!(target: "config", status, "daemon settings are not ready");
        }
    }

    /// Waits until the engine is ready. Only a daemon without managed settings
    /// gets an error, after its one attempt; otherwise a failed start is tried
    /// again and this keeps waiting.
    pub(super) async fn settled(&self) -> Result<(), String> {
        let managed = self.managed();
        let phase = self
            .phase
            .subscribe()
            .wait_for(|phase| match phase {
                Phase::Starting => false,
                Phase::Failed(_) => !managed,
                Phase::Ready => true,
            })
            .await
            .expect("the start phase sender is held by Startup")
            .clone();
        match phase {
            Phase::Failed(failure) => Err(failure.error),
            Phase::Starting | Phase::Ready => Ok(()),
        }
    }

    pub(super) fn refusal(&self) -> Refusal {
        let warming = || Refusal {
            code: WARMING,
            message: "synapse is waiting for settings or completing startup".into(),
            detail: None,
        };
        let Phase::Failed(failure) = &*self.phase.borrow() else {
            return warming();
        };
        let mut detail = match failure.next {
            Next::Running => return warming(),
            Next::At(at) => {
                let left = at.saturating_duration_since(tokio::time::Instant::now());
                if left <= NEARLY_DUE {
                    return warming();
                }
                json!({"class": "transient", "retry_after_ms": left.as_millis() as u64})
            }
            Next::Never => json!({"class": "permanent"}),
        };
        detail["causes"] = json!(failure.causes);
        Refusal {
            code: START_FAILED,
            message: failure.sentence.clone(),
            detail: Some(detail),
        }
    }

    /// Health while the engine isn't ready. A failure stays visible while the
    /// next attempt runs, because only success cures it.
    pub(super) fn health(&self) -> HealthAnswer {
        match &*self.phase.borrow() {
            Phase::Starting | Phase::Ready => HealthReport::ok().into(),
            Phase::Failed(failure) => failed_health(failure),
        }
    }

    /// Records a failed attempt and returns when to try again, if at all.
    fn failed(&self, error: &ModuleError, store: Option<&Path>) -> Option<tokio::time::Instant> {
        let (sentence, curable, cause) = describe(error, store);
        let causes = start_failure_causes(error, cause);
        let error = error.to_string();
        // The same failure repeats every 30 seconds for as long as it lasts, so
        // only a new one goes to the log.
        let known =
            matches!(&*self.phase.borrow(), Phase::Failed(previous) if previous.error == error);
        if !known {
            tracing::error!(target: "config", %error, "synapse start failed after HELLO_ACK");
        }
        let at = (curable && self.managed()).then(|| tokio::time::Instant::now() + RETRY_EVERY);
        self.phase.send_replace(Phase::Failed(Failure {
            sentence,
            causes,
            error,
            next: at.map_or(Next::Never, Next::At),
        }));
        at
    }

    fn trying_again(&self) {
        self.phase.send_modify(|phase| {
            if let Phase::Failed(failure) = phase {
                failure.next = Next::Running;
            }
        });
    }

    fn ready(&self) {
        if matches!(self.phase.send_replace(Phase::Ready), Phase::Failed(_)) {
            tracing::info!(target: "config", "synapse started after an earlier failure");
        }
    }
}

fn failed_health(failure: &Failure) -> HealthAnswer {
    HealthAnswer::new(HealthReport {
        status: HealthStatus::Failing,
        detail: Some(START_FAILED.into()),
        metrics: None,
        summary: Some(failure.sentence.clone()),
    })
    .with_causes(Causes::new(failure.causes.clone()).ok())
}

/// What the failure means for the engine comes first, then the exact reason that
/// the store library found. A damaged database gets no second one: it would advise
/// restoring a backup, and backups leave the engine's database out.
fn start_failure_causes(error: &ModuleError, cause: Cause) -> Vec<Cause> {
    let mut causes = vec![cause];
    if let ModuleError::Store(SynapseStoreError::Store(error)) = error {
        if !error.is_damaged() {
            causes.push(error.cause(DEFAULT_MODULE_ID));
        }
    }
    causes
}

/// The sentence and cause for a failed start, and whether trying again can help.
///
/// Health summaries hold at most 200 characters, no brackets or line breaks,
/// and only one command, in backticks at the end. So no sentence quotes the
/// technical error; the log has it.
fn describe(error: &ModuleError, store: Option<&Path>) -> (String, bool, Cause) {
    if let ModuleError::Store(SynapseStoreError::SchemaAheadOfBinary { .. }) = error {
        return (
            "The Local AI Engine can't start because a newer version of it has already changed \
             its data. Run `ck upgrade`."
                .into(),
            false,
            causes::data_from_newer_version(),
        );
    }
    if !matches!(
        error,
        ModuleError::Store(SynapseStoreError::ReplaceDamaged(_))
    ) && disk_is_full(error, store)
    {
        return (
            "The Local AI Engine can't start because the disk is full. It tries again by itself."
                .into(),
            true,
            causes::disk_full(),
        );
    }
    let (reason, cause) = match error {
        ModuleError::StartStep { reason, .. } => (
            *reason,
            if *reason == RECORDINGS_FOLDER_REASON {
                causes::recordings_folder_unusable()
            } else {
                causes::could_not_start()
            },
        ),
        ModuleError::SingletonHeld(_) => (
            "another copy of it is already running",
            causes::data_in_use(),
        ),
        ModuleError::Store(SynapseStoreError::Store(cortexkit_store::StoreError::Lease(
            cortexkit_lease::LeaseError::Held { .. },
        ))) => ("another program is using its data", causes::data_in_use()),
        ModuleError::Store(SynapseStoreError::ReplaceDamaged(_)) => (
            "its database is damaged and can't be replaced",
            causes::data_unusable(),
        ),
        ModuleError::Store(SynapseStoreError::Store(error)) if error.is_damaged() => {
            ("its database is damaged", causes::data_unusable())
        }
        ModuleError::Store(_) => (
            "its database can't be opened or changed",
            causes::data_unusable(),
        ),
        ModuleError::Cache(_) => (
            "its models folder can't be used",
            causes::models_folder_unusable(),
        ),
        _ => ("of an unexpected problem", causes::could_not_start()),
    };
    (
        format!(
            "The Local AI Engine can't start because {reason}. It tries again by itself; \
             its log has the details."
        ),
        true,
        cause,
    )
}

fn disk_is_full(error: &ModuleError, store: Option<&Path>) -> bool {
    if let ModuleError::Store(SynapseStoreError::Store(error)) = error {
        if error.is_storage_full() {
            return true;
        }
    }
    // Most steps pass their errors on as text. 28 is the code on macOS and
    // Linux, 112 and 39 are the codes on Windows.
    let text = error.to_string();
    if [
        "database or disk is full",
        "(os error 28)",
        "(os error 112)",
        "(os error 39)",
    ]
    .iter()
    .any(|full| text.contains(full))
    {
        return true;
    }
    // SQLite reports a full disk as a plain I/O error when it can't grow the
    // shared-memory file beside the database, so ask the disk itself.
    (text.contains("disk I/O error") || text.contains("unable to open database file"))
        && store.is_some_and(|store| {
            let probe = store.with_file_name("start-check.tmp");
            let written = fs::write(&probe, [0_u8; 64 * 1024]);
            let _ = fs::remove_file(&probe);
            written.is_err_and(|error| error.kind() == std::io::ErrorKind::StorageFull)
        })
}

impl SynapseHandler {
    /// Begins the start with the first settings that arrive; later calls only
    /// return the settings already in use. The attempts run on their own, so a
    /// cancelled callback can neither stop them nor begin a second start.
    pub(super) fn begin_start(
        &self,
        effective: Option<Value>,
        config: impl FnOnce() -> Result<ModuleConfig, ModuleError> + Send + 'static,
    ) -> &Option<Value> {
        self.inner.startup.effective.get_or_init(|| {
            tokio::spawn(run_attempts(Arc::downgrade(&self.inner), config));
            effective
        })
    }

    /// One whole start. It is safe to repeat after a failure at any step: a
    /// failed attempt drops its store, and with it the store's lease; what it
    /// wrote is transactional and written the same way again; and nothing it
    /// builds is shared or running before the state is installed at the end.
    fn attempt_start(&self, config: ModuleConfig) -> Result<(), ModuleError> {
        self.hold_singleton()?;
        let ack = self
            .inner
            .startup
            .ack
            .get()
            .expect("the start follows HELLO_ACK");
        let state = self.initialize(ack, config)?;
        {
            let keep = self
                .inner
                .keep_speech_loaded
                .lock()
                .expect("speech setting");
            let _ = self.inner.state.set(Arc::clone(&state));
            media_jobs::set_keep_loaded(&state, *keep);
        }
        diagnostics_findings::start(&state);
        start_catalog_revalidation(Arc::clone(&state));
        media_jobs::start_maintenance(&state);
        start_download_sweep(&state);
        let _ = start_perf_sampler(state);
        Ok(())
    }
}

async fn run_attempts(
    engine: std::sync::Weak<SynapseHandlerInner>,
    config: impl FnOnce() -> Result<ModuleConfig, ModuleError> + Send + 'static,
) {
    let blocking = |error: tokio::task::JoinError| ModuleError::Engine(error.to_string());
    let config = tokio::task::spawn_blocking(config)
        .await
        .unwrap_or_else(|error| Err(blocking(error)));
    loop {
        // Held only during an attempt, so waiting never keeps a dropped handler.
        let Some(inner) = engine.upgrade() else {
            return;
        };
        inner.startup.trying_again();
        let handler = SynapseHandler { inner };
        let outcome = match &config {
            Ok(config) => {
                let (handler, config) = (handler.clone(), config.clone());
                tokio::task::spawn_blocking(move || handler.attempt_start(config))
                    .await
                    .unwrap_or_else(|error| Err(blocking(error)))
            }
            // Only a daemon without managed settings gets here: the engine
            // read the file itself, and that start is not repeated.
            Err(error) => Err(ModuleError::Config(error.to_string())),
        };
        let startup = &handler.inner.startup;
        // An installed state serves, whatever failed after it.
        let error = match outcome {
            Err(error) if handler.state().is_none() => error,
            _ => return startup.ready(),
        };
        let store = startup
            .ack
            .get()
            .and_then(|ack| resolve_storage_descriptor(&ack.storage, &handler.inner.module_id).ok())
            .and_then(|descriptor| match descriptor.backend {
                StorageBackend::Sqlite { path } => Some(PathBuf::from(path)),
                _ => None,
            });
        let Some(next) = startup.failed(&error, store.as_deref()) else {
            return;
        };
        drop(handler);
        tokio::time::sleep_until(next).await;
    }
}
