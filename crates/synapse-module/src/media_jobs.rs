//! Local batch media jobs. SQLite owns admission and terminality; a blocking
//! lane owner drains inference even when its caller cancels or disconnects.
use super::*;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use cortexkit_role_media::{
    bias::{self, BiasApplied},
    describe::Kind,
    describe::{Engine, LatencyClass},
    jobs::SubmitRequest,
    objects,
};
use rusqlite::{params, OptionalExtension};
fn base64_encode(bytes: &[u8]) -> String {
    STANDARD.encode(bytes)
}
use std::io::{Read, Seek, SeekFrom, Write};
use transcribe_host::Recording;

mod asr;
mod lane_state;
mod page;
mod pair;
mod parakeet;
mod persistence;
mod removal;
mod residency;
mod results;
pub(crate) mod speed;
#[cfg(test)]
mod tests;
use lane_state::set_lane_state;
pub(super) use lane_state::{lane_state, track_load};
pub(super) use page::{read_page, PageJob};
pub(super) use removal::{holders, QuietLane};

const RETENTION_MS: u64 = 3_600_000;
/// An unfinished upload may be given up once it has received nothing for this
/// long, but only when another recording needs the space. It reserves its full
/// stated size, so without this a caller that crashed blocks others for an hour.
const UPLOAD_IDLE_MS: u64 = 10 * 60_000;
/// How long an expired job keeps its replay tombstone (binding and id) and a
/// gone object keeps its row, measured from the end of result retention.
const TOMBSTONE_MS: u64 = 24 * 3_600_000;
const UPLOAD_MAX: u64 = 256 * 1024 * 1024;
const STORAGE_MAX: u64 = 1024 * 1024 * 1024;
const LANE_MAX: u64 = 16;
const PAGE: usize = 512 * 1024;

#[derive(Default)]
pub(super) struct Runtime {
    gate: Mutex<()>,
    lanes: Mutex<BTreeMap<String, Arc<tokio::sync::Mutex<Lane>>>>,
    last_finished: residency::LastFinished,
    states: lane_state::LaneStates,
    unwritten: results::Unwritten,
    leftovers: persistence::Leftovers,
    /// Uploads whose file is being written or checked.
    uploads: Mutex<BTreeMap<String, Arc<Mutex<()>>>>,
    store_cleaned_ms: Mutex<Option<u64>>,
    /// Signalled when a job is cancelled or passes its deadline.
    changed: tokio::sync::Notify,
    /// Submits per lane that passed the install check but have not yet
    /// recorded their job; catalog removal treats them as holders.
    admitting: Mutex<BTreeMap<String, usize>>,
    /// Uploads that a certification rerun uses now and deletes afterwards.
    reruns: Mutex<BTreeSet<String>>,
    #[cfg(test)]
    runner: Mutex<Option<Arc<TestRunner>>>,
    #[cfg(test)]
    loader: Mutex<Option<Arc<TestLoader>>>,
    #[cfg(test)]
    asr_engine: Mutex<Option<Arc<asr::TestEngine>>>,
    #[cfg(test)]
    asr_loader: Mutex<Option<Arc<asr::TestHostLoader>>>,
    #[cfg(test)]
    admission_probe: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(test)]
    clock: Mutex<Option<u64>>,
}
#[cfg(test)]
type TestRunner = dyn Fn(&str, &[u8]) -> Result<Value, Fault> + Send + Sync;
#[cfg(test)]
type TestLoader = dyn Fn(&str) -> Result<transcribe_host::TranscribeHost, transcribe_host::TranscribeHostError>
    + Send
    + Sync;

/// Marks a submit that is between its install check and its job record, so
/// catalog removal cannot delete the lane's files while the gates are open.
struct AdmissionLease {
    runtime: Arc<RuntimeState>,
    lane: String,
}

impl AdmissionLease {
    fn new(runtime: &Arc<RuntimeState>, lane: &str) -> Self {
        *runtime
            .media
            .admitting
            .lock()
            .expect("media admissions")
            .entry(lane.into())
            .or_default() += 1;
        Self {
            runtime: runtime.clone(),
            lane: lane.into(),
        }
    }
}

impl Drop for AdmissionLease {
    fn drop(&mut self) {
        let mut admitting = self
            .runtime
            .media
            .admitting
            .lock()
            .expect("media admissions");
        if let Some(count) = admitting.get_mut(&self.lane) {
            *count -= 1;
            if *count == 0 {
                admitting.remove(&self.lane);
            }
        }
    }
}

/// Runs synchronous media work (SQLite, files, WAV inspection) on the blocking
/// pool, so it never stalls the async threads serving other requests.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Answer<T> + Send + 'static,
) -> Answer<T> {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|error| Err(internal(error)))
}

fn clock_ms(state: &ModuleState) -> u64 {
    #[cfg(test)]
    if let Some(now) = *state.runtime.media.clock.lock().unwrap() {
        return now;
    }
    let _ = state;
    now_ms()
}

#[derive(Default)]
struct Lane {
    host: Option<transcribe_host::TranscribeHost>,
    asr: Option<catalog::qwen_asr::host::Host>,
    page: Option<page_read::Host>,
    /// The self-check that the loaded engine passed. Tests that put an engine
    /// here themselves leave it out, and that engine then serves unchecked.
    passed: Option<String>,
    retry: Option<(Instant, Fault)>,
}
#[derive(Clone, Debug)]
struct Fault(Value);
impl Fault {
    fn because(mut self, cause: cortexkit_causes::Cause) -> Self {
        let mut detail = Some(self.0["detail"].take());
        causes::attach_to_detail(&mut detail, cause);
        self.0["detail"] = detail.expect("media faults have detail");
        self
    }
}
type Answer<T> = Result<T, Fault>;
fn fault(code: &str, field: Option<&str>) -> Fault {
    let transient = matches!(
        code,
        "queue_full"
            | "model_loading"
            | "engine_crashed"
            | "lane_paused"
            | "module_restarted"
            | "deadline_exceeded"
            | "job_not_done"
            | "engine_empty_result"
    );
    let mut detail = json!({"class": if transient {"transient"} else {"permanent"}});
    if transient && code != "job_not_done" {
        detail["retry_after_ms"] = json!(1000);
    }
    if let Some(field) = field {
        detail["field"] = json!(field);
    }
    Fault(json!({"code":code,"message":code,"detail":detail}))
}
fn input_limit(limit: &str) -> Fault {
    let mut e = fault("input_too_large", Some("input.audio"));
    e.0["detail"]["limit"] = json!(limit);
    e
}
fn invalid(field: &str) -> Fault {
    fault("invalid_params", Some(field))
}
fn unsupported(field: &str) -> Fault {
    use cortexkit_role_media::errors::{Refusal, RefusalClass, RefusalDetail};
    let detail = RefusalDetail::new(RefusalClass::Permanent).with_members(BTreeMap::from([(
        "field".into(),
        Value::String(field.into()),
    )]));
    Fault(
        serde_json::to_value(Refusal::new(
            "unsupported".into(),
            "unsupported".into(),
            detail,
        ))
        .expect("media refusal serializes"),
    )
}
fn internal(error: impl std::fmt::Display) -> Fault {
    let mut e = fault("store_failure", None);
    e.0["message"] = json!(error.to_string());
    e
}
fn wire(error: WireOperationError) -> Fault {
    let mut e = fault(&error.code, None);
    e.0["detail"]["class"] = json!(error.class);
    if let Some(retry) = error.retry_after_ms {
        e.0["detail"]["retry_after_ms"] = json!(retry);
    }
    if let Some(details) = error.details {
        if let Some(map) = details.as_object() {
            for (k, v) in map {
                e.0["detail"][k] = v.clone();
            }
        }
    }
    e.0["message"] = json!(error.message.chars().take(1024).collect::<String>());
    e
}
fn outcome(answer: Answer<Value>) -> HandlerOutcome {
    match answer {
        Ok(v) => HandlerOutcome::Response(
            cortexkit_role_media::wire::reply_body(&v).expect("media reply"),
        ),
        Err(e) => HandlerOutcome::ErrorWithDetail {
            code: e.0["code"].as_str().unwrap_or("media_error").into(),
            message: e.0["message"].as_str().unwrap_or("media error").into(),
            detail: e.0["detail"].clone(),
        },
    }
}
fn parse<T: serde::de::DeserializeOwned>(v: Value, field: &str) -> Answer<T> {
    serde_json::from_value(v).map_err(|_| invalid(field))
}
fn string<'a>(v: &'a Value, field: &str) -> Answer<&'a str> {
    v[field].as_str().ok_or_else(|| invalid(field))
}

fn engine(
    runtime: &RuntimeState,
    model: &str,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Engine {
    let mut engine = Engine::new(
        Kind::Transcribe,
        "local".into(),
        model.into(),
        true,
        vec!["audio/wav".into()],
        LatencyClass::Batch,
    )
    .with_max_input_bytes(UPLOAD_MAX)
    .with_max_duration_ms(longest_recording_ms(backend, runtime.certify_observation).unwrap_or(0));
    if let Some(languages) = &entry.languages {
        engine = engine.with_languages(languages.clone());
    }
    if backend.asr.is_some() {
        engine = engine.with_bias_limit(asr::bias_limit());
    }
    engine
}

/// Parakeet's certified limit applies to one pass, not to ordinary jobs that
/// split a long recording into pieces.
pub(crate) fn longest_recording_ms(
    backend: &catalog::CatalogBackend,
    certify_observation: bool,
) -> Option<u64> {
    if backend.asr.is_none() && !certify_observation {
        backend.max_duration_ms
    } else {
        backend.effective_max_duration_ms()
    }
}
fn engines(runtime: &RuntimeState) -> Vec<Engine> {
    let mut engines = Vec::new();
    for entry in runtime
        .release_catalog
        .models
        .iter()
        .filter(|e| e.task == "transcribe")
    {
        let runnable: Vec<_> = entry
            .backends
            .iter()
            .filter(|b| {
                catalog_lane_backend_reason(runtime, entry, b, synapse_core::Platform::current())
                    .is_none()
            })
            .collect();
        if let Some(first) = runnable.first() {
            engines.push(engine(runtime, &entry.id, entry, first));
        }
        for backend in runnable {
            engines.push(engine(runtime, &backend.lane_id(&entry.id), entry, backend));
        }
    }
    engines
}
/// `preferred` stays empty: which engine comes before an online one is the
/// person's choice, and Voice and Media keeps it. It's sent all the same, because
/// its presence tells a router that every engine here takes `bias`.
pub(super) fn declaration(runtime: Option<&RuntimeState>) -> Value {
    json!({
        "groups": ["jobs", "word_times"],
        "jobs_survive_restart": false,
        "engines": runtime.map(engines).unwrap_or_default(),
        "preferred": [],
    })
}
pub(super) fn start_maintenance(state: &Arc<ModuleState>) {
    let state = Arc::downgrade(state);
    tokio::spawn(async move {
        let mut last_check = std::time::Instant::now();
        loop {
            tokio::time::sleep(Duration::from_secs(60)).await;
            let Some(state) = state.upgrade() else {
                break;
            };
            let check_due =
                store_recovery::hourly_check_due(&mut last_check, std::time::Instant::now());
            let _ = tokio::task::spawn_blocking(move || {
                store_recovery::maintain(&state, check_due);
                maintain(&state);
            })
            .await;
        }
    });
}

/// Everything that has to happen again and again, once a minute.
fn maintain(state: &ModuleState) {
    results::retry_unwritten(state);
    embed_job::retry_unwritten_failures(state);
    retry_unwritten_download_failures(state);
    persistence::retry_leftovers(state);
    {
        let _gate = state.runtime.media.gate.lock().expect("media gate");
        if let Err(error) = persistence::sweep(state, clock_ms(state)) {
            tracing::warn!(error=%error.0,"media retention sweep failed");
        }
    }
    residency::sweep(state);
    clean_store_daily(state);
}

/// Deletes jobs whose results have expired and gives their space back. The
/// store is rewritten for that only when much of it is empty, which holds up
/// other store access for a moment; hence once a day and not with every purge.
fn clean_store_daily(state: &ModuleState) {
    const DAY_MS: u64 = 24 * 3_600_000;
    let now = clock_ms(state);
    let mut cleaned = state.runtime.media.store_cleaned_ms.lock().unwrap();
    if cleaned.is_some_and(|at| now < at.saturating_add(DAY_MS)) {
        return;
    }
    *cleaned = Some(now);
    let result = state
        .store
        .purge_expired_jobs(now)
        .and_then(|_| state.store.reclaim_freelist_if_needed());
    if let Err(error) = result {
        tracing::warn!(target: "maintenance", %error,
            "daily store cleanup failed; it is tried again in a day");
    }
}

pub(super) fn startup(state: &ModuleState) -> Result<(), ModuleError> {
    persistence::recover(state).map_err(|e| ModuleError::StartStep {
        reason: crate::engine_start::RECORDINGS_FOLDER_REASON,
        error: e.0.to_string(),
    })
}

pub(super) async fn certify_asr(state: Arc<ModuleState>, mut params: Value) -> HandlerOutcome {
    let answer = async {
        let model = string(&params, "lane_id")?.to_owned();
        let (entry, backend) = select(&state, &model)?;
        if backend.asr.is_none() || backend.lane_id(&entry.id) != model {
            return Err(unsupported("lane_id"));
        }
        let command = parse::<catalog::qwen_asr::host::ObservationCommand>(
            params["command"].take(),
            "command",
        )?;
        let duration = backend
            .effective_max_duration_ms()
            .ok_or_else(|| unsupported("lane_id"))?;
        let guard = lane_cache(&state.runtime, &model).lock_owned().await;
        blocking(move || asr::observe(&state, &entry, &backend, guard, command, duration)).await
    }
    .await;
    outcome(answer)
}

pub(super) async fn handle(
    state: Arc<ModuleState>,
    principal: Option<&str>,
    method: &str,
    params: Value,
) -> HandlerOutcome {
    let Some(owner) = principal else {
        return outcome(Err(fault("principal_unavailable", None)));
    };
    if matches!(method, "role.describe" | "media.submit") {
        backend_availability::look_again(&state);
    }
    if method == "role.describe" {
        return outcome(Ok(declaration(Some(&state.runtime))));
    }
    let answer = if method == "media.submit" {
        submit(state.clone(), owner, params).await
    } else if method == "certify.transcribe_observe_rerun" {
        observe_rerun(state.clone(), owner, params).await
    } else if method == "certify.transcribe_measurements" {
        let (state, owner) = (state.clone(), owner.to_owned());
        blocking(move || persistence::measurements(&state, &owner, params)).await
    } else {
        let (state, owner, method) = (state.clone(), owner.to_owned(), method.to_owned());
        blocking(move || {
            let owner = owner.as_str();
            // These two work on files, which can take long. They take the gate
            // themselves, and only while they read or change the store.
            match method.as_str() {
                "media.upload_append" => return persistence::upload_append(&state, owner, params),
                "media.upload_commit" => return persistence::upload_commit(&state, owner, params),
                _ => {}
            }
            let _gate = state.runtime.media.gate.lock().expect("media gate");
            match method.as_str() {
                "media.upload_begin" => persistence::upload_begin(&state, owner, params),
                "media.upload_status" => persistence::upload_status(&state, owner, params),
                "media.read" => persistence::read(&state, owner, params),
                "media.status" | "media.result" | "media.cancel" => {
                    persistence::job_answer(&state, owner, &method, params)
                }
                "certify.transcribe_observation" => persistence::observation(&state, owner, params),
                _ => Err(fault("unknown_method", None)),
            }
        })
        .await
    };
    outcome(answer)
}

fn select(
    state: &ModuleState,
    model: &str,
) -> Answer<(catalog::CatalogEntry, catalog::CatalogBackend)> {
    let (entry, pinned) = state
        .runtime
        .release_catalog
        .resolve_reserved(model)
        .ok_or_else(|| unsupported("model").because(causes::model_unknown(model)))?;
    if entry.task != "transcribe" {
        return Err(unsupported("model"));
    }
    let backend = if let Some(pinned) = pinned {
        entry.backend(pinned)
    } else {
        catalog_runtime::default_speech_backend(&state.runtime, entry)
    }
    .ok_or_else(|| unsupported("model"))?;
    if catalog_lane_backend_reason(
        &state.runtime,
        entry,
        backend,
        synapse_core::Platform::current(),
    )
    .is_some()
    {
        return Err(unsupported("model"));
    }
    Ok((entry.clone(), backend.clone()))
}

async fn submit(state: Arc<ModuleState>, owner: &str, params: Value) -> Answer<Value> {
    if serde_json::to_vec(&params).map_err(internal)?.len() > cortexkit_role_media::MESSAGE_MAX {
        return Err(invalid("params"));
    }
    let client = string(&params, "client_job_id")?;
    if !(1..=128).contains(&client.chars().count()) {
        return Err(invalid("client_job_id"));
    }
    let (state, owner) = (state.clone(), owner.to_owned());
    // The job's runner starts in the task that records the job. A caller that
    // goes away drops this future but not that task, so it can't leave behind a
    // job that nobody runs.
    let id = blocking(move || {
        Ok(match admit_submission(&state, &owner, params)? {
            Admission::Replay(id) => id,
            Admission::Job {
                id,
                entry,
                backend,
                guard,
                duration_failure,
                options,
            } => {
                tokio::spawn(run_job(
                    state,
                    id.clone(),
                    entry,
                    backend,
                    guard,
                    duration_failure,
                    options,
                ));
                id
            }
        })
    })
    .await?;
    Ok(json!({"job_id":id}))
}

async fn run_job(
    state: Arc<ModuleState>,
    job_id: String,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    guard: AdmissionGuard,
    duration_failure: Option<Fault>,
    options: EngineOptions,
) {
    let lane = backend.lane_id(&entry.id);
    let accepted = Instant::now();
    // Returning here drops the admission guards with the task.
    let Some(mut owner) = wait_for_lane(&state, &job_id, &lane).await else {
        return;
    };
    let permit = if matches!(options, EngineOptions::Qwen(..)) && duration_failure.is_none() {
        let Some(permit) =
            wait_while_active(&state, &job_id, "queued", speech_permit(&state)).await
        else {
            return;
        };
        Some(permit)
    } else {
        None
    };
    let audio = match duration_failure {
        Some(error) => Err(error),
        None => job_recording(&state, &job_id).await,
    };
    let ended = {
        let (state, job_id) = (state.clone(), job_id.clone());
        let (lane, backend) = (lane.clone(), backend.clone());
        tokio::task::spawn_blocking(move || {
            let cached = &mut *owner;
            let _pause_guard = guard;
            match persistence::start(&state, &job_id) {
                Ok(true) => {}
                Ok(false) => return,
                Err(error) => {
                    tracing::error!(error = %error.0, "media job could not be started");
                    results::finish(&state, &job_id, Err(results::not_saved()));
                    return;
                }
            }
            let started = Instant::now();
            let mut audio_ms = 0;
            let result = audio.and_then(decode).and_then(|recording| {
                audio_ms = recording.duration_ms();
                match options {
                    EngineOptions::Qwen(options, duration_ms) => asr::Pass {
                        state: &state,
                        entry: &entry,
                        backend: &backend,
                        audio: &recording,
                        job: &job_id,
                    }
                    .run(
                        cached,
                        options,
                        duration_ms,
                        permit.expect("Qwen3-ASR permit")?,
                    ),
                    EngineOptions::Parakeet(dropped_bias) => {
                        let mut output =
                            run(&state, &entry, &backend, &recording, cached, Some(&job_id))?;
                        if let Some(applied) = dropped_bias {
                            output["bias_applied"] = json!(applied);
                        }
                        Ok(output)
                    }
                }
            });
            // `wall_ms` includes loading the model if it wasn't in memory.
            let waited_ms = started.duration_since(accepted).as_millis() as u64;
            let wall_ms = started.elapsed().as_millis() as u64;
            match &result {
                Ok(_) => tracing::info!(target: "perf", model_id = %lane, %job_id,
                    audio_ms, waited_ms, wall_ms, "speech job done"),
                Err(error) => tracing::info!(target: "perf", model_id = %lane, %job_id,
                    code = %error.0["code"].as_str().unwrap_or_default(),
                    audio_ms, waited_ms, wall_ms, "speech job failed"),
            }
            // Before the job shows as done, so whoever sees it done also sees
            // its lane as just used.
            residency::finished(&state, lane);
            results::finish(&state, &job_id, result);
        })
        .await
    };
    if let Err(error) = ended {
        // The engine or a decoder panicked. Without an outcome the job would
        // stay running, and keep its place in the lane, until a restart.
        tracing::error!(%job_id, lane_id = %lane, %error, "speech job ended without a result");
        let _ = blocking(move || {
            residency::finished(&state, lane);
            results::finish(&state, &job_id, Err(fault("engine_crashed", None)));
            Ok(())
        })
        .await;
    }
}

/// Reads the job's recording. Another program can hold the file for a moment,
/// as a virus scanner does with a new one. The submit was answered long ago, so
/// no caller can try again: the job repeats the read itself before it fails.
async fn job_recording(state: &Arc<ModuleState>, job: &str) -> Answer<Vec<u8>> {
    let mut repeats = 0;
    loop {
        let read = {
            let (state, job) = (state.clone(), job.to_owned());
            blocking(move || persistence::job_audio(&state, &job)).await
        };
        match read {
            Err(error) if repeats < 3 && error.0["detail"]["class"] == "transient" => repeats += 1,
            read => return read,
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

type AdmissionGuard = (
    Option<tokio::sync::OwnedRwLockReadGuard<()>>,
    tokio::sync::OwnedRwLockReadGuard<()>,
);

// The caller holds catalog_disk. Removal must either precede the install check
// or see this operation as a holder after the disk lock is released.
fn guard_installed(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    lane: &str,
) -> Answer<(AdmissionGuard, AdmissionLease)> {
    let pause = lane_pause::admit(&state.runtime, lane).map_err(wire)?;
    let serving = lane_serving_gate(&state.runtime, lane)
        .try_read_owned()
        .map_err(|_| fault("model_loading", None))?;
    if !catalog_installed(state, entry, &backend.backend).map_err(wire)? {
        let mut error = fault("model_not_installed", None);
        error.0["detail"]["download_op"] = json!("models.download");
        if let Ok(job) = state
            .store
            .active_download_job(&catalog_request_digest(entry))
        {
            error = error.because(if job.is_some() {
                causes::model_downloading(entry.into())
            } else {
                causes::model_not_downloaded(entry.into())
            });
        }
        return Err(error);
    }
    Ok(((pause, serving), AdmissionLease::new(&state.runtime, lane)))
}

fn check_self_check(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Answer<()> {
    let check = catalog_self_check_projection(state, entry, backend).map_err(wire)?;
    if check["state"] == "failed" {
        return Err(wire(catalog_self_check_failed(
            entry,
            backend,
            check["check_id"].as_str().unwrap_or(""),
            &check["reason"],
        )));
    }
    Ok(())
}

impl Lane {
    /// For a new submit, whose caller still has the recording and learns when to
    /// try again.
    fn check_available(&mut self, runtime: &RuntimeState, lane: &str) -> Answer<()> {
        self.check_waited(runtime, lane)?;
        self.check_retry()
    }

    /// For a recording that has waited for its turn. A short failure of the one
    /// before it isn't its own, so it gets its try. A resting worker or a full disk
    /// would only cost it a long attempt.
    fn check_waited(&mut self, runtime: &RuntimeState, lane: &str) -> Answer<()> {
        if let Some(retry) = runtime.lane_crashes(lane).rest_ms() {
            return Err(quarantined(runtime, lane, retry));
        }
        match &self.retry {
            Some((_, error)) if error.0["code"] == "download_failed" => self.check_retry(),
            _ => Ok(()),
        }
    }

    fn check_retry(&mut self) -> Answer<()> {
        if let Some((until, error)) = &self.retry {
            let left = until.saturating_duration_since(Instant::now());
            if !left.is_zero() {
                let mut error = error.clone();
                error.0["detail"]["retry_after_ms"] =
                    json!(left.as_nanos().div_ceil(1_000_000) as u64);
                return Err(error);
            }
        }
        self.retry = None;
        Ok(())
    }
}

/// Call it when a lane retires its engine. The lane's crashes stay counted: an
/// engine also retires to make room or to be checked again, and that repairs
/// nothing.
pub(super) fn forget_engine(runtime: &RuntimeState, id: &str) {
    set_lane_state(runtime, id, ModelRuntimeState::Unloaded);
}

// Built once per submit and immediately destructured, so the size gap
// between the variants costs nothing worth a heap allocation.
#[allow(clippy::large_enum_variant)]
enum Admission {
    Replay(String),
    Job {
        id: String,
        entry: catalog::CatalogEntry,
        backend: catalog::CatalogBackend,
        guard: AdmissionGuard,
        duration_failure: Option<Fault>,
        options: EngineOptions,
    },
}

/// What a job's engine takes from the request besides the recording.
enum EngineOptions {
    /// With the recording's length in milliseconds.
    Qwen(asr::Options, f64),
    /// The report on bias, which Parakeet can't use.
    Parakeet(Option<BiasApplied>),
}

/// Admits a submit in steps so that no shared lock is held longer than its
/// decision takes: the replay check under the media gate, the install decision
/// under the catalog-disk lock, the other checks under the gate again, then
/// reading, inspection and staging of a large recording with no lock held, and
/// at last a recheck and the job record under the gate. The gate is released
/// before waiting for the catalog-disk lock, because every other speech call
/// needs the gate. Run it on the blocking pool.
fn admit_submission(state: &Arc<ModuleState>, owner: &str, params: Value) -> Answer<Admission> {
    let binding = persistence::binding(&params);
    let client = string(&params, "client_job_id")?.to_owned();
    {
        let _gate = state.runtime.media.gate.lock().expect("media gate");
        if let Some(id) = persistence::replay(state, owner, &client, &binding)? {
            return Ok(Admission::Replay(id));
        }
    }
    let request: SubmitRequest = parse(params, "params")?;
    if request.kind != Kind::Transcribe {
        return Err(unsupported("kind"));
    }
    let cortexkit_role_media::jobs::JobInput::Transcribe(input) = &request.input else {
        return Err(invalid("input"));
    };
    if request.model.chars().count() > 256 {
        return Err(invalid("model"));
    }
    if request
        .decision_id
        .as_ref()
        .is_some_and(|v| v.chars().count() > 256)
    {
        return Err(invalid("decision_id"));
    }
    if request
        .agent_id
        .as_ref()
        .is_some_and(|v| v.chars().count() > 256)
    {
        return Err(invalid("agent_id"));
    }
    let (entry, backend, lane, guard, lease) = {
        let _disk = state.runtime.catalog_disk.lock().expect("catalog disk");
        let (entry, backend) = select(state, &request.model)?;
        let lane = backend.lane_id(&entry.id);
        // Choose the lane before checking pause, install or quarantine. None of
        // these transient states can redirect a catalog id to a different lane.
        let (guard, lease) = guard_installed(state, &entry, &backend, &lane)?;
        (entry, backend, lane, guard, lease)
    };
    let gate = state.runtime.media.gate.lock().expect("media gate");
    check_self_check(state, &entry, &backend)?;
    if let Ok(mut cached) = lane_cache(&state.runtime, &lane).try_lock() {
        cached.check_available(&state.runtime, &lane)?;
    }
    let audio = input.audio.clone();
    objects::check_media(&audio).map_err(|e| Fault(serde_json::json!({"code":e.code,"message":e.code,"detail":{"class":"permanent","field":"audio"}})))?;
    if audio.bytes > UPLOAD_MAX {
        return Err(input_limit("max_input_bytes"));
    }
    persistence::check_lane_capacity(state, &lane)?;
    // Inline audio is bounded by the message limit and decodes here; an
    // uploaded object is only checked against its facts and read later.
    let inline = persistence::check_audio(state, owner, &audio)?;
    if !cortexkit_role_media::describe::mime_matches("audio/wav", &audio.mime) {
        return Err(unsupported("input.audio.mime"));
    }
    if input
        .language
        .as_ref()
        .is_some_and(|hint| !knows_language(&entry, hint))
    {
        return Err(unsupported("input.language"));
    }
    if let Some(bias) = &input.bias {
        bias::check_bias(bias).map_err(|_| invalid("input.bias"))?;
    }
    let asr_options = if backend.asr.is_some() {
        Some(asr::Options::new(input)?)
    } else {
        None
    };
    let dropped_bias = input.bias.as_ref().map(bias::drop_bias);
    if inline.is_some() {
        // Refuse a full store before writing the staged file. This only looks:
        // the audio isn't checked yet, and bad audio must not cost another
        // caller a recording.
        persistence::find_room(state, audio.bytes)?;
    }
    drop(gate);

    let is_inline = inline.is_some();
    let bytes = match inline {
        Some(bytes) => bytes,
        None => persistence::read_object(state, &audio)?,
    };
    #[cfg(test)]
    {
        let probe = state.runtime.media.admission_probe.lock().unwrap().clone();
        if let Some(probe) = probe {
            probe();
        }
    }
    // The header gives the duration; samples are only checked in place. The
    // lane decodes the accepted recording once, when it runs the job.
    let wav = synapse_speech::inspect_wav(&bytes).map_err(|_| invalid("audio"))?;
    let samples = wav.samples_16khz();
    // Shorter than one mel hop: no engine can encode it, on any retry.
    if synapse_speech::valid_mel_frames(samples) == 0 {
        return Err(invalid("audio"));
    }
    let frames = synapse_speech::valid_encoder_frames(samples);
    let max_duration_ms = longest_recording_ms(&backend, state.runtime.certify_observation)
        .expect("transcribe duration");
    if audio
        .duration_ms
        .is_some_and(|duration| duration > max_duration_ms)
    {
        return Err(input_limit("max_duration_ms"));
    }
    let max_encoder_frames = synapse_speech::valid_encoder_frames(max_duration_ms * 16);
    let duration_failure = if wav.duration_ms() > max_duration_ms || frames > max_encoder_frames {
        let mut e = input_limit("max_duration_ms");
        e.0["detail"]["duration_ms"] = json!(wav.duration_ms());
        e.0["detail"]["max_duration_ms"] = json!(max_duration_ms);
        e.0["detail"]["valid_encoder_frames"] = json!(frames);
        e.0["detail"]["max_encoder_frames"] = json!(max_encoder_frames);
        Some(e)
    } else {
        None
    };
    let staged = if is_inline {
        Some(persistence::stage(state, &bytes)?)
    } else {
        None
    };
    drop(bytes);

    let recorded = (|| {
        let _gate = state.runtime.media.gate.lock().expect("media gate");
        // The gate was released while reading, so another submit may have
        // recorded this client_job_id or filled the lane, and the object may
        // have expired.
        if let Some(id) = persistence::replay(state, owner, &client, &binding)? {
            return Ok(Admission::Replay(id));
        }
        persistence::check_lane_capacity(state, &lane)?;
        if !is_inline {
            persistence::check_audio(state, owner, &audio)?;
        }
        let id = persistence::admit(
            state,
            owner,
            &request,
            &binding,
            &lane,
            &audio,
            staged.as_deref(),
        )?;
        Ok(Admission::Job {
            id,
            entry,
            backend,
            guard,
            duration_failure,
            options: match asr_options {
                Some(options) => EngineOptions::Qwen(
                    options,
                    wav.sample_frames as f64 * 1000.0 / f64::from(wav.sample_rate),
                ),
                None => EngineOptions::Parakeet(dropped_bias),
            },
        })
    })();
    drop(lease);
    if !matches!(recorded, Ok(Admission::Job { .. })) {
        if let Some(staged) = &staged {
            persistence::discard(state, staged);
        }
    }
    recorded
}

/// Waits for the lane's owner lock while the job is still queued. A queued
/// job that is cancelled or passes its deadline stops waiting, which drops its
/// admission guards at once; only work that has started holds the lane until
/// it drains. `persistence::start` stays the final check before dispatch.
async fn wait_for_lane(
    state: &Arc<ModuleState>,
    job: &str,
    lane: &str,
) -> Option<tokio::sync::OwnedMutexGuard<Lane>> {
    wait_while_active(
        state,
        job,
        "queued",
        lane_cache(&state.runtime, lane).lock_owned(),
    )
    .await
}

fn knows_language(entry: &catalog::CatalogEntry, hint: &str) -> bool {
    entry.languages.as_ref().is_some_and(|languages| {
        languages
            .iter()
            .any(|language| cortexkit_role_media::describe::language_matches(language, hint))
    })
}

async fn speech_permit(state: &ModuleState) -> Answer<tokio::sync::OwnedSemaphorePermit> {
    state
        .runtime
        .execution_turnstile
        .wait(
            QueueClass::Bulk,
            state.runtime.execution.clone().acquire_owned(),
        )
        .await
        .map_err(internal)
}

async fn wait_while_active<T>(
    state: &Arc<ModuleState>,
    job: &str,
    status: &'static str,
    acquire: impl std::future::Future<Output = T>,
) -> Option<T> {
    // Created once so the job keeps its place in the lock's queue.
    tokio::pin!(acquire);
    loop {
        let changed = state.runtime.media.changed.notified();
        tokio::pin!(changed);
        changed.as_mut().enable();
        let queued = {
            let (state, job) = (state.clone(), job.to_owned());
            blocking(move || persistence::active_deadline(&state, &job, status)).await
        };
        let deadline = match queued {
            Ok(Some(deadline)) => deadline,
            Ok(None) => return None,
            Err(error) => {
                tracing::error!(error = %error.0, "media job could not read its queue state");
                let (state, job) = (state.clone(), job.to_owned());
                let _ = blocking(move || {
                    results::finish(&state, &job, Err(results::not_saved()));
                    Ok(())
                })
                .await;
                return None;
            }
        };
        let wait = deadline
            .map(|deadline| Duration::from_millis(deadline.saturating_sub(clock_ms(state)).max(1)));
        tokio::select! {
            biased;
            owner = &mut acquire => return Some(owner),
            _ = &mut changed => {}
            _ = async {
                match wait {
                    Some(wait) => tokio::time::sleep(wait).await,
                    None => std::future::pending().await,
                }
            } => {}
        }
    }
}

fn decode(wav: Vec<u8>) -> Answer<Recording> {
    Recording::decode(wav).map_err(|_| invalid("audio"))
}

fn run(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    audio: &Recording,
    cached: &mut Lane,
    job: Option<&str>,
) -> Answer<Value> {
    #[cfg(test)]
    {
        let run = state.runtime.media.runner.lock().unwrap().clone();
        if let Some(run) = run.filter(|_| job.is_some()) {
            return checked_output(run(&backend.lane_id(&entry.id), &audio.wav)?);
        }
    }
    let id = backend.lane_id(&entry.id);
    let pass = parakeet::Pass {
        state,
        entry,
        backend,
        id: &id,
    };
    let Some(job) = job else {
        let result = pass.single_pass(audio, cached, false)?;
        return Ok(
            json!({"observe":false,"valid_encoder_frames":result.output.valid_encoder_frames,
            "triples":base64_encode(&result.transcript_frame)}),
        );
    };
    if !state.runtime.certify_observation {
        let transcript = pass.serving(audio, cached, job, None)?;
        return checked_output(parakeet_output(&transcript));
    }
    let lane = catalog_transcribe_lane(entry, backend).map_err(wire)?;
    let result = pass.single_pass(audio, cached, true)?;
    let host = cached.host.as_ref().expect("loaded speech host");
    let mut output = checked_output(parakeet_output(&result.transcript))?;
    let self_check_wall_ms = transcribe_self_check::wall_ms(state, &lane).map_err(wire)?;
    output["_measurements"] = measurement_snapshot(
        &backend.backend,
        &result,
        self_check_wall_ms,
        host.ane_shapes(),
    );
    output["_fingerprint"] = json!(backend.fingerprint);
    if let Some(frames) = result.observation {
        // Raw observation bytes are internal until completion atomically
        // stores bounded pages and publishes only their descriptors.
        output["_observation"] = json!({"lane_id":catalog::lane_id(&entry.id,&backend.backend),"fingerprint":backend.fingerprint,"valid_encoder_frames":result.output.valid_encoder_frames,"triples":base64_encode(&result.transcript_frame),"encoder_output":base64_encode(&frames.encoder_output),"decode_trace":base64_encode(&frames.decode_trace)});
    }
    Ok(output)
}

fn parakeet_output(transcript: &synapse_speech::Transcript) -> Value {
    let words = transcript
        .words
        .iter()
        .map(|w| json!({"text":w.word,"start_ms":w.start_ms as u64,"end_ms":w.end_ms as u64}))
        .collect::<Vec<_>>();
    json!({"text":transcript.text,"words":words,"no_speech":transcript.no_speech})
}

/// Loads the lane's host through its speech self-check unless one is cached
/// that passed the current one.
fn ensure_host(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    lane: &transcribe_self_check::Lane,
    cached: &mut Lane,
    background: bool,
) -> Result<(), WireOperationError> {
    let (check, _) = transcribe_self_check::key(state, lane)?;
    cached.retire_outdated(&state.runtime, &backend.lane_id(&entry.id), &check);
    if cached.host.is_some() && !background {
        return Ok(());
    }
    let existing = cached.host.take();
    // Removal finds the load by this lease until the engine has its files.
    let _lease = if existing.is_none() {
        Some(catalog_disk::begin_catalog_load(state, entry, backend)?)
    } else {
        None
    };
    let load = || {
        if let Some(host) = existing {
            return Ok(host);
        }
        #[cfg(test)]
        {
            let loader = state.runtime.media.loader.lock().unwrap().clone();
            if let Some(loader) = loader {
                return loader(&backend.lane_id(&entry.id));
            }
        }
        load_host(state, entry, backend)
    };
    let loaded = if background {
        transcribe_self_check::ensure_measured(
            state,
            lane,
            load,
            |_| {},
            |host| speed::while_installed(state, entry, backend, || parakeet::measure(host)),
        )
    } else {
        transcribe_self_check::ensure(state, lane, load, |_| {})
    };
    cached.host = Some(cached.finish_load(state, entry, backend, check, loaded)?);
    Ok(())
}

/// Checks a speech install without keeping a new host in memory. A recording
/// that reached the lane first can keep the host it already loaded.
pub(super) async fn revalidate(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
) -> Result<(), WireOperationError> {
    let lane = backend.lane_id(&entry.id);
    let check = catalog_transcribe_lane(&entry, &backend)?;
    let cache = lane_cache(&state.runtime, &lane);
    let (mut cached, permit) = loop {
        let cached = cache.clone().lock_owned().await;
        match state.runtime.execution.clone().try_acquire_owned() {
            Ok(permit) => break (cached, permit),
            Err(tokio::sync::TryAcquireError::Closed) => return Ok(()),
            Err(tokio::sync::TryAcquireError::NoPermits) => {}
        }
        // Leave the lane open to recordings and don't join the execution
        // queue ahead of a recording or search that needs the next slot.
        drop(cached);
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _pause = lane_pause::admit(&state.runtime, &lane)?;
        let _serving = lane_serving_gate(&state.runtime, &lane)
            .try_read_owned()
            .map_err(|_| {
                WireOperationError::from_stable(
                    StableError::model_loading(Some(250)),
                    "speech lane is busy; revalidation skipped",
                )
            })?;
        if !catalog_installed(&state, &entry, &backend.backend)? {
            return Ok(());
        }
        if state.runtime.lane_crashes(&lane).resting() {
            residency::finished(&state, lane);
            return Ok(());
        }
        let (key, _) = transcribe_self_check::key(&state, &check)?;
        cached.retire_outdated(&state.runtime, &lane, &key);
        let already_loaded = cached.host.is_some() || cached.asr.is_some();
        let result = if backend.asr.is_some() {
            asr::ensure_asr(&state, &entry, &backend, &mut cached, true)
        } else {
            ensure_host(&state, &entry, &backend, &check, &mut cached, true)
        };
        if !already_loaded && (cached.host.is_some() || cached.asr.is_some()) {
            cached.release(&state.runtime, &lane);
        }
        residency::finished(&state, lane);
        result
    })
    .await
    .map_err(|error| transient_model_load_error(format!("speech revalidation: {error}")))?
}

fn measurement_snapshot(
    backend: &str,
    result: &transcribe_host::TranscribeResult,
    self_check_wall_ms: Option<u64>,
    ane_shapes: Vec<Value>,
) -> Value {
    json!({
        "self_check_wall_ms":self_check_wall_ms,
        "longest_progress_interval_ms":result.timing.longest_ms(),
        "ane_shapes":if backend == "ane" {ane_shapes} else {Vec::new()},
        "peak_device_memory_bytes":if matches!(backend, "cuda" | "vulkan") {result.peak_device_memory_bytes} else {None},
        "peak_storage_buffer_bytes":if backend == "vulkan" {result.peak_storage_buffer_bytes} else {None}
    })
}

async fn observe_rerun(state: Arc<ModuleState>, owner: &str, params: Value) -> Answer<Value> {
    if !state.runtime.certify_observation {
        return Err(fault("certify_observation_disabled", None));
    }
    let owner = owner.to_owned();
    // As with a submit, the task that claims the upload also starts the one that
    // uses and deletes it, so a caller that goes away can't come in between.
    let rerun = blocking(move || {
        let input = {
            let _gate = state.runtime.media.gate.lock().expect("media gate");
            persistence::rerun_input(&state, &owner, &params)?
        };
        let (entry, backend) = select(&state, &input.lane)?;
        // This rerun returns Parakeet token ids, frame positions and
        // durations. ASR certification calls its own engine directly.
        if backend.asr.is_some() {
            return Err(unsupported("model"));
        }
        if backend.fingerprint != input.fingerprint {
            return Err(fault("object_mismatch", Some("job_id")));
        }
        // The serving guard keeps removal out after the lease is gone.
        let (guards, _lease) = {
            let _disk = state.runtime.catalog_disk.lock().expect("catalog disk");
            guard_installed(&state, &entry, &backend, &input.lane)?
        };
        let claim = {
            let _gate = state.runtime.media.gate.lock().expect("media gate");
            persistence::check_lane_capacity(&state, &input.lane)?;
            persistence::claim_rerun(&state, &input.object)?
        };
        Ok(tokio::spawn(run_rerun(
            state,
            entry,
            backend,
            input.bytes,
            claim,
            guards,
        )))
    })
    .await?;
    rerun.await.map_err(internal)?
}

async fn run_rerun(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    bytes: Vec<u8>,
    claim: persistence::RerunClaim,
    guard: AdmissionGuard,
) -> Answer<Value> {
    let lane = backend.lane_id(&entry.id);
    let mut cached = lane_cache(&state.runtime, &lane).lock_owned().await;
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let recording = decode(bytes)?;
            run(&state, &entry, &backend, &recording, &mut cached, None)
        }))
        .unwrap_or_else(|_| Err(fault("engine_crashed", None)));
        residency::finished(&state, lane);
        let _gate = state.runtime.media.gate.lock().expect("media gate");
        if let Err(error) = persistence::delete_rerun(&state, &claim.object) {
            tracing::warn!(error = %error.0,
                "the upload of a certification rerun could not be deleted; the next sweep tries again");
        }
        result
    })
    .await
    .map_err(internal)?
}

fn checked_output(output: Value) -> Answer<Value> {
    let typed: cortexkit_role_media::jobs::TranscribeOutput = parse(output.clone(), "output")?;
    cortexkit_role_media::jobs::check_transcribe_output(&typed)
        .map_err(|_| fault("engine_empty_result", None))?;
    Ok(output)
}

/// Directory for a worker's IPC endpoint, shared by embedding, reranking and
/// transcription workers. Unix socket paths must fit `sun_path` (104 bytes on
/// macOS, 108 on Linux), so this stays a short runtime directory rather than
/// the module's data folder, whose depth depends on the user's home path.
pub(crate) fn worker_runtime_dir(spec: &StoredModelConfig) -> PathBuf {
    spec.worker_runtime_dir
        .clone()
        .or_else(|| env::var_os(worker_runtime_dir_env_var(&spec.engine)).map(PathBuf::from))
        .unwrap_or_else(synapse_core::default_worker_runtime_dir)
}

struct TranscribeRuntimeConfig {
    runtime: RuntimeConfig,
    _model: LocatedAsset,
    _config: Option<LocatedAsset>,
}

fn transcribe_runtime_config(
    spec: &StoredModelConfig,
    cache: &ModelCache,
    microllm_max_tokens: u32,
) -> Result<TranscribeRuntimeConfig, WireOperationError> {
    let model = locator_path(&spec.model_locator, cache)?;
    let config = spec
        .config_locator
        .as_ref()
        .map(|locator| locator_path(locator, cache))
        .transpose()?;
    let mut runtime = model_runtime_config(spec, &model.path, cache.root(), microllm_max_tokens);
    if let Some(config) = &config {
        runtime.values.insert(
            "config_path".into(),
            config.path.to_string_lossy().into_owned(),
        );
    }
    // Hold both cache leases until the engine has opened the files.
    Ok(TranscribeRuntimeConfig {
        runtime,
        _model: model,
        _config: config,
    })
}

/// What every speech worker is started with. Its crashes count for the lane:
/// a host ends with a load or self-check that fails in it, and a count of its own
/// would end there too.
pub(super) fn worker_config(
    runtime: &RuntimeState,
    lane: &str,
    binary: PathBuf,
    runtime_dir: PathBuf,
) -> worker_host::WorkerHostConfig {
    let mut config = worker_host::WorkerHostConfig::new(binary, runtime_dir);
    config.model_id = Some(lane.into());
    config.catalog_lane = Some(lane.into());
    config.lane_crashes = runtime.lane_crashes(lane);
    config.findings_changed = Some(runtime.findings_changed.clone());
    config.worker_forward_lines_per_sec = runtime.log.worker_forward_lines_per_sec;
    config
}

fn load_host(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Result<transcribe_host::TranscribeHost, transcribe_host::TranscribeHostError> {
    use transcribe_host::{
        ObservationMode, TranscribeHost, TranscribeHostError, TranscribeProfile,
    };
    let err = |e: WireOperationError| {
        if e.code == "download_failed" {
            TranscribeHostError::StorageFull(e.message)
        } else {
            TranscribeHostError::Profile(e.message)
        }
    };
    let spec = {
        let preparation = catalog_disk::catalog_preparation_lock(&state.runtime, &entry.id);
        let _preparation = catalog_disk::hold_preparation(&preparation);
        catalog_profile_lane_spec(
            state,
            entry,
            backend,
            backend.profile.as_deref().unwrap_or(""),
            true,
        )
        .map_err(err)?
    };
    let config =
        transcribe_runtime_config(&spec, &state.model_cache, state.runtime.microllm_max_tokens)
            .map_err(err)?;
    let artifact = ValidatedArtifact {
        digest: spec.artifact_digest.clone(),
        format: spec.artifact_format.clone(),
    };
    let profile = TranscribeProfile::pinned(backend.profile.as_deref().unwrap_or(""))?;
    let mode = if state.runtime.certify_observation {
        ObservationMode::Certification
    } else {
        ObservationMode::Serving
    };
    if backend.backend == "metal" {
        return TranscribeHost::load_metal(profile, &artifact, &config.runtime, mode);
    }
    let binary = spec
        .worker_bin
        .clone()
        .or_else(|| env::var_os(worker_binary_env_var(&spec.engine)).map(PathBuf::from))
        .or_else(|| resolve_worker_binary_sibling(&spec.engine))
        .ok_or_else(|| TranscribeHostError::Profile("worker binary unavailable".into()))?;
    let lane = backend.lane_id(&entry.id);
    let mut worker = worker_config(&state.runtime, &lane, binary, worker_runtime_dir(&spec));
    worker.worker_id = format!("synapse-{}-{lane}", spec.engine);
    worker.engine_identity = Some(spec.engine_identity.clone());
    #[cfg(unix)]
    if backend.backend == "ane" {
        let supervisor = direct_ane_supervisor(&state.runtime, &spec.engine)
            .map_err(err)?
            .ok_or_else(|| TranscribeHostError::Profile("ANE supervisor unavailable".into()))?;
        return TranscribeHost::load_ane(
            profile,
            worker,
            supervisor,
            &artifact,
            &config.runtime,
            mode,
        );
    }
    TranscribeHost::load_worker(profile, worker, &artifact, &config.runtime, mode)
}

fn lane_cache(runtime: &RuntimeState, lane: &str) -> Arc<tokio::sync::Mutex<Lane>> {
    runtime
        .media
        .lanes
        .lock()
        .expect("media lanes")
        .entry(lane.into())
        .or_default()
        .clone()
}

pub(super) async fn certify_counters(
    runtime: &RuntimeState,
) -> Vec<(String, Option<transcribe_host::CertifyCounter>)> {
    let lanes = runtime.media.lanes.lock().expect("media lanes").clone();
    let mut counters = Vec::new();
    for (id, lane) in lanes {
        // Job status may become terminal just before the task releases its lane.
        if let Some(host) = &lane.lock().await.host {
            counters.push((id, host.certify_counter()));
        }
    }
    counters
}

fn quarantined(runtime: &RuntimeState, lane: &str, retry: u64) -> Fault {
    let mut e = fault("engine_crashed", None);
    e.0["detail"]["lane_id"] = json!(lane);
    e.0["detail"]["quarantined"] = json!(true);
    e.0["detail"]["retry_after_ms"] = json!(retry);
    e.because(causes::model_resting(
        Some(causes::Model::for_lane(runtime, lane)),
        Some(now_ms().saturating_add(retry)),
    ))
}

/// A failure of the lane's engine as its caller gets it. If it was the crash that
/// sent the worker to rest, the answer says so.
fn engine_fault(runtime: &RuntimeState, lane: &str, error: WireOperationError) -> Fault {
    match runtime.lane_crashes(lane).rest_ms() {
        Some(retry) => quarantined(runtime, lane, retry),
        None => wire(error),
    }
}

impl Lane {
    /// Ends a load of the lane's engine. A failure that may pass is remembered, so
    /// that submits refuse until then. So is a full disk: each attempt converts
    /// the model anew.
    fn finish_load<T>(
        &mut self,
        state: &ModuleState,
        entry: &catalog::CatalogEntry,
        backend: &catalog::CatalogBackend,
        check: String,
        loaded: Result<T, WireOperationError>,
    ) -> Result<T, WireOperationError> {
        if let Err(error) = &loaded {
            distrust_files(state, entry, backend, error);
        }
        match &loaded {
            Ok(_) => {
                self.passed = Some(check);
                self.retry = None;
            }
            Err(error) if matches!(error.code.as_str(), "engine_crashed" | "download_failed") => {
                let delay = error.retry_after_ms.unwrap_or(1000);
                self.retry = Some((
                    Instant::now() + Duration::from_millis(delay),
                    wire(error.clone()),
                ));
            }
            Err(_) => {}
        }
        loaded
    }

    /// Retires an engine whose self-check no longer counts, for example because
    /// the GPU has a new driver, so that the next load runs the check again.
    fn retire_outdated(&mut self, runtime: &RuntimeState, id: &str, check: &str) {
        if self.passed.as_deref().is_none_or(|passed| passed == check) {
            return;
        }
        tracing::info!(target: "lifecycle", lane_id = %id, "speech engine needs a new self-check");
        self.release(runtime, id);
    }

    /// Unloads the lane's engine to load one again. An engine that doesn't end
    /// cleanly is dropped all the same, so it can't fail the work that waits.
    fn release(&mut self, runtime: &RuntimeState, id: &str) {
        forget_engine(runtime, id);
        if let Err(error) = self.retire() {
            tracing::warn!(target: "lifecycle", lane_id = %id, code = %error.code, error = %error.message, "speech engine shutdown failed");
        }
    }

    fn retire(&mut self) -> Result<(), WireOperationError> {
        self.passed = None;
        if let Some(mut host) = self.host.take() {
            host.unload()
                .map_err(|e| transient_model_load_error(e.to_string()))?;
        }
        if let Some(mut host) = self.asr.take() {
            host.unload()?;
        }
        if let Some(host) = self.page.take() {
            host.unload()?;
        }
        self.retry = None;
        Ok(())
    }
}

/// `held` stays alive until every blocking unload has finished, so a caller's
/// lane guards outlive it even if the caller stops waiting.
pub(super) async fn unload<G: Send + Sync + 'static>(
    runtime: &RuntimeState,
    model: Option<&str>,
    neural_only: bool,
    held: G,
) -> Result<(), WireOperationError> {
    let held = Arc::new(held);
    let lanes = runtime
        .media
        .lanes
        .lock()
        .expect("media lanes")
        .iter()
        .filter(|(id, _)| {
            let matches = model.is_none_or(|model| {
                model == id.as_str()
                    || runtime
                        .release_catalog
                        .resolve_reserved(model)
                        .is_some_and(|(e, b)| b.is_none() && id.starts_with(&format!("{}-", e.id)))
            });
            matches && (!neural_only || id.ends_with("-ane"))
        })
        .map(|(id, lane)| (id.clone(), lane.clone()))
        .collect::<Vec<_>>();
    for (id, lane) in lanes {
        let mut lane = lane.lock_owned().await;
        forget_engine(runtime, &id);
        // Somebody asked for this unload, so the next load is tried at once.
        runtime.end_lane_rest(&id);
        let held = held.clone();
        // The blocking task owns the lane guard. If this future is dropped (a
        // pause deadline, resume or cancelled caller), the lane stays locked
        // until the old host has retired, so no new host can load beside it.
        tokio::task::spawn_blocking(move || {
            let _held = held;
            lane.retire()
        })
        .await
        .map_err(|e| transient_model_load_error(e.to_string()))??;
    }
    Ok(())
}
