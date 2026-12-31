use super::*;

const SYNAPSE_EMBED_PROFILE_ENV: &str = "SYNAPSE_EMBED_PROFILE";

pub(crate) fn embedding_profile_enabled() -> bool {
    env::var_os(SYNAPSE_EMBED_PROFILE_ENV).is_some_and(|value| value.to_string_lossy() != "0")
}

pub(crate) fn ane_lane_timing(stage: &str, model_id: &str, job_id: Option<&str>, started: Instant) {
    if let Some(dir) = env::var_os("SYNAPSE_ANE_PROFILE_DIR") {
        use std::io::Write;
        let record = json!({"stage":stage, "model_id":model_id, "job_id":job_id,
            "ms":started.elapsed().as_secs_f64()*1000.0, "unix_us":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_micros()});
        let path = PathBuf::from(dir).join(format!("module-{}.jsonl", std::process::id()));
        if let Ok(mut file) = fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = file.write_all(format!("{record}\n").as_bytes());
        }
    }
}

pub(crate) fn packed_lane_enabled(runtime: &RuntimeState, model: &EmbeddingModel) -> bool {
    runtime.ane_direct.tight_packing
        && model.model_id == "qwen3-embedding-0.6b-ane"
        && model.task == ModelTask::Embed
        && is_direct_ane(model)
        && resolved_catalog_lane(runtime, &model.model_id)
            .is_some_and(|(_, backend)| model.fingerprint.0 == backend.fingerprint)
}

pub(crate) fn start_packed_preparation(runtime: &Arc<RuntimeState>, model: &Arc<EmbeddingModel>) {
    #[cfg(unix)]
    if packed_lane_enabled(runtime, model) {
        let telemetry = &runtime.activity_telemetry;
        {
            let mut preparations = telemetry.packed_preparations.lock().expect("preparations");
            if preparations
                .get(&model.model_id)
                .is_none_or(|p| !p.model.ptr_eq(&Arc::downgrade(model)))
            {
                preparations.insert(
                    model.model_id.clone(),
                    Arc::new(PackedPreparation {
                        runtime: Arc::downgrade(runtime),
                        model: Arc::downgrade(model),
                        executor: tokio::runtime::Handle::current(),
                        state: Mutex::new(PackedPreparationState::default()),
                    }),
                );
            }
        }
        telemetry.prepare_when_idle(&model.model_id);
    }
    #[cfg(not(unix))]
    let _ = (runtime, model);
}

pub(crate) async fn acquire_execution_permit(
    runtime: &RuntimeState,
    class: QueueClass,
    deadline: Option<tokio::time::Instant>,
) -> Result<InlineExecutionPermit, WireOperationError> {
    acquire_execution_permit_from(
        runtime.execution.clone(),
        &runtime.execution_turnstile,
        class,
        Arc::clone(&runtime.execution_stats),
        deadline,
    )
    .await
}

/// Hands a direct-ANE serving task the module's execution permits, which it
/// takes per inference exchange once it holds the worker stream (see
/// `lane_serving_gate` for the lock order).
#[cfg(unix)]
pub(crate) fn direct_ane_permit_source(
    runtime: &RuntimeState,
    class: QueueClass,
) -> worker_host::ane_residency::PermitSource {
    use worker_host::ane_residency::{AneResidencyError, ExchangePermit};
    let execution = runtime.execution.clone();
    let turnstile = Arc::clone(&runtime.execution_turnstile);
    let stats = Arc::clone(&runtime.execution_stats);
    Arc::new(move |deadline| {
        let execution = execution.clone();
        let turnstile = Arc::clone(&turnstile);
        let stats = Arc::clone(&stats);
        Box::pin(async move {
            acquire_execution_permit_from(execution, &turnstile, class, stats, deadline)
                .await
                .map(|permit| Box::new(permit) as ExchangePermit)
                .map_err(|error| {
                    if error.code == "deadline_exceeded" {
                        AneResidencyError::DeadlineExceeded
                    } else {
                        AneResidencyError::PermitUnavailable(error.message)
                    }
                })
        })
    })
}

/// A caller that waits for an execution permit. It stops counting when it gets
/// one, gives up, or goes away.
struct Waiter<'a>(&'a Mutex<InlineExecutionStats>);

impl<'a> Waiter<'a> {
    fn join(stats: &'a Mutex<InlineExecutionStats>) -> Self {
        if let Ok(mut stats) = stats.lock() {
            stats.waiters = stats.waiters.saturating_add(1);
        }
        Self(stats)
    }
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        if let Ok(mut stats) = self.0.lock() {
            stats.waiters = stats.waiters.saturating_sub(1);
        }
    }
}

async fn acquire_execution_permit_from(
    execution: Arc<Semaphore>,
    turnstile: &Turnstile,
    class: QueueClass,
    execution_stats: Arc<Mutex<InlineExecutionStats>>,
    deadline: Option<tokio::time::Instant>,
) -> Result<InlineExecutionPermit, WireOperationError> {
    let waiter = Waiter::join(&execution_stats);
    let started = Instant::now();
    let acquired = turnstile.wait(class, execution.acquire_owned());
    let permit_result = match deadline {
        Some(deadline) => {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            tokio::time::timeout(remaining, acquired).await
        }
        None => Ok(acquired.await),
    };
    drop(waiter);
    let wait_ms = started.elapsed().as_secs_f64() * 1_000.0;
    match permit_result {
        Ok(Ok(permit)) => {
            let mut stats = execution_stats.lock().map_err(|_| {
                WireOperationError::from_stable(
                    StableError::queue_full(Some(100)),
                    "inline execution statistics are unavailable",
                )
            })?;
            stats.in_flight = stats.in_flight.saturating_add(1);
            if stats.wait_samples_ms.len() == EXECUTION_WAIT_SAMPLE_LIMIT {
                stats.wait_samples_ms.pop_front();
            }
            stats.wait_samples_ms.push_back(wait_ms);
            Ok(InlineExecutionPermit {
                _permit: permit,
                stats: Arc::clone(&execution_stats),
            })
        }
        Err(_) => Err(WireOperationError::from_stable(
            StableError::deadline_exceeded(),
            "deadline exceeded waiting for inline execution permit",
        )
        .because(causes::took_too_long())),
        Ok(Err(_)) => Err(WireOperationError::from_stable(
            StableError::queue_full(Some(100)),
            "inline embedding executor is closed",
        )),
    }
}

pub(crate) fn execution_wait_percentile(stats: &InlineExecutionStats, quantile: f64) -> f64 {
    if stats.wait_samples_ms.is_empty() {
        return 0.0;
    }
    let mut samples = stats.wait_samples_ms.iter().copied().collect::<Vec<_>>();
    samples.sort_by(f64::total_cmp);
    let index = ((samples.len() as f64 * quantile).ceil() as usize)
        .saturating_sub(1)
        .min(samples.len() - 1);
    samples[index]
}

/// Refuse a result that holds NaN or infinity, from whichever engine. JSON has no
/// form for them, so a caller would store a vector with `null` in it.
pub(crate) fn require_numbers<'a>(
    model_id: &str,
    values: impl IntoIterator<Item = &'a f32>,
) -> Result<(), WireOperationError> {
    if values.into_iter().all(|value| value.is_finite()) {
        return Ok(());
    }
    tracing::error!(target: "catalog", model = model_id, "the engine returned a value that is not a number");
    Err(WireOperationError::from_stable(
        StableError::engine_crashed(None),
        format!("model '{model_id}' returned a value that is not a number"),
    ))
}

pub(crate) async fn execute_embedding(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    batch: TokenBatch,
    class: QueueClass,
    deadline: Option<tokio::time::Instant>,
    job_id: Option<&str>,
) -> Result<Vectors, WireOperationError> {
    execute_embedding_with_catalog_guard(runtime, model, batch, class, deadline, job_id, None).await
}

pub(crate) fn is_direct_ane(model: &EmbeddingModel) -> bool {
    #[cfg(unix)]
    {
        matches!(model.backend, EmbedBackend::DirectAne(_))
    }
    #[cfg(not(unix))]
    {
        let _ = model;
        false
    }
}

/// Takes a model's serving-gate guard (or reuses a self-check's held one) and,
/// for a catalog lane's engine that serves one call at a time, the lane execution
/// lock. A text generation takes that lock on a startup model too: it is the
/// longest call there is, and a second one waiting for the same worker must not
/// hold a permit that another model could use. Both come before the execution
/// permit; see `lane_serving_gate`.
pub(crate) async fn lane_execution_guards(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    catalog_lane: bool,
    held_guard: Option<HeldLaneGate>,
    class: QueueClass,
    deadline: Option<tokio::time::Instant>,
) -> Result<(LaneServingGuard, Option<tokio::sync::OwnedMutexGuard<()>>), WireOperationError> {
    let serving = match held_guard {
        Some(held) => LaneServingGuard::Exclusive(held),
        None => acquire_lane_serving(runtime, &model.model_id, deadline).await?,
    };
    let one_at_a_time = (catalog_lane || model.task == ModelTask::Generate)
        && !matches!(model.backend, EmbedBackend::Cpu(_));
    let execution = if one_at_a_time && !is_direct_ane(model) {
        Some(acquire_lane_execution(runtime, &model.model_id, class, deadline).await?)
    } else {
        None
    };
    Ok((serving, execution))
}

/// Direct-ANE takes its permit per inference exchange, after the worker
/// stream, so a request waiting behind a shape compile holds none. The
/// processor host keeps its own permits. Other engines take one here.
pub(crate) async fn upfront_execution_permit(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    class: QueueClass,
    deadline: Option<tokio::time::Instant>,
) -> Result<Option<InlineExecutionPermit>, WireOperationError> {
    // The processor host has one independent permit per dedicated thread.
    // A shared accelerator permit would let bulk inference block a query.
    if is_direct_ane(model) || matches!(model.backend, EmbedBackend::Cpu(_)) {
        Ok(None)
    } else {
        acquire_execution_permit(runtime, class, deadline)
            .await
            .map(Some)
    }
}

// Dropping the caller's JoinHandle leaves the task reading the worker's reply
// running. Never abort that task after dispatch: it must drain the entire reply
// before releasing the shared connection, or the next request could consume it.
// In-process Metal calls use the same bound: started GPU work cannot be
// cancelled, so it finishes inside its blocking task, which keeps the execution
// permit and lane guards until the engine returns.
pub(crate) async fn await_worker_completion<T>(
    handle: tokio::task::JoinHandle<Result<T, EngineError>>,
    deadline: Option<tokio::time::Instant>,
    catalog_lane: Option<&str>,
) -> Result<T, WireOperationError> {
    let expired = || {
        WireOperationError::from_stable(
            StableError::deadline_exceeded(),
            "caller deadline expired; started engine work continues draining",
        )
        .because(causes::took_too_long())
    };
    let joined = match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline, handle)
            .await
            .map_err(|_| expired())?,
        None => handle.await,
    };
    if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
        return Err(expired());
    }
    joined
        .map_err(|error| {
            WireOperationError::from_stable(
                StableError::engine_crashed(Some(100)),
                format!("engine owner join failed: {error}"),
            )
        })?
        .map_err(|error| worker_error_to_wire(error, catalog_lane))
}

pub(crate) fn worker_dispatch_deadline(
    deadline: Option<tokio::time::Instant>,
) -> Result<(), EngineError> {
    if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
        return Err(EngineError {
            stage: EngineErrorStage::Inference,
            risk_class: synapse_core::EngineRiskClass::AbortSafe,
            message: "caller deadline expired before worker dispatch".into(),
            retry_after_ms: None,
            safe_to_retry_same_request: true,
        });
    }
    Ok(())
}
