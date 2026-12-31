use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct AdmissionRefusalCounter {
    count: u64,
    last_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct AdmissionTelemetrySnapshot {
    refusals: BTreeMap<String, AdmissionRefusalCounter>,
    pub(crate) jobs_minted: u64,
    pub(crate) jobs_completed: u64,
    pub(crate) jobs_failed: u64,
    pub(crate) jobs_inherited: u64,
    pub(crate) jobs_open: u64,
}

#[derive(Default)]
pub(crate) struct AdmissionTelemetry {
    jobs_minted: AtomicU64,
    jobs_completed: AtomicU64,
    jobs_failed: AtomicU64,
    jobs_inherited: AtomicU64,
    refusals: Mutex<BTreeMap<String, AdmissionRefusalCounter>>,
}

impl AdmissionTelemetry {
    pub(crate) fn record_refusal(&self, reason: &str) {
        if let Ok(mut refusals) = self.refusals.lock() {
            let counter = refusals
                .entry(reason.to_string())
                .or_insert(AdmissionRefusalCounter {
                    count: 0,
                    last_at_ms: 0,
                });
            counter.count = counter.count.saturating_add(1);
            counter.last_at_ms = now_ms();
        }
    }

    pub(crate) fn record_job_minted(&self) {
        self.jobs_minted.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_job_completed(&self) {
        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_job_failed(&self) {
        self.jobs_failed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_jobs_failed(&self, count: u64) {
        self.jobs_failed.fetch_add(count, Ordering::Relaxed);
    }

    pub(crate) fn record_jobs_inherited(&self, count: u64) {
        self.jobs_inherited.fetch_add(count, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> AdmissionTelemetrySnapshot {
        let jobs_minted = self.jobs_minted.load(Ordering::Relaxed);
        let jobs_completed = self.jobs_completed.load(Ordering::Relaxed);
        let jobs_failed = self.jobs_failed.load(Ordering::Relaxed);
        let jobs_inherited = self.jobs_inherited.load(Ordering::Relaxed);
        let jobs_open = jobs_minted
            .saturating_add(jobs_inherited)
            .saturating_sub(jobs_completed)
            .saturating_sub(jobs_failed);
        AdmissionTelemetrySnapshot {
            refusals: self
                .refusals
                .lock()
                .map(|refusals| refusals.clone())
                .unwrap_or_default(),
            jobs_minted,
            jobs_completed,
            jobs_failed,
            jobs_inherited,
            jobs_open,
        }
    }
}

impl ActivityTelemetry {
    #[cfg(unix)]
    pub(crate) fn prepare_when_idle(self: &Arc<Self>, model_id: &str) {
        if self
            .by_model
            .lock()
            .expect("activity")
            .contains_key(model_id)
        {
            return;
        }
        let Some(preparation) = self
            .packed_preparations
            .lock()
            .expect("preparations")
            .get(model_id)
            .cloned()
        else {
            return;
        };
        {
            let mut state = preparation.state.lock().expect("preparation state");
            if state.finished {
                return;
            }
            if state.running {
                // An idle transition during compilation must not lose a deferred retry.
                state.retry = true;
                return;
            }
            state.running = true;
        }
        let telemetry = self.clone();
        let model_id = model_id.to_string();
        let executor = preparation.executor.clone();
        executor.spawn(async move {
            let mut prepared = false;
            if let (Some(runtime), Some(model)) =
                (preparation.runtime.upgrade(), preparation.model.upgrade())
            {
                let pause_guard = lane_pause::admit(&runtime, &model_id);
                let current = pause_guard.is_ok() && model_slot_snapshot(&runtime, &model_id).is_some_and(|slot| {
                    matches!(slot.state, ModelRuntimeState::Ready)
                        && slot.loaded.is_some_and(|loaded| Arc::ptr_eq(&loaded, &model))
                });
                // A shared serving guard prevents unload without blocking new
                // requests on the lifecycle gate. Their own deadlines then bound
                // the worker-stream wait and report shape_compiling during a compile.
                if current && !telemetry.by_model.lock().expect("activity").contains_key(&model_id) {
                    if let Ok(_gate) = lane_serving_gate(&runtime, &model_id).try_read_owned() {
                        if let EmbedBackend::DirectAne(engine) = &model.backend {
                            match engine.serving.prepare_packed().await {
                                Ok(qualified) => prepared = qualified,
                                Err(error) => tracing::warn!(model_id, %error, "packed preparation deferred; serving standalone"),
                            }
                        }
                    }
                }
            }
            let retry = {
                let mut state = preparation.state.lock().expect("preparation state");
                state.running = false;
                state.finished = prepared;
                std::mem::take(&mut state.retry) && !prepared
            };
            if retry {
                telemetry.prepare_when_idle(&model_id);
            }
        });
    }

    pub(crate) fn begin(self: &Arc<Self>, model_id: &str) -> ActivityGuard {
        if let Ok(mut by_model) = self.by_model.lock() {
            let count = by_model.entry(model_id.to_string()).or_default();
            *count = count.saturating_add(1);
        }
        ActivityGuard {
            telemetry: Arc::clone(self),
            model_id: model_id.to_string(),
        }
    }

    pub(crate) fn record_completed_tokens(&self, tokens: u64) {
        self.completed_tokens.fetch_add(tokens, Ordering::Relaxed);
    }

    pub(crate) fn next_inline_job_id(&self, module_generation: u64) -> String {
        let sequence = self.inline_sequence.fetch_add(1, Ordering::Relaxed);
        format!("inline-{module_generation}-{sequence}")
    }
}

pub(crate) struct ActivityGuard {
    telemetry: Arc<ActivityTelemetry>,
    model_id: String,
}

impl Drop for ActivityGuard {
    fn drop(&mut self) {
        let mut idle = false;
        if let Ok(mut by_model) = self.telemetry.by_model.lock() {
            let remove = by_model.get_mut(&self.model_id).is_some_and(|count| {
                *count = count.saturating_sub(1);
                *count == 0
            });
            if remove {
                by_model.remove(&self.model_id);
                idle = true;
            }
        }
        #[cfg(unix)]
        if idle {
            self.telemetry.prepare_when_idle(&self.model_id);
        }
        #[cfg(not(unix))]
        let _ = idle;
    }
}

impl RuntimeState {
    pub(crate) fn admit_inline_until(
        &self,
        model_id: &str,
        job_id: Option<&str>,
        queue_class: QueueClass,
        request_bytes: u64,
        deadline: tokio::time::Instant,
        max_queue_ms: Option<u64>,
    ) -> Result<InlineAdmission, WireOperationError> {
        let mut admission = self.admit_inline(
            model_id,
            job_id,
            queue_class,
            request_bytes,
            Some(remaining_request_ms(deadline)),
            max_queue_ms,
        )?;
        // Admission accounts in whole milliseconds, but execution must retain
        // the original timer rather than shorten or restart the request budget.
        admission.deadline = deadline;
        Ok(admission)
    }

    pub(crate) fn admit_inline(
        &self,
        model_id: &str,
        job_id: Option<&str>,
        queue_class: QueueClass,
        request_bytes: u64,
        deadline_ms: Option<u64>,
        max_queue_ms: Option<u64>,
    ) -> Result<InlineAdmission, WireOperationError> {
        let clock = SystemClock;
        let now = clock.now_ms();
        let request_budget_ms = deadline_ms.unwrap_or(self.inline.deadline_ms);
        let deadline_at = Some(now.saturating_add(request_budget_ms));
        let deadline = tokio::time::Instant::now() + Duration::from_millis(request_budget_ms);
        let max_queue_ms = max_queue_ms.unwrap_or(self.inline.max_queue_ms);
        let processor = resolved_catalog_lane(self, model_id)
            .is_some_and(|(_, backend)| backend.engine == cpu_host::ENGINE);
        let predicted_start_delay_ms = if !processor && self.execution.available_permits() == 0 {
            self.inline.estimated_execution_ms
        } else {
            0
        };
        let mut scheduler = self.scheduler.lock().map_err(|_| {
            WireOperationError::from_stable(
                StableError::queue_full(Some(100)),
                "inline scheduler state is unavailable",
            )
        })?;
        let lane = LaneBudgetSnapshot {
            queued_bytes: 0,
            in_flight_bytes: scheduler.in_flight_bytes,
            byte_budget: self.inline.byte_budget,
            predicted_start_delay_ms,
        };
        match synapse_core::decide_admission(
            &clock,
            &AdmissionRequest {
                queue_class,
                deadline_ms: deadline_at,
                max_queue_ms,
                request_bytes,
                estimated_execution_ms: self.inline.estimated_execution_ms,
            },
            &lane,
        ) {
            AdmissionDecision::Accept(_) => {
                scheduler.in_flight_bytes = scheduler.in_flight_bytes.saturating_add(request_bytes);
                if let Some(job_id) = job_id {
                    log_job_admitted(model_id, job_id);
                }
                Ok(InlineAdmission {
                    scheduler: Arc::clone(&self.scheduler),
                    request_bytes,
                    deadline,
                })
            }
            AdmissionDecision::Reject(rejection) => {
                let code = rejection.error.code;
                let error = WireOperationError::from_stable(rejection.error, rejection.reason);
                let error = match code {
                    synapse_core::StableErrorCode::QueueFull
                        if request_bytes <= lane.byte_budget =>
                    {
                        error.because(causes::busy())
                    }
                    synapse_core::StableErrorCode::DeadlineExceeded => {
                        error.because(causes::took_too_long())
                    }
                    _ => error,
                };
                record_admission_refusal(self, model_id, job_id, &error.code);
                Err(error)
            }
        }
    }
}

pub(crate) fn start_perf_sampler(state: Arc<ModuleState>) -> Option<tokio::task::JoinHandle<()>> {
    let interval_secs = state.runtime.log.perf_interval_secs;
    if interval_secs == 0 {
        return None;
    }
    Some(tokio::spawn(async move {
        let interval = Duration::from_secs(interval_secs);
        loop {
            tokio::time::sleep(interval).await;
            emit_activity_sample(&state, interval_secs).await;
        }
    }))
}

async fn emit_activity_sample(state: &ModuleState, interval_secs: u64) {
    let (in_flight, waiters) = state
        .runtime
        .execution_stats
        .lock()
        .map(|stats| (stats.in_flight, stats.waiters))
        .unwrap_or_default();
    let completed_tokens = state
        .runtime
        .activity_telemetry
        .completed_tokens
        .swap(0, Ordering::Relaxed);
    if in_flight == 0 {
        tracing::debug!(target: "perf", "activity idle");
        return;
    }
    let by_model = state
        .runtime
        .activity_telemetry
        .by_model
        .lock()
        .map(|counts| {
            counts
                .iter()
                .map(|(model_id, count)| format!("{model_id}:{count}"))
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_default();
    let workers = state
        .runtime
        .loaded_models()
        .into_iter()
        .filter_map(|model| match &model.backend {
            EmbedBackend::Worker(engine) => Some((model.model_id.clone(), Arc::clone(engine))),
            #[cfg(unix)]
            EmbedBackend::DirectAne(_) => None,
            #[cfg(feature = "test-support")]
            EmbedBackend::TestDeterministic(_) => None,
            EmbedBackend::Owned(_) | EmbedBackend::Cpu(_) => None,
        })
        .collect::<Vec<_>>();
    let worker_rss_mb = tokio::task::spawn_blocking(move || {
        workers
            .into_iter()
            .filter_map(|(model_id, engine)| {
                let engine = engine.try_lock().ok()?;
                let ping = engine.ping().ok()?;
                Some(format!("{model_id}:{}", ping.rss_mb))
            })
            .collect::<Vec<_>>()
            .join(",")
    })
    .await
    .unwrap_or_default();
    let tokens_per_s = if interval_secs == 0 {
        0.0
    } else {
        completed_tokens as f64 / interval_secs as f64
    };
    let queue_depth = waiters;
    tracing::debug!(
        target: "perf",
        in_flight,
        by_model,
        tokens_per_s = format_args!("{tokens_per_s:.3}"),
        queue_depth,
        waiters,
        worker_rss_mb,
        "activity"
    );
}

pub(crate) fn record_admission_refusal(
    runtime: &RuntimeState,
    model_id: &str,
    job_id: Option<&str>,
    reason: &str,
) {
    runtime.admission_telemetry.record_refusal(reason);
    if let Some(job_id) = job_id {
        tracing::warn!(
            target: "admission",
            model_id,
            job_id,
            reason,
            "job refused"
        );
    } else {
        tracing::warn!(target: "admission", model_id, reason, "job refused");
    }
}

pub(crate) fn log_job_admitted(model_id: &str, job_id: &str) {
    tracing::debug!(target: "admission", model_id, job_id, "job admitted");
}

pub(crate) fn log_job_done(
    model_id: &str,
    job_id: &str,
    lane: &str,
    tokens: u64,
    started: Instant,
) {
    let wall_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    tracing::info!(
        target: "perf",
        model_id,
        job_id,
        lane,
        tokens,
        wall_ms,
        "job done"
    );
}

pub(crate) fn log_job_failed(model_id: &str, job_id: &str, lane: &str, code: &str, wall_ms: u64) {
    tracing::info!(target: "perf", model_id, job_id, lane, code, wall_ms, "job failed");
}

pub(crate) fn failed_admitted_outcome(
    state: &ModuleState,
    model: &EmbeddingModel,
    job_id: &str,
    started: Instant,
    error: WireOperationError,
) -> HandlerOutcome {
    log_job_failed(
        &model.model_id,
        job_id,
        execution_lane(model),
        &error.code,
        started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
    );
    result_outcome(error_payload(state, error))
}

/// Report admission capacity plus process-local `{ refusals: { reason: { count,
/// last_at_ms } }, jobs_minted, jobs_completed, jobs_failed, jobs_inherited, jobs_open }`
/// counters. Refusal keys use stable identifiers from
/// the admission protocol so clients can rely on the same keys across releases.
pub(crate) async fn admission_status(state: Arc<ModuleState>) -> HandlerOutcome {
    let scheduler = match state.runtime.scheduler.lock() {
        Ok(scheduler) => scheduler,
        Err(_) => {
            return result_outcome(error_payload(
                &state,
                WireOperationError::from_stable(
                    StableError::queue_full(Some(100)),
                    "inline scheduler state is unavailable",
                ),
            ))
        }
    };
    let predicted_start_delay_ms = if state.runtime.execution.available_permits() == 0 {
        state.runtime.inline.estimated_execution_ms
    } else {
        0
    };
    let execution_stats = match state.runtime.execution_stats.lock() {
        Ok(stats) => stats,
        Err(_) => {
            return result_outcome(error_payload(
                &state,
                WireOperationError::from_stable(
                    StableError::queue_full(Some(100)),
                    "inline execution statistics are unavailable",
                ),
            ))
        }
    };
    let execution_waiters = execution_stats.waiters;
    let execution_in_flight = execution_stats.in_flight;
    let execution_wait_p50_ms = execution_wait_percentile(&execution_stats, 0.50);
    let execution_wait_p95_ms = execution_wait_percentile(&execution_stats, 0.95);
    let mut lanes = state
        .runtime
        .loaded_models()
        .into_iter()
        .map(|model| {
            json!({
                "model_id": model.model_id,
                "fingerprint": model.fingerprint,
                "meeting_deadlines": predicted_start_delay_ms <= state.runtime.inline.max_queue_ms,
                "p50_start_delay_ms": predicted_start_delay_ms,
                "execution_waiters": execution_waiters,
                "inline_in_flight_executions": execution_in_flight,
                "execution_wait_p50_ms": execution_wait_p50_ms,
                "execution_wait_p95_ms": execution_wait_p95_ms,
                "certified": false,
            })
        })
        .collect::<Vec<_>>();
    for row in &mut lanes {
        let id = row["model_id"].as_str().unwrap_or("").to_string();
        if resolved_catalog_lane(&state.runtime, &id).is_some() {
            if let Err(e) = catalog_list_row(&state, row) {
                return result_outcome(error_payload(&state, e));
            }
            row["certification_required"] = json!(false);
            row["certification_status"] = json!("not_required");
        }
    }
    let catalog_lanes =
        match Installed::read(&state).and_then(|installed| inventory(&state, &installed, false)) {
            Ok(models) => models.len(),
            Err(error) => return result_outcome(error_payload(&state, error)),
        };
    let telemetry = state.runtime.admission_telemetry.snapshot();
    result_outcome(json!({
        "module_generation": state.module_generation,
        "machine_profile_hash": state.machine_profile_hash,
        "inline_in_flight_bytes": scheduler.in_flight_bytes,
        "execution_waiters": execution_waiters,
        "inline_in_flight_executions": execution_in_flight,
        "execution_wait_p50_ms": execution_wait_p50_ms,
        "execution_wait_p95_ms": execution_wait_p95_ms,
        "refusals": telemetry.refusals,
        "jobs_minted": telemetry.jobs_minted,
        "jobs_completed": telemetry.jobs_completed,
        "jobs_failed": telemetry.jobs_failed,
        "jobs_inherited": telemetry.jobs_inherited,
        "jobs_open": telemetry.jobs_open,
        "lanes": lanes,
        "catalog_lanes": catalog_lanes,
        "certified_lanes": 0,
    }))
}
