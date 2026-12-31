use super::*;

/// What callers may ask about a loaded model without waiting for its engine.
///
/// The engine's mutex is held for the whole of a request, which can take
/// minutes, so everything here is fixed at load time or has a lock of its own.
pub(crate) struct EngineView {
    info: ExecutionModelInfo,
    worker_crashes: worker_host::LaneCrashes,
}

impl EngineView {
    /// Reads the facts of a model that was just loaded and isn't shared yet.
    pub(crate) fn of_loaded(backend: &EmbedBackend, loaded: &LoadedModel) -> Self {
        let info = match backend {
            EmbedBackend::Owned(engine) => engine
                .lock()
                .ok()
                .and_then(|engine| engine.model_info(loaded))
                .map(|info| ExecutionModelInfo {
                    dims: Some(info.dims),
                    buckets: Some(info.buckets),
                    dtype: Some(info.dtype.as_str().to_string()),
                }),
            EmbedBackend::Cpu(engine) => Some(ExecutionModelInfo {
                dims: Some(engine.dimensions()),
                dtype: Some("f32".into()),
                ..Default::default()
            }),
            EmbedBackend::Worker(engine) => engine
                .lock()
                .ok()
                .and_then(|engine| engine.model_info(loaded))
                .map(|info| ExecutionModelInfo {
                    dims: Some(info.dims),
                    buckets: info.buckets,
                    dtype: None,
                }),
            #[cfg(unix)]
            EmbedBackend::DirectAne(engine) => Some(ExecutionModelInfo {
                dims: Some(engine.serving.metadata.dims),
                buckets: Some(engine.serving.metadata.buckets.clone()),
                dtype: None,
            }),
            #[cfg(feature = "test-support")]
            EmbedBackend::TestDeterministic(_) => Some(ExecutionModelInfo {
                dims: Some(test_deterministic::dims()),
                ..Default::default()
            }),
        };
        let worker_crashes = match backend {
            EmbedBackend::Worker(engine) => engine
                .lock()
                .ok()
                .and_then(|engine| engine.lane_crashes().ok()),
            _ => None,
        };
        Self {
            info: info.unwrap_or_default(),
            worker_crashes: worker_crashes.unwrap_or_default(),
        }
    }
}

impl EmbeddingModel {
    pub(crate) fn execution_info(&self) -> ExecutionModelInfo {
        self.view.info.clone()
    }

    /// Whether the model's worker rests after repeated crashes.
    pub(crate) fn worker_quarantined(&self) -> bool {
        #[cfg(unix)]
        if let EmbedBackend::DirectAne(engine) = &self.backend {
            return engine.serving.channel.cooldown_remaining().is_some();
        }
        self.view.worker_crashes.resting()
    }
}

#[derive(Debug, Deserialize)]
struct ModelStatusParams {
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    model_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ModelUnloadParams {
    model_id: String,
}

impl ModelSlot {
    pub(crate) fn snapshot(&self) -> ModelSlotSnapshot {
        ModelSlotSnapshot {
            spec: self.spec.clone(),
            loaded: self.loaded.clone(),
            state: self.state.clone(),
            notify: Arc::clone(&self.notify),
            last_cold_load_ms: self.last_cold_load_ms,
        }
    }

    /// Only a ready slot keeps its model.
    fn enter(&mut self, state: ModelRuntimeState, findings_changed: &Notify) {
        if diagnostics_findings::cached_quarantine(&self.state)
            != diagnostics_findings::cached_quarantine(&state)
        {
            findings_changed.notify_one();
        }
        if !matches!(state, ModelRuntimeState::Ready) {
            self.loaded = None;
        }
        self.state = state;
        self.notify.notify_waiters();
    }
}

impl RuntimeState {
    pub(crate) fn loaded_models(&self) -> Vec<Arc<EmbeddingModel>> {
        self.catalog
            .lock()
            .map(|catalog| {
                catalog
                    .values()
                    .filter_map(|slot| slot.loaded.clone())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    }

    pub(crate) fn lane_crashes(&self, model_id: &str) -> worker_host::LaneCrashes {
        self.lane_crashes
            .lock()
            .expect("lane crashes")
            .entry(model_id.into())
            .or_default()
            .clone()
    }

    /// Forgets the worker crashes of a lane whose engine is gone, and with them
    /// its rest.
    pub(crate) fn end_lane_rest(&self, model_id: &str) {
        let crashes = self.lane_crashes(model_id);
        let rested = crashes.resting();
        crashes.clear();
        if rested {
            self.findings_changed.notify_one();
        }
    }

    pub(crate) fn loaded_model_count(&self) -> usize {
        self.catalog
            .lock()
            .map(|catalog| {
                catalog
                    .values()
                    .filter(|slot| slot.loaded.is_some())
                    .count()
            })
            .unwrap_or(0)
    }
}

pub(crate) fn model_runtime_state_name(state: &ModelRuntimeState) -> &'static str {
    match state {
        ModelRuntimeState::Unloaded => "unloaded",
        ModelRuntimeState::Validating => "validating",
        ModelRuntimeState::Loading => "loading",
        ModelRuntimeState::Ready => "ready",
        ModelRuntimeState::Failed(_) => "failed",
    }
}

pub(crate) fn model_slot_snapshot(
    runtime: &RuntimeState,
    model_id: &str,
) -> Option<ModelSlotSnapshot> {
    runtime
        .catalog
        .lock()
        .ok()?
        .get(model_id)
        .map(ModelSlot::snapshot)
}

pub(crate) fn set_model_slot_state(
    runtime: &RuntimeState,
    model_id: &str,
    state: ModelRuntimeState,
) {
    if let Ok(mut catalog) = runtime.catalog.lock() {
        if let Some(slot) = catalog.get_mut(model_id) {
            if matches!(state, ModelRuntimeState::Failed(_)) {
                // It's a new failure, which nobody has been told of.
                runtime
                    .told_load_failures
                    .lock()
                    .expect("told load failures")
                    .remove(model_id);
            }
            slot.enter(state, &runtime.findings_changed);
        }
    }
}

pub(crate) fn set_model_slot_ready(
    runtime: &RuntimeState,
    model_id: &str,
    model: Arc<EmbeddingModel>,
    cold_load_ms: f64,
) {
    if let Ok(mut catalog) = runtime.catalog.lock() {
        if let Some(slot) = catalog.get_mut(model_id) {
            if diagnostics_findings::cached_quarantine(&slot.state) {
                runtime.findings_changed.notify_one();
            }
            slot.loaded = Some(model);
            slot.state = ModelRuntimeState::Ready;
            slot.last_cold_load_ms = Some(cold_load_ms);
            slot.notify.notify_waiters();
        }
    }
}

pub(crate) fn register_runtime_catalog_model(
    runtime: &RuntimeState,
    spec: StoredModelConfig,
) -> Result<(), WireOperationError> {
    let mut catalog = runtime.catalog.lock().map_err(|_| {
        WireOperationError::from_stable(
            StableError::model_loading(Some(100)),
            "model catalog state is unavailable",
        )
    })?;
    match catalog.get_mut(&spec.model_id) {
        Some(slot) if slot.spec.fingerprint != spec.fingerprint => {
            Err(WireOperationError::from_stable(
                StableError::artifact_invalid(),
                format!(
                    "model_id '{}' already refers to fingerprint {}",
                    spec.model_id, slot.spec.fingerprint.0
                ),
            ))
        }
        Some(slot) => {
            slot.spec = spec;
            if slot.loaded.is_none() {
                if diagnostics_findings::cached_quarantine(&slot.state) {
                    runtime.findings_changed.notify_one();
                }
                slot.state = ModelRuntimeState::Unloaded;
            }
            slot.notify.notify_waiters();
            Ok(())
        }
        None => {
            catalog.insert(
                spec.model_id.clone(),
                ModelSlot {
                    spec,
                    loaded: None,
                    state: ModelRuntimeState::Unloaded,
                    notify: Arc::new(Notify::new()),
                    last_cold_load_ms: None,
                },
            );
            Ok(())
        }
    }
}

fn model_status_payload(module_generation: u64, model: &InventoryModel<'_>) -> Value {
    let (fingerprint, state, engine, task) = match model {
        InventoryModel::Text(slot) => (
            &slot.spec.fingerprint.0,
            &slot.state,
            &slot.spec.engine,
            &slot.spec.task,
        ),
        InventoryModel::Speech(lane) | InventoryModel::Page(lane) => (
            &lane.backend.fingerprint,
            &lane.state,
            &lane.backend.engine,
            &lane.entry.task,
        ),
    };
    let mut payload = json!({
        "module_generation": module_generation,
        "model_id": model.model_id(),
        "fingerprint": fingerprint,
        "state": model_runtime_state_name(state),
        "engine": engine,
        "task": task,
    });
    if let ModelRuntimeState::Failed(error) = state {
        payload["error"] = serde_json::to_value(error).expect("model error serializes");
    }
    payload
}

pub(crate) async fn model_status(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let params: ModelStatusParams = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid model.status params: {error}"),
            )
        }
    };
    match (params.job_id, params.model_id) {
        (Some(job_id), None) => match state.store.get_job(&job_id) {
            Ok(Some(record)) if record.kind == store::DOWNLOAD_JOB_KIND => {
                result_outcome(download_status_payload(&state, &record, true))
            }
            Ok(Some(_)) => channel_error(
                "invalid_request",
                "job_id does not refer to a models.download job",
            ),
            Ok(None) => channel_error("invalid_request", "unknown or expired job_id"),
            Err(error) => channel_error("store_failure", error.to_string()),
        },
        (None, Some(model_id)) => match inventory_model(&state, &model_id) {
            Ok(Some(model)) => {
                result_outcome(model_status_payload(state.module_generation, &model))
            }
            Ok(None) => result_outcome(error_payload(&state, catalog_unknown(&model_id))),
            Err(error) => result_outcome(error_payload(&state, error)),
        },
        _ => channel_error(
            "invalid_request",
            "model.status requires exactly one of job_id or model_id",
        ),
    }
}

fn model_in_use(runtime: &RuntimeState, model_id: &str) -> WireOperationError {
    let holder = match runtime
        .self_check_holders
        .lock()
        .expect("self-check holders")
        .get(model_id)
    {
        Some(check_id) => json!({"kind": "self_check", "check_id": check_id}),
        None => json!({"kind": "request", "lease_id": model_id}),
    };
    let entry = runtime.release_catalog.resolve_reserved(model_id);
    catalog_wire_error(
        "model_in_use",
        json!({"catalog_id": entry.map(|(entry, _)| &entry.id), "holders": [holder]}),
        "a request or a self-check still uses the model",
    )
    .because(causes::not_started(causes::model_in_use(
        causes::Model::for_lane(runtime, model_id),
    )))
}

/// Empties a model's slot for an unload and hands out its engine, if it has one.
/// From then on no request gets the model, and none that got it still has it.
fn begin_unload(
    runtime: &RuntimeState,
    model_id: &str,
) -> Result<Option<Arc<EmbeddingModel>>, WireOperationError> {
    let mut catalog = runtime.catalog.lock().expect("runtime catalog");
    let slot = catalog
        .get_mut(model_id)
        .ok_or_else(|| catalog_unknown(model_id))?;
    if matches!(
        slot.state,
        ModelRuntimeState::Loading | ModelRuntimeState::Validating
    ) {
        return Err(WireOperationError::from_stable(
            StableError::model_loading(Some(250)),
            format!("model '{model_id}' is still loading"),
        ));
    }
    if slot
        .loaded
        .as_ref()
        .is_some_and(|model| Arc::strong_count(model) > 1)
    {
        return Err(model_in_use(runtime, model_id));
    }
    let loaded = slot.loaded.take();
    slot.enter(ModelRuntimeState::Unloaded, &runtime.findings_changed);
    Ok(loaded)
}

pub(crate) async fn model_unload(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let params: ModelUnloadParams = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid model.unload params: {error}"),
            )
        }
    };
    if let Some(entry) = state.runtime.release_catalog.entry(&params.model_id) {
        return result_outcome(error_payload(
            &state,
            catalog_wire_error(
                "invalid_request",
                json!({"catalog_id":entry.id,"lane_ids":entry.backends.iter().map(|b| b.lane_id(&entry.id)).collect::<Vec<_>>()}),
                "model.unload requires a lane id",
            ),
        ));
    }
    if model_slot_snapshot(&state.runtime, &params.model_id).is_some_and(|slot| {
        matches!(
            slot.state,
            ModelRuntimeState::Loading | ModelRuntimeState::Validating
        )
    }) {
        return result_outcome(error_payload(
            &state,
            WireOperationError::from_stable(
                StableError::model_loading(Some(250)),
                "model is still loading",
            ),
        ));
    }
    let declared = resolved_catalog_lane(&state.runtime, &params.model_id);
    // Unload never waits: an in-flight inference (including one whose caller
    // has gone but whose reply is still draining) holds the serving gate. An
    // unknown name gets no locks, because they are kept for ever.
    let known =
        declared.is_some() || model_slot_snapshot(&state.runtime, &params.model_id).is_some();
    let guards = if known {
        let lane_lock = catalog_lane_lock(&state.runtime, &params.model_id);
        match lane_lock.try_lock_owned().ok().and_then(|guard| {
            lane_serving_gate(&state.runtime, &params.model_id)
                .try_write_owned()
                .ok()
                .map(|gate| (guard, gate))
        }) {
            Some(guards) => Some(guards),
            None => {
                let error = model_in_use(&state.runtime, &params.model_id);
                return result_outcome(error_payload(&state, error));
            }
        }
    } else {
        None
    };
    if let Some((entry, backend)) =
        declared.filter(|(entry, _)| matches!(entry.task.as_str(), "transcribe" | "read_page"))
    {
        // The unload keeps this call's lane guards until the host has retired,
        // even if the caller stops waiting.
        return match media_jobs::unload(&state.runtime, Some(&params.model_id), false, guards).await
        {
            Ok(()) => {
                let lane = MediaLane {
                    entry,
                    backend,
                    state: ModelRuntimeState::Unloaded,
                }
                .model();
                result_outcome(model_status_payload(state.module_generation, &lane))
            }
            Err(error) => result_outcome(error_payload(&state, error)),
        };
    }
    let loaded = match begin_unload(&state.runtime, &params.model_id) {
        Ok(loaded) => loaded,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    let (runtime, lane) = (Arc::clone(&state.runtime), params.model_id.clone());
    // The task owns the guards while it unloads, even if the caller has gone.
    let unload = tokio::task::spawn_blocking(move || {
        let unloaded = loaded.map_or(Ok(()), unload_embedding_model_blocking);
        runtime.end_lane_rest(&lane);
        unloaded.map(|()| guards)
    })
    .await
    .unwrap_or_else(|error| {
        Err(WireOperationError::from_stable(
            StableError::engine_crashed(Some(100)),
            format!("model unload join failed: {error}"),
        ))
    });
    // Held until the reply is built: a removal that waits for the lane deletes
    // its slot, which the reply still reads.
    let _guards = match unload {
        Ok(guards) => guards,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    let mut slot = model_slot_snapshot(&state.runtime, &params.model_id)
        .expect("unloaded model remains registered");
    // A new request can already be loading it again.
    slot.state = ModelRuntimeState::Unloaded;
    let model = InventoryModel::Text(Box::new(slot));
    result_outcome(model_status_payload(state.module_generation, &model))
}

pub(crate) async fn resolve_model_for_request(
    state: Arc<ModuleState>,
    requested: Option<&str>,
    task: ModelTask,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    let resolution = resolve_model_for_request_inner(Arc::clone(&state), requested, task).await;
    if let Err(error) = &resolution {
        record_admission_refusal(
            &state.runtime,
            requested.unwrap_or("default"),
            None,
            &error.code,
        );
    }
    resolution
}

async fn resolve_model_for_request_inner(
    state: Arc<ModuleState>,
    requested: Option<&str>,
    task: ModelTask,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    let Some(model_id) = requested else {
        return Err(WireOperationError::from_stable(
            StableError::probe_required(),
            format!(
                "task '{}' has no default model; specify a model id",
                task.as_str()
            ),
        )
        .because(causes::no_model_for_task(task)));
    };
    let Some(snapshot) = model_slot_snapshot(&state.runtime, model_id) else {
        return Err(WireOperationError::from_stable(
            StableError::new(
                synapse_core::StableErrorCode::UnknownModel,
                ErrorClass::Permanent,
                None,
                false,
            )
            .with_details(
                serde_json::from_value(json!({"model_id":model_id})).expect("details object"),
            ),
            format!("model '{model_id}' is not registered"),
        )
        .because(causes::model_unknown(model_id)));
    };
    match (&snapshot.state, snapshot.loaded) {
        (ModelRuntimeState::Ready, Some(model)) => Ok(model),
        _ => {
            begin_background_catalog_load(&state, model_id)?;
            Err(WireOperationError::from_stable(
                StableError::model_loading(Some(250)),
                format!("model '{model_id}' is loading"),
            )
            .because(causes::model_getting_ready(
                Some(causes::Model::for_lane(&state.runtime, model_id)),
                None,
            )))
        }
    }
}

/// Starts to load a model from the settings, unless it is loaded or loading. A
/// failed load is answered with its error instead: for good if it was permanent,
/// and otherwise, with the time that is left, until its own wait is over.
fn begin_background_catalog_load(
    state: &Arc<ModuleState>,
    model_id: &str,
) -> Result<(), WireOperationError> {
    {
        let mut catalog = state.runtime.catalog.lock().expect("runtime catalog");
        let Some(slot) = catalog.get_mut(model_id) else {
            return Ok(());
        };
        if let ModelRuntimeState::Failed(error) = &slot.state {
            if error.class == ErrorClass::Permanent {
                return Err(error.clone());
            }
            let left = state
                .runtime
                .failed_load_waits
                .lock()
                .expect("failed load waits")
                .get(model_id)
                .map_or(0, |until| remaining_request_ms(*until));
            if left > 0 {
                return Err(WireOperationError {
                    retry_after_ms: Some(left),
                    ..error.clone()
                });
            }
            if diagnostics_findings::cached_quarantine(&slot.state) {
                state.runtime.findings_changed.notify_one();
            }
        } else if slot.loaded.is_some() || !matches!(slot.state, ModelRuntimeState::Unloaded) {
            return Ok(());
        }
        slot.state = ModelRuntimeState::Loading;
        slot.notify.notify_waiters();
    }
    let (state, model_id) = (Arc::clone(state), model_id.to_string());
    tokio::spawn(async move {
        // An unload keeps this lock until the old engine is gone.
        let _lifecycle = catalog_lane_lock(&state.runtime, &model_id)
            .lock_owned()
            .await;
        let _ = load_catalog_model_task(state, model_id).await;
    });
    Ok(())
}

pub(crate) async fn ensure_model_loaded_until(
    state: Arc<ModuleState>,
    model_id: &str,
    deadline: tokio::time::Instant,
    timeout_ms: u64,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    let Some(snapshot) = model_slot_snapshot(&state.runtime, model_id) else {
        return Err(WireOperationError::from_stable(
            StableError::artifact_invalid(),
            format!("unknown model_id '{model_id}'"),
        ));
    };
    match (&snapshot.state, snapshot.loaded.clone()) {
        (ModelRuntimeState::Ready, Some(model)) => Ok(model),
        _ => {
            begin_background_catalog_load(&state, model_id)?;
            wait_for_model_loaded(&state.runtime, model_id, deadline, timeout_ms).await
        }
    }
}

pub(crate) async fn wait_for_model_loaded(
    runtime: &RuntimeState,
    model_id: &str,
    deadline: tokio::time::Instant,
    timeout_ms: u64,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    loop {
        drop(lane_pause::admit(runtime, model_id)?);
        let Some(snapshot) = model_slot_snapshot(runtime, model_id) else {
            return Err(WireOperationError::from_stable(
                StableError::artifact_invalid(),
                format!("unknown model_id '{model_id}'"),
            ));
        };
        // Read the slot again only after subscribing to its wake-up.
        let read = || match model_slot_snapshot(runtime, model_id) {
            None => slot_wait::SlotCheck::Settled(Err(WireOperationError::from_stable(
                StableError::artifact_invalid(),
                format!("unknown model_id '{model_id}'"),
            ))),
            Some(slot) if !Arc::ptr_eq(&slot.notify, &snapshot.notify) => {
                slot_wait::SlotCheck::Changed
            }
            Some(slot) => match (&slot.state, slot.loaded.clone()) {
                (ModelRuntimeState::Ready, Some(model)) => slot_wait::SlotCheck::Settled(Ok(model)),
                (ModelRuntimeState::Failed(error), _) => {
                    slot_wait::SlotCheck::Settled(Err(error.clone()))
                }
                _ => slot_wait::SlotCheck::Pending,
            },
        };
        match slot_wait::check_then_wait(&snapshot.notify, deadline, read).await {
            Ok(settled) => return settled,
            Err(slot_wait::SlotWait::Recheck) => {}
            Err(slot_wait::SlotWait::TimedOut) => {
                return Err(model_load_timeout_error(model_id, timeout_ms).because(
                    causes::model_getting_ready(
                        Some(causes::Model::for_lane(runtime, model_id)),
                        None,
                    ),
                ))
            }
        }
    }
}

fn model_load_timeout_error(model_id: &str, timeout_ms: u64) -> WireOperationError {
    WireOperationError::from_stable(
        StableError::model_loading(Some(timeout_ms)),
        format!("timed out waiting for model '{model_id}' to load after {timeout_ms}ms"),
    )
}

pub(crate) async fn load_catalog_model_task(
    state: Arc<ModuleState>,
    model_id: String,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    #[cfg(test)]
    state
        .runtime
        .model_load_tasks
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let _permit = state
        .runtime
        .control_loads
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| {
            WireOperationError::from_stable(
                StableError::model_loading(Some(100)),
                "control load queue is closed",
            )
        })?;
    let _pause_guard = match lane_pause::admit(&state.runtime, &model_id) {
        Ok(guard) => guard,
        Err(error) => {
            set_model_slot_state(&state.runtime, &model_id, ModelRuntimeState::Unloaded);
            return Err(error);
        }
    };
    set_model_slot_state(&state.runtime, &model_id, ModelRuntimeState::Loading);
    let Some(snapshot) = model_slot_snapshot(&state.runtime, &model_id) else {
        return Err(WireOperationError::from_stable(
            StableError::artifact_invalid(),
            format!("unknown model_id '{model_id}'"),
        ));
    };
    let spec = snapshot.spec.clone();
    let model_cache = Arc::clone(&state.model_cache);
    let load_started = std::time::Instant::now();
    let microllm_max_tokens = state.runtime.microllm_max_tokens;
    let worker_forward_lines_per_sec = state.runtime.log.worker_forward_lines_per_sec;
    let worker_load_context = WorkerLoadContext {
        findings_changed: Some(state.runtime.findings_changed.clone()),
        lane_crashes: state.runtime.lane_crashes(&model_id),
        checked_files: resolved_catalog_lane(&state.runtime, &model_id)
            .and_then(|(entry, backend)| checked_files_setting(&state, entry, backend)),
        ..WorkerLoadContext::new(worker_forward_lines_per_sec)
    };
    let ane_supervisor = direct_ane_supervisor(&state.runtime, &spec.engine);
    let is_catalog = state.runtime.release_catalog.is_reserved_id(&model_id);
    let copy_digest = resolved_catalog_lane(&state.runtime, &model_id)
        .map(|(entry, backend)| recorded_copy_digest(&state, entry, backend));
    let fault_lane = model_id.clone();
    #[cfg(test)]
    let injected = state.runtime.injected_load_failure.lock().unwrap().take();
    let loaded = tokio::task::spawn_blocking(move || {
        #[cfg(test)]
        if let Some(error) = injected {
            return Err(error);
        }
        if is_catalog {
            catalog_call_fault(&fault_lane, "load")?;
        }
        load_catalog_model_blocking(
            CatalogAwareModelSpec {
                stored: spec,
                catalog_lane: is_catalog.then_some(fault_lane),
                copy_digest,
                worker_load_context,
            },
            model_cache,
            microllm_max_tokens,
            ane_supervisor?,
        )
    })
    .await
    .unwrap_or_else(|error| {
        Err(WireOperationError::from_stable(
            StableError::engine_crashed(Some(100)),
            format!("model load join failed: {error}"),
        ))
    });
    match loaded {
        Ok(model) => {
            let cold_load_ms = load_started.elapsed().as_secs_f64() * 1_000.0;
            let model = Arc::new(model);
            set_model_slot_ready(&state.runtime, &model_id, Arc::clone(&model), cold_load_ms);
            start_work_for_already_checked_lane(&state, &model);
            Ok(model)
        }
        Err(error) => {
            if let Some((entry, backend)) = resolved_catalog_lane(&state.runtime, &model_id) {
                distrust_files(&state, entry, backend, &error);
            }
            let error = if is_catalog && error.code == "download_failed" {
                // In a load only a full disk has this code. Its caller has to
                // know that somebody must free space.
                error
            } else if is_catalog {
                // A worker that is given a rest after repeated crashes can only
                // be asked again when the rest is over; its error says when.
                let wait = error.retry_after_ms.unwrap_or(250);
                WireOperationError {
                    details: error.details,
                    ..WireOperationError::from_stable(
                        StableError::engine_crashed(Some(wait)),
                        error.message,
                    )
                }
            } else {
                let wait = Duration::from_millis(error.retry_after_ms.unwrap_or(0));
                state
                    .runtime
                    .failed_load_waits
                    .lock()
                    .expect("failed load waits")
                    .insert(model_id.clone(), tokio::time::Instant::now() + wait);
                error
            };
            set_model_slot_state(
                &state.runtime,
                &model_id,
                ModelRuntimeState::Failed(error.clone()),
            );
            Err(error)
        }
    }
}
