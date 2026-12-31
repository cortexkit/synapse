use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelsDownloadParams {
    catalog_id: String,
    backend: Option<String>,
    request_key: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelsCancelParams {
    job_id: String,
}

pub(crate) fn huggingface_resolve_url(
    endpoint: &str,
    repo: &str,
    revision: &str,
    file: &str,
) -> Result<String, String> {
    validate_hf_endpoint(endpoint)?;
    if !pinned_revision(revision) {
        return Err("Hugging Face revision must be a 40-hex commit".into());
    }
    let mut url =
        Url::parse(endpoint).map_err(|error| format!("build Hugging Face base URL: {error}"))?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|_| "build Hugging Face path segments".to_string())?;
        segments.pop_if_empty();
        for segment in repo.split('/') {
            if !segment.is_empty() {
                segments.push(segment);
            }
        }
        segments.push("resolve");
        segments.push(revision);
        for segment in file.split('/') {
            if !segment.is_empty() {
                segments.push(segment);
            }
        }
    }
    Ok(url.to_string())
}

pub(crate) fn catalog_entry_for_management<'a>(
    runtime: &'a RuntimeState,
    id: &str,
) -> Result<&'a catalog::CatalogEntry, WireOperationError> {
    if let Some((entry, Some(_))) = runtime.release_catalog.resolve_reserved(id) {
        return Err(catalog_wire_error(
            "invalid_request",
            json!({"model_id":id,"catalog_id":entry.id}),
            "use a catalog id, not a derived lane id",
        ));
    }
    runtime
        .release_catalog
        .entry(id)
        .ok_or_else(|| catalog_unknown(id))
}

pub(crate) fn download_publish_lock(runtime: &RuntimeState, id: &str) -> Arc<Mutex<()>> {
    let mut locks = runtime.download_locks.lock().expect("download lock map");
    // Every holder or waiter of a job's fence keeps a clone of its Arc, and
    // clones are only made here under the map lock. An entry the map alone
    // still references therefore has no user and can go, which bounds the map
    // by the fences in use rather than by every job id ever seen.
    locks.retain(|_, lock| Arc::strong_count(lock) > 1);
    locks
        .entry(id.into())
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

pub(crate) fn download_status_payload(
    state: &ModuleState,
    record: &JobRecord,
    kind: bool,
) -> Value {
    let mut value = json!({"job_id":record.job_id,"state":record.state});
    if let Some(bytes) = record
        .params_json
        .as_ref()
        .and_then(|params| params["download_bytes"].as_u64())
    {
        value["download_bytes"] = json!(bytes);
    }
    if kind {
        value["kind"] = json!(store::DOWNLOAD_JOB_KIND);
    }
    if record.state == "downloading" {
        let (done, total) = state
            .runtime
            .download_bytes
            .lock()
            .expect("download counters")
            .get(&record.job_id)
            .copied()
            .unwrap_or_default();
        value["bytes_done"] = json!(done);
        value["bytes_total"] = json!(total);
    }
    if record.state == "failed" {
        value["error"] = record.error_json.clone().unwrap_or(Value::Null);
    }
    value
}
pub(crate) async fn models_download(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let params: ModelsDownloadParams = match serde_json::from_value(params) {
        Ok(p) => p,
        Err(e) => return channel_error("invalid_request", e.to_string()),
    };
    // Admission waits for a lock and writes the store. The download is started in
    // the same task: a caller that goes away in between must not leave a recorded
    // job that never runs.
    let started = {
        let state = state.clone();
        catalog_download_blocking(move || {
            let admission = admit_catalog_download_for(
                &state,
                &params.catalog_id,
                params.backend.as_deref(),
                params.request_key.as_deref(),
            )
            .map_err(WireOperationError::before_start)?;
            let response = download_status_payload(&state, admission.record(), false);
            start_admitted_catalog_download(state, admission);
            Ok(response)
        })
        .await
    };
    match started {
        Ok(response) => result_outcome(response),
        Err(e) => result_outcome(error_payload(&state, e)),
    }
}

pub(super) fn start_admitted_catalog_download(
    state: Arc<ModuleState>,
    admission: store::DownloadAdmission,
) {
    if let store::DownloadAdmission::Created(record) = admission {
        state.runtime.admission_telemetry.record_job_minted();
        tokio::spawn(execute_catalog_download(state, record));
    }
}

pub(super) fn runnable_download_backends<'a, 's>(
    state: &'s ModuleState,
    entry: &'a catalog::CatalogEntry,
) -> impl Iterator<Item = &'a catalog::CatalogBackend> + use<'a, 's> {
    entry.backends.iter().filter(move |backend| {
        catalog_lane_backend_reason(
            &state.runtime,
            entry,
            backend,
            synapse_core::Platform::current(),
        )
        .is_none()
    })
}

pub(super) fn download_backends<'a>(
    state: &ModuleState,
    entry: &'a catalog::CatalogEntry,
    requested: Option<&str>,
) -> Result<Vec<&'a str>, WireOperationError> {
    if let Some(requested) = requested {
        let declared = entry.backends.iter().find(|row| row.backend == requested);
        let Some(declared) = declared else {
            return Err(catalog_wire_error(
                "invalid_request",
                json!({"catalog_id":entry.id,"backend":requested}),
                "model does not declare the requested backend",
            ));
        };
        if runnable_download_backends(state, entry).any(|row| row.backend == requested) {
            return Ok(vec![declared.backend.as_str()]);
        }
        return Err(catalog_backend_unavailable(state, entry, Some(declared)));
    }
    if entry.backends.iter().any(|row| row.backend == "cpu") {
        // A processor install is a fallback, not an extra download alongside
        // the graphics card's files. Keep the usual preference among cards.
        let backend = entry
            .backends_in_preference_order()
            .filter(|row| catalog_default::runnable(state, entry, row))
            .min_by_key(|row| row.backend == "cpu");
        return backend
            .map(|row| vec![row.backend.as_str()])
            .ok_or_else(|| catalog_backend_unavailable(state, entry, None));
    }
    let rows = runnable_download_backends(state, entry)
        .map(|row| row.backend.as_str())
        .collect::<BTreeSet<_>>();
    if rows.is_empty() {
        Err(catalog_backend_unavailable(state, entry, None))
    } else {
        Ok(rows.into_iter().collect())
    }
}

/// Records a download job, or finds the one that already covers the request.
/// Blocks on the `catalog_disk` lock.
pub(crate) fn admit_catalog_download(
    state: &ModuleState,
    catalog_id: &str,
    request_key: Option<&str>,
) -> Result<store::DownloadAdmission, WireOperationError> {
    admit_catalog_download_for(state, catalog_id, None, request_key)
}

pub(super) fn admit_catalog_download_for(
    state: &ModuleState,
    catalog_id: &str,
    requested: Option<&str>,
    request_key: Option<&str>,
) -> Result<store::DownloadAdmission, WireOperationError> {
    let _disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    let entry = catalog_entry_for_management(&state.runtime, catalog_id)?;
    let backends = download_backends(state, entry, requested)?;
    let scoped = requested.is_some() || entry.backends.iter().any(|row| row.backend == "cpu");
    if entry.task == "transcribe" {
        for backend in entry
            .backends
            .iter()
            .filter(|row| backends.contains(&row.backend.as_str()))
        {
            if let Some(asr) = &backend.asr {
                validate_catalog_lane_fingerprint(entry, backend, &asr.fingerprint(backend))?;
                continue;
            }
            let profile = CatalogProfile::load(backend.profile.as_deref().expect("speech profile"))
                .map_err(|error| artifact_invalid_error(error.to_string()))?;
            let config = profile
                .transcribe_config()
                .map_err(|error| artifact_invalid_error(error.to_string()))?;
            validate_catalog_lane_fingerprint(
                entry,
                backend,
                &profile.transcribe_numeric_profile(&config).fingerprint(),
            )?;
        }
    }
    let own_key = request_key
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(str::to_string);
    // Asking again for an installed model checks its files, which is how a
    // damaged one is repaired. A caller that repeats the request until it
    // reads `committed` must still see that: the finished job answers for a
    // minute, and with the caller's own key for as long as it is kept.
    let committed_reuse_ms = own_key.is_none().then_some(60_000);
    let mut job_params = json!({"catalog_id":entry.id,"manifest_digest":entry.manifest_digest()});
    if scoped {
        job_params["backends"] = json!(backends);
    }
    let request_digest = if scoped {
        sha256_hex(
            catalog::jcs(&job_params)
                .expect("backend selection serializes")
                .as_bytes(),
        )
    } else {
        catalog_request_digest(entry)
    };
    let request_key = own_key.unwrap_or_else(|| {
        let key = format!("models.download:{}:{}", entry.id, entry.manifest_digest());
        if scoped {
            format!("{key}:{}", backends.join(","))
        } else {
            key
        }
    });
    if scoped || entry.backends.iter().any(|b| b.asr.is_some()) {
        job_params["download_bytes"] = json!(entry.download_bytes(&backends));
    }
    let entry_complete = if scoped {
        let mut complete = true;
        for backend in backends {
            complete &= catalog_install_complete(state, entry, backend)?;
        }
        complete
    } else {
        catalog_entry_complete(state, entry)?
    };
    state
        .store
        .admit_download_job(&store::DownloadJobRequest {
            request_key: &request_key,
            request_digest: &request_digest,
            module_generation: state.module_generation,
            params_json: &job_params,
            now_ms: now_ms(),
            result_retention_ttl_ms: state.runtime.jobs.result_retention_ttl_ms,
            entry_complete,
            committed_reuse_ms,
        })
        .map_err(|e| match e {
            SynapseStoreError::IdempotencyConflict { .. } => {
                WireOperationError::from_stable(StableError::idempotency_conflict(), e.to_string())
            }
            _ => catalog_store_error(e),
        })
}

pub(super) fn active_entry_download(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: Option<&str>,
) -> Result<Option<JobRecord>, WireOperationError> {
    if let Some(job) = state
        .store
        .active_download_job(&catalog_request_digest(entry))
        .map_err(catalog_store_error)?
    {
        return Ok(Some(job));
    }
    let manifest = entry.manifest_digest();
    Ok(state
        .store
        .active_download_jobs()
        .map_err(catalog_store_error)?
        .into_iter()
        .find(|job| {
            job.params_json.as_ref().is_some_and(|p| {
                p["catalog_id"] == entry.id
                    && p["manifest_digest"] == manifest
                    && backend.is_none_or(|b| {
                        p["backends"]
                            .as_array()
                            .is_some_and(|rows| rows.iter().any(|row| row == b))
                    })
            })
        }))
}
pub(crate) async fn models_download_cancel(
    state: Arc<ModuleState>,
    params: Value,
) -> HandlerOutcome {
    let params: ModelsCancelParams = match serde_json::from_value(params) {
        Ok(p) => p,
        Err(e) => return channel_error("invalid_request", e.to_string()),
    };
    let cancelled = {
        let state = state.clone();
        tokio::task::spawn_blocking(move || {
            let lock = download_publish_lock(&state.runtime, &params.job_id);
            let _publish = lock.lock().expect("publish lock");
            let _disk = state
                .runtime
                .catalog_disk
                .lock()
                .expect("catalog disk lock");
            let ended = state.store.end_download_job(
                &params.job_id,
                store::DownloadEnd::Cancelled,
                &CatalogCache(&state.model_cache),
                now_ms(),
            );
            if let Ok(store::DownloadTransition::Applied { record, .. }) = &ended {
                delete_cancelled_partials(&state, record);
            }
            ended
        })
        .await
    };
    let cancelled = match cancelled {
        Ok(cancelled) => cancelled,
        Err(error) => {
            return channel_error("store_failure", format!("cancelling the download: {error}"))
        }
    };
    match cancelled {
        Ok(store::DownloadTransition::Applied { record, .. }) => {
            state.runtime.admission_telemetry.record_job_failed();
            result_outcome(download_status_payload(&state, &record, false))
        }
        Ok(store::DownloadTransition::Unchanged(Some(record))) => {
            result_outcome(download_status_payload(&state, &record, false))
        }
        Ok(_) => channel_error("invalid_request", "unknown or expired job_id"),
        Err(e) => channel_error("store_failure", e.to_string()),
    }
}

pub(crate) fn catalog_backend_unavailable(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    selected: Option<&catalog::CatalogBackend>,
) -> WireOperationError {
    let mut best = None;
    let mut any_runnable = false;
    let mut no_usable_gpu = !entry.backends.is_empty();
    let mut backends = Vec::new();
    for b in &entry.backends {
        let refusal = catalog_lane_backend_reason(
            &state.runtime,
            entry,
            b,
            synapse_core::Platform::current(),
        );
        any_runnable |= refusal.is_none();
        no_usable_gpu &= refusal
            .as_ref()
            .is_some_and(CatalogLaneRefusal::proves_no_usable_gpu);
        if let Some(fact) = refusal.as_ref().and_then(|refusal| refusal.fact) {
            best = Some(best.map_or(fact, |old| std::cmp::min(old, fact)));
        }
        if selected.is_some_and(|s| s.selector() != b.selector()) {
            continue;
        }
        let mut row = json!({"backend":b.backend,"reason":refusal.as_ref().map(|r| r.code)});
        if let Some(refusal) = refusal.filter(|r| !r.details.is_empty()) {
            row["reason_details"] = json!(refusal.details);
        }
        backends.push(row);
    }
    let error = catalog_wire_error(
        "backend_unavailable",
        json!({"catalog_id":entry.id,"lane_id":selected.map(|b| b.lane_id(&entry.id)),"backends":backends}),
        "no selected catalog backend is runnable here",
    );
    match best
        .filter(|_| !any_runnable)
        .and_then(|fact| fact.cause(Some(entry.into())))
    {
        Some(cause) => error.because(cause),
        None if no_usable_gpu => error.because(causes::no_usable_gpu()),
        None => error,
    }
}
pub(crate) fn catalog_artifact_error(
    file: &catalog::CatalogFile,
    actual_digest: Option<String>,
    actual_size: Option<u64>,
) -> WireOperationError {
    catalog_wire_error(
        "artifact_invalid",
        json!({"file":file.path,"expected_sha256":file.sha256,"actual_sha256":actual_digest,"expected_size":file.size_bytes,"actual_size":actual_size,"recovery_op":"models.download"}),
        format!(
            "the model file {} is damaged or incomplete; download the model again to replace it",
            file.path
        ),
    )
}
/// Pause a test download without holding its publish or catalog_disk mutex.
/// Cancellation takes both mutexes, so holding either here prevents a test from
/// cancelling the paused job before releasing the barrier.
pub(crate) fn catalog_test_barrier(kind: &str, job: &str) {
    #[cfg(feature = "test-support")]
    if let Ok(root) = env::var(format!(
        "SYNAPSE_TEST_DOWNLOAD_{}_BARRIER",
        kind.to_ascii_uppercase().replace('-', "_")
    )) {
        let root = PathBuf::from(root);
        let _ = fs::create_dir_all(&root);
        let _ = fs::write(root.join(format!("{job}.ready")), b"ready");
        while !root.join(format!("{job}.release")).exists() {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    let _ = (kind, job);
}
pub(crate) fn catalog_validation_timing(lane: &str, stage: &str, started: std::time::Instant) {
    #[cfg(feature = "test-support")]
    if let Ok(path) = env::var("SYNAPSE_TEST_CATALOG_VALIDATION_TIMINGS") {
        if let Ok(mut file) = fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(
                file,
                "{}",
                json!({"lane":lane,"stage":stage,"elapsed_ms":started.elapsed().as_millis()})
            );
        }
    }
    let _ = (lane, stage, started);
}

pub(crate) fn catalog_call_fault(id: &str, call: &str) -> Result<(), WireOperationError> {
    #[cfg(feature = "test-support")]
    if env::var("SYNAPSE_TEST_CATALOG_FAULT_LANE").ok().as_deref() == Some(id) {
        if call == "load" {
            if let Ok(path) = env::var("SYNAPSE_TEST_CATALOG_LOAD_ATTEMPTS") {
                fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .expect("test catalog load counter")
                    .write_all(format!("{id}\n").as_bytes())
                    .expect("test catalog load counter write");
            }
        }
        match env::var("SYNAPSE_TEST_CATALOG_FAULT").ok().as_deref() {
            Some(value) if value == format!("{call}:stall-crash") => {
                std::thread::sleep(Duration::from_secs(6));
                return Err(WireOperationError::from_stable(
                    StableError::engine_crashed(Some(250)),
                    "injected catalog engine crash",
                ));
            }
            Some(value) if value == format!("{call}:stall") => {
                std::thread::sleep(Duration::from_secs(10))
            }
            Some(value) if value == format!("{call}:crash") => {
                return Err(WireOperationError::from_stable(
                    StableError::engine_crashed(Some(250)),
                    "injected catalog engine crash",
                ))
            }
            _ => {}
        }
    }
    let _ = (id, call);
    Ok(())
}
// Download disk transactions and hashing must not occupy a Tokio runtime worker:
// management frames need to remain responsive while a large artifact is written or published.
pub(crate) async fn catalog_download_blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, WireOperationError> + Send + 'static,
) -> Result<T, WireOperationError> {
    tokio::task::spawn_blocking(work).await.map_err(|error| {
        WireOperationError::from_stable(
            StableError::engine_crashed(Some(250)),
            format!("catalog download blocking task failed: {error}"),
        )
    })?
}
pub(crate) fn catalog_blob_referenced(
    tx: &rusqlite::Transaction<'_>,
    digest: &str,
) -> rusqlite::Result<bool> {
    let roots: i64 = tx.query_row("SELECT (SELECT COUNT(*) FROM catalog_install_members WHERE digest=?1) + (SELECT COUNT(*) FROM download_acquisitions WHERE digest=?1)", [digest], |r| r.get(0))?;
    if roots > 0 {
        return Ok(true);
    }
    let mut query = tx.prepare("SELECT config_json FROM models")?;
    let configs = query.query_map([], |r| r.get::<_, Vec<u8>>(0))?;
    for config in configs {
        let value: Value = serde_json::from_slice(&config?).unwrap_or(Value::Null);
        fn contains(value: &Value, digest: &str) -> bool {
            match value {
                Value::String(s) => s.strip_prefix("sha256:").unwrap_or(s) == digest,
                Value::Array(a) => a.iter().any(|v| contains(v, digest)),
                Value::Object(o) => o.values().any(|v| contains(v, digest)),
                _ => false,
            }
        }
        if contains(&value, digest) {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn catalog_engine_fault(id: &str, call: &str) -> Result<(), EngineError> {
    catalog_call_fault(id, call).map_err(|error| EngineError {
        stage: EngineErrorStage::Inference,
        risk_class: synapse_core::EngineRiskClass::AbortCapable,
        message: error.message,
        retry_after_ms: Some(250),
        safe_to_retry_same_request: true,
    })
}
