use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelsDownloadParams {
    catalog_id: String,
    request_key: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelsRemoveParams {
    catalog_id: String,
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

fn catalog_entry_for_management<'a>(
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
    let admitted = (|| {
        let _disk = state
            .runtime
            .catalog_disk
            .lock()
            .expect("catalog disk lock");
        let entry = catalog_entry_for_management(&state.runtime, &params.catalog_id)?;
        if !entry.backends.iter().any(|b| {
            catalog_lane_backend_reason(&state.runtime, entry, b, synapse_core::Platform::current())
                .is_none()
        }) {
            return Err(catalog_backend_unavailable(&state, entry, None));
        }
        if entry.task == "transcribe" {
            for backend in entry.backends.iter().filter(|b| {
                catalog_lane_backend_reason(
                    &state.runtime,
                    entry,
                    b,
                    synapse_core::Platform::current(),
                )
                .is_none()
            }) {
                if let Some(asr) = &backend.asr {
                    validate_catalog_lane_fingerprint(entry, backend, &asr.fingerprint(backend))?;
                    continue;
                }
                let profile =
                    CatalogProfile::load(backend.profile.as_deref().expect("speech profile"))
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
        let request_key = params
            .request_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("models.download:{}:{}", entry.id, entry.manifest_digest()));
        let mut job_params =
            json!({"catalog_id":entry.id,"manifest_digest":entry.manifest_digest()});
        if entry.backends.iter().any(|b| b.asr.is_some()) {
            let runnable = entry
                .backends
                .iter()
                .filter(|b| {
                    catalog_lane_backend_reason(
                        &state.runtime,
                        entry,
                        b,
                        synapse_core::Platform::current(),
                    )
                    .is_none()
                })
                .map(|b| b.backend.as_str())
                .collect::<Vec<_>>();
            job_params["download_bytes"] = json!(catalog_download_bytes(&state, entry, &runnable)?);
        }
        state
            .store
            .admit_download_job(&store::DownloadJobRequest {
                request_key: &request_key,
                request_digest: &catalog_request_digest(entry),
                module_generation: state.module_generation,
                params_json: &job_params,
                now_ms: now_ms(),
                result_retention_ttl_ms: state.runtime.jobs.result_retention_ttl_ms,
                entry_complete: catalog_entry_complete(&state, entry)?,
            })
            .map_err(|e| match e {
                SynapseStoreError::IdempotencyConflict { .. } => WireOperationError::from_stable(
                    StableError::idempotency_conflict(),
                    e.to_string(),
                ),
                _ => catalog_store_error(e),
            })
    })();
    match admitted {
        Ok(admission) => {
            let response = download_status_payload(&state, admission.record(), false);
            if let store::DownloadAdmission::Created(record) = admission {
                state.runtime.admission_telemetry.record_job_minted();
                let task_state = state.clone();
                tokio::spawn(async move {
                    execute_catalog_download(task_state, record).await;
                });
            }
            result_outcome(response)
        }
        Err(e) => result_outcome(error_payload(&state, e)),
    }
}
pub(crate) async fn models_download_cancel(
    state: Arc<ModuleState>,
    params: Value,
) -> HandlerOutcome {
    let params: ModelsCancelParams = match serde_json::from_value(params) {
        Ok(p) => p,
        Err(e) => return channel_error("invalid_request", e.to_string()),
    };
    let lock = download_publish_lock(&state.runtime, &params.job_id);
    let _publish = lock.lock().expect("publish lock");
    let _disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    match state.store.end_download_job(
        &params.job_id,
        store::DownloadEnd::Cancelled,
        &CatalogCache(&state.model_cache),
        now_ms(),
    ) {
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
    let backends = entry
        .backends
        .iter()
        .filter(|b| selected.is_none_or(|s| s.selector() == b.selector()))
        .map(|b| {
            let refusal = catalog_lane_backend_reason(
                &state.runtime,
                entry,
                b,
                synapse_core::Platform::current(),
            );
            let mut row = json!({"backend":b.backend,"reason":refusal.as_ref().map(|r| r.code)});
            if let Some(refusal) = refusal.filter(|r| !r.details.is_empty()) {
                row["reason_details"] = json!(refusal.details);
            }
            row
        })
        .collect::<Vec<_>>();
    catalog_wire_error(
        "backend_unavailable",
        json!({"catalog_id":entry.id,"lane_id":selected.map(|b| b.lane_id(&entry.id)),"backends":backends}),
        "no selected catalog backend is runnable here",
    )
}
pub(crate) fn catalog_artifact_error(
    file: &catalog::CatalogFile,
    actual_digest: Option<String>,
    actual_size: Option<u64>,
) -> WireOperationError {
    catalog_wire_error(
        "artifact_invalid",
        json!({"file":file.path,"expected_sha256":file.sha256,"actual_sha256":actual_digest,"expected_size":file.size_bytes,"actual_size":actual_size,"recovery_op":"models.download"}),
        "catalog artifact does not match the pinned manifest",
    )
}
fn download_error(
    file: &str,
    reason: &str,
    status: Option<u16>,
    message: impl Into<String>,
) -> WireOperationError {
    catalog_wire_error(
        "download_failed",
        json!({"file":file,"reason":reason,"http_status":status}),
        message,
    )
}
/// Pause a test download without holding its publish or catalog_disk mutex.
/// Cancellation takes both mutexes, so holding either here prevents a test from
/// cancelling the paused job before releasing the barrier.
fn catalog_test_barrier(kind: &str, job: &str) {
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
async fn execute_catalog_download(state: Arc<ModuleState>, record: JobRecord) {
    let result = fetch_catalog_download(&state, &record).await;
    if let Err(error) = result {
        let fail_state = state.clone();
        let fail_record = record.clone();
        if let Err(error) = catalog_download_blocking(move || {
            let lock = download_publish_lock(&fail_state.runtime, &fail_record.job_id);
            let _publish = lock.lock().expect("publish lock");
            let _disk = fail_state
                .runtime
                .catalog_disk
                .lock()
                .expect("catalog disk lock");
            let value = serde_json::to_value(error).expect("wire error");
            match fail_state.store.end_download_job(
                &fail_record.job_id,
                store::DownloadEnd::Failed { error_json: &value },
                &CatalogCache(&fail_state.model_cache),
                now_ms(),
            ) {
                Ok(store::DownloadTransition::Applied { .. }) => {
                    fail_state.runtime.admission_telemetry.record_job_failed()
                }
                Ok(_) => {}
                Err(error) => tracing::warn!(%error, "download failure transaction failed"),
            }
            Ok(())
        })
        .await
        {
            tracing::warn!(error = %error.message, "download failure cleanup task failed");
        }
    }
    // Progress is only reported while this task runs; drop the counters once
    // the job has ended so a finished or purged job leaves nothing in memory.
    state
        .runtime
        .download_bytes
        .lock()
        .expect("download counters")
        .remove(&record.job_id);
}

// Download disk transactions and hashing must not occupy a Tokio runtime worker:
// management frames need to remain responsive while a large artifact is written or published.
async fn catalog_download_blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, WireOperationError> + Send + 'static,
) -> Result<T, WireOperationError> {
    tokio::task::spawn_blocking(work).await.map_err(|error| {
        WireOperationError::from_stable(
            StableError::engine_crashed(Some(250)),
            format!("catalog download blocking task failed: {error}"),
        )
    })?
}
// Select companions by the primary lane's backend, not by the companion's
// default backend order (which can include ANE on Apple platforms).
fn download_targets<'a>(
    state: &'a ModuleState,
    entry: &'a catalog::CatalogEntry,
    runnable: &[&str],
) -> Result<Vec<(&'a catalog::CatalogEntry, String)>, WireOperationError> {
    let mut targets = Vec::new();
    for &backend in runnable {
        targets.push((entry, backend.into()));
        if let Some(asr) = entry.backend(backend).and_then(|b| b.asr.as_ref()) {
            let companion = state
                .runtime
                .release_catalog
                .entry(&asr.companion)
                .ok_or_else(|| catalog_unknown(&asr.companion))?;
            if !crate::catalog_runtime::catalog_install_complete(state, companion, backend)? {
                targets.push((companion, backend.into()));
            }
        }
    }
    Ok(targets)
}

pub(crate) fn catalog_download_bytes(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    runnable: &[&str],
) -> Result<u64, WireOperationError> {
    if !entry.backends.iter().any(|b| b.asr.is_some()) {
        return Ok(entry.download_bytes(runnable));
    }
    let targets = download_targets(state, entry, runnable)?;
    let mut seen = BTreeSet::new();
    Ok(targets
        .iter()
        .flat_map(|(entry, backend)| entry.backend_named_files(backend))
        .filter(|(_, file)| seen.insert(&file.sha256))
        .map(|(_, file)| file.size_bytes)
        .sum())
}

async fn fetch_catalog_download(
    state: &Arc<ModuleState>,
    record: &JobRecord,
) -> Result<(), WireOperationError> {
    use store::CatalogBlobCache;
    let plan_state = state.clone();
    let plan_record = record.clone();
    let planned = catalog_download_blocking(move || {
        let entry = plan_state
            .runtime
            .release_catalog
            .entry(
                plan_record
                    .params_json
                    .as_ref()
                    .and_then(|p| p["catalog_id"].as_str())
                    .unwrap_or(""),
            )
            .ok_or_else(|| catalog_unknown("download entry"))?;
        // Cancellation deletes staging under the publish fence. Check that the
        // job is still live and create staging under the same fence, so a
        // cancel that lands before this task starts cannot be followed by a
        // staging directory nothing would ever remove.
        let lock = download_publish_lock(&plan_state.runtime, &plan_record.job_id);
        let _publish = lock.lock().expect("publish lock");
        let _disk = plan_state
            .runtime
            .catalog_disk
            .lock()
            .expect("catalog disk lock");
        if !plan_state
            .store
            .get_job(&plan_record.job_id)
            .map_err(catalog_store_error)?
            .is_some_and(|j| store::is_download_non_terminal(&j.state))
        {
            return Ok(None);
        }
        let runnable = entry
            .backends
            .iter()
            .filter(|b| {
                catalog_lane_backend_reason(
                    &plan_state.runtime,
                    entry,
                    b,
                    synapse_core::Platform::current(),
                )
                .is_none()
            })
            .map(|b| b.backend.as_str())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let targets = download_targets(&plan_state, entry, &runnable)?;
        let mut installs = Vec::new();
        let mut files = Vec::new();
        let mut planned = BTreeSet::new();
        for (target, backend) in targets {
            let members = target
                .backend_named_files(&backend)
                .map(|(_, file)| {
                    if planned.insert(file.sha256.clone()) {
                        files.push((target.upstream.clone(), file.clone()));
                    }
                    store::CatalogInstallMember {
                        path: file.path.clone(),
                        digest: file.sha256.clone(),
                    }
                })
                .collect();
            installs.push(store::CatalogInstallRecord {
                catalog_id: target.id.clone(),
                manifest_digest: target.manifest_digest(),
                backend,
                members,
            });
        }
        if !entry.backends.iter().any(|b| b.asr.is_some()) {
            // Legacy downloads have always fetched files in manifest order.
            files.sort_by_key(|(_, file)| entry.files.iter().position(|f| f.path == file.path));
        }
        let total = files
            .iter()
            .filter(|(_, file)| {
                CatalogCache(&plan_state.model_cache)
                    .blob_size(&file.sha256)
                    .ok()
                    .flatten()
                    != Some(file.size_bytes)
            })
            .map(|(_, file)| file.size_bytes)
            .sum::<u64>();
        plan_state
            .runtime
            .download_bytes
            .lock()
            .expect("download counters")
            .insert(plan_record.job_id.clone(), (0, total));
        let staging = catalog_staging(&plan_state.model_cache, &plan_record.job_id);
        fs::create_dir_all(&staging)
            .map_err(|e| download_error("", "storage_full", None, e.to_string()))?;
        Ok(Some((installs, files, staging)))
    })
    .await?;
    let Some((installs, files, staging)) = planned else {
        return Ok(());
    };
    let client = catalog::download_client::build()
        .map_err(|e| download_error("", "network", None, e.to_string()))?;
    for (upstream, file) in &files {
        let reuse_state = state.clone();
        let reuse_record = record.clone();
        let reuse_file = file.clone();
        let (reuse, active) = catalog_download_blocking(move || {
            let lock = download_publish_lock(&reuse_state.runtime, &reuse_record.job_id);
            let reuse = {
                let _publish = lock.lock().expect("publish lock");
                let _disk = reuse_state
                    .runtime
                    .catalog_disk
                    .lock()
                    .expect("catalog disk lock");
                let reuse = reuse_state
                    .store
                    .root_reused_download_blob(
                        &reuse_record.job_id,
                        &reuse_file.sha256,
                        reuse_file.size_bytes,
                        &CatalogCache(&reuse_state.model_cache),
                    )
                    .map_err(catalog_store_error)?;
                if matches!(reuse, store::DownloadReuse::Absent) {
                    if let Some(size) = CatalogCache(&reuse_state.model_cache)
                        .blob_size(&reuse_file.sha256)
                        .map_err(catalog_store_error)?
                    {
                        let error = catalog_artifact_error(&reuse_file, None, Some(size));
                        reuse_state
                            .store
                            .quarantine_catalog_blob(
                                &reuse_file.sha256,
                                &serde_json::to_value(error).expect("wire error"),
                                &CatalogCache(&reuse_state.model_cache),
                                now_ms(),
                            )
                            .map_err(catalog_store_error)?;
                    }
                }
                reuse
            };
            if matches!(reuse, store::DownloadReuse::Rooted) {
                catalog_test_barrier("pre-publish", &reuse_record.job_id);
            }
            if matches!(reuse, store::DownloadReuse::Absent)
                && !reuse_state
                    .store
                    .advance_download_job(&reuse_record.job_id, "downloading", now_ms())
                    .map_err(catalog_store_error)?
            {
                return Ok((reuse, false));
            }
            Ok((reuse, true))
        })
        .await?;
        if !active {
            return Ok(());
        }
        match reuse {
            store::DownloadReuse::Stopped(_) => return Ok(()),
            store::DownloadReuse::Rooted => continue,
            store::DownloadReuse::Absent => {}
        }
        let source = huggingface_resolve_url(
            &state.runtime.hf_endpoint,
            &upstream.hf_repo,
            &upstream.revision,
            &file.path,
        )
        .map_err(artifact_invalid_error)?;
        validate_resolved_asset(&source, Some(&file.sha256), &state.runtime.hf_endpoint)
            .map_err(artifact_invalid_error)?;
        let mut response =
            tokio::time::timeout(Duration::from_secs(60), client.get(&source).send())
                .await
                .map_err(|_| download_error(&file.path, "network", None, "download idle timeout"))?
                .map_err(|e| download_error(&file.path, "network", None, e.to_string()))?;
        if !response.status().is_success() {
            return Err(download_error(
                &file.path,
                "http_status",
                Some(response.status().as_u16()),
                "download HTTP refusal",
            ));
        }
        let path = staging.join(&file.sha256);
        let output_path = path.clone();
        let output_file = file.clone();
        let mut output = catalog_download_blocking(move || {
            fs::File::create(output_path)
                .map_err(|e| download_error(&output_file.path, "storage_full", None, e.to_string()))
        })
        .await?;
        let mut hasher = Sha256::new();
        let mut size = 0u64;
        loop {
            let body = tokio::time::timeout(Duration::from_secs(60), response.chunk())
                .await
                .map_err(|_| download_error(&file.path, "network", None, "download idle timeout"))?
                .map_err(|e| download_error(&file.path, "network", None, e.to_string()))?;
            let Some(body) = body else {
                break;
            };
            // Refuse an oversized body at the first chunk that would pass the
            // pinned size, before writing it, so a wrong or endless response
            // cannot fill the cache filesystem. The final size and digest
            // checks below still decide whether a complete body matches.
            let received = size.saturating_add(body.len() as u64);
            if received > file.size_bytes {
                return Err(catalog_artifact_error(file, None, Some(received)));
            }
            let write_state = state.clone();
            let write_record = record.clone();
            let write_file = file.clone();
            let written = catalog_download_blocking(move || {
                if !write_state
                    .store
                    .get_job(&write_record.job_id)
                    .map_err(catalog_store_error)?
                    .is_some_and(|j| store::is_download_non_terminal(&j.state))
                {
                    return Ok(None);
                }
                output.write_all(&body).map_err(|e| {
                    download_error(&write_file.path, "storage_full", None, e.to_string())
                })?;
                hasher.update(&body);
                size = size.saturating_add(body.len() as u64);
                if let Some(counts) = write_state
                    .runtime
                    .download_bytes
                    .lock()
                    .expect("download counters")
                    .get_mut(&write_record.job_id)
                {
                    counts.0 = counts.0.saturating_add(body.len() as u64);
                }
                Ok(Some((output, hasher, size)))
            })
            .await?;
            let Some(written) = written else {
                return Ok(());
            };
            (output, hasher, size) = written;
        }
        let publish_state = state.clone();
        let publish_record = record.clone();
        let publish_file = file.clone();
        let published = catalog_download_blocking(move || {
            output.sync_all().map_err(|e| {
                download_error(&publish_file.path, "storage_full", None, e.to_string())
            })?;
            drop(output);
            if !publish_state
                .store
                .advance_download_job(&publish_record.job_id, "verifying", now_ms())
                .map_err(catalog_store_error)?
            {
                return Ok(false);
            }
            let digest = hex::encode(hasher.finalize());
            if digest != publish_file.sha256 || size != publish_file.size_bytes {
                return Err(catalog_artifact_error(
                    &publish_file,
                    Some(digest),
                    Some(size),
                ));
            }
            catalog_test_barrier("pre-publish", &publish_record.job_id);
            let lock = download_publish_lock(&publish_state.runtime, &publish_record.job_id);
            let _publish = lock.lock().expect("publish lock");
            let _disk = publish_state
                .runtime
                .catalog_disk
                .lock()
                .expect("catalog disk lock");
            match publish_state
                .store
                .record_download_publication(
                    &publish_record.job_id,
                    &publish_file.sha256,
                    &CatalogCache(&publish_state.model_cache),
                )
                .map_err(catalog_store_error)?
            {
                store::DownloadPublication::Stopped(_) => return Ok(false),
                store::DownloadPublication::Proceed { .. } => {
                    publish_state
                        .model_cache
                        .ingest(ModelCacheIngest {
                            source_url: local_file_url(&path),
                            expected_digest: Some(publish_file.sha256.clone()),
                            format: if publish_file.role == "model" {
                                "safetensors"
                            } else {
                                "json"
                            }
                            .into(),
                            tokenizer_path: None,
                            pin_module_id: None,
                        })
                        .map_err(model_cache_load_error)?;
                }
            }
            Ok(true)
        })
        .await?;
        if !published {
            return Ok(());
        }
    }
    let commit_state = state.clone();
    let commit_record = record.clone();
    catalog_download_blocking(move || {
        catalog_test_barrier("pre-commit", &commit_record.job_id);
        let lock = download_publish_lock(&commit_state.runtime, &commit_record.job_id);
        let _publish = lock.lock().expect("publish lock");
        let _disk = commit_state
            .runtime
            .catalog_disk
            .lock()
            .expect("catalog disk lock");
        if let store::DownloadTransition::Applied { .. } = commit_state
            .store
            .commit_download_job(&commit_record.job_id, &installs, now_ms())
            .map_err(catalog_store_error)?
        {
            commit_state
                .runtime
                .admission_telemetry
                .record_job_completed();
            CatalogCache(&commit_state.model_cache)
                .delete_staging(&commit_record.job_id)
                .map_err(catalog_store_error)?;
            sync_installed_catalog_slots(&commit_state)?;
        }
        Ok(())
    })
    .await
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
fn catalog_holders(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
) -> Result<Vec<Value>, WireOperationError> {
    let mut holders = Vec::new();
    for backend in &entry.backends {
        let id = backend.lane_id(&entry.id);
        if let Some(slot) = model_slot_snapshot(&state.runtime, &id) {
            if slot.loaded.is_some() {
                holders.push(json!({"kind":"loaded","model_id":id}));
            }
            if matches!(
                slot.state,
                ModelRuntimeState::Loading | ModelRuntimeState::Validating
            ) {
                holders.push(json!({"kind":"request","lease_id":format!("catalog-load:{id}")}));
            }
        }
        if let Some(check_id) = state
            .runtime
            .self_check_holders
            .lock()
            .expect("self-check holders")
            .get(&id)
        {
            holders.push(json!({"kind":"self_check","check_id":check_id}));
        }
    }
    if let Some(job) = state
        .store
        .active_download_job(&catalog_request_digest(entry))
        .map_err(catalog_store_error)?
    {
        holders.push(json!({"kind":"job","job_id":job.job_id}));
    }
    for (job, id) in state
        .runtime
        .catalog_jobs
        .lock()
        .expect("catalog jobs")
        .iter()
    {
        if id == &entry.id {
            holders.push(json!({"kind":"job","job_id":job}));
        }
    }
    Ok(holders)
}
pub(crate) async fn models_remove(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let params: ModelsRemoveParams = match serde_json::from_value(params) {
        Ok(p) => p,
        Err(e) => return channel_error("invalid_request", e.to_string()),
    };
    let result = (|| {
        let _disk = state
            .runtime
            .catalog_disk
            .lock()
            .expect("catalog disk lock");
        let entry = catalog_entry_for_management(&state.runtime, &params.catalog_id)?;
        let mut holders = catalog_holders(&state, entry)?;
        holders.extend(media_jobs::holders(&state, entry)?);
        if !holders.is_empty() {
            return Err(catalog_wire_error(
                "model_in_use",
                json!({"catalog_id":entry.id,"holders":holders}),
                "catalog model is in use",
            ));
        }
        let installs = state
            .store
            .catalog_installs(&entry.id)
            .map_err(catalog_store_error)?;
        let manifests = installs
            .iter()
            .map(|i| i.manifest_digest.clone())
            .collect::<BTreeSet<_>>();
        invalidate_validated_readiness(&state.runtime);
        // Commit the metadata removal before unlinking any blob. Unlinking
        // cannot be rolled back, so a crash or unlink error afterwards must
        // leave extra bytes for cache.gc, never install rows naming missing files.
        let digests = state
            .store
            .sqlite()
            .with_conn_fenced(|tx| {
                let mut q = tx.prepare(
                    "SELECT DISTINCT digest FROM catalog_install_members WHERE catalog_id=?1",
                )?;
                let digests = q
                    .query_map([&entry.id], |r| r.get::<_, String>(0))?
                    .collect::<Result<Vec<_>, _>>()?;
                drop(q);
                tx.execute(
                    "DELETE FROM catalog_install_members WHERE catalog_id=?1",
                    [&entry.id],
                )?;
                tx.execute(
                    "DELETE FROM catalog_installs WHERE catalog_id=?1",
                    [&entry.id],
                )?;
                tx.execute(
                    "DELETE FROM catalog_self_checks WHERE catalog_id=?1",
                    [&entry.id],
                )?;
                Ok(digests)
            })
            .map_err(catalog_store_error)?;
        invalidate_validated_readiness(&state.runtime);
        {
            let mut slots = state.runtime.catalog.lock().expect("runtime catalog");
            for b in &entry.backends {
                slots.remove(&b.lane_id(&entry.id));
            }
        }
        // A removed lane may have carried a failed self-check finding.
        state.runtime.findings_changed.notify_one();
        let freed = catalog_remove::reclaim_unrooted_blobs(&state, &digests);
        Ok(json!({"catalog_id":entry.id,"removed_manifests":manifests,"freed_bytes":freed}))
    })();
    match result {
        Ok(v) => result_outcome(v),
        Err(e) => result_outcome(error_payload(&state, e)),
    }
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
