//! The background half of `models.download`: brings every file of a job into
//! the model cache and then installs the model.
//!
//! What a job has fetched outlives it. Finished files stay in the cache under
//! the job's acquisition rows and unfinished ones in the partial folder, until
//! a later request continues with them, a cancel deletes them, or a week passes.

use super::*;
use catalog_fetch::{discard_partial, fetch, innermost, FetchError, HttpSource, PartialFile};
use synapse_core::{is_storage_full, OwnedCacheFile, PartialDownload};

const SWEEP_INTERVAL: Duration = Duration::from_secs(60 * 60);

pub(crate) async fn execute_catalog_download(state: Arc<ModuleState>, record: JobRecord) {
    let result = run_catalog_download(&state, &record).await;
    if let Err(error) = result {
        let fail_state = state.clone();
        let job_id = record.job_id.clone();
        if let Err(error) = catalog_download_blocking(move || {
            let error = serde_json::to_value(error).expect("wire error");
            record_failure(&fail_state, job_id, error);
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

/// Failures of downloads that the store refused, by job id.
pub(crate) type UnwrittenFailures = Mutex<BTreeMap<String, Value>>;

/// Records that a download failed. If the store refuses, for example on a full
/// disk, the failure is kept in memory for `retry_unwritten_download_failures`:
/// until it is written, the job counts as running, and every request for the
/// model attaches to it instead of starting a new download.
fn record_failure(state: &ModuleState, job_id: String, error: Value) {
    let lock = download_publish_lock(&state.runtime, &job_id);
    let _publish = lock.lock().expect("publish lock");
    let _disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    match state.store.end_download_job(
        &job_id,
        store::DownloadEnd::Failed { error_json: &error },
        &CatalogCache(&state.model_cache),
        now_ms(),
    ) {
        Ok(store::DownloadTransition::Applied { .. }) => {
            state.runtime.admission_telemetry.record_job_failed()
        }
        // Somebody cancelled it in the meantime.
        Ok(_) => {}
        Err(refused) => {
            tracing::error!(%job_id, error = %refused,
                "download failure could not be stored; the next maintenance pass tries again");
            state
                .runtime
                .unwritten_download_failures
                .lock()
                .expect("unwritten download failures")
                .insert(job_id, error);
        }
    }
}

pub(crate) fn retry_unwritten_download_failures(state: &ModuleState) {
    let unwritten = std::mem::take(
        &mut *state
            .runtime
            .unwritten_download_failures
            .lock()
            .expect("unwritten download failures"),
    );
    for (job_id, error) in unwritten {
        record_failure(state, job_id, error);
    }
}

struct PlannedFile {
    upstream: catalog::Upstream,
    file: catalog::CatalogFile,
    /// Whether the job's total counts this file, because it was missing.
    counted: bool,
}

struct Plan {
    model: causes::Model,
    installs: Vec<store::CatalogInstallRecord>,
    files: Vec<PlannedFile>,
}

async fn run_catalog_download(
    state: &Arc<ModuleState>,
    record: &JobRecord,
) -> Result<(), WireOperationError> {
    let plan_state = state.clone();
    let plan_record = record.clone();
    let Some(plan) =
        catalog_download_blocking(move || plan_download(&plan_state, &plan_record)).await?
    else {
        return Ok(());
    };
    let client = catalog::download_client::build().map_err(|error| {
        network_error(
            "",
            format!(
                "downloads are not possible on this computer: {}",
                innermost(error.as_ref())
            ),
        )
    })?;
    let job = FileJob {
        state,
        job_id: &record.job_id,
        client: &client,
        model: &plan.model,
    };
    let all_files = async {
        let mut done = 0u64;
        for planned in &plan.files {
            if !job.provide(planned, &mut done).await? {
                return Ok(false);
            }
        }
        Ok::<_, WireOperationError>(true)
    };
    // A cancelled job ends here within a second, also while it waits for the
    // network, for its next try, or for another download of the same file.
    let complete = tokio::select! {
        complete = all_files => complete?,
        () = download_ended(state, &record.job_id) => false,
    };
    if !complete {
        return Ok(());
    }
    let commit_state = state.clone();
    let commit_record = record.clone();
    let committed = catalog_download_blocking(move || {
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
            .commit_download_job(&commit_record.job_id, &plan.installs, now_ms())
            .map_err(catalog_store_error)?
        {
            commit_state
                .runtime
                .admission_telemetry
                .record_job_completed();
            sync_installed_catalog_slots(&commit_state)?;
            return Ok(Some(plan.installs));
        }
        Ok(None)
    })
    .await?;
    if let Some((installs, entry)) = committed.zip(job_entry(state, record)) {
        let backends: Vec<_> = match entry.task.as_str() {
            "transcribe" => catalog_runtime::default_speech_backend(&state.runtime, entry)
                .into_iter()
                .cloned()
                .collect(),
            "read_page" => entry
                .backends
                .iter()
                .filter(|backend| {
                    installs
                        .iter()
                        .any(|install| install.backend == backend.backend)
                        && catalog_default::runnable(state, entry, backend)
                })
                .cloned()
                .collect(),
            _ => Vec::new(),
        };
        if !backends.is_empty() {
            let (state, entry) = (state.clone(), entry.clone());
            tokio::spawn(async move {
                for backend in backends {
                    catalog_runtime::check_installed_lane(state.clone(), entry.clone(), backend)
                        .await;
                }
            });
        }
    }
    Ok(())
}

fn plan_files(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    selected: Option<&[Value]>,
) -> Plan {
    let runnable = selected.map_or_else(
        || catalog_downloads::download_backends(state, entry, None).unwrap_or_default(),
        |selected| selected.iter().filter_map(Value::as_str).collect(),
    );
    let mut installs = Vec::new();
    let mut files = Vec::new();
    let mut planned = BTreeSet::new();
    for backend in runnable {
        let members = entry
            .backend_named_files(backend)
            .map(|(_, file)| {
                if planned.insert(file.sha256.clone()) {
                    files.push(PlannedFile {
                        upstream: file.upstream.as_ref().unwrap_or(&entry.upstream).clone(),
                        file: file.clone(),
                        counted: false,
                    });
                }
                store::CatalogInstallMember {
                    path: file.path.clone(),
                    digest: file.sha256.clone(),
                }
            })
            .collect();
        installs.push(store::CatalogInstallRecord {
            catalog_id: entry.id.clone(),
            manifest_digest: entry.manifest_digest(),
            backend: backend.into(),
            members,
        });
    }
    if !entry.backends.iter().any(|b| b.asr.is_some()) {
        // Legacy downloads have always fetched files in manifest order.
        files.sort_by_key(|planned| entry.files.iter().position(|f| f.path == planned.file.path));
    }
    Plan {
        installs,
        files,
        model: entry.into(),
    }
}

#[cfg(test)]
#[path = "catalog_download_job_tests.rs"]
mod processor_tests;

/// Checks sizes only. The download job checks the contents before installing.
pub(super) fn download_files_are_cached(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
) -> std::io::Result<bool> {
    let plan = plan_files(state, entry, None);
    if plan.installs.is_empty() {
        return Ok(false);
    }
    for planned in plan.files {
        let file = planned.file;
        match fs::metadata(state.model_cache.blob_path(&file.sha256)) {
            Ok(metadata) if metadata.is_file() && metadata.len() == file.size_bytes => {}
            Ok(_) => return Ok(false),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error),
        }
    }
    Ok(true)
}

fn plan_download(
    state: &ModuleState,
    record: &JobRecord,
) -> Result<Option<Plan>, WireOperationError> {
    use store::CatalogBlobCache;
    let entry = job_entry(state, record).ok_or_else(|| {
        let error = crate::catalog_runtime::catalog_unknown_error("download entry");
        match record
            .params_json
            .as_ref()
            .and_then(|params| params["catalog_id"].as_str())
        {
            Some(id) => error.because(causes::not_started(causes::model_unknown(id))),
            None => error,
        }
    })?;
    let _disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    if !download_active(state, &record.job_id)? {
        return Ok(None);
    }
    let selected = record
        .params_json
        .as_ref()
        .and_then(|params| params["backends"].as_array());
    let mut plan = plan_files(state, entry, selected.map(Vec::as_slice));
    let mut total = 0u64;
    let mut missing = 0u64;
    for planned in &mut plan.files {
        let file = &planned.file;
        let present = CatalogCache(&state.model_cache)
            .blob_size(&file.sha256)
            .ok()
            .flatten();
        if present != Some(file.size_bytes) {
            planned.counted = true;
            total = total.saturating_add(file.size_bytes);
            let partial = fs::metadata(state.model_cache.partial_path(&file.sha256))
                .map_or(0, |metadata| metadata.len());
            missing = missing.saturating_add(file.size_bytes.saturating_sub(partial));
        }
    }
    state
        .runtime
        .download_bytes
        .lock()
        .expect("download counters")
        .insert(record.job_id.clone(), (0, total));
    ensure_space(state.model_cache.root(), missing, plan.model.clone())?;
    Ok(Some(plan))
}

/// What the cache holds of a file, once this download may write it.
enum Held {
    /// The whole file. It was hashed, and the job answers for it now.
    Verified,
    Partial(PartialFile),
    /// The job has ended meanwhile.
    Ended,
}

struct FileJob<'a> {
    state: &'a Arc<ModuleState>,
    job_id: &'a str,
    client: &'a reqwest::Client,
    model: &'a causes::Model,
}

impl FileJob<'_> {
    /// Brings one file into the cache. False when the job has ended meanwhile.
    /// `done` sums up the sizes of the files that the job's total counts.
    async fn provide(
        &self,
        planned: &PlannedFile,
        done: &mut u64,
    ) -> Result<bool, WireOperationError> {
        let file = &planned.file;
        let claim = self.claim(file).await?;
        let state = self.state.clone();
        let job_id = self.job_id.to_owned();
        let look_file = file.clone();
        let model = self.model.clone();
        let held = catalog_download_blocking(move || {
            look_for_file(&state, &job_id, &look_file, claim, &model)
        })
        .await?;
        let partial = match held {
            Held::Ended => return Ok(false),
            Held::Verified => {
                if planned.counted {
                    // Another download fetched it while this one waited.
                    *done += file.size_bytes;
                    self.report(*done);
                }
                return Ok(true);
            }
            Held::Partial(partial) => partial,
        };
        if !planned.counted {
            // The file looked complete when the plan was made, so its size wasn't
            // counted, but the cache check has now found it damaged.
            if let Some(counts) = self.counters().get_mut(self.job_id) {
                counts.1 = counts.1.saturating_add(file.size_bytes);
            }
        }
        let url = huggingface_resolve_url(
            &self.state.runtime.hf_endpoint,
            &planned.upstream.hf_repo,
            &planned.upstream.revision,
            &file.path,
        )
        .map_err(artifact_invalid_error)?;
        validate_resolved_asset(&url, Some(&file.sha256), &self.state.runtime.hf_endpoint)
            .map_err(artifact_invalid_error)?;
        let source = HttpSource {
            client: self.client,
            url: &url,
        };
        let before = *done;
        let partial = fetch(
            &source,
            partial,
            file.size_bytes,
            self.state.runtime.download_timing,
            |len| self.report(before.saturating_add(len)),
        )
        .await
        .map_err(|error| fetch_error(file, &url, error, self.model))?;
        let state = self.state.clone();
        let job_id = self.job_id.to_owned();
        let publish_file = file.clone();
        let model = self.model.clone();
        let published = catalog_download_blocking(move || {
            publish(&state, &job_id, &publish_file, partial, url, &model)
        })
        .await?;
        *done += file.size_bytes;
        Ok(published)
    }

    /// Waits until no other download writes this file. The one that waits then
    /// finds the file finished, or continues it where the other one stopped.
    async fn claim(
        &self,
        file: &catalog::CatalogFile,
    ) -> Result<PartialDownload, WireOperationError> {
        loop {
            let state = self.state.clone();
            let claim_file = file.clone();
            let model = self.model.clone();
            let claim = catalog_download_blocking(move || {
                state
                    .model_cache
                    .claim_partial(&claim_file.sha256)
                    .map_err(|error| cache_write_error(&claim_file, error, &model))
            })
            .await?;
            if let Some(claim) = claim {
                return Ok(claim);
            }
            tokio::time::sleep(self.state.runtime.download_timing.look).await;
        }
    }

    fn counters(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, (u64, u64)>> {
        self.state
            .runtime
            .download_bytes
            .lock()
            .expect("download counters")
    }

    fn report(&self, done: u64) {
        if let Some(counts) = self.counters().get_mut(self.job_id) {
            counts.0 = done;
        }
    }
}

/// Uses the file in the cache if its content is right, deletes it if it is
/// damaged, and otherwise opens the partial download.
fn look_for_file(
    state: &ModuleState,
    job_id: &str,
    file: &catalog::CatalogFile,
    claim: PartialDownload,
    model: &causes::Model,
) -> Result<Held, WireOperationError> {
    let path = state.model_cache.blob_path(&file.sha256);
    // Hash outside the shared locks: other models load meanwhile.
    let actual = settled_file_digest(&path, hash_model_file)?;
    let lock = download_publish_lock(&state.runtime, job_id);
    if let Some(actual) = actual {
        let intact = actual == file.sha256;
        let reuse = {
            let _publish = lock.lock().expect("publish lock");
            let _disk = state
                .runtime
                .catalog_disk
                .lock()
                .expect("catalog disk lock");
            if intact {
                state
                    .store
                    .root_reused_download_blob(
                        job_id,
                        &file.sha256,
                        file.size_bytes,
                        &CatalogCache(&state.model_cache),
                    )
                    .map_err(catalog_store_error)?
            } else {
                let size = fs::metadata(&path).ok().map(|metadata| metadata.len());
                let error = catalog_artifact_error(file, Some(actual), size);
                quarantine_catalog_file(state, &file.sha256, &error)?;
                store::DownloadReuse::Absent
            }
        };
        match reuse {
            store::DownloadReuse::Rooted => {
                catalog_test_barrier("pre-publish", job_id);
                return Ok(Held::Verified);
            }
            store::DownloadReuse::Stopped(_) => return Ok(Held::Ended),
            store::DownloadReuse::Absent => {}
        }
    }
    let partial = {
        // A cancel deletes the partial file under this lock, so the file can't
        // appear after the cancel has looked for it.
        let _publish = lock.lock().expect("publish lock");
        if !state
            .store
            .advance_download_job(job_id, "downloading", now_ms())
            .map_err(catalog_store_error)?
        {
            return Ok(Held::Ended);
        }
        PartialFile::open(claim).map_err(|error| write_error(file, &error, model))?
    };
    partial
        .resume(file.size_bytes)
        .map(Held::Partial)
        .map_err(|error| write_error(file, &error, model))
}

/// Checks the finished file and moves it into the cache. False when the job
/// has ended meanwhile.
fn publish(
    state: &ModuleState,
    job_id: &str,
    file: &catalog::CatalogFile,
    partial: PartialFile,
    source_url: String,
    model: &causes::Model,
) -> Result<bool, WireOperationError> {
    let size = partial.len();
    let (claim, digest) = partial
        .finish()
        .map_err(|error| write_error(file, &error, model))?;
    if !state
        .store
        .advance_download_job(job_id, "verifying", now_ms())
        .map_err(catalog_store_error)?
    {
        return Ok(false);
    }
    if digest != file.sha256 || size != file.size_bytes {
        discard_partial(claim);
        return Err(catalog_artifact_error(file, Some(digest), Some(size))
            .because(causes::download_damaged(model.clone())));
    }
    catalog_test_barrier("pre-publish", job_id);
    let lock = download_publish_lock(&state.runtime, job_id);
    let _publish = lock.lock().expect("publish lock");
    let _disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    match state
        .store
        .record_download_publication(job_id, &file.sha256, &CatalogCache(&state.model_cache))
        .map_err(catalog_store_error)?
    {
        store::DownloadPublication::Stopped(_) => return Ok(false),
        store::DownloadPublication::Proceed { .. } => {}
    }
    let format = match file.role.as_str() {
        "projector" => "gguf",
        "model" if file.path.ends_with(".gguf") => "gguf",
        "model" => "safetensors",
        _ => "json",
    };
    state
        .model_cache
        .ingest_owned(OwnedCacheFile {
            path: claim.path(),
            digest: &file.sha256,
            source_url,
            format: format.into(),
        })
        .map_err(|error| cache_write_error(file, error, model))?;
    Ok(true)
}

fn network_error(file: &str, message: String) -> WireOperationError {
    catalog_wire_error(
        "download_failed",
        json!({"file":file,"reason":"network","http_status":null}),
        message,
    )
}

fn fetch_error(
    file: &catalog::CatalogFile,
    url: &str,
    error: FetchError,
    model: &causes::Model,
) -> WireOperationError {
    let name = &file.path;
    let host = Url::parse(url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_owned))
        .unwrap_or_else(|| "the server".into());
    let network = |cause: String| {
        network_error(
            name,
            format!(
                "{name} could not be downloaded from {host} ({cause}); check the network \
                 connection and download the model again, the part that arrived is kept"
            ),
        )
    };
    match error {
        FetchError::Network(message) => {
            network(message).because(causes::download_lost_connection(model.clone()))
        }
        FetchError::Secure { message, fault } => network(message)
            .because(
                (fault == cortexkit_tls::Fault::Untrusted)
                    .then(|| causes::download_certificate_refused(model.clone())),
            )
            // A redirect may have led to another server than `host`, so no name is given.
            .because(fault.cause(None)),
        FetchError::UnexpectedReply(message) | FetchError::OtherTransport(message) => {
            network(message)
        }
        FetchError::Status(status) => catalog_wire_error(
            "download_failed",
            json!({"file":name,"reason":"http_status","http_status":status}),
            format!(
                "{host} answered with HTTP status {status} instead of sending {name}; \
                 download the model again later, the part that arrived is kept"
            ),
        )
        .because(causes::download_refused(model.clone(), Some(status))),
        FetchError::TooLong { received } => catalog_artifact_error(file, None, Some(received))
            .because(causes::download_damaged(model.clone())),
        FetchError::Disk(error) => write_error(file, &error, model),
    }
}

fn write_error(
    file: &catalog::CatalogFile,
    error: &std::io::Error,
    model: &causes::Model,
) -> WireOperationError {
    let name = &file.path;
    if is_storage_full(error) {
        return storage_full_error(
            Some(name),
            format!(
                "the disk is full, so {name} could not be saved; free some space and download \
                 the model again, the part that arrived is kept"
            ),
        )
        .because(causes::no_room_for_model(model.clone(), None, None));
    }
    catalog_store_error(format!(
        "{name} could not be saved in the models folder ({error}); check the folder and download \
         the model again"
    ))
}

fn cache_write_error(
    file: &catalog::CatalogFile,
    error: ModelCacheError,
    model: &causes::Model,
) -> WireOperationError {
    match error {
        ModelCacheError::Io { source, .. } => write_error(file, &source, model),
        error => write_error(file, &std::io::Error::other(error), model),
    }
}

fn download_active(state: &ModuleState, job_id: &str) -> Result<bool, WireOperationError> {
    Ok(state
        .store
        .get_job(job_id)
        .map_err(catalog_store_error)?
        .is_some_and(|job| store::is_download_non_terminal(&job.state)))
}

/// Returns once the job has ended, which a cancel does from another task.
async fn download_ended(state: &Arc<ModuleState>, job_id: &str) {
    loop {
        tokio::time::sleep(state.runtime.download_timing.look).await;
        let state = state.clone();
        let job_id = job_id.to_owned();
        // A store that can't be read says nothing about the job.
        if let Ok(false) = catalog_download_blocking(move || download_active(&state, &job_id)).await
        {
            return;
        }
    }
}

fn job_entry<'a>(state: &'a ModuleState, record: &JobRecord) -> Option<&'a catalog::CatalogEntry> {
    state
        .runtime
        .release_catalog
        .entry(record.params_json.as_ref()?["catalog_id"].as_str()?)
}

/// Every file a download job may want across the model's backends.
fn job_files(state: &ModuleState, record: &JobRecord) -> BTreeSet<String> {
    let Some(entry) = job_entry(state, record) else {
        return BTreeSet::new();
    };
    let selected = record
        .params_json
        .as_ref()
        .and_then(|params| params["backends"].as_array());
    entry
        .files
        .iter()
        .filter(|file| {
            selected.is_none_or(|rows| {
                file.backends
                    .iter()
                    .any(|backend| rows.iter().any(|row| row == backend))
            })
        })
        .map(|file| file.sha256.clone())
        .collect()
}

fn files_of_active_downloads(state: &ModuleState) -> Result<BTreeSet<String>, SynapseStoreError> {
    Ok(state
        .store
        .active_download_jobs()?
        .iter()
        .flat_map(|job| job_files(state, job))
        .collect())
}

/// Deletes the partial files of a job that was just cancelled, except those
/// that another running download still wants. The caller holds the publish lock
/// of the job, so the job can't open one of them any more.
pub(crate) fn delete_cancelled_partials(state: &ModuleState, record: &JobRecord) {
    let needed = match files_of_active_downloads(state) {
        Ok(needed) => needed,
        Err(error) => {
            tracing::warn!(%error, "kept the partial files of a cancelled download");
            return;
        }
    };
    for digest in job_files(state, record).difference(&needed) {
        if let Err(error) = state.model_cache.remove_partial(digest) {
            tracing::warn!(%error, "could not delete a partial file of a cancelled download");
        }
    }
}

/// Deletes what failed downloads left and nobody has asked for in a week.
pub(crate) fn sweep_abandoned_downloads(state: &ModuleState) {
    let _disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    match state
        .store
        .delete_abandoned_downloads(&CatalogCache(&state.model_cache), now_ms())
    {
        Ok(0) => {}
        Ok(freed) => {
            tracing::info!(target: "maintenance", freed, "deleted files of abandoned downloads");
        }
        Err(error) => tracing::warn!(target: "maintenance", %error,
            "could not delete the files of abandoned downloads"),
    }
    let age = Duration::from_millis(store::ABANDONED_DOWNLOAD_TTL_MS);
    let swept = files_of_active_downloads(state)
        .map_err(|error| error.to_string())
        .and_then(|needed| {
            let cutoff = SystemTime::now().checked_sub(age).unwrap_or(UNIX_EPOCH);
            state
                .model_cache
                .remove_partials_unused_since(cutoff, &needed)
                .map_err(|error| error.to_string())
        });
    if let Err(error) = swept {
        tracing::warn!(target: "maintenance", %error, "could not delete old partial downloads");
    }
}

/// Sweeps now and every hour, for an engine that runs for weeks.
pub(crate) fn start_download_sweep(state: &Arc<ModuleState>) {
    let state = Arc::downgrade(state);
    tokio::spawn(async move {
        loop {
            let Some(state) = state.upgrade() else {
                break;
            };
            let _ = tokio::task::spawn_blocking(move || sweep_abandoned_downloads(&state)).await;
            tokio::time::sleep(SWEEP_INTERVAL).await;
        }
    });
}

#[cfg(test)]
#[path = "catalog_download_tests.rs"]
mod tests;
