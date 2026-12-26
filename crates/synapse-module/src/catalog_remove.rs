//! `models.remove`: takes a model's lanes out of use, removes its install and
//! deletes its files together with everything built from them.
//!
//! Order of work:
//! 1. The lanes are quiet: their guards are held, so no work runs on them and
//!    none can start until the removal has ended.
//! 2. Under `catalog_disk`, the last check for holders and the deletion of the
//!    install, member and self-check rows. From here on the model is gone.
//! 3. Loaded engines are stopped, without the lock.
//! 4. Under `catalog_disk` again, the files are deleted.
//!
//! Deleting files cannot be rolled back, so it runs only after the rows are
//! gone: a crash or a failed deletion leaves unreferenced bytes on disk, never
//! rows naming files that are gone.

use super::*;
use store::CatalogBlobCache;
use tokio::time::Instant as Deadline;

/// How long a removal waits for running work to end.
const WAIT_FOR_WORK: Duration = Duration::from_secs(10);
/// Pause before another look at work that signals nothing when it ends.
const LOOK_AGAIN: Duration = Duration::from_millis(50);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelsRemoveParams {
    catalog_id: String,
}

pub(crate) async fn models_remove(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let params: ModelsRemoveParams = match serde_json::from_value(params) {
        Ok(p) => p,
        Err(e) => return channel_error("invalid_request", e.to_string()),
    };
    let entry = match catalog_entry_for_management(&state.runtime, &params.catalog_id) {
        Ok(entry) => entry.clone(),
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    match remove(&state, Arc::new(entry)).await {
        Ok(removed) => result_outcome(removed),
        Err(error) => result_outcome(error_payload(&state, error)),
    }
}

async fn on_blocking_pool<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, WireOperationError> + Send + 'static,
) -> Result<T, WireOperationError> {
    tokio::task::spawn_blocking(work).await.map_err(|error| {
        WireOperationError::from_stable(
            StableError::engine_crashed(Some(250)),
            format!("removing the model failed: {error}"),
        )
    })?
}

async fn remove(
    state: &Arc<ModuleState>,
    entry: Arc<catalog::CatalogEntry>,
) -> Result<Value, WireOperationError> {
    let deadline = Deadline::now() + WAIT_FOR_WORK;
    loop {
        let holders = match attempt(state, &entry, deadline).await? {
            Attempt::Removed(reply) => return Ok(reply),
            Attempt::Busy(holders) => holders,
        };
        if Deadline::now() >= deadline {
            return Err(in_use(
                &entry,
                holders,
                format!(
                    "{0} is still working; remove it again when that work has finished",
                    entry.id
                ),
            ));
        }
        tokio::time::sleep_until(deadline.min(Deadline::now() + LOOK_AGAIN)).await;
    }
}

enum Attempt {
    Removed(Value),
    Busy(Vec<Value>),
}

async fn attempt(
    state: &Arc<ModuleState>,
    entry: &Arc<catalog::CatalogEntry>,
    deadline: Deadline,
) -> Result<Attempt, WireOperationError> {
    // Look before taking any guard: a batch job must reach its lane to end.
    let holders = {
        let (state, entry) = (state.clone(), entry.clone());
        on_blocking_pool(move || {
            refuse_lasting_holders(&state, &entry)?;
            running_work(&state, &entry)
        })
        .await?
    };
    if !holders.is_empty() {
        return Ok(Attempt::Busy(holders));
    }
    let mut lanes = Vec::new();
    for backend in &entry.backends {
        let lane = backend.lane_id(&entry.id);
        let quiet = if entry.task == "transcribe" {
            media_jobs::QuietLane::take(&state.runtime, &lane, deadline)
                .await
                .map(QuietLane::Speech)
        } else {
            QuietModel::take(&state.runtime, &lane, deadline)
                .await
                .map(QuietLane::Model)
        };
        let Some(quiet) = quiet else {
            return Ok(Attempt::Busy(lane_holders(&state.runtime, &lane)));
        };
        lanes.push(quiet);
    }
    let (state, entry) = (state.clone(), entry.clone());
    on_blocking_pool(move || {
        // Owned by this task until it ends, even if the caller stops waiting:
        // nothing can load the lanes while their files are being deleted.
        let mut lanes = lanes;
        let removed = {
            let _disk = state
                .runtime
                .catalog_disk
                .lock()
                .expect("catalog disk lock");
            refuse_lasting_holders(&state, &entry)?;
            let holders = running_work(&state, &entry)?;
            if !holders.is_empty() {
                return Ok(Attempt::Busy(holders));
            }
            remove_install(&state, &entry)?
        };
        for lane in &mut lanes {
            if let Err(error) = lane.unload() {
                tracing::warn!(lane_id = %lane.id(), code = %error.code, error = %error.message,
                    "could not stop a removed model's engine");
            }
            if matches!(lane, QuietLane::Speech(_)) {
                media_jobs::forget_engine(&state.runtime, lane.id());
            }
            // The crashes outlive the engine. Left alone, they would refuse the
            // first requests to a model that has just been downloaded again.
            state.runtime.end_lane_rest(lane.id());
        }
        let freed = {
            let _disk = state
                .runtime
                .catalog_disk
                .lock()
                .expect("catalog disk lock");
            delete_files(&state, &entry, &removed.digests)
        };
        Ok(Attempt::Removed(
            json!({"catalog_id":entry.id,"removed_manifests":removed.manifests,"freed_bytes":freed}),
        ))
    })
    .await
}

fn in_use(
    entry: &catalog::CatalogEntry,
    holders: Vec<Value>,
    message: String,
) -> WireOperationError {
    catalog_wire_error(
        "model_in_use",
        json!({"catalog_id":entry.id,"holders":holders}),
        message,
    )
}

/// Refuses for what waiting ten seconds won't change: a running download, or an
/// installed model that can't work without this one.
fn refuse_lasting_holders(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
) -> Result<(), WireOperationError> {
    let download = |entry: &catalog::CatalogEntry| {
        state
            .store
            .active_download_job(&catalog_request_digest(entry))
            .map_err(catalog_store_error)
    };
    if let Some(job) = download(entry)? {
        return Err(in_use(
            entry,
            vec![json!({"kind":"job","job_id":job.job_id})],
            format!(
                "{0} is being downloaded; remove it when the download has finished",
                entry.id
            ),
        ));
    }
    for dependent in &state.runtime.release_catalog.models {
        let lanes = dependent
            .backends
            .iter()
            .filter(|backend| {
                backend
                    .asr
                    .as_ref()
                    .is_some_and(|asr| asr.companion == entry.id)
            })
            .collect::<Vec<_>>();
        if lanes.is_empty() {
            continue;
        }
        let mut installed = false;
        for backend in lanes {
            installed |= catalog_installed(state, dependent, &backend.backend)?;
        }
        // An unfinished download may rely on the copy that is installed now.
        if installed || download(dependent)?.is_some() {
            return Err(in_use(
                entry,
                vec![json!({"kind":"installed_model","model_id":dependent.id})],
                format!(
                    "{0} can't be removed while {1} is installed, because {1} takes its word times from it; remove {1} first",
                    entry.id, dependent.id
                ),
            ));
        }
    }
    Ok(())
}

/// Work on the model that ends by itself.
fn running_work(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
) -> Result<Vec<Value>, WireOperationError> {
    let mut holders = state
        .runtime
        .catalog_jobs
        .lock()
        .expect("catalog jobs")
        .iter()
        .filter(|(_, id)| **id == entry.id)
        .map(|(job, _)| json!({"kind":"job","job_id":job}))
        .collect::<Vec<_>>();
    for backend in &entry.backends {
        holders.extend(load_and_check_holders(
            &state.runtime,
            &backend.lane_id(&entry.id),
        ));
    }
    holders.extend(media_jobs::holders(state, entry)?);
    Ok(holders)
}

fn load_and_check_holders(runtime: &RuntimeState, lane: &str) -> Vec<Value> {
    let mut holders = Vec::new();
    let loading = runtime
        .catalog_loads
        .lock()
        .expect("catalog loads")
        .contains_key(lane)
        || model_slot_snapshot(runtime, lane).is_some_and(|slot| {
            matches!(
                slot.state,
                ModelRuntimeState::Loading | ModelRuntimeState::Validating
            )
        });
    if loading {
        holders.push(json!({"kind":"request","lease_id":format!("catalog-load:{lane}")}));
    }
    if let Some(check_id) = runtime
        .self_check_holders
        .lock()
        .expect("self-check holders")
        .get(lane)
    {
        holders.push(json!({"kind":"self_check","check_id":check_id}));
    }
    holders
}

/// What to name when a lane did not come to rest in time.
fn lane_holders(runtime: &RuntimeState, lane: &str) -> Vec<Value> {
    let holders = load_and_check_holders(runtime, lane);
    if holders.is_empty() {
        vec![json!({"kind":"request","lease_id":lane})]
    } else {
        holders
    }
}

enum QuietLane {
    Model(QuietModel),
    Speech(media_jobs::QuietLane),
}

impl QuietLane {
    fn id(&self) -> &str {
        match self {
            Self::Model(model) => &model.parked.lane,
            Self::Speech(lane) => lane.lane(),
        }
    }

    fn unload(&mut self) -> Result<(), WireOperationError> {
        match self {
            Self::Model(model) => match model.parked.model.take() {
                Some(model) => unload_embedding_model_blocking(model),
                None => Ok(()),
            },
            Self::Speech(lane) => lane.unload(),
        }
    }
}

/// An embedding or reranking lane that nothing uses and nothing can load.
struct QuietModel {
    parked: ParkedModel,
    _serving: tokio::sync::OwnedRwLockWriteGuard<()>,
    _lifecycle: tokio::sync::OwnedMutexGuard<()>,
}

impl QuietModel {
    /// Waits for the lane's running requests until `deadline`. `None` means
    /// that it is still in use, and leaves the lane as it was.
    async fn take(runtime: &Arc<RuntimeState>, lane: &str, deadline: Deadline) -> Option<Self> {
        let lifecycle =
            tokio::time::timeout_at(deadline, catalog_lane_lock(runtime, lane).lock_owned())
                .await
                .ok()?;
        // With the model out of its slot and the lane lock held, new requests
        // can neither find it nor load it. Those that already have it finish
        // first; without this step a steady stream of requests could keep the
        // removal waiting for as long as it lasts.
        let parked = ParkedModel::take(runtime, lane);
        while parked
            .model
            .as_ref()
            .is_some_and(|model| Arc::strong_count(model) > 1)
        {
            if Deadline::now() >= deadline {
                return None;
            }
            tokio::time::sleep_until(deadline.min(Deadline::now() + LOOK_AGAIN)).await;
        }
        let serving =
            tokio::time::timeout_at(deadline, lane_serving_gate(runtime, lane).write_owned())
                .await
                .ok()?;
        Some(Self {
            parked,
            _serving: serving,
            _lifecycle: lifecycle,
        })
    }
}

/// A loaded model taken out of its slot. It goes back unless it was unloaded.
struct ParkedModel {
    runtime: Arc<RuntimeState>,
    lane: String,
    model: Option<Arc<EmbeddingModel>>,
}

impl ParkedModel {
    fn take(runtime: &Arc<RuntimeState>, lane: &str) -> Self {
        let mut catalog = runtime.catalog.lock().expect("runtime catalog");
        let model = catalog.get_mut(lane).and_then(|slot| {
            let model = slot.loaded.take()?;
            slot.state = ModelRuntimeState::Unloaded;
            slot.notify.notify_waiters();
            Some(model)
        });
        drop(catalog);
        Self {
            runtime: runtime.clone(),
            lane: lane.into(),
            model,
        }
    }
}

impl Drop for ParkedModel {
    fn drop(&mut self) {
        let Some(model) = self.model.take() else {
            return;
        };
        if let Ok(mut catalog) = self.runtime.catalog.lock() {
            if let Some(slot) = catalog.get_mut(&self.lane) {
                if slot.loaded.is_none() {
                    slot.loaded = Some(model);
                    slot.state = ModelRuntimeState::Ready;
                    slot.notify.notify_waiters();
                }
            }
        }
    }
}

struct RemovedInstall {
    manifests: BTreeSet<String>,
    /// The blobs that belonged to the model, downloaded and converted.
    digests: BTreeSet<String>,
}

/// Deletes every row of the model's installs. Call under `catalog_disk`.
fn remove_install(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
) -> Result<RemovedInstall, WireOperationError> {
    let manifests = state
        .store
        .catalog_installs(&entry.id)
        .map_err(catalog_store_error)?
        .into_iter()
        .map(|install| install.manifest_digest)
        .collect();
    let mut digests = catalog_disk::converted_digests(entry)?;
    invalidate_validated_readiness(&state.runtime);
    let members = state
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
            for table in [
                "catalog_install_members",
                "catalog_installs",
                "catalog_file_verifications",
                "catalog_self_checks",
            ] {
                tx.execute(
                    &format!("DELETE FROM {table} WHERE catalog_id=?1"),
                    [&entry.id],
                )?;
            }
            Ok(digests)
        })
        .map_err(catalog_store_error)?;
    digests.extend(members);
    invalidate_validated_readiness(&state.runtime);
    {
        let mut slots = state.runtime.catalog.lock().expect("runtime catalog");
        for b in &entry.backends {
            slots.remove(&b.lane_id(&entry.id));
        }
    }
    // A removed lane may have carried a failed self-check finding.
    state.runtime.findings_changed.notify_one();
    Ok(RemovedInstall { manifests, digests })
}

/// Deletes each of `digests` that no install, download, registration or pin
/// still references, the owned Metal packages left without roots, and the
/// converted files Qwen3-ASR keeps in a folder of its own. Returns the bytes
/// actually freed. A failed check or deletion is logged and skipped: the model
/// is already gone from the store, and removing it again retries. Call under
/// `catalog_disk`.
fn delete_files(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    digests: &BTreeSet<String>,
) -> u64 {
    let cache = CatalogCache(&state.model_cache);
    let mut freed = 0u64;
    // The rows of the other models don't name the packages converted from them.
    match catalog_disk::digests_in_use(state) {
        Ok(in_use) => {
            for digest in digests.difference(&in_use) {
                freed = freed.saturating_add(delete_unrooted_blob(state, &cache, digest));
            }
        }
        Err(error) => {
            tracing::warn!(error = %error.message, "could not list the files of the remaining models after removal");
        }
    }
    match state
        .store
        .sqlite()
        .with_conn_fenced(|tx| reclaim_unrooted_owned_packages(tx, &state.model_cache))
    {
        Ok(bytes) => freed = freed.saturating_add(bytes),
        Err(error) => {
            tracing::warn!(%error, "could not reclaim unrooted owned packages after removal");
        }
    }
    if entry.backends.iter().any(|backend| backend.asr.is_some()) {
        match remove_qwen_asr_derived(state.model_cache.root()) {
            Ok(bytes) => freed = freed.saturating_add(bytes),
            Err(error) => {
                tracing::warn!(%error, "could not delete the converted speech model files after removal");
            }
        }
    }
    freed
}

fn delete_unrooted_blob(state: &ModuleState, cache: &CatalogCache<'_>, digest: &str) -> u64 {
    let referenced = state
        .store
        .sqlite()
        .with_conn_fenced(|tx| catalog_blob_referenced(tx, digest));
    match referenced {
        Ok(false) => {}
        Ok(true) => return 0,
        Err(error) => {
            tracing::warn!(%digest, %error, "could not check catalog blob roots after removal");
            return 0;
        }
    }
    match cache.is_pinned(digest) {
        Ok(false) => {}
        Ok(true) => return 0,
        Err(error) => {
            tracing::warn!(%digest, %error, "could not read catalog blob pins after removal");
            return 0;
        }
    }
    match cache.delete_blob(digest) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!(%digest, %error, "could not unlink unrooted catalog blob after removal");
            0
        }
    }
}
