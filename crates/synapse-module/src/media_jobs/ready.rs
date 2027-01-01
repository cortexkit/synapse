//! Loads a speech model without a recording: to check it, or so that the next
//! recording doesn't wait for it.
use super::*;
use tokio::time::Instant;

/// How long a model stays after `media.prepare`: a recording that begins then
/// may take ten minutes before it arrives.
const PREPARED_LIMIT: Duration = Duration::from_secs(15 * 60);
/// The pause after a failed load of the kept model. It mostly fails because
/// another program holds the memory.
const KEEP_RETRY: Duration = Duration::from_secs(10 * 60);

#[derive(Default)]
pub(super) struct Ready {
    /// The person's choice that the speech model never leaves memory.
    keep_loaded: std::sync::atomic::AtomicBool,
    keep_failed: Mutex<Option<Instant>>,
    /// Lanes that a hint loads now, so that many hints start one load.
    preparing: Mutex<BTreeSet<String>>,
}

/// Checks a speech install without keeping a new host in memory. A recording
/// that reached the lane first can keep the host it already loaded.
pub(crate) async fn revalidate(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
) -> Result<(), WireOperationError> {
    load(state, entry, backend, false).await
}

/// Loads the lane's model, and leaves it in memory if it is to `stay`.
async fn load(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    stay: bool,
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
                    "speech lane is busy; the load without a recording was skipped",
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
        let already_loaded = cached.loaded();
        // Only the check of an install also measures its speed.
        let result = if backend.asr.is_some() {
            asr::ensure_asr(&state, &entry, &backend, &mut cached, !stay).and_then(|()| {
                if stay {
                    asr::read_names_ahead(&mut cached)
                } else {
                    Ok(())
                }
            })
        } else {
            ensure_host(&state, &entry, &backend, &check, &mut cached, !stay)
        };
        if !stay && !already_loaded && cached.loaded() {
            cached.release(&state.runtime, &lane);
        }
        residency::finished(&state, lane);
        result
    })
    .await
    .map_err(|error| transient_model_load_error(format!("speech load: {error}")))?
}

/// `media.prepare`: somebody will probably send a recording soon. The answer
/// says nothing about the load, and a model that can't get ready isn't an error
/// here: the recording itself reports it.
pub(super) async fn prepare(state: &Arc<ModuleState>, params: Value) -> Answer<Value> {
    let members = params.as_object().ok_or_else(|| invalid("params"))?;
    if let Some(unknown) = members
        .keys()
        .find(|name| !matches!(name.as_str(), "kind" | "model"))
    {
        return Err(invalid(unknown));
    }
    let kind = string(&params, "kind")?;
    let model = match params.get("model") {
        None => None,
        Some(_) => Some(string(&params, "model")?.to_owned()),
    };
    if kind != "transcribe" {
        return Ok(json!({}));
    }
    let state = state.clone();
    blocking(move || {
        let chosen = match model {
            Some(model) => select(&state, &model).ok(),
            None => voice_model(&state),
        };
        if let Some((entry, backend)) = chosen {
            prepare_lane(&state, entry, backend);
        }
        Ok(json!({}))
    })
    .await
}

fn prepare_lane(
    state: &Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
) {
    let lane = backend.lane_id(&entry.id);
    residency::stay(state, lane.clone(), PREPARED_LIMIT);
    let ready = &state.runtime.media.ready;
    if !ready
        .preparing
        .lock()
        .expect("speech hints")
        .insert(lane.clone())
    {
        return;
    }
    let state = state.clone();
    tokio::spawn(async move {
        let result = load(state.clone(), entry, backend, true).await;
        let ready = &state.runtime.media.ready;
        ready.preparing.lock().expect("speech hints").remove(&lane);
        if let Err(error) = result {
            tracing::info!(target: "media", lane_id = %lane, code = %error.code,
                error = %error.message, "speech model not ready ahead of the recording");
        }
    });
}

/// The model that writes voice messages: Qwen3-ASR if it can, because it takes
/// names and knows more languages, otherwise another installed one.
fn voice_model(state: &ModuleState) -> Option<(catalog::CatalogEntry, catalog::CatalogBackend)> {
    let mut installed: Vec<_> = state
        .runtime
        .release_catalog
        .models
        .iter()
        .filter(|entry| entry.task == "transcribe")
        .filter_map(|entry| select(state, &entry.id).ok())
        .filter(|(entry, backend)| {
            catalog_installed(state, entry, &backend.backend).unwrap_or(false)
        })
        .collect();
    installed.sort_by_key(|(_, backend)| backend.asr.is_none());
    installed.into_iter().next()
}

/// The person's setting. It counts at once in both directions.
pub(crate) fn set_keep_loaded(state: &Arc<ModuleState>, keep: bool) {
    let ready = &state.runtime.media.ready;
    let before = ready
        .keep_loaded
        .swap(keep, std::sync::atomic::Ordering::SeqCst);
    if before != keep {
        tracing::info!(target: "lifecycle", keep_loaded = keep, "speech model residency changed");
        *ready.keep_failed.lock().expect("kept speech model") = None;
        let state = state.clone();
        tokio::task::spawn_blocking(move || keep_loaded(&state));
    }
}

/// The lane that isn't released for being idle.
pub(super) fn kept_lane(state: &ModuleState) -> Option<String> {
    let ready = &state.runtime.media.ready;
    ready
        .keep_loaded
        .load(std::sync::atomic::Ordering::SeqCst)
        .then(|| voice_model(state))
        .flatten()
        .map(|(entry, backend)| backend.lane_id(&entry.id))
}

/// Loads the kept model if it isn't in memory: after a start, a download, a
/// crash, a pause, or once there is room for it again.
pub(super) fn keep_loaded(state: &Arc<ModuleState>) {
    let Some(lane) = kept_lane(state) else {
        return;
    };
    let ready = &state.runtime.media.ready;
    let failed = *ready.keep_failed.lock().expect("kept speech model");
    if failed.is_some_and(|at| at.elapsed() < KEEP_RETRY) {
        return;
    }
    match lane_cache(&state.runtime, &lane).try_lock() {
        Ok(cached) if !cached.loaded() => {}
        // It's loaded, or a recording is loading or using it now.
        _ => return,
    }
    let Ok((entry, backend)) = select(state, &lane) else {
        return;
    };
    let state = state.clone();
    tokio::spawn(async move {
        if let Err(error) = load(state.clone(), entry, backend, true).await {
            let ready = &state.runtime.media.ready;
            *ready.keep_failed.lock().expect("kept speech model") = Some(Instant::now());
            tracing::warn!(target: "media", lane_id = %lane, code = %error.code,
                error = %error.message, "could not load the speech model that stays loaded");
        }
    });
}

#[cfg(test)]
mod tests;
