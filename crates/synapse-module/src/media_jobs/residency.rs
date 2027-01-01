use super::{catalog, clock_ms, lane_serving_gate, ready, ModuleState, RuntimeState};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;
use tokio::time::Instant;

const MEDIA_IDLE_LIMIT: Duration = Duration::from_secs(10 * 60);

// The wall time in milliseconds is kept beside the monotonic one, which stands
// still while a Mac or Linux computer sleeps.
pub(super) type LastFinished = Mutex<BTreeMap<String, (Instant, u64)>>;

pub(super) fn companion_lane(
    runtime: &RuntimeState,
    backend: &catalog::CatalogBackend,
) -> Option<String> {
    backend.asr.as_ref()?;
    let (entry, companion) = super::asr::resolve_companion(runtime, backend).ok()?;
    Some(companion.lane_id(&entry.id))
}

/// The Qwen3-ASR lanes that use this lane as their companion.
pub(super) fn dependents<'a>(
    runtime: &'a RuntimeState,
    id: &'a str,
) -> impl Iterator<Item = String> + 'a {
    runtime
        .release_catalog
        .models
        .iter()
        .flat_map(move |entry| {
            entry
                .backends
                .iter()
                .filter(move |backend| companion_lane(runtime, backend).as_deref() == Some(id))
                .map(move |backend| backend.lane_id(&entry.id))
        })
}

pub(super) fn finished(state: &ModuleState, lane: String) {
    stay(state, lane, MEDIA_IDLE_LIMIT);
}

/// Keeps the lane's model for this long, or longer if somebody asked for more.
pub(super) fn stay(state: &ModuleState, lane: String, limit: Duration) {
    // As if its last recording had ended later.
    let extra = limit.saturating_sub(MEDIA_IDLE_LIMIT);
    let ended = (
        Instant::now() + extra,
        clock_ms(state).saturating_add(extra.as_millis() as u64),
    );
    let mut last = state
        .runtime
        .media
        .last_finished
        .lock()
        .expect("speech idle clock");
    let entry = last.entry(lane).or_insert(ended);
    if entry.0 < ended.0 {
        *entry = ended;
    }
}

fn expired(state: &ModuleState, id: &str) -> Option<Duration> {
    let now_ms = clock_ms(state);
    let last = state.runtime.media.last_finished.lock();
    let (finished, finished_ms) = *last.expect("speech idle clock").get(id)?;
    // The longer of the two: only one of them counts sleep, and the other
    // isn't misled by somebody who sets the computer's clock back.
    let idle = finished
        .elapsed()
        .max(Duration::from_millis(now_ms.saturating_sub(finished_ms)));
    (idle >= MEDIA_IDLE_LIMIT).then_some(idle)
}

/// Tries each cached lane once, without waiting behind inference or admission.
pub(super) fn sweep(state: &ModuleState) {
    let runtime = &state.runtime;
    let lanes = runtime.media.lanes.lock().expect("media lanes").clone();
    let kept = ready::kept_lane(state);
    for (id, cache) in lanes {
        if kept.as_ref() == Some(&id) {
            continue;
        }
        let Ok(mut lane) = cache.try_lock() else {
            continue;
        };
        if (lane.host.is_none()
            && lane.asr.is_none()
            && lane.page.is_none()
            && lane.layout.is_none())
            || expired(state, &id).is_none()
        {
            continue;
        }

        // A submit holds its serving read guard before recording the job and
        // keeps it while queued and running. A Qwen job holds Parakeet's guard
        // only when it actually requests timing from that lane.
        let Ok(_serving) =
            lane_serving_gate(runtime, super::page::catalog_lane(&id).unwrap_or(&id))
                .try_write_owned()
        else {
            continue;
        };
        // A job might have finished after the first clock check.
        let Some(idle) = expired(state, &id) else {
            continue;
        };

        super::forget_engine(runtime, &id);
        match lane.retire() {
            Ok(()) => {
                tracing::info!(target: "lifecycle", lane_id = %id, idle_ms = idle.as_millis() as u64, "released idle media host")
            }
            Err(error) => {
                tracing::warn!(target: "lifecycle", lane_id = %id, code = %error.code, error = %error.message, "idle media host shutdown failed")
            }
        }
    }
}

#[cfg(test)]
mod tests;
