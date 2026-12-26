use super::{catalog, lane_serving_gate, ModuleState, RuntimeState};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;
use tokio::time::Instant;

const SPEECH_IDLE_LIMIT: Duration = Duration::from_secs(10 * 60);

// Qwen finishes after releasing the companion's owner lock. Updating this
// clock independently lets Parakeet serve other jobs during Qwen decoding.
pub(super) type LastFinished = Mutex<BTreeMap<String, Instant>>;

fn companion_lane(runtime: &RuntimeState, backend: &catalog::CatalogBackend) -> Option<String> {
    backend.asr.as_ref()?;
    let (entry, companion) = super::asr::resolve_companion(runtime, backend).ok()?;
    Some(companion.lane_id(&entry.id))
}

pub(super) fn finished(runtime: &RuntimeState, lane: String, backend: &catalog::CatalogBackend) {
    let companion = companion_lane(runtime, backend);
    let mut last = runtime
        .media
        .last_finished
        .lock()
        .expect("speech idle clock");
    let now = Instant::now();
    last.insert(lane, now);
    if let Some(companion) = companion {
        last.insert(companion, now);
    }
}

fn expired(runtime: &RuntimeState, id: &str) -> Option<Duration> {
    runtime
        .media
        .last_finished
        .lock()
        .expect("speech idle clock")
        .get(id)
        .map(Instant::elapsed)
        .filter(|&idle| idle >= SPEECH_IDLE_LIMIT)
}

/// Tries each cached lane once, without waiting behind inference or admission.
pub(super) fn sweep(state: &ModuleState) {
    let runtime = &state.runtime;
    let lanes = runtime.media.lanes.lock().expect("media lanes").clone();
    for (id, cache) in lanes {
        let Ok(mut lane) = cache.try_lock() else {
            continue;
        };
        if (lane.host.is_none() && lane.asr.is_none()) || expired(runtime, &id).is_none() {
            continue;
        }

        // A submit holds its serving read guard before recording the job and
        // keeps it while queued and running. Include Qwen lanes that use this
        // companion, even before a Qwen job acquires the companion owner.
        let dependents = runtime.release_catalog.models.iter().flat_map(|entry| {
            entry
                .backends
                .iter()
                .filter(|backend| companion_lane(runtime, backend).as_deref() == Some(id.as_str()))
                .map(|backend| backend.lane_id(&entry.id))
        });
        let Some(_dependents) = dependents
            .map(|dependent| {
                lane_serving_gate(runtime, &dependent)
                    .try_write_owned()
                    .ok()
            })
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let Ok(_serving) = lane_serving_gate(runtime, &id).try_write_owned() else {
            continue;
        };
        // A dependent job might have finished after the first clock check.
        let Some(idle) = expired(runtime, &id) else {
            continue;
        };

        super::forget_engine(runtime, &id);
        match lane.retire() {
            Ok(()) => {
                tracing::info!(target: "lifecycle", lane_id = %id, idle_ms = idle.as_millis() as u64, "released idle speech host")
            }
            Err(error) => {
                tracing::warn!(target: "lifecycle", lane_id = %id, code = %error.code, error = %error.message, "idle speech host shutdown failed")
            }
        }
    }
}

#[cfg(test)]
mod tests;
