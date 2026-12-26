//! Qwen3-ASR and the Parakeet lane that times its words run one after the other,
//! but both stay loaded. On a GPU that has room for only one of them they take
//! turns: the one that rests is unloaded once the other one has been refused.
use super::*;

/// Runs a step on the GPU. If it is refused for lack of memory and `make_room`
/// then unloads the other model, the step gets one more try.
pub(super) fn with_room<T>(
    mut step: impl FnMut() -> Answer<T>,
    make_room: impl FnOnce() -> bool,
) -> Answer<T> {
    let result = step();
    let refused = matches!(
        &result,
        Err(error) if error.0["detail"]["reason"] == "device_memory_exhausted"
    );
    if refused && make_room() {
        return step();
    }
    result
}

/// Unloads the lane's model if nobody uses it. Never waits: a recording holds
/// the serving gate from its admission to its end, and the lane while it runs.
pub(super) fn unload_resting(state: &ModuleState, id: &str) -> bool {
    let cache = lane_cache(&state.runtime, id);
    let Ok(mut lane) = cache.try_lock() else {
        return false;
    };
    let Ok(_serving) = lane_serving_gate(&state.runtime, id).try_write_owned() else {
        return false;
    };
    lane.make_room(&state.runtime, id)
}

impl Lane {
    /// Unloads the lane's model for the other one of the pair. The caller knows
    /// that nobody uses it. Returns whether that gave memory back; a worker that
    /// rests after its crashes has none.
    pub(super) fn make_room(&mut self, runtime: &RuntimeState, id: &str) -> bool {
        let loaded = self.host.is_some() || self.asr.is_some();
        if !loaded || runtime.lane_crashes(id).resting() {
            return false;
        }
        tracing::info!(target: "lifecycle", lane_id = %id,
            "unloading a resting speech model: the GPU has too little memory for both");
        self.release(runtime, id);
        true
    }
}
