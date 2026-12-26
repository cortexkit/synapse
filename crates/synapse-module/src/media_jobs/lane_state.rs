//! What a speech lane is doing, for callers that must not wait for it: its own
//! lock is held for a whole recording.
use super::*;

/// Per lane, what its last load or unload left behind.
pub(super) type LaneStates = Mutex<BTreeMap<String, ModelRuntimeState>>;

pub(crate) fn lane_state(runtime: &RuntimeState, lane: &str) -> ModelRuntimeState {
    runtime
        .media
        .states
        .lock()
        .expect("speech lane states")
        .get(lane)
        .cloned()
        .unwrap_or(ModelRuntimeState::Unloaded)
}

pub(crate) fn set_lane_state(runtime: &RuntimeState, lane: &str, state: ModelRuntimeState) {
    runtime
        .media
        .states
        .lock()
        .expect("speech lane states")
        .insert(lane.into(), state);
}

/// Loads a lane's engine and publishes how far it is.
pub(crate) fn track_load<T>(
    runtime: &RuntimeState,
    lane: &str,
    load: impl FnOnce() -> Result<T, WireOperationError>,
) -> Result<T, WireOperationError> {
    struct Loading<'a> {
        runtime: &'a RuntimeState,
        lane: &'a str,
        outcome: ModelRuntimeState,
    }
    // Also ends the loading state if the load panics.
    impl Drop for Loading<'_> {
        fn drop(&mut self) {
            set_lane_state(self.runtime, self.lane, self.outcome.clone());
        }
    }
    set_lane_state(runtime, lane, ModelRuntimeState::Loading);
    let mut loading = Loading {
        runtime,
        lane,
        outcome: ModelRuntimeState::Unloaded,
    };
    let loaded = load();
    loading.outcome = match &loaded {
        Ok(_) => ModelRuntimeState::Ready,
        Err(error) => ModelRuntimeState::Failed(error.clone()),
    };
    loaded
}
