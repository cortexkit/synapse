//! Work that can wait rests while a laptop runs on battery.
//!
//! On the processor, preparing a big chat history for search takes hours. On a
//! graphics card it takes minutes, so only the processor's lanes rest.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// How soon a caller should ask again.
const AGAIN_AFTER_MS: u64 = 15 * 60 * 1000;

pub(crate) struct Battery {
    /// Whether the computer runs on battery now, if the system tells.
    pub(crate) in_use: fn() -> Option<bool>,
    /// The setting `pause_on_battery`.
    pause: AtomicBool,
}

impl Battery {
    pub(crate) fn new(pause: bool) -> Self {
        Self {
            in_use: synapse_native_probe::power::on_battery,
            pause: AtomicBool::new(pause),
        }
    }

    pub(crate) fn set_pause(&self, pause: bool) {
        self.pause.store(pause, Ordering::Relaxed);
    }

    fn work_rests(&self) -> bool {
        self.pause.load(Ordering::Relaxed) && (self.in_use)() == Some(true)
    }
}

/// Refuses work that its caller marked as able to wait, before it takes any
/// resource. Jobs that were accepted earlier go on.
pub(crate) fn admit_background(
    runtime: &RuntimeState,
    lane: Option<&str>,
) -> Result<(), WireOperationError> {
    let on_processor = lane
        .and_then(|lane| resolved_catalog_lane(runtime, lane))
        .is_some_and(|(_, backend)| backend.backend == "cpu");
    if !on_processor || !runtime.battery.work_rests() {
        return Ok(());
    }
    Err(WireOperationError::from_stable(
        StableError::new(
            synapse_core::StableErrorCode::OnBattery,
            ErrorClass::Transient,
            Some(AGAIN_AFTER_MS),
            true,
        ),
        "the computer runs on battery; work that can wait rests until it is plugged in",
    ))
}
