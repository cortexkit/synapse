use super::*;
use std::sync::{MutexGuard, PoisonError};

/// The crashes in a row of one lane's workers, and the rest they lead to.
///
/// A host ends with a load that failed in it. So the owner of a lane keeps this
/// and gives it to every host it starts for the lane; otherwise a worker that
/// dies in each load would be started again without end.
#[derive(Clone, Debug, Default)]
pub struct LaneCrashes {
    workers: Arc<Mutex<WorkerCrashes>>,
    /// A direct Neural Engine lane counts in its connection, not in a host.
    pub(super) ane: Arc<Mutex<ane_residency::ChannelFaults>>,
}

#[derive(Debug, Default)]
pub(super) struct WorkerCrashes {
    // Consecutive compute faults survive reloads and health PINGs. Only a
    // fully drained successful serving call clears them, never caller expiry.
    pub(super) strikes: HashMap<String, usize>,
    pub(super) resting_until: HashMap<String, Instant>,
}

impl LaneCrashes {
    fn workers(&self) -> MutexGuard<'_, WorkerCrashes> {
        self.workers.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn ane(&self) -> MutexGuard<'_, ane_residency::ChannelFaults> {
        self.ane.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How many milliseconds the lane's worker still rests, if it rests now.
    /// Never waits for a running request.
    pub fn rest_ms(&self) -> Option<u64> {
        let now = Instant::now();
        let until = self.workers().resting_until.values().copied().max();
        let worker = until.filter(|end| now < *end).map(|end| {
            u64::try_from(end.duration_since(now).as_millis())
                .unwrap_or(u64::MAX)
                .max(1)
        });
        worker.max(self.ane().remaining())
    }

    /// Whether the lane's worker rests now.
    pub fn resting(&self) -> bool {
        self.rest_ms().is_some()
    }

    /// Forgets the crashes, so that the lane's next load is tried at once.
    pub fn clear(&self) {
        *self.workers() = WorkerCrashes::default();
        self.ane().clear();
    }
}

impl WorkerHost {
    pub(super) fn crashes(&self) -> MutexGuard<'_, WorkerCrashes> {
        self.config.lane_crashes.workers()
    }

    fn notify_findings(&self) {
        if let Some(notify) = &self.config.findings_changed {
            notify.notify_one();
        }
    }

    /// Ends a model's rest and forgets its crashes.
    pub(super) fn forget_crashes(&self, key: &str) {
        let mut crashes = self.crashes();
        crashes.strikes.remove(key);
        if crashes.resting_until.remove(key).is_some() {
            self.notify_findings();
        }
    }

    pub(super) async fn close_unusable_connection(&mut self) {
        if self
            .connection
            .as_ref()
            .is_some_and(|connection| connection.unusable)
        {
            self.kill_current().await;
        }
    }

    pub(super) async fn kill_current(&mut self) -> String {
        let Some(connection) = self.connection.take() else {
            self.forget_worker_model_refs();
            return String::new();
        };
        self.reap_child(connection.child, None).await;
        self.forget_worker_model_refs();
        connection.logs.tail()
    }

    pub(super) async fn record_crash_and_maybe_restart(&mut self, key: String) {
        let quarantined = self.record_crash(key);
        // Without a loaded model there is nothing to bring back: the first load
        // failed, and this host ends with it.
        if !quarantined && !self.loaded_models.is_empty() {
            let _ = self.start_worker().await;
        }
    }

    pub(super) fn now(&self) -> Instant {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(now) = self.clock {
            return now;
        }
        Instant::now()
    }

    pub(super) fn quarantine_error(&self, key: &str) -> Option<WorkerHostError> {
        let until = *self.crashes().resting_until.get(key)?;
        let now = self.now();
        if now >= until {
            self.forget_crashes(key);
            return None;
        }
        Some(WorkerHostError::Quarantined {
            key: key.into(),
            retry_after_ms: Some(
                u64::try_from(until.duration_since(now).as_millis())
                    .unwrap_or(u64::MAX)
                    .max(1),
            ),
        })
    }

    pub(super) fn record_crash(&self, key: String) -> bool {
        let now = self.now();
        let mut crashes = self.crashes();
        let strikes = crashes.strikes.entry(key.clone()).or_default();
        *strikes += 1;
        if *strikes < self.config.crash_budget.max_crashes {
            return false;
        }
        let resting = crashes.resting_until.insert(key, now + QUARANTINE_COOLDOWN);
        if resting.is_none() {
            self.notify_findings();
        }
        true
    }

    pub(super) fn forget_worker_model_refs(&mut self) {
        for loaded in self.loaded_models.values_mut() {
            loaded.worker_model_ref = None;
        }
    }
}
