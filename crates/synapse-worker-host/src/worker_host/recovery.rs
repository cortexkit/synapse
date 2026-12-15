use super::*;

impl WorkerHost {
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
        if !quarantined {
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

    pub(super) fn quarantine_error(&mut self, key: &str) -> Option<WorkerHostError> {
        if !self.quarantined.contains(key) {
            return None;
        }
        let until = *self
            .quarantine_until
            .get(key)
            .expect("quarantine has expiry");
        let now = self.now();
        if now >= until {
            self.quarantined.remove(key);
            if let Some(notify) = &self.config.findings_changed {
                notify.notify_one();
            }
            self.quarantine_until.remove(key);
            self.crashes.remove(key);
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

    pub(super) fn record_crash(&mut self, key: String) -> bool {
        let now = self.now();
        let entries = self.crashes.entry(key.clone()).or_default();
        *entries += 1;
        if *entries >= self.config.crash_budget.max_crashes {
            self.quarantine_until
                .insert(key.clone(), now + QUARANTINE_COOLDOWN);
            if self.quarantined.insert(key) {
                if let Some(notify) = &self.config.findings_changed {
                    notify.notify_one();
                }
            }
            true
        } else {
            false
        }
    }

    pub(super) fn forget_worker_model_refs(&mut self) {
        for loaded in self.loaded_models.values_mut() {
            loaded.worker_model_ref = None;
        }
    }
}
