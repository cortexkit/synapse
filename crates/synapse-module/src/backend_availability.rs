//! Which GPU backends this computer can serve now, and when to look again.
//!
//! The first look is at startup. A backend that passed stays usable for the
//! life of the process. A refusal is looked at again later, because the cause
//! can go away while the engine runs: a busy computer, a driver that starts
//! late, a driver that somebody installs. Only a request starts another look,
//! and it never waits for one: it is answered from the last known result.

use super::*;
use catalog_probe::BackendRefusal;
use std::sync::RwLock;

/// A check that got no clear answer can succeed a moment later.
const UNCLEAR_AGAIN_AFTER: Duration = Duration::from_secs(60);
/// A clear refusal changes only when somebody changes the computer.
const REFUSED_AGAIN_AFTER: Duration = Duration::from_secs(600);

/// The GPU backends that a worker process checks, with that worker's engine.
const CHECKED: [(&str, &str); 2] = [("cuda", CUDA_WORKER_ENGINE), ("vulkan", "owned-vulkan")];

fn engine_of(backend: &str) -> &'static str {
    CHECKED
        .into_iter()
        .find_map(|(checked, engine)| (checked == backend).then_some(engine))
        .expect("only checked backends are looked at")
}

/// What one look at a backend found: the worker's answer to the hardware check,
/// or why the backend can't be used.
pub(crate) type BackendLook = Result<Option<Value>, BackendRefusal>;

#[derive(Default)]
pub(crate) struct BackendAvailability {
    known: RwLock<Known>,
}

#[derive(Default)]
struct Known {
    runnable: BTreeSet<String>,
    refusals: BTreeMap<String, BackendRefusal>,
    /// Each usable backend's last answer to the hardware check: `observed` for
    /// the whole computer, and under `models` one entry per model if the worker
    /// chooses a GPU for each.
    answers: BTreeMap<String, Value>,
    looks: BTreeMap<&'static str, Look>,
    /// The program that reads pages isn't installed. It isn't part of any
    /// backend's check, because the other models run without it.
    page_program_missing: bool,
}

struct Look {
    finished: Instant,
    running: bool,
}

impl BackendAvailability {
    pub(crate) fn detect() -> Self {
        let (runnable, refusals) = detected_catalog_backends();
        let answers = catalog_floor_answers(&runnable);
        let finished = Instant::now();
        Self {
            known: RwLock::new(Known {
                // Backends without a recorded result were not checked by a
                // worker: another platform's, or named by a test.
                looks: CHECKED
                    .into_iter()
                    .filter(|(backend, _)| {
                        refusals.contains_key(*backend) || answers.contains_key(*backend)
                    })
                    .map(|(backend, _)| {
                        let running = false;
                        (backend, Look { finished, running })
                    })
                    .collect(),
                runnable,
                refusals,
                answers,
                page_program_missing: page_read::program().is_none(),
            }),
        }
    }

    pub(crate) fn page_program_missing(&self) -> bool {
        self.read().page_program_missing
    }

    pub(crate) fn is_runnable(&self, backend: &str) -> bool {
        if backend == "cpu" {
            return self
                .refusal(backend, synapse_core::Platform::current())
                .is_none();
        }
        self.read().runnable.contains(backend)
    }

    pub(crate) fn refusal(
        &self,
        backend: &str,
        platform: synapse_core::Platform,
    ) -> Option<BackendRefusal> {
        let known = self.read();
        backend_reason(&known.runnable, &known.refusals, backend, platform)
    }

    /// What the worker of a usable backend said about one model: the GPU that
    /// the model would load on (`observed`), what it needs (`required`), and
    /// `code` if no GPU has that. A worker that names no models leaves only
    /// `observed`, the same for all of them.
    pub(crate) fn model_reading(&self, backend: &str, model: &str) -> Option<Value> {
        let known = self.read();
        let answer = known.answers.get(backend)?;
        let entry = &answer["models"][model];
        Some(if entry.is_object() {
            entry.clone()
        } else {
            json!({"observed": answer["observed"]})
        })
    }

    /// The GPU and driver release that a model runs on, for the self-check key:
    /// a new driver can cure a model that failed and break one that passed.
    /// `None` if the backend's worker didn't name both, and always on Apple
    /// hardware, where the driver is part of the operating system.
    pub(crate) fn gpu_driver(&self, backend: &str, model: &str) -> Option<Value> {
        if !CHECKED.iter().any(|(checked, _)| *checked == backend) {
            return None;
        }
        driver_of(&self.model_reading(backend, model)?["observed"])
    }

    /// The GPUs and drivers that any model of the backend runs on.
    fn gpu_drivers(&self, backend: &str) -> Vec<Option<Value>> {
        let known = self.read();
        let Some(answer) = known.answers.get(backend) else {
            return Vec::new();
        };
        match answer["models"].as_object() {
            Some(models) => models
                .values()
                .map(|entry| driver_of(&entry["observed"]))
                .collect(),
            None => vec![driver_of(&answer["observed"])],
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Known> {
        self.known
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Known> {
        self.known
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Backends to look at again at `now`. Each is marked as being looked at
    /// until its [`BackendAvailability::finish`], so no two looks overlap.
    fn begin_due(&self, now: Instant) -> Vec<&'static str> {
        let mut known = self.write();
        let Known {
            refusals, looks, ..
        } = &mut *known;
        looks
            .iter_mut()
            .filter_map(|(backend, look)| {
                let wait = match refusals.get(*backend) {
                    Some(refusal) if refusal.reason == "probe_failed" => UNCLEAR_AGAIN_AFTER,
                    _ => REFUSED_AGAIN_AFTER,
                };
                if look.running || now.saturating_duration_since(look.finished) < wait {
                    return None;
                }
                look.running = true;
                Some(*backend)
            })
            .collect()
    }

    /// Record a look that [`BackendAvailability::begin_due`] started. `None`
    /// keeps the last result. Returns whether the backend became usable or the
    /// GPU or driver of one of its models changed.
    fn finish(&self, backend: &'static str, look: Option<BackendLook>, now: Instant) -> bool {
        let drivers_before = self.gpu_drivers(backend);
        let became_usable = {
            let mut known = self.write();
            known.looks.insert(
                backend,
                Look {
                    finished: now,
                    running: false,
                },
            );
            let usable_before = known.runnable.contains(backend);
            match look {
                Some(Ok(answer)) => {
                    known.refusals.remove(backend);
                    known.runnable.insert(backend.into());
                    // A second look is only for the driver. If it couldn't name
                    // one this time, that doesn't mean the driver changed.
                    let names_driver =
                        |answer: &Value| answer["observed"]["driver_version"].as_str().is_some();
                    if let Some(answer) = answer.filter(|a| !usable_before || names_driver(a)) {
                        known.answers.insert(backend.into(), answer);
                    }
                    !usable_before
                }
                // Loaded models may be serving. Only their own failures say
                // that the backend is gone.
                Some(Err(_)) if usable_before => false,
                Some(Err(refusal)) => {
                    known.refusals.insert(backend.into(), refusal);
                    false
                }
                None => false,
            }
        };
        became_usable || self.gpu_drivers(backend) != drivers_before
    }

    #[cfg(test)]
    pub(crate) fn set_runnable<'a>(&self, backends: impl IntoIterator<Item = &'a str>) {
        let mut known = self.write();
        known.runnable = backends.into_iter().map(str::to_owned).collect();
        // What a test computer has must not depend on what was built beside the test.
        known.page_program_missing = false;
    }

    #[cfg(test)]
    pub(crate) fn add_runnable(&self, backend: &str) {
        self.write().runnable.insert(backend.into());
    }

    #[cfg(test)]
    pub(crate) fn set_page_program_missing(&self) {
        self.write().page_program_missing = true;
    }

    #[cfg(test)]
    pub(crate) fn set_observed(&self, backend: &str, observed: Value) {
        self.set_answer(backend, json!({"observed": observed}));
    }

    #[cfg(test)]
    pub(crate) fn set_answer(&self, backend: &str, answer: Value) {
        self.write().answers.insert(backend.into(), answer);
    }

    #[cfg(test)]
    pub(crate) fn set_refusals(&self, refusals: BTreeMap<String, BackendRefusal>) {
        self.write().refusals = refusals;
    }
}

/// The GPU and its driver release, if the hardware check named both.
fn driver_of(observed: &Value) -> Option<Value> {
    let field = |name: &str| observed[name].as_str().filter(|text| !text.is_empty());
    Some(json!({
        "device_name": field("device_name")?,
        "driver_version": field("driver_version")?,
    }))
}

/// Look again, in the background, at backends whose last refusal is old
/// enough. Called when somebody asks for something that a backend could serve.
///
/// A usable backend is looked at again only for its driver, and only while one
/// of its models counts as failed: a new driver gives that model a new check.
pub(crate) fn look_again(state: &Arc<ModuleState>) {
    look_again_at(state, Instant::now());
}

pub(crate) fn look_again_at(state: &Arc<ModuleState>, now: Instant) {
    for backend in state.runtime.backends.begin_due(now) {
        let state = Arc::clone(state);
        tokio::task::spawn_blocking(move || {
            // Also ends the look if it panics, so that later requests can
            // start another one.
            let mut end = EndLook {
                backends: &state.runtime.backends,
                backend,
                look: None,
            };
            let usable = state.runtime.backends.is_runnable(backend);
            if !usable || has_failed_check(&state, backend).unwrap_or(false) {
                end.look = Some(backend_check::look(backend, engine_of(backend), usable));
            }
            if !end.finish() {
                return;
            }
            tracing::info!(target: "catalog", backend, "GPU backend or its driver changed");
            invalidate_validated_readiness(&state.runtime);
            if let Err(error) = sync_installed_catalog_slots(&state) {
                tracing::warn!(target: "catalog", backend, error = %error.message,
                    "could not list this backend's installed models");
            }
            tokio::spawn(check_open_lanes(state));
        });
    }
}

struct EndLook<'a> {
    backends: &'a BackendAvailability,
    backend: &'static str,
    look: Option<BackendLook>,
}

impl EndLook<'_> {
    fn finish(mut self) -> bool {
        let look = self.look.take();
        let changed = self.backends.finish(self.backend, look, Instant::now());
        std::mem::forget(self);
        changed
    }
}

impl Drop for EndLook<'_> {
    fn drop(&mut self) {
        self.backends.finish(self.backend, None, Instant::now());
    }
}

/// Whether an installed lane counts as failed now. A failure under an earlier
/// driver doesn't count: the lane has a new check since.
fn has_failed_check(state: &ModuleState, backend: &str) -> Result<bool, WireOperationError> {
    for entry in &state.runtime.release_catalog.models {
        for lane in entry.backends.iter().filter(|b| b.backend == backend) {
            if catalog_installed(state, entry, backend)?
                && catalog_self_check_projection(state, entry, lane)?["state"] == "failed"
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(reason: &'static str) -> BackendRefusal {
        BackendRefusal {
            reason,
            worker_code: None,
            details: String::new(),
        }
    }

    fn availability(
        start: Instant,
        refusals: &[(&'static str, &'static str)],
    ) -> BackendAvailability {
        let backends = BackendAvailability::default();
        {
            let mut known = backends.write();
            for (backend, reason) in refusals {
                known.refusals.insert((*backend).into(), refused(reason));
                let running = false;
                let finished = start;
                known.looks.insert(backend, Look { finished, running });
            }
        }
        backends
    }

    #[test]
    fn a_refusal_is_looked_at_again_after_its_wait_and_never_twice_at_once() {
        let start = Instant::now();
        let after = |seconds| start + Duration::from_secs(seconds);
        let backends = availability(
            start,
            &[("cuda", "probe_failed"), ("vulkan", "driver_missing")],
        );
        assert!(backends.begin_due(after(59)).is_empty());
        assert_eq!(backends.begin_due(after(60)), ["cuda"]);
        // While that look runs, nobody starts a second one, and the last
        // result still answers.
        assert!(backends.begin_due(after(300)).is_empty());
        let linux = synapse_core::Platform::Linux;
        assert_eq!(
            backends.refusal("cuda", linux).unwrap().reason,
            "probe_failed"
        );
        assert_eq!(backends.begin_due(after(600)), ["vulkan"]);

        assert!(!backends.finish("cuda", Some(Err(refused("driver_missing"))), after(300)));
        assert!(backends.begin_due(after(899)).is_empty());
        assert_eq!(backends.begin_due(after(900)), ["cuda"]);
        assert!(backends.finish("cuda", Some(Ok(None)), after(901)));
        assert!(backends.is_runnable("cuda"));
        assert!(backends.refusal("cuda", linux).is_none());
    }

    #[test]
    fn a_usable_backend_keeps_serving_and_takes_a_new_driver() {
        let start = Instant::now();
        let after = |seconds| start + Duration::from_secs(seconds);
        let reading = |driver: &str| json!({"device_name": "Test GPU", "driver_version": driver});
        let found = |driver: &str| Some(Ok(Some(json!({"observed": reading(driver)}))));
        let gpu_driver =
            |backends: &BackendAvailability| backends.gpu_driver("cuda", "gte-modernbert-base");
        let backends = availability(start, &[("cuda", "probe_failed")]);
        backends.begin_due(after(60));
        assert!(backends.finish("cuda", found("580.1"), after(60)));
        assert_eq!(gpu_driver(&backends), Some(reading("580.1")));

        assert_eq!(backends.begin_due(after(660)), ["cuda"]);
        assert!(!backends.finish("cuda", Some(Err(refused("probe_failed"))), after(660)));
        assert!(
            backends.is_runnable("cuda"),
            "a failed look must not take a usable backend away"
        );
        backends.begin_due(after(1260));
        assert!(!backends.finish("cuda", found("580.1"), after(1260)));
        backends.begin_due(after(1860));
        assert!(backends.finish("cuda", found("580.2"), after(1860)));
        assert_eq!(gpu_driver(&backends), Some(reading("580.2")));
        backends.set_observed("vulkan", json!({"device_name": "Test GPU"}));
        assert_eq!(
            backends.gpu_driver("vulkan", "gte-modernbert-base"),
            None,
            "a driver that isn't known must leave the self-check key as it is"
        );
    }

    #[test]
    fn a_failure_under_an_earlier_driver_starts_no_further_probe() {
        let (root, state) =
            crate::catalog_runtime_tests::isolated_catalog_state("superseded-failure", false);
        let entry = state
            .runtime
            .release_catalog
            .entry("gte-modernbert-base")
            .unwrap();
        let lane = entry.backend("cuda").unwrap();
        crate::catalog_lane_tests::install_record(&state, entry, "cuda");
        let check = |driver: &str, outcome: &str| {
            state.runtime.backends.set_observed(
                "cuda",
                json!({"device_name": "Test GPU", "driver_version": driver}),
            );
            let (id, key) = catalog_self_check_key(&state, entry, lane).unwrap();
            let generation = catalog_check_generation(&state, &id, &key).unwrap();
            assert!(catalog_complete_check(&state, &id, generation, outcome, None).unwrap());
        };
        check("580.1", "failed");
        assert!(has_failed_check(&state, "cuda").unwrap());
        check("580.2", "passed");
        assert!(!has_failed_check(&state, "cuda").unwrap());
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }
}
