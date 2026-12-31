//! Bounded diagnoses from existing certification, self-check and crash-fence evidence.

use super::*;

const DEFAULT_WINDOW_MS: u64 = 21_600_000;
const MAX_WINDOW_MS: u64 = 604_800_000;
const MAX_SAMPLES: usize = 5;
const MAX_REPLY_BYTES: usize = 65_536;
const STORE_REPLACED: &str = "store_replaced";

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Params {
    window_ms: Option<u64>,
}

fn parse_window(params: Value) -> Result<u64, ()> {
    let params = if params.is_null() {
        Params::default()
    } else {
        if !params.is_object() {
            return Err(());
        }
        serde_json::from_value::<Params>(params).map_err(|_| ())?
    };
    let window = params.window_ms.unwrap_or(DEFAULT_WINDOW_MS);
    (1..=MAX_WINDOW_MS)
        .contains(&window)
        .then_some(window)
        .ok_or(())
}

pub(super) fn handle(state: &ModuleState, params: Value) -> HandlerOutcome {
    let window = match parse_window(params) {
        Ok(window) => window,
        Err(()) => {
            return channel_error(
                "invalid_request",
                "diagnostics.findings params must be an object or null; window_ms must be an integer in 1..=604800000 or null; unknown params are refused",
            );
        }
    };
    match reply(state, window, now_ms()) {
        Ok(result) => result_outcome(result),
        Err(()) => channel_error(
            "store_failure",
            "diagnostics.findings could not read health state",
        ),
    }
}

fn finding(
    check: &str,
    severity: &str,
    evidence: Vec<(u64, Value)>,
    generated_at_ms: u64,
    summary: &str,
    hint: &str,
) -> Option<Value> {
    if evidence.is_empty() {
        return None;
    }
    let first_seen_ms = evidence.iter().map(|(at, _)| *at).min().unwrap();
    Some(json!({
        "check": check,
        "key": check,
        "severity": severity,
        "count": evidence.len(),
        "first_seen_ms": first_seen_ms,
        "last_seen_ms": generated_at_ms,
        "summary": format!("{} {summary}", evidence.len()),
        "samples": evidence.into_iter().take(MAX_SAMPLES).map(|(_, sample)| sample).collect::<Vec<_>>(),
        "hint": hint,
    }))
}

struct Inputs {
    failed_checks: Vec<(u64, Value)>,
    quarantined: Vec<(u64, Value)>,
    replaced_at_ms: Option<u64>,
    check_causes: Vec<cortexkit_causes::Cause>,
    quarantine_causes: Vec<cortexkit_causes::Cause>,
}

fn inputs(state: &ModuleState, generated_at_ms: u64) -> Result<Inputs, ()> {
    // Unlike a diagnosis, an unreadable store is a failed query, not healthy evidence.
    state.store.storage_health_inputs().map_err(|_| ())?;
    let mut failed_checks = Vec::new();
    let mut quarantined = Vec::new();
    let mut check_causes = Vec::new();
    let mut models_with_wrong_outputs = BTreeSet::new();
    let mut quarantine_causes = Vec::new();
    let mut models = Installed::read(state)
        .and_then(|installed| inventory(state, &installed, false))
        .map_err(|_| ())?;
    models.sort_by_key(InventoryModel::model_id);
    for model in models {
        let lane_id = model.model_id();
        if let Some((entry, backend)) = resolved_catalog_lane(&state.runtime, &lane_id) {
            let check = catalog_self_check_projection(state, entry, backend).map_err(|_| ())?;
            if check["state"] == "failed" {
                let checked_at_ms = check["checked_at_ms"].as_u64();
                failed_checks.push((
                    checked_at_ms.unwrap_or(generated_at_ms),
                    json!({"lane_id": lane_id, "checked_at_ms": checked_at_ms}),
                ));
                if check_causes.len() < cortexkit_causes::MAX_CAUSES
                    && catalog_readiness::output_mismatch(&check["reason"])
                    && models_with_wrong_outputs.insert(&entry.id)
                {
                    check_causes.push(causes::model_check_failed(entry.into()));
                }
            }
        }
        // A lane whose worker died in two loads in a row rests without a model.
        let lane_rests = || state.runtime.lane_crashes(&lane_id).resting();
        let (active, cached) = match &model {
            InventoryModel::Speech(_) | InventoryModel::Page(_) => (lane_rests(), false),
            InventoryModel::Text(slot) => (
                match &slot.loaded {
                    Some(model) => model.worker_quarantined(),
                    None => lane_rests(),
                },
                // A load refused during a quarantine leaves the refusal in the
                // slot, and it can stay there longer. Then it's labelled as
                // cached evidence.
                cached_quarantine(&slot.state),
            ),
        };
        if active || cached {
            quarantined.push((
                generated_at_ms,
                json!({"lane_id": lane_id, "cached": !active}),
            ));
            if active && quarantine_causes.len() < cortexkit_causes::MAX_CAUSES {
                let until = state
                    .runtime
                    .lane_crashes(&lane_id)
                    .rest_ms()
                    .map(|left| generated_at_ms.saturating_add(left));
                let cause = causes::model_resting(
                    Some(causes::Model::for_lane(&state.runtime, &lane_id)),
                    until,
                );
                if cause.check().is_ok() {
                    quarantine_causes.push(cause);
                }
            }
        }
    }
    Ok(Inputs {
        failed_checks,
        quarantined,
        check_causes,
        quarantine_causes,
        replaced_at_ms: state.store.replacement_time().map_err(|_| ())?.map(|time| {
            u64::try_from(
                time.duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis(),
            )
            .unwrap_or(u64::MAX)
        }),
    })
}

fn reply(state: &ModuleState, window_ms: u64, generated_at_ms: u64) -> Result<Value, ()> {
    let Inputs {
        failed_checks,
        quarantined,
        replaced_at_ms,
        check_causes,
        quarantine_causes,
    } = inputs(state, generated_at_ms)?;
    let mut findings = Vec::new();
    let mut append = |finding: Option<Value>, causes: Vec<cortexkit_causes::Cause>| {
        if let Some(mut finding) = finding {
            if !causes.is_empty() {
                finding["causes"] = json!(causes);
            }
            findings.push(finding);
        }
    };
    append(finding(
        "catalog_self_check_failed",
        "warn",
        failed_checks,
        generated_at_ms,
        "catalog lanes have a failed on-device self-check.",
        "Another check needs a new download: `ck synapse models remove <catalog-id>`, then `ck synapse models download <catalog-id>`. If it fails again, use another backend of the model.",
    ), check_causes);
    append(finding(
        "worker_quarantined",
        "warn",
        quarantined,
        generated_at_ms,
        "lanes have worker-crash quarantine evidence (cached samples may outlive the fence).",
        "The rest ends by itself after 10 minutes. If it comes back, check the graphics driver and the engine's log.",
    ), quarantine_causes);
    if let Some(first_seen_ms) = replaced_at_ms {
        findings.push(json!({
            "check": STORE_REPLACED,
            "key": STORE_REPLACED,
            "severity": "warn",
            "count": 1,
            "first_seen_ms": first_seen_ms,
            "last_seen_ms": generated_at_ms,
            "summary": "The engine's database was damaged and has been replaced. Downloaded models were found again; unfinished jobs are gone.",
            "causes": [causes::data_replaced()],
            "samples": [],
            "hint": "You don't need to do anything. If this happens again, check your disk.",
        }));
    }
    let mut body = json!({"result": {"generated_at_ms": generated_at_ms, "window_ms": window_ms, "findings": findings}});
    // Keep aggregate counts when large identifiers force evidence trimming.
    while serde_json::to_vec(&body).map_err(|_| ())?.len() >= MAX_REPLY_BYTES {
        let findings = body["result"]["findings"].as_array_mut().ok_or(())?;
        if let Some(finding) = findings
            .iter_mut()
            .rev()
            .find(|f| f.get("causes").is_some())
        {
            let causes = finding["causes"].as_array_mut().ok_or(())?;
            causes.pop();
            if causes.is_empty() {
                finding.as_object_mut().ok_or(())?.remove("causes");
            }
            continue;
        }
        if let Some(samples) = findings.iter_mut().find_map(|finding| {
            finding["samples"]
                .as_array_mut()
                .filter(|samples| !samples.is_empty())
        }) {
            samples.pop();
        } else if findings.pop().is_none() {
            return Err(());
        }
    }
    Ok(body["result"].take())
}

/// Recomputes the stored findings. It reads the store, so call it from a thread
/// that may block.
pub(super) fn refresh(state: &ModuleState) {
    let _guard = state
        .runtime
        .findings_recompute
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let result = (|| {
        let Inputs {
            failed_checks,
            quarantined,
            replaced_at_ms,
            ..
        } = inputs(state, now_ms())?;
        let worst =
            if !failed_checks.is_empty() || !quarantined.is_empty() || replaced_at_ms.is_some() {
                "warn"
            } else {
                "ok"
            };
        let mut findings = Vec::new();
        for (code, lanes) in [
            ("catalog_self_check_failed", failed_checks),
            ("worker_quarantined", quarantined),
        ] {
            let mut ids = lanes
                .into_iter()
                .filter_map(|(_, value)| value["lane_id"].as_str().map(str::to_owned))
                .collect::<Vec<_>>();
            ids.sort();
            if !ids.is_empty() {
                findings.push((code, ids));
            }
        }
        if let Some(at) = replaced_at_ms {
            findings.push((STORE_REPLACED, vec![at.to_string()]));
        }
        findings.sort();
        #[derive(serde::Serialize)]
        struct Digest<'a> {
            worst_severity: &'a str,
            findings: Vec<(&'a str, Vec<String>)>,
        }
        let digest = serde_json::to_string(&Digest {
            worst_severity: worst,
            findings,
        })
        .map_err(|_| ())?;
        state
            .store
            .record_findings_digest(&digest, worst, now_ms())
            .map_err(|_| ())?;
        Ok::<_, ()>(())
    })();
    if result.is_err() {
        tracing::warn!("could not recompute diagnostic findings");
    }
}

pub(super) fn cached_quarantine(state: &ModelRuntimeState) -> bool {
    matches!(state, ModelRuntimeState::Failed(error)
        if error.message.contains("quarantined")
            || error.details.as_ref().is_some_and(|detail| detail["quarantined"] == true))
}

async fn listen<F, Fut>(notify: Arc<Notify>, mut recompute: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    loop {
        notify.notified().await;
        recompute().await;
    }
}

pub(super) fn start(state: &Arc<ModuleState>) {
    let notify = state.runtime.findings_changed.clone();
    let weak = Arc::downgrade(state);
    tokio::spawn(listen(notify, move || {
        let weak = weak.clone();
        async move {
            if let Some(state) = weak.upgrade() {
                // Worker mutations notify under their lock; read only after that lock is released.
                let _ = tokio::task::spawn_blocking(move || refresh(&state)).await;
            }
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{
        response_result, test_machine_profile, test_module_state, test_storage_descriptor,
    };

    #[tokio::test]
    async fn notifications_during_recompute_coalesce_into_one_final_pass() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (root, descriptor) = test_storage_descriptor("findings-notifications");
        let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
        let notify = Arc::new(Notify::new());
        let resume = Arc::new(Notify::new());
        let value = Arc::new(AtomicUsize::new(1));
        let passes = Arc::new(AtomicUsize::new(0));
        let (entered_tx, mut entered_rx) = tokio::sync::mpsc::unbounded_channel();
        let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel();
        let task = {
            let (store, resume, value, passes) =
                (store.clone(), resume.clone(), value.clone(), passes.clone());
            tokio::spawn(listen(notify.clone(), move || {
                let (store, resume, value, passes, entered_tx, done_tx) = (
                    store.clone(),
                    resume.clone(),
                    value.clone(),
                    passes.clone(),
                    entered_tx.clone(),
                    done_tx.clone(),
                );
                async move {
                    let observed = value.load(Ordering::SeqCst);
                    if passes.fetch_add(1, Ordering::SeqCst) == 0 {
                        entered_tx.send(()).unwrap();
                        resume.notified().await;
                    }
                    store
                        .record_findings_digest(&format!("state-{observed}"), "warn", 1000)
                        .unwrap();
                    done_tx.send(()).unwrap();
                }
            }))
        };
        notify.notify_one();
        entered_rx.recv().await.unwrap();
        value.store(2, Ordering::SeqCst);
        notify.notify_one();
        value.store(3, Ordering::SeqCst);
        notify.notify_one();
        resume.notify_one();
        done_rx.recv().await.unwrap();
        done_rx.recv().await.unwrap();
        tokio::task::yield_now().await;
        assert_eq!(passes.load(Ordering::SeqCst), 2);
        assert!(done_rx.try_recv().is_err());
        let (digest, generation): (String, i64) = store
            .sqlite()
            .with_conn(|c| {
                c.query_row(
                    "SELECT digest,findings_generation FROM findings_state",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
            })
            .unwrap();
        assert_eq!((digest, generation), ("state-3".into(), 2));
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn diagnostics_findings_request_samples_and_strict_params() {
        for (sample, expected) in [
            (
                include_str!("../tests/fixtures/diagnostics-findings-v1/request-empty.json"),
                21_600_000,
            ),
            (
                include_str!("../tests/fixtures/diagnostics-findings-v1/request-window.json"),
                60_000,
            ),
            (
                include_str!("../tests/fixtures/diagnostics-findings-v1/request-max-window.json"),
                604_800_000,
            ),
        ] {
            let request: MethodEnvelope = serde_json::from_str(sample).unwrap();
            assert_eq!(request.method, "diagnostics.findings");
            assert_eq!(parse_window(request.params), Ok(expected));
        }
        for request in [
            json!({"method": "diagnostics.findings"}),
            json!({"method": "diagnostics.findings", "params": null}),
            json!({"method": "diagnostics.findings", "params": {"window_ms": null}}),
        ] {
            let request: MethodEnvelope = serde_json::from_value(request).unwrap();
            assert_eq!(parse_window(request.params), Ok(21_600_000));
        }
        assert_eq!(parse_window(json!({"window_ms": 1})), Ok(1));
        for params in [
            json!(false),
            json!([]),
            json!(7),
            json!("60000"),
            json!({"window_ms": 0}),
            json!({"window_ms": -1}),
            json!({"window_ms": 604_800_001u64}),
            json!({"window_ms": 1.5}),
            json!({"window_ms": "60000"}),
            json!({"window_ms": true}),
            json!({"window_ms": []}),
            json!({"extra": null}),
            json!({"window_ms": 60000, "flow_id": "flow-forged"}),
        ] {
            assert_eq!(parse_window(params.clone()), Err(()), "{params}");
        }
    }

    #[tokio::test]
    async fn diagnostics_findings_remain_healthy_after_os_rotation_and_bound_samples() {
        let (root, descriptor) = test_storage_descriptor("diagnostics-findings");
        let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
        let profile_a = test_machine_profile("test-os-a");
        store.observe_profile(&profile_a, 10, 1).unwrap();
        let healthy = test_module_state(Arc::clone(&store), profile_a);
        refresh(&healthy);
        let generation = || {
            store
                .sqlite()
                .with_conn(|c| {
                    c.query_row("SELECT findings_generation FROM findings_state", [], |r| {
                        crate::sqlite_integer::row_u64(r, 0)
                    })
                })
                .unwrap()
        };
        assert_eq!(generation(), 0, "healthy initial digest does not emit");
        assert_eq!(
            json!({"result": reply(&healthy, 21_600_000, 10_000_000).unwrap()}),
            json!({"result": {"findings": [], "generated_at_ms": 10_000_000, "window_ms": 21_600_000}}),
        );
        let profile_b = test_machine_profile("test-os-b");
        store.observe_profile(&profile_b, 12, 1).unwrap();
        let stale = test_module_state(Arc::clone(&store), profile_b);
        refresh(&stale);
        assert_eq!(generation(), 0, "OS rotation alone is healthy");
        let result = response_result(
            dispatch_request(
                Arc::clone(&stale),
                MethodEnvelope {
                    method: "diagnostics.findings".into(),
                    params: json!({"window_ms": 1}),
                },
            )
            .await,
            "diagnostics.findings",
        );
        assert_eq!(result["window_ms"], 1);
        assert!(result["generated_at_ms"].as_u64().is_some());
        assert_eq!(result["findings"], json!([]));
        assert_eq!(
            stale.runtime.loaded_model_count(),
            0,
            "diagnosis must not load models"
        );
        let base = stale.runtime.catalog.lock().unwrap()["stuck-model"]
            .spec
            .clone();
        let quarantined = || {
            ModelRuntimeState::Failed(WireOperationError::from_stable(
                StableError::engine_crashed(Some(100)),
                "worker quarantined",
            ))
        };
        let mut profile_spec =
            crate::tests::catalog_fixture_config("gte-modernbert-base.owned-metal");
        profile_spec.model_id = "profile-lane".into();
        stale.runtime.catalog.lock().unwrap().insert(
            profile_spec.model_id.clone(),
            ModelSlot {
                spec: profile_spec,
                loaded: None,
                state: quarantined(),
                last_cold_load_ms: None,
                notify: Arc::new(Notify::new()),
            },
        );
        for index in 0..6 {
            let mut spec = base.clone();
            spec.model_id = format!("lane-{index}");
            stale.runtime.catalog.lock().unwrap().insert(
                spec.model_id.clone(),
                ModelSlot {
                    spec,
                    loaded: None,
                    state: quarantined(),
                    last_cold_load_ms: None,
                    notify: Arc::new(Notify::new()),
                },
            );
        }
        let capped = reply(&stale, 1, 100).unwrap();
        assert_eq!(capped["findings"][0]["count"], 7);
        assert_eq!(
            capped["findings"][0]["samples"].as_array().unwrap().len(),
            5
        );
        let mut oversized = base;
        oversized.model_id = "a".repeat(70_000);
        stale.runtime.catalog.lock().unwrap().insert(
            oversized.model_id.clone(),
            ModelSlot {
                spec: oversized,
                loaded: None,
                state: quarantined(),
                last_cold_load_ms: None,
                notify: Arc::new(Notify::new()),
            },
        );
        let bounded = json!({"result": reply(&stale, 1, 100).unwrap()});
        assert_eq!(bounded["result"]["findings"][0]["count"], 8);
        assert!(serde_json::to_vec(&bounded).unwrap().len() < 65_536);
        drop(stale);
        drop(healthy);
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}
