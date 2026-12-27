#![cfg(test)]

use super::*;

#[cfg(unix)]
#[tokio::test]
async fn failing_admitted_embed_and_rerank_log_closing_perf_lines() {
    use tracing::instrument::WithSubscriber;
    #[derive(Clone)]
    struct Writer(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    for (method, profile_id, params) in [
        (
            "embed.query",
            "qwen3-embedding-0.6b.owned-metal",
            json!({"text":"a"}),
        ),
        (
            "embed.batch",
            "qwen3-embedding-0.6b.owned-metal",
            json!({"texts":["a","a"]}),
        ),
        (
            "rerank.score",
            "qwen3-reranker-0.6b.owned-metal",
            json!({"query":"a","candidates":["a"]}),
        ),
    ] {
        let (root, descriptor) = test_storage_descriptor("failed-closing-log");
        let state = catalog_test_state(&root, &descriptor, profile_id);
        // The fixture already has a measured certification row. Remove the
        // profile flag so serving uses that row instead of running model
        // inference to check numerical accuracy before admission.
        {
            let mut slots = state.runtime.catalog.lock().unwrap();
            let slot = slots.get_mut("catalog-sequence-test").unwrap();
            slot.spec.engine_identity.build_flags.remove("profile");
            Arc::get_mut(slot.loaded.as_mut().unwrap())
                .unwrap()
                .engine_identity
                .build_flags
                .remove("profile");
        }
        state.runtime.execution.close();
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let writer = Writer(bytes.clone());
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_ansi(false)
            .without_time()
            .with_target(true)
            .with_writer(move || writer.clone())
            .finish();
        let mut params = params;
        params["model"] = json!("catalog-sequence-test");
        let outcome = dispatch_request(
            state.clone(),
            MethodEnvelope {
                method: method.into(),
                params,
            },
        )
        .with_subscriber(subscriber)
        .await;
        let result = response_result(outcome, method);
        assert_eq!(result["error"]["code"], "queue_full", "{method}: {result}");
        crate::cause_baseline_tests::assert_reply(method, result.clone());
        let captured = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        // A failed job must still close its log record: some line after
        // admission names the job and the lane it ran on.
        let job = captured
            .lines()
            .find(|line| line.contains("DEBUG admission:") && line.contains("job admitted"))
            .and_then(|line| line.split_whitespace().find(|s| s.starts_with("job_id=")))
            .unwrap_or_else(|| panic!("{method} never admitted: {captured}"));
        assert!(
            captured
                .lines()
                .skip_while(|line| !line.contains("job admitted"))
                .skip(1)
                .any(|line| line.contains("INFO perf:")
                    && line.contains("job failed")
                    && line.contains(job)
                    && line.contains("lane=\"metal\"")),
            "{method}: no closing line names {job} and its lane: {captured}"
        );
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }
}

#[tokio::test]
async fn perf_sampler_disabled_is_silent_and_enabled_names_active_model() {
    let log_root = std::env::temp_dir().join(format!(
        "synapse-perf-sampler-{}-{}",
        std::process::id(),
        TEST_STATE_COUNTER.fetch_add(1, Ordering::Relaxed),
    ));
    let log_handle = cortexkit_log::init(cortexkit_log::Config {
        module_id: "synapse".to_string(),
        logs_dir: log_root,
        bound: Vec::new(),
        spec: Some("debug".to_string()),
        retention: cortexkit_log::SegmentRetention::default(),
        redactor: None,
        clock: None,
    })
    .expect("test logger initializes");

    let (disabled_root, disabled_descriptor) = test_storage_descriptor("perf-disabled");
    let disabled_store =
        Arc::new(SynapseStore::open(&disabled_descriptor).expect("disabled sampler store opens"));
    let disabled_profile = test_machine_profile("perf-disabled-os");
    disabled_store
        .observe_profile(&disabled_profile, 10, 1)
        .expect("disabled sampler profile activates");
    let disabled_state = test_module_state(disabled_store, disabled_profile);
    assert!(start_perf_sampler(disabled_state).is_none());
    assert!(!fs::read_to_string(log_handle.path())
        .unwrap_or_default()
        .contains("synapse.perf: activity"));

    let (enabled_root, enabled_descriptor) = test_storage_descriptor("perf-enabled");
    let enabled_store =
        Arc::new(SynapseStore::open(&enabled_descriptor).expect("enabled sampler store opens"));
    let enabled_profile = test_machine_profile("perf-enabled-os");
    enabled_store
        .observe_profile(&enabled_profile, 10, 1)
        .expect("enabled sampler profile activates");
    let mut config = ModuleConfig::default();
    config.log.perf_interval_secs = 1;
    let enabled_state = test_module_state_with_config(enabled_store, enabled_profile, config);
    enabled_state
        .runtime
        .execution_stats
        .lock()
        .expect("execution stats lock")
        .in_flight = 1;
    let _activity = enabled_state
        .runtime
        .activity_telemetry
        .begin("active-model");
    let sampler = start_perf_sampler(Arc::clone(&enabled_state)).expect("sampler starts");
    tokio::time::sleep(Duration::from_millis(1_200)).await;
    sampler.abort();
    // The aborted task still owns a clone of the state, and the state owns the
    // open store. Windows refuses to delete a directory holding an open file,
    // so wait for the task to finish unwinding and release every handle
    // before the cleanup below.
    let _ = sampler.await;
    drop(_activity);
    drop(enabled_state);

    let activity_lines = fs::read_to_string(log_handle.path())
        .expect("perf log reads")
        .lines()
        .filter(|line| line.contains("synapse.perf: activity "))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    assert_eq!(activity_lines.len(), 1, "{activity_lines:#?}");
    assert!(activity_lines[0].contains("in_flight=1"));
    assert!(activity_lines[0].contains("by_model=active-model:1"));
    assert!(activity_lines[0].contains("queue_depth=0 waiters=0"));

    fs::remove_dir_all(disabled_root).expect("remove disabled sampler state");
    fs::remove_dir_all(enabled_root).expect("remove enabled sampler state");
}

#[tokio::test]
async fn admission_status_counts_registered_but_nonresident_profile_lanes() {
    let (root, descriptor) = test_storage_descriptor("admission-catalog-lanes");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("test-os");
    store.activate_profile(&profile, 1, 1000).unwrap();
    let state = test_module_state(store, profile);
    state
        .runtime
        .catalog
        .lock()
        .unwrap()
        .get_mut("stuck-model")
        .unwrap()
        .spec = {
        let mut spec = catalog_fixture_config("gte-modernbert-base.owned-metal");
        spec.model_id = "stuck-model".into();
        spec
    };
    assert!(state.runtime.loaded_models().is_empty());
    let reply = response_result(admission_status(state).await, "admission.status");
    assert_eq!(reply["lanes"], json!([]));
    assert_eq!(reply["catalog_lanes"], 1);
    assert_eq!(reply["certified_lanes"], 0);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn admission_status_counts_refused_admissions_by_wire_reason() {
    let (root, descriptor) = test_storage_descriptor("admission-refusal-counters");
    let store = Arc::new(SynapseStore::open(&descriptor).expect("test store opens"));
    let profile = test_machine_profile("test-os");
    store
        .observe_profile(&profile, 10, 1)
        .expect("test profile activates");
    let state = test_module_state(Arc::clone(&store), profile);
    let error = match state.runtime.admit_inline(
        "test-model",
        None,
        QueueClass::Interactive,
        state.runtime.inline.byte_budget.saturating_add(1),
        None,
        None,
    ) {
        Ok(_) => panic!("an over-budget request must be refused"),
        Err(error) => error,
    };
    assert_eq!(error.code, "queue_full");

    let HandlerOutcome::Response(response) = admission_status(Arc::clone(&state)).await else {
        panic!("admission.status should return a response")
    };
    let payload: Value = serde_json::from_slice(&response).expect("admission status is JSON");
    assert_eq!(payload["result"]["refusals"]["queue_full"]["count"], 1);
    assert!(payload["result"]["refusals"]["queue_full"]["last_at_ms"]
        .as_u64()
        .is_some_and(|value| value > 0));
    assert_eq!(payload["result"]["jobs_minted"], 0);

    drop(state);
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(start_paused = true)]
async fn execution_permit_timeout_fires_when_all_permits_are_held() {
    let runtime = RuntimeState::from_catalog(ModuleConfig::default(), Vec::new())
        .expect("test runtime should initialize");
    let permit_count = runtime.execution.available_permits();
    let mut held = Vec::with_capacity(permit_count);
    for _ in 0..permit_count {
        held.push(
            runtime
                .execution
                .clone()
                .acquire_owned()
                .await
                .expect("test should hold an execution permit"),
        );
    }
    let start = tokio::time::Instant::now();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(20);
    let error = acquire_execution_permit(&runtime, QueueClass::Interactive, Some(deadline))
        .await
        .err()
        .expect("a saturated execution semaphore must time out");
    let elapsed = start.elapsed();
    assert_eq!(error.code, "deadline_exceeded");
    crate::cause_baseline_tests::assert_causes(error.details.as_ref().unwrap(), &["took_too_long"]);
    assert_eq!(error.class, ErrorClass::Transient);
    assert!(
        (Duration::from_millis(10)..=Duration::from_millis(500)).contains(&elapsed),
        "execution-permit timeout fired outside its bound: {elapsed:?}"
    );

    let zero_start = tokio::time::Instant::now();
    let zero_error = acquire_execution_permit(
        &runtime,
        QueueClass::Interactive,
        Some(tokio::time::Instant::now()),
    )
    .await
    .err()
    .expect("a saturated execution semaphore must reject a zero deadline");
    assert_eq!(zero_error.code, "deadline_exceeded");
    assert!(
        zero_start.elapsed() <= Duration::from_millis(500),
        "zero-deadline execution-permit timeout took too long: {:?}",
        zero_start.elapsed()
    );
    drop(held);
}

#[tokio::test]
async fn admission_telemetry_tracks_startup_reconciliation_of_orphaned_jobs() {
    let (root, descriptor) = test_storage_descriptor("telemetry-orphans");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("telemetry-orphans-os");
    store.observe_profile(&profile, 10, 1).unwrap();

    // Seed store with a job in running state from a prior process (generation 1)
    let admission = store
        .admit_job(
            "orphan-key-1",
            "orphan-digest-1",
            "embed.batch",
            1,
            &json!({"model": "test"}),
            1000,
            10_000,
            10_000,
        )
        .unwrap();
    let job_id = admission.record().job_id.clone();
    assert!(store.mark_job_running(&job_id, 1, 1001).unwrap());

    // New process startup reconciliation with generation 2
    let telemetry = AdmissionTelemetry::default();
    let reconciled = reconcile_startup_orphans(&store, 2, &telemetry).expect("reconcile succeeds");
    assert_eq!(reconciled, 1);

    let snapshot = telemetry.snapshot();
    assert_eq!(snapshot.jobs_inherited, 1);
    assert_eq!(snapshot.jobs_failed, 1);
    assert_eq!(snapshot.jobs_minted, 0);
    assert_eq!(snapshot.jobs_completed, 0);
    assert_eq!(snapshot.jobs_open, 0);

    let record = store.get_job(&job_id).unwrap().expect("job exists");
    assert_eq!(record.state, JOB_STATE_FAILED_TRANSIENT);

    drop(store);
    let _ = std::fs::remove_dir_all(root);
}
