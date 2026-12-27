#![cfg(test)]

#[cfg(unix)]
use super::catalog_request_tests::installed_catalog_boundary_state;
use super::*;

#[cfg(unix)]
#[tokio::test]
async fn profile_catalog_execution_reuses_the_self_check_lane_guard() {
    let (root, _) = test_storage_descriptor("ane-check-guard");
    let mut spec = catalog_fixture_config("gte-modernbert-base.ane-direct-worker");
    spec.model_id = "gte-modernbert-base-ane".into();
    let mut model = catalog_test_model(&root, &spec);
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let engine = tokio::task::spawn_blocking({
        let started = started.clone();
        let release = release.clone();
        move || worker_host::ane_residency::module_mock_engine(started, release)
    })
    .await
    .unwrap();
    Arc::get_mut(&mut model).unwrap().backend = EmbedBackend::DirectAne(engine);
    let runtime = Arc::new(RuntimeState::from_catalog(ModuleConfig::default(), vec![]).unwrap());
    let guard = Arc::new(
        lane_serving_gate(&runtime, &model.model_id)
            .write_owned()
            .await,
    );
    let task = tokio::spawn({
        let runtime = runtime.clone();
        let model = model.clone();
        let guard = guard.clone();
        async move {
            execute_embedding_with_catalog_guard(
                &runtime,
                &model,
                TokenBatch {
                    items: vec![vec![1]],
                },
                QueueClass::Interactive,
                None,
                None,
                Some(guard),
            )
            .await
        }
    });
    let dispatched = tokio::time::timeout(Duration::from_secs(5), started.notified()).await;
    release.notify_one();
    drop(guard);
    if dispatched.is_err() {
        task.abort();
    } else {
        task.await.unwrap().unwrap();
    }
    drop(model);
    drop(runtime);
    fs::remove_dir_all(root).unwrap();
    assert!(
        dispatched.is_ok(),
        "self-check must not reacquire its own serving-gate guard"
    );
}

#[cfg(unix)]
#[test]
fn profile_preload_serving_requires_numeric_self_check() {
    use synapse_parity::evaluator::{evaluate_subset, ObservedCase, Output};
    let (root, descriptor) = test_storage_descriptor("profile-preload-gate");
    let profile = "gte-modernbert-base.owned-vulkan";
    let state = catalog_test_state(&root, &descriptor, profile);
    let model = state.runtime.loaded_models().into_iter().next().unwrap();
    let error = check_profile_preload_certified(&state, &model).unwrap_err();
    assert_eq!(error.code, "self_check_failed");
    let refs = synapse_certify::self_check::load(profile).unwrap();
    let mut outputs = refs
        .fixtures
        .cases()
        .iter()
        .map(|case| {
            (
                case.id.clone(),
                ObservedCase {
                    output: case.output.clone(),
                    input_ids: case.input_ids.clone(),
                    readout: None,
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    let evaluation = evaluate_subset(
        &refs.manifest,
        profile,
        &model.fingerprint.0,
        &refs.fixtures,
        &outputs,
    )
    .unwrap();
    assert!(evaluation.passed());
    let (id, key) = profile_preload_check_key(&state, &model, profile).unwrap();
    let generation = catalog_check_generation(&state, &id, &key).unwrap();
    complete_profile_preload_check(&state, profile, &id, generation, &evaluation).unwrap();
    assert!(check_profile_preload_certified(&state, &model).is_ok());
    let Output::Embedding(vector) = &mut outputs.get_mut("short-0").unwrap().output else {
        unreachable!()
    };
    vector.pop();
    let failed = evaluate_subset(
        &refs.manifest,
        profile,
        &model.fingerprint.0,
        &refs.fixtures,
        &outputs,
    )
    .unwrap();
    assert!(!failed.passed());
    let generation = catalog_check_generation(&state, &id, &key).unwrap();
    assert_eq!(
        complete_profile_preload_check(&state, profile, &id, generation, &failed)
            .unwrap_err()
            .code,
        "self_check_failed"
    );
    assert_eq!(profile_preload_check_status(&state, &id).unwrap(), "failed");
    assert_eq!(
        check_profile_preload_certified(&state, &model)
            .unwrap_err()
            .code,
        "self_check_failed"
    );
    drop(model);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// The list and serving look for a startup model's self-check under one key, and
/// the list finds it without the model in memory.
#[cfg(unix)]
#[test]
fn models_list_shows_the_stored_self_check_of_an_unloaded_startup_model() {
    let (root, descriptor) = test_storage_descriptor("profile-preload-list");
    let state = catalog_test_state(&root, &descriptor, "gte-modernbert-base.owned-vulkan");
    let model = state.runtime.loaded_models().into_iter().next().unwrap();
    let (id, key) = profile_check_identity(&state, &model).unwrap();
    {
        let mut slots = state.runtime.catalog.lock().unwrap();
        let slot = slots.get_mut(&model.model_id).unwrap();
        slot.loaded = None;
        slot.state = ModelRuntimeState::Unloaded;
    }
    let listed = || {
        let list = models_list_payload(&state);
        let rows = list["models"].as_array().unwrap();
        let row = rows.iter().find(|row| row["model_id"] == model.model_id);
        let row = row.unwrap();
        json!([
            row["self_check"]["state"],
            row["certified"],
            row["serving_admission"]
        ])
    };
    assert_eq!(listed(), json!(["pending", false, "enabled"]));
    for (outcome, expected) in [
        ("passed", json!(["passed", true, "enabled"])),
        ("failed", json!(["failed", false, "disabled"])),
    ] {
        let generation = catalog_check_generation(&state, &id, &key).unwrap();
        assert!(catalog_complete_check(&state, &id, generation, outcome, None).unwrap());
        assert_eq!(listed(), expected);
    }
    drop(model);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
async fn assert_direct_ane_absolute_deadline(cold: bool) {
    let (root, _) = test_storage_descriptor("ane-deadline");
    let mut spec = catalog_fixture_config("gte-modernbert-base.ane-direct-worker");
    // A catalog lane id, so execution also takes the lane's serving gate.
    spec.model_id = "gte-modernbert-base-ane".into();
    let mut model = catalog_test_model(&root, &spec);
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let engine = tokio::task::spawn_blocking({
        let started = started.clone();
        let release = release.clone();
        move || {
            if cold {
                worker_host::ane_residency::module_mock_engine_admission(started, release)
            } else {
                worker_host::ane_residency::module_mock_engine(started, release)
            }
        }
    })
    .await
    .unwrap();
    if !cold {
        let worker: Arc<dyn worker_host::ane_residency::AneShapeWorker> =
            engine.serving.channel.clone();
        drop(
            engine
                .serving
                .supervisor
                .lease(&worker, &engine.serving.metadata.model_ref, 128)
                .await
                .unwrap(),
        );
    }
    Arc::get_mut(&mut model).unwrap().backend = EmbedBackend::DirectAne(engine.clone());
    let runtime = Arc::new(RuntimeState::from_catalog(ModuleConfig::default(), vec![]).unwrap());
    let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
    let task = tokio::spawn({
        let model = model.clone();
        let runtime = runtime.clone();
        async move {
            execute_embedding(
                &runtime,
                &model,
                TokenBatch {
                    items: vec![vec![1]],
                },
                QueueClass::Interactive,
                Some(deadline),
                None,
            )
            .await
        }
    });
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    tokio::time::sleep_until(deadline + Duration::from_millis(20)).await;
    let finished_before_reply = task.is_finished();
    let in_flight = runtime.execution_stats.lock().unwrap().in_flight;
    let gate_held = lane_serving_gate(&runtime, &model.model_id)
        .try_write()
        .is_err();
    release.notify_one();
    let result = task.await.unwrap();
    tokio::task::spawn_blocking({
        let engine = engine.clone();
        move || engine.unload()
    })
    .await
    .unwrap()
    .unwrap();
    // A deadline that expires during the request's own first-time compile
    // is reported as shape_compiling; one that expires during ordinary
    // inference stays deadline_exceeded.
    let error = result.unwrap_err();
    assert_eq!(
        error.code,
        if cold {
            "shape_compiling"
        } else {
            "deadline_exceeded"
        },
        "{error:?}"
    );
    assert!(
        finished_before_reply,
        "caller deadline must bound the result wait"
    );
    assert!(
        gate_held,
        "expired work must retain its serving-gate guard while its reply drains"
    );
    // An execution permit is held only around the inference exchange,
    // so a compile (cold) holds none and an inference (warm) holds one.
    assert_eq!(
        in_flight,
        if cold { 0 } else { 1 },
        "expired work must retain its permit while an inference reply drains"
    );
    assert_eq!(engine.serving.supervisor.stats().restarts, 0);
    assert_eq!(
        engine.serving.channel.request_count(),
        if cold { 1 } else { 2 },
        "late admission must not dispatch inference"
    );
    drop(model);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
#[cfg(unix)]
async fn direct_ane_warm_reply_after_absolute_deadline_is_discarded() {
    assert_direct_ane_absolute_deadline(false).await;
}

#[tokio::test]
#[cfg(unix)]
async fn direct_ane_cold_admission_after_absolute_deadline_is_drained_without_inference() {
    assert_direct_ane_absolute_deadline(true).await;
}

#[cfg(unix)]
pub(crate) const ANE_TEST_LANE: &str = "gte-modernbert-base-ane";

#[cfg(unix)]
pub(crate) struct AneLaneFixture {
    pub(crate) root: PathBuf,
    pub(crate) state: Arc<ModuleState>,
    pub(crate) engine: Arc<worker_host::ane_residency::DirectAneEngine>,
    pub(crate) control: worker_host::ane_residency::ModuleMockControl,
}

/// A loaded direct-ANE catalog lane served by the mock worker, optionally
/// with its numerical self-check already recorded as passed.
#[cfg(unix)]
pub(crate) async fn ane_lane_fixture(label: &str, self_check_passed: bool) -> AneLaneFixture {
    let (root, descriptor) = test_storage_descriptor(label);
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile(&format!("{label}-os"));
    store.activate_profile(&profile, 1, 1000).unwrap();
    let state = test_module_state(store, profile);
    let mut spec = catalog_fixture_config("gte-modernbert-base.ane-direct-worker");
    spec.model_id = ANE_TEST_LANE.into();
    let mut model = catalog_test_model(&root, &spec);
    let (engine, control) =
        tokio::task::spawn_blocking(worker_host::ane_residency::module_mock_engine_controlled)
            .await
            .unwrap();
    Arc::get_mut(&mut model).unwrap().backend = EmbedBackend::DirectAne(engine.clone());
    if self_check_passed {
        let (entry, backend) = resolved_catalog_lane(&state.runtime, ANE_TEST_LANE).unwrap();
        let (id, key) = catalog_self_check_key(&state, entry, backend).unwrap();
        let generation = catalog_check_generation(&state, &id, &key).unwrap();
        assert!(catalog_complete_check(&state, &id, generation, "passed", None).unwrap());
    }
    state.runtime.catalog.lock().unwrap().insert(
        ANE_TEST_LANE.into(),
        ModelSlot {
            spec,
            loaded: Some(model),
            state: ModelRuntimeState::Ready,
            notify: Arc::new(Notify::new()),
            last_cold_load_ms: None,
        },
    );
    AneLaneFixture {
        root,
        state,
        engine,
        control,
    }
}

#[cfg(unix)]
fn ane_lane_model(state: &ModuleState) -> Arc<EmbeddingModel> {
    model_slot_snapshot(&state.runtime, ANE_TEST_LANE)
        .and_then(|slot| slot.loaded)
        .expect("loaded test lane")
}

#[cfg(unix)]
async fn embed_on_ane_lane(
    state: &ModuleState,
    tokens: usize,
    deadline: Option<tokio::time::Instant>,
) -> Result<Vectors, WireOperationError> {
    execute_embedding(
        &state.runtime,
        &ane_lane_model(state),
        TokenBatch {
            items: vec![vec![1; tokens]],
        },
        QueueClass::Interactive,
        deadline,
        None,
    )
    .await
}

#[cfg(unix)]
#[tokio::test]
async fn a_resting_neural_engine_lane_is_a_finding() {
    let fixture = installed_ready_ane_fixture().await;
    let findings = || async {
        let request = MethodEnvelope {
            method: "diagnostics.findings".into(),
            params: Value::Null,
        };
        let reply = dispatch_request(fixture.state.clone(), request).await;
        response_result(reply, "diagnostics.findings")["findings"].clone()
    };
    for _ in 0..2 {
        assert_eq!(findings().await, json!([]));
        fixture.control.fail_next_inference();
        embed_on_ane_lane(&fixture.state, 1, None)
            .await
            .expect_err("the worker dies");
    }
    let findings = findings().await;
    assert_eq!(findings[0]["check"], "worker_quarantined", "{findings}");
    assert_eq!(
        findings[0]["samples"],
        json!([{"lane_id": ANE_TEST_LANE, "cached": false}])
    );
    finish_ane_lane_fixture(fixture).await;
}

#[cfg(unix)]
pub(crate) async fn finish_ane_lane_fixture(fixture: AneLaneFixture) {
    let AneLaneFixture {
        root,
        state,
        engine,
        control,
    } = fixture;
    drop((state, control));
    let _ = tokio::task::spawn_blocking(move || engine.unload()).await;
    let _ = fs::remove_dir_all(root);
}

/// What a short request does before it executes: the resolver's wait for
/// the lane lock, then profile certification, both with a 6 s budget.
#[cfg(unix)]
async fn resolve_and_certify_ane_lane(state: &Arc<ModuleState>) -> Result<(), WireOperationError> {
    let (guard, _) = catalog_resolution_guard(&state.runtime, ANE_TEST_LANE, 6000).await?;
    drop(guard);
    ensure_profile_preload_ready(
        state.clone(),
        ANE_TEST_LANE,
        Some(tokio::time::Instant::now() + Duration::from_secs(6)),
    )
    .await
    .map(drop)
}

#[cfg(unix)]
pub(crate) async fn installed_ready_ane_fixture() -> AneLaneFixture {
    let (root, state) = tokio::task::spawn_blocking(|| {
        installed_catalog_boundary_state("gte-modernbert-base", "ane")
    })
    .await
    .unwrap();
    let (mut engine, control) =
        tokio::task::spawn_blocking(worker_host::ane_residency::module_mock_engine_controlled)
            .await
            .unwrap();
    // Transport silence is a separate fault from a request waiting behind work.
    Arc::get_mut(&mut Arc::get_mut(&mut engine).unwrap().serving)
        .unwrap()
        .metadata
        .timeout = Duration::from_secs(10);
    let mut slots = state.runtime.catalog.lock().unwrap();
    let slot = slots.get_mut(ANE_TEST_LANE).unwrap();
    let mut model = slot.loaded.take().unwrap();
    Arc::get_mut(&mut model).unwrap().backend = EmbedBackend::DirectAne(engine.clone());
    slot.loaded = Some(model);
    drop(slots);
    AneLaneFixture {
        root,
        state,
        engine,
        control,
    }
}

#[cfg(unix)]
async fn resolve_ready_ane_request(
    state: Arc<ModuleState>,
    budget: u64,
) -> Result<Vectors, WireOperationError> {
    let deadline = tokio::time::Instant::now() + Duration::from_millis(budget);
    let model = resolve_serving_model(
        state.clone(),
        Some(ANE_TEST_LANE),
        ModelTask::Embed,
        None,
        None,
        Some(budget),
    )
    .await?;
    ensure_profile_request_certified(state.clone(), &model, Some(deadline)).await?;
    execute_embedding(
        &state.runtime,
        &model,
        TokenBatch {
            items: vec![vec![1]],
        },
        QueueClass::Interactive,
        Some(deadline),
        None,
    )
    .await
}

#[tokio::test]
#[cfg(unix)]
async fn ready_catalog_exchange_waits_beyond_five_seconds_and_keeps_its_deadline() {
    let fixture = installed_ready_ane_fixture().await;
    resolve_ready_ane_request(fixture.state.clone(), 30000)
        .await
        .unwrap();
    let (started, release) = ane_gate();
    fixture
        .control
        .hold_next_inference(started.clone(), release.clone());
    let first = tokio::spawn(resolve_ready_ane_request(fixture.state.clone(), 30000));
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    let long = tokio::spawn(resolve_ready_ane_request(fixture.state.clone(), 30000));
    let began = Instant::now();
    let short = resolve_ready_ane_request(fixture.state.clone(), 100).await;
    let elapsed = began.elapsed();
    tokio::time::sleep(Duration::from_millis(5200)).await;
    let answered_early = long.is_finished();
    release.notify_one();
    let first = first.await.unwrap();
    let long = long.await.unwrap();
    finish_ane_lane_fixture(fixture).await;
    assert!(
        !answered_early,
        "a certified lane must wait for the exchange, not a loading heuristic"
    );
    assert!(first.is_ok(), "{first:?}");
    assert!(long.is_ok(), "{long:?}");
    let error = short.unwrap_err();
    assert_eq!(error.code, "deadline_exceeded", "{error:?}");
    assert!(!error.safe_to_retry_same_request);
    // The deadline_exceeded code already rules out the five-second loading
    // cap; the bound only catches a hang, with room for a loaded runner.
    assert!(
        elapsed >= Duration::from_millis(100) && elapsed < Duration::from_secs(5),
        "{elapsed:?}"
    );
}

#[tokio::test]
#[cfg(unix)]
async fn delayed_ready_catalog_resolver_uses_the_request_deadline() {
    let fixture = installed_ready_ane_fixture().await;
    *fixture.state.runtime.resolver_ready_delay.lock().unwrap() = Some(Duration::from_millis(5200));
    let began = Instant::now();
    let served = resolve_ready_ane_request(fixture.state.clone(), 30000).await;
    let elapsed = began.elapsed();
    // The resolver's readiness task retains the lane lifecycle lock after caller expiry.
    let lock = catalog_lane_lock(&fixture.state.runtime, ANE_TEST_LANE)
        .lock_owned()
        .await;
    drop(lock);
    finish_ane_lane_fixture(fixture).await;
    assert!(
        elapsed >= Duration::from_secs(5),
        "the readiness delay did not execute: {elapsed:?}"
    );
    assert!(
        served.is_ok(),
        "a delayed Ready resolver must serve within the request deadline: {served:?}"
    );
}

#[tokio::test]
#[cfg(unix)]
async fn ready_catalog_lifecycle_wait_uses_the_request_deadline() {
    let fixture = installed_ready_ane_fixture().await;
    let guard = catalog_lane_lock(&fixture.state.runtime, ANE_TEST_LANE)
        .lock_owned()
        .await;
    let long = tokio::spawn(resolve_ready_ane_request(fixture.state.clone(), 30000));
    let short = resolve_ready_ane_request(fixture.state.clone(), 100).await;
    tokio::time::sleep(Duration::from_millis(5200)).await;
    let answered_early = long.is_finished();
    drop(guard);
    let long = long.await.unwrap();
    finish_ane_lane_fixture(fixture).await;
    assert!(
        !answered_early,
        "a Ready lifecycle waiter must not expire at five seconds"
    );
    assert!(long.is_ok(), "{long:?}");
    let error = short.unwrap_err();
    assert_eq!(error.code, "deadline_exceeded", "{error:?}");
    assert!(!error.safe_to_retry_same_request);
}

#[tokio::test(start_paused = true)]
async fn request_deadline_inline_admission_preserves_fractional_budget() {
    let runtime = RuntimeState::from_catalog(ModuleConfig::default(), Vec::new()).unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(1200);
    tokio::time::advance(Duration::from_micros(600_250)).await;
    let admission = runtime
        .admit_inline_until("test-model", None, QueueClass::Bulk, 1, deadline, None)
        .unwrap();
    assert_eq!(admission.deadline(), deadline);
}

#[tokio::test(start_paused = true)]
async fn request_deadline_remaining_milliseconds_round_up() {
    let now = tokio::time::Instant::now();
    for (remaining_ns, expected_ms) in [
        (0, 0),
        (1, 1),
        (999_999, 1),
        (1_000_000, 1),
        (1_000_001, 2),
        (599_750_000, 600),
    ] {
        assert_eq!(
            remaining_request_ms(now + Duration::from_nanos(remaining_ns)),
            expected_ms,
            "remaining_ns={remaining_ns}"
        );
    }
    assert_eq!(remaining_request_ms(now - Duration::from_nanos(1)), 0);
}

#[tokio::test(start_paused = true)]
async fn request_deadline_profile_resolution_keeps_submillisecond_budget() {
    let (root, descriptor) = test_storage_descriptor("profile-resolution-deadline");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("test-os");
    store.observe_profile(&profile, 10, 1).unwrap();
    let state = test_module_state(store, profile);
    {
        let mut catalog = state.runtime.catalog.lock().unwrap();
        let slot = catalog.get_mut("stuck-model").unwrap();
        slot.spec
            .engine_identity
            .build_flags
            .insert("profile".to_string(), "test".to_string());
        // An in-progress load stays pending without spawning a real worker.
        slot.state = ModelRuntimeState::Loading;
    }
    let deadline = tokio::time::Instant::now() + Duration::from_micros(500);
    {
        let resolution = resolve_serving_model_until(
            state.clone(),
            Some("stuck-model"),
            ModelTask::Embed,
            None,
            None,
            deadline,
        );
        tokio::pin!(resolution);
        tokio::select! {
            biased;
            _ = &mut resolution => panic!("model resolution expired before its deadline"),
            _ = std::future::ready(()) => {}
        }
        tokio::time::advance(Duration::from_millis(1)).await;
        let error = resolution.await.err().expect("the load must time out");
        assert_eq!(error.code, "model_loading");
        assert!(tokio::time::Instant::now() >= deadline);
    }
    drop(state);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
#[cfg(unix)]
async fn catalog_batch_resolution_and_execution_share_one_deadline() {
    let fixture = installed_ready_ane_fixture().await;
    resolve_ready_ane_request(fixture.state.clone(), 30000)
        .await
        .unwrap();
    let (started, release) = ane_gate();
    fixture
        .control
        .hold_next_inference(started.clone(), release.clone());
    let first = tokio::spawn(resolve_ready_ane_request(fixture.state.clone(), 30000));
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    // Resolution spends most of the budget. If execution restarted the
    // budget instead of inheriting what is left, the request would end
    // about 5.5 s later than its deadline, which a loaded runner cannot
    // mistake for the 6 s it should take.
    *fixture.state.runtime.resolver_ready_delay.lock().unwrap() = Some(Duration::from_millis(5500));
    let began = Instant::now();
    let result = response_result(
        embed_batch(
            fixture.state.clone(),
            json!({
                "model": ANE_TEST_LANE, "texts": ["test"],
                "deadline_ms": 6000, "accept_declared": true,
            }),
        )
        .await,
        "embed.batch",
    );
    let elapsed = began.elapsed();
    release.notify_one();
    let first = first.await.unwrap();
    finish_ane_lane_fixture(fixture).await;
    assert!(first.is_ok(), "{first:?}");
    assert_eq!(result["error"]["code"], "deadline_exceeded", "{result}");
    assert_eq!(result["error"]["safe_to_retry_same_request"], false);
    assert!(
        elapsed >= Duration::from_millis(6000) && elapsed < Duration::from_secs(11),
        "resolution must consume execution time, not restart the budget: {elapsed:?}"
    );
}

#[tokio::test]
#[cfg(unix)]
async fn validated_catalog_readiness_is_fenced_by_model_key_and_generation() {
    let fixture = installed_ready_ane_fixture().await;
    let state = &fixture.state;
    let model = ane_lane_model(state);
    assert!(validated_model_readiness(state, &model).unwrap());
    let (id, key) = profile_check_identity(state, &model).unwrap();
    let previous_generation =
        state.runtime.validated_readiness.lock().unwrap().models[ANE_TEST_LANE].generation;
    let generation = catalog_check_generation(state, &id, &key).unwrap();
    assert!(generation > previous_generation);
    assert!(
        !validated_model_readiness(state, &model).unwrap(),
        "a running generation is not passed"
    );
    assert!(!catalog_complete_check(state, &id, previous_generation, "passed", None).unwrap());
    assert!(!validated_model_readiness(state, &model).unwrap());
    assert!(catalog_complete_check(state, &id, generation, "passed", None).unwrap());
    assert!(validated_model_readiness(state, &model).unwrap());
    state
        .runtime
        .validated_readiness
        .lock()
        .unwrap()
        .models
        .get_mut(ANE_TEST_LANE)
        .unwrap()
        .check_id = "obsolete-key".into();
    assert!(validated_model_readiness(state, &model).unwrap());
    assert_eq!(
        state.runtime.validated_readiness.lock().unwrap().models[ANE_TEST_LANE].check_id,
        id,
        "readiness must be validated for the current self-check key"
    );
    set_model_slot_state(&state.runtime, ANE_TEST_LANE, ModelRuntimeState::Unloaded);
    assert!(
        !validated_model_readiness(state, &model).unwrap(),
        "an unloaded slot cannot reuse readiness"
    );
    set_model_slot_state(&state.runtime, ANE_TEST_LANE, ModelRuntimeState::Ready);
    let mut replacement = catalog_test_model(
        &fixture.root,
        &model_slot_snapshot(&state.runtime, ANE_TEST_LANE)
            .unwrap()
            .spec,
    );
    Arc::get_mut(&mut replacement).unwrap().backend =
        EmbedBackend::DirectAne(fixture.engine.clone());
    state
        .runtime
        .catalog
        .lock()
        .unwrap()
        .get_mut(ANE_TEST_LANE)
        .unwrap()
        .loaded = Some(replacement.clone());
    assert!(
        !validated_model_readiness(state, &model).unwrap(),
        "a replaced instance cannot reuse readiness"
    );
    assert!(validated_model_readiness(state, &replacement).unwrap());
    drop(replacement);
    drop(model);
    finish_ane_lane_fixture(fixture).await;
}

#[tokio::test]
#[cfg(unix)]
async fn ready_passed_catalog_lane_still_requires_its_initial_install_validation() {
    let fixture = installed_ready_ane_fixture().await;
    fixture
        .state
        .store
        .sqlite()
        .with_conn_fenced(|tx| {
            tx.execute("DELETE FROM catalog_install_members", [])?;
            tx.execute("DELETE FROM catalog_installs", [])?;
            Ok(())
        })
        .unwrap();
    let result = select_catalog_lane(
        &fixture.state,
        Some(ANE_TEST_LANE),
        ModelTask::Embed,
        None,
        None,
    );
    finish_ane_lane_fixture(fixture).await;
    assert_eq!(
        result.unwrap_err().code,
        "model_not_installed",
        "a preloaded Ready model must not bypass initial catalog installation validation"
    );
}

#[tokio::test]
#[cfg(unix)]
async fn catalog_resolver_expiry_does_not_describe_a_failed_lane_as_loading() {
    let fixture = installed_ready_ane_fixture().await;
    let failure = artifact_invalid_error("catalog load failed");
    set_model_slot_state(
        &fixture.state.runtime,
        ANE_TEST_LANE,
        ModelRuntimeState::Failed(failure.clone()),
    );
    let expired = catalog_resolution_expired(
        &fixture.state.runtime,
        ANE_TEST_LANE,
        tokio::time::Instant::now(),
    );
    finish_ane_lane_fixture(fixture).await;
    assert_eq!(
        expired, failure,
        "a settled load failure must not become model_loading"
    );
}

#[tokio::test]
#[cfg(unix)]
async fn validated_ready_catalog_selection_reuses_readiness_without_the_store_lock() {
    let fixture = installed_ready_ane_fixture().await;
    resolve_ready_ane_request(fixture.state.clone(), 30000)
        .await
        .unwrap();
    let held = Arc::new(Notify::new());
    let (release, wait) = std::sync::mpsc::channel();
    let blocker = tokio::task::spawn_blocking({
        let state = fixture.state.clone();
        let held = held.clone();
        move || {
            state
                .store
                .sqlite()
                .with_conn(|_| {
                    held.notify_one();
                    wait.recv_timeout(Duration::from_secs(10)).unwrap();
                    Ok(())
                })
                .unwrap()
        }
    });
    tokio::time::timeout(Duration::from_secs(2), held.notified())
        .await
        .unwrap();
    let mut selected = tokio::task::spawn_blocking({
        let state = fixture.state.clone();
        move || select_catalog_lane(&state, Some(ANE_TEST_LANE), ModelTask::Embed, None, None)
    });
    let result = tokio::time::timeout(Duration::from_secs(1), &mut selected).await;
    release.send(()).unwrap();
    blocker.await.unwrap();
    if result.is_err() {
        let _ = selected.await;
    }
    finish_ane_lane_fixture(fixture).await;
    assert!(
        matches!(result, Ok(Ok(Ok(_)))),
        "validated Ready selection must not wait on store work: {result:?}"
    );
}

#[tokio::test(start_paused = true)]
#[cfg(unix)]
async fn unresolved_catalog_resolver_preserves_the_five_second_loading_cap() {
    for lifecycle in [ModelRuntimeState::Unloaded, ModelRuntimeState::Loading] {
        let fixture = installed_ready_ane_fixture().await;
        {
            let mut slots = fixture.state.runtime.catalog.lock().unwrap();
            let slot = slots.get_mut(ANE_TEST_LANE).unwrap();
            slot.state = lifecycle;
            slot.loaded = None;
        }
        *fixture.state.runtime.resolver_ready_delay.lock().unwrap() =
            Some(Duration::from_millis(6500));
        let began = tokio::time::Instant::now();
        let result = resolve_ready_ane_request(fixture.state.clone(), 30000).await;
        let elapsed = began.elapsed();
        let load_continues = catalog_lane_lock(&fixture.state.runtime, ANE_TEST_LANE)
            .try_lock_owned()
            .is_err();
        let lock = catalog_lane_lock(&fixture.state.runtime, ANE_TEST_LANE)
            .lock_owned()
            .await;
        drop(lock);
        finish_ane_lane_fixture(fixture).await;
        let error = result.unwrap_err();
        assert_eq!(
            error.code, "model_loading",
            "genuine lifecycle work retains the loading response: {error:?}"
        );
        assert_eq!(error.retry_after_ms, Some(250));
        assert!(error.safe_to_retry_same_request);
        assert!(
            load_continues,
            "the loading task must retain lifecycle ownership after the capped response"
        );
        assert_eq!(
            error.message,
            format!("catalog lane '{ANE_TEST_LANE}' is loading")
        );
        assert!(
            elapsed >= Duration::from_secs(5) && elapsed < Duration::from_secs(6),
            "{elapsed:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
#[cfg(unix)]
async fn unresolved_catalog_resolver_uses_deadline_exceeded_when_the_request_budget_runs_out() {
    let fixture = installed_ready_ane_fixture().await;
    {
        let mut slots = fixture.state.runtime.catalog.lock().unwrap();
        let slot = slots.get_mut(ANE_TEST_LANE).unwrap();
        slot.state = ModelRuntimeState::Unloaded;
        slot.loaded = None;
    }
    *fixture.state.runtime.resolver_ready_delay.lock().unwrap() = Some(Duration::from_millis(300));
    let began = tokio::time::Instant::now();
    let result = resolve_ready_ane_request(fixture.state.clone(), 100).await;
    let elapsed = began.elapsed();
    let lock = catalog_lane_lock(&fixture.state.runtime, ANE_TEST_LANE)
        .lock_owned()
        .await;
    drop(lock);
    finish_ane_lane_fixture(fixture).await;
    let error = result.unwrap_err();
    assert_eq!(
        error.code, "deadline_exceeded",
        "the loading cap must not extend the request deadline: {error:?}"
    );
    assert!(!error.safe_to_retry_same_request);
    assert!(
        elapsed >= Duration::from_millis(100) && elapsed < Duration::from_secs(1),
        "{elapsed:?}"
    );
}

#[tokio::test]
#[cfg(unix)]
async fn a_loading_catalog_resolver_that_observes_ready_uses_the_request_deadline() {
    let fixture = installed_ready_ane_fixture().await;
    let model = ane_lane_model(&fixture.state);
    {
        let mut slots = fixture.state.runtime.catalog.lock().unwrap();
        let slot = slots.get_mut(ANE_TEST_LANE).unwrap();
        slot.state = ModelRuntimeState::Loading;
        slot.loaded = None;
    }
    *fixture.state.runtime.resolver_ready_delay.lock().unwrap() = Some(Duration::from_millis(5200));
    let publish_ready = tokio::spawn({
        let state = fixture.state.clone();
        async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let mut slots = state.runtime.catalog.lock().unwrap();
            let slot = slots.get_mut(ANE_TEST_LANE).unwrap();
            slot.loaded = Some(model);
            slot.state = ModelRuntimeState::Ready;
        }
    });
    let began = Instant::now();
    let result = resolve_ready_ane_request(fixture.state.clone(), 30000).await;
    let elapsed = began.elapsed();
    publish_ready.await.unwrap();
    finish_ane_lane_fixture(fixture).await;
    assert!(
        elapsed >= Duration::from_secs(5),
        "the readiness delay must execute: {elapsed:?}"
    );
    assert!(
        result.is_ok(),
        "a lane that became Ready must not be described as loading: {result:?}"
    );
}

#[tokio::test(start_paused = true)]
#[cfg(unix)]
async fn a_ready_catalog_resolver_that_must_reload_uses_the_loading_cap() {
    let fixture = installed_ready_ane_fixture().await;
    let lock = catalog_lane_lock(&fixture.state.runtime, ANE_TEST_LANE)
        .lock_owned()
        .await;
    *fixture.state.runtime.resolver_ready_delay.lock().unwrap() = Some(Duration::from_millis(6500));
    let request = tokio::spawn(resolve_ready_ane_request(fixture.state.clone(), 30000));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !request.is_finished(),
        "resolution must retain its lifecycle wait"
    );
    {
        let mut slots = fixture.state.runtime.catalog.lock().unwrap();
        let slot = slots.get_mut(ANE_TEST_LANE).unwrap();
        slot.loaded = None;
        slot.state = ModelRuntimeState::Unloaded;
    }
    let began = tokio::time::Instant::now();
    drop(lock);
    let result = request.await.unwrap();
    let elapsed = began.elapsed();
    let load_continues = catalog_lane_lock(&fixture.state.runtime, ANE_TEST_LANE)
        .try_lock_owned()
        .is_err();
    let lock = catalog_lane_lock(&fixture.state.runtime, ANE_TEST_LANE)
        .lock_owned()
        .await;
    drop(lock);
    finish_ane_lane_fixture(fixture).await;
    let error = result.unwrap_err();
    assert_eq!(
        error.code, "model_loading",
        "an unload before lifecycle acquisition requires a capped reload: {error:?}"
    );
    assert_eq!(error.retry_after_ms, Some(250));
    assert!(load_continues);
    assert!(
        elapsed >= Duration::from_secs(5) && elapsed < Duration::from_secs(6),
        "{elapsed:?}"
    );
}

#[cfg(unix)]
pub(crate) fn ane_gate() -> (Arc<Notify>, Arc<Notify>) {
    (Arc::new(Notify::new()), Arc::new(Notify::new()))
}

#[cfg(unix)]
pub(crate) const PACKING_TEST_LANE: &str = "qwen3-embedding-0.6b-ane";
#[cfg(unix)]
const PACKING_TEST_MODEL: &str = "ane-direct:qwen3-embedding-0.6b.ane-direct-worker:pinned";

#[cfg(unix)]
#[derive(Default)]
pub(crate) struct PackingPeer {
    requests: Vec<synapse_core::WorkerRequest>,
    admission_gate: Option<(Arc<Notify>, Arc<Notify>)>,
    inference_gate: Option<(Arc<Notify>, Arc<Notify>)>,
    corrupt: bool,
    /// Answers the next inference with a worker error instead of vectors.
    pub(crate) fail_next_inference: bool,
}

#[cfg(unix)]
async fn packing_test_serving(
    peer: Arc<Mutex<PackingPeer>>,
    supervisor: worker_host::ane_residency::AneResidencySupervisor,
    id: &str,
) -> Arc<worker_host::ane_residency::AneServing<tokio::net::UnixStream>> {
    use synapse_core::{worker_protocol::*, worker_transport::*};
    use worker_host::ane_residency::*;
    let connector: AneWorkerConnector<tokio::net::UnixStream> = Box::new(move || {
        let peer = peer.clone();
        Box::pin(async move {
            let (host, mut worker) = tokio::net::UnixStream::pair().unwrap();
            let task = tokio::spawn(async move {
                let max = DEFAULT_MAX_FRAME_BYTES;
                let mut resident = BTreeSet::new();
                while let Ok(request) = read_json::<WorkerRequest, _>(&mut worker, max).await {
                    let raw = if request.carries_raw_frame() {
                        Some(read_raw(&mut worker, max).await.unwrap())
                    } else {
                        None
                    };
                    peer.lock().unwrap().requests.push(request.clone());
                    let inventory = || AnePlacementInventory {
                        executables: (0..28)
                            .map(|layer| AneExecutable {
                                id: format!("layer-{layer}"),
                                layers: vec![layer],
                            })
                            .collect(),
                        cpu_stages: vec!["cpu_tail".into()],
                    };
                    let mut output = None;
                    let response = match &request {
                        WorkerRequest::AneAdmitShape { req_id, shape, .. } => {
                            resident.insert((false, *shape));
                            WorkerResponse::Admitted {
                                req_id: req_id.clone(),
                                inventory: inventory(),
                                cache_hit_layers: None,
                                compiled_layers: None,
                            }
                        }
                        WorkerRequest::AneAdmitPacked { req_id, .. } => {
                            let gate = peer.lock().unwrap().admission_gate.take();
                            if let Some((started, release)) = gate {
                                started.notify_one();
                                release.notified().await;
                            }
                            resident.insert((true, 256));
                            WorkerResponse::Admitted {
                                req_id: req_id.clone(),
                                inventory: inventory(),
                                cache_hit_layers: None,
                                compiled_layers: None,
                            }
                        }
                        WorkerRequest::AneEvictShape { req_id, shape, .. } => {
                            resident.remove(&(false, *shape));
                            WorkerResponse::Evicted {
                                req_id: req_id.clone(),
                            }
                        }
                        WorkerRequest::AneEvictPacked { req_id, .. } => {
                            resident.remove(&(true, 256));
                            WorkerResponse::Evicted {
                                req_id: req_id.clone(),
                            }
                        }
                        WorkerRequest::EmbedBatch { req_id, items, .. }
                        | WorkerRequest::EmbedPacked { req_id, items, .. } => {
                            let gate = peer.lock().unwrap().inference_gate.take();
                            if let Some((started, release)) = gate {
                                started.notify_one();
                                release.notified().await;
                            }
                            if std::mem::take(&mut peer.lock().unwrap().fail_next_inference) {
                                let failed = WorkerResponse::Err {
                                    req_id: Some(req_id.clone()),
                                    code: "injected".into(),
                                    msg: "injected inference failure".into(),
                                    memory_admission: None,
                                };
                                if write_json(&mut worker, &failed, max).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                            let packed = matches!(request, WorkerRequest::EmbedPacked { .. });
                            if let WorkerRequest::EmbedPacked { passes, .. } = &request {
                                synapse_core::validate_packed_passes(
                                    &items.iter().map(|item| item.n_tokens).collect::<Vec<_>>(),
                                    passes,
                                )
                                .unwrap();
                                assert!(
                                    resident.contains(&(true, 256)),
                                    "packed dispatch must be resident"
                                );
                            } else {
                                assert!(
                                    items.iter().all(|item| resident.contains(&(
                                        false,
                                        *worker_host::ane_residency::ANE_SHAPE_LADDER
                                            .iter()
                                            .find(|&&width| width >= item.n_tokens)
                                            .unwrap()
                                    ))),
                                    "standalone dispatch must use its natural resident rung"
                                );
                            }
                            let ids = decode_i32_frame(raw.as_ref().unwrap()).unwrap();
                            let mut offset = 0;
                            let values = items
                                .iter()
                                .map(|item| {
                                    let value = ids[offset] as f32;
                                    offset += item.n_tokens;
                                    value
                                        + if packed && peer.lock().unwrap().corrupt {
                                            1.0
                                        } else {
                                            0.0
                                        }
                                })
                                .collect::<Vec<_>>();
                            assert_eq!(offset, ids.len());
                            output = Some(encode_f32_frame(&values));
                            WorkerResponse::Vectors {
                                req_id: req_id.clone(),
                                dims: 1,
                                n: items.len(),
                            }
                        }
                        _ => WorkerResponse::unsupported_request(&request),
                    };
                    if write_json(&mut worker, &response, max).await.is_err() {
                        break;
                    }
                    if let Some(output) = output {
                        if write_raw(&mut worker, &output, max).await.is_err() {
                            break;
                        }
                    }
                }
            });
            Ok(AneWorkerSession {
                pid: None,
                stream: host,
                packed: Some(synapse_core::PackedCapability::tight256()),
                max_frame: None,
                confirm_exit: Box::pin(async move {
                    task.await
                        .map_err(|error| AneResidencyError::Channel(error.to_string()))?;
                    Ok(())
                }),
            })
        })
    });
    let channel = Arc::new(
        AneWorkerChannel::connect(id, DEFAULT_MAX_FRAME_BYTES, connector)
            .await
            .unwrap(),
    );
    Arc::new(
        AneServing::new(
            channel,
            supervisor,
            AneServingMetadata {
                model_ref: PACKING_TEST_MODEL.into(),
                dims: 1,
                buckets: worker_host::ane_residency::ANE_SHAPE_LADDER.to_vec(),
                pooling: WorkerPooling::Last,
                normalize: true,
                timeout: Duration::from_secs(3),
            },
        )
        .unwrap(),
    )
}

#[cfg(unix)]
pub(crate) async fn packing_lane_fixture(
    config: ModuleConfig,
    passed: bool,
) -> (AneLaneFixture, Arc<Mutex<PackingPeer>>) {
    let (root, descriptor) = test_storage_descriptor("module-packing");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("packing-os");
    store.activate_profile(&profile, 1, 1000).unwrap();
    let state = test_module_state_with_config(store, profile, config);
    let mut spec = catalog_fixture_config("qwen3-embedding-0.6b.ane-direct-worker");
    spec.model_id = PACKING_TEST_LANE.into();
    spec.fingerprint = Fingerprint(
        state
            .runtime
            .release_catalog
            .entry("qwen3-embedding-0.6b")
            .unwrap()
            .backend("ane")
            .unwrap()
            .fingerprint
            .clone(),
    );
    let mut model = catalog_test_model(&root, &spec);
    let (mut engine, control) =
        tokio::task::spawn_blocking(worker_host::ane_residency::module_mock_engine_controlled)
            .await
            .unwrap();
    engine.serving.retire().await.unwrap();
    let peer = Arc::new(Mutex::new(PackingPeer::default()));
    Arc::get_mut(&mut engine).unwrap().serving = packing_test_serving(
        peer.clone(),
        worker_host::ane_residency::AneResidencySupervisor::new(Default::default()),
        "module-packing",
    )
    .await;
    Arc::get_mut(&mut model).unwrap().backend = EmbedBackend::DirectAne(engine.clone());
    state.runtime.catalog.lock().unwrap().insert(
        PACKING_TEST_LANE.into(),
        ModelSlot {
            spec,
            loaded: Some(model),
            state: ModelRuntimeState::Ready,
            notify: Arc::new(Notify::new()),
            last_cold_load_ms: None,
        },
    );
    if passed {
        let model = model_slot_snapshot(&state.runtime, PACKING_TEST_LANE)
            .unwrap()
            .loaded
            .unwrap();
        let (id, key) = profile_check_identity(&state, &model).unwrap();
        let generation = catalog_check_generation(&state, &id, &key).unwrap();
        assert!(catalog_complete_check(&state, &id, generation, "passed", None).unwrap());
    }
    (
        AneLaneFixture {
            root,
            state,
            engine,
            control,
        },
        peer,
    )
}

#[cfg(unix)]
async fn packing_call(
    state: &ModuleState,
    rows: Vec<Vec<u32>>,
    deadline: Option<tokio::time::Instant>,
) -> Result<Vectors, WireOperationError> {
    let model = model_slot_snapshot(&state.runtime, PACKING_TEST_LANE)
        .unwrap()
        .loaded
        .unwrap();
    execute_embedding(
        &state.runtime,
        &model,
        TokenBatch { items: rows },
        QueueClass::Bulk,
        deadline,
        None,
    )
    .await
}

#[cfg(unix)]
async fn packing_attempt_settled(state: &ModuleState) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let preparation = state
                .runtime
                .activity_telemetry
                .packed_preparations
                .lock()
                .unwrap()
                .get(PACKING_TEST_LANE)
                .unwrap()
                .clone();
            if !preparation.state.lock().unwrap().running {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("preparation must finish or defer, not wait for budget");
}

#[cfg(unix)]
fn packing_config() -> ModuleConfig {
    parse_module_config_json(r#"{"ane_direct":{"tight_packing":true}}"#, "test").unwrap()
}

#[cfg(unix)]
fn packing_test_numeric(config: &ModuleConfig) -> NumericProfile {
    let spec = catalog_fixture_config("qwen3-embedding-0.6b.ane-direct-worker");
    let mut numeric: NumericProfile = serde_json::from_value(json!({
        "model_digest": spec.artifact_digest,
        "quant": spec.quant,
        "engine": spec.engine_identity,
        "sanitized_tokenizer_digest": spec.tokenizer_sanitized_digest,
        "pooling": "last_token",
        "normalization": "l2",
        "dtype": spec.owned_dtype,
        "flash_attention": "disabled",
        "certified_shape": {
            "max_context_tokens": spec.max_tokens,
            "max_batch_tokens": config.inline.max_tokens,
            "max_micro_batch_tokens": config.jobs.bulk_quantum_tokens,
            "max_sequences": config.inline.max_items,
        },
        "thread_policy": "balanced",
    }))
    .unwrap();
    CatalogProfile::load("qwen3-embedding-0.6b.ane-direct-worker")
        .unwrap()
        .apply_numeric_profile(&mut numeric);
    assert_eq!(numeric.numeric_profile_id(), spec.numeric_profile_id);
    numeric
}

#[tokio::test]
#[cfg(unix)]
async fn omitted_tight_packing_never_prepares_qualifies_or_dispatches_even_a_qualified_key() {
    use synapse_core::WorkerRequest;
    let config = parse_module_config_json(
        r#"{"jobs":{"bulk_quantum_tokens":3072}}"#,
        "existing install",
    )
    .unwrap();
    let before = packing_test_numeric(&config).stable_bytes();
    assert_eq!(
        before,
        packing_test_numeric(&packing_config()).stable_bytes()
    );
    let (fixture, peer) = packing_lane_fixture(config, true).await;
    // Install a genuinely qualified resident key first, so disabling
    // tight_packing cannot pass merely because the worker lacked packing.
    assert!(fixture.engine.serving.prepare_packed().await.unwrap());
    peer.lock().unwrap().requests.clear();
    run_lane_check(&fixture.state, PACKING_TEST_LANE)
        .await
        .unwrap();
    assert!(fixture
        .state
        .runtime
        .activity_telemetry
        .packed_preparations
        .lock()
        .unwrap()
        .is_empty());
    assert_eq!(
        packing_call(&fixture.state, vec![vec![41; 127], vec![42; 129]], None)
            .await
            .unwrap(),
        vec![vec![41.0], vec![42.0]]
    );
    assert!(peer
        .lock()
        .unwrap()
        .requests
        .iter()
        .all(|request| !matches!(
            request,
            WorkerRequest::AneAdmitPacked { .. } | WorkerRequest::EmbedPacked { .. }
        )));
    assert_eq!(
        before,
        packing_test_numeric(&ModuleConfig::default()).stable_bytes()
    );
    finish_ane_lane_fixture(fixture).await;
}

#[tokio::test]
#[cfg(unix)]
async fn tight_packing_prepares_after_self_check_and_preserves_bounded_dispatch() {
    use synapse_core::WorkerRequest;
    let (fixture, peer) = packing_lane_fixture(packing_config(), false).await;
    *fixture
        .state
        .runtime
        .profile_check_passes_for_test
        .lock()
        .unwrap() = true;
    assert!(fixture
        .state
        .runtime
        .activity_telemetry
        .packed_preparations
        .lock()
        .unwrap()
        .is_empty());
    run_lane_check(&fixture.state, PACKING_TEST_LANE)
        .await
        .unwrap();
    packing_attempt_settled(&fixture.state).await;
    assert!(profile_check_passed(&fixture.state, PACKING_TEST_LANE)
        .unwrap()
        .is_some());
    assert!(
        fixture
            .state
            .runtime
            .activity_telemetry
            .packed_preparations
            .lock()
            .unwrap()[PACKING_TEST_LANE]
            .state
            .lock()
            .unwrap()
            .finished,
        "packed preparation did not finish after the lane self-check"
    );
    assert!(catalog_lane_lock(&fixture.state.runtime, PACKING_TEST_LANE)
        .try_lock()
        .is_ok());
    peer.lock().unwrap().requests.clear();
    assert_eq!(
        packing_call(&fixture.state, vec![vec![9; 128]], None)
            .await
            .unwrap(),
        vec![vec![9.0]]
    );
    assert!(peer.lock().unwrap().requests.iter().any(|request| matches!(request, WorkerRequest::EmbedBatch { items, .. } if items.len() == 1 && items[0].n_tokens == 128)));
    assert!(!peer
        .lock()
        .unwrap()
        .requests
        .iter()
        .any(|request| matches!(request, WorkerRequest::EmbedPacked { .. })));
    peer.lock().unwrap().requests.clear();
    let model = model_slot_snapshot(&fixture.state.runtime, PACKING_TEST_LANE)
        .unwrap()
        .loaded
        .unwrap();
    let rows = (1..=17).map(|id| vec![id; 127]).collect::<Vec<_>>();
    let expected = (1..=17).map(|id| vec![id as f32]).collect::<Vec<_>>();
    assert_eq!(
        execute_embedding_quanta(
            &fixture.state.runtime,
            &model,
            TokenBatch { items: rows },
            None,
            None
        )
        .await
        .unwrap(),
        expected
    );
    {
        let requests = peer.lock().unwrap();
        let executions = requests
            .requests
            .iter()
            .filter_map(|request| match request {
                WorkerRequest::EmbedBatch { items, .. }
                | WorkerRequest::EmbedPacked { items, .. } => Some(items),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            executions
                .iter()
                .map(|items| items.len())
                .collect::<Vec<_>>(),
            vec![8, 8, 1]
        );
        assert!(executions.iter().all(|items| items
            .iter()
            .map(|item| item.n_tokens)
            .sum::<usize>()
            <= DEFAULT_ENGINE_BATCH_TOKEN_BUDGET as usize));
        assert_eq!(
            requests
                .requests
                .iter()
                .filter(|request| matches!(request, WorkerRequest::EmbedPacked { .. }))
                .count(),
            2
        );
    }
    drop(model);
    finish_ane_lane_fixture(fixture).await;
}

#[tokio::test]
#[cfg(unix)]
async fn tight_packing_qualification_mismatch_disables_only_packing() {
    use synapse_core::WorkerRequest;
    let (fixture, peer) = packing_lane_fixture(packing_config(), true).await;
    peer.lock().unwrap().corrupt = true;
    run_lane_check(&fixture.state, PACKING_TEST_LANE)
        .await
        .unwrap();
    packing_attempt_settled(&fixture.state).await;
    assert!(
        peer.lock()
            .unwrap()
            .requests
            .iter()
            .any(|request| matches!(request, WorkerRequest::EmbedPacked { .. })),
        "packed qualification did not run after the lane self-check"
    );
    peer.lock().unwrap().requests.clear();
    for _ in 0..2 {
        assert_eq!(
            packing_call(&fixture.state, vec![vec![41; 127], vec![42; 129]], None)
                .await
                .unwrap(),
            vec![vec![41.0], vec![42.0]]
        );
        packing_attempt_settled(&fixture.state).await;
    }
    assert!(peer
        .lock()
        .unwrap()
        .requests
        .iter()
        .all(|request| !matches!(
            request,
            WorkerRequest::AneAdmitPacked { .. } | WorkerRequest::EmbedPacked { .. }
        )));
    assert!(profile_check_passed(&fixture.state, PACKING_TEST_LANE)
        .unwrap()
        .is_some());
    finish_ane_lane_fixture(fixture).await;
}

#[tokio::test]
#[cfg(unix)]
async fn tight_packing_admission_contention_keeps_resident_single_deadline_shape_compiling() {
    use synapse_core::WorkerRequest;
    let (fixture, peer) = packing_lane_fixture(packing_config(), true).await;
    packing_call(&fixture.state, vec![vec![7]], None)
        .await
        .unwrap();
    let (started, release) = ane_gate();
    peer.lock().unwrap().admission_gate = Some((started.clone(), release.clone()));
    run_lane_check(&fixture.state, PACKING_TEST_LANE)
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    assert!(catalog_lane_lock(&fixture.state.runtime, PACKING_TEST_LANE)
        .try_lock()
        .is_ok());
    assert!(lane_serving_gate(&fixture.state.runtime, PACKING_TEST_LANE)
        .try_read()
        .is_ok());
    let before = peer.lock().unwrap().requests.len();
    let request = packing_call(
        &fixture.state,
        vec![vec![8; 128]],
        Some(tokio::time::Instant::now() + Duration::from_millis(50)),
    )
    .await;
    assert_eq!(request.unwrap_err().code, "shape_compiling");
    assert_eq!(
        peer.lock().unwrap().requests.len(),
        before,
        "expired request must not dispatch while compilation holds the stream"
    );
    release.notify_one();
    packing_attempt_settled(&fixture.state).await;
    peer.lock().unwrap().requests.clear();
    assert_eq!(
        packing_call(&fixture.state, vec![vec![8; 128]], None)
            .await
            .unwrap(),
        vec![vec![8.0]]
    );
    assert!(peer
        .lock()
        .unwrap()
        .requests
        .iter()
        .all(|request| !matches!(
            request,
            WorkerRequest::AneAdmitPacked { .. } | WorkerRequest::EmbedPacked { .. }
        )));
    finish_ane_lane_fixture(fixture).await;
}

#[tokio::test]
#[cfg(unix)]
async fn tight_packing_budget_defers_until_the_next_idle_transition() {
    use worker_host::ane_residency::*;
    let (fixture, peer) = packing_lane_fixture(packing_config(), true).await;
    let other = packing_test_serving(
        Arc::new(Mutex::new(PackingPeer::default())),
        fixture.engine.serving.supervisor.clone(),
        "other-worker",
    )
    .await;
    let worker: Arc<dyn AneShapeWorker> = other.channel.clone();
    let mut held = Vec::new();
    for width in [128, 256, 512] {
        held.push(
            other
                .supervisor
                .lease(&worker, PACKING_TEST_MODEL, width)
                .await
                .unwrap(),
        );
    }
    run_lane_check(&fixture.state, PACKING_TEST_LANE)
        .await
        .unwrap();
    packing_attempt_settled(&fixture.state).await;
    assert!(
        peer.lock().unwrap().requests.is_empty(),
        "full leased budget must skip even qualification references"
    );
    assert!(
        !fixture
            .state
            .runtime
            .activity_telemetry
            .packed_preparations
            .lock()
            .unwrap()[PACKING_TEST_LANE]
            .state
            .lock()
            .unwrap()
            .finished
    );
    drop(held);
    // Releasing budget alone does not compile on behalf of a request. Its
    // completed standalone exchange supplies the next idle transition.
    assert!(peer.lock().unwrap().requests.is_empty());
    packing_call(&fixture.state, vec![vec![1]], None)
        .await
        .unwrap();
    packing_attempt_settled(&fixture.state).await;
    assert!(
        fixture
            .state
            .runtime
            .activity_telemetry
            .packed_preparations
            .lock()
            .unwrap()[PACKING_TEST_LANE]
            .state
            .lock()
            .unwrap()
            .finished
    );
    assert_eq!(
        packing_call(&fixture.state, vec![vec![41; 127], vec![42; 129]], None)
            .await
            .unwrap(),
        vec![vec![41.0], vec![42.0]]
    );
    assert!(peer
        .lock()
        .unwrap()
        .requests
        .iter()
        .any(|request| matches!(request, synapse_core::WorkerRequest::EmbedPacked { .. })));
    other.retire().await.unwrap();
    finish_ane_lane_fixture(fixture).await;
}

#[tokio::test]
#[cfg(unix)]
async fn tight_packing_waits_for_cancelled_request_drain_before_preparation() {
    use synapse_core::WorkerRequest;
    let (fixture, peer) = packing_lane_fixture(packing_config(), true).await;
    let (started, release) = ane_gate();
    peer.lock().unwrap().inference_gate = Some((started.clone(), release.clone()));
    let request = tokio::spawn({
        let state = fixture.state.clone();
        async move { packing_call(&state, vec![vec![1]], None).await }
    });
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    run_lane_check(&fixture.state, PACKING_TEST_LANE)
        .await
        .unwrap();
    request.abort();
    assert!(request.await.unwrap_err().is_cancelled());
    assert_eq!(
        fixture
            .state
            .runtime
            .activity_telemetry
            .by_model
            .lock()
            .unwrap()[PACKING_TEST_LANE],
        1
    );
    assert!(
        !fixture
            .state
            .runtime
            .activity_telemetry
            .packed_preparations
            .lock()
            .unwrap()[PACKING_TEST_LANE]
            .state
            .lock()
            .unwrap()
            .running
    );
    assert!(
        !peer.lock().unwrap().requests.iter().any(|request| matches!(
            request,
            WorkerRequest::AneAdmitPacked { .. } | WorkerRequest::EmbedPacked { .. }
        ))
    );
    release.notify_one();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let finished = fixture
                .state
                .runtime
                .activity_telemetry
                .packed_preparations
                .lock()
                .unwrap()[PACKING_TEST_LANE]
                .state
                .lock()
                .unwrap()
                .finished;
            if finished {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(!fixture
        .state
        .runtime
        .activity_telemetry
        .by_model
        .lock()
        .unwrap()
        .contains_key(PACKING_TEST_LANE));
    finish_ane_lane_fixture(fixture).await;
}

#[tokio::test]
#[cfg(unix)]
async fn tight_packing_unpinned_lane_stays_standalone_and_over_width_rows_fall_back() {
    use synapse_core::WorkerRequest;
    let (fixture, peer) = packing_lane_fixture(packing_config(), true).await;
    run_lane_check(&fixture.state, PACKING_TEST_LANE)
        .await
        .unwrap();
    packing_attempt_settled(&fixture.state).await;
    peer.lock().unwrap().requests.clear();
    assert_eq!(
        packing_call(
            &fixture.state,
            vec![vec![41; 127], vec![42; 129], vec![43; 257]],
            None
        )
        .await
        .unwrap(),
        vec![vec![41.0], vec![42.0], vec![43.0]]
    );
    assert!(peer.lock().unwrap().requests.iter().any(|request| matches!(request, WorkerRequest::EmbedPacked { items, .. } if items.len() == 2)), "qualified rows were not dispatched as packed after preparation");
    assert!(peer.lock().unwrap().requests.iter().any(|request| matches!(request, WorkerRequest::EmbedBatch { items, .. } if items.len() == 1 && items[0].n_tokens == 257)));
    assert!(fixture.engine.serving.prepare_packed().await.unwrap());
    fixture
        .state
        .runtime
        .activity_telemetry
        .packed_preparations
        .lock()
        .unwrap()
        .remove(PACKING_TEST_LANE);
    {
        let mut slots = fixture.state.runtime.catalog.lock().unwrap();
        Arc::get_mut(
            slots
                .get_mut(PACKING_TEST_LANE)
                .unwrap()
                .loaded
                .as_mut()
                .unwrap(),
        )
        .unwrap()
        .fingerprint = Fingerprint("unqualified-profile".into());
    }
    peer.lock().unwrap().requests.clear();
    let model = model_slot_snapshot(&fixture.state.runtime, PACKING_TEST_LANE)
        .unwrap()
        .loaded
        .unwrap();
    start_packed_preparation(&fixture.state.runtime, &model);
    assert!(fixture
        .state
        .runtime
        .activity_telemetry
        .packed_preparations
        .lock()
        .unwrap()
        .is_empty());
    drop(model);
    assert_eq!(
        packing_call(&fixture.state, vec![vec![41; 127], vec![42; 129]], None)
            .await
            .unwrap(),
        vec![vec![41.0], vec![42.0]]
    );
    assert!(peer
        .lock()
        .unwrap()
        .requests
        .iter()
        .all(|request| !matches!(
            request,
            WorkerRequest::AneAdmitPacked { .. } | WorkerRequest::EmbedPacked { .. }
        )));
    finish_ane_lane_fixture(fixture).await;
}

/// After a restart the lane's self-check is usually already persisted as
/// passed, so requests take the passed-check fast path and the lane check
/// (which starts the prewarm after a fresh pass) never runs. The load must
/// then start the prewarm itself, or the short shapes are only ever
/// loaded by the requests that need them.
#[tokio::test]
#[cfg(unix)]
async fn lane_loaded_with_a_persisted_passing_check_starts_the_prewarm() {
    use synapse_core::WorkerRequest;
    let (fixture, peer) = packing_lane_fixture(ModuleConfig::default(), true).await;
    let model = ensure_profile_preload_ready(fixture.state.clone(), PACKING_TEST_LANE, None)
        .await
        .unwrap();
    assert_eq!(
        fixture
            .state
            .runtime
            .lane_check_tasks
            .load(std::sync::atomic::Ordering::SeqCst),
        0,
        "with a persisted passing check, readiness must not start a lane check"
    );
    start_work_for_already_checked_lane(&fixture.state, &model);
    let admitted = || {
        peer.lock()
            .unwrap()
            .requests
            .iter()
            .filter_map(|request| match request {
                WorkerRequest::AneAdmitShape { shape, .. } => Some(*shape),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let prewarmed = tokio::time::timeout(Duration::from_secs(5), async {
        while admitted().len() < 3 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(
        prewarmed.is_ok(),
        "the prewarm must load its shapes on a lane loaded already checked, saw {:?}",
        admitted()
    );
    assert_eq!(admitted(), vec![128, 256, 512]);
    drop(model);
    finish_ane_lane_fixture(fixture).await;
}

/// Whether a self-check (or unload) holds or is queued for the lane's
/// serving gate: once a writer is queued, new readers cannot enter.
#[cfg(unix)]
fn ane_lane_writer_waiting(state: &ModuleState) -> bool {
    lane_serving_gate(&state.runtime, ANE_TEST_LANE)
        .try_read()
        .is_err()
}

#[tokio::test]
#[cfg(unix)]
async fn resident_shape_request_is_not_refused_as_model_loading_while_another_shape_compiles() {
    let fixture = ane_lane_fixture("ane-compile-resident", true).await;
    let state = fixture.state.clone();
    embed_on_ane_lane(&state, 1, None).await.unwrap();
    let (started, release) = ane_gate();
    fixture
        .control
        .hold_next_admission(started.clone(), release.clone());
    let compile = tokio::spawn({
        let state = state.clone();
        async move { embed_on_ane_lane(&state, 600, None).await }
    });
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    let resolved = resolve_and_certify_ane_lane(&state).await;
    let short = tokio::spawn({
        let state = state.clone();
        async move {
            let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
            embed_on_ane_lane(&state, 1, Some(deadline)).await
        }
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let answered_during_compile = short.is_finished();
    release.notify_one();
    let short = short.await.unwrap();
    let compiled = compile.await.unwrap();
    let restarts = fixture.engine.serving.supervisor.stats().restarts;
    let compiles = fixture.control.compiles(1024);
    finish_ane_lane_fixture(fixture).await;
    assert!(
        resolved.is_ok(),
        "a loaded lane must resolve while a shape compiles: {resolved:?}"
    );
    assert!(
        !answered_during_compile,
        "the worker is serial: the short request runs after the compile"
    );
    assert!(short.is_ok(), "{short:?}");
    assert!(compiled.is_ok(), "{compiled:?}");
    assert_eq!(restarts, 0);
    assert_eq!(compiles, 1);
}

#[tokio::test]
#[cfg(unix)]
async fn concurrent_requests_for_one_uncompiled_shape_compile_once_and_waiters_keep_their_deadline()
{
    let fixture = ane_lane_fixture("ane-single-flight", true).await;
    let state = fixture.state.clone();
    let (started, release) = ane_gate();
    fixture
        .control
        .hold_next_admission(started.clone(), release.clone());
    let first = tokio::spawn({
        let state = state.clone();
        async move { embed_on_ane_lane(&state, 600, None).await }
    });
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    let waiter = tokio::spawn({
        let state = state.clone();
        async move {
            let deadline = tokio::time::Instant::now() + Duration::from_millis(300);
            embed_on_ane_lane(&state, 600, Some(deadline)).await
        }
    });
    let waited = tokio::time::timeout(Duration::from_secs(2), waiter).await;
    release.notify_one();
    let first = first.await.unwrap();
    let later = embed_on_ane_lane(
        &state,
        600,
        Some(tokio::time::Instant::now() + Duration::from_secs(5)),
    )
    .await;
    let compiles = fixture.control.compiles(1024);
    finish_ane_lane_fixture(fixture).await;
    let error = match waited {
        Ok(Ok(Err(error))) => error,
        other => panic!("the waiter must answer at its own deadline: {other:?}"),
    };
    assert_eq!(error.code, "shape_compiling", "{error:?}");
    assert_eq!(error.class, ErrorClass::Transient);
    assert_eq!(error.retry_after_ms, Some(1000));
    assert!(error.safe_to_retry_same_request);
    crate::cause_baseline_tests::assert_error_sample(
        "search-shape-compiling",
        "embed.query",
        &error,
    );
    let mut detail = error.details.unwrap();
    crate::cause_baseline_tests::assert_causes(&detail, &["model_getting_ready"]);
    assert!(detail["causes"][0].get("values").is_none());
    crate::cause_baseline_tests::strip_causes(&mut detail);
    assert_eq!(detail, json!({"lane_id": ANE_TEST_LANE, "shape": 1024}));
    assert!(first.is_ok(), "{first:?}");
    assert!(later.is_ok(), "{later:?}");
    assert_eq!(
        compiles, 1,
        "one compile serves every request for the shape"
    );
}

#[tokio::test]
#[cfg(unix)]
async fn cancelled_compile_neither_restarts_the_worker_nor_leaks_budget() {
    let fixture = ane_lane_fixture("ane-cancel-compile", true).await;
    let state = fixture.state.clone();
    embed_on_ane_lane(&state, 1, None).await.unwrap();
    let (started, release) = ane_gate();
    fixture
        .control
        .hold_next_admission(started.clone(), release.clone());
    let compile = tokio::spawn({
        let state = state.clone();
        async move { embed_on_ane_lane(&state, 600, None).await }
    });
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    compile.abort();
    assert!(compile.await.unwrap_err().is_cancelled());
    let resolved = resolve_and_certify_ane_lane(&state).await;
    let short = tokio::spawn({
        let state = state.clone();
        async move {
            let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
            embed_on_ane_lane(&state, 1, Some(deadline)).await
        }
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    release.notify_one();
    let short = short.await.unwrap();
    let supervisor = fixture.engine.serving.supervisor.clone();
    // The abandoned compile finishes in its detached task; wait for it to
    // release everything it held.
    let gate = lane_serving_gate(&state.runtime, ANE_TEST_LANE);
    let drained = tokio::time::timeout(Duration::from_secs(5), async {
        while supervisor.reservation_snapshot().1 != 0 || gate.try_write().is_err() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let reservation = supervisor.reservation_snapshot();
    let resident = supervisor.resident_shapes();
    let restarts = supervisor.stats().restarts;
    let compiles = fixture.control.compiles(1024);
    finish_ane_lane_fixture(fixture).await;
    assert!(
        resolved.is_ok(),
        "a loaded lane must resolve while a cancelled compile drains: {resolved:?}"
    );
    assert!(short.is_ok(), "{short:?}");
    assert!(drained.is_ok(), "the cancelled compile never drained");
    assert_eq!(restarts, 0);
    assert_eq!(compiles, 1);
    assert_eq!(
        resident.values().flatten().copied().collect::<Vec<_>>(),
        vec![128, 1024]
    );
    // The budget holds exactly the two resident shapes (22 layer programs
    // each for this model) and no request still holds a lease on either.
    assert_eq!(reservation, (44, 0));
}

#[tokio::test]
#[cfg(unix)]
async fn unload_and_self_check_never_overlap_an_in_flight_inference() {
    let fixture = ane_lane_fixture("ane-unload-in-flight", false).await;
    let state = fixture.state.clone();
    embed_on_ane_lane(&state, 1, None).await.unwrap();
    let (started, release) = ane_gate();
    fixture
        .control
        .hold_next_inference(started.clone(), release.clone());
    let in_flight = tokio::spawn({
        let state = state.clone();
        async move { embed_on_ane_lane(&state, 1, None).await }
    });
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    // Cancel the caller: only the detached task still holds the inference.
    in_flight.abort();
    assert!(in_flight.await.unwrap_err().is_cancelled());
    let refused = response_result(
        model_unload(state.clone(), json!({"model_id": ANE_TEST_LANE})).await,
        "model.unload",
    );
    if refused["error"]["code"] != "model_in_use" {
        release.notify_one();
        finish_ane_lane_fixture(fixture).await;
        panic!("unload must refuse while an inference reply drains: {refused}");
    }
    let check = tokio::spawn({
        let state = state.clone();
        async move {
            ensure_profile_preload_ready(state, ANE_TEST_LANE, None)
                .await
                .map(drop)
        }
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        while !ane_lane_writer_waiting(&state) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the self-check never queued for the lane");
    // The self-check is waiting for the in-flight reply; a request that
    // passed certification earlier must wait behind it, not reach the
    // worker alongside the check.
    let exchanges_before = fixture.engine.serving.channel.request_count();
    let behind_check = tokio::time::timeout(
        Duration::from_secs(2),
        embed_on_ane_lane(
            &state,
            1,
            Some(tokio::time::Instant::now() + Duration::from_millis(300)),
        ),
    )
    .await;
    let exchanges_during_check = fixture.engine.serving.channel.request_count() - exchanges_before;
    release.notify_one();
    let checked = tokio::time::timeout(Duration::from_secs(10), check).await;
    let unloaded = response_result(
        model_unload(state.clone(), json!({"model_id": ANE_TEST_LANE})).await,
        "model.unload",
    );
    finish_ane_lane_fixture(fixture).await;
    match behind_check {
        Ok(Err(error)) => assert_eq!(error.code, "deadline_exceeded", "{error:?}"),
        other => panic!("a request during the self-check must wait at its deadline: {other:?}"),
    }
    assert_eq!(
        exchanges_during_check, 0,
        "a request reached the worker while the self-check held the lane"
    );
    assert!(
        matches!(checked, Ok(Ok(_))),
        "the self-check never ran: {checked:?}"
    );
    assert!(unloaded.get("error").is_none(), "{unloaded}");
}

/// The request that finds the self-check pending starts it, but the check
/// is lane lifecycle work: it keeps running after that request's deadline
/// and lets later requests serve once it has passed.
#[tokio::test]
#[cfg(unix)]
async fn a_request_that_starts_a_self_check_answers_model_loading_at_its_deadline() {
    let fixture = ane_lane_fixture("ane-check-starter", false).await;
    *fixture
        .state
        .runtime
        .profile_check_passes_for_test
        .lock()
        .unwrap() = true;
    let state = fixture.state.clone();
    // The self-check's first reference input pads to the 128-token shape,
    // which the mock worker must compile first; hold that compile open.
    let (started, release) = ane_gate();
    fixture
        .control
        .hold_next_admission(started.clone(), release.clone());
    let model = ane_lane_model(&state);
    // Drive only the caller's deadline with virtual time. Single polls keep
    // the clock from auto-advancing while the external mock worker waits.
    let (first, check_running) = {
        tokio::time::pause();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
        let certify = ensure_profile_request_certified(state.clone(), &model, Some(deadline));
        tokio::pin!(certify);
        let subscribed = std::future::poll_fn(|cx| {
            std::task::Poll::Ready(std::future::Future::poll(certify.as_mut(), cx))
        })
        .await;
        assert!(subscribed.is_pending(), "{subscribed:?}");
        tokio::time::advance(Duration::from_millis(99)).await;
        let before_deadline = std::future::poll_fn(|cx| {
            std::task::Poll::Ready(std::future::Future::poll(certify.as_mut(), cx))
        })
        .await;
        assert!(before_deadline.is_pending(), "{before_deadline:?}");
        // Tokio rounds timer deadlines up to its millisecond tick; cross
        // that tick without spending any wall-clock scheduling budget.
        tokio::time::advance(Duration::from_millis(2)).await;
        let first = std::future::poll_fn(|cx| {
            std::task::Poll::Ready(std::future::Future::poll(certify.as_mut(), cx))
        })
        .await;
        let check_running = state
            .runtime
            .lane_checks
            .lock()
            .unwrap()
            .get(ANE_TEST_LANE)
            .is_some_and(|outcome| outcome.borrow().is_none());
        tokio::time::resume();
        (first, check_running)
    };
    release.notify_one();
    until_lane_check_settles(&state).await;
    // A completed check must have crossed admission, even if the worker
    // reached it after the caller expired and the release permit was sent.
    let compile_reached = tokio::time::timeout(Duration::from_secs(2), started.notified()).await;
    let later = tokio::time::Instant::now() + Duration::from_secs(5);
    let second = ensure_profile_request_certified(state.clone(), &model, Some(later)).await;
    let served = embed_on_ane_lane(&state, 1, Some(later)).await;
    drop(model);
    finish_ane_lane_fixture(fixture).await;
    match first {
        std::task::Poll::Ready(Err(error)) => {
            assert_eq!(error.code, "model_loading", "{error:?}")
        }
        other => panic!("the starting request must answer at its deadline: {other:?}"),
    }
    assert!(
        compile_reached.is_ok(),
        "the check never ran its reference case"
    );
    assert!(check_running, "the check stopped with its starting request");
    assert!(second.is_ok(), "{second:?}");
    assert!(served.is_ok(), "{served:?}");
}

#[cfg(unix)]
async fn until_lane_check_settles(state: &ModuleState) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !state.runtime.lane_checks.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the lane's self-check never finished");
}

/// Many short requests arrive while a self-check runs. They share the one
/// check instead of each queueing their own task on the lane lock, so once
/// the check passes nothing is left to run: the next request serves at
/// once and unload is not refused.
#[tokio::test]
#[cfg(unix)]
async fn concurrent_requests_during_a_self_check_share_it_and_leave_no_backlog() {
    let fixture = ane_lane_fixture("ane-check-single-flight", false).await;
    *fixture
        .state
        .runtime
        .profile_check_passes_for_test
        .lock()
        .unwrap() = true;
    let state = fixture.state.clone();
    let (started, release) = ane_gate();
    fixture
        .control
        .hold_next_admission(started.clone(), release.clone());
    let requests = (0..10)
        .map(|_| {
            let state = state.clone();
            let model = ane_lane_model(&state);
            tokio::spawn(async move {
                let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
                ensure_profile_request_certified(state, &model, Some(deadline)).await
            })
        })
        .collect::<Vec<_>>();
    let mut answers = Vec::new();
    for request in requests {
        answers.push(request.await.unwrap());
    }
    let compile_reached = tokio::time::timeout(Duration::from_secs(2), started.notified()).await;
    let tasks_during_check = state
        .runtime
        .lane_check_tasks
        .load(std::sync::atomic::Ordering::SeqCst);
    release.notify_one();
    until_lane_check_settles(&state).await;
    // Cached certification must finish in its first poll, not join or start
    // lane work. A wall-clock bound would measure runner scheduling instead.
    let next = {
        let model = ane_lane_model(&state);
        tokio::time::pause();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        let certify = ensure_profile_request_certified(state.clone(), &model, Some(deadline));
        tokio::pin!(certify);
        let next = std::future::poll_fn(|cx| {
            std::task::Poll::Ready(std::future::Future::poll(certify.as_mut(), cx))
        })
        .await;
        tokio::time::resume();
        next
    };
    let no_check_queued = state.runtime.lane_checks.lock().unwrap().is_empty();
    let served = embed_on_ane_lane(
        &state,
        1,
        Some(tokio::time::Instant::now() + Duration::from_secs(2)),
    )
    .await;
    let tasks_after = state
        .runtime
        .lane_check_tasks
        .load(std::sync::atomic::Ordering::SeqCst);
    let unloaded = response_result(
        model_unload(state.clone(), json!({"model_id": ANE_TEST_LANE})).await,
        "model.unload",
    );
    finish_ane_lane_fixture(fixture).await;
    for answer in &answers {
        match answer {
            Err(error) => assert_eq!(error.code, "model_loading", "{error:?}"),
            Ok(()) => panic!("a request certified while the check was held"),
        }
    }
    assert!(compile_reached.is_ok(), "the check never ran");
    assert_eq!(tasks_during_check, 1, "one check task per lane");
    assert!(matches!(next, std::task::Poll::Ready(Ok(()))), "{next:?}");
    assert!(no_check_queued, "cached certification queued lane work");
    assert!(served.is_ok(), "{served:?}");
    assert_eq!(tasks_after, 1, "a passed check is served without a task");
    assert!(unloaded.get("error").is_none(), "{unloaded}");
}

/// The joined check finishes after the caller's deadline while the caller
/// is not running; when it resumes, both the outcome and its timer are
/// ready. The request is still expired.
#[tokio::test]
#[cfg(unix)]
async fn a_self_check_finishing_after_the_deadline_still_answers_model_loading() {
    let fixture = ane_lane_fixture("ane-check-late-join", false).await;
    *fixture
        .state
        .runtime
        .profile_check_passes_for_test
        .lock()
        .unwrap() = true;
    let state = fixture.state.clone();
    let (started, release) = ane_gate();
    fixture
        .control
        .hold_next_admission(started.clone(), release.clone());
    // Freeze the caller's clock so subscribing cannot consume its budget.
    // A zero-duration timeout can poll again after rescheduling; poll exactly
    // once to start the check and subscribe without waiting for its result.
    tokio::time::pause();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
    let certify = ensure_profile_preload_ready(state.clone(), ANE_TEST_LANE, Some(deadline));
    tokio::pin!(certify);
    let first_poll = std::future::poll_fn(|cx| {
        std::task::Poll::Ready(std::future::Future::poll(certify.as_mut(), cx))
    })
    .await;
    assert!(
        first_poll.is_pending(),
        "the check must still be pending: {:?}",
        first_poll.map(|answer| answer.map(drop))
    );
    tokio::time::resume();
    let mut outcome = state
        .runtime
        .lane_checks
        .lock()
        .unwrap()
        .get(ANE_TEST_LANE)
        .cloned()
        .expect("a check is in flight");
    tokio::time::sleep_until(deadline + Duration::from_millis(20)).await;
    release.notify_one();
    let published =
        tokio::time::timeout(Duration::from_secs(10), outcome.wait_for(Option::is_some))
            .await
            .map(|outcome| outcome.map(|outcome| outcome.clone().unwrap().is_ok()));
    // The release permit can precede admission on a busy runner. Once the
    // check has published, admission must have consumed it and signalled.
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    let answered = certify.await.map(drop);
    finish_ane_lane_fixture(fixture).await;
    assert!(
        matches!(published, Ok(Ok(true))),
        "the check must pass: {published:?}"
    );
    match answered {
        Err(error) => assert_eq!(error.code, "model_loading", "{error:?}"),
        Ok(()) => panic!("a check finished after the deadline answered success"),
    }
}

/// A profile model that is not a catalog lane, requested without a
/// deadline, still waits on its self-check only until the request's
/// default inline deadline.
#[cfg(unix)]
#[tokio::test(start_paused = true)]
async fn a_non_catalog_profile_request_waits_on_certification_only_until_its_deadline() {
    let (dir, descriptor) = test_storage_descriptor("profile-certify-deadline");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("profile-certify-deadline-os");
    store.activate_profile(&profile, 1, 1000).unwrap();
    let mut config = ModuleConfig::default();
    config.inline.deadline_ms = 300;
    let state = test_module_state_with_config(store, profile, config);
    let mut spec = catalog_fixture_config("gte-modernbert-base.owned-vulkan");
    spec.model_id = "profile-certify-deadline".into();
    let model = catalog_test_model(&dir, &spec);
    state.runtime.catalog.lock().unwrap().insert(
        spec.model_id.clone(),
        ModelSlot {
            spec,
            loaded: Some(model),
            state: ModelRuntimeState::Ready,
            notify: Arc::new(Notify::new()),
            last_cold_load_ms: None,
        },
    );
    // Stands in for a self-check holding the model's lifecycle lock.
    let lifecycle = catalog_lane_lock(&state.runtime, "profile-certify-deadline")
        .lock_owned()
        .await;
    let began = tokio::time::Instant::now();
    let outcome = tokio::time::timeout(
        Duration::from_secs(3),
        embed_query(
            state.clone(),
            json!({"model": "profile-certify-deadline", "text": "a"}),
        ),
    )
    .await;
    let elapsed = began.elapsed();
    drop(lifecycle);
    drop(state);
    let _ = fs::remove_dir_all(dir);
    let result = response_result(
        outcome.expect("certification ignored the deadline"),
        "embed.query",
    );
    assert_eq!(result["error"]["code"], "model_loading", "{result}");
    assert!(elapsed < Duration::from_secs(1), "{elapsed:?}");
}

/// A catalog batch job's loading task queues for the lane's lifecycle lock.
/// If the job's budget runs out first, the task leaves the queue instead
/// of loading the lane later, possibly after an operator unloaded it.
#[tokio::test]
#[cfg(unix)]
async fn a_catalog_job_whose_budget_expired_leaves_the_lane_lock_queue() {
    let fixture = ane_lane_fixture("ane-job-budget", true).await;
    let state = fixture.state.clone();
    let (entry, backend) = resolved_catalog_lane(&state.runtime, ANE_TEST_LANE)
        .map(|(entry, backend)| (entry.clone(), backend.clone()))
        .unwrap();
    // The operator unloaded the lane; a load or self-check holds the lock.
    set_model_slot_state(&state.runtime, ANE_TEST_LANE, ModelRuntimeState::Unloaded);
    let lifecycle = catalog_lane_lock(&state.runtime, ANE_TEST_LANE)
        .lock_owned()
        .await;
    let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
    let job = tokio::spawn({
        let state = state.clone();
        async move {
            ensure_catalog_lane_ready(state, entry, backend, Some(deadline))
                .await
                .map(drop)
        }
    });
    let answered = tokio::time::timeout(Duration::from_secs(2), job).await;
    drop(lifecycle);
    let lock_free = catalog_lane_lock(&state.runtime, ANE_TEST_LANE)
        .try_lock()
        .is_ok();
    finish_ane_lane_fixture(fixture).await;
    match answered {
        Ok(Ok(Err(error))) => assert_eq!(error.code, "deadline_exceeded", "{error:?}"),
        other => panic!("the expired job must leave the queue: {other:?}"),
    }
    assert!(lock_free, "nothing may stay queued on the lane lock");
}

#[cfg(unix)]
pub(crate) fn ane_lane_entry(
    state: &ModuleState,
) -> (catalog::CatalogEntry, catalog::CatalogBackend) {
    resolved_catalog_lane(&state.runtime, ANE_TEST_LANE)
        .map(|(entry, backend)| (entry.clone(), backend.clone()))
        .expect("test lane is a catalog lane")
}

/// An expired catalog job must not load the lane, whether the lane lock is
/// granted to it in the same poll as its expired timer or is simply free.
#[tokio::test(start_paused = true)]
#[cfg(unix)]
async fn an_expired_catalog_job_never_loads_the_lane_once_it_holds_the_lock() {
    let fixture = ane_lane_fixture("ane-job-late-grant", true).await;
    let state = fixture.state.clone();
    let (entry, backend) = ane_lane_entry(&state);
    // The operator unloaded the lane and still holds its lifecycle lock.
    set_model_slot_state(&state.runtime, ANE_TEST_LANE, ModelRuntimeState::Unloaded);
    let unload = catalog_lane_lock(&state.runtime, ANE_TEST_LANE)
        .lock_owned()
        .await;
    let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
    let job = ensure_catalog_lane_ready(
        state.clone(),
        entry.clone(),
        backend.clone(),
        Some(deadline),
    );
    tokio::pin!(job);
    // One poll queues the job for the lane lock.
    assert!(tokio::time::timeout(Duration::ZERO, &mut job)
        .await
        .is_err());
    tokio::time::sleep_until(deadline + Duration::from_millis(20)).await;
    // Released after the deadline: the lock goes to the queued job.
    drop(unload);
    let granted = job.await.map(drop);
    let after_grant = model_slot_snapshot(&state.runtime, ANE_TEST_LANE).unwrap();
    // A job already out of budget that finds the lock free.
    let expired_at = tokio::time::Instant::now();
    tokio::time::sleep(Duration::from_millis(5)).await;
    let free = ensure_catalog_lane_ready(state.clone(), entry, backend, Some(expired_at))
        .await
        .map(drop);
    let after_free = model_slot_snapshot(&state.runtime, ANE_TEST_LANE).unwrap();
    let lock_free = catalog_lane_lock(&state.runtime, ANE_TEST_LANE)
        .try_lock()
        .is_ok();
    finish_ane_lane_fixture(fixture).await;
    for (case, answer) in [("late grant", &granted), ("free lock", &free)] {
        match answer {
            Err(error) => assert_eq!(error.code, "deadline_exceeded", "{case}: {error:?}"),
            Ok(()) => panic!("{case}: an expired job readied the lane"),
        }
    }
    for (case, slot) in [("late grant", &after_grant), ("free lock", &after_free)] {
        assert!(
            matches!(slot.state, ModelRuntimeState::Unloaded) && slot.loaded.is_none(),
            "{case}: an expired job touched the unloaded lane: {:?}",
            slot.state
        );
    }
    assert!(lock_free);
}

/// An admitted catalog job that is already out of budget is still failed
/// with deadline_exceeded.
#[tokio::test]
#[cfg(unix)]
async fn an_expired_catalog_job_is_failed() {
    let fixture = ane_lane_fixture("ane-job-finalize", true).await;
    let state = fixture.state.clone();
    let (entry, backend) = ane_lane_entry(&state);
    let params = json!({"request_key": "expired-catalog-job", "texts": ["a"]});
    // Admitted long enough ago that its one-millisecond budget has run out.
    let admission = state
        .store
        .admit_job(
            "expired-catalog-job",
            "sha256:expired-catalog-job",
            "embed.batch",
            state.module_generation,
            &params,
            now_ms() - 10_000,
            1,
            60_000,
        )
        .unwrap();
    let JobAdmission::Admitted(record) = admission else {
        panic!("the job was not admitted")
    };
    run_catalog_embed_job(
        state.clone(),
        record.clone(),
        entry,
        backend,
        CatalogEmbedBatch {
            items: Arc::new(vec![EmbedBatchItem {
                id: "0".into(),
                text: "a".into(),
            }]),
            sequences: None,
            constraints: EmbedConstraints::default(),
        },
        "sha256:expired-catalog-job".into(),
    )
    .await;
    let stored = state.store.get_job(&record.job_id).unwrap().unwrap();
    finish_ane_lane_fixture(fixture).await;
    assert!(stored.is_terminal_failed(), "{}", stored.state);
    assert_eq!(
        stored
            .error_json
            .as_ref()
            .map(|error| error["code"].clone()),
        Some(json!("deadline_exceeded"))
    );
}

/// A caller sees the check pending, then the check passes and leaves the
/// in-flight map before the caller joins. Joining must find the passed
/// check rather than start a second one.
#[tokio::test]
#[cfg(unix)]
async fn a_caller_that_joins_after_the_check_passed_does_not_start_another() {
    let fixture = ane_lane_fixture("ane-check-stale-fast-path", false).await;
    *fixture
        .state
        .runtime
        .profile_check_passes_for_test
        .lock()
        .unwrap() = true;
    let state = fixture.state.clone();
    let model = ane_lane_model(&state);
    // On this current-thread runtime, one poll registers the in-flight
    // check before its spawned task can run. The second caller can then
    // find no cached passed result and suspend before joining the check,
    // without waiting for a notification from the external worker.
    let first = ensure_profile_request_certified(state.clone(), &model, None);
    tokio::pin!(first);
    let first_poll = std::future::poll_fn(|cx| {
        std::task::Poll::Ready(std::future::Future::poll(first.as_mut(), cx))
    })
    .await;
    assert!(first_poll.is_pending(), "{first_poll:?}");
    let (missed, join) = ane_gate();
    *state.runtime.fast_path_gate.lock().unwrap() = Some((missed.clone(), join.clone()));
    let second = ensure_profile_request_certified(state.clone(), &model, None);
    tokio::pin!(second);
    let second_poll = std::future::poll_fn(|cx| {
        std::task::Poll::Ready(std::future::Future::poll(second.as_mut(), cx))
    })
    .await;
    assert!(second_poll.is_pending(), "{second_poll:?}");
    let missed = missed.notified();
    tokio::pin!(missed);
    let missed_poll = std::future::poll_fn(|cx| {
        std::task::Poll::Ready(std::future::Future::poll(missed.as_mut(), cx))
    })
    .await;
    assert!(
        missed_poll.is_ready(),
        "the second caller did not miss the fast path"
    );
    // Only now drive the worker. The second future stays suspended until
    // the passed check has left the in-flight map.
    let first = tokio::time::timeout(Duration::from_secs(10), first).await;
    until_lane_check_settles(&state).await;
    join.notify_one();
    let second = std::future::poll_fn(|cx| {
        std::task::Poll::Ready(std::future::Future::poll(second.as_mut(), cx))
    })
    .await;
    let tasks = state
        .runtime
        .lane_check_tasks
        .load(std::sync::atomic::Ordering::SeqCst);
    finish_ane_lane_fixture(fixture).await;
    assert!(matches!(first, Ok(Ok(()))), "{first:?}");
    assert!(
        matches!(second, std::task::Poll::Ready(Ok(()))),
        "{second:?}"
    );
    assert_eq!(tasks, 1, "a passed check was started again");
}

/// After a lane's self-check has passed, serving many-row batches runs the
/// check no more, sends the worker nothing but the batches' own inference,
/// and keeps the one engine and worker process the lane was loaded with.
#[tokio::test]
#[cfg(unix)]
async fn serving_many_row_batches_after_the_check_passed_runs_no_check_and_one_worker() {
    let fixture = ane_lane_fixture("ane-batches-after-check", false).await;
    *fixture
        .state
        .runtime
        .profile_check_passes_for_test
        .lock()
        .unwrap() = true;
    let state = fixture.state.clone();
    let loaded = ane_lane_model(&state);
    let later = || Some(tokio::time::Instant::now() + Duration::from_secs(10));
    // The first request runs the pending check.
    ensure_profile_request_certified(state.clone(), &loaded, later())
        .await
        .unwrap();
    until_lane_check_settles(&state).await;
    let passed_recorded = profile_check_passed(&state, ANE_TEST_LANE)
        .unwrap()
        .is_some_and(|model| Arc::ptr_eq(&model, &loaded));
    let checks_after_pass = state
        .runtime
        .lane_check_tasks
        .load(std::sync::atomic::Ordering::SeqCst);
    let inferences_after_pass = fixture.control.inferences();
    const BATCHES: u64 = 4;
    for batch in 0..BATCHES {
        ensure_profile_request_certified(state.clone(), &loaded, later())
            .await
            .unwrap();
        let items = (0..64).map(|row| vec![1; 8 + row % 24]).collect::<Vec<_>>();
        let vectors = execute_embedding(
            &state.runtime,
            &loaded,
            TokenBatch { items },
            QueueClass::Bulk,
            later(),
            None,
        )
        .await
        .unwrap_or_else(|error| panic!("batch {batch}: {error:?}"));
        assert_eq!(vectors.len(), 64);
    }
    let checks_after_batches = state
        .runtime
        .lane_check_tasks
        .load(std::sync::atomic::Ordering::SeqCst);
    let inferences_for_batches = fixture.control.inferences() - inferences_after_pass;
    let worker_starts = fixture.control.worker_starts();
    let restarts = fixture.engine.serving.supervisor.stats().restarts;
    let still_same_engine = model_slot_snapshot(&state.runtime, ANE_TEST_LANE)
        .and_then(|slot| slot.loaded)
        .is_some_and(|model| Arc::ptr_eq(&model, &loaded));
    drop(loaded);
    finish_ane_lane_fixture(fixture).await;
    assert!(
        passed_recorded,
        "the passed check was not recorded for the lane"
    );
    assert_eq!(checks_after_pass, 1);
    assert_eq!(
        checks_after_batches, 1,
        "the self-check ran again after passing"
    );
    // Every row pads to the same 128-token shape, so each batch is exactly
    // one engine inference and no extra (self-check) inference ran.
    assert_eq!(inferences_for_batches, BATCHES);
    assert_eq!(worker_starts, 1, "a second worker process was started");
    assert_eq!(restarts, 0);
    assert!(still_same_engine, "the lane was loaded again");
}

#[tokio::test(start_paused = true)]
#[cfg(unix)]
async fn profile_certification_waits_for_a_lane_self_check_only_until_its_deadline() {
    // A pending check, so the request must wait for the lane.
    let fixture = ane_lane_fixture("ane-certify-deadline", false).await;
    let state = fixture.state.clone();
    // Holding the lane's lifecycle lock simulates a load or self-check in
    // progress.
    let lifecycle = catalog_lane_lock(&state.runtime, ANE_TEST_LANE)
        .lock_owned()
        .await;
    let started = tokio::time::Instant::now();
    let waited = tokio::time::timeout(
        Duration::from_secs(2),
        ensure_profile_preload_ready(
            state.clone(),
            ANE_TEST_LANE,
            Some(tokio::time::Instant::now() + Duration::from_millis(150)),
        ),
    )
    .await
    .map(|result| result.map(drop));
    let elapsed = started.elapsed();
    drop(lifecycle);
    finish_ane_lane_fixture(fixture).await;
    match waited {
        Ok(Err(error)) => assert_eq!(error.code, "model_loading", "{error:?}"),
        other => panic!("certification must answer at the request deadline: {other:?}"),
    }
    assert!(elapsed < Duration::from_secs(1), "{elapsed:?}");
}

#[tokio::test]
#[cfg(unix)]
async fn cancelled_direct_ane_keeps_module_permit_and_inflight_until_reply_drains() {
    for rerank in [false, true] {
        let (root, _) = test_storage_descriptor("ane-owned-guards");
        let spec = catalog_fixture_config("gte-modernbert-base.ane-direct-worker");
        let mut model = catalog_test_model(&root, &spec);
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let engine = tokio::task::spawn_blocking({
            let started = started.clone();
            let release = release.clone();
            move || worker_host::ane_residency::module_mock_engine(started, release)
        })
        .await
        .unwrap();
        Arc::get_mut(&mut model).unwrap().backend = EmbedBackend::DirectAne(engine.clone());
        let mut runtime = RuntimeState::from_catalog(ModuleConfig::default(), vec![]).unwrap();
        runtime.execution = Arc::new(Semaphore::new(1));
        let runtime = Arc::new(runtime);
        let task = tokio::spawn({
            let model = model.clone();
            let runtime = runtime.clone();
            async move {
                if rerank {
                    execute_rerank(
                        &runtime,
                        &model,
                        RerankRequest::default(),
                        Some(vec![vec![1]]),
                        QueueClass::Interactive,
                        None,
                        None,
                    )
                    .await
                    .map(|_| ())
                } else {
                    execute_embedding(
                        &runtime,
                        &model,
                        TokenBatch {
                            items: vec![vec![1]],
                        },
                        QueueClass::Interactive,
                        None,
                        None,
                    )
                    .await
                    .map(|_| ())
                }
            }
        });
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let available = runtime.execution.available_permits();
        let in_flight = runtime.execution_stats.lock().unwrap().in_flight;
        release.notify_one();
        tokio::time::timeout(Duration::from_secs(2), async {
            while runtime.execution.available_permits() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(
            available, 0,
            "cancelled caller must not release an executing ANE task's permit"
        );
        assert_eq!(in_flight, 1);
        assert_eq!(runtime.execution_stats.lock().unwrap().in_flight, 0);
        tokio::task::spawn_blocking(move || engine.unload())
            .await
            .unwrap()
            .unwrap();
        drop(model);
        fs::remove_dir_all(root).unwrap();
    }
}
