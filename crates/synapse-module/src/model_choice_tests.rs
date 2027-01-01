//! Which model answers a request, what a model from the settings refuses, and
//! how a failed load, an unload and a cold load behave.

use super::catalog_request_tests::installed_catalog_boundary_state;
use super::*;
use crate::catalog_lane_tests::install_record;
use crate::catalog_runtime_tests::isolated_catalog_state;
use crate::test_binaries::DyingWorker;

const GTE: &str = "gte-modernbert-base";
const QWEN: &str = "qwen3-embedding-0.6b";
const PRELOAD: &str = "stuck-model";

/// A module with one model from the settings, for `task`.
fn preload_state(label: &str, task: &str, profile: bool) -> (PathBuf, Arc<ModuleState>) {
    let (root, state) = isolated_catalog_state(label, true);
    let mut spec = stuck_model_spec();
    spec.task = task.into();
    if profile {
        spec.engine_identity
            .build_flags
            .insert("profile".into(), "test".into());
    }
    state.runtime.catalog.lock().unwrap().insert(
        PRELOAD.into(),
        ModelSlot {
            spec,
            loaded: None,
            state: ModelRuntimeState::Unloaded,
            notify: Arc::new(Notify::new()),
            last_cold_load_ms: None,
        },
    );
    (root, state)
}

fn load_tasks(state: &ModuleState) -> usize {
    state
        .runtime
        .model_load_tasks
        .load(std::sync::atomic::Ordering::SeqCst)
}

fn take_loaded(state: &ModuleState, lane: &str) {
    let mut slots = state.runtime.catalog.lock().unwrap();
    let slot = slots.get_mut(lane).unwrap();
    slot.loaded = None;
    slot.state = ModelRuntimeState::Unloaded;
}

/// The preferred default finishes its download while a request without a model
/// name is between its tokens and its engine. The tokens belong to the model
/// that was the default before, so that one has to answer.
#[test]
fn a_download_between_tokenizing_and_serving_does_not_switch_the_model() {
    let (root, state) = installed_catalog_boundary_state(GTE, "metal");
    let served = model_slot_snapshot(&state.runtime, "gte-modernbert-base-metal")
        .unwrap()
        .spec
        .fingerprint;
    let (tokenized, resolve) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    *state.runtime.tokenized_gate.lock().unwrap() = Some((tokenized.clone(), resolve.clone()));
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let reply = runtime.block_on(async {
        let request = tokio::spawn(embed_query(state.clone(), json!({"text": "a a"})));
        tokenized.notified().await;
        let preferred = state.runtime.release_catalog.entry(QWEN).unwrap();
        install_record(&state, preferred, "metal");
        let default =
            catalog_default::chosen_lane(&state, None, ModelTask::Embed, None, None).unwrap();
        assert_eq!(default.as_deref(), Some("qwen3-embedding-0.6b-metal"));
        resolve.notify_one();
        response_result(request.await.unwrap(), "embed.query")
    });
    assert_eq!(reply["fingerprint"], json!(served), "{reply}");
    drop(runtime);
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// A slow computer can need the whole deadline to read the tokenizer. If such a
/// request didn't start the load, a caller with that deadline would never get one.
#[tokio::test]
async fn a_request_whose_time_runs_out_before_the_load_still_starts_it() {
    let (root, state) = installed_catalog_boundary_state(GTE, "metal");
    let lane = "gte-modernbert-base-metal";
    take_loaded(&state, lane);
    let (tokenized, resolve) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    *state.runtime.tokenized_gate.lock().unwrap() = Some((tokenized.clone(), resolve.clone()));
    let request = tokio::spawn(embed_query(
        state.clone(),
        json!({"text": "a a", "deadline_ms": 1}),
    ));
    tokenized.notified().await;
    tokio::time::sleep(Duration::from_millis(5)).await;
    resolve.notify_one();
    let reply = response_result(request.await.unwrap(), "embed.query");
    assert_eq!(reply["error"]["code"], "deadline_exceeded", "{reply}");

    // The load fails, because this model has no files.
    let started = async {
        while matches!(
            model_slot_snapshot(&state.runtime, lane).unwrap().state,
            ModelRuntimeState::Unloaded
        ) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(20), started)
        .await
        .expect("the request left the model unloaded");
    drop(state);
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn a_preload_refuses_the_requests_of_another_task_before_it_loads() {
    let (root, state) = preload_state("preload-task", "generate", false);
    let query = json!({"model": PRELOAD, "text": "a"});
    let batch = json!({"model": PRELOAD, "texts": ["a"]});
    let pairs = json!({"model": PRELOAD, "query": "a", "candidates": ["a"]});
    let mut replies = vec![
        response_result(embed_query(state.clone(), query).await, "embed.query"),
        response_result(embed_batch(state.clone(), batch).await, "embed.batch"),
        response_result(rerank_score(state.clone(), pairs).await, "rerank.score"),
    ];
    state
        .runtime
        .catalog
        .lock()
        .unwrap()
        .get_mut(PRELOAD)
        .unwrap()
        .spec
        .task = "embed".into();
    let prompt = json!({"model": PRELOAD, "prompt": "a", "max_tokens": 1});
    replies.push(response_result(
        microllm_oneshot(state.clone(), prompt).await,
        "microllm.oneshot",
    ));
    for reply in replies {
        assert_eq!(reply["error"]["code"], "artifact_invalid", "{reply}");
        let message = reply["error"]["message"].as_str().unwrap();
        assert!(message.contains("is configured for task"), "{message}");
    }
    assert_eq!(load_tasks(&state), 0);
    drop(state);
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn a_preload_refuses_two_different_fingerprints() {
    let (root, state) = preload_state("preload-fingerprints", "embed", false);
    let query = |target: &str| {
        let params = json!({"model": PRELOAD, "text": "a",
            "required_fingerprint": "test-fingerprint", "target_fingerprint": target});
        embed_query(state.clone(), params)
    };
    let refused = response_result(query("another").await, "embed.query");
    assert_eq!(
        refused["error"]["code"], "substitution_rejected",
        "{refused}"
    );
    assert_eq!(load_tasks(&state), 0);
    let accepted = response_result(query("test-fingerprint").await, "embed.query");
    assert_eq!(accepted["error"]["code"], "model_loading", "{accepted}");
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// A load that failed with an error that may be retried is tried again by the
/// next request after the failure's wait. Until then a request learns how much of
/// the wait is left. A permanent failure stays.
#[tokio::test(start_paused = true)]
async fn a_transient_load_failure_is_tried_again_after_its_wait() {
    let (root, state) = preload_state("transient-load", "embed", true);
    let runtime = &state.runtime;
    let load = || async {
        resolve_serving_model(
            state.clone(),
            Some(PRELOAD),
            ModelTask::Embed,
            None,
            None,
            Some(5_000),
        )
        .await
        .err()
        .expect("every load of this test fails")
    };
    let busy = WireOperationError::from_stable(StableError::engine_crashed(Some(60_000)), "busy");
    *runtime.injected_load_failure.lock().unwrap() = Some(busy.clone());
    assert_eq!(load().await, busy);
    tokio::time::advance(Duration::from_micros(20_000_500)).await;
    let rest = WireOperationError {
        retry_after_ms: Some(40_000),
        ..busy.clone()
    };
    assert_eq!(load().await, rest);
    assert_eq!(load_tasks(&state), 1, "its wait is not over");

    let now = tokio::time::Instant::now();
    let until = runtime
        .failed_load_waits
        .lock()
        .unwrap()
        .insert(PRELOAD.into(), now)
        .expect("the failed load left its wait");
    assert!(until > now + Duration::from_secs(30));
    let broken = artifact_invalid_error("broken files");
    *runtime.injected_load_failure.lock().unwrap() = Some(broken.clone());
    assert_eq!(load().await, broken);
    assert_eq!(load_tasks(&state), 2);
    assert_eq!(load().await, broken);
    assert_eq!(load_tasks(&state), 2, "a permanent failure stays");
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// Gives the model a worker that dies in each load.
fn give_dying_worker(root: &Path, worker: &DyingWorker, spec: &mut StoredModelConfig) {
    let tokenizer = make_test_tokenizer(root, spec.max_tokens);
    spec.tokenizer_sanitized_digest = format!("sha256:{}", tokenizer.sanitized_sha256());
    spec.tokenizer_locator = ModelAssetLocator::LocalPath {
        path: root.join("tokenizer.json"),
    };
    spec.worker_bin = Some(worker.program.clone());
    spec.worker_runtime_dir = Some(worker.folder.clone());
}

/// The engine ends with each failed load, but the lane must still know that its
/// worker crashed twice in a row.
#[tokio::test]
async fn a_worker_that_dies_in_two_loads_in_a_row_gets_a_rest() {
    let (root, state) = preload_state("cold-crashes", "embed", false);
    let worker = DyingWorker::new("scc");
    {
        let mut slots = state.runtime.catalog.lock().unwrap();
        let spec = &mut slots.get_mut(PRELOAD).unwrap().spec;
        give_dying_worker(&root, &worker, spec);
    }
    let load = || async {
        state.runtime.failed_load_waits.lock().unwrap().clear();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
        ensure_model_loaded_until(state.clone(), PRELOAD, deadline, 60_000)
            .await
            .err()
            .expect("every load of this test fails")
    };
    for _ in 0..2 {
        let crashed = load().await;
        assert_eq!(crashed.code, "engine_crashed", "{crashed:?}");
        assert_eq!(crashed.details, None);
    }
    let resting = load().await;
    assert_eq!(resting.code, "engine_crashed");
    let mut detail = resting.details.clone().unwrap();
    crate::cause_baseline_tests::assert_causes(&detail, &["model_resting"]);
    crate::cause_baseline_tests::strip_causes(&mut detail);
    assert_eq!(detail, json!({"quarantined": true}));
    assert!(resting.retry_after_ms.unwrap() > 500_000, "{resting:?}");
    assert_eq!(worker.starts(), 2, "a resting lane starts no worker");

    let reply = model_unload(state.clone(), json!({"model_id": PRELOAD})).await;
    assert_eq!(response_result(reply, "model.unload")["state"], "unloaded");
    assert_eq!(load().await.details, None, "an unload ends the rest");
    assert_eq!(worker.starts(), 3);
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// A model that was removed and downloaded again starts afresh.
#[tokio::test]
async fn removing_a_model_ends_the_rest_of_its_worker() {
    let (root, state) = isolated_catalog_state("remove-resting", true);
    let lane = "gte-modernbert-base-metal";
    let worker = DyingWorker::new("scr");
    let mut spec = stuck_model_spec();
    spec.model_id = lane.into();
    give_dying_worker(&root, &worker, &mut spec);
    let install = || {
        install_record(
            &state,
            state.runtime.release_catalog.entry(GTE).unwrap(),
            "metal",
        );
        register_runtime_catalog_model(&state.runtime, spec.clone()).unwrap();
    };
    let load = || async {
        load_catalog_model_task(state.clone(), lane.into())
            .await
            .err()
            .expect("every load of this test fails")
    };
    install();
    for _ in 0..2 {
        assert_eq!(load().await.details, None);
    }
    let resting = load().await.details.expect("the third load is refused");
    assert_eq!(resting["quarantined"], true);
    assert_eq!(worker.starts(), 2);

    let reply = models_remove(state.clone(), json!({"catalog_id": GTE})).await;
    let removed = response_result(reply, "models.remove");
    assert!(removed.get("error").is_none(), "{removed}");
    install();
    assert_eq!(load().await.details, None);
    assert_eq!(worker.starts(), 3);
    drop(state);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn a_catalog_load_keeps_the_reason_of_a_full_gpu() {
    let (root, state) = installed_catalog_boundary_state(GTE, "metal");
    let lane = "gte-modernbert-base-metal";
    *state.runtime.injected_load_failure.lock().unwrap() = Some(
        worker_error::device_memory_exhausted("the GPU is full".into(), Some(250)),
    );
    let error = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(load_catalog_model_task(state.clone(), lane.into()))
        .err()
        .unwrap();
    assert_eq!(error.code, "engine_crashed");
    assert_eq!(
        error.details,
        Some(json!({"reason": "device_memory_exhausted"}))
    );
    // Requests that waited for this load read the failure from the slot.
    let slot = model_slot_snapshot(&state.runtime, lane).unwrap();
    assert!(matches!(slot.state, ModelRuntimeState::Failed(kept) if kept == error));
    drop(state);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn a_catalog_load_says_that_the_disk_is_full() {
    let (root, state) = installed_catalog_boundary_state(GTE, "metal");
    let full = storage_full_error(None, "free some space");
    *state.runtime.injected_load_failure.lock().unwrap() = Some(full.clone());
    let lane = "gte-modernbert-base-metal";
    let error = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(load_catalog_model_task(state.clone(), lane.into()))
        .err();
    assert_eq!(error, Some(full));
    drop(state);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn an_unload_clears_the_failed_load_of_a_lane() {
    let (root, state) = installed_catalog_boundary_state(GTE, "metal");
    let lane = "gte-modernbert-base-metal";
    let busy = WireOperationError::from_stable(StableError::engine_crashed(Some(250)), "busy");
    *state.runtime.injected_load_failure.lock().unwrap() = Some(busy);
    let reply = tokio::runtime::Runtime::new().unwrap().block_on(async {
        let failed = load_catalog_model_task(state.clone(), lane.into()).await;
        assert!(failed.is_err());
        model_unload(state.clone(), json!({"model_id": lane})).await
    });
    let reply = response_result(reply, "model.unload");
    assert_eq!(reply["state"], "unloaded", "{reply}");
    let old = catalog_failed_load(&state.runtime, lane, false);
    assert_eq!(old, None, "the next request loads the model");
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// A Metal lane whose installed files are small, so that a request checks them
/// all and comes to the load of the engine.
fn small_installed_lane(label: &str) -> (PathBuf, Arc<ModuleState>) {
    const TOKENIZER: &[u8] = br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#;
    let (root, mut state) = isolated_catalog_state(label, true);
    fs::create_dir_all(root.join("cache/blobs")).unwrap();
    let cache = state.model_cache.clone();
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    let models = &mut runtime.release_catalog.models;
    let entry = models.iter_mut().find(|entry| entry.id == GTE).unwrap();
    for file in &mut entry.files {
        let body = if file.role == "tokenizer" {
            TOKENIZER
        } else {
            file.path.as_bytes()
        };
        file.sha256 = sha256_hex(body);
        file.size_bytes = body.len() as u64;
        fs::write(cache.blob_path(&file.sha256), body).unwrap();
    }
    // The stand-in tokenizer gives the lane another fingerprint.
    let entry = state.runtime.release_catalog.entry(GTE).unwrap();
    let spec = catalog_lane_spec(&state, entry, entry.backend("metal").unwrap(), true).unwrap();
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    let models = &mut runtime.release_catalog.models;
    let entry = models.iter_mut().find(|entry| entry.id == GTE).unwrap();
    let backend = entry.backends.iter_mut().find(|b| b.backend == "metal");
    backend.unwrap().fingerprint = spec.fingerprint.0;

    let entry = state.runtime.release_catalog.entry(GTE).unwrap();
    install_record(&state, entry, "metal");
    state
        .store
        .sqlite()
        .with_conn_fenced(|tx| {
            for (_, file) in entry.backend_named_files("metal") {
                tx.execute(
                    "INSERT INTO catalog_install_members VALUES (?1,?2,'metal',?3,?4)",
                    rusqlite::params![entry.id, entry.manifest_digest(), file.path, file.sha256],
                )?;
            }
            Ok(())
        })
        .unwrap();
    (root, state)
}

/// A dying disk changes a download without a new time on the file. What is built
/// from it is wrong as well, so a failed load must end the trust in both.
#[tokio::test]
async fn a_download_that_went_bad_is_found_after_a_failed_load() {
    let (root, state) = small_installed_lane("bad-download");
    let lane = "gte-modernbert-base-metal";
    let entry = state.runtime.release_catalog.entry(GTE).unwrap();
    let file = entry.backend_files("metal")["model"].clone();
    let path = state.model_cache.blob_path(&file.sha256);
    fs::write(&path, vec![b'x'; file.size_bytes as usize]).unwrap();
    let install = current_catalog_install(&state, entry, "metal").unwrap();
    let stamp = catalog_file_stamp(&path).unwrap();
    state
        .store
        .record_catalog_file_verification(&install.unwrap(), &file.path, &file.sha256, &stamp)
        .unwrap();
    let ask = || async {
        let task = ModelTask::Embed;
        resolve_serving_model(state.clone(), Some(lane), task, None, None, Some(30_000))
            .await
            .err()
            .expect("every load of this test fails")
    };
    let crash = WireOperationError::from_stable(StableError::engine_crashed(Some(250)), "crash");
    *state.runtime.injected_load_failure.lock().unwrap() = Some(crash.clone());
    assert_eq!(ask().await, crash);
    let damaged = ask().await;
    assert_eq!(damaged.code, "artifact_invalid", "{damaged:?}");
    assert_eq!(damaged.details.unwrap()["file"], file.path);
    assert_eq!(load_tasks(&state), 1);
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// Told once, a failure must not come back: its time is over, or somebody has
/// removed its cause.
#[tokio::test]
async fn a_request_that_follows_a_told_load_failure_loads_again() {
    let (root, state) = small_installed_lane("told-failure");
    let lane = "gte-modernbert-base-metal";
    let fail_with = |error: &WireOperationError| {
        *state.runtime.injected_load_failure.lock().unwrap() = Some(error.clone());
    };
    let ask = || async {
        let task = ModelTask::Embed;
        resolve_serving_model(state.clone(), Some(lane), task, None, None, Some(30_000))
            .await
            .err()
            .expect("every load of this test fails")
    };
    let rest = WireOperationError {
        details: Some(json!({"lane_id": lane, "quarantined": true})),
        ..WireOperationError::from_stable(StableError::engine_crashed(Some(60_000)), "resting")
    };
    let full = storage_full_error(None, "free some space");
    let busy = WireOperationError::from_stable(StableError::engine_crashed(Some(250)), "busy");
    for (loads, failure) in [&rest, &full, &busy].into_iter().enumerate() {
        fail_with(failure);
        assert_eq!(&ask().await, failure);
        assert_eq!(load_tasks(&state), loads + 1);
    }

    // Nobody waited for the end of this load, so the next request hears of it.
    fail_with(&full);
    let unheard = load_catalog_model_task(state.clone(), lane.into()).await;
    assert!(unheard.is_err());
    assert_eq!(ask().await, full);
    assert_eq!(load_tasks(&state), 4);
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// A request that has its model keeps it, however long it waits for its turn.
#[tokio::test]
async fn a_preload_that_a_request_has_is_not_unloaded() {
    use synapse_core::{WorkerRequest, WorkerResponse};
    let (root, state) = preload_state("preload-unload", "embed", false);
    let seed = catalog_fixture_config("gte-modernbert-base.owned-vulkan");
    let mut model = catalog_test_model(&root, &seed);
    Arc::get_mut(&mut model).unwrap().model_id = PRELOAD.into();
    let EmbedBackend::Worker(engine) = &model.backend else {
        panic!("the fixture serves from a worker")
    };
    let engine = Arc::clone(engine);
    engine
        .lock()
        .unwrap()
        .attach_mock_worker_for_test(|request, _| match request {
            WorkerRequest::Unload { req_id, .. } => {
                let req_id = req_id.clone();
                (WorkerResponse::Unloaded { req_id }, None)
            }
            other => panic!("unexpected request {other:?}"),
        });
    set_model_slot_ready(&state.runtime, PRELOAD, model, 0.0);
    let unload = || model_unload(state.clone(), json!({"model_id": PRELOAD}));
    let is_ready = || {
        let slot = model_slot_snapshot(&state.runtime, PRELOAD).unwrap();
        matches!(slot.state, ModelRuntimeState::Ready) && slot.loaded.is_some()
    };

    let request = resolve_serving_model(
        state.clone(),
        Some(PRELOAD),
        ModelTask::Embed,
        None,
        None,
        None,
    )
    .await
    .unwrap();
    let refused = response_result(unload().await, "model.unload");
    assert_eq!(refused["error"]["code"], "model_in_use", "{refused}");
    assert!(is_ready());
    drop(request);

    // This caller leaves while the engine is busy unloading. The model must be
    // out of reach by then, and the unload must still come to its end.
    let (finish, finished) = std::sync::mpsc::channel::<()>();
    let (busy, is_busy) = tokio::sync::oneshot::channel();
    let holder = std::thread::spawn({
        let engine = Arc::clone(&engine);
        move || {
            let _engine = engine.lock().unwrap();
            busy.send(()).unwrap();
            let _ = finished.recv();
        }
    });
    is_busy.await.unwrap();
    let caller = tokio::spawn(unload());
    while is_ready() {
        tokio::task::yield_now().await;
    }
    caller.abort();
    drop(finish);
    holder.join().unwrap();
    let gate = lane_serving_gate(&state.runtime, PRELOAD);
    drop(gate.write_owned().await);
    let health = engine.lock().unwrap().health_snapshot().unwrap();
    assert_eq!(health.tracked_models, 0);
    drop((engine, state));
    let _ = fs::remove_dir_all(root);
}

/// A removal that waits for the lane deletes its slot as soon as it can.
#[test]
fn an_unload_answers_before_a_waiting_removal_deletes_the_lane() {
    let (root, state) = installed_catalog_boundary_state(GTE, "metal");
    let lane = "gte-modernbert-base-metal";
    let removal = async {
        let _lifecycle = catalog_lane_lock(&state.runtime, lane).lock_owned().await;
        state.runtime.catalog.lock().unwrap().remove(lane);
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (reply, ()) = runtime.block_on(async {
        tokio::join!(
            model_unload(state.clone(), json!({"model_id": lane})),
            removal
        )
    });
    let reply = response_result(reply, "model.unload");
    assert_eq!(reply["state"], "unloaded", "{reply}");
    assert!(model_slot_snapshot(&state.runtime, lane).is_none());
    drop(state);
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn unloading_unknown_models_leaves_nothing_behind() {
    let (root, state) = isolated_catalog_state("unknown-unloads", true);
    for id in ["gone-1", "gone-2"] {
        let reply = model_unload(state.clone(), json!({"model_id": id})).await;
        let reply = response_result(reply, "model.unload");
        assert_eq!(reply["error"]["code"], "unknown_model");
    }
    assert!(state.runtime.catalog_locks.lock().unwrap().is_empty());
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// The preflight, the check of the files and the load ask for the tokenizer with
/// the same settings, so a cold request parses the file once.
#[test]
fn a_cold_lane_takes_the_tokenizer_of_its_first_request() {
    let (root, state) = installed_catalog_boundary_state(QWEN, "metal");
    let lane = "qwen3-embedding-0.6b-metal";
    take_loaded(&state, lane);
    let sequences = request_tokenization::preflight_catalog_sequences(
        &state,
        Some(lane),
        None,
        None,
        None,
        &["a a"],
    )
    .unwrap();
    let (entry, backend) = resolved_catalog_lane(&state.runtime, lane).unwrap();
    let spec = catalog_lane_spec(&state, entry, backend, true).unwrap();
    let owned = stored_owned_profile(&spec).unwrap();
    let path = state
        .model_cache
        .blob_path(&entry.backend_files("metal")["tokenizer"].sha256);
    let loaded = shared_tokenizer(&path, loaded_tokenizer_config(&spec, owned.as_ref())).unwrap();
    assert!(Arc::ptr_eq(&sequences._tokenizer, &loaded));

    for entry in state.runtime.release_catalog.profiled_releases() {
        for backend in &entry.backends {
            if entry.task == "transcribe" {
                continue;
            }
            let spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
            let owned = stored_owned_profile(&spec).unwrap();
            assert_eq!(
                catalog_tokenizer_config(backend).unwrap().max_tokens,
                loaded_tokenizer_config(&spec, owned.as_ref()).max_tokens,
                "{}",
                spec.model_id
            );
        }
    }
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// A caller of a long batch gets its job at once, and an answer to a forgotten
/// key costs no load.
#[test]
fn a_batch_over_the_token_budget_is_a_job_before_its_model_loads() {
    let (root, mut state) = installed_catalog_boundary_state(GTE, "metal");
    let inner = Arc::get_mut(&mut state).unwrap();
    Arc::get_mut(&mut inner.runtime).unwrap().inline.max_tokens = 6;
    let lane = "gte-modernbert-base-metal";
    take_loaded(&state, lane);
    let batch = |key: Option<&str>| {
        json!({"model": lane, "request_key": key,
            "items": [{"id": "x", "text": "a a"}, {"id": "y", "text": "a"}]})
    };
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        // [CLS] a a [SEP] and [CLS] a [SEP] are seven tokens.
        let refused = embed_batch(state.clone(), batch(None)).await;
        let HandlerOutcome::Error { code, .. } = refused else {
            panic!("a job needs a request key");
        };
        assert_eq!(code, "invalid_request");
        assert_eq!(load_tasks(&state), 0);
        let reply = embed_batch(state.clone(), batch(Some("long"))).await;
        let reply = response_result(reply, "embed.batch");
        assert!(reply["job_id"].is_string(), "{reply}");
        assert_eq!(reply["state"], "queued", "{reply}");
    });
    drop(state);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn a_rerank_over_the_token_budget_is_refused_before_its_model_loads() {
    let (root, mut state) =
        installed_catalog_boundary_state("gte-reranker-modernbert-base", "metal");
    let inner = Arc::get_mut(&mut state).unwrap();
    Arc::get_mut(&mut inner.runtime).unwrap().inline.max_tokens = 13;
    let lane = "gte-reranker-modernbert-base-metal";
    take_loaded(&state, lane);
    let request = json!({"model": lane, "query": "a a", "candidates": ["a", "a a a"]});
    let reply = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(rerank_score(state.clone(), request));
    let error = &response_result(reply, "rerank.score")["error"];
    assert_eq!(error["code"], "request_too_large", "{error}");
    // Each pair is [CLS] query [SEP] candidate [SEP].
    assert_eq!(
        error["details"],
        json!({"tokens": 6 + 8, "max_tokens": 13, "candidates": 2, "max_candidates": 64})
    );
    assert_eq!(load_tasks(&state), 0);
    let slot = model_slot_snapshot(&state.runtime, lane).unwrap();
    assert!(matches!(slot.state, ModelRuntimeState::Unloaded));
    drop(state);
    let _ = fs::remove_dir_all(root);
}
