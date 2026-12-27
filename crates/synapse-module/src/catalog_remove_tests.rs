//! Removing models that were used, what a removal deletes, and who may hold the
//! model folder's lock.

use super::*;
use catalog_runtime_tests::isolated_catalog_state;
use tests::{catalog_fixture_config, catalog_test_model, response_result};

const GTE: &str = "gte-modernbert-base";
const PARAKEET: &str = "parakeet-tdt-0.6b-v3";
const QWEN_ASR: &str = catalog::qwen_asr::MODEL;

/// Records `id` as installed for `backend`, with one member per digest.
fn install(state: &ModuleState, id: &str, backend: &str, members: &[&str]) {
    let entry = state.runtime.release_catalog.entry(id).unwrap();
    state
        .store
        .sqlite()
        .with_conn_fenced(|tx| {
            tx.execute(
                "INSERT INTO catalog_installs VALUES (?1,?2,?3)",
                rusqlite::params![id, entry.manifest_digest(), backend],
            )?;
            for (index, digest) in members.iter().enumerate() {
                tx.execute(
                    "INSERT INTO catalog_install_members VALUES (?1,?2,?3,?4,?5)",
                    rusqlite::params![
                        id,
                        entry.manifest_digest(),
                        backend,
                        format!("file-{index}"),
                        digest
                    ],
                )?;
            }
            Ok(())
        })
        .unwrap();
}

/// Puts a loaded model into the lane's slot, as a request would have.
fn load(state: &ModuleState, root: &Path, lane: &str) -> std::sync::Weak<EmbeddingModel> {
    let mut spec = catalog_fixture_config("gte-modernbert-base.owned-vulkan");
    spec.model_id = lane.into();
    let model = catalog_test_model(root, &spec);
    let loaded = Arc::downgrade(&model);
    state.runtime.catalog.lock().unwrap().insert(
        lane.into(),
        ModelSlot {
            spec,
            loaded: Some(model),
            state: ModelRuntimeState::Ready,
            notify: Arc::new(Notify::new()),
            last_cold_load_ms: None,
        },
    );
    loaded
}

async fn remove(state: &Arc<ModuleState>, id: &str) -> Value {
    response_result(
        models_remove(state.clone(), json!({"catalog_id":id})).await,
        "models.remove",
    )
}

fn write_blob(state: &ModuleState, digest: &str, bytes: &[u8]) -> PathBuf {
    let path = state.model_cache.blob_path(digest);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    path
}

fn converted_digest(state: &ModuleState, id: &str, backend: &str) -> String {
    let entry = state.runtime.release_catalog.entry(id).unwrap();
    let profile = entry.backend(backend).unwrap().profile.as_deref().unwrap();
    CatalogProfile::load(profile)
        .unwrap()
        .artifact_digest()
        .trim_start_matches("sha256:")
        .into()
}

#[tokio::test]
async fn removing_a_used_model_unloads_it_first() {
    let (root, state) = isolated_catalog_state("remove-loaded", true);
    install(&state, GTE, "metal", &[]);
    let loaded = load(&state, &root, "gte-modernbert-base-metal");
    let removed = remove(&state, GTE).await;
    assert!(removed.get("error").is_none(), "{removed}");
    assert!(state.store.catalog_installs(GTE).unwrap().is_empty());
    assert!(loaded.upgrade().is_none(), "the engine is still held");
    assert!(model_slot_snapshot(&state.runtime, "gte-modernbert-base-metal").is_none());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// The clock is paused, so the ten seconds pass at once.
#[tokio::test(start_paused = true)]
async fn removal_gives_running_work_ten_seconds_and_then_leaves_the_model_loaded() {
    let (root, state) = isolated_catalog_state("remove-busy", true);
    let lane = "gte-modernbert-base-metal";
    install(&state, GTE, "metal", &[]);
    load(&state, &root, lane);
    let request = lane_serving_gate(&state.runtime, lane)
        .try_read_owned()
        .unwrap();
    let started = tokio::time::Instant::now();
    let refused = remove(&state, GTE).await;
    assert_eq!(refused["error"]["code"], "model_in_use", "{refused}");
    crate::cause_baseline_tests::assert_causes(&refused["error"]["details"], &["model_in_use"]);
    crate::cause_baseline_tests::assert_reply("remove-in-use", refused.clone());
    crate::cause_baseline_tests::assert_sample(
        "model-in-use",
        "models.remove",
        json!({"catalog_id":GTE}),
        json!({"result":refused}),
    );
    assert_eq!(
        refused["error"]["details"]["holders"],
        json!([{"kind":"request","lease_id":lane}])
    );
    let waited = started.elapsed();
    assert!(
        (Duration::from_secs(10)..Duration::from_secs(11)).contains(&waited),
        "{waited:?}"
    );
    let slot = model_slot_snapshot(&state.runtime, lane).unwrap();
    assert!(matches!(slot.state, ModelRuntimeState::Ready) && slot.loaded.is_some());
    drop(slot);

    // The same removal goes through when the work ends while it waits.
    let removing = tokio::spawn({
        let state = state.clone();
        async move { remove(&state, GTE).await }
    });
    tokio::time::sleep(Duration::from_secs(5)).await;
    drop(request);
    let removed = removing.await.unwrap();
    assert!(removed.get("error").is_none(), "{removed}");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// Requests that already have the model finish; none can take it meanwhile.
#[tokio::test(start_paused = true)]
async fn a_busy_caller_cannot_take_the_lane_while_it_is_being_removed() {
    let (root, state) = isolated_catalog_state("remove-takes-lane", true);
    let lane = "gte-modernbert-base-metal";
    install(&state, GTE, "metal", &[]);
    let resolved = load(&state, &root, lane).upgrade().unwrap();
    let removing = tokio::spawn({
        let state = state.clone();
        async move { remove(&state, GTE).await }
    });
    tokio::time::sleep(Duration::from_secs(1)).await;
    let slot = model_slot_snapshot(&state.runtime, lane).unwrap();
    assert!(
        slot.loaded.is_none(),
        "a new request could still find the model"
    );
    assert!(catalog_lane_lock(&state.runtime, lane)
        .try_lock_owned()
        .is_err());
    // The request that has the model can still reach its lane.
    drop(
        lane_serving_gate(&state.runtime, lane)
            .try_read_owned()
            .unwrap(),
    );
    drop(resolved);
    let removed = removing.await.unwrap();
    assert!(removed.get("error").is_none(), "{removed}");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn parakeet_can_be_removed_while_qwen_asr_is_installed() {
    let (root, state) = isolated_catalog_state("remove-companion", true);
    install(&state, PARAKEET, "metal", &[]);
    install(&state, QWEN_ASR, "metal", &[]);
    let removed = remove(&state, PARAKEET).await;
    assert!(removed.get("error").is_none(), "{removed}");
    assert!(state.store.catalog_installs(PARAKEET).unwrap().is_empty());
    assert_eq!(state.store.catalog_installs(QWEN_ASR).unwrap().len(), 1);
    assert_eq!(
        state.store.next_event().unwrap().unwrap().subject,
        store::MODELS_CHANGED_SUBJECT
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn removing_a_model_deletes_and_counts_its_converted_package() {
    let (root, state) = isolated_catalog_state("remove-converted", true);
    let digest = converted_digest(&state, GTE, "vulkan");
    let other = converted_digest(&state, PARAKEET, "vulkan");
    install(&state, GTE, "vulkan", &[]);
    install(&state, PARAKEET, "vulkan", &[]);
    let package = write_blob(&state, &digest, b"converted search model");
    let kept = write_blob(&state, &other, b"converted speech model");
    let removed = remove(&state, GTE).await;
    assert_eq!(
        removed["freed_bytes"],
        b"converted search model".len(),
        "{removed}"
    );
    assert!(!package.exists());
    assert!(kept.exists(), "another installed model was converted to it");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// The assembled package names the downloaded files again. Their bytes are free
/// only when both names are gone, and count once.
#[tokio::test]
async fn removing_qwen_asr_deletes_its_package_and_converted_weights() {
    let (root, state) = isolated_catalog_state("remove-qwen-asr", true);
    let body = b"downloaded weights";
    let digest = sha256_hex(body);
    install(&state, QWEN_ASR, "metal", &[&digest]);
    let blob = write_blob(&state, &digest, body);
    let cache = state.model_cache.root().to_path_buf();
    let package = cache.join("owned-metal-models").join("a".repeat(64));
    fs::create_dir_all(&package).unwrap();
    fs::hard_link(&blob, package.join("model.safetensors")).unwrap();
    let roots = serde_json::to_vec(&[&digest]).unwrap();
    fs::write(package.join("role-digests.json"), &roots).unwrap();
    let converted = cache.join("qwen3-asr-derived/owned-decode-q8/key");
    fs::create_dir_all(&converted).unwrap();
    fs::write(converted.join("weights.q8_0"), b"8-bit").unwrap();
    fs::write(converted.join("remaining.f16.safetensors"), b"16-bit").unwrap();

    let removed = remove(&state, QWEN_ASR).await;
    assert_eq!(
        removed["freed_bytes"],
        body.len() + roots.len() + b"8-bit".len() + b"16-bit".len(),
        "{removed}"
    );
    assert!(!blob.exists() && !package.exists());
    assert!(!cache.join("qwen3-asr-derived").exists());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn cache_gc_keeps_the_converted_packages_of_installed_models() {
    let (root, mut state) = isolated_catalog_state("gc-converted", true);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.cache_max_bytes = 0;
    let digest = converted_digest(&state, GTE, "vulkan");
    install(&state, GTE, "vulkan", &[]);
    let package = write_blob(&state, &digest, b"converted");
    let meta = state.model_cache.meta_path(&digest);
    fs::create_dir_all(meta.parent().unwrap()).unwrap();
    fs::write(
        &meta,
        json!({"digest":format!("sha256:{digest}"),"source_url":"","format":"safetensors","validation_state":"valid"}).to_string(),
    )
    .unwrap();
    // The first pass would mark an unused file, the second would delete it.
    for _ in 0..2 {
        let swept = response_result(
            cache_gc(state.clone(), json!({"grace_ms":0})).await,
            "cache.gc",
        );
        assert_eq!(swept["outcomes"][0]["state"], "kept", "{swept}");
    }
    assert!(package.exists());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// A first load can take minutes. It must hold neither the folder's lock, which
/// other callers need, nor be invisible to a removal.
// The guard stands in for a load's slow work, which outlives the removal.
#[allow(clippy::await_holding_lock)]
#[tokio::test(start_paused = true)]
async fn a_loading_speech_model_holds_its_files_but_not_the_folder_lock() {
    let (root, state) = isolated_catalog_state("load-outside-lock", true);
    install(&state, QWEN_ASR, "cuda", &[]);
    let lane = "qwen3-asr-1.7b-cuda";
    // Stands in for the hashing and converting of another lane of the model.
    let preparation = catalog_disk::catalog_preparation_lock(&state.runtime, QWEN_ASR);
    let preparing = catalog_disk::hold_preparation(&preparation);
    let loading = std::thread::spawn({
        let state = state.clone();
        move || {
            let entry = state.runtime.release_catalog.entry(QWEN_ASR).unwrap();
            let backend = entry.backend("cuda").unwrap();
            catalog::qwen_asr::ensure_host(&state, entry, backend).map(|_| ())
        }
    });
    while !state
        .runtime
        .catalog_loads
        .lock()
        .unwrap()
        .contains_key(lane)
    {
        assert!(!loading.is_finished(), "the load ended before it prepared");
        std::thread::yield_now();
    }
    let free = (0..100).any(|_| {
        std::thread::sleep(Duration::from_millis(1));
        state.runtime.catalog_disk.try_lock().is_ok()
    });
    let refused = if free {
        remove(&state, QWEN_ASR).await
    } else {
        Value::Null
    };
    drop(preparing);
    let result = loading.join().unwrap();
    assert!(free, "the load holds the folder's lock while it works");
    assert_eq!(
        refused["error"]["details"]["holders"],
        json!([{"kind":"request","lease_id":format!("catalog-load:{lane}")}]),
        "{refused}"
    );
    // No file was ever downloaded in this fixture.
    assert_eq!(result.unwrap_err().code, "artifact_invalid");
    assert!(state.runtime.catalog_loads.lock().unwrap().is_empty());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// Each handler waits for the folder's lock while the only runtime thread keeps
/// serving other work.
#[test]
fn handlers_wait_for_the_folder_lock_off_the_runtime_threads() {
    let (root, state) = isolated_catalog_state("handlers-off-runtime", true);
    install(&state, GTE, "metal", &[]);
    let mut blocking = Vec::new();
    for method in [
        "models.download",
        "models.download.cancel",
        "models.remove",
        "cache.gc",
        "embed.batch",
    ] {
        let disk = state.runtime.catalog_disk.lock().unwrap();
        let (served, serving) = std::sync::mpsc::channel();
        let handler = std::thread::spawn({
            let state = state.clone();
            move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                runtime.block_on(async {
                    let call = async {
                        match method {
                            "models.download" => {
                                // An unknown model is refused under the lock,
                                // so this starts no download.
                                models_download(state, json!({"catalog_id":"no-such-model"})).await
                            }
                            "models.download.cancel" => {
                                models_download_cancel(state, json!({"job_id":"none"})).await
                            }
                            "models.remove" => {
                                models_remove(state, json!({"catalog_id":PARAKEET})).await
                            }
                            "cache.gc" => cache_gc(state, json!({})).await,
                            _ => {
                                let entry =
                                    state.runtime.release_catalog.entry(GTE).unwrap().clone();
                                let backend = entry.backend("cuda").unwrap().clone();
                                let batch = CatalogEmbedBatch {
                                    items: Arc::new(Vec::new()),
                                    sequences: None,
                                    constraints: EmbedConstraints::default(),
                                };
                                let key = Some("waits".to_owned());
                                submit_catalog_embed_job(state, entry, backend, key, batch).await
                            }
                        }
                    };
                    // Polled in order: the second runs when the first waits.
                    tokio::join!(biased; call, async { served.send(()).unwrap() }).0
                });
            }
        });
        if serving.recv_timeout(Duration::from_secs(5)).is_err() {
            blocking.push(method);
        }
        drop(disk);
        handler.join().unwrap();
    }
    assert!(
        blocking.is_empty(),
        "these block a runtime thread on the lock: {blocking:?}"
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn startup_deletes_what_an_interrupted_load_left_and_nothing_else() {
    let (root, state) = isolated_catalog_state("sweep-unfinished", true);
    let cache = state.model_cache.root().to_path_buf();
    let converted = cache.join("qwen3-asr-derived/owned-decode-q8/key");
    let package = "b".repeat(64);
    let gone = [
        cache.join(format!(
            "owned-metal-models/.{package}.17.0.tmp/model.safetensors"
        )),
        cache.join(format!(
            "owned-metal-models/.{package}.removing-1-2/model.safetensors"
        )),
        cache.join(".qwen3-asr-derived.removing-1-2/owned-decode-q8/key/weights.q8_0"),
        converted.join("weights.17.99.tmp"),
        converted.join(".load-17.tmp"),
    ];
    let kept = [
        cache.join(format!("owned-metal-models/{package}/model.safetensors")),
        converted.join("weights.q8_0"),
    ];
    for path in gone.iter().chain(&kept) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"weights").unwrap();
    }
    startup_catalog_runtime(&state).unwrap();
    for path in &gone {
        assert!(!path.exists(), "{} was left", path.display());
    }
    for path in &kept {
        assert!(path.exists(), "{} was deleted", path.display());
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_built_file_is_hashed_again_only_after_it_changed() {
    let (root, state) = isolated_catalog_state("built-file-record", true);
    install(&state, QWEN_ASR, "cuda", &[]);
    let install = state.store.catalog_installs(QWEN_ASR).unwrap().remove(0);
    let path = root.join("weights.q8_0");
    fs::write(&path, b"converted").unwrap();
    let expected = sha256_hex(b"converted");
    let read = |hashes: &mut usize| {
        verified_derived_file_digest(
            &state.store,
            &install,
            "converted/weights.q8_0",
            &expected,
            &path,
            |path| {
                *hashes += 1;
                sha256_file(path)
            },
        )
        .unwrap()
    };
    let mut hashes = 0;
    assert_eq!(read(&mut hashes).as_ref(), Some(&expected));
    // A restart tidies the records and must keep this one.
    state
        .store
        .reconcile_persisted_registrations(&|_| false, &|_| true, &CatalogCache(&state.model_cache))
        .unwrap();
    assert_eq!(read(&mut hashes).as_ref(), Some(&expected));
    assert_eq!(hashes, 1, "an unchanged file was read again");
    // The change time that gives the new bytes away is coarse on Windows.
    std::thread::sleep(Duration::from_millis(50));
    fs::write(&path, b"different").unwrap();
    assert_eq!(read(&mut hashes), Some(sha256_hex(b"different")));
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_failed_package_copy_leaves_no_partial_model() {
    let (root, state) = isolated_catalog_state("partial-package", true);
    let entry = state.runtime.release_catalog.entry(GTE).unwrap();
    let backend = entry.backend("metal").unwrap();
    let spec =
        catalog_native_lane_spec(&state, entry, backend, format!("sha256:{}", "0".repeat(64)))
            .unwrap();
    let profile = stored_owned_profile(&spec).unwrap().unwrap();
    let files = entry.backend_files("metal");
    let model = write_blob(&state, &files["model"].sha256, b"weights");
    // The config was never downloaded, so the second file fails.
    let cache = &state.model_cache;
    assemble_owned_model_package(&spec, &model, cache, &profile, &hashed_copy).unwrap_err();
    let packages = state.model_cache.root().join("owned-metal-models");
    assert_eq!(fs::read_dir(packages).unwrap().count(), 0);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// Only the download is checked before a load. A damaged copy would give an
/// engine weights that nobody has looked at since they were copied.
#[test]
fn an_owned_package_holds_the_checked_download_itself() {
    let (root, state) = isolated_catalog_state("linked-package", true);
    let entry = state.runtime.release_catalog.entry(GTE).unwrap();
    let backend = entry.backend("metal").unwrap();
    let spec =
        catalog_native_lane_spec(&state, entry, backend, format!("sha256:{}", "0".repeat(64)))
            .unwrap();
    let profile = stored_owned_profile(&spec).unwrap().unwrap();
    let files = entry.backend_files("metal");
    let model = write_blob(&state, &files["model"].sha256, b"weights");
    let config = write_blob(&state, &files["config"].sha256, b"config");
    let cache = &state.model_cache;
    let assemble =
        || assemble_owned_model_package(&spec, &model, cache, &profile, &hashed_copy).unwrap();
    let package = assemble();
    // An earlier version's copy, damaged since.
    fs::remove_file(package.join("model.safetensors")).unwrap();
    fs::write(package.join("model.safetensors"), b"wrong!!").unwrap();
    assert_eq!(assemble(), package);
    assert!(same_catalog_file(
        &model,
        &package.join("model.safetensors")
    ));
    assert!(same_catalog_file(&config, &package.join("config.json")));
    let packages = package.parent().unwrap();
    assert_eq!(fs::read_dir(packages).unwrap().count(), 1);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// An external disk may have no hard links. Its copy of the model must serve
/// again, because making one at every load takes long and needs more space.
#[test]
fn a_disk_without_links_keeps_an_intact_copy_of_the_model() {
    let (root, state) = isolated_catalog_state("copied-package", true);
    install(&state, GTE, "metal", &[]);
    let entry = state.runtime.release_catalog.entry(GTE).unwrap();
    let backend = entry.backend("metal").unwrap();
    let mut spec =
        catalog_native_lane_spec(&state, entry, backend, format!("sha256:{}", "0".repeat(64)))
            .unwrap();
    let download = |body: &[u8]| {
        let digest = format!("sha256:{}", sha256_hex(body));
        let path = write_blob(&state, &digest, body);
        (path, ModelAssetLocator::CacheDigest { digest })
    };
    let (model, locator) = download(b"weights");
    spec.model_locator = locator;
    spec.config_locator = Some(download(b"config").1);
    let profile = stored_owned_profile(&spec).unwrap().unwrap();
    let digest = recorded_copy_digest(&state, entry, backend);
    let cache = &state.model_cache;
    let assemble =
        || assemble_owned_model_package(&spec, &model, cache, &profile, digest.as_ref()).unwrap();
    model_cache_operations::DISK_HAS_NO_LINKS.set(true);
    let copy = assemble().join("model.safetensors");
    let first = catalog_file_stamp(&copy).unwrap();
    for _ in 0..2 {
        assemble();
        assert_eq!(catalog_file_stamp(&copy).as_ref(), Some(&first));
    }

    fs::write(&copy, b"damaged since").unwrap();
    assemble();
    assert_eq!(fs::read(&copy).unwrap(), b"weights");
    let packages = copy.parent().unwrap().parent().unwrap();
    assert_eq!(fs::read_dir(packages).unwrap().count(), 1);
    drop((digest, state));
    fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn a_model_that_fails_its_self_check_is_unloaded() {
    use tests::ane_readiness_tests::{
        finish_ane_lane_fixture, packing_lane_fixture, PACKING_TEST_LANE,
    };
    let (fixture, _peer) = packing_lane_fixture(ModuleConfig::default(), false).await;
    let loaded = Arc::downgrade(
        &model_slot_snapshot(&fixture.state.runtime, PACKING_TEST_LANE)
            .unwrap()
            .loaded
            .unwrap(),
    );
    let Err(error) = run_lane_check(&fixture.state, PACKING_TEST_LANE).await else {
        panic!("the mock worker cannot match the reference outputs");
    };
    assert_eq!(error.code, "self_check_failed", "{error:?}");
    crate::cause_baseline_tests::assert_causes(
        error.details.as_ref().unwrap(),
        &["model_check_failed"],
    );
    let slot = model_slot_snapshot(&fixture.state.runtime, PACKING_TEST_LANE).unwrap();
    assert!(
        matches!(slot.state, ModelRuntimeState::Unloaded),
        "{:?}",
        slot.state
    );
    assert!(loaded.upgrade().is_none(), "the failed model is still held");
    finish_ane_lane_fixture(fixture).await;
}
