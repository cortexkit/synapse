//! The files that loads leave in the model folder, and who may hold its lock.

use super::*;
use catalog_runtime_tests::isolated_catalog_state;
use tests::response_result;

const GTE: &str = "gte-modernbert-base";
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
                            "cache.gc" => cache_gc(state, json!({})).await,
                            _ => {
                                let entry =
                                    state.runtime.release_catalog.entry(GTE).unwrap().clone();
                                let backend = entry.backend("cuda").unwrap().clone();
                                let params = json!({"request_key":"waits"});
                                submit_catalog_embed_job(state, entry, backend, params).await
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
        .reconcile_persisted_registrations(&|_| false, &CatalogCache(&state.model_cache))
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
    // The config was never downloaded, so the second copy fails.
    assemble_owned_model_package(&spec, &model, &state.model_cache, &profile).unwrap_err();
    let packages = state.model_cache.root().join("owned-metal-models");
    assert_eq!(fs::read_dir(packages).unwrap().count(), 0);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
