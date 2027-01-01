#![cfg(test)]

use super::*;
use crate::backend_check::direct_ane_catalog_available;

/// Waits for a fixture download to reach a terminal state and asserts it
/// committed. The bound only guards against a hang, so it matches the
/// end-to-end catalog suite's 15 s: the download path makes several
/// durable store writes, and a busy Windows runner has taken over 5 s for
/// them. A timeout reports the job's last state, so a real stall is
/// distinguishable from a slow runner.
async fn wait_for_committed_download(state: &Arc<ModuleState>, job: &str) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let record = state.store.get_job(job).unwrap().unwrap();
        if !store::is_download_non_terminal(&record.state) {
            assert_eq!(record.state, "committed", "{record:?}");
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "download {job} still {} after 15 s: {record:?}",
            record.state
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}
use crate::tests::{
    catalog_test_model, response_result, test_machine_profile, test_module_state,
    test_storage_descriptor,
};

#[tokio::test]
async fn catalog_ane_without_direct_worker_refuses_before_install_or_load() {
    let (root, state) = isolated_catalog_state("ane-unavailable", true);
    assert!(!direct_ane_catalog_available(true, None));
    assert!(!direct_ane_catalog_available(
        false,
        Some(&root.join("missing"))
    ));
    // Even an existing binary cannot advertise ANE off macOS.
    assert!(!direct_ane_catalog_available(
        false,
        Some(&std::env::current_exe().unwrap())
    ));
    assert!(direct_ane_catalog_available(
        true,
        Some(&std::env::current_exe().unwrap())
    ));
    for (id, task) in [
        ("gte-modernbert-base", ModelTask::Embed),
        ("qwen3-embedding-0.6b", ModelTask::Embed),
        ("qwen3-reranker-0.6b", ModelTask::Rerank),
    ] {
        let error = resolve_serving_model(
            state.clone(),
            Some(&catalog::lane_id(id, "ane")),
            task,
            None,
            None,
            None,
        )
        .await
        .err()
        .unwrap();
        assert_eq!(error.code, "backend_unavailable", "{id}");
    }
    assert!(state.runtime.catalog.lock().unwrap().is_empty());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// Every lane the release catalog can install must satisfy what its engine
/// and its clients require, on any host: the engine's artifact format, and
/// batch advice in `models.list` (clients size their calls from it and
/// refuse a lane without it). Both broke the first live install of the
/// direct-ANE lane, and no hardware test exercised that path.
/// Every engine that may serve embedding or reranking needs a named lane
/// in the `job done` log line; the direct-ANE lane logged `lane=unknown`
/// because this table was not extended with it.
#[test]
fn every_serving_engine_logs_a_named_lane() {
    for engine in store::OWNED_EMBED_RERANK_ENGINES {
        if *engine == "test-deterministic" {
            continue;
        }
        assert_ne!(
            execution_lane_for_engine(engine),
            "unknown",
            "engine {engine} logs lane=unknown"
        );
    }
}

#[test]
fn every_release_catalog_lane_meets_its_engine_and_client_contract() {
    let (root, state) = isolated_catalog_state("catalog-client-contract", true);
    let mut lanes = 0;
    for entry in state.runtime.release_catalog.profiled_releases() {
        for backend in &entry.backends {
            if let Some(asr) = &backend.asr {
                let lane = catalog_transcribe_lane(entry, backend).unwrap();
                assert_eq!(lane.fingerprint, asr.fingerprint(backend).0);
                assert_eq!(lane.engine_identity["asr_revision"], asr.revision);
                lanes += 1;
                continue;
            }
            let spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
            let lane = backend.lane_id(&entry.id);
            assert_eq!(
                spec.artifact_format,
                default_artifact_format(&spec.engine),
                "{lane}: engine {} receives the wrong artifact format",
                spec.engine
            );
            if entry.task != "transcribe" {
                let advice = recommended_batch_for_engine(&spec.engine, &state.runtime.inline)
                    .unwrap_or_else(|| {
                        panic!("{lane}: engine {} has no batch advice", spec.engine)
                    });
                assert!(advice.rows > 0 && advice.token_budget > 0, "{lane}");
            }
            lanes += 1;
        }
    }
    assert_eq!(lanes, 30, "every declared catalog lane must be checked");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_cuda_lane_specs_rehydrate_a_supervised_worker_profile() {
    // The catalog declares `execution: explicit` on every backend, an
    // owned-metal in-process mode. Loading an owned-cuda lane rebuilds its
    // profile through owned_cuda_catalog_config, which accepts only
    // supervised worker execution, so the stored spec must carry that.
    let (root, state) = isolated_catalog_state("cuda-specs", true);
    let mut lanes = 0;
    for entry in state.runtime.release_catalog.profiled_releases() {
        for backend in &entry.backends {
            if backend.engine != CUDA_WORKER_ENGINE || entry.task == "transcribe" {
                continue;
            }
            assert_eq!(backend.execution.as_deref(), Some("explicit"));
            let lane = backend.lane_id(&entry.id);
            let spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
            assert_eq!(
                spec.owned_execution.as_deref(),
                Some("supervised"),
                "{lane}"
            );
            let profile = stored_owned_profile(&spec)
                .unwrap_or_else(|error| panic!("{lane}: {error:?}"))
                .unwrap_or_else(|| panic!("{lane}: owned-cuda spec must yield a profile"));
            assert_eq!(profile.execution, "supervised", "{lane}");
            lanes += 1;
        }
    }
    assert_eq!(lanes, 6, "every owned-cuda catalog lane must be checked");
    // The certification runner preloads the same profiles with
    // `execution: explicit`; that path goes through owned_config as well.
    let preload = CatalogProfile::load("gte-modernbert-base.owned-cuda")
        .unwrap()
        .owned_config(Some("explicit"), None)
        .unwrap();
    assert_eq!(preload.execution, "supervised");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_ane_specs_use_manifest_preload_identity_and_package() {
    let (root, state) = isolated_catalog_state("ane-specs", true);
    for id in [
        "gte-modernbert-base",
        "qwen3-embedding-0.6b",
        "qwen3-reranker-0.6b",
    ] {
        let entry = state.runtime.release_catalog.entry(id).unwrap();
        let backend = entry.backend("ane").unwrap();
        let spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
        let profile = CatalogProfile::load(backend.profile.as_deref().unwrap()).unwrap();
        assert_eq!(spec.engine, "ane-direct-worker");
        // The direct worker refuses anything but a converted package.
        assert_eq!(spec.artifact_format, "safetensors-package");
        assert_eq!(spec.engine_identity.build_flags["profile"], profile.id);
        assert_eq!(spec.artifact_digest, profile.artifact_digest());
        assert_eq!(
            spec.model_locator,
            ModelAssetLocator::CacheDigest {
                digest: profile.artifact_digest()
            }
        );
        assert_eq!(spec.max_tokens, 8192);
        let (_, key) = catalog_self_check_key(&state, entry, backend).unwrap();
        assert_eq!(
            key["fixture_revision"],
            synapse_certify::self_check::seal_digest(&profile.id).unwrap()
        );
        assert_eq!(
            key["engine_identity"],
            serde_json::to_value(&spec.engine_identity).unwrap()
        );
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_gpu_specs_use_manifest_preload_identity_and_package() {
    let (root, state) = isolated_catalog_state("gpu-specs", false);
    for entry in state
        .runtime
        .release_catalog
        .profiled_releases()
        .filter(|entry| entry.task != "transcribe")
    {
        for name in ["cuda", "vulkan"] {
            let backend = entry.backend(name).unwrap();
            let profile = CatalogProfile::load(backend.profile.as_deref().unwrap()).unwrap();
            let spec =
                catalog_profile_lane_spec(&state, entry, backend, &profile.id, false).unwrap();
            assert_eq!(spec.engine, format!("owned-{name}"));
            assert_eq!(spec.model_id, catalog::lane_id(&entry.id, name));
            assert_eq!(spec.artifact_format, "safetensors-package");
            assert_eq!(spec.artifact_digest, profile.artifact_digest());
            assert_eq!(
                spec.model_locator,
                ModelAssetLocator::CacheDigest {
                    digest: profile.artifact_digest()
                }
            );
            assert_eq!(
                spec.engine_identity,
                profile
                    .owned_config(
                        backend.execution.as_deref(),
                        backend.attention_units.map(|units| units as usize)
                    )
                    .unwrap()
                    .identity_override
                    .unwrap()
            );
            assert_eq!(spec.engine_identity.build_flags["profile"], profile.id);
            assert_eq!(spec.max_tokens, 8192);
            assert_eq!(spec.quant, "f16");
        }
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn release_catalog_gpu_sequences_refuse_before_worker_spawn() {
    let (root, state) = isolated_catalog_state("gpu-release-ceiling", false);
    for name in ["cuda", "vulkan"] {
        let entry = state
            .runtime
            .release_catalog
            .entry("gte-modernbert-base")
            .unwrap();
        let backend = entry.backend(name).unwrap();
        let spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
        let dir = root.join(name);
        let model = catalog_test_model(&dir, &spec);
        let text = std::iter::repeat_n("a", 8193).collect::<Vec<_>>().join(" ");
        let mut tokenized = model.tokenizer.tokenize_batch([text.as_str()]).unwrap();
        let error = compose_catalog_embed(&model, &mut tokenized).unwrap_err();
        assert_eq!(error.code, "sequence_too_long", "{name}: {error:?}");
        assert!(!dir.join("worker-called").exists());
        // The boundary control distinguishes the ceiling from a path that
        // refuses all inputs regardless of their composed token count.
        let text = std::iter::repeat_n("a", 8192).collect::<Vec<_>>().join(" ");
        let mut tokenized = model.tokenizer.tokenize_batch([text.as_str()]).unwrap();
        compose_catalog_embed(&model, &mut tokenized).unwrap();
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[cfg(not(target_os = "macos"))]
#[test]
fn release_catalog_feature_off_gpu_workers_refuse_below_admission() {
    let scratch = env::temp_dir().join(format!(
        "synapse-catalog-load-isolated-{}",
        std::process::id()
    ));
    let original = std::env::current_exe().unwrap();
    let executable = synapse_core::dev_binary::ckdev_binary(&original, &scratch).unwrap();
    let mut command = synapse_core::without_launch_nonce(std::process::Command::new(executable));
    command.args([
        "--exact",
        "catalog_runtime_tests::release_catalog_gpu_worker_load_fixture",
        "--ignored",
        "--nocapture",
    ]);
    for key in [
        "SYNAPSE_TEST_RUNNABLE_BACKENDS",
        "SYNAPSE_TEST_CATALOG",
        "SYNAPSE_CUDA_DRIVER_API",
        "CUDA_DRIVER_API",
        "SYNAPSE_CUDA_COMPUTE_CAPABILITY",
        "CUDA_COMPUTE_CAPABILITY",
        "SYNAPSE_CUDA_PACKAGING_DRIVER",
    ] {
        command.env_remove(key);
    }
    for name in ["cuda", "vulkan"] {
        let key = format!("SYNAPSE_TEST_{}_WORKER", name.to_ascii_uppercase());
        let source = env::var_os(&key)
            .map(PathBuf::from)
            .unwrap_or_else(|| test_binaries::built_binary(&format!("ck-synapse-worker-{name}")));
        command.env(key, source);
    }
    let output = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let _ = fs::remove_dir_all(scratch);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "run in an isolated process by release_catalog_feature_off_gpu_workers_refuse_below_admission"]
fn release_catalog_gpu_worker_load_fixture() {
    assert!(cuda_floor_override().is_none());
    let (root, state) = isolated_catalog_state("gpu", false);
    for name in ["cuda", "vulkan"] {
        let source = env::var_os(format!("SYNAPSE_TEST_{}_WORKER", name.to_ascii_uppercase()))
            .map(PathBuf::from)
            .expect("isolated parent supplies staged worker paths");
        let worker = synapse_core::dev_binary::ckdev_binary(&source, root.join(name)).unwrap();
        let version = synapse_core::without_launch_nonce(std::process::Command::new(&worker))
            .arg("--version")
            .output()
            .unwrap();
        assert!(
            version.status.success()
                && String::from_utf8_lossy(&version.stdout).contains("features=none"),
            "stage a feature-off {name} worker: {}",
            source.display()
        );
        for entry in state
            .runtime
            .release_catalog
            .profiled_releases()
            .filter(|entry| entry.task != "transcribe")
        {
            let backend = entry.backend(name).unwrap();
            let mut spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
            let dir = root.join(&spec.model_id);
            let model = catalog_test_model(&dir, &spec);
            spec.tokenizer_locator = ModelAssetLocator::LocalPath {
                path: dir.join("catalog-tokenizer.json"),
            };
            spec.tokenizer_sanitized_digest =
                format!("sha256:{}", model.tokenizer.sanitized_sha256());
            spec.model_locator = ModelAssetLocator::LocalPath {
                path: dir.join("absent-package.safetensors"),
            };
            spec.worker_bin = Some(worker.clone());
            let serving = root.join("s");
            spec.worker_runtime_dir = Some(serving.clone());
            let error = load_catalog_model_blocking(
                CatalogAwareModelSpec {
                    stored: spec,
                    catalog_lane: None,
                    copy_digest: None,
                    worker_load_context: WorkerLoadContext::new(0),
                },
                state.model_cache.clone(),
                8192,
                None,
            )
            .err()
            .expect("feature-off worker must refuse");
            if name == "vulkan" {
                // This LOAD error can only arrive after protocol-v2 HELLO.
                // Device discovery must refuse before opening the absent package.
                assert!(
                    error.message.contains("vulkan_no_device"),
                    "{}: {error:?}",
                    entry.id
                );
            } else {
                assert_eq!(
                    error.code, "owned_cuda_unsupported",
                    "{}: {error:?}",
                    entry.id
                );
                assert!(
                    error
                        .message
                        .contains("owned-cuda floor refused before worker creation")
                        && error.message.contains("cuda_no_driver"),
                    "{}: {error:?}",
                    entry.id
                );
                assert!(
                    !serving.exists(),
                    "CUDA floor refusal must precede serving-worker spawn"
                );
            }
        }
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires original pinned HF snapshots; integrator must compare Linux and Windows output before merge"]
fn mint_release_catalog_fingerprints() {
    let hub =
        PathBuf::from(env::var_os("SYNAPSE_PINNED_HF_CACHE").expect("SYNAPSE_PINNED_HF_CACHE"));
    let (root, state) = isolated_catalog_state("mint-catalog-fingerprints", false);
    for entry in state.runtime.release_catalog.profiled_releases() {
        let file = &entry.backend_files("cuda")["tokenizer"];
        let tokenizer_path = hub.join(format!(
            "models--{}/snapshots/{}/{}",
            entry.upstream.hf_repo.replace('/', "--"),
            entry.upstream.revision,
            file.path,
        ));
        assert_eq!(
            fs::metadata(&tokenizer_path).unwrap().len(),
            file.size_bytes
        );
        assert_eq!(sha256_file(&tokenizer_path).unwrap(), file.sha256);
        let tokenizer = SanitizedTokenizer::from_file(
            &tokenizer_path,
            TokenizerConfig {
                max_tokens: usize::MAX,
            },
        )
        .unwrap();
        for name in ["cuda", "vulkan"] {
            let backend = entry.backend(name).unwrap();
            let profile_id = backend.profile.as_deref().unwrap();
            let profile = CatalogProfile::load(profile_id).unwrap();
            profile.validate_readout(&tokenizer).unwrap();
            // Fingerprints bind the converted package's declared checksum and
            // the real tokenizer, not a device or a worker transport. No model
            // conversion or GPU is needed to mint the cross-platform pins.
            let mut spec =
                catalog_profile_lane_spec(&state, entry, backend, profile_id, false).unwrap();
            spec.tokenizer_sanitized_digest = format!("sha256:{}", tokenizer.sanitized_sha256());
            let spec =
                normalize_catalog_model(spec, &InlineConfig::default(), &JobConfig::default())
                    .unwrap();
            println!("{} {}", spec.model_id, spec.fingerprint.0);
        }
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires original pinned HF snapshots; converts packages but does not run accelerators"]
fn catalog_original_snapshots_rebuild_ane_lane_pins() {
    let hub =
        PathBuf::from(env::var_os("SYNAPSE_PINNED_HF_CACHE").expect("SYNAPSE_PINNED_HF_CACHE"));
    let (root, state) = isolated_catalog_state("ane-real-specs", true);
    let packages = env::var_os("ANE_TEST_PACKAGES").map(PathBuf::from);
    fs::create_dir_all(state.model_cache.blob_path("placeholder").parent().unwrap()).unwrap();
    for id in [
        "gte-modernbert-base",
        "qwen3-embedding-0.6b",
        "qwen3-reranker-0.6b",
    ] {
        let entry = state.runtime.release_catalog.entry(id).unwrap();
        let backend = entry.backend("ane").unwrap();
        let snapshot = hub.join(format!(
            "models--{}/snapshots/{}",
            entry.upstream.hf_repo.replace('/', "--"),
            entry.upstream.revision
        ));
        for file in entry.backend_files("ane").values() {
            let original = snapshot.join(&file.path);
            assert_eq!(
                sha256_file(&original).unwrap(),
                file.sha256,
                "{id} {}",
                file.path
            );
            fs::hard_link(
                original.canonicalize().unwrap(),
                state.model_cache.blob_path(&file.sha256),
            )
            .unwrap();
        }
        let package_digest = CatalogProfile::load(backend.profile.as_deref().unwrap())
            .unwrap()
            .artifact_digest();
        if let Some(directory) = &packages {
            let package = directory.join(format!("{id}.safetensors"));
            if package.is_file() {
                assert_eq!(
                    sha256_file(&package).unwrap(),
                    package_digest.trim_start_matches("sha256:")
                );
                fs::copy(&package, state.model_cache.blob_path(&package_digest)).unwrap();
            }
        }
        let spec = catalog_lane_spec(&state, entry, backend, true).unwrap();
        // Save only converted weights whose SHA-256 matches the package
        // checksum in bench/parity/models.json. The later capacity test must
        // load those exact converted bytes, not weights from another model
        // revision or conversion method that could have different resource use.
        if let Some(directory) = &packages {
            fs::create_dir_all(directory).unwrap();
            fs::copy(
                state.model_cache.blob_path(&package_digest),
                directory.join(format!("{id}.safetensors")),
            )
            .unwrap();
        }
        assert_eq!(spec.fingerprint.0, backend.fingerprint, "{id}");
        // Compare catalog installation with a startup preload: a model loaded
        // from configuration before requests arrive. Hardware certification
        // uses that startup path, so both must produce the same fingerprint
        // and engine identity for the same weights and tokenizer.
        let preload: PreloadModelConfig = serde_json::from_value(json!({
            "model_id": spec.model_id, "engine": spec.engine, "profile": backend.profile,
            "task": spec.task, "pooling": spec.pooling, "normalize": spec.normalize,
            "model_path": state.model_cache.blob_path(&spec.artifact_digest),
            "tokenizer_path": state.model_cache.blob_path(&entry.backend_files("ane")["tokenizer"].sha256)
        })).unwrap();
        let rebuilt = build_preload_catalog_model(
            0,
            preload,
            &InlineConfig::default(),
            &JobConfig::default(),
        )
        .unwrap();
        assert_eq!(spec.fingerprint, rebuilt.fingerprint, "{id}");
        assert_eq!(spec.engine_identity, rebuilt.engine_identity, "{id}");
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

pub(super) fn isolated_catalog_state(label: &str, runnable: bool) -> (PathBuf, Arc<ModuleState>) {
    let (root, descriptor) = test_storage_descriptor(label);
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("catalog-test-os");
    store.observe_profile(&profile, 1, 1).unwrap();
    let mut state = test_module_state(store, profile);
    let inner = Arc::get_mut(&mut state).unwrap();
    inner.model_cache = Arc::new(ModelCache::new(root.join("cache")));
    let runtime = Arc::get_mut(&mut inner.runtime).unwrap();
    runtime.catalog.lock().unwrap().clear();
    // Recorded answers must not depend on the computer that runs the tests.
    runtime.battery.in_use = || None;
    runtime.backends.set_runnable(runnable.then_some("metal"));
    runtime
        .backends
        .set_observed("metal", json!({"physical_memory_bytes": 32_u64 << 30}));
    (root, state)
}

#[cfg(unix)]
#[test]
fn startup_catalog_lane_load_executes_environment_hard_link_without_preload() {
    let original = env::current_exe().unwrap();
    let built_dir = original.parent().unwrap().parent().unwrap();
    let source = test_binaries::built_binary("synapse-worker-timeout-mock");
    assert!(
        source.is_file(),
        "build synapse-worker-timeout-mock before module lib tests"
    );
    let scratch = built_dir.join(format!("synapse-env-worker-{}", std::process::id()));
    let executable = synapse_core::dev_binary::ckdev_binary_hard_link(&original, &scratch).unwrap();
    let mut command = synapse_core::without_launch_nonce(std::process::Command::new(executable));
    command.args([
        "--exact",
        "catalog_runtime_tests::startup_environment_worker_fixture",
        "--ignored",
        "--nocapture",
    ]);
    command.env("SYNAPSE_TEST_STARTUP_WORKER", source);
    for key in [
        "SYNAPSE_TEST_CATALOG",
        "SYNAPSE_TEST_RUNNABLE_BACKENDS",
        "SYNAPSE_TIMEOUT_WORKER_EMBED_DIMS",
        "SYNAPSE_TIMEOUT_WORKER_EMBED_N",
        "SYNAPSE_TIMEOUT_WORKER_NO_BUCKETS",
        "SYNAPSE_TIMEOUT_WORKER_BUCKETS",
        "SYNAPSE_TIMEOUT_WORKER_ABORT_ON_EMBED",
    ] {
        command.env_remove(key);
    }
    let output = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let _ = fs::remove_dir_all(scratch);
}

#[cfg(unix)]
#[test]
#[ignore = "run in an isolated process by startup_catalog_lane_load_executes_environment_hard_link_without_preload"]
fn startup_environment_worker_fixture() {
    use std::os::unix::fs::MetadataExt;
    assert!(ModuleConfig::default().preload_models.is_empty());
    let (root, state) = isolated_catalog_state("startup-env-worker", false);
    assert!(state.runtime.loaded_models().is_empty());
    let source = PathBuf::from(env::var_os("SYNAPSE_TEST_STARTUP_WORKER").unwrap());
    let aliases = source
        .parent()
        .unwrap()
        .join(format!("startup-worker-alias-{}", std::process::id()));
    let worker = synapse_core::dev_binary::ckdev_binary_hard_link(&source, &aliases).unwrap();
    let source_meta = fs::metadata(&source).unwrap();
    let alias_meta = fs::metadata(&worker).unwrap();
    assert_eq!(
        (source_meta.dev(), source_meta.ino()),
        (alias_meta.dev(), alias_meta.ino())
    );
    let log = root.join("worker-started");
    env::set_var("SYNAPSE_TIMEOUT_WORKER_START_LOG", &log);
    env::set_var(worker_binary_env_var("owned-vulkan"), &worker);
    let entry = state
        .runtime
        .release_catalog
        .entry("gte-modernbert-base")
        .unwrap();
    let backend = entry.backend("vulkan").unwrap();
    let mut spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
    assert!(spec.worker_bin.is_none());
    let fixture_dir = root.join("model");
    let fixture = catalog_test_model(&fixture_dir, &spec);
    spec.tokenizer_locator = ModelAssetLocator::LocalPath {
        path: fixture_dir.join("catalog-tokenizer.json"),
    };
    spec.tokenizer_sanitized_digest = format!("sha256:{}", fixture.tokenizer.sanitized_sha256());
    let package = fixture_dir.join("package.safetensors");
    fs::write(&package, b"mock worker does not interpret package bytes").unwrap();
    spec.model_locator = ModelAssetLocator::LocalPath { path: package };
    let runtime_dir = PathBuf::from("/tmp").join(format!("sew-{}", std::process::id()));
    spec.worker_runtime_dir = Some(runtime_dir.clone());
    drop(fixture);
    let model = load_catalog_model_blocking(
        CatalogAwareModelSpec {
            stored: spec,
            catalog_lane: None,
            copy_digest: None,
            worker_load_context: WorkerLoadContext::new(0),
        },
        state.model_cache.clone(),
        8192,
        None,
    )
    .unwrap();
    assert_eq!(model.model_id, "gte-modernbert-base-vulkan");
    let executed = PathBuf::from(fs::read_to_string(&log).unwrap())
        .canonicalize()
        .unwrap();
    assert_eq!(executed, worker.canonicalize().unwrap());
    drop(model);
    drop(state);
    fs::remove_dir_all(root).unwrap();
    fs::remove_dir_all(aliases).unwrap();
    fs::remove_dir_all(runtime_dir).unwrap();
}

#[test]
fn catalog_endpoint_and_asset_guards_reject_unpinned_network_io() {
    for value in [
        "https://example.org/a",
        "https://example.org?x=1",
        "https://user@example.org",
        "file:///tmp/models",
        "https://example.org#fragment",
    ] {
        assert!(validate_hf_endpoint(value).is_err(), "accepted {value}");
    }
    assert!(validate_hf_endpoint("http://127.0.0.1:1234").is_ok());
    let sha = "a".repeat(64);
    assert!(validate_resolved_asset(
        "https://elsewhere.org/model",
        None,
        "https://huggingface.co"
    )
    .is_err());
    assert!(validate_resolved_asset(
        "https://huggingface.co/repo/resolve/main/model",
        Some(&sha),
        "https://huggingface.co"
    )
    .is_err());
    assert!(validate_resolved_asset(
        "http://127.0.0.1:1234/repo/resolve/main/model",
        Some(&sha),
        "http://127.0.0.1:1234"
    )
    .is_err());
    assert!(validate_resolved_asset(
        "https://cdn.example.org/body",
        Some(&sha),
        "https://huggingface.co"
    )
    .is_ok());
    assert!(validate_resolved_asset("file:///tmp/model", None, "https://huggingface.co").is_ok());
    let url = huggingface_resolve_url(
        "http://127.0.0.1:1234",
        "owner/repo",
        &"a".repeat(40),
        "dir/a b.json",
    )
    .unwrap();
    assert_eq!(
        url,
        format!(
            "http://127.0.0.1:1234/owner/repo/resolve/{}/dir/a%20b.json",
            "a".repeat(40)
        )
    );
    assert!(
        huggingface_resolve_url("https://huggingface.co", "owner/repo", "main", "model").is_err()
    );
}

#[tokio::test]
async fn catalog_default_resolution_refuses_before_loading() {
    let (root, state) = isolated_catalog_state("default-resolution", true);
    let not_installed =
        resolve_serving_model(state.clone(), None, ModelTask::Embed, None, None, None)
            .await
            .err()
            .unwrap();
    assert_eq!(not_installed.code, "model_not_installed");
    assert_eq!(
        not_installed.details.unwrap()["catalog_id"],
        "qwen3-embedding-0.6b"
    );
    let mismatch = resolve_serving_model(
        state.clone(),
        Some("gte-modernbert-base"),
        ModelTask::Rerank,
        None,
        None,
        None,
    )
    .await
    .err()
    .unwrap();
    assert_eq!(mismatch.code, "invalid_request");
    let fingerprint = resolve_serving_model(
        state.clone(),
        Some("gte-modernbert-base"),
        ModelTask::Embed,
        Some(&"1".repeat(64)),
        None,
        None,
    )
    .await
    .err()
    .unwrap();
    assert_eq!(fingerprint.code, "substitution_rejected");
    let unknown = resolve_serving_model(
        state.clone(),
        Some("gte-modernbert-base-ane"),
        ModelTask::Embed,
        None,
        None,
        None,
    )
    .await
    .err()
    .unwrap();
    // The catalog declares gte-modernbert-base-ane, but this test runtime
    // advertises only Metal. A missing direct Neural Engine worker must
    // return backend_unavailable, not the unknown_model error for an
    // undeclared model or a fallback to Metal.
    assert_eq!(unknown.code, "backend_unavailable");
    assert!(state.runtime.catalog.lock().unwrap().is_empty());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_unavailable_backend_precedes_missing_install() {
    let (root, state) = isolated_catalog_state("unavailable-before-install", false);
    let error = select_catalog_lane(
        &state,
        Some("gte-modernbert-base-metal"),
        ModelTask::Embed,
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(
        error.code, "backend_unavailable",
        "backend refusal must precede missing installation"
    );
    let entry = state
        .runtime
        .release_catalog
        .entry("gte-modernbert-base")
        .unwrap();
    assert!(current_catalog_install(&state, entry, "metal")
        .unwrap()
        .is_none());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn catalog_load_rejects_fingerprint_mismatch_before_engine_invocation() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (root, mut state) = isolated_catalog_state("fingerprint-mismatch", true);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let backend_name = if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cuda"
    };
    let catalog_id = "fingerprint-mismatch-fixture";
    let bodies = std::sync::Arc::new(BTreeMap::from([
        ("model.safetensors".to_string(), b"test model bytes".to_vec()),
        (
            "tokenizer.json".to_string(),
            br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1},"unk_token":"[UNK]"}}"#.to_vec(),
        ),
        ("config.json".to_string(), b"{}".to_vec()),
    ]));
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.hf_endpoint = endpoint;
    runtime.backends.set_runnable([backend_name]);
    let entry = runtime
        .release_catalog
        .models
        .iter_mut()
        .find(|entry| entry.id == "gte-modernbert-base")
        .unwrap();
    entry.id = catalog_id.into();
    let backend = entry
        .backends
        .iter_mut()
        .find(|backend| backend.backend == backend_name)
        .unwrap();
    backend.profile = None;
    backend.fingerprint = "0".repeat(64);
    for file in &mut entry.files {
        file.backends = vec![backend_name.into()];
        let body = &bodies[&file.path];
        file.sha256 = sha256_hex(body);
        file.size_bytes = body.len() as u64;
    }
    let pinned_fingerprint = backend.fingerprint.clone();
    let lane = backend.lane_id(&entry.id);

    let server_bodies = bodies.clone();
    let server = tokio::spawn(async move {
        for _ in 0..server_bodies.len() {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffer = [0u8; 4096];
            let size = stream.read(&mut buffer).await.unwrap();
            let request = String::from_utf8_lossy(&buffer[..size]);
            let path = request
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|path| path.rsplit('/').next())
                .unwrap();
            let body = &server_bodies[path];
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            stream.write_all(body).await.unwrap();
        }
    });

    let accepted = response_result(
        models_download(
            state.clone(),
            json!({"catalog_id":catalog_id,"request_key":"fingerprint-mismatch"}),
        )
        .await,
        "models.download",
    );
    assert_eq!(accepted["state"], "queued");
    wait_for_committed_download(&state, accepted["job_id"].as_str().unwrap()).await;

    let load_attempts_path = root.join("catalog-load-attempts");
    let lane_env = "SYNAPSE_TEST_CATALOG_FAULT_LANE";
    let attempts_env = "SYNAPSE_TEST_CATALOG_LOAD_ATTEMPTS";
    let previous_lane = std::env::var_os(lane_env);
    let previous_attempts = std::env::var_os(attempts_env);
    std::env::set_var(lane_env, &lane);
    std::env::set_var(attempts_env, &load_attempts_path);
    let result = resolve_serving_model(
        state.clone(),
        Some(&lane),
        ModelTask::Embed,
        None,
        None,
        Some(5_000),
    )
    .await;
    let lane_state = model_slot_snapshot(&state.runtime, &lane).map(|slot| slot.state);
    let load_attempts = fs::read_to_string(&load_attempts_path).unwrap_or_default();
    if let Some(value) = previous_lane {
        std::env::set_var(lane_env, value);
    } else {
        std::env::remove_var(lane_env);
    }
    if let Some(value) = previous_attempts {
        std::env::set_var(attempts_env, value);
    } else {
        std::env::remove_var(attempts_env);
    }

    server.abort();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while Arc::strong_count(&state) > 1 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();

    assert!(
        load_attempts.is_empty(),
        "catalog engine load attempts should stay empty, got {load_attempts:?}"
    );
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("a mismatched catalog pin must refuse the lane"),
    };
    assert_eq!(error.code, "artifact_invalid", "{error:?}");
    let details = error.details.expect("fingerprint mismatch details");
    assert_eq!(details["expected_fingerprint"], pinned_fingerprint);
    let actual_fingerprint = details["actual_fingerprint"].as_str().unwrap();
    assert_eq!(actual_fingerprint.len(), 64);
    assert!(actual_fingerprint
        .bytes()
        .all(|byte| byte.is_ascii_hexdigit()));
    assert_ne!(actual_fingerprint, pinned_fingerprint);
    assert!(matches!(lane_state, Some(ModelRuntimeState::Failed(_))));
}

#[tokio::test]
async fn the_catalog_names_a_models_download_only_while_it_runs() {
    let (root, state) = isolated_catalog_state("running-download", true);
    let id = "gte-modernbert-base";
    let entry = state.runtime.release_catalog.entry(id).unwrap();
    let job = state
        .store
        .admit_download_job(&store::DownloadJobRequest {
            request_key: "running",
            request_digest: &catalog_request_digest(entry),
            module_generation: 1,
            params_json: &json!({}),
            now_ms: 1,
            result_retention_ttl_ms: 60_000,
            entry_complete: false,
            committed_reuse_ms: None,
        })
        .unwrap();
    let job_id = job.record().job_id.clone();
    let running = async || {
        let result = response_result(
            models_catalog(state.clone(), json!({})).await,
            "models.catalog",
        );
        let rows = result["models"].as_array().unwrap().clone();
        rows.into_iter()
            .filter(|row| row.get("download_job_id").is_some())
            .map(|row| (row["id"].clone(), row["download_job_id"].clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(running().await, [(json!(id), json!(job_id))]);
    let ended = response_result(
        models_download_cancel(state.clone(), json!({"job_id": job_id})).await,
        "models.download.cancel",
    );
    assert_eq!(ended["state"], "cancelled");
    assert!(running().await.is_empty());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn catalog_no_accelerator_lists_every_entry_and_refuses_accelerated_downloads() {
    let (root, state) = isolated_catalog_state("no-accelerator", false);
    let result = response_result(
        models_catalog(state.clone(), json!({})).await,
        "models.catalog",
    );
    let rows = result["models"].as_array().unwrap();
    assert_eq!(rows.len(), 9);
    let page = rows.iter().find(|row| row["task"] == "read_page").unwrap();
    assert_eq!(page["id"], "paddleocr-vl-1.8");
    assert!(page.get("preview").is_none());
    assert!(page["backends"]
        .as_array()
        .unwrap()
        .iter()
        .all(|backend| backend["runnable"] == false));
    for row in result["models"].as_array().unwrap() {
        let bytes = if row["id"] == "bekko-embedding-a25m" {
            171_363_826
        } else {
            0
        };
        assert_eq!(row["download_bytes"], bytes);
        assert_eq!(row["install_state"], "not_installed");
    }
    let result = response_result(
        models_download(state.clone(), json!({"catalog_id":"gte-modernbert-base"})).await,
        "models.download",
    );
    assert_eq!(result["error"]["code"], "backend_unavailable");
    let result = response_result(
        models_download(
            state.clone(),
            json!({"catalog_id":"gte-modernbert-base-ane"}),
        )
        .await,
        "models.download",
    );
    assert_eq!(result["error"]["code"], "invalid_request");
    let result = response_result(
        models_remove(state.clone(), json!({"catalog_id":"minilm"})).await,
        "models.remove",
    );
    assert_eq!(result["error"]["code"], "unknown_model");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_self_check_id_matches_the_runtime_key_for_all_seven_fields() {
    let (root, state) = isolated_catalog_state("self-check-pure-id", false);
    for entry in &state.runtime.release_catalog.models {
        for backend in &entry.backends {
            let (id, key) = catalog_self_check_key(&state, entry, backend).unwrap();
            let pure_id = catalog_self_check_id(
                key["catalog_id"].as_str().unwrap(),
                key["manifest_digest"].as_str().unwrap(),
                key["backend"].as_str().unwrap(),
                key["fingerprint"].as_str().unwrap(),
                &key["engine_identity"],
                key["os_build"].as_str().unwrap(),
                key["fixture_revision"].as_str().unwrap(),
            )
            .unwrap();
            assert_eq!(pure_id, id);
            assert_eq!(id, sha256_hex(catalog::jcs(&key).unwrap().as_bytes()));
            for field in [
                "catalog_id",
                "manifest_digest",
                "backend",
                "fingerprint",
                "engine_identity",
                "os_build",
                "fixture_revision",
            ] {
                let mut changed = key.clone();
                changed[field] = json!("different");
                assert_ne!(id, sha256_hex(catalog::jcs(&changed).unwrap().as_bytes()));
            }
        }
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_new_gpu_driver_gives_a_failed_model_a_new_check() {
    let (root, state) = isolated_catalog_state("self-check-driver", false);
    let entry = state
        .runtime
        .release_catalog
        .entry("gte-modernbert-base")
        .unwrap();
    let id = |backend: &str| {
        let backend = entry.backend(backend).unwrap();
        catalog_self_check_key(&state, entry, backend).unwrap().0
    };
    let state_of = |backend: &str| {
        let backend = entry.backend(backend).unwrap();
        catalog_self_check_projection(&state, entry, backend).unwrap()["state"].clone()
    };
    let install_driver = |release: &str| {
        for backend in ["cuda", "vulkan", "metal", "ane"] {
            state.runtime.backends.set_observed(
                backend,
                json!({"device_name": "Test GPU", "driver_version": release}),
            );
        }
    };
    let (metal, ane, unknown_driver) = (id("metal"), id("ane"), id("cuda"));
    state
        .runtime
        .backends
        .set_observed("cuda", json!({"driver_api": 13020}));
    assert_eq!(id("cuda"), unknown_driver);

    install_driver("580.1");
    let (check, key) =
        catalog_self_check_key(&state, entry, entry.backend("cuda").unwrap()).unwrap();
    assert_ne!(check, unknown_driver);
    let generation = catalog_check_generation(&state, &check, &key).unwrap();
    assert!(catalog_complete_check(&state, &check, generation, "failed", Some("wrong")).unwrap());
    assert_eq!(state_of("cuda"), "failed");
    install_driver("580.2");
    assert_eq!(state_of("cuda"), "pending");
    // Apple's drivers come with the operating system, which is in the key.
    assert_eq!((id("metal"), id("ane")), (metal, ane));

    let speech = state
        .runtime
        .release_catalog
        .entry("parakeet-tdt-0.6b-v3")
        .unwrap();
    let speech_id = || {
        let backend = speech.backend("vulkan").unwrap();
        catalog_self_check_key(&state, speech, backend).unwrap().0
    };
    let before = speech_id();
    install_driver("580.3");
    assert_ne!(speech_id(), before);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_small_vulkan_gpu_keeps_the_models_it_has_room_for() {
    let (root, state) = isolated_catalog_state("vulkan-small-gpu", false);
    state.runtime.backends.set_runnable(["vulkan"]);
    state.runtime.backends.set_observed(
        "vulkan",
        json!({"device_local_heaps":[1u64 << 30],"max_storage_buffer_range":u32::MAX}),
    );
    let refusal = |model: &str| {
        let entry = state.runtime.release_catalog.entry(model).unwrap();
        let backend = entry.backend("vulkan").unwrap();
        catalog_lane_backend_reason(
            &state.runtime,
            entry,
            backend,
            synapse_core::Platform::Linux,
        )
        .map(|refusal| refusal.code)
    };
    assert_eq!(refusal("gte-modernbert-base"), None);
    assert_eq!(refusal("qwen3-embedding-0.6b"), Some("device_below_floor"));
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_self_check_generation_fences_late_completion_and_projects_mirrors() {
    let (root, state) = isolated_catalog_state("self-check-generation", true);
    let entry = state
        .runtime
        .release_catalog
        .entry("gte-modernbert-base")
        .unwrap();
    let backend = &entry.backends[0];
    let (id, key) = catalog_self_check_key(&state, entry, backend).unwrap();
    let first = catalog_check_generation(&state, &id, &key).unwrap();
    assert!(catalog_complete_check(&state, &id, first, "pending", None).unwrap());
    assert!(!catalog_complete_check(&state, &id, first, "passed", None).unwrap());
    let second = catalog_check_generation(&state, &id, &key).unwrap();
    assert!(second > first);
    assert!(!catalog_complete_check(&state, &id, first, "passed", None).unwrap());
    assert!(
        catalog_complete_check(&state, &id, second, "failed", Some("numerical_mismatch")).unwrap()
    );
    let mut row = json!({"model_id":"gte-modernbert-base-metal"});
    catalog_list_row(&state, &mut row).unwrap();
    assert_eq!(row["certified"], false);
    assert_eq!(row["serving_admission"], "disabled");
    assert_eq!(row["serving_admission_reason"], "self_check_failed");
    assert_eq!(row["self_check"]["reason"], "numerical_mismatch");
    assert!(row["self_check"]["checked_at_ms"].as_u64().is_some());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// After an OS update the self-check key changes, so a lane that served
/// before reads `pending`. Startup must pick it up for revalidation (a
/// consumer gating on `certified` would never load it), but must not
/// auto-load a fresh install that never passed. A speech model is different: its
/// callers wait for the speed that only this check finds out.
#[test]
fn catalog_startup_revalidates_earlier_passes_and_measures_unmeasured_speech() {
    let (root, state) = isolated_catalog_state("revalidate-after-os-update", true);
    let selected = |state: &ModuleState| {
        catalog_lanes_needing_revalidation(state)
            .unwrap()
            .into_iter()
            .map(|(entry, backend)| backend.lane_id(&entry.id))
            .collect::<Vec<_>>()
    };
    for model in ["gte-modernbert-base", catalog::qwen_asr::MODEL] {
        let entry = state.runtime.release_catalog.entry(model).unwrap();
        let backend = entry.backend("metal").unwrap();
        state
            .store
            .sqlite()
            .with_conn_fenced(|tx| {
                tx.execute(
                    "INSERT INTO catalog_installs VALUES (?1,?2,?3)",
                    rusqlite::params![entry.id, entry.manifest_digest(), backend.backend],
                )?;
                Ok(())
            })
            .unwrap();
        assert_eq!(
            selected(&state),
            if entry.task == "transcribe" {
                vec![format!("{model}-metal")]
            } else {
                vec![] // It loads on its first use.
            }
        );
        let (id, key) = catalog_self_check_key(&state, entry, backend).unwrap();
        let mut old_key = key.clone();
        old_key["os_build"] = json!("previous-os-build");
        let old_id = format!("{id}-previous-os-build");
        let generation = catalog_check_generation(&state, &old_id, &old_key).unwrap();
        assert!(catalog_complete_check(&state, &old_id, generation, "passed", None).unwrap());
        assert_eq!(selected(&state), vec![format!("{model}-metal")]);
        let generation = catalog_check_generation(&state, &id, &key).unwrap();
        assert!(catalog_complete_check(&state, &id, generation, "passed", None).unwrap());
        if entry.task == "transcribe" {
            assert_eq!(selected(&state), vec![format!("{model}-metal")]);
            state
                .store
                .sqlite()
                .with_conn_fenced(|tx| {
                    tx.execute(
                        "UPDATE catalog_self_checks SET seconds_per_minute=1.5 WHERE check_id=?1",
                        [&id],
                    )?;
                    Ok(())
                })
                .unwrap();
        }
        assert!(selected(&state).is_empty());
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test(start_paused = true)]
async fn open_checks_are_repeated_with_growing_pauses() {
    let start = tokio::time::Instant::now();
    let mut answers = [
        Some(true),
        Some(true),
        Some(true),
        Some(true),
        Some(true),
        Some(false),
        Some(true),
        None,
    ]
    .into_iter();
    let mut minutes = Vec::new();
    repeat_while_open(|| {
        minutes.push(start.elapsed().as_secs() / 60);
        std::future::ready(answers.next().unwrap())
    })
    .await;
    // Pauses: 10, 20, 40, 80, then never more than 120; 10 again after a round
    // without an open lane.
    assert_eq!(minutes, [10, 30, 70, 150, 270, 390, 400, 420]);
}

/// Metal lanes of the reranker share one install, but each has its own check.
#[test]
fn a_passed_lane_does_not_revalidate_the_lane_that_shares_its_install() {
    let (root, state) = isolated_catalog_state("revalidate-shared-install", true);
    let entry = state
        .runtime
        .release_catalog
        .entry("gte-reranker-modernbert-base")
        .unwrap();
    crate::catalog_lane_tests::install_record(&state, entry, "metal");
    let f16 = entry.backend("metal-f16").unwrap();
    let f16v2 = entry.backend("metal-f16v2").unwrap();
    let selected = || {
        catalog_lanes_needing_revalidation(&state)
            .unwrap()
            .into_iter()
            .map(|(entry, backend)| backend.lane_id(&entry.id))
            .collect::<Vec<_>>()
    };
    for lane in [f16, f16v2] {
        let (id, mut old_key) = catalog_self_check_key(&state, entry, lane).unwrap();
        old_key["os_build"] = json!("previous-os-build");
        let old_id = format!("{id}-previous-os-build");
        let generation = catalog_check_generation(&state, &old_id, &old_key).unwrap();
        assert!(catalog_complete_check(&state, &old_id, generation, "passed", None).unwrap());
    }
    assert_eq!(
        selected(),
        [f16.lane_id(&entry.id), f16v2.lane_id(&entry.id)]
    );
    let (id, key) = catalog_self_check_key(&state, entry, f16).unwrap();
    let generation = catalog_check_generation(&state, &id, &key).unwrap();
    assert!(catalog_complete_check(&state, &id, generation, "passed", None).unwrap());
    assert_eq!(selected(), [f16v2.lane_id(&entry.id)]);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn catalog_download_streams_pinned_files_commits_and_reuses_without_network() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (root, mut state) = isolated_catalog_state("download-stream", true);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let body = b"catalog fixture bytes";
    let revision = "a".repeat(40);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.hf_endpoint = endpoint;
    let entry = runtime
        .release_catalog
        .models
        .iter_mut()
        .find(|e| e.id == "gte-modernbert-base")
        .unwrap();
    entry.upstream.revision = revision.clone();
    for file in &mut entry.files {
        file.sha256 = sha256_hex(body);
        file.size_bytes = body.len() as u64;
    }
    let requests = Arc::new(AtomicU64::new(0));
    let seen = requests.clone();
    let server = tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffer = [0u8; 4096];
            let size = stream.read(&mut buffer).await.unwrap();
            let request = String::from_utf8_lossy(&buffer[..size]);
            assert!(
                request.contains(&format!("/resolve/{revision}/")),
                "{request}"
            );
            seen.fetch_add(1, Ordering::SeqCst);
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            stream.write_all(body).await.unwrap();
        }
    });
    let accepted = response_result(
        models_download(
            state.clone(),
            json!({"catalog_id":"gte-modernbert-base","request_key":"first"}),
        )
        .await,
        "models.download",
    );
    assert_eq!(accepted["state"], "queued");
    let job = accepted["job_id"].as_str().unwrap();
    wait_for_committed_download(&state, job).await;
    assert_eq!(requests.load(Ordering::SeqCst), 1);
    let same = response_result(
        models_download(
            state.clone(),
            json!({"catalog_id":"gte-modernbert-base","request_key":"first"}),
        )
        .await,
        "models.download",
    );
    assert_eq!(same["job_id"], job);
    assert_eq!(same["state"], "committed");
    let status = response_result(
        model_status(state.clone(), json!({"job_id":job})).await,
        "model.status",
    );
    assert_eq!(
        status,
        json!({"job_id":job,"state":"committed","kind":"models.download"})
    );
    let removed = response_result(
        models_remove(state.clone(), json!({"catalog_id":"gte-modernbert-base"})).await,
        "models.remove",
    );
    assert_eq!(removed["freed_bytes"], body.len() as u64);
    assert_eq!(removed["removed_manifests"].as_array().unwrap().len(), 1);
    assert_eq!(requests.load(Ordering::SeqCst), 1);
    server.abort();
    // The detached download task still holds a state clone, and with it
    // the store connection, for a moment after the job reads committed.
    // Windows refuses to delete a directory with an open file, so wait
    // until this test holds the only reference before removing it.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while Arc::strong_count(&state) > 1 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "{} module-state references still held",
            Arc::strong_count(&state)
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
