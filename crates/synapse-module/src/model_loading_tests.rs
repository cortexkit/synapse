#![cfg(test)]

use super::*;
#[cfg(target_os = "macos")]
use crate::certify_observations::snapshot as certify_worker_snapshot;

#[test]
#[cfg(unix)]
fn cold_ane_supervisor_uses_the_runtime_fixture_lock_path() {
    let (root, descriptor) = test_storage_descriptor("ane-runtime-lock-path");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("ane-runtime-lock-path-os");
    store.activate_profile(&profile, 1, 1000).unwrap();
    let state = test_module_state(store, profile);
    let path = runtime_ane_lock_path(&state.runtime).unwrap().to_path_buf();
    assert_eq!(
        path.parent().unwrap().canonicalize().unwrap(),
        root.canonicalize().unwrap()
    );
    assert!(state.runtime.ane_supervisor.lock().unwrap().is_none());
    let first = if cfg!(target_os = "macos") {
        direct_ane_supervisor(&state.runtime, "ane-direct-worker")
            .unwrap()
            .unwrap()
    } else {
        acquire_runtime_ane_supervisor(&state.runtime).unwrap()
    };
    assert!(
        worker_host::ane_residency::AneDirectLaneLock::acquire(&path).is_err(),
        "runtime acquisition must hold the configured fixture lock"
    );
    drop((first, state));
    let released = worker_host::ane_residency::AneDirectLaneLock::acquire(&path).unwrap();
    drop(released);
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[cfg(unix)]
fn unconfigured_ane_runtime_cannot_resolve_a_production_lock_in_tests() {
    let runtime = RuntimeState::from_catalog(ModuleConfig::default(), vec![]).unwrap();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runtime_ane_lock_path(
            &runtime
        )))
        .is_err(),
        "an unconfigured unit test must fail before resolving a production lock path"
    );
}

#[test]
fn stopped_ane_scheduler_maps_to_engine_crashed_with_the_lane_id() {
    let wire = ane_lane_error_to_wire(
        worker_host::ane_residency::AneResidencyError::SchedulerStopped,
        "lane-a",
    );
    assert_eq!(wire.code, "engine_crashed");
    assert_eq!(
        wire.details,
        Some(json!({"lane_id": "lane-a", "scheduler_stopped": true}))
    );
}

#[tokio::test]
#[cfg(target_os = "macos")]
async fn direct_ane_models_reuse_one_runtime_supervisor() {
    let runtime = RuntimeState::from_catalog(ModuleConfig::default(), vec![]).unwrap();
    *runtime.ane_supervisor.lock().unwrap() = Some(
        worker_host::ane_residency::AneResidencySupervisor::new(Default::default()),
    );
    assert!(direct_ane_supervisor(&runtime, "owned-metal")
        .unwrap()
        .is_none());
    let mut first = direct_ane_supervisor(&runtime, "ane-direct-worker")
        .unwrap()
        .unwrap();
    let second = direct_ane_supervisor(&runtime, "ane-direct-worker")
        .unwrap()
        .unwrap();
    assert!(second.observations().is_none());
    first.enable_observations();
    assert_eq!(second.observations(), Some((vec![], 0)));
    assert_eq!(certify_worker_snapshot(&runtime).await["admitted_count"], 0);
}

#[test]
fn ane_wire_errors_keep_resource_retry_and_uncertain_io_unsafe() {
    use worker_host::ane_residency::AneResidencyError;
    let wire = ane_residency_error_to_wire(AneResidencyError::WorkerErr {
        code: "ane_resources_exhausted".into(),
        msg: "hardware full".into(),
    });
    assert_eq!(wire.code, "ane_resources_exhausted");
    assert_eq!(wire.class, ErrorClass::Transient);
    assert_eq!(wire.retry_after_ms, Some(250));
    assert!(wire.safe_to_retry_same_request);
    let wire = ane_residency_error_to_wire(AneResidencyError::Channel(
        "partial inference response".into(),
    ));
    assert!(!wire.safe_to_retry_same_request);
    // Low temp space is environmental: freeing space makes a retry work.
    let wire = ane_residency_error_to_wire(AneResidencyError::WorkerErr {
        code: "ane_temp_space_low".into(),
        msg: "disk full".into(),
    });
    assert_eq!(wire.code, "ane_temp_space_low");
    assert_eq!(wire.class, ErrorClass::Transient);
    assert_eq!(wire.retry_after_ms, Some(250));
    assert!(wire.safe_to_retry_same_request);
}

/// Other kernels give other numbers, so a worker that announces them must not
/// serve under this module's fingerprint.
#[test]
#[cfg(unix)]
fn a_profile_lane_refuses_a_worker_with_other_kernels() {
    let mock = crate::test_binaries::built_binary("synapse-worker-timeout-mock");
    let runtime_dir = PathBuf::from("/tmp").join(format!("swk-{}", std::process::id()));
    let mut spec = catalog_fixture_config("gte-modernbert-base.owned-vulkan");
    spec.worker_runtime_dir = Some(runtime_dir.clone());
    let artifact = ValidatedArtifact {
        digest: spec.artifact_digest.clone(),
        format: spec.artifact_format.clone(),
    };
    let config = model_runtime_config(&spec, Path::new("package"), Path::new("cache"), 1);
    // The mock announces what these variables name. The host sets them to what
    // it expects, and `change` overrides one.
    let mut load = |change: &str| {
        let script = format!("#!/bin/sh\n{change}\nexec '{}' \"$@\"\n", mock.display());
        let worker = synapse_core::dev_binary::ckdev_script("ck-worker.sh", script.as_bytes());
        spec.worker_bin = Some(worker.unwrap());
        let context = WorkerLoadContext::new(0);
        load_worker_backend_blocking(&spec, &artifact, &config, context, None, None).map(drop)
    };
    load("").expect("a worker with the same kernels loads");
    for (change, code) in [
        (
            "export SYNAPSE_WORKER_EXPECTED_KERNEL_REVISION=older",
            "kernel_revision_mismatch",
        ),
        (
            "export SYNAPSE_WORKER_EXPECTED_MANIFEST_DIGEST=older",
            "manifest_mismatch",
        ),
    ] {
        let error = load(change).expect_err(code);
        assert!(error.message.contains(code), "{error:?}");
    }
    let _ = fs::remove_dir_all(runtime_dir);
}

#[test]
fn cuda_floor_probe_retains_child_failure_and_rejects_bad_json() {
    let mut failed = std::process::Command::new(if cfg!(windows) { "cmd.exe" } else { "sh" });
    if cfg!(windows) {
        failed.args(["/D", "/C", "echo driver unavailable 1>&2 & exit /b 7"]);
    } else {
        failed.args(["-c", "echo 'driver unavailable' >&2; exit 7"]);
    }
    let error = run_owned_cuda_probe(&mut failed, Duration::from_secs(2)).unwrap_err();
    assert!(error.contains("driver unavailable"), "{error}");
    assert!(error.contains("exited"), "{error}");
    let mut malformed = std::process::Command::new(if cfg!(windows) { "cmd.exe" } else { "sh" });
    if cfg!(windows) {
        malformed.args(["/D", "/C", "echo invalid-json"]);
    } else {
        malformed.args(["-c", "echo invalid-json"]);
    }
    let error = run_owned_cuda_probe(&mut malformed, Duration::from_secs(2)).unwrap_err();
    assert!(error.contains("invalid CUDA floor probe JSON"), "{error}");
}

#[test]
fn cuda_floor_probe_cache_is_keyed_per_worker_binary() {
    let header = if cfg!(windows) {
        "@echo off\r\n"
    } else {
        "#!/bin/sh\n"
    };
    let json = r#"{"status":"ok","code":null,"required":{},"observed":{"driver_api":13030,"compute_capability":{"major":8,"minor":9}}}"#;
    let success = if cfg!(windows) {
        format!("{header}echo {json}\r\n")
    } else {
        format!("{header}echo '{json}'\n")
    };
    let failure_script = format!(
        "{header}echo missing-library >&2\n{}\n",
        if cfg!(windows) { "exit /b 9" } else { "exit 9" }
    );
    let good_name = if cfg!(windows) {
        "ck-good.cmd"
    } else {
        "ck-good.sh"
    };
    let bad_name = if cfg!(windows) {
        "ck-bad.cmd"
    } else {
        "ck-bad.sh"
    };
    let good = synapse_core::dev_binary::ckdev_script(good_name, success.as_bytes()).unwrap();
    let bad = synapse_core::dev_binary::ckdev_script(bad_name, failure_script.as_bytes()).unwrap();

    // Restore bad's original failure script in case a previous run was interrupted
    if fs::read(&bad).ok().as_deref() != Some(failure_script.as_bytes()) {
        fs::write(&bad, &failure_script).unwrap();
    }

    let failure = owned_cuda_probe_floor(Some(&bad)).unwrap_err();
    assert!(failure.contains("missing-library"), "{failure}");
    let reading = owned_cuda_probe_floor(Some(&good)).unwrap();
    assert_eq!(
        (
            reading.driver_api,
            reading.compute_major,
            reading.compute_minor
        ),
        (13030, 8, 9)
    );
    // Failure caching is deliberate, but must not contaminate another worker.
    fs::write(&bad, &success).unwrap();
    assert_eq!(owned_cuda_probe_floor(Some(&bad)).unwrap_err(), failure);
    assert_eq!(
        owned_cuda_probe_floor(Some(&good)).unwrap().driver_api,
        13030
    );

    // Restore bad's script content so subsequent test runs reuse it without rewriting
    fs::write(&bad, &failure_script).unwrap();
}

#[test]
fn cuda_floor_probe_slow_worker_does_not_block_other_workers() {
    let root = std::env::temp_dir().join(format!(
        "synapse-probe-slow-{}-{}",
        std::process::id(),
        TEST_STATE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&root).unwrap();
    let ready = root.join("ready");
    let release = root.join("release");
    std::env::set_var("SYNAPSE_PROBE_SLOW_READY", &ready);
    std::env::set_var("SYNAPSE_PROBE_SLOW_RELEASE", &release);

    let json = r#"{"status":"ok","code":null,"required":{},"observed":{"driver_api":13030,"compute_capability":{"major":8,"minor":9}}}"#;
    let stalled = if cfg!(windows) {
        format!(
            "@echo off\r\necho ready > \"%SYNAPSE_PROBE_SLOW_READY%\"\r\n:wait\r\nif exist \"%SYNAPSE_PROBE_SLOW_RELEASE%\" goto done\r\nping -n 2 127.0.0.1 >nul\r\ngoto wait\r\n:done\r\necho {json}\r\n"
        )
    } else {
        format!(
            "#!/bin/sh\nprintf ready > \"$SYNAPSE_PROBE_SLOW_READY\"\nwhile [ ! -f \"$SYNAPSE_PROBE_SLOW_RELEASE\" ]; do sleep 0.05; done\necho '{json}'\n"
        )
    };
    let success = if cfg!(windows) {
        format!("@echo off\r\necho {json}\r\n")
    } else {
        format!("#!/bin/sh\necho '{json}'\n")
    };
    let slow_name = if cfg!(windows) {
        "ck-slow.cmd"
    } else {
        "ck-slow.sh"
    };
    let quick_name = if cfg!(windows) {
        "ck-quick.cmd"
    } else {
        "ck-quick.sh"
    };
    let slow = synapse_core::dev_binary::ckdev_script(slow_name, stalled.as_bytes()).unwrap();
    let quick = synapse_core::dev_binary::ckdev_script(quick_name, success.as_bytes()).unwrap();

    let stalled = std::thread::spawn(move || owned_cuda_probe_floor(Some(&slow)));
    let ready_deadline = Instant::now() + Duration::from_secs(3);
    while !ready.exists() && Instant::now() < ready_deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let confirmed_ready = ready.exists();
    let (tx, rx) = std::sync::mpsc::channel();
    let other = std::thread::spawn(move || {
        let _ = tx.send(owned_cuda_probe_floor(Some(&quick)));
    });
    // The quick probe must finish while the first worker is still blocked.
    let result = rx.recv_timeout(Duration::from_secs(3));
    fs::write(&release, "release").unwrap();
    let stalled_result = stalled.join().unwrap();
    other.join().unwrap();
    assert!(confirmed_ready, "stalled worker did not signal readiness");
    assert_eq!(stalled_result.unwrap().driver_api, 13030);
    assert_eq!(
        result
            .expect("unrelated probe blocked behind stalled worker")
            .unwrap()
            .driver_api,
        13030
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "requires a staged CUDA worker and supported GPU; run explicitly"]
fn cuda_floor_probe_matches_real_worker_binary_output() {
    let worker = env::var_os("SYNAPSE_TEST_CUDA_WORKER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/release")
                .join(if cfg!(windows) {
                    "ck-synapse-worker-cuda.exe"
                } else {
                    "ck-synapse-worker-cuda"
                })
        });
    assert!(
        worker.is_file(),
        "stage CUDA worker at {}",
        worker.display()
    );
    let scratch = env::temp_dir().join(format!("synapse-cuda-floor-{}", std::process::id()));
    let worker = synapse_core::dev_binary::ckdev_binary(worker, &scratch).unwrap();
    let reading = run_owned_cuda_probe(
        std::process::Command::new(&worker).arg("--probe-floor"),
        Duration::from_secs(10),
    )
    .expect("real worker probe");
    assert!(reading.driver_api >= synapse_core::OWNED_CUDA_MINIMUM_DRIVER_API);
    assert!(
        reading.compute_major as f32 + reading.compute_minor as f32 / 10.0
            >= synapse_core::OWNED_CUDA_MINIMUM_DEVICE_CC
    );
}

#[test]
fn cuda_floor_failure_evidence_preserves_stderr_without_fabricating_hardware() {
    let unavailable = CudaFloorDecision::Unsupported {
        reason: synapse_core::CudaUnsupportedReason::HardwareUnavailable,
        observed: None,
    };
    let observed = floor_observed_with_probe_error(&unavailable, Some("CUDA driver unavailable"));
    assert_eq!(observed["probe_stderr"], "CUDA driver unavailable");
    assert!(observed.get("driver_api").is_none());
    let below_floor = evaluate_cuda_floor(11000, 8, 9, None);
    let observed = floor_observed_with_probe_error(&below_floor, Some("stale error"));
    assert_eq!(observed["driver_api"], 11000);
    assert!(observed.get("probe_stderr").is_none());
}

#[tokio::test(start_paused = true)]
async fn model_load_wait_timeout_fires_for_never_notified_slot() {
    let runtime = RuntimeState::from_catalog(ModuleConfig::default(), vec![stuck_model_spec()])
        .expect("test runtime should initialize");
    runtime
        .catalog
        .lock()
        .expect("catalog lock")
        .get_mut("stuck-model")
        .expect("stuck model is registered")
        .state = ModelRuntimeState::Loading;

    let start = tokio::time::Instant::now();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(20);
    let error = match wait_for_model_loaded(&runtime, "stuck-model", deadline, 20).await {
        Ok(_) => panic!("a never-notified loading slot must time out"),
        Err(error) => error,
    };
    let elapsed = start.elapsed();
    assert_eq!(error.code, "model_loading");
    assert_eq!(error.class, ErrorClass::Transient);
    assert!(
        (Duration::from_millis(10)..=Duration::from_millis(500)).contains(&elapsed),
        "model-load timeout fired outside its bound: {elapsed:?}"
    );

    let zero_start = tokio::time::Instant::now();
    let zero_error = match wait_for_model_loaded(
        &runtime,
        "stuck-model",
        tokio::time::Instant::now(),
        0,
    )
    .await
    {
        Ok(_) => panic!("a zero deadline must still reject the stuck slot"),
        Err(error) => error,
    };
    assert_eq!(zero_error.code, "model_loading");
    assert!(
        zero_start.elapsed() <= Duration::from_millis(500),
        "zero-deadline model-load timeout took too long: {:?}",
        zero_start.elapsed()
    );
}

#[test]
fn worker_binary_sibling_names_cover_every_worker_engine() {
    // Release archives unpack every binary at the archive root, so these
    // names are the sibling-resolution contract between the module and
    // the worker binaries it spawns.
    assert_eq!(
        worker_binary_file_name("llama"),
        Some("ck-synapse-worker-llama")
    );
    assert_eq!(
        worker_binary_file_name("owned-cuda"),
        Some("ck-synapse-worker-cuda")
    );
    assert_eq!(worker_binary_file_name("unknown-engine"), None);
}

#[test]
fn engine_load_failures_are_permanent_artifact_errors() {
    let error = engine_error_to_wire(EngineError {
        stage: EngineErrorStage::Load,
        risk_class: synapse_core::EngineRiskClass::AbortSafe,
        message: "missing tensor; tried classifier.weight".to_string(),
        retry_after_ms: None,
        safe_to_retry_same_request: false,
    });

    assert_eq!(error.code, "artifact_invalid");
    assert_eq!(error.class, ErrorClass::Permanent);
    assert_eq!(error.retry_after_ms, None);
    assert!(!error.safe_to_retry_same_request);
}

#[test]
fn transient_model_load_errors_always_include_retry_delay() {
    let explicit = transient_model_load_error("cache lease is contended");
    assert_eq!(explicit.class, ErrorClass::Transient);
    assert_eq!(explicit.retry_after_ms, Some(1_000));
    assert!(explicit.safe_to_retry_same_request);

    let normalized = WireOperationError::from_stable(
        StableError::model_loading(None),
        "model artifact is still downloading",
    );
    assert_eq!(normalized.class, ErrorClass::Transient);
    assert_eq!(
        normalized.retry_after_ms,
        Some(DEFAULT_TRANSIENT_RETRY_AFTER_MS)
    );
    assert!(normalized.safe_to_retry_same_request);
}

#[test]
fn owned_cuda_catalog_profile_survives_restore_and_assembles_package() {
    let scratch = std::env::temp_dir().join(format!(
        "synapse-owned-cuda-load-{}-{}",
        std::process::id(),
        TEST_STATE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&scratch).expect("create scratch dir");

    let model_src = scratch.join("model.safetensors");
    let tokenizer_src = scratch.join("tokenizer.json");
    let config_src = scratch.join("config.json");
    let header = br#"{"embedding.weight":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#;
    let mut model_bytes = (header.len() as u64).to_le_bytes().to_vec();
    model_bytes.extend_from_slice(header);
    model_bytes.extend_from_slice(&[0; 4]);
    std::fs::write(&model_src, &model_bytes).expect("write model");
    std::fs::write(&tokenizer_src, b"{}").expect("write tokenizer");
    std::fs::write(&config_src, b"{}").expect("write config");
    let model_digest = format!("sha256:{}", sha256_hex(&model_bytes));
    let config_digest = format!("sha256:{}", sha256_hex(b"{}"));
    let mut spec = catalog_fixture_config("qwen3-embedding-0.6b.owned-cuda");
    spec.artifact_format = "safetensors-package".into();
    assert_eq!(spec.engine, CUDA_WORKER_ENGINE);
    assert_eq!(spec.owned_family.as_deref(), Some("qwen3-0.6b"));
    assert_eq!(spec.owned_dtype.as_deref(), Some("f16"));
    assert_eq!(spec.owned_execution.as_deref(), Some("supervised"));

    // Restart round-trip: the stored row is re-read through
    // normalize_catalog_model and must rehydrate the same owned profile.
    let mut restored = normalize_catalog_model(
        spec.clone(),
        &InlineConfig::default(),
        &JobConfig::default(),
    )
    .expect("stored row must normalize");
    assert_eq!(restored.owned_family, spec.owned_family);
    assert_eq!(restored.owned_dtype, spec.owned_dtype);
    assert_eq!(restored.config_locator, spec.config_locator);
    assert_eq!(restored.artifact_format, "safetensors-package");
    assert_eq!(restored.fingerprint, spec.fingerprint);

    // An installed lane supplies the separate cached config file.
    restored.config_locator = Some(ModelAssetLocator::CacheDigest {
        digest: config_digest.clone(),
    });
    let rehydrated = stored_owned_profile(&restored)
        .expect("stored owned-cuda profile must rehydrate")
        .expect("owned-cuda row must yield a profile");
    assert_eq!(rehydrated.family, OwnedFamily::Qwen3);
    assert_eq!(rehydrated.dtype, OwnedDType::F16);
    assert_eq!(rehydrated.execution, "supervised");
    assert_eq!(
        rehydrated.config_locator,
        Some(ModelAssetLocator::CacheDigest {
            digest: config_digest.clone()
        })
    );
    // Terminal token policy: Qwen3 reserves one token.
    assert_eq!(
        owned_tokenizer_max_tokens(spec.max_tokens, Some(&rehydrated)),
        spec.max_tokens - 1
    );

    // The package the CUDA worker loads: assemble from the cache so the
    // engine sees a directory holding config.json + model.safetensors.
    let cache_root = scratch.join("cache");
    std::fs::create_dir_all(cache_root.join("blobs")).expect("create cache blobs");
    let model_cache = ModelCache::new(&cache_root);
    std::fs::write(model_cache.blob_path(&model_digest), &model_bytes).expect("stage model blob");
    std::fs::write(
        model_cache.blob_path(&config_digest),
        std::fs::read(&config_src).expect("read config"),
    )
    .expect("stage config blob");
    let package = assemble_owned_model_package(
        &restored,
        model_cache.blob_path(&model_digest).as_path(),
        &model_cache,
        &rehydrated,
        &hashed_copy,
    )
    .expect("owned-cuda package must assemble");
    assert!(package.is_dir(), "package must be a directory");
    assert!(package.join("config.json").is_file());
    assert!(package.join("model.safetensors").is_file());

    // resolve_model_root is the contract the CUDA engine enforces on the
    // effective path: a bare file resolves to its parent only when the
    // parent holds config.json, which the assembled package guarantees.
    let runtime_config = model_runtime_config(
        &restored,
        &package,
        model_cache.root(),
        DEFAULT_MICROLLM_MAX_TOKENS,
    );
    assert_eq!(
        runtime_config.values["model_path"],
        package.to_string_lossy()
    );
    assert_eq!(runtime_config.values["backend"], "cuda-ptx");
    assert_eq!(
        runtime_config.values["ptx_virtual_arch"],
        OWNED_CUDA_PTX_VIRTUAL_ARCH
    );

    let _ = std::fs::remove_dir_all(&scratch);
}
