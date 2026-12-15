#![cfg(test)]

use super::*;

use super::settings::{load_legacy_config, parse_module_config_json, SYNAPSE_CONFIG_PATH_ENV};

#[cfg(unix)]
#[path = "lane_pause_tests.rs"]
mod lane_pause_tests;
#[cfg(feature = "test-support")]
#[path = "tests/retired_engine_tests.rs"]
mod retired_engine_tests;

#[test]
fn readme_lists_every_workspace_production_crate() {
    // A document that lists a declared surface silently omits members
    // added after it was written. The enumeration source here is the workspace
    // manifest's member list - the same source Cargo builds from - so a new
    // production crate cannot ship without joining the README sentence
    // this test reads.
    const README: &str = include_str!("../../../README.md");
    const WORKSPACE_MANIFEST: &str = include_str!("../../../Cargo.toml");

    let unlisted = WORKSPACE_MANIFEST
        .lines()
        .filter_map(|line| {
            let member = line.trim().trim_matches(|c| c == '"' || c == ',');
            member
                .strip_prefix("crates/")
                .map(|crate_name| crate_name.to_owned())
        })
        .filter(|crate_name| !README.contains(&format!("`{crate_name}`")))
        .collect::<Vec<_>>();
    assert!(
        unlisted.is_empty(),
        "README production-crate list is missing workspace members: {unlisted:?}"
    );
}

fn stuck_model_spec() -> StoredModelConfig {
    StoredModelConfig {
        model_id: "stuck-model".to_string(),
        engine: LLAMA_ENGINE.to_string(),
        task: "embed".to_string(),
        artifact_digest: "artifact".to_string(),
        artifact_format: "gguf".to_string(),
        tokenizer_sanitized_digest: "tokenizer".to_string(),
        model_locator: ModelAssetLocator::LocalPath {
            path: PathBuf::from("/tmp/stuck-model.gguf"),
        },
        tokenizer_locator: ModelAssetLocator::LocalPath {
            path: PathBuf::from("/tmp/stuck-tokenizer.json"),
        },
        model_source_url: "file:///tmp/stuck-model.gguf".to_string(),
        tokenizer_source_url: "file:///tmp/stuck-tokenizer.json".to_string(),
        pooling: "mean".to_string(),
        normalize: true,
        max_tokens: 128,
        quant: "fp32".to_string(),
        pin: false,
        owned_family: None,
        owned_dtype: None,
        owned_execution: None,
        owned_attention_units: None,
        config_locator: None,
        extra_locators: Vec::new(),
        engine_identity: EngineIdentity {
            engine: LLAMA_ENGINE.to_string(),
            version: "test".to_string(),
            build_flags: BTreeMap::new(),
        },
        numeric_profile_id: synapse_core::NumericProfileId("test-profile".to_string()),
        fingerprint: Fingerprint("test-fingerprint".to_string()),
        worker_bin: None,
        worker_runtime_dir: None,
    }
}

static TEST_STATE_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(super) fn test_storage_descriptor(label: &str) -> (PathBuf, StorageDescriptor) {
    let root = std::env::temp_dir().join(format!(
        "synapse-module-{label}-{}-{}",
        std::process::id(),
        TEST_STATE_COUNTER.fetch_add(1, Ordering::Relaxed),
    ));
    let descriptor = StorageDescriptor {
        module_id: DEFAULT_MODULE_ID.to_string(),
        storage_namespace: "default".to_string(),
        isolation: Isolation::Module,
        backend: StorageBackend::Sqlite {
            path: root.join("store.db").to_string_lossy().to_string(),
        },
    };
    (root, descriptor)
}

pub(super) fn test_machine_profile(os_build: &str) -> MachineProfile {
    MachineProfile {
        os_build: os_build.to_string(),
        arch: "aarch64".to_string(),
        chip_model: "test-chip".to_string(),
        ram_class: "test-ram".to_string(),
        ane_subtype: None,
        engine_identities: Vec::new(),
    }
}

pub(super) fn test_module_state(
    store: Arc<SynapseStore>,
    profile: MachineProfile,
) -> Arc<ModuleState> {
    test_module_state_with_config(store, profile, ModuleConfig::default())
}

pub(super) fn response_result(outcome: HandlerOutcome, operation: &str) -> Value {
    let HandlerOutcome::Response(response) = outcome else {
        panic!("{operation} should return a response")
    };
    serde_json::from_slice::<Value>(&response).expect("operation response is JSON")["result"]
        .clone()
}

fn test_module_state_with_config(
    store: Arc<SynapseStore>,
    profile: MachineProfile,
    config: ModuleConfig,
) -> Arc<ModuleState> {
    let (machine_profile_hash, revisioned_machine_profile_hash) =
        module_state_machine_profile_hashes(&profile);
    let profile_activation_epoch = store
        .profile_state()
        .expect("test profile state reads")
        .profile_activation_epoch
        .expect("test profile is activated");
    let runtime = RuntimeState::from_catalog(config, vec![stuck_model_spec()])
        .expect("test runtime initializes");
    #[cfg(unix)]
    let runtime = {
        let mut runtime = runtime;
        // Cold loads and pause expiry must use the same per-store lock on
        // every test platform, including when no supervisor was installed.
        let database = store
            .sqlite()
            .with_conn(|conn| {
                Ok(PathBuf::from(
                    conn.path().expect("test store has a database file"),
                ))
            })
            .expect("test database path");
        let root = database
            .parent()
            .expect("test database has a fixture root")
            .to_path_buf();
        runtime.ane_lane_lock_path = Some(root.join("ane-direct.lock"));
        runtime.ane_lane_test_root = Some(root);
        runtime
    };
    let runtime = Arc::new(runtime);
    Arc::new(ModuleState {
        module_id: "synapse-test".to_string(),
        store,
        module_generation: 1,
        machine_profile: profile,
        machine_profile_hash: machine_profile_hash.clone(),
        legacy_machine_profile_hash: machine_profile_hash,
        revisioned_machine_profile_hash,
        profile_activation_epoch,
        runtime,
        model_cache: Arc::new(ModelCache::new(
            std::env::temp_dir().join("synapse-test-cache"),
        )),
    })
}

#[test]
fn supervised_launch_without_subc_module_id_is_refused() {
    let error = module_id_from_environment(|_| None, LaunchNonceState::Present)
        .expect_err("a supervised launch must provide its module id");
    assert!(matches!(error, ModuleError::Config(_)));
    assert!(error.to_string().contains(SUBC_MODULE_ID_ENV));

    // A nonce descriptor the daemon named but that could not be read still
    // marks a supervised launch; it must not fall through to the default id.
    let unreadable = module_id_from_environment(
        |_| None,
        LaunchNonceState::Unreadable("descriptor 3 is not open".to_string()),
    )
    .expect_err("an unreadable nonce descriptor is still a supervised launch");
    assert!(unreadable.to_string().contains(SUBC_MODULE_ID_ENV));
    assert!(unreadable.to_string().contains("descriptor 3 is not open"));

    let unsupervised = module_id_from_environment(|_| None, LaunchNonceState::Absent)
        .expect("an unsupervised development run keeps the default module id");
    assert_eq!(unsupervised, DEFAULT_MODULE_ID);

    let supervised = module_id_from_environment(
        |key| (key == SUBC_MODULE_ID_ENV).then(|| OsString::from("synapse-test")),
        LaunchNonceState::Present,
    )
    .expect("a supervised launch with its module id is accepted");
    assert_eq!(supervised, "synapse-test");
}

#[test]
fn stop_line_reason_names_how_the_connection_ended() {
    assert_eq!(
        connection_end_reason(Some(ConnectionEnd::Goodbye)),
        "goodbye"
    );
    assert_eq!(connection_end_reason(Some(ConnectionEnd::Eof)), "eof");
    assert_eq!(connection_end_reason(Some(ConnectionEnd::Reset)), "reset");
    assert_eq!(connection_end_reason(Some(ConnectionEnd::Closed)), "closed");
    assert_eq!(connection_end_reason(None), "unknown");
}

#[test]
#[cfg(not(windows))]
fn default_store_resolver_uses_xdg_then_home_data_directory() {
    let from_xdg =
        default_storage_descriptor_with_environment(DEFAULT_MODULE_ID, |key| match key {
            "XDG_DATA_HOME" => Some(OsString::from("/xdg-data")),
            "HOME" => Some(OsString::from("/home/operator")),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        from_xdg.backend,
        StorageBackend::Sqlite {
            path: "/xdg-data/cortexkit/synapse/store.db".to_string()
        }
    );

    let from_home = default_storage_descriptor_with_environment(DEFAULT_MODULE_ID, |key| {
        (key == "HOME").then(|| OsString::from("/home/operator"))
    })
    .unwrap();
    let StorageBackend::Sqlite { path } = &from_home.backend else {
        panic!("expected a sqlite backend, got {:?}", from_home.backend);
    };
    let components = Path::new(path)
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    let expected_tail = [
        "home",
        "operator",
        ".local",
        "share",
        "cortexkit",
        "synapse",
        "store.db",
    ];
    assert!(
        components.ends_with(
            &expected_tail
                .iter()
                .map(|segment| segment.to_string())
                .collect::<Vec<_>>()
        ),
        "unexpected store path components: {components:?}"
    );
}

#[cfg(windows)]
#[test]
fn default_store_resolver_uses_localappdata_not_home_or_xdg() {
    let descriptor =
        default_storage_descriptor_with_environment(DEFAULT_MODULE_ID, |key| match key {
            "LOCALAPPDATA" => Some(OsString::from(r"C:\native-data")),
            "HOME" => Some(OsString::from(r"D:\home")),
            "XDG_DATA_HOME" => Some(OsString::from(r"E:\xdg")),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        descriptor.backend,
        StorageBackend::Sqlite {
            path: sqlite_store_path(r"C:\native-data", DEFAULT_MODULE_ID),
        }
    );
}

#[test]
fn daemon_storage_takes_precedence_over_native_store_default() {
    let supplied = StorageDescriptor {
        module_id: DEFAULT_MODULE_ID.to_string(),
        storage_namespace: "daemon".to_string(),
        isolation: Isolation::Module,
        backend: StorageBackend::Sqlite {
            path: "daemon-selected-store.db".to_string(),
        },
    };
    let resolved = resolve_storage_descriptor(
        &Some(serde_json::to_value(&supplied).unwrap()),
        DEFAULT_MODULE_ID,
    )
    .unwrap();
    assert_eq!(resolved.module_id, supplied.module_id);
    assert_eq!(resolved.storage_namespace, supplied.storage_namespace);
    assert_eq!(resolved.backend, supplied.backend);
}

#[test]
fn xdg_config_home_is_read_before_home_and_unset_uses_home() {
    let root = std::env::temp_dir().join(format!(
        "synapse-module-config-home-{}-{}",
        std::process::id(),
        TEST_STATE_COUNTER.fetch_add(1, Ordering::Relaxed),
    ));
    let xdg_home = root.join("xdg");
    let home = root.join("home");
    let xdg_config = xdg_home.join("cortexkit").join("synapse.jsonc");
    let home_config = home.join(".config").join("cortexkit").join("synapse.jsonc");
    fs::create_dir_all(xdg_config.parent().expect("XDG config parent")).unwrap();
    fs::create_dir_all(home_config.parent().expect("HOME config parent")).unwrap();
    fs::write(&xdg_config, r#"{"cache_max_bytes": 111}"#).unwrap();
    fs::write(&home_config, r#"{"cache_max_bytes": 222}"#).unwrap();

    config_home_subprocess(Some(&xdg_home), Some(&home), "111");
    config_home_subprocess(None, Some(&home), "222");
    config_home_subprocess(Some(Path::new("")), Some(&home), "222");
    config_home_subprocess(None, None, "relative-error");
    fs::remove_dir_all(root).unwrap();
}

// The shared resolver reads process environment and has no injectable variant.
// Isolate its inputs in a child test process rather than racing parallel tests.
fn config_home_subprocess(xdg: Option<&Path>, home: Option<&Path>, expected: &str) {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command.args([
        "--exact",
        "tests::config_home_subprocess_probe",
        "--nocapture",
    ]);
    for key in [
        "XDG_CONFIG_HOME",
        "HOME",
        "APPDATA",
        "USERPROFILE",
        SYNAPSE_CONFIG_PATH_ENV,
    ] {
        command.env_remove(key);
    }
    if let Some(xdg) = xdg {
        command.env("XDG_CONFIG_HOME", xdg);
    }
    if let Some(home) = home {
        command.env("HOME", home);
    }
    let output = command
        .env("SYNAPSE_TEST_CONFIG_HOME_EXPECTED", expected)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
}

#[test]
fn config_home_subprocess_probe() {
    let Ok(expected) = std::env::var("SYNAPSE_TEST_CONFIG_HOME_EXPECTED") else {
        return;
    };
    let result = load_legacy_config();
    if expected == "relative-error" {
        let error = result.expect_err("relative config home must be refused");
        assert!(matches!(error, ModuleError::Config(_)));
        assert!(error.to_string().contains("XDG_CONFIG_HOME"));
        assert!(error.to_string().contains("relative"));
    } else {
        assert_eq!(
            result.unwrap().cache_max_bytes,
            expected.parse::<u64>().unwrap()
        );
    }
}

#[test]
fn relative_xdg_config_home_is_refused() {
    config_home_subprocess(
        Some(Path::new("relative-config")),
        Some(&std::env::temp_dir()),
        "relative-error",
    );
}

#[test]
fn module_config_rejects_unknown_fields() {
    let error = parse_module_config_json(r#"{ "typo_field": true }"#, "test")
        .expect_err("unknown fields should fail");
    assert!(matches!(error, ModuleError::Config(_)));
    assert!(error.to_string().contains("typo_field"));
}

#[test]
fn module_config_tight_packing_is_opt_in_and_has_no_other_knobs() {
    for input in ["{}", r#"{"ane_direct":{}}"#] {
        let config = parse_module_config_json(input, "test").unwrap();
        assert!(!config.ane_direct.tight_packing);
    }
    let config =
        parse_module_config_json(r#"{"ane_direct":{"tight_packing":true}}"#, "test").unwrap();
    assert!(config.ane_direct.tight_packing);
    assert!(parse_module_config_json(r#"{"ane_direct":{"tight_packing":1}}"#, "test",).is_err());
    assert!(parse_module_config_json(r#"{"ane_direct":{"width":256}}"#, "test",).is_err());
}

#[test]
fn remote_providers_removed_from_legacy_config() {
    for providers in ["[]", "null", "[{}]"] {
        let error =
            parse_module_config_json(&format!(r#"{{"remote_providers":{providers}}}"#), "test")
                .expect_err("remote provider configuration must fail closed");
        assert_eq!(
            error.to_string(),
            "config: remote_providers were removed; modules should call providers directly"
        );
    }
}

#[test]
fn free_form_preloads_removed_from_legacy_config() {
    for task in ["embed", "rerank"] {
        let contents = format!(
            r#"{{"preload_models":[{{"model_id":"removed-{task}","engine":"owned-metal","task":"{task}","model_path":"model","tokenizer_path":"tokenizer"}}]}}"#
        );
        let error = parse_module_config_json(&contents, "test")
            .expect_err("a free-form preload must fail closed");
        assert_eq!(error.to_string(), format!(
            "config: preload model_id 'removed-{task}': free-form preloads for embed and rerank were removed; specify a profile"
        ));
    }
    parse_module_config_json(r#"{"preload_models":[{"model_id":"llama-generation","engine":"llama","task":"generate","model_path":"model","tokenizer_path":"tokenizer"}]}"#, "test").expect("llama generation preload parses");
    let profiled = r#"{"preload_models":[{"engine":"owned-metal","profile":"kept-profile","model_path":"model","tokenizer_path":"tokenizer"}]}"#;
    parse_module_config_json(profiled, "test").expect("kept preload parses");
}

#[test]
fn owned_decode_generate_preloads_are_refused_by_model_id() {
    let config = json!({"preload_models": [{
        "model_id": "qwen3-0.6b-decode-q8",
        "engine": "owned-metal-decode",
        "task": "generate",
        "model_path": "missing.safetensors",
        "tokenizer_path": "missing.json",
        "quantizer_revision": "retired-setting"
    }]});
    let err = parse_module_config_json(&config.to_string(), "test").unwrap_err();
    assert_eq!(
        err.to_string(),
        "config: preload model_id 'qwen3-0.6b-decode-q8': owned decode serving was retired"
    );
}

#[test]
fn retired_owned_decode_keys_are_refused_by_name() {
    for key in ["grammar_enabled", "sidecar_spec", "decode_chain_k"] {
        let config = format!(r#"{{"{key}":null}}"#);
        let err = parse_module_config_json(&config, "test").unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("config: {key} was removed; owned decode serving was retired")
        );
    }
}

#[test]
fn alias_admin_removed_from_legacy_config() {
    for key in [
        "alias_admin_enabled",
        "dev_alias_admin",
        "enable_alias_admin",
    ] {
        let setting = format!(r#"{{"{key}":false}}"#);
        for contents in [setting.clone(), format!(r#"{{"dev":{setting}}}"#)] {
            let error = parse_module_config_json(&contents, "test")
                .expect_err("even a disabled retired key must fail closed");
            assert_eq!(error.to_string(), format!(
                "config: alias_admin_enabled was removed (found '{key}'); aliases are no longer supported"
            ));
        }
    }
}

#[test]
fn module_config_parses_log_settings() {
    let default =
        parse_module_config_json(r#"{}"#, "test").expect("default log config should parse");
    assert_eq!(default.log.perf_interval_secs, 0);
    assert_eq!(
        default.log.worker_forward_lines_per_sec,
        DEFAULT_WORKER_FORWARD_LINES_PER_SEC
    );

    let configured = parse_module_config_json(
        r#"{"log":{"perf_interval_secs":5,"worker_forward_lines_per_sec":12}}"#,
        "test",
    )
    .expect("log settings should parse");
    assert_eq!(configured.log.perf_interval_secs, 5);
    assert_eq!(configured.log.worker_forward_lines_per_sec, 12);

    let error = parse_module_config_json(r#"{"log":{"worker_forward_line_per_sec":12}}"#, "test")
        .expect_err("unknown log fields should fail");
    assert!(error.to_string().contains("worker_forward_line_per_sec"));
}

#[test]
fn module_config_parses_worker_load_timeout() {
    let default =
        parse_module_config_json(r#"{}"#, "test").expect("default worker config should parse");
    assert_eq!(
        default.worker.load_timeout_ms,
        DEFAULT_WORKER_LOAD_TIMEOUT_MS
    );

    let configured = parse_module_config_json(r#"{"worker":{"load_timeout_ms":240000}}"#, "test")
        .expect("worker load timeout should parse");
    assert_eq!(configured.worker.load_timeout_ms, 240_000);

    let error = parse_module_config_json(r#"{"worker":{"load_timeout_mss":240000}}"#, "test")
        .expect_err("unknown worker fields should fail");
    assert!(error.to_string().contains("load_timeout_mss"));
}

#[test]
fn module_config_parses_microllm_and_cache_fields() {
    let config = parse_module_config_json(
        r#"{
                "microllm_max_tokens": 128,
                "cache_max_bytes": 4096
            }"#,
        "test",
    )
    .expect("valid config");
    assert_eq!(config.microllm_max_tokens, 128);
    assert_eq!(config.cache_max_bytes, 4096);
}

#[test]
fn job_config_parses_split_ttls_and_rejects_legacy_alias() {
    let split = parse_module_config_json(
        r#"{
                "jobs": {
                    "execution_ttl_ms": 10,
                    "result_retention_ttl_ms": 20
                }
            }"#,
        "test",
    )
    .unwrap();
    assert_eq!(split.jobs.execution_ttl_ms, 10);
    assert_eq!(split.jobs.result_retention_ttl_ms, 20);

    // Pre-release rename, no compatibility surface: the old key must fail
    // loudly (deny_unknown_fields) instead of being silently accepted.
    let legacy = parse_module_config_json(r#"{"jobs":{"ttl_ms":40}}"#, "test");
    assert!(legacy.is_err(), "legacy ttl_ms key must be rejected");
    assert!(
        parse_module_config_json(r#"{"jobs":{"resume_deadline_ms":30}}"#, "test",).is_err(),
        "retired remote reauthentication deadline must be rejected"
    );
}

pub(super) fn catalog_fixture_config(id: &str) -> StoredModelConfig {
    let catalog = CatalogProfile::load(id).unwrap();
    let engine = catalog.typed.profiles[id].lane.engine();
    let preload: PreloadModelConfig = serde_json::from_value(json!({
        "engine": engine, "model_path": "package.safetensors", "tokenizer_path": "tokenizer.json"
    }))
    .unwrap();
    let pooling = match catalog.model()["grammar"]["pooling"].as_str().unwrap() {
        "cls" => WorkerPooling::Cls,
        "masked_mean" => WorkerPooling::Mean,
        "last_non_pad" => WorkerPooling::Last,
        _ => unreachable!(),
    };
    build_stored_model_config(
        id.into(),
        engine,
        if catalog.model()["operation"] == "embed" {
            ModelTask::Embed
        } else {
            ModelTask::Rerank
        },
        catalog.artifact_digest(),
        "safetensors".into(),
        "sha256:fixture-tokenizer".into(),
        ModelAssetLocator::LocalPath {
            path: "package.safetensors".into(),
        },
        ModelAssetLocator::LocalPath {
            path: "tokenizer.json".into(),
        },
        String::new(),
        String::new(),
        pooling,
        catalog.model()["output"]["normalization"] == "l2",
        8192,
        catalog.profile()["storage_dtype"].as_str().unwrap().into(),
        false,
        None,
        None,
        Vec::new(),
        Some(
            catalog
                .owned_config(preload.execution.as_deref(), preload.attention_units)
                .unwrap(),
        ),
        &InlineConfig::default(),
        &JobConfig::default(),
    )
    .unwrap()
}

pub(crate) fn catalog_test_model(dir: &Path, spec: &StoredModelConfig) -> Arc<EmbeddingModel> {
    use worker_host::{WorkerEngine, WorkerHostConfig};
    fs::create_dir_all(dir).unwrap();
    let tokenizer_path = dir.join("catalog-tokenizer.json");
    let mut tokenizer: Value = serde_json::from_str(r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"yes":9693,"no":2152},"unk_token":"[UNK]"}}"#).unwrap();
    let catalog = CatalogProfile::load(&spec.engine_identity.build_flags["profile"]).unwrap();
    if catalog.slug == "qwen3-reranker-0.6b" {
        for role in ["yes", "no"] {
            tokenizer["model"]["vocab"][role] =
                catalog.model()["grammar"]["readout"][role]["id"].clone();
        }
    }
    let occupied = tokenizer["model"]["vocab"]
        .as_object()
        .unwrap()
        .values()
        .map(|id| id.as_u64().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    for index in 0..=*occupied.last().unwrap() {
        if !occupied.contains(&index) {
            tokenizer["model"]["vocab"][format!("unused-{index}")] = json!(index);
        }
    }
    fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let worker = dir.join("must-not-start.sh");
    fs::write(
        &worker,
        format!(
            "#!/bin/sh\nprintf called > '{}'\nexit 1\n",
            dir.join("worker-called").display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let engine =
        WorkerEngine::new(WorkerHostConfig::new(worker, dir.join("worker-runtime"))).unwrap();
    let loaded = engine.insert_loaded_model_for_test("catalog-fixture".into(), 1, 8192, None);
    Arc::new(EmbeddingModel {
        model_id: spec.model_id.clone(),
        task: parse_model_task(Some(&spec.task), &spec.engine, &spec.model_id).unwrap(),
        loaded_model: loaded,
        backend: EmbedBackend::Worker(Arc::new(Mutex::new(engine))),
        tokenizer: SanitizedTokenizer::from_file(
            &tokenizer_path,
            TokenizerConfig {
                max_tokens: usize::MAX,
            },
        )
        .unwrap(),
        fingerprint: spec.fingerprint.clone(),
        engine_identity: spec.engine_identity.clone(),
        owned_tokenizer_policy: None,
    })
}

// Only the Unix-only catalog worker tests call this; gate it with them so
// Windows builds don't see it as dead code.
#[cfg(unix)]
pub(super) fn catalog_test_state(
    dir: &Path,
    descriptor: &StorageDescriptor,
    id: &str,
) -> Arc<ModuleState> {
    let store = Arc::new(SynapseStore::open(descriptor).unwrap());
    let profile = test_machine_profile("catalog-test-os");
    store.activate_profile(&profile, 1, 1000).unwrap();
    let state = test_module_state(store.clone(), profile.clone());
    let mut spec = catalog_fixture_config(id);
    spec.model_id = "catalog-sequence-test".into();
    let model = catalog_test_model(dir, &spec);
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
    state
}

fn make_test_tokenizer(dir: &Path, max_tokens: usize) -> SanitizedTokenizer {
    let path = dir.join("tokenizer.json");
    std::fs::write(
        &path,
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
    )
    .expect("write test tokenizer");
    SanitizedTokenizer::from_file(&path, TokenizerConfig { max_tokens })
        .expect("load test tokenizer")
}

#[path = "admission_tests.rs"]
mod admission_tests;
#[path = "ane_readiness_tests.rs"]
pub(super) mod ane_readiness_tests;
#[path = "catalog_config_tests.rs"]
mod catalog_config_tests;
#[path = "catalog_request_tests.rs"]
mod catalog_request_tests;
#[path = "certification_response_tests.rs"]
mod certification_response_tests;
#[path = "dispatch_tests.rs"]
mod dispatch_tests;
#[path = "embed_job_runtime_tests.rs"]
mod embed_job_runtime_tests;
#[path = "inference_params_tests.rs"]
mod inference_params_tests;
#[path = "model_cache_operations_tests.rs"]
mod model_cache_operations_tests;
#[path = "model_loading_tests.rs"]
mod model_loading_tests;
