use super::*;
use catalog_runtime_tests::isolated_catalog_state;
use request_tokenization::preflight_catalog_sequences;
use tests::response_result;

const SPEECH: &str = "parakeet-tdt-0.6b-v3";

pub(super) fn install_record(state: &ModuleState, entry: &catalog::CatalogEntry, backend: &str) {
    state
        .store
        .sqlite()
        .with_conn_fenced(|tx| {
            tx.execute(
                "INSERT INTO catalog_installs VALUES (?1,?2,?3)",
                rusqlite::params![entry.id, entry.manifest_digest(), backend],
            )?;
            Ok(())
        })
        .unwrap();
}

const GTE: &str = "gte-modernbert-base";

fn vulkan_lane(state: &ModuleState) -> (&catalog::CatalogEntry, &catalog::CatalogBackend) {
    let entry = state.runtime.release_catalog.entry(GTE).unwrap();
    (entry, entry.backend("vulkan").unwrap())
}

#[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
#[tokio::test]
async fn backend_causes_rank_exact_worker_refusals_without_changing_wire_reasons() {
    let (root, state) = isolated_catalog_state("backend-cause-order", false);
    state.runtime.backends.set_runnable([]);
    for (cuda, vulkan, code, old_reason) in [
        (
            "cuda_driver_mismatch",
            "vulkan_probe_failed:ERROR_UNKNOWN",
            "gpu_restart_needed",
            "probe_failed",
        ),
        (
            "cuda_driver_too_old",
            "vulkan_probe_failed:ERROR_UNKNOWN",
            "gpu_driver_old",
            "device_below_floor",
        ),
        (
            "cuda_runtime_missing",
            "vulkan_probe_failed:ERROR_UNKNOWN",
            "engine_part_missing",
            "runtime_missing",
        ),
        (
            "cuda_compute_capability_too_low",
            "vulkan_probe_failed:ERROR_UNKNOWN",
            "gpu_check_failed",
            "device_below_floor",
        ),
    ] {
        state.runtime.backends.set_refusals(BTreeMap::from([
            ("cuda".into(), catalog_probe::refusal(cuda)),
            ("vulkan".into(), catalog_probe::refusal(vulkan)),
        ]));
        let result = response_result(
            models_download(state.clone(), json!({"catalog_id":SPEECH})).await,
            "models.download",
        );
        assert_eq!(result["error"]["code"], "backend_unavailable");
        let details = &result["error"]["details"];
        crate::cause_baseline_tests::assert_causes(details, &[code]);
        let row = details["backends"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["backend"] == "cuda")
            .unwrap();
        assert_eq!(row["reason"], old_reason);
        let list = response_result(
            models_catalog(state.clone(), json!({"query":SPEECH})).await,
            "models.catalog",
        );
        crate::cause_baseline_tests::assert_causes(&list["models"][0], &[code]);
    }
    state.runtime.backends.add_runnable("vulkan");
    state.runtime.backends.set_observed(
        "vulkan",
        json!({"device_local_heaps":[u64::MAX],"max_storage_buffer_range":u64::MAX}),
    );
    let list = response_result(
        models_catalog(state.clone(), json!({"query":SPEECH})).await,
        "models.catalog",
    );
    let model = &list["models"][0];
    assert!(model["backends"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["runnable"] == true));
    assert!(model.get("causes").is_none());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

fn verified_vulkan_spec(state: &ModuleState) -> Result<StoredModelConfig, WireOperationError> {
    let (entry, backend) = vulkan_lane(state);
    let profile = backend.profile.as_deref().unwrap();
    catalog_profile_lane_spec(state, entry, backend, profile, true)
}

/// Notes that the package was found right, whatever it holds.
fn trust_package(state: &ModuleState, package: &Path) {
    let (entry, _) = vulkan_lane(state);
    let install = current_catalog_install(state, entry, "vulkan")
        .unwrap()
        .unwrap();
    let digest = package.file_name().unwrap().to_str().unwrap();
    let stamp = catalog_file_stamp(package).unwrap();
    state
        .store
        .record_catalog_derived_verification(&install, &format!("package/{digest}"), digest, &stamp)
        .unwrap();
}

/// An installed Vulkan lane without its download, with a trusted package that
/// isn't the pinned one. Whoever reads the package finds that out, and fails,
/// because it can't be converted again.
fn wrong_trusted_package(label: &str) -> (PathBuf, Arc<ModuleState>, PathBuf) {
    let (root, state) = isolated_catalog_state(label, false);
    let (entry, backend) = vulkan_lane(&state);
    install_record(&state, entry, "vulkan");
    let profile = CatalogProfile::load(backend.profile.as_deref().unwrap()).unwrap();
    let package = state.model_cache.blob_path(&profile.artifact_digest());
    fs::create_dir_all(package.parent().unwrap()).unwrap();
    fs::write(&package, b"not read").unwrap();
    let tokenizer = &entry.backend_files("vulkan")["tokenizer"].sha256;
    fs::write(
        state.model_cache.blob_path(tokenizer),
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
    )
    .unwrap();
    trust_package(&state, &package);
    (root, state, package)
}

/// A converted package has up to 2.5 GB, and a model can be loaded many times a
/// day, so an unchanged package is read once.
#[test]
fn a_converted_package_is_read_again_only_after_it_changed() {
    let (root, state, package) = wrong_trusted_package("converted-package-read");
    let digest = package.file_name().unwrap().to_str().unwrap();
    let spec = verified_vulkan_spec(&state).unwrap();
    assert_eq!(spec.artifact_digest, format!("sha256:{digest}"));

    fs::write(&package, b"changed since").unwrap();
    assert!(
        verified_vulkan_spec(&state).is_err(),
        "without its source, a wrong package can't be converted again"
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// A dying disk changes bytes, or loses them, without a new time on the file.
#[tokio::test]
async fn a_package_that_a_worker_could_not_load_is_read_again() {
    use worker_host::WorkerHostError;
    let (root, state, package) = wrong_trusted_package("distrusted-package");
    let spec = verified_vulkan_spec(&state).unwrap();
    let lane = spec.model_id.clone();
    register_runtime_catalog_model(&state.runtime, spec).unwrap();
    let load_fails_with = |error: WorkerHostError| {
        let error = error.to_engine_error(EngineErrorStage::Load);
        let error = worker_error_to_wire(error, Some(&lane));
        *state.runtime.injected_load_failure.lock().unwrap() = Some(error);
        load_catalog_model_task(state.clone(), lane.clone())
    };
    let full_gpu = WorkerHostError::DeviceMemoryExhausted {
        msg: "full".into(),
        admission: false,
    };
    assert!(load_fails_with(full_gpu).await.is_err());
    assert!(
        verified_vulkan_spec(&state).is_ok(),
        "a full GPU says nothing about the package"
    );

    let refused = WorkerHostError::WorkerErr {
        code: synapse_core::ERR_PACKAGE_DIGEST_MISMATCH.into(),
        msg: "wrong bytes".into(),
    };
    let died = WorkerHostError::EngineCrashed {
        stage: "load".into(),
        detail: "the worker ended".into(),
        stderr_tail: String::new(),
    };
    for error in [refused, died] {
        trust_package(&state, &package);
        assert!(verified_vulkan_spec(&state).is_ok());
        assert!(load_fails_with(error).await.is_err());
        let converting = verified_vulkan_spec(&state).unwrap_err();
        assert_eq!(converting.code, "artifact_invalid", "{converting:?}");
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// A folder in the package's place stands in for a file that can't be read.
#[test]
fn an_unreadable_package_is_converted_again() {
    let (root, state, package) = wrong_trusted_package("unreadable-package");
    fs::remove_file(&package).unwrap();
    fs::create_dir(&package).unwrap();
    assert!(hash_model_file(&package).is_err());
    // This permanent error comes from the conversion, which has no download to
    // read. The package's own read error would be the transient `model_loading`.
    let converting = verified_vulkan_spec(&state).unwrap_err();
    assert_eq!(converting.code, "artifact_invalid", "{converting:?}");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_transcribe_config_never_uses_an_embed_owned_family() {
    let (root, state) = isolated_catalog_state("speech-config", false);
    let entry = state.runtime.release_catalog.entry(SPEECH).unwrap();
    for backend in &entry.backends {
        let profile = CatalogProfile::load(backend.profile.as_deref().unwrap()).unwrap();
        let error = profile.owned_config(None, None).unwrap_err().to_string();
        assert!(
            error.contains(SPEECH) && error.contains("transcribe lane has no embed owned config")
        );
        let config = profile.transcribe_config().unwrap();
        assert_eq!(config.family, "parakeet-tdt");
        assert_eq!(config.max_encoder_frames, 7500);
        assert_eq!(config.dtype.as_str(), backend.dtype.as_deref().unwrap());
        assert_eq!(config.execution, backend.execution.as_deref().unwrap());
        let numeric = profile.transcribe_numeric_profile(&config);
        assert_eq!(numeric.engine, config.identity);
        assert_eq!(numeric.fingerprint().0, backend.fingerprint);
        assert_eq!(
            numeric.manifest_profile_digest.as_deref(),
            Some(profile.typed.digests.profiles[&profile.id].as_str())
        );
        assert_eq!(
            profile.typed.profile_digest(&profile.id).unwrap(),
            profile.typed.digests.profiles[&profile.id]
        );
        assert_eq!(
            numeric.sanitized_tokenizer_digest,
            profile.model()["tokenizer_digest"]
        );
        assert!(numeric.input_grammar.is_none() && numeric.prompt_template.is_none());
        assert_eq!(numeric.certified_shape.max_sequences, 1);
        assert_eq!(numeric.certified_shape.max_context_tokens, 7500);
        assert_eq!(numeric.certified_shape.max_batch_tokens, 7500);
        assert_eq!(numeric.certified_shape.max_micro_batch_tokens, 7500);
        let spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
        assert_eq!(spec.task, "transcribe");
        assert_eq!(spec.engine_identity, config.identity);
        assert_eq!(spec.fingerprint.0, backend.fingerprint);
        assert!(spec.owned_attention_units.is_none());
    }
    for id in [
        "gte-modernbert-base.owned-cuda",
        "gte-reranker-modernbert-base.owned-vulkan",
    ] {
        assert!(CatalogProfile::load(id)
            .unwrap()
            .transcribe_config()
            .unwrap_err()
            .to_string()
            .contains("has no transcribe config"));
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_certified_duration_does_not_change_lane_identity_or_installed_bytes() {
    let (root, state) = isolated_catalog_state("speech-cap-identities", false);
    let mut lanes = 0;
    for entry in state.runtime.release_catalog.profiled_releases() {
        let mut uncapped = entry.clone();
        for backend in &mut uncapped.backends {
            backend.certified_max_duration_ms = None;
        }
        assert_eq!(entry.manifest_digest(), uncapped.manifest_digest());
        for (backend, original) in entry.backends.iter().zip(&uncapped.backends) {
            if let Some(asr) = &backend.asr {
                assert_eq!(asr.fingerprint(backend), asr.fingerprint(original));
                lanes += 1;
                continue;
            }
            let capped = catalog_lane_spec(&state, entry, backend, false).unwrap();
            let original = catalog_lane_spec(&state, &uncapped, original, false).unwrap();
            assert_eq!(capped.numeric_profile_id, original.numeric_profile_id);
            assert_eq!(capped.fingerprint, original.fingerprint);
            lanes += 1;
        }
    }
    assert_eq!(lanes, 30);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_transcribe_lane_refuses_embed_and_rerank_before_token_length_checks() {
    let (root, state) = isolated_catalog_state("speech-task-refusal", false);
    let oversized = "a ".repeat(9000);
    for model in [
        SPEECH.to_string(),
        format!("{SPEECH}-metal"),
        format!("{SPEECH}-cuda"),
    ] {
        for query in [None, Some("query")] {
            let error =
                preflight_catalog_sequences(&state, Some(&model), None, None, query, &[&oversized])
                    .err()
                    .unwrap();
            assert_eq!(error.code, "invalid_request");
            assert_eq!(
                error.details.as_ref().unwrap()["catalog_task"],
                "transcribe"
            );
            assert!(!error.message.contains("sequence_too_long"));
        }
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn catalog_transcribe_list_and_catalog_publish_duration_not_token_advice() {
    let (root, state) = isolated_catalog_state("speech-audio-rows", true);
    state.runtime.backends.add_runnable("ane");
    let entry = state.runtime.release_catalog.entry(SPEECH).unwrap();
    install_record(&state, entry, "metal");
    install_record(&state, entry, "ane");
    let listed = models_list_payload(&state);
    let row = listed["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["model_id"] == format!("{SPEECH}-metal"))
        .unwrap();
    assert_eq!(row["max_duration_ms"], 600000);
    assert_eq!(row["self_check"]["state"], "pending");
    let ane = listed["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["model_id"] == format!("{SPEECH}-ane"))
        .unwrap();
    // Its engine is tested for less in one pass, but gets longer ones in pieces.
    assert_eq!(ane["max_duration_ms"], 600_000);
    for field in [
        "max_tokens",
        "max_tokens_source",
        "recommended_batch",
        "bucket_ladder",
        "dims",
        "pooling",
        "normalize",
        "attention_units",
    ] {
        assert!(row.get(field).is_none(), "{field}: {row}");
    }
    let catalog = response_result(
        models_catalog(state.clone(), json!({"task":"transcribe"})).await,
        "models.catalog",
    );
    let rows = catalog["models"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(catalog["catalog_revision"], 2);
    for row in rows
        .iter()
        .flat_map(|entry| entry["backends"].as_array().unwrap())
    {
        assert_eq!(row["max_duration_ms"], 600_000);
        for field in [
            "max_tokens",
            "attention_units",
            "pooling",
            "normalize",
            "dims",
            "recommended_batch",
        ] {
            assert!(row.get(field).is_none(), "{field}");
        }
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[cfg(not(target_os = "macos"))]
#[tokio::test]
async fn catalog_transcribe_fingerprint_mismatch_refuses_download_before_engine_invocation() {
    let (root, mut state) = isolated_catalog_state("speech-pin-refusal", false);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.backends.set_runnable(["cuda"]);
    runtime.backends.set_observed(
        "cuda",
        json!({"driver_api":13000,"compute_capability":{"major":7,"minor":5}}),
    );
    let entry = runtime
        .release_catalog
        .models
        .iter_mut()
        .find(|entry| entry.id == SPEECH)
        .unwrap();
    entry
        .backends
        .iter_mut()
        .find(|b| b.backend == "cuda")
        .unwrap()
        .fingerprint = "0".repeat(64);
    let result = response_result(
        models_download(state.clone(), json!({"catalog_id":SPEECH})).await,
        "models.download",
    );
    assert_eq!(result["error"]["code"], "artifact_invalid");
    assert_eq!(
        result["error"]["details"]["expected_fingerprint"],
        "0".repeat(64)
    );
    assert_ne!(
        result["error"]["details"]["actual_fingerprint"],
        "0".repeat(64)
    );
    assert!(state.runtime.catalog.lock().unwrap().is_empty());
    assert!(state
        .store
        .active_download_job(&catalog_request_digest(
            state.runtime.release_catalog.entry(SPEECH).unwrap()
        ))
        .unwrap()
        .is_none());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[cfg(not(target_os = "macos"))]
#[tokio::test]
async fn catalog_transcribe_vulkan_floor_refuses_download_and_hides_installed_lane() {
    let (root, mut state) = isolated_catalog_state("speech-vulkan-floor", false);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.backends.set_runnable(["vulkan"]);
    runtime.backends.set_observed(
        "vulkan",
        json!({"device_local_heaps":[3276015103u64],"max_storage_buffer_range":134217728}),
    );
    let entry = state.runtime.release_catalog.entry(SPEECH).unwrap();
    install_record(&state, entry, "vulkan");
    let result = response_result(
        models_download(state.clone(), json!({"catalog_id":SPEECH})).await,
        "models.download",
    );
    assert_eq!(result["error"]["code"], "backend_unavailable");
    let reasons = result["error"]["details"]["backends"].as_array().unwrap();
    let vulkan = reasons.iter().find(|r| r["backend"] == "vulkan").unwrap();
    assert_eq!(vulkan["reason"], "device_below_floor");
    assert!(vulkan["reason_details"]
        .as_str()
        .unwrap()
        .contains("3276015103"));
    let catalog = response_result(
        models_catalog(state.clone(), json!({"task":"transcribe"})).await,
        "models.catalog",
    );
    let backend = catalog["models"][0]["backends"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["backend"] == "vulkan")
        .unwrap();
    assert_eq!(backend["runnable"], false);
    assert_eq!(backend["reason"], "device_below_floor");
    let listed = models_list_payload(&state);
    assert!(listed["models"]
        .as_array()
        .unwrap()
        .iter()
        .all(|r| r["model_id"] != format!("{SPEECH}-vulkan")));
    let embed = state
        .runtime
        .release_catalog
        .entry("gte-modernbert-base")
        .unwrap();
    assert_eq!(
        catalog_lane_backend_reason(
            &state.runtime,
            embed,
            embed.backend("vulkan").unwrap(),
            synapse_core::Platform::current()
        )
        .map(|r| r.code),
        catalog_backend_reason(&state.runtime, "vulkan", synapse_core::Platform::current())
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// A laptop whose discrete GPU has room for the small models only: each model is
/// judged by the GPU that it would load on.
#[cfg(not(target_os = "macos"))]
#[tokio::test]
async fn each_model_is_offered_and_checked_for_the_gpu_it_would_load_on() {
    let (root, state) = isolated_catalog_state("a-gpu-per-model", false);
    let backends = &state.runtime.backends;
    backends.set_runnable(["vulkan"]);
    let install_driver = |integrated_driver: &str| {
        let gpu = |name: &str, driver: &str, bytes: u64| {
            json!({"device_name": name, "driver_version": driver,
                "device_local_heaps": [bytes], "max_storage_buffer_range": u32::MAX})
        };
        let discrete = gpu("Discrete", "1", 1 << 30);
        let integrated = gpu("Integrated", integrated_driver, 4 << 30);
        let entry = |code: Value, bytes: u64, observed: &Value| {
            json!({"code": code, "observed": observed, "required": {
                "min_device_local_bytes": bytes, "min_storage_buffer_range": 134_217_728}})
        };
        backends.set_answer(
            "vulkan",
            json!({"status": "ok", "code": null, "observed": integrated, "models": {
                "gte-modernbert-base": entry(Value::Null, 563_911_424, &discrete),
                "qwen3-embedding-0.6b": entry(Value::Null, 1_764_145_408, &integrated),
                SPEECH: entry(Value::Null, 3_276_015_104, &integrated),
                "qwen3-asr-1.7b":
                    entry(json!("vulkan_insufficient_memory"), 6_000_000_000, &discrete),
            }}),
        );
    };
    install_driver("1");

    let catalog = response_result(
        models_catalog(state.clone(), json!({"runnable_here": true})).await,
        "models.catalog",
    );
    let runnable: Vec<_> = catalog["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    assert!(runnable.contains(&SPEECH), "{runnable:?}");
    assert!(!runnable.contains(&"qwen3-asr-1.7b"), "{runnable:?}");
    let refused = response_result(
        models_download(state.clone(), json!({"catalog_id": "qwen3-asr-1.7b"})).await,
        "models.download",
    );
    assert_eq!(refused["error"]["code"], "backend_unavailable");
    let rows = refused["error"]["details"]["backends"].as_array().unwrap();
    let vulkan = rows.iter().find(|row| row["backend"] == "vulkan").unwrap();
    assert_eq!(vulkan["reason"], "device_below_floor");
    assert_eq!(
        vulkan["reason_details"],
        "device-local memory bytes 1073741824 below this lane's 6000000000 floor"
    );

    let check = |model: &str| {
        let entry = state.runtime.release_catalog.entry(model).unwrap();
        catalog_self_check_key(&state, entry, entry.backend("vulkan").unwrap())
            .unwrap()
            .0
    };
    let before = (check("gte-modernbert-base"), check("qwen3-embedding-0.6b"));
    install_driver("2");
    assert_eq!(check("gte-modernbert-base"), before.0);
    assert_ne!(check("qwen3-embedding-0.6b"), before.1);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_transcribe_floors_use_manifest_values_and_require_observations() {
    for lane in ["owned-cuda", "owned-vulkan"] {
        let profile = CatalogProfile::load(&format!("{SPEECH}.{lane}")).unwrap();
        let missing = profile_floor_reason(profile.profile(), &Value::Null).unwrap();
        assert_eq!(missing.code, "probe_failed");
        assert!(missing.details.contains("missing"));
    }
    let cuda = CatalogProfile::load(&format!("{SPEECH}.owned-cuda")).unwrap();
    for observed in [
        json!({"driver_api":12090,"compute_capability":{"major":7,"minor":5}}),
        json!({"driver_api":13000,"compute_capability":{"major":7,"minor":4}}),
    ] {
        assert_eq!(
            profile_floor_reason(cuda.profile(), &observed)
                .unwrap()
                .code,
            "device_below_floor"
        );
    }
    assert!(profile_floor_reason(
        cuda.profile(),
        &json!({"driver_api":13000,"compute_capability":{"major":8,"minor":0}})
    )
    .is_none());
    let vulkan = CatalogProfile::load(&format!("{SPEECH}.owned-vulkan")).unwrap();
    let refusal = profile_floor_reason(
        vulkan.profile(),
        &json!({"device_local_heaps":[3276015104u64],"max_storage_buffer_range":134217727}),
    )
    .unwrap();
    assert_eq!(refusal.code, "device_below_floor");
    assert!(refusal.details.contains("storage buffer range"));
}

#[tokio::test]
async fn catalog_transcribe_models_download_installs_checksum_pinned_files_without_inference() {
    let (root, mut state) = isolated_catalog_state("speech-download", true);
    let cache = state.model_cache.clone();
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    let entry = runtime
        .release_catalog
        .models
        .iter_mut()
        .find(|entry| entry.id == SPEECH)
        .unwrap();
    // Tiny checksum-pinned cache fixtures exercise download publication, not model execution.
    for file in &mut entry.files {
        let bytes = file.path.as_bytes();
        file.sha256 = sha256_hex(bytes);
        file.size_bytes = bytes.len() as u64;
        let path = cache.blob_path(&file.sha256);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }
    let result = response_result(
        models_download(state.clone(), json!({"catalog_id": SPEECH})).await,
        "models.download",
    );
    let job = result["job_id"].as_str().unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let record = state.store.get_job(job).unwrap().unwrap();
            assert!(
                !matches!(record.state.as_str(), "failed" | "cancelled"),
                "{record:?}"
            );
            if record.state == "committed" && Arc::strong_count(&state) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let entry = state.runtime.release_catalog.entry(SPEECH).unwrap();
    assert!(current_catalog_install(&state, entry, "metal")
        .unwrap()
        .is_some());
    let status = response_result(
        model_status(
            state.clone(),
            json!({"model_id": format!("{SPEECH}-metal")}),
        )
        .await,
        "model.status",
    );
    assert_eq!(status["task"], "transcribe");
    // The check in the background after the install found stand-ins for the files.
    assert_eq!(status["state"], "failed");
    assert_eq!(
        status["fingerprint"],
        entry.backend("metal").unwrap().fingerprint
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn unloading_a_speech_lane_answers_as_its_status_does() {
    let (root, state) = isolated_catalog_state("speech-unload", true);
    install_record(
        &state,
        state.runtime.release_catalog.entry(SPEECH).unwrap(),
        "metal",
    );
    let params = |lane: &str| json!({"model_id": format!("{SPEECH}-{lane}")});
    let unloaded = model_unload(state.clone(), params("metal")).await;
    let status = model_status(state.clone(), params("metal")).await;
    assert_eq!(
        response_result(unloaded, "model.unload"),
        response_result(status, "model.status")
    );
    // A reserved name that the catalog has no lane for.
    let id = json!({"model_id": format!("{}-ane", catalog::qwen_asr::MODEL)});
    let reply = response_result(model_unload(state.clone(), id).await, "model.unload");
    assert_eq!(reply["error"]["code"], "unknown_model");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// Both speech models serve from engines outside the model slots. Their rows
/// have the same shape, and their state is that of the engine.
#[tokio::test]
async fn both_speech_models_are_listed_with_the_state_of_their_engine() {
    const NAME_LIST: &str = catalog::qwen_asr::MODEL;
    let (root, state) = isolated_catalog_state("speech-inventory", true);
    let lanes = [SPEECH, NAME_LIST].map(|id| format!("{id}-metal"));
    let status = |lane: &str| model_status(state.clone(), json!({"model_id": lane}));
    let unknown = response_result(status(&lanes[1]).await, "model.status");
    assert_eq!(unknown["error"]["code"], "unknown_model");
    for id in [SPEECH, NAME_LIST] {
        let entry = state.runtime.release_catalog.entry(id).unwrap();
        install_record(&state, entry, "metal");
    }
    let row = |lane: &str| {
        let listed = models_list_payload(&state);
        let rows = listed["models"].as_array().expect("rows").clone();
        rows.into_iter()
            .find(|row| row["model_id"] == lane)
            .unwrap_or_else(|| panic!("{lane} is not listed"))
    };
    let fields = |row: &Value| row.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(fields(&row(&lanes[0])), fields(&row(&lanes[1])));
    for (lane, id) in lanes.iter().zip([SPEECH, NAME_LIST]) {
        let backend = state.runtime.release_catalog.entry(id).unwrap();
        let backend = backend.backend("metal").unwrap();
        let listed = row(lane);
        assert_eq!(listed["state"], "unloaded");
        assert_eq!(listed["fingerprints"], json!([backend.fingerprint]));
        assert_eq!(listed["max_duration_ms"], 600_000);
        assert_eq!(listed["self_check"]["state"], "pending");
        assert!(listed.get("max_tokens").is_none(), "{listed}");
        let answer = response_result(status(lane).await, "model.status");
        assert_eq!(
            answer,
            json!({
                "module_generation": state.module_generation, "model_id": lane,
                "fingerprint": backend.fingerprint, "state": "unloaded",
                "engine": backend.engine, "task": "transcribe",
            })
        );
        media_jobs::track_load(&state.runtime, lane, || {
            assert_eq!(row(lane)["state"], "loading");
            Ok(())
        })
        .unwrap();
        assert_eq!(row(lane)["state"], "ready");
        media_jobs::forget_engine(&state.runtime, lane);
        assert_eq!(row(lane)["state"], "unloaded");
        let failure = transient_model_load_error("no engine");
        let _ = media_jobs::track_load(&state.runtime, lane, || Err::<(), _>(failure.clone()));
        let answer = response_result(status(lane).await, "model.status");
        assert_eq!(answer["state"], "failed");
        assert_eq!(answer["error"], serde_json::to_value(&failure).unwrap());
    }
    let admission = response_result(admission_status(state.clone()).await, "admission.status");
    assert_eq!(admission["catalog_lanes"], 2);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
