use super::*;
use crate::catalog_lane_tests::install_record;
use crate::catalog_runtime_tests::isolated_catalog_state;
use crate::tests::response_result;
use synapse_core::Platform;

const PARAKEET: &str = "parakeet-tdt-0.6b-v3";
const QWEN: &str = "qwen3-asr-1.7b";
const GIB: u64 = 1 << 30;

fn mac(label: &str, memory: u64) -> (PathBuf, Arc<ModuleState>) {
    let (root, mut state) = isolated_catalog_state(label, true);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.certified_lanes = lane_certification::CertifiedLanes::for_os_arch("darwin-arm64");
    runtime.backends.add_runnable("ane");
    for backend in ["metal", "ane"] {
        runtime
            .backends
            .set_observed(backend, json!({"physical_memory_bytes": memory}));
    }
    (root, state)
}

#[test]
fn catalog_speech_mac_memory_floors_also_apply_to_download_admission() {
    let (root, state) = mac("small-speech-mac", 8 * GIB - 1);
    for id in [PARAKEET, QWEN] {
        let error = crate::catalog_downloads::admit_catalog_download(&state, id, None).unwrap_err();
        assert_eq!(error.code, "backend_unavailable");
        assert_eq!(
            error.details.unwrap()["backends"][0]["reason"],
            "device_below_floor"
        );
    }
    for (memory, runnable) in [(8 * GIB, [true, false]), (16 * GIB, [true, true])] {
        for backend in ["metal", "ane"] {
            state
                .runtime
                .backends
                .set_observed(backend, json!({"physical_memory_bytes": memory}));
        }
        for (id, runnable) in [PARAKEET, QWEN].into_iter().zip(runnable) {
            let entry = state.runtime.release_catalog.entry(id).unwrap();
            assert_eq!(
                speech_backend_for(&state.runtime, entry, Platform::MacOs).is_some(),
                runnable
            );
        }
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn models_catalog_speech_samples_v1_are_current() {
    /// Names a folder that gets the new samples, because the build server keeps
    /// the sources read-only.
    const REGENERATE: &str = "SYNAPSE_REGENERATE_MODELS_CATALOG_SPEECH_SAMPLES";
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/samples/models-catalog-speech-v1");
    for (name, memory, speeds) in [
        ("nothing-installed", 16 * GIB, false),
        ("both-installed-with-speeds", 16 * GIB, true),
        ("small-mac", 8 * GIB, false),
    ] {
        let (root, state) = mac(name, memory);
        if speeds {
            for (id, backend, millis) in [
                (PARAKEET, "metal", 541),
                (PARAKEET, "ane", 1430),
                (QWEN, "metal", 6720),
            ] {
                let entry = state.runtime.release_catalog.entry(id).unwrap();
                install_record(&state, entry, backend);
                let lane = catalog_transcribe_lane(entry, entry.backend(backend).unwrap()).unwrap();
                transcribe_self_check::ensure_direct_measured(
                    &state,
                    &lane,
                    || Ok(()),
                    || Ok(()),
                    |_| {},
                    |_, _, _| Ok((Duration::ZERO, None)),
                    |_| Some(Duration::from_millis(millis)),
                )
                .unwrap();
            }
            state
                .store
                .sqlite()
                .with_conn_fenced(|tx| {
                    tx.execute(
                        "UPDATE catalog_self_checks SET checked_at_ms=1700000000000",
                        [],
                    )?;
                    Ok(())
                })
                .unwrap();
        }
        let params = json!({"task":"transcribe"});
        let mut result = response_result(
            models_catalog_for(&state, params.clone(), Platform::MacOs),
            "models.catalog",
        );
        assert!(result["free_bytes"].as_u64().unwrap() > 0);
        result["free_bytes"] = json!(250_000_000_000_u64);
        assert_eq!(result["models"].as_array().unwrap().len(), 2);
        if memory == 8 * GIB {
            let qwen = &result["models"][1];
            crate::cause_baseline_tests::assert_causes(qwen, &["model_too_big"]);
            assert_eq!(qwen["causes"][0]["values"]["memory"], "computer");
            crate::cause_baseline_tests::assert_sample(
                "small-mac",
                "models.catalog",
                params.clone(),
                json!({"result":result}),
            );
        }
        if speeds {
            assert_eq!(result["models"][0]["seconds_per_minute"], json!(0.5));
            assert_eq!(
                result["models"][0]["backends"][1]["seconds_per_minute"],
                json!(1.4)
            );
            assert_eq!(result["models"][1]["seconds_per_minute"], json!(6.7));
        } else {
            assert!(result["models"][0].get("seconds_per_minute").is_none());
        }
        crate::cause_baseline_tests::strip_causes(&mut result);
        let sample = json!({"name":name,"request":{"method":"models.catalog","params":params},"response":{"result":result}});
        let bytes = serde_json::to_string_pretty(&sample).unwrap() + "\n";
        let path = dir.join(format!("{name}.json"));
        if let Some(folder) = env::var_os(REGENERATE) {
            fs::create_dir_all(&folder).unwrap();
            fs::write(Path::new(&folder).join(format!("{name}.json")), bytes).unwrap();
        } else {
            assert!(
                fs::read(&path).ok().as_deref() == Some(bytes.as_bytes()),
                "{} is missing or stale; rerun with {REGENERATE}=<folder>",
                path.display()
            );
        }
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }
}
