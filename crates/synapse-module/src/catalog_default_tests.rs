use super::chosen_lane;
use crate::catalog_lane_tests::install_record;
use crate::catalog_runtime_tests::isolated_catalog_state;
use crate::*;

const GTE_EMBED: &str = "gte-modernbert-base";
const GTE_RERANK: &str = "gte-reranker-modernbert-base";
const GTE_RERANK_METAL_DEFAULT: &str = "gte-reranker-modernbert-base-metal-f16v2";
const QWEN_EMBED: &str = "qwen3-embedding-0.6b";
const QWEN_RERANK: &str = "qwen3-reranker-0.6b";

fn fixture(label: &str) -> (PathBuf, Arc<ModuleState>) {
    let (root, mut state) = isolated_catalog_state(label, true);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.certified_lanes = lane_certification::CertifiedLanes::for_os_arch("darwin-arm64");
    runtime.backends.add_runnable("ane");
    (root, state)
}

fn install(state: &ModuleState, model: &str, backend: &str) {
    let entry = state.runtime.release_catalog.entry(model).unwrap();
    assert!(entry.backend(backend).is_some());
    install_record(state, entry, backend);
}

#[tokio::test]
async fn the_model_list_says_whether_the_computer_runs_on_battery() {
    let (root, mut state) = fixture("on-battery");
    for (on_battery, member) in [
        ((|| Some(true)) as fn() -> Option<bool>, Some(json!(true))),
        (|| Some(false), Some(json!(false))),
        (|| None, None),
    ] {
        let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
        runtime.battery.in_use = on_battery;
        let answer: Value = serde_json::from_str(&list(state.clone()).await).unwrap();
        assert_eq!(answer["result"].get("on_battery"), member.as_ref());
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// Right after setup the first search often comes before the model has arrived.
#[test]
fn a_request_without_a_model_says_that_the_default_is_being_downloaded() {
    let (root, state) = fixture("omitted-model-downloading");
    let entry = state.runtime.release_catalog.entry(QWEN_EMBED).unwrap();
    state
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
    let refused = |task| {
        select_catalog_lane(&state, None, task, None, None)
            .map(|(entry, _)| entry.id)
            .unwrap_err()
    };
    let assert_causes = crate::cause_baseline_tests::assert_causes;
    let mut error = refused(ModelTask::Embed);
    assert_causes(error.details.as_ref().unwrap(), &["model_downloading"]);
    error.details.as_mut().unwrap()["download_job_id"] = json!("<job>");
    crate::cause_baseline_tests::assert_error_sample("search-downloading", "embed.query", &error);
    let error = refused(ModelTask::Rerank);
    assert_causes(error.details.as_ref().unwrap(), &["no_model_for_task"]);
    crate::cause_baseline_tests::assert_error_sample("ranking-no-model", "rerank.score", &error);
    drop(state);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn omitted_embed_model_uses_installed_runnable_lanes() {
    let (root, state) = fixture("omitted-embed-model");
    let resolve = |required, target| {
        select_catalog_lane(&state, None, ModelTask::Embed, required, target)
            .map(|(entry, backend)| (entry.id, backend.backend, backend.fingerprint))
    };
    let missing = resolve(None, None).unwrap_err();
    assert_eq!(missing.code, "model_not_installed");
    let details = missing.details.unwrap();
    crate::cause_baseline_tests::assert_causes(&details, &["no_model_for_task"]);
    assert_eq!(details["catalog_id"], QWEN_EMBED);
    assert_eq!(details["download_op"], "models.download");

    install(&state, GTE_EMBED, "metal");
    let mut stale = state
        .runtime
        .release_catalog
        .entry(QWEN_EMBED)
        .unwrap()
        .clone();
    stale.upstream.revision = "0".repeat(40);
    install_record(&state, &stale, "metal");
    let (model, backend, gte_fingerprint) = resolve(None, None).unwrap();
    assert_eq!((model.as_str(), backend.as_str()), (GTE_EMBED, "metal"));

    // Whether a Neural Engine pause would refuse the request for this fingerprint.
    let waits_for_pause = |required| {
        let lane = chosen_lane(&state, None, ModelTask::Embed, required, None)
            .unwrap()
            .unwrap();
        lane_pause::admit(&state.runtime, &lane).unwrap().is_some()
    };
    install(&state, QWEN_EMBED, "ane");
    let (model, backend, qwen_fingerprint) = resolve(None, None).unwrap();
    assert_eq!((model.as_str(), backend.as_str()), (QWEN_EMBED, "ane"));
    assert!(waits_for_pause(None));
    let (model, backend, _) = resolve(None, Some(&gte_fingerprint)).unwrap();
    assert_eq!((model.as_str(), backend.as_str()), (GTE_EMBED, "metal"));
    assert!(!waits_for_pause(Some(gte_fingerprint.as_str())));
    let not_installed = &state
        .runtime
        .release_catalog
        .entry(QWEN_EMBED)
        .unwrap()
        .backend("metal")
        .unwrap()
        .fingerprint;
    assert_eq!(
        resolve(Some(not_installed), None).unwrap_err().code,
        "substitution_rejected"
    );
    assert_eq!(
        resolve(Some(&gte_fingerprint), Some(&qwen_fingerprint))
            .unwrap_err()
            .code,
        "substitution_rejected"
    );

    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_named_model_uses_the_lane_that_is_installed() {
    let (root, state) = fixture("named-model-installed-lane");
    let backend = || {
        select_catalog_lane(&state, Some(QWEN_EMBED), ModelTask::Embed, None, None)
            .map(|(_, backend)| backend.backend)
    };
    let missing = backend().unwrap_err();
    assert_eq!(
        missing.details.unwrap()["lane_id"],
        "qwen3-embedding-0.6b-metal"
    );
    install(&state, QWEN_EMBED, "ane");
    assert_eq!(backend().unwrap(), "ane");
    install(&state, QWEN_EMBED, "metal");
    assert_eq!(backend().unwrap(), "metal");

    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn an_omitted_model_never_advises_a_download_this_machine_refuses() {
    for task in [ModelTask::Embed, ModelTask::Rerank] {
        let (root, state) = fixture("omitted-model-advice");
        let refusal = |backends: &[&str]| {
            state
                .runtime
                .backends
                .set_runnable(backends.iter().copied());
            select_catalog_lane(&state, None, task, None, None).unwrap_err()
        };
        let installable = refusal(&["metal"]);
        assert_eq!(installable.code, "model_not_installed");
        assert!(installable.details.unwrap()["lane_id"].is_string());

        let nothing_runs = refusal(&[]);
        if task == ModelTask::Embed {
            assert_eq!(nothing_runs.code, "model_not_installed");
            assert_eq!(
                nothing_runs.details.as_ref().unwrap()["lane_id"],
                "bekko-embedding-a25m-cpu"
            );
        } else {
            assert_eq!(nothing_runs.code, "backend_unavailable");
        }
        assert!(nothing_runs.details.unwrap()["catalog_id"].is_string());
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }
}

async fn list(state: Arc<ModuleState>) -> String {
    let outcome = dispatch_request(
        state,
        MethodEnvelope {
            method: "models.list".into(),
            params: json!({}),
        },
    )
    .await;
    let HandlerOutcome::Response(bytes) = outcome else {
        panic!("models.list must return a response");
    };
    String::from_utf8(bytes).unwrap()
}

#[tokio::test]
async fn models_for_many_languages_require_a_name_even_when_installed() {
    let (root, state) = fixture("many-languages-defaults");
    for (model, task, stable_default) in [
        ("bekko-embedding-a25m", ModelTask::Embed, QWEN_EMBED),
        ("mmbert-reranker-base", ModelTask::Rerank, GTE_RERANK),
    ] {
        install(&state, model, "metal");
        let lane = chosen_lane(&state, Some(model), task, None, None).unwrap();
        assert_eq!(lane, Some(format!("{model}-metal")));
        let missing = chosen_lane(&state, None, task, None, None).unwrap_err();
        assert_eq!(missing.code, "model_not_installed");
        assert_eq!(missing.details.unwrap()["catalog_id"], stable_default);
        let entry = state.runtime.release_catalog.entry(model).unwrap();
        let fingerprint = &entry.backend("metal").unwrap().fingerprint;
        let missing = chosen_lane(&state, None, task, Some(fingerprint), None).unwrap_err();
        assert_eq!(missing.code, "substitution_rejected");
    }
    let installed: Value = serde_json::from_str(&list(state.clone()).await).unwrap();
    let rows = installed["result"]["models"].as_array().unwrap();
    for id in ["bekko-embedding-a25m-metal", "mmbert-reranker-base-metal"] {
        let row = rows.iter().find(|row| row["model_id"] == id).unwrap();
        assert!(row.get("default_for_task").is_none());
        assert_eq!(row["suited_for"], json!(["text"]));
        assert!(row["languages"].as_array().unwrap().contains(&json!("tr")));
    }
    let rows = dispatch_request(
        state.clone(),
        MethodEnvelope {
            method: "models.catalog".into(),
            params: json!({}),
        },
    )
    .await;
    let catalog = crate::tests::response_result(rows, "models.catalog");
    let rows = catalog["models"].as_array().unwrap();
    for id in ["bekko-embedding-a25m", "mmbert-reranker-base", QWEN_EMBED] {
        let row = rows.iter().find(|row| row["id"] == id).unwrap();
        if id == QWEN_EMBED {
            assert!(row.get("suited_for").is_none());
        } else {
            assert_eq!(row["suited_for"], json!(["text"]));
            // The processor's lane of Bekko runs here, too, but isn't missing.
            assert_eq!(row["install_state"], "installed", "{id}");
        }
        if id == "bekko-embedding-a25m" {
            assert_eq!(row["download_bytes"], 492_945_504 + 34_363_442);
        }
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn models_list_marks_only_the_selected_lane_for_each_task() {
    let (root, state) = fixture("models-list-defaults");
    for (model, backend) in [
        (GTE_EMBED, "metal"),
        (QWEN_EMBED, "metal"),
        (QWEN_EMBED, "ane"),
        (GTE_RERANK, "metal"),
        (QWEN_RERANK, "ane"),
    ] {
        install(&state, model, backend);
    }
    let reply: Value = serde_json::from_str(&list(state.clone()).await).unwrap();
    let rows = reply["result"]["models"].as_array().expect("model rows");
    assert_eq!(rows.len(), 7);
    assert_eq!(
        rows.iter()
            .filter(|row| row.get("default_for_task").is_some())
            .count(),
        2
    );
    for (task, expected) in [
        (ModelTask::Embed, "qwen3-embedding-0.6b-metal"),
        (ModelTask::Rerank, GTE_RERANK_METAL_DEFAULT),
    ] {
        let (entry, backend) = select_catalog_lane(&state, None, task, None, None).unwrap();
        assert_eq!(backend.lane_id(&entry.id), expected);
        let row = rows.iter().find(|row| row["model_id"] == expected).unwrap();
        assert_eq!(row["default_for_task"], task.as_str());
        assert_eq!(row["fingerprints"], json!([backend.fingerprint]));
        assert_eq!(
            row.get("variant").and_then(Value::as_str),
            backend.variant.as_deref()
        );
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn models_list_default_samples_v1_are_current() {
    const REGENERATE: &str = "SYNAPSE_REGENERATE_MODELS_LIST_DEFAULT_SAMPLES";
    let regenerate = env::var(REGENERATE).as_deref() == Ok("1");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/samples/models-list-default-v1");
    let cases: [(&str, &[&str]); 3] = [
        ("both-tasks-marked", &[QWEN_EMBED, GTE_RERANK]),
        ("one-pair-installed", &[GTE_EMBED, GTE_RERANK]),
        ("nothing-installed", &[]),
    ];
    for (name, installed) in cases {
        let (root, state) = fixture(name);
        for model in installed {
            install(&state, model, "metal");
        }
        let response = list(state).await;
        let decoded: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(
            decoded["result"]["models"].as_array().unwrap().len(),
            installed.len() + 2 * usize::from(installed.contains(&GTE_RERANK))
        );
        let request = json!({"method":"models.list","params":{}});
        let bytes = format!(
            "{{\n  \"name\": \"{name}\",\n  \"request\": {request},\n  \"response\": {response}\n}}\n"
        );
        let path = dir.join(format!("{name}.json"));
        if regenerate {
            fs::write(&path, bytes).unwrap();
        } else {
            assert!(
                fs::read(&path).ok().as_deref() == Some(bytes.as_bytes()),
                "{} is missing or stale; rerun with {REGENERATE}=1",
                path.display()
            );
        }
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn metal_rerank_variant_reuses_install_but_has_exact_lane_and_fingerprint() {
    let (root, state) = fixture("metal-rerank-variant");
    install(&state, GTE_RERANK, "metal");
    let legacy_id = "gte-reranker-modernbert-base-metal";
    let f16_id = "gte-reranker-modernbert-base-metal-f16";
    let select =
        |name, fingerprint| select_catalog_lane(&state, name, ModelTask::Rerank, fingerprint, None);
    let (_, legacy) = select(Some(legacy_id), None).unwrap();
    let (_, f16) = select(Some(f16_id), None).unwrap();
    let (entry, preferred) = select(None, None).unwrap();
    assert_eq!(
        legacy.fingerprint,
        "f6c27197647b9d6302971dcda763d23391d5c7e7d45e78606e826bdf0bac4c4d"
    );
    assert_eq!(preferred.lane_id(&entry.id), GTE_RERANK_METAL_DEFAULT);
    assert_eq!(
        select(Some(GTE_RERANK), None).unwrap().1.fingerprint,
        preferred.fingerprint
    );
    assert_eq!(f16.lane_id(&entry.id), f16_id);
    assert_eq!(
        f16.fingerprint,
        "73d1b58a381d32fe38875d824b947b5f93312354db66e0e9ec9e7ac4dd30877f"
    );
    assert_ne!(preferred.fingerprint, legacy.fingerprint);
    assert_ne!(preferred.fingerprint, f16.fingerprint);
    assert_eq!(
        select(Some(GTE_RERANK_METAL_DEFAULT), Some(&f16.fingerprint))
            .unwrap_err()
            .code,
        "substitution_rejected"
    );
    assert_eq!(
        select(None, Some(&legacy.fingerprint))
            .unwrap()
            .1
            .fingerprint,
        legacy.fingerprint
    );
    assert_eq!(state.store.catalog_installs(GTE_RERANK).unwrap().len(), 1);

    let digests: Value = serde_json::from_str(include_str!(
        "../tests/fixtures/catalog-tokenizer-digests.json"
    ))
    .unwrap();
    let mut spec = catalog_lane_spec(&state, &entry, &preferred, false).unwrap();
    spec.tokenizer_sanitized_digest = digests[GTE_RERANK].as_str().unwrap().into();
    let spec =
        normalize_catalog_model(spec, &InlineConfig::default(), &JobConfig::default()).unwrap();
    assert_eq!(spec.model_id, GTE_RERANK_METAL_DEFAULT);
    assert_eq!(spec.engine_identity.build_flags["graph_revision"], "6");
    assert_eq!(
        spec.engine_identity.build_flags[PROJECTION_DTYPE_CONFIG_KEY],
        "f16"
    );
    assert_eq!(
        spec.engine_identity.build_flags[FUSED_ATTENTION_DTYPE_CONFIG_KEY],
        "f16"
    );
    assert_eq!(
        spec.engine_identity.build_flags["profile"],
        format!("{GTE_RERANK}.owned-metal-f16v2")
    );
    assert_eq!(spec.fingerprint.0, preferred.fingerprint);
    let runtime = model_runtime_config(&spec, Path::new("model"), Path::new("cache"), 0);
    assert_eq!(runtime.values[FUSED_ATTENTION_DTYPE_CONFIG_KEY], "f16");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
