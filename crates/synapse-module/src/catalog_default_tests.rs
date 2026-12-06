use crate::catalog_lane_tests::install_record;
use crate::catalog_runtime_tests::isolated_catalog_state;
use crate::*;

const GTE_EMBED: &str = "gte-modernbert-base";
const GTE_RERANK: &str = "gte-reranker-modernbert-base";
const QWEN_EMBED: &str = "qwen3-embedding-0.6b";
const QWEN_RERANK: &str = "qwen3-reranker-0.6b";

fn fixture(label: &str) -> (PathBuf, Arc<ModuleState>) {
    let (root, mut state) = isolated_catalog_state(label, true);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.runnable_backends.insert("ane".into());
    (root, state)
}

fn install(state: &ModuleState, model: &str, backend: &str) {
    let entry = state.runtime.release_catalog.entry(model).unwrap();
    assert!(entry.backend(backend).is_some());
    install_record(state, entry, backend);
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

    install(&state, QWEN_EMBED, "ane");
    let (model, backend, qwen_fingerprint) = resolve(None, None).unwrap();
    assert_eq!((model.as_str(), backend.as_str()), (QWEN_EMBED, "ane"));
    assert!(
        lane_pause::admit_request(&state, None, ModelTask::Embed, None, None)
            .unwrap()
            .is_some()
    );
    let (model, backend, _) = resolve(None, Some(&gte_fingerprint)).unwrap();
    assert_eq!((model.as_str(), backend.as_str()), (GTE_EMBED, "metal"));
    assert!(lane_pause::admit_request(
        &state,
        None,
        ModelTask::Embed,
        Some(&gte_fingerprint),
        None
    )
    .unwrap()
    .is_none());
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
    assert_eq!(rows.len(), 5);
    assert_eq!(
        rows.iter()
            .filter(|row| row.get("default_for_task").is_some())
            .count(),
        2
    );
    for (task, expected) in [
        (ModelTask::Embed, "qwen3-embedding-0.6b-metal"),
        (ModelTask::Rerank, "gte-reranker-modernbert-base-metal"),
    ] {
        let (entry, backend) = select_catalog_lane(&state, None, task, None, None).unwrap();
        assert_eq!(catalog::lane_id(&entry.id, &backend.backend), expected);
        let row = rows.iter().find(|row| row["model_id"] == expected).unwrap();
        assert_eq!(row["default_for_task"], task.as_str());
        assert_eq!(row["fingerprints"], json!([backend.fingerprint]));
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
            installed.len()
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
