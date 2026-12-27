use super::*;
use crate::tests::{
    response_result, test_machine_profile, test_module_state, test_storage_descriptor,
};
use cortexkit_store::StoreError;

fn replaced_state(label: &str) -> (PathBuf, Arc<ModuleState>) {
    let (root, descriptor) = test_storage_descriptor(label);
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("store.db"), [b'x'; 4096]).unwrap();
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("recovery-test");
    store.observe_profile(&profile, 1, 1).unwrap();
    let mut state = test_module_state(store, profile);
    let inner = Arc::get_mut(&mut state).unwrap();
    inner.model_cache = Arc::new(ModelCache::new(root.join("cache")));
    (root, state)
}

#[test]
fn the_hourly_check_exits_only_for_damage() {
    let start = Instant::now();
    let hour = Duration::from_secs(3600);
    let mut last_check = start;
    assert!(!hourly_check_due(
        &mut last_check,
        start + Duration::from_secs(3599)
    ));
    assert!(hourly_check_due(&mut last_check, start + hour));
    assert!(!hourly_check_due(
        &mut last_check,
        start + hour + Duration::from_secs(60)
    ));
    assert!(hourly_check_due(&mut last_check, start + hour * 2));
    assert!(should_exit(&StoreError::Damaged("not a database".into())));
    assert!(!should_exit(&StoreError::Backend(
        "database is locked".into()
    )));
    assert!(!should_exit(&StoreError::StorageFull(
        "disk is full".into()
    )));
}

#[tokio::test]
async fn the_replacement_finding_and_folder_go_after_seven_days() {
    let (root, state) = replaced_state("expire-kept-store");
    state.store.finish_model_rediscovery().unwrap();
    let kept = root.join("damaged-store");
    let time = state.store.replacement_time().unwrap().unwrap();
    let hour = Duration::from_secs(3600);
    let findings = || {
        response_result(
            diagnostics_findings::handle(&state, json!({"window_ms":1})),
            "diagnostics.findings",
        )
    };
    prune(&state, time + hour * 167);
    assert!(kept.is_dir());
    let finding = findings()["findings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["check"] == "store_replaced")
        .unwrap()
        .clone();
    assert_eq!(finding["severity"], "warn");
    crate::cause_baseline_tests::assert_causes(&finding, &["data_replaced"]);
    let mut sample = findings();
    sample["generated_at_ms"] = json!(1_700_000_000_000_u64);
    for row in sample["findings"].as_array_mut().unwrap() {
        row["first_seen_ms"] = json!(1_699_999_900_000_u64);
        row["last_seen_ms"] = json!(1_700_000_000_000_u64);
    }
    crate::cause_baseline_tests::assert_sample(
        "data-replaced",
        "diagnostics.findings",
        json!({"window_ms":1}),
        json!({"result":sample}),
    );
    assert_eq!(
        finding["first_seen_ms"],
        time.duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
    );
    diagnostics_findings::refresh(&state);
    let generation = || {
        state
            .store
            .sqlite()
            .with_read(|conn| {
                conn.query_row("SELECT findings_generation FROM findings_state", [], |r| {
                    r.get::<_, i64>(0)
                })
            })
            .unwrap()
    };
    let before = generation();

    prune(&state, time + hour * 168);
    assert!(!kept.exists());
    assert_eq!(findings()["findings"], json!([]));
    tokio::time::timeout(
        Duration::from_secs(1),
        state.runtime.findings_changed.notified(),
    )
    .await
    .unwrap();
    diagnostics_findings::refresh(&state);
    assert_eq!(generation(), before + 1);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn rediscovery_runs_a_normal_download_for_complete_cached_models_only() {
    let (root, mut state) = replaced_state("find-cached-models");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.hf_endpoint = endpoint;
    runtime.backends.set_runnable(Some("metal"));
    runtime
        .backends
        .set_observed("metal", json!({"physical_memory_bytes": 32_u64 << 30}));
    const COMPLETE: &str = "gte-modernbert-base";
    const MISSING: &str = "gte-reranker-modernbert-base";
    let bytes = b"complete cached model fixture";
    let digest = integrity::sha256_hex(bytes);
    for entry in &mut runtime.release_catalog.models {
        if [COMPLETE, MISSING].contains(&entry.id.as_str()) {
            for file in entry
                .files
                .iter_mut()
                .skip(usize::from(entry.id == MISSING))
            {
                file.sha256 = digest.clone();
                file.size_bytes = bytes.len() as u64;
            }
        }
    }
    let blob = state.model_cache.blob_path(&digest);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(blob, bytes).unwrap();

    rediscover_models(&state);
    assert!(!state.store.needs_model_rediscovery());
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        let jobs = state.store.sqlite().with_read(|conn| {
            let mut query = conn.prepare("SELECT json_extract(CAST(params_json AS TEXT), '$.catalog_id'), state FROM jobs WHERE kind='models.download'")?;
            let rows = query.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            rows.collect::<Result<Vec<_>, _>>()
        }).unwrap();
        assert_eq!(jobs.len(), 1, "the incomplete model must not start");
        assert_eq!(jobs[0].0, COMPLETE);
        if jobs[0].1 == "committed" && Arc::strong_count(&state) == 1 {
            break;
        }
        assert_ne!(jobs[0].1, "failed");
        assert!(Instant::now() < until, "download did not finish: {jobs:?}");
        tokio::select! {
            () = tokio::time::sleep(Duration::from_millis(10)) => {},
            _ = listener.accept() => panic!("a model discovery job used the network"),
        }
    }
    assert!(!state.store.catalog_installs(COMPLETE).unwrap().is_empty());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
