#![cfg(test)]

use super::*;

#[test]
fn a_held_cache_lease_is_reported_as_retryable_not_invalid() {
    // pin and gc serialize on one digest lease, so a pin refused for
    // contention is a timing failure, not a broken artifact. Reporting it
    // as artifact_invalid would tell the caller never to retry a blob that
    // is fine.
    let held = ModelCacheError::Lease(cortexkit_lease::LeaseError::Held {
        key: cortexkit_lease::LeaseKey::new("synapse", "model-cache", "digest"),
    });
    let wire = cache_error_to_wire(held);
    assert_eq!(wire.class, ErrorClass::Transient);
    assert!(
        wire.retry_after_ms.is_some(),
        "a transient refusal must carry a retry hint"
    );
    assert!(wire.safe_to_retry_same_request);

    let invalid = ModelCacheError::NotFound("digest".to_string());
    let wire = cache_error_to_wire(invalid);
    assert_eq!(
        wire.class,
        ErrorClass::Permanent,
        "non-lease cache errors keep the permanent classification"
    );
}

#[tokio::test]
async fn model_cache_gc_sweep_reclaims_store_freelist_when_blobs_deleted() {
    let (root, descriptor) = test_storage_descriptor("gc-reclaim");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("gc-reclaim-os");
    store.observe_profile(&profile, 10, 1).unwrap();

    // Seed store with > 64 MiB of data and then delete it to create freelist pages.
    store
        .sqlite()
        .with_conn(|conn| {
            conn.execute(
                "CREATE TABLE bloat_seed (id INTEGER PRIMARY KEY, data BLOB)",
                [],
            )?;
            let chunk = vec![0xfeu8; 1024 * 1024];
            let mut stmt = conn.prepare("INSERT INTO bloat_seed (data) VALUES (?1)")?;
            for _ in 0..66 {
                stmt.execute(rusqlite::params![&chunk])?;
            }
            drop(stmt);
            conn.execute("DELETE FROM bloat_seed", [])?;
            Ok(())
        })
        .unwrap();

    let freelist_before = store.freelist_count().unwrap();
    let page_count_before = store.page_count().unwrap();
    let page_size = store.page_size().unwrap();
    assert!(freelist_before * page_size >= RECLAIM_FREELIST_MIN_BYTES);
    assert!(freelist_before >= page_count_before / RECLAIM_FREELIST_PAGE_RATIO_DIVISOR);

    let cache_root = std::env::temp_dir().join(format!(
        "synapse-test-cache-gc-{}-{}",
        std::process::id(),
        TEST_STATE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let model_cache = Arc::new(ModelCache::new(&cache_root));
    std::fs::create_dir_all(&cache_root).unwrap();
    let blob_source = cache_root.join("test-blob.bin");
    let bytes = b"test-model-artifact-payload";
    std::fs::write(&blob_source, bytes).unwrap();
    model_cache
        .ingest_owned(synapse_core::OwnedCacheFile {
            path: &blob_source,
            digest: &hex::encode(Sha256::digest(bytes)),
            source_url: format!("file://{}", blob_source.display()),
            format: "bin".to_string(),
        })
        .expect("ingest test artifact into model cache");

    let (machine_profile_hash, revisioned_machine_profile_hash) =
        module_state_machine_profile_hashes(&profile);
    let profile_activation_epoch = store
        .profile_state()
        .expect("test profile state reads")
        .profile_activation_epoch
        .expect("test profile is activated");
    let module_config = ModuleConfig {
        cache_max_bytes: 0,
        ..ModuleConfig::default()
    };
    let runtime = Arc::new(
        RuntimeState::from_catalog(module_config, vec![stuck_model_spec()])
            .expect("test runtime initializes"),
    );
    let state = Arc::new(ModuleState {
        module_id: "synapse-test".to_string(),
        store: Arc::clone(&store),
        module_generation: 1,
        machine_profile: profile,
        machine_profile_hash: machine_profile_hash.clone(),
        legacy_machine_profile_hash: machine_profile_hash,
        revisioned_machine_profile_hash,
        profile_activation_epoch,
        runtime,
        model_cache,
    });

    let outcome1 = cache_gc(
        Arc::clone(&state),
        json!({
            "grace_ms": 60_000
        }),
    )
    .await;
    let HandlerOutcome::Response(body1) = outcome1 else {
        panic!("expected Response outcome from cache_gc");
    };
    let payload1: Value = serde_json::from_slice(&body1).expect("json response");
    assert_eq!(payload1["result"]["outcomes"][0]["state"], "marked");
    // No delete occurred, so store freelist remains un-vacuumed.
    assert_eq!(store.freelist_count().unwrap(), freelist_before);

    // A subsequent GC sweep after grace expiration deletes the tombstoned artifact.
    let db_path = match &descriptor.backend {
        StorageBackend::Sqlite { path } => PathBuf::from(path),
        _ => unreachable!(),
    };
    let file_size_before = std::fs::metadata(&db_path).unwrap().len();

    let outcome2 = cache_gc(
        Arc::clone(&state),
        json!({
            "grace_ms": 0
        }),
    )
    .await;
    let HandlerOutcome::Response(body2) = outcome2 else {
        panic!("expected Response outcome from cache_gc");
    };
    let payload2: Value = serde_json::from_slice(&body2).expect("json response");
    assert_eq!(payload2["result"]["outcomes"][0]["state"], "deleted");

    // The GC sweep actually deleted tombstoned blobs, triggering guarded freelist reclaim!
    let freelist_after = store.freelist_count().unwrap();
    let file_size_after = std::fs::metadata(&db_path).unwrap().len();

    assert_eq!(freelist_after, 0);
    assert!(
        file_size_after < file_size_before / 10,
        "expected file to shrink: before={file_size_before}, after={file_size_after}"
    );

    drop(state);
    drop(store);
    let _ = std::fs::remove_dir_all(root);
    let _ = std::fs::remove_dir_all(cache_root);
}

/// Module state over a fresh store and an empty model cache whose budget is
/// `cache_max_bytes`. Returns the state, the cache and the directories to
/// remove after the test.
fn cache_gc_test_state(
    label: &str,
    cache_max_bytes: u64,
) -> (Arc<ModuleState>, Arc<ModelCache>, PathBuf, PathBuf) {
    let (root, descriptor) = test_storage_descriptor(label);
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile(&format!("{label}-os"));
    store.observe_profile(&profile, 10, 1).unwrap();
    let cache_root = std::env::temp_dir().join(format!(
        "synapse-test-{label}-{}-{}",
        std::process::id(),
        TEST_STATE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&cache_root).unwrap();
    let model_cache = Arc::new(ModelCache::new(&cache_root));
    let (machine_profile_hash, revisioned_machine_profile_hash) =
        module_state_machine_profile_hashes(&profile);
    let profile_activation_epoch = store
        .profile_state()
        .expect("test profile state reads")
        .profile_activation_epoch
        .expect("test profile is activated");
    let runtime = Arc::new(
        RuntimeState::from_catalog(
            ModuleConfig {
                cache_max_bytes,
                ..ModuleConfig::default()
            },
            vec![stuck_model_spec()],
        )
        .expect("test runtime initializes"),
    );
    let state = Arc::new(ModuleState {
        module_id: "synapse-test".to_string(),
        store,
        module_generation: 1,
        machine_profile: profile,
        machine_profile_hash: machine_profile_hash.clone(),
        legacy_machine_profile_hash: machine_profile_hash,
        revisioned_machine_profile_hash,
        profile_activation_epoch,
        runtime,
        model_cache: Arc::clone(&model_cache),
    });
    (state, model_cache, root, cache_root)
}

async fn run_cache_gc(state: &Arc<ModuleState>, params: Value) -> Value {
    let HandlerOutcome::Response(body) = cache_gc(Arc::clone(state), params).await else {
        panic!("expected Response outcome from cache_gc");
    };
    let payload: Value = serde_json::from_slice(&body).expect("json response");
    assert!(payload.get("error").is_none(), "cache_gc failed: {payload}");
    payload["result"].clone()
}
#[tokio::test]
async fn cache_gc_removes_ingest_temps_older_than_a_day_only() {
    let (state, _model_cache, root, cache_root) = cache_gc_test_state("gc-ingest-temp", u64::MAX);
    let tmp = cache_root.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let abandoned = tmp.join("ingest-1-1.tmp");
    let in_progress = tmp.join("ingest-2-2.tmp");
    std::fs::write(&abandoned, b"partial download").unwrap();
    std::fs::write(&in_progress, b"partial download").unwrap();
    let backdate = |path: &Path, age: Duration| {
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(SystemTime::now() - age)
            .unwrap();
    };
    backdate(&abandoned, Duration::from_secs(25 * 60 * 60));
    backdate(&in_progress, Duration::from_secs(23 * 60 * 60));

    run_cache_gc(&state, json!({ "grace_ms": 60_000 })).await;

    assert!(
        !abandoned.exists(),
        "a partial file older than 24 h is removed"
    );
    assert!(
        in_progress.is_file(),
        "a partial file younger than 24 h may belong to a running ingest"
    );
    drop(state);
    let _ = std::fs::remove_dir_all(root);
    let _ = std::fs::remove_dir_all(cache_root);
}

#[test]
fn leftovers_that_cannot_be_deleted_do_not_stop_the_start() {
    let (root, descriptor) = test_storage_descriptor("leftover-packages");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("leftover-os");
    store.observe_profile(&profile, 10, 1).unwrap();
    let state = test_module_state(store, profile);
    let cache = state.model_cache.root();
    // A file where a folder belongs can be neither listed nor swept.
    fs::create_dir_all(cache).unwrap();
    let _ = fs::remove_dir_all(cache.join("owned-metal-models"));
    fs::write(cache.join("owned-metal-models"), "not a folder").unwrap();
    let leftover = cache.join("owned-metal-packages/.package.removing-1-2");
    fs::create_dir_all(&leftover).unwrap();
    fs::write(leftover.join("weights"), "old").unwrap();

    startup_catalog_runtime(&state).unwrap();
    assert!(!leftover.exists(), "the other leftovers are still swept");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
