use super::*;
#[cfg(target_os = "linux")]
use catalog_runtime_tests::isolated_catalog_state;

#[cfg(windows)]
const DISK_FULL: i32 = 112;
#[cfg(not(windows))]
const DISK_FULL: i32 = 28;

fn assert_storage_full(error: &WireOperationError) {
    assert_eq!(error.code, "download_failed", "{error:?}");
    assert_eq!(error.class, ErrorClass::Transient);
    assert_eq!(error.details.as_ref().unwrap()["reason"], "storage_full");
    assert!(error.message.contains("free some space"), "{error:?}");
}

/// Wherever a model file is written, a full disk gets its own name.
#[test]
fn a_full_disk_is_never_reported_as_a_loading_or_damaged_or_crashed_model() {
    let full = || std::io::Error::from_raw_os_error(DISK_FULL);
    let cache_error = || ModelCacheError::Io {
        action: "write temp cache blob",
        path: "models".into(),
        source: full(),
    };
    assert_storage_full(&conversion_write_error(&full()));
    assert_storage_full(&io_to_load_error("copy", Path::new("models"), &full()));
    assert_storage_full(&model_cache_load_error(cache_error()));
    assert_storage_full(&cache_error_to_wire(cache_error()));
    let speech =
        transcribe_host::TranscribeHostError::StorageFull(conversion_write_error(&full()).message);
    assert_storage_full(&transcribe_load_error_to_wire(speech));

    let other = conversion_write_error(&std::io::Error::other("unplugged"));
    assert_eq!(other.class, ErrorClass::Transient);
    assert_ne!(other.code, "download_failed");
}

#[test]
fn a_download_that_cannot_fit_is_refused_with_both_numbers() {
    let folder = tempfile::tempdir().unwrap();
    let model = || causes::Model::preload("test-model");
    ensure_space(folder.path(), 1, model()).unwrap();
    let error = ensure_space(folder.path(), 4_200_000_000_000_000, model()).unwrap_err();
    assert_storage_full(&error);
    assert!(error.message.contains("needs 4200000.0 GB"), "{error:?}");
    assert!(error.message.contains(" free"), "{error:?}");
    let details = error.details.unwrap();
    assert_eq!(details["needed_bytes"], 4_200_000_000_000_000_u64);
    assert!(details["free_bytes"].as_u64().unwrap() > 0);

    // Before the first download there is no models folder.
    assert!(free_space(&folder.path().join("cortexkit/models")).unwrap() > 0);
}

#[test]
fn a_converted_package_replaces_a_damaged_one_and_leaves_no_temporary_file() {
    let root = tempfile::tempdir().unwrap();
    let cache = ModelCache::new(root.path());
    let package = b"converted package";
    let digest = format!("sha256:{}", sha256_hex(package));
    let source = root.path().join("source");
    let left = || {
        fs::read_dir(root.path())
            .unwrap()
            .filter(|entry| {
                let name = entry.as_ref().unwrap().file_name();
                name.to_string_lossy().starts_with(CONVERSION_TEMP_PREFIX)
            })
            .count()
    };
    let publish = |package: &[u8]| {
        publish_converted_package(&cache, &digest, &source, |output| {
            fs::write(output, package).unwrap();
            Ok(sha256_hex(package))
        })
    };
    publish(package).unwrap();
    assert_eq!(fs::read(cache.blob_path(&digest)).unwrap(), package);

    fs::write(cache.blob_path(&digest), b"damaged on disk").unwrap();
    publish(package).unwrap();
    assert_eq!(fs::read(cache.blob_path(&digest)).unwrap(), package);

    // A folder in the place of the package makes the last step fail.
    fs::remove_file(cache.blob_path(&digest)).unwrap();
    fs::create_dir_all(cache.blob_path(&digest).join("in-the-way")).unwrap();
    let error = publish(package).unwrap_err();
    assert_eq!(error.class, ErrorClass::Transient, "{error:?}");
    assert_eq!(left(), 0);

    let wrong = publish(b"other").unwrap_err();
    assert_eq!(wrong.code, "artifact_invalid");
    assert_eq!(left(), 0);

    // The disk fills up while the package is written.
    let full = publish_converted_package(&cache, &digest, &source, |output| {
        fs::write(output, b"conv").unwrap();
        Err(conversion_write_error(&std::io::Error::from_raw_os_error(
            DISK_FULL,
        )))
    })
    .unwrap_err();
    assert_storage_full(&full);
    assert_eq!(left(), 0);
}

/// `/proc/self/mem` is a file whose first bytes can't be read, which stands in
/// for a disk that fails for a moment. The link to it could be deleted, so the
/// test sees whether the engine gives up a model it knows nothing about.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_model_file_that_cannot_be_read_is_kept() {
    let (root, state) = isolated_catalog_state("unreadable-model", true);
    let entry = state
        .runtime
        .release_catalog
        .entry("gte-modernbert-base")
        .unwrap()
        .clone();
    let backend = entry.backend("metal").unwrap().clone();
    let files = entry
        .backend_named_files("metal")
        .map(|(_, file)| file.clone())
        .collect::<Vec<_>>();
    state
        .store
        .sqlite()
        .with_conn_fenced(|tx| {
            tx.execute(
                "INSERT INTO catalog_installs VALUES (?1,?2,'metal')",
                rusqlite::params![entry.id, entry.manifest_digest()],
            )?;
            for file in &files {
                tx.execute(
                    "INSERT INTO catalog_install_members VALUES (?1,?2,'metal',?3,?4)",
                    rusqlite::params![entry.id, entry.manifest_digest(), file.path, file.sha256],
                )?;
            }
            Ok(())
        })
        .unwrap();
    fs::create_dir_all(root.join("cache/blobs")).unwrap();
    for file in &files {
        let blob = state.model_cache.blob_path(&file.sha256);
        std::os::unix::fs::symlink("/proc/self/mem", blob).unwrap();
    }
    let lane = backend.lane_id(&entry.id);
    let tokenizing = request_tokenization::preflight_catalog_sequences(
        &state,
        Some(&lane),
        None,
        None,
        None,
        &["hello"],
    )
    .err()
    .unwrap();
    let loading = ensure_catalog_lane_ready(state.clone(), entry.clone(), backend, None)
        .await
        .err()
        .unwrap();
    for error in [tokenizing, loading] {
        assert_eq!(error.code, "model_loading", "{error:?}");
        assert_eq!(error.class, ErrorClass::Transient);
        assert!(error.message.contains("could not be read"), "{error:?}");
    }
    assert_eq!(state.store.catalog_installs(&entry.id).unwrap().len(), 1);
    for file in &files {
        let blob = state.model_cache.blob_path(&file.sha256);
        assert!(blob.symlink_metadata().is_ok(), "{} deleted", file.path);
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
