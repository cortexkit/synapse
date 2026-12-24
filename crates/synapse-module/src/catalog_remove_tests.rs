//! The files that loads leave in the model folder.

use super::*;
use catalog_runtime_tests::isolated_catalog_state;

const GTE: &str = "gte-modernbert-base";
const QWEN_ASR: &str = catalog::qwen_asr::MODEL;

/// Records `id` as installed for `backend`, with one member per digest.
fn install(state: &ModuleState, id: &str, backend: &str, members: &[&str]) {
    let entry = state.runtime.release_catalog.entry(id).unwrap();
    state
        .store
        .sqlite()
        .with_conn_fenced(|tx| {
            tx.execute(
                "INSERT INTO catalog_installs VALUES (?1,?2,?3)",
                rusqlite::params![id, entry.manifest_digest(), backend],
            )?;
            for (index, digest) in members.iter().enumerate() {
                tx.execute(
                    "INSERT INTO catalog_install_members VALUES (?1,?2,?3,?4,?5)",
                    rusqlite::params![
                        id,
                        entry.manifest_digest(),
                        backend,
                        format!("file-{index}"),
                        digest
                    ],
                )?;
            }
            Ok(())
        })
        .unwrap();
}

fn write_blob(state: &ModuleState, digest: &str, bytes: &[u8]) -> PathBuf {
    let path = state.model_cache.blob_path(digest);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn startup_deletes_what_an_interrupted_load_left_and_nothing_else() {
    let (root, state) = isolated_catalog_state("sweep-unfinished", true);
    let cache = state.model_cache.root().to_path_buf();
    let converted = cache.join("qwen3-asr-derived/owned-decode-q8/key");
    let package = "b".repeat(64);
    let gone = [
        cache.join(format!(
            "owned-metal-models/.{package}.17.0.tmp/model.safetensors"
        )),
        cache.join(format!(
            "owned-metal-models/.{package}.removing-1-2/model.safetensors"
        )),
        cache.join(".qwen3-asr-derived.removing-1-2/owned-decode-q8/key/weights.q8_0"),
        converted.join("weights.17.99.tmp"),
        converted.join(".load-17.tmp"),
    ];
    let kept = [
        cache.join(format!("owned-metal-models/{package}/model.safetensors")),
        converted.join("weights.q8_0"),
    ];
    for path in gone.iter().chain(&kept) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"weights").unwrap();
    }
    startup_catalog_runtime(&state).unwrap();
    for path in &gone {
        assert!(!path.exists(), "{} was left", path.display());
    }
    for path in &kept {
        assert!(path.exists(), "{} was deleted", path.display());
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_built_file_is_hashed_again_only_after_it_changed() {
    let (root, state) = isolated_catalog_state("built-file-record", true);
    install(&state, QWEN_ASR, "cuda", &[]);
    let install = state.store.catalog_installs(QWEN_ASR).unwrap().remove(0);
    let path = root.join("weights.q8_0");
    fs::write(&path, b"converted").unwrap();
    let expected = sha256_hex(b"converted");
    let read = |hashes: &mut usize| {
        verified_derived_file_digest(
            &state.store,
            &install,
            "converted/weights.q8_0",
            &expected,
            &path,
            |path| {
                *hashes += 1;
                sha256_file(path).ok()
            },
        )
        .unwrap()
    };
    let mut hashes = 0;
    assert_eq!(read(&mut hashes).as_ref(), Some(&expected));
    // A restart tidies the records and must keep this one.
    state
        .store
        .reconcile_persisted_registrations(&|_| false, &CatalogCache(&state.model_cache))
        .unwrap();
    assert_eq!(read(&mut hashes).as_ref(), Some(&expected));
    assert_eq!(hashes, 1, "an unchanged file was read again");
    // The change time that gives the new bytes away is coarse on Windows.
    std::thread::sleep(Duration::from_millis(50));
    fs::write(&path, b"different").unwrap();
    assert_eq!(read(&mut hashes), Some(sha256_hex(b"different")));
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_failed_package_copy_leaves_no_partial_model() {
    let (root, state) = isolated_catalog_state("partial-package", true);
    let entry = state.runtime.release_catalog.entry(GTE).unwrap();
    let backend = entry.backend("metal").unwrap();
    let spec =
        catalog_native_lane_spec(&state, entry, backend, format!("sha256:{}", "0".repeat(64)))
            .unwrap();
    let profile = stored_owned_profile(&spec).unwrap().unwrap();
    let files = entry.backend_files("metal");
    let model = write_blob(&state, &files["model"].sha256, b"weights");
    // The config was never downloaded, so the second copy fails.
    assemble_owned_model_package(&spec, &model, &state.model_cache, &profile).unwrap_err();
    let packages = state.model_cache.root().join("owned-metal-models");
    assert_eq!(fs::read_dir(packages).unwrap().count(), 0);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
