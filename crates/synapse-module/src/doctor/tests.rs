use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

use cortexkit_doctor::{EvidenceValue, Finding, FixClass, Mode, Severity};
use cortexkit_store_types::{Isolation, StorageBackend, StorageDescriptor};
use rusqlite::{config::DbConfig, params, Connection};
use synapse_core::{DataRoot, Platform};

use super::{backend, engine, models, store};
use crate::{
    backend_check::BackendStatus,
    catalog::{compiled_catalog, Catalog},
    DEFAULT_MODULE_ID,
};

fn assert_finding(finding: &Finding, id: &str, severity: Severity) {
    assert_eq!(finding.id().as_str(), id);
    assert_eq!(finding.severity(), severity);
    assert_eq!(finding.fix().class(), FixClass::None);
    assert!(!finding.fix().needs_stop());
}

fn store_home() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("data # with spaces");
    let db = home.join("cortexkit/synapse/store.db");
    fs::create_dir_all(db.parent().unwrap()).unwrap();
    (temp, home, db)
}

fn check_store(home: &Path) -> Vec<Finding> {
    store::check(home, &home.join("cortexkit/models"), Mode::Quick).unwrap()
}

fn folder_contents(folder: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| (path.clone(), fs::read(path).unwrap()))
        .collect()
}

#[test]
fn a_stopped_engines_store_is_read_with_its_leftover_log_and_not_changed() {
    let (_temp, home, db) = store_home();
    let descriptor = StorageDescriptor {
        module_id: DEFAULT_MODULE_ID.into(),
        storage_namespace: "default".into(),
        isolation: Isolation::Module,
        backend: StorageBackend::Sqlite {
            path: db.to_str().unwrap().into(),
        },
    };
    drop(cortexkit_store::acquire_store_lease(&descriptor).unwrap());
    let conn = Connection::open(&db).unwrap();
    conn.pragma_update(None, "journal_mode", "wal").unwrap();
    conn.pragma_update(None, "wal_autocheckpoint", 0).unwrap();
    // Leaves the log behind on close, like a process that just ends.
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true)
        .unwrap();
    conn.execute_batch("CREATE TABLE cortexkit_schema_version (namespace TEXT, version INTEGER);")
        .unwrap();
    conn.execute(
        "INSERT INTO cortexkit_schema_version VALUES ('synapse_module', ?1)",
        [synapse_store::newest_schema_version() + 1],
    )
    .unwrap();
    drop(conn);
    let folder = db.parent().unwrap();
    let before = folder_contents(folder);
    assert!(!before[&db.with_file_name("store.db-wal")].is_empty());
    assert!(before.contains_key(&db.with_file_name("store.db-shm")));

    // Only the log holds this row, so finding it proves that the log was read.
    let found = check_store(&home);
    assert_eq!(found.len(), 1);
    assert_finding(&found[0], "store.newer_than_program", Severity::Error);
    assert_eq!(folder_contents(folder), before);

    // Without an index, reading the log could create a file.
    fs::remove_file(db.with_file_name("store.db-shm")).unwrap();
    let without_index = folder_contents(folder);
    assert_finding(&check_store(&home)[0], "store.not_checked", Severity::Info);
    assert_eq!(folder_contents(folder), without_index);

    // Without a lease file, the check can't tell if the log's writer still runs.
    let lease = before
        .keys()
        .find(|path| path.extension().is_some_and(|ext| ext == "lease"))
        .unwrap();
    fs::remove_file(lease).unwrap();
    assert_finding(&check_store(&home)[0], "store.in_use", Severity::Info);
}

#[test]
fn a_skipped_interrupted_write_is_distinct_from_a_damaged_store() {
    let (_temp, home, db) = store_home();
    let conn = Connection::open(&db).unwrap();
    conn.execute_batch("CREATE TABLE fixture (value INTEGER);")
        .unwrap();
    drop(conn);
    let journal = db.with_file_name("store.db-journal");
    // A nonzero first byte tells SQLite the journal may need to be replayed.
    fs::write(&journal, [0xd9]).unwrap();
    let folder = db.parent().unwrap();
    let before = folder_contents(folder);
    let found = check_store(&home);
    assert_eq!(found.len(), 1);
    assert_finding(&found[0], "store.not_checked", Severity::Info);
    assert_eq!(folder_contents(folder), before);

    fs::remove_file(journal).unwrap();
    // Keep the magic so the header read succeeds, but SQLite cannot read it.
    let mut damaged = [0; 512];
    damaged[..16].copy_from_slice(b"SQLite format 3\0");
    fs::write(&db, damaged).unwrap();
    let found = check_store(&home);
    assert_eq!(found.len(), 1);
    assert_finding(&found[0], "store.damaged", Severity::Info);
    assert_eq!(fs::read(&db).unwrap(), damaged);

    fs::remove_file(&db).unwrap();
    let conn = Connection::open(db).unwrap();
    conn.execute_batch("CREATE TABLE cortexkit_schema_version (namespace TEXT, version TEXT);
                       INSERT INTO cortexkit_schema_version VALUES ('synapse_module', 'wrong type');")
        .unwrap();
    drop(conn);
    assert!(store::check(&home, &home.join("cortexkit/models"), Mode::Quick).is_err());
}

#[test]
fn model_folders_follow_the_engines_rule_on_each_unix_system() {
    let models = |platform, data_home: &str, person_home: &str| {
        synapse_core::resolve_data_root(DataRoot::ModelCache, platform, |name| {
            engine::stand_in(name, Path::new(data_home), Some(Path::new(person_home)))
        })
        .unwrap()
    };
    // On a Mac the engine reads XDG_DATA_HOME only for its store.
    assert_eq!(
        models(Platform::MacOs, "/volume/data", "/Users/ada"),
        Path::new("/Users/ada/.local/share/cortexkit/models")
    );
    assert_eq!(
        models(Platform::Linux, "/volume/data", "/home/ada"),
        Path::new("/volume/data/cortexkit/models")
    );
}

#[test]
fn store_schema_ahead_uses_the_migration_ledger_without_migrating() {
    let (_temp, home, db) = store_home();
    assert!(check_store(&home).is_empty());
    let current = synapse_store::newest_schema_version();
    let conn = Connection::open(&db).unwrap();
    conn.execute_batch("CREATE TABLE cortexkit_schema_version (namespace TEXT, version INTEGER);")
        .unwrap();
    conn.execute(
        "INSERT INTO cortexkit_schema_version VALUES ('other_module', ?1), ('synapse_module', ?2)",
        params![current + 2, current],
    )
    .unwrap();
    drop(conn);
    assert!(check_store(&home).is_empty());
    let conn = Connection::open(&db).unwrap();
    conn.execute(
        "INSERT INTO cortexkit_schema_version VALUES ('synapse_module', ?1)",
        [current + 1],
    )
    .unwrap();
    drop(conn);
    let before = fs::read(&db).unwrap();
    assert_eq!(&before[60..64], &[0; 4]);
    let found = check_store(&home);
    assert_eq!(found.len(), 1);
    assert_finding(&found[0], "store.newer_than_program", Severity::Error);
    assert_eq!(
        found[0].evidence()[1].value(),
        &EvidenceValue::Version((current + 1).to_string())
    );
    assert_eq!(fs::read(&db).unwrap(), before);
    assert_eq!(fs::read_dir(db.parent().unwrap()).unwrap().count(), 1);

    // SQLite's header version is evidence only; startup checks the ledger.
    let conn = Connection::open(&db).unwrap();
    let ahead = current + 3;
    conn.pragma_update(None, "user_version", ahead).unwrap();
    drop(conn);
    let found = check_store(&home);
    assert_eq!(
        found[0].evidence()[1].value(),
        &EvidenceValue::Version((current + 1).to_string())
    );
    assert_eq!(
        found[0].evidence()[3].value(),
        &EvidenceValue::Version(ahead.to_string())
    );
}

#[test]
fn each_missing_program_is_reported_and_the_nvidia_one_only_beside_its_driver() {
    let dir = tempfile::tempdir().unwrap();
    let mut expected = vec!["llama"];
    if cfg!(target_os = "macos") {
        expected.push("ane-direct");
    } else {
        if !cfg!(all(windows, target_arch = "aarch64")) {
            expected.push("cuda");
        }
        expected.push("vulkan");
    }
    let findings = backend::check_workers(dir.path(), true);
    assert_eq!(findings.len(), expected.len());
    let without_driver = backend::check_workers(dir.path(), false);
    assert!(without_driver
        .iter()
        .all(|item| item.id().as_str() != "workers.missing.cuda"));
    assert_eq!(
        without_driver.len(),
        expected.iter().filter(|worker| **worker != "cuda").count()
    );
    for (item, worker) in findings.iter().zip(expected) {
        let severity = if worker == "cuda" {
            Severity::Warning
        } else {
            Severity::Error
        };
        assert_finding(item, &format!("workers.missing.{worker}"), severity);
        crate::cause_baseline_tests::assert_causes(
            &serde_json::json!({"causes":item.causes()}),
            &["engine_part_missing"],
        );
        let mut path = dir.path().join(format!("ck-synapse-worker-{worker}"));
        if cfg!(windows) {
            path.set_extension("exe");
        }
        assert!(
            worker == "cuda"
                || item
                    .summary()
                    .contains(path.file_name().unwrap().to_str().unwrap())
        );
        assert!(item.summary().contains("Run `ck setup synapse`"));
        fs::write(path, b"worker").unwrap();
    }
    assert!(backend::check_workers(dir.path(), true).is_empty());
}

#[test]
fn an_old_driver_is_worth_an_update_whether_or_not_vulkan_runs() {
    let row = |backend, reason: Option<&'static str>, details: &str| BackendStatus {
        backend,
        runnable: reason.is_none(),
        reason,
        worker_code: None,
        details: details.into(),
        experimental: false,
    };
    let below = Some("device_below_floor");
    for (vulkan, severity) in [
        (None, Severity::Info),
        (Some("driver_missing"), Severity::Warning),
    ] {
        let findings = backend::backend_findings(&[
            row("cuda", below, "Update the driver."),
            row("vulkan", vulkan, ""),
        ]);
        assert_eq!(findings.len(), 1);
        assert_finding(&findings[0], "backend.driver_too_old.cuda", severity);
        assert_eq!(findings[0].summary(), "Update the driver.");
    }
    // No driver helps a GPU that is too old itself.
    let findings = backend::backend_findings(&[
        row("cuda", below, ""),
        row("vulkan", Some("driver_missing"), ""),
        row("cpu", None, ""),
    ]);
    assert_eq!(findings.len(), 1);
    assert_finding(&findings[0], "backend.no_supported_gpu", Severity::Info);
    assert_eq!(findings[0].summary(), "This computer has no graphics card that the Local AI Engine can use. Search by meaning uses the processor. Better ordering of results, speech and page reading need a graphics card.");
    crate::cause_baseline_tests::assert_causes(
        &serde_json::json!({"causes":findings[0].causes()}),
        &["no_usable_gpu"],
    );
}

struct ModelFixture {
    _temp: tempfile::TempDir,
    home: PathBuf,
    blob: PathBuf,
    conn: Connection,
    catalog: Catalog,
}

impl ModelFixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().canonicalize().unwrap();
        let mut catalog = compiled_catalog().unwrap().clone();
        catalog
            .models
            .retain(|entry| entry.id == "gte-modernbert-base");
        let model = &mut catalog.models[0];
        model.files.truncate(1);
        model.files[0].size_bytes = 3;
        // SHA-256 of "abc", independent of the hash implementation under test.
        model.files[0].sha256 =
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into();
        let file = &model.files[0];
        let blob = home.join("cortexkit/models/blobs").join(&file.sha256);
        fs::create_dir_all(blob.parent().unwrap()).unwrap();

        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE catalog_installs(catalog_id TEXT, manifest_digest TEXT, backend TEXT);
            CREATE TABLE catalog_install_members(catalog_id TEXT, manifest_digest TEXT, backend TEXT, path TEXT, digest TEXT);")
            .unwrap();
        conn.execute(
            "INSERT INTO catalog_installs VALUES (?1, ?2, 'cuda')",
            params![model.id, model.manifest_digest()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO catalog_install_members VALUES (?1, ?2, 'cuda', ?3, ?4)",
            params![model.id, model.manifest_digest(), file.path, file.sha256],
        )
        .unwrap();
        Self {
            _temp: temp,
            home,
            blob,
            conn,
            catalog,
        }
    }

    fn check(&self, mode: Mode) -> Vec<Finding> {
        let installs = models::read_installs(&self.conn).unwrap();
        let root = self.home.join("cortexkit/models");
        models::check(&installs, &root, &self.catalog, mode)
    }

    fn expect_issue(&self, mode: Mode, reason: &str) {
        let findings = self.check(mode);
        assert_eq!(findings.len(), 1);
        assert_finding(
            &findings[0],
            "models.files_missing.gte-modernbert-base",
            Severity::Error,
        );
        assert!(findings[0]
            .summary()
            .contains("`ck synapse models download gte-modernbert-base`"));
        assert_eq!(
            findings[0].evidence()[0].value(),
            &EvidenceValue::Code(reason.into())
        );
    }
}

#[test]
fn installed_model_requires_each_blob_at_its_pinned_size() {
    let fixture = ModelFixture::new();
    fixture.expect_issue(Mode::Quick, "file_missing");
    fs::write(&fixture.blob, b"ab").unwrap();
    fixture.expect_issue(Mode::Quick, "size_mismatch");
    fs::write(&fixture.blob, b"abc").unwrap();
    assert!(fixture.check(Mode::Quick).is_empty());
}

#[test]
fn full_check_hashes_same_size_blobs_against_their_pin() {
    let fixture = ModelFixture::new();
    fs::write(&fixture.blob, b"abd").unwrap();
    assert!(fixture.check(Mode::Quick).is_empty());
    fixture.expect_issue(Mode::Full, "digest_mismatch");
    fs::write(&fixture.blob, b"abc").unwrap();
    assert!(fixture.check(Mode::Full).is_empty());
}

#[test]
fn a_file_that_cannot_be_read_to_its_end_is_not_called_damaged() {
    struct BadDisk;
    impl Read for BadDisk {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::ErrorKind::PermissionDenied.into())
        }
    }
    let fixture = ModelFixture::new();
    fs::write(&fixture.blob, b"abc").unwrap();
    let installs = models::read_installs(&fixture.conn).unwrap();
    let root = fixture.home.join("cortexkit/models");
    let findings = models::check_with(
        &installs,
        &root,
        &fixture.catalog,
        Mode::Full,
        |_: &Path| Ok(BadDisk),
    );
    assert_eq!(findings.len(), 1);
    assert_finding(
        &findings[0],
        "models.files_unreadable.gte-modernbert-base",
        Severity::Error,
    );
    assert!(findings[0].summary().contains("account may read them"));
    assert!(!findings[0].summary().contains("download"));
    assert_eq!(
        findings[0].evidence()[0].value(),
        &EvidenceValue::Code("file_unreadable".into())
    );
}

#[cfg(unix)]
#[test]
fn a_models_folder_that_links_to_another_disk_is_followed_but_not_left() {
    let fixture = ModelFixture::new();
    fs::write(&fixture.blob, b"abc").unwrap();
    let disk = tempfile::tempdir().unwrap();
    let root = fixture.home.join("cortexkit/models");
    let moved = disk.path().join("models");
    // Two temporary folders are on one disk, so a rename is enough here.
    fs::rename(&root, &moved).unwrap();
    std::os::unix::fs::symlink(&moved, &root).unwrap();
    assert!(fixture.check(Mode::Full).is_empty());

    let outside = disk.path().join("outside");
    fs::rename(&fixture.blob, &outside).unwrap();
    std::os::unix::fs::symlink(&outside, &fixture.blob).unwrap();
    fixture.expect_issue(Mode::Quick, "file_missing");
}
