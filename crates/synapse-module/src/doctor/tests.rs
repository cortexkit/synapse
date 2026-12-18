use std::{fs, path::PathBuf};

use cortexkit_doctor::{EvidenceValue, Finding, FixClass, Mode, Severity};
use rusqlite::{params, Connection};

use super::{backend, models, store};
use crate::catalog::{compiled_catalog, Catalog};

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

#[test]
fn store_sidecars_return_in_use_without_reading_the_store() {
    let (_temp, home, db) = store_home();
    // Not even a SQLite header: attempting to read it would fail the check.
    fs::write(&db, b"store contents").unwrap();
    for (name, mode) in [("store.db-wal", Mode::Quick), ("store.db-shm", Mode::Full)] {
        let sidecar = db.with_file_name(name);
        fs::write(&sidecar, b"sidecar contents").unwrap();
        let found = store::check(&home, mode).unwrap();
        assert_eq!(found.len(), 1);
        assert_finding(&found[0], "store.in_use", Severity::Info);
        assert_eq!(fs::read(&sidecar).unwrap(), b"sidecar contents");
        fs::remove_file(sidecar).unwrap();
    }
    assert_eq!(fs::read(db).unwrap(), b"store contents");
}

#[test]
fn store_schema_ahead_uses_the_migration_ledger_without_migrating() {
    let (_temp, home, db) = store_home();
    assert!(store::check(&home, Mode::Quick).unwrap().is_empty());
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
    assert!(store::check(&home, Mode::Quick).unwrap().is_empty());
    let conn = Connection::open(&db).unwrap();
    conn.execute(
        "INSERT INTO cortexkit_schema_version VALUES ('synapse_module', ?1)",
        [current + 1],
    )
    .unwrap();
    drop(conn);
    let before = fs::read(&db).unwrap();
    assert_eq!(&before[60..64], &[0; 4]);
    let found = store::check(&home, Mode::Quick).unwrap();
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
    let found = store::check(&home, Mode::Quick).unwrap();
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
fn missing_worker_is_an_error_for_each_shipped_program() {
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
    let findings = backend::check_workers(dir.path());
    assert_eq!(findings.len(), expected.len());
    for (item, worker) in findings.iter().zip(expected) {
        assert_finding(item, &format!("workers.missing.{worker}"), Severity::Error);
        let mut path = dir.path().join(format!("ck-synapse-worker-{worker}"));
        if cfg!(windows) {
            path.set_extension("exe");
        }
        assert!(item
            .summary()
            .contains(path.file_name().unwrap().to_str().unwrap()));
        assert!(item.summary().contains("Run `ck setup synapse`"));
        fs::write(path, b"worker").unwrap();
    }
    assert!(backend::check_workers(dir.path()).is_empty());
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
        models::check(&self.conn, &self.home, &self.catalog, mode).unwrap()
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
