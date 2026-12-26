use super::*;
use cortexkit_store_types::Isolation;
use std::io::{Seek, SeekFrom, Write};

struct Fixture {
    root: PathBuf,
    db: PathBuf,
    descriptor: StorageDescriptor,
}

impl Fixture {
    fn new(label: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "synapse-damaged-{label}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let db = root.join("store.db");
        let descriptor = StorageDescriptor {
            module_id: "synapse".into(),
            storage_namespace: "default".into(),
            isolation: Isolation::Module,
            backend: StorageBackend::Sqlite {
                path: db.to_str().unwrap().into(),
            },
        };
        Self {
            root,
            db,
            descriptor,
        }
    }

    fn kept(&self) -> PathBuf {
        self.root.join("damaged-store")
    }

    fn open(&self) -> SynapseStore {
        SynapseStore::open(&self.descriptor).unwrap()
    }

    fn leave_wal(&self) -> (u64, u64) {
        drop(self.open());
        let conn = Connection::open(&self.db).unwrap();
        conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true)
            .unwrap();
        conn.execute_batch(
            "CREATE TABLE damaged_page (value BLOB);
             INSERT INTO damaged_page VALUES (zeroblob(32000));
             CREATE TABLE pending_log (id INTEGER);
             UPDATE module_meta SET module_generation = 11;
             UPDATE models_changed_state SET generation = 22;
             UPDATE findings_state SET findings_generation = 33;
             PRAGMA wal_checkpoint(TRUNCATE);
             INSERT INTO pending_log VALUES (42);",
        )
        .unwrap();
        let page: u64 = conn
            .query_row(
                "SELECT rootpage FROM sqlite_schema WHERE name='damaged_page'",
                [],
                |r| crate::sqlite_integer::row_u64(r, 0),
            )
            .unwrap();
        let page_size: u64 = conn
            .query_row("PRAGMA page_size", [], |r| {
                crate::sqlite_integer::row_u64(r, 0)
            })
            .unwrap();
        assert!(page > 1);
        drop(conn);
        assert!(sidecar(&self.db, "-wal").metadata().unwrap().len() > 0);
        (page, page_size)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn startup_replaces_damaged_pages_and_keeps_database_and_wal_bytes() {
    let fixture = Fixture::new("pages");
    let (page, page_size) = fixture.leave_wal();
    let mut file = fs::OpenOptions::new()
        .write(true)
        .open(&fixture.db)
        .unwrap();
    file.seek(SeekFrom::Start((page - 1) * page_size)).unwrap();
    file.write_all(&vec![0xa5; page_size as usize]).unwrap();
    drop(file);
    let damaged = fs::read(&fixture.db).unwrap();
    let wal = fs::read(sidecar(&fixture.db, "-wal")).unwrap();

    let fresh = fixture.open();
    assert_eq!(
        fs::read(fixture.kept().join("store.db")).expect("the damaged database is kept"),
        damaged
    );
    assert_eq!(fs::read(fixture.kept().join("store.db-wal")).unwrap(), wal);
    assert!(fresh.needs_model_rediscovery());
    assert!(fresh.check_integrity().is_ok());
    let (module, models, findings): (i64, i64, i64) = fresh
        .pub_connection_for_test(|conn| {
            conn.query_row(
                "SELECT module_generation, generation, findings_generation
                        FROM module_meta, models_changed_state, findings_state",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
        })
        .unwrap();
    assert!(module > 11 && models > 22 && findings > 33);
    assert_eq!(module, models);
    assert_eq!(models, findings);
}

#[test]
fn startup_replaces_a_file_that_is_not_a_database() {
    let fixture = Fixture::new("notadb");
    let not_database = [b'x'; 4096];
    fs::write(&fixture.db, not_database).unwrap();
    let store = fixture.open();
    assert!(store.needs_model_rediscovery());
    assert_eq!(
        fs::read(fixture.kept().join("store.db")).unwrap(),
        not_database
    );
    assert!(store.next_module_generation().is_ok());
}

#[test]
fn open_preserves_healthy_wal_and_does_not_replace_newer_or_leased_stores() {
    let held = Fixture::new("held");
    let not_database = [b'x'; 4096];
    fs::write(&held.db, not_database).unwrap();
    let lease = acquire_store_lease(&held.descriptor).unwrap();
    assert!(matches!(
        SynapseStore::open(&held.descriptor),
        Err(SynapseStoreError::Store(StoreError::Lease(_)))
    ));
    assert_eq!(fs::read(&held.db).unwrap(), not_database);
    assert!(!held.kept().exists());
    drop(lease);

    let fixture = Fixture::new("healthy-wal");
    fixture.leave_wal();
    let store = fixture.open();
    assert_eq!(
        store
            .pub_connection_for_test(
                |conn| conn.query_row("SELECT id FROM pending_log", [], |r| r.get::<_, i64>(0))
            )
            .unwrap(),
        42
    );
    assert!(!fixture.kept().exists());
    store.pub_connection_for_test(|conn| {
        conn.execute("UPDATE cortexkit_schema_version SET version = ? WHERE namespace = 'synapse_module' AND version = ?",
            [newest_schema_version() + 1, newest_schema_version()])?;
        Ok(())
    }).unwrap();
    drop(store);
    assert!(matches!(
        SynapseStore::open(&fixture.descriptor),
        Err(SynapseStoreError::SchemaAheadOfBinary { .. })
    ));
    assert!(!fixture.kept().exists());
}

#[test]
fn startup_resumes_after_the_database_was_moved_before_its_wal() {
    let fixture = Fixture::new("interrupted");
    fixture.leave_wal();
    let wal = fs::read(sidecar(&fixture.db, "-wal")).unwrap();
    fs::create_dir(fixture.kept()).unwrap();
    fs::File::create(fixture.kept().join("find-models")).unwrap();
    fs::rename(&fixture.db, fixture.kept().join("store.db")).unwrap();

    let fresh = fixture.open();
    assert!(fresh.needs_model_rediscovery());
    assert_eq!(fs::read(fixture.kept().join("store.db-wal")).unwrap(), wal);
    let old_table: bool = fresh
        .pub_connection_for_test(|conn| {
            conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE name='pending_log')",
                [],
                |r| r.get(0),
            )
        })
        .unwrap();
    assert!(!old_table);
}
