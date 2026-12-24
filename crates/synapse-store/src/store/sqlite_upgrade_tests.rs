use rusqlite::{params, Connection};
use serde_json::json;

use super::{
    open_sqlite, sqlite_path,
    tests::{table_count, temp_descriptor},
    JobAdmission, StoreError, SynapseStore, SynapseStoreError, MIGRATIONS, NAMESPACE,
};

const LEGACY_SCHEMA: u32 = 19;
const LEGACY_APPLIED_AT: i64 = 1_700_000_000;

fn create_ownerless_store(descriptor: &cortexkit_store_types::StorageDescriptor) -> Connection {
    let path = sqlite_path(descriptor).unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut conn = Connection::open(path).unwrap();
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         PRAGMA foreign_keys=ON;
         CREATE TABLE cortexkit_schema_version (
             namespace TEXT NOT NULL,
             version INTEGER NOT NULL,
             applied_at_unix INTEGER NOT NULL,
             PRIMARY KEY (namespace, version)
         );",
    )
    .unwrap();
    // Store 0.2.5 applied each migration and its ledger entry in one
    // transaction. Use the same schema and ledger without running new open logic.
    for migration in MIGRATIONS.iter().filter(|m| m.version <= LEGACY_SCHEMA) {
        let tx = conn.transaction().unwrap();
        tx.execute_batch(migration.statements).unwrap();
        tx.execute(
            "INSERT INTO cortexkit_schema_version VALUES (?1, ?2, ?3)",
            params![NAMESPACE, migration.version, LEGACY_APPLIED_AT],
        )
        .unwrap();
        tx.commit().unwrap();
    }
    conn
}

fn assert_owner_and_legacy_ledger(store: &SynapseStore) {
    store
        .store
        .with_conn(|conn| {
            let owner: (i64, String, String) = conn.query_row(
                "SELECT id, module_id, storage_namespace FROM cortexkit_owner",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            assert_eq!(owner, (1, "synapse".into(), "default".into()));
            let mut stmt = conn.prepare(
                "SELECT namespace, version, applied_at_unix FROM cortexkit_schema_version ORDER BY version",
            )?;
            let ledger = stmt
                .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, u32>(1)?, row.get::<_, i64>(2)?)))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            let expected = (1..=LEGACY_SCHEMA)
                .map(|version| (NAMESPACE.to_owned(), version, LEGACY_APPLIED_AT))
                .collect::<Vec<_>>();
            let (legacy, upgraded) = ledger.split_at(expected.len());
            assert_eq!(legacy, expected);
            assert!(upgraded.iter().all(|(namespace, _, _)| namespace == NAMESPACE));
            let versions = upgraded.iter().map(|(_, version, _)| *version);
            assert_eq!(versions.collect::<Vec<_>>(), [20, 21]);
            Ok(())
        })
        .unwrap();
    assert_eq!(table_count(store, "cortexkit_owner"), 1);
}

#[test]
fn bundled_sqlite_includes_the_wal_reset_fix() {
    let (root, descriptor) = temp_descriptor("sqlite-version");
    let store = SynapseStore::open(&descriptor).unwrap();
    let version: String = store
        .sqlite()
        .with_conn(|conn| conn.query_row("SELECT sqlite_version()", [], |row| row.get(0)))
        .unwrap();
    let parts = version
        .split('.')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let [major, minor, patch] = parts.as_slice() else {
        panic!("unexpected SQLite version format: {version}");
    };
    assert!((*major, *minor, *patch) >= (3, 51, 3), "SQLite {version}");
    drop(store);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn ownerless_v19_store_keeps_migrations_and_jobs_across_upgrade_and_reopen() {
    let (root, descriptor) = temp_descriptor("sqlite-legacy-v19");
    let legacy = create_ownerless_store(&descriptor);
    assert!(!legacy
        .query_row(
            "SELECT EXISTS (SELECT 1 FROM sqlite_schema WHERE name='cortexkit_owner')",
            [],
            |row| row.get::<_, bool>(0),
        )
        .unwrap());
    legacy
        .execute_batch(
            "INSERT INTO jobs (job_id, request_key, request_digest, kind, module_generation,
                               state, created_ms, updated_ms, result_retention_ttl_ms,
                               terminal_at_ms, params_json, result_json, page_count)
             VALUES ('old-job', 'old-key', 'old-digest', 'embed.batch', 4, 'done', 10, 20,
                     60000, 20, CAST('{}' AS BLOB), CAST('{\"items\":1}' AS BLOB), 1);
             INSERT INTO result_pages (request_digest, page_no, page_json, committed_at)
             VALUES ('old-digest', 0, CAST('{\"page\":0}' AS BLOB), 20);",
        )
        .unwrap();
    drop(legacy);

    let store = SynapseStore::open(&descriptor).unwrap();
    assert_owner_and_legacy_ledger(&store);
    let old = store.get_job("old-job").unwrap().unwrap();
    assert_eq!(old.state, "done");
    assert_eq!(old.module_generation, 4);
    assert_eq!(old.terminal_at_ms, Some(20));
    assert_eq!(old.page_count, 1);
    assert_eq!(old.result_json, Some(json!({"items":1})));
    assert_eq!(
        store.get_job_page("old-job", 0).unwrap().as_deref(),
        Some(br#"{"page":0}"#.as_slice())
    );
    let JobAdmission::Admitted(new) = store
        .admit_job(
            "new-key",
            "new-digest",
            "embed.batch",
            5,
            &json!({}),
            30,
            60000,
            60000,
        )
        .unwrap()
    else {
        panic!("new job was not admitted");
    };
    assert!(store
        .finish_job(&new.job_id, &json!({"items":0}), 40)
        .unwrap());
    drop(store);

    let reopened = SynapseStore::open(&descriptor).unwrap();
    assert_owner_and_legacy_ledger(&reopened);
    assert_eq!(reopened.get_job("old-job").unwrap().unwrap().page_count, 1);
    let new = reopened.get_job(&new.job_id).unwrap().unwrap();
    assert_eq!(new.terminal_at_ms, Some(40));
    assert_eq!(new.result_json, Some(json!({"items":0})));
    drop(reopened);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn restore_import_claims_an_ownerless_legacy_capture() {
    let (capture_root, capture_descriptor) = temp_descriptor("sqlite-restore-legacy");
    drop(create_ownerless_store(&capture_descriptor));

    let (live_root, live_descriptor) = temp_descriptor("sqlite-restore-live");
    let report = SynapseStore::restore_from_capture(
        &live_descriptor,
        &sqlite_path(&capture_descriptor).unwrap(),
    )
    .unwrap();
    assert!(report.imported_rows.is_empty());
    let capture = SynapseStore::open(&capture_descriptor).unwrap();
    assert_owner_and_legacy_ledger(&capture);
    drop(capture);
    std::fs::remove_dir_all(live_root).unwrap();
    std::fs::remove_dir_all(capture_root).unwrap();
}

#[test]
fn restore_import_refuses_a_foreign_capture_owner_before_touching_live_store() {
    let (capture_root, mut capture_descriptor) = temp_descriptor("sqlite-restore-foreign-owner");
    capture_descriptor.storage_namespace = "other".into();
    drop(SynapseStore::open(&capture_descriptor).unwrap());
    let (live_root, live_descriptor) = temp_descriptor("sqlite-restore-untouched");
    let error = SynapseStore::restore_from_capture(
        &live_descriptor,
        &sqlite_path(&capture_descriptor).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(
            &error,
            SynapseStoreError::Store(StoreError::OwnershipMismatch {
                recorded_module_id,
                recorded_storage_namespace,
                requested_module_id,
                requested_storage_namespace,
            }) if recorded_module_id == "synapse" && recorded_storage_namespace == "other"
                && requested_module_id == "synapse" && requested_storage_namespace == "default"
        ),
        "{error}"
    );
    assert!(error.to_string().contains("database ownership mismatch"));
    assert!(
        !live_root.exists(),
        "restore opened the live store on refusal"
    );
    std::fs::remove_dir_all(capture_root).unwrap();
}

#[test]
fn upgrade_erases_stored_texts_transcripts_and_vector_copies_from_the_file() {
    let (root, descriptor) = temp_descriptor("sqlite-private-payloads");
    let path = sqlite_path(&descriptor).unwrap();
    // Larger than a page, so each value also fills pages of its own.
    let secret = |name: &str| format!("private {name} ").repeat(1_000);
    let holds = |name: &str| {
        let file = std::fs::read(&path).unwrap();
        let needle = format!("private {name} ");
        file.windows(needle.len()).any(|w| w == needle.as_bytes())
    };
    {
        let old = open_sqlite(&descriptor).unwrap();
        old.migrate(NAMESPACE, &MIGRATIONS[..20]).unwrap();
        old.with_conn_fenced(|tx| {
            tx.execute("UPDATE module_meta SET module_generation = 3", [])?;
            for (id, params) in [
                (
                    "texts",
                    json!({"model":"m","items":[{"id":"a","text":secret("text")}]}),
                ),
                ("counts", json!({"model":"m","items":70})),
                ("purged", json!({"items":[{"text":secret("purged")}]})),
            ] {
                tx.execute(
                    "INSERT INTO jobs (job_id, request_key, request_digest, kind,
                         module_generation, state, created_ms, updated_ms,
                         result_retention_ttl_ms, terminal_at_ms, params_json)
                     VALUES (?1, ?1, ?1, 'embed.batch', 3, 'done', 1, 2, 60000, 2, ?2)",
                    params![id, serde_json::to_vec(&params).unwrap()],
                )?;
            }
            tx.execute(
                "INSERT INTO result_pages (request_digest, page_no, page_json, committed_at)
                 VALUES ('texts', 0, X'7B7D', 2)",
                [],
            )?;
            tx.execute(
                "INSERT INTO checkpoints (request_digest, item_id, result, page_no, committed_at)
                 VALUES ('texts', 'a', ?1, 0, 2)",
                [secret("vector").into_bytes()],
            )?;
            tx.execute(
                "INSERT INTO media_objects (id, owner, mime, bytes, sha256, state, retained_ms, output)
                 VALUES ('object', 'owner', 'audio/wav', 1, 'sha', 'committed', 9, ?1)",
                [secret("output").into_bytes()],
            )?;
            tx.execute(
                "INSERT INTO media_jobs (id, owner, client_id, binding, lane, object_id, state,
                     accepted_ms, retained_ms, result)
                 VALUES ('speech', 'owner', 'client', '{}', 'lane', 'object', 'done', 1, 9, ?1)",
                [secret("transcript")],
            )?;
            Ok(())
        })
        .unwrap();
        // Deleted before the upgrade: only a free page still holds it.
        old.with_conn_fenced(|tx| tx.execute("DELETE FROM jobs WHERE job_id = 'purged'", []))
            .unwrap();
    }
    let names = ["text", "purged", "vector", "output", "transcript"];
    for name in names {
        assert!(holds(name), "the old file must hold the {name}");
    }

    let store = SynapseStore::open(&descriptor).unwrap();
    let params = |id: &str| store.get_job(id).unwrap().unwrap().params_json.unwrap();
    assert_eq!(params("texts"), json!({"model":"m"}));
    assert_eq!(params("counts"), json!({"model":"m","items":70}));
    assert!(store.committed_item_ids("texts").unwrap().contains("a"));
    assert_eq!(table_count(&store, "media_jobs"), 0);
    assert_eq!(table_count(&store, "media_objects"), 0);
    let pending: i64 = store
        .store
        .with_conn(|c| c.query_row("SELECT vacuum_pending FROM module_meta", [], |r| r.get(0)))
        .unwrap();
    assert_eq!(pending, 0);
    for name in names {
        assert!(!holds(name), "the upgraded file still holds the {name}");
    }
    drop(store);
    std::fs::remove_dir_all(root).unwrap();
}
