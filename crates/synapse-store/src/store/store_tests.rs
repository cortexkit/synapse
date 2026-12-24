#![cfg(test)]

use std::collections::BTreeMap;

use super::*;
use cortexkit_store_types::{Isolation, StorageBackend};
use synapse_core::MachineProfile;

fn registration_fixture(model_id: &str) -> StoredModelConfig {
    StoredModelConfig {
        model_id: model_id.to_string(),
        engine: "llama".to_string(),
        task: "generate".to_string(),
        artifact_digest: format!("sha256:{}", "1".repeat(64)),
        artifact_format: "gguf".to_string(),
        tokenizer_sanitized_digest: format!("sha256:{}", "2".repeat(64)),
        model_locator: ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", "1".repeat(64)),
        },
        tokenizer_locator: ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", "3".repeat(64)),
        },
        model_source_url: "file:///tmp/model.onnx".to_string(),
        tokenizer_source_url: "file:///tmp/tokenizer.json".to_string(),
        pooling: "mean".to_string(),
        normalize: true,
        max_tokens: 512,
        quant: "fp32".to_string(),
        pin: true,
        owned_family: None,
        owned_dtype: None,
        owned_execution: None,
        owned_attention_units: None,
        config_locator: None,
        extra_locators: Vec::new(),
        engine_identity: EngineIdentity {
            engine: "llama".to_string(),
            version: "test".to_string(),
            build_flags: BTreeMap::new(),
        },
        numeric_profile_id: NumericProfileId("np-test".to_string()),
        fingerprint: Fingerprint("fp-test".to_string()),
        worker_bin: None,
        worker_runtime_dir: None,
    }
}

pub(super) fn admit(
    store: &SynapseStore,
    request_key: &str,
    request_digest: &str,
    generation: u64,
    now_ms: u64,
    execution_ttl_ms: u64,
    retention_ttl_ms: u64,
) -> JobAdmission {
    admit_kind(
        store,
        request_key,
        request_digest,
        "embed.batch",
        generation,
        now_ms,
        execution_ttl_ms,
        retention_ttl_ms,
    )
}

// The admission tuple is inherently wide (idempotency key, digest, kind,
// generation, clock, TTL pair); bundling them into a one-off struct would
// only rename the width.
#[allow(clippy::too_many_arguments)]
fn admit_kind(
    store: &SynapseStore,
    request_key: &str,
    request_digest: &str,
    kind: &str,
    generation: u64,
    now_ms: u64,
    execution_ttl_ms: u64,
    retention_ttl_ms: u64,
) -> JobAdmission {
    store
        .admit_job(
            request_key,
            request_digest,
            kind,
            generation,
            &serde_json::json!({"items": 2}),
            now_ms,
            execution_ttl_ms,
            retention_ttl_ms,
        )
        .unwrap()
}

#[test]
fn restart_marks_queued_and_running_attempts_failed_without_losing_pages() {
    let (root, descriptor) = temp_descriptor("restart-jobs");
    let store = SynapseStore::open(&descriptor).unwrap();
    let generation = store.next_module_generation().unwrap();
    let queued = admit(
        &store,
        "queued-key",
        "queued-digest",
        generation,
        10,
        1_000,
        500,
    )
    .record()
    .job_id
    .clone();
    let running = admit(
        &store,
        "running-key",
        "running-digest",
        generation,
        11,
        1_000,
        500,
    )
    .record()
    .job_id
    .clone();
    assert!(store.mark_job_running(&running, generation, 12).unwrap());
    store
        .commit_job_page(
            &running,
            0,
            br#"{"page":0}"#,
            &[CheckpointItem {
                item_id: "item-1".to_string(),
                result: br#"{"id":"item-1"}"#.to_vec(),
            }],
            13,
        )
        .unwrap();
    let probe = admit_kind(
        &store,
        "probe-key",
        "probe-digest",
        "probe",
        generation,
        16,
        1_000,
        500,
    )
    .record()
    .job_id
    .clone();
    assert!(store.mark_job_running(&probe, generation, 17).unwrap());

    let failed = store
        .fail_prior_generation_incomplete_jobs(
            generation + 1,
            &serde_json::json!({"code": "module_restarted"}),
            20,
        )
        .unwrap();
    assert_eq!(failed, 3);
    for job_id in [queued, running.clone(), probe] {
        let job = store
            .get_job_at(&job_id, 21)
            .unwrap()
            .expect("job survives restart");
        assert_eq!(job.state, JOB_STATE_FAILED_TRANSIENT);
        assert_eq!(job.error_json.unwrap()["code"], "module_restarted");
    }
    assert!(store.get_job_page(&running, 0).unwrap().is_some());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn newest_schema_version_is_the_highest_migration_this_binary_carries() {
    // Asserts the PROPERTY the derivation must satisfy, not the derivation
    // itself. Restating `MIGRATIONS.iter().map(..).max()` here would make
    // this agree with the code by construction and pass whatever the
    // function did. A regressed derivation that still returns a positive
    // number would pass any check that looks only at its type. These two bounds pin it from both sides: `.min()`
    // or a hardcoded low literal breaks the first, and a literal above the
    // list breaks the second.
    //
    // `.last()` is NOT caught while the list stays sorted, because it then
    // returns the same value as `.max()` -- an equivalent mutant, not a
    // gap. It becomes a real regression only once the list is unsorted,
    // and the first bound catches it exactly then.
    let newest = newest_schema_version();
    assert!(
        MIGRATIONS
            .iter()
            .all(|migration| migration.version <= newest),
        "newest_schema_version() reported {newest}, which is below a migration this binary carries"
    );
    assert!(
        MIGRATIONS
            .iter()
            .any(|migration| migration.version == newest),
        "newest_schema_version() reported {newest}, which is not a migration this binary carries"
    );
}

#[test]
fn remote_removal_migrates_v14_and_preserves_finished_jobs_and_pages() {
    let (root, descriptor) = temp_descriptor("remote-removal-v14");
    let now = i64::try_from(unix_now_ms()).unwrap();
    {
        let legacy = open_sqlite(&descriptor).unwrap();
        legacy.migrate(NAMESPACE, &MIGRATIONS[..14]).unwrap();
        legacy
            .with_conn_fenced(|tx| {
                tx.execute(
                    "INSERT INTO jobs (job_id, request_key, request_digest, kind,
                        module_generation, state, created_ms, updated_ms,
                        result_retention_ttl_ms, terminal_at_ms, params_json, result_json,
                        page_count, logical_handle)
                     VALUES ('finished', 'key', 'digest', 'embed.batch', 1, 'done', ?1, ?1,
                        86400000, ?1, X'7B7D', X'7B7D', 1, 'vault/provider')",
                    params![now],
                )?;
                tx.execute(
                    "INSERT INTO jobs (job_id, request_key, request_digest, kind,
                        module_generation, state, created_ms, updated_ms,
                        result_retention_ttl_ms, params_json, logical_handle,
                        paused_at_ms, resume_deadline_ms)
                     VALUES ('paused', 'paused-key', 'paused-digest', 'embed.batch', 1,
                        'paused_needs_reauth', ?1, ?1, 86400000, X'7B7D',
                        'vault/provider', ?1, ?1 + 86400000)",
                    params![now],
                )?;
                tx.execute_batch(
                    r#"
                    INSERT INTO result_pages (request_digest, page_no, page_json,
                        provider_request_ids_json, committed_at)
                    VALUES ('digest', 0, X'7B7D', X'5B22726571225D', 1);
                    INSERT INTO remote_checkpoints (request_digest, item_id, result,
                        page_no, provider_request_id, committed_at)
                    VALUES ('digest', 'item', X'7B7D', 0, 'req', 1);
                    INSERT INTO remote_url_bindings (remote_profile_hash, last_base_url)
                    VALUES ('remote', 'https://example.test');
                    INSERT INTO cert_rows (certification_class, assurance_class, status,
                        key_hash, remote_profile_hash, identity_revision, fingerprint,
                        certified_at_ms, os_build, module_generation, evidence_json)
                    VALUES ('declared', 'declared', 'certified', 'remote', 'remote', 'r1',
                        'remote', 1, 'os', 1, '{"remote_sentinel":{}}');
                    INSERT INTO cert_rows (certification_class, assurance_class, status,
                        key_hash, machine_profile_hash, fingerprint,
                        certified_at_ms, os_build, module_generation, evidence_json)
                    VALUES ('embedding', 'measured', 'certified', 'local', 'local',
                        'local', 1, 'os', 1, '{}');
                "#,
                )
            })
            .unwrap();
    }
    let store = SynapseStore::open(&descriptor).unwrap();
    assert_eq!(newest_schema_version(), 20);
    let finished = store.get_job("finished").unwrap().unwrap();
    assert_eq!(finished.state, JOB_STATE_DONE);
    assert_eq!(finished.request_digest, "digest");
    assert_eq!(finished.terminal_at_ms, Some(u64::try_from(now).unwrap()));
    assert_eq!(finished.result_retention_ttl_ms, 86_400_000);
    assert_eq!(finished.page_count, 1);
    assert_eq!(finished.result_json, Some(serde_json::json!({})));
    assert_eq!(
        store.get_job_page("finished", 0).unwrap(),
        Some(b"{}".to_vec())
    );
    assert_eq!(
        store.committed_item_ids("digest").unwrap(),
        ["item".to_string()].into()
    );
    let paused = store.get_job("paused").unwrap().unwrap();
    assert_eq!(paused.state, JOB_STATE_FAILED_PERMANENT);
    assert_eq!(paused.error_json.unwrap()["code"], "invalid_request");
    assert_eq!(paused.terminal_at_ms, Some(u64::try_from(now).unwrap()));
    store
        .store
        .with_conn(|conn| {
            for retired in ["remote_url_bindings", "remote_checkpoints", "cert_rows"] {
                let count: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE name = ?1",
                    [retired],
                    |row| row.get(0),
                )?;
                assert_eq!(count, 0, "retired table {retired}");
            }
            let mut columns = conn.prepare("SELECT name FROM pragma_table_info('jobs')")?;
            let columns = columns
                .query_map([], |row| row.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            for retired in ["logical_handle", "paused_at_ms", "resume_deadline_ms"] {
                assert!(
                    !columns.iter().any(|column| column == retired),
                    "retired column {retired}"
                );
            }
            Ok(())
        })
        .unwrap();
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn schema_keeps_the_known_guard_triggers() {
    // Ordinary store operations can still succeed after a guard is lost.
    // Pin the surviving guards by name to catch an accidental schema deletion.
    let (root, descriptor) = temp_descriptor("schema-trigger-set");
    let store = SynapseStore::open(&descriptor).unwrap();
    let triggers = store
        .store
        .with_conn(|conn| {
            let mut stmt = conn.prepare("SELECT name FROM sqlite_master WHERE type = 'trigger'")?;
            let names = stmt
                .query_map([], |row| row.get::<_, String>(0))?
                .collect::<Result<BTreeSet<_>, _>>()?;
            Ok(names)
        })
        .unwrap();
    for guard in [
        "catalog_member_verification_cleanup",
        "checkpoint_immutable",
    ] {
        assert!(
            triggers.contains(guard),
            "schema lost guard trigger {guard}; present: {triggers:?}"
        );
    }
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn open_refuses_a_store_written_by_a_longer_schema_chain() {
    let (root, descriptor) = temp_descriptor("schema-ahead");
    let chain_max = MIGRATIONS.last().unwrap().version;
    {
        // A future binary's chain: everything this binary knows plus one
        // additive step. Only the recorded version matters to the refusal.
        let mut longer: Vec<Migration> = MIGRATIONS.to_vec();
        longer.push(Migration {
            version: chain_max + 1,
            statements: "CREATE TABLE future_only (id INTEGER PRIMARY KEY)",
        });
        let future = open_sqlite(&descriptor).unwrap();
        let outcome = future.migrate(NAMESPACE, &longer).unwrap();
        assert_eq!(outcome.recorded, chain_max + 1);
        assert!(!outcome.store_ahead());
    }

    let Err(error) = SynapseStore::open(&descriptor) else {
        panic!("a store ahead of the binary's chain must not open");
    };
    let rendered = error.to_string();
    match error {
        SynapseStoreError::SchemaAheadOfBinary {
            recorded,
            chain_max: seen,
        } => {
            assert_eq!(recorded, chain_max + 1);
            assert_eq!(seen, chain_max);
        }
        other => panic!("expected SchemaAheadOfBinary, got {other:?}"),
    }
    assert!(rendered.contains(&format!("recorded version {}", chain_max + 1)));
    assert!(rendered.contains(&format!("chain ends at {chain_max}")));
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn migration_from_v5_preserves_jobs_and_pages() {
    let (root, descriptor) = temp_descriptor("migration-v5");
    {
        let legacy = open_sqlite(&descriptor).unwrap();
        legacy.migrate(NAMESPACE, &MIGRATIONS[..5]).unwrap();
        legacy
                .with_conn_fenced(|tx| {
                    tx.execute(
                        "INSERT INTO cert_rows (
                             machine_profile_hash, numeric_profile_id, fingerprint,
                             certified_at_ms, os_build, module_generation, evidence_json
                         ) VALUES ('machine', 'np', 'fp', 5, 'os', 1, '{}')",
                        [],
                    )?;
                    tx.execute(
                        "INSERT INTO jobs (
                             job_id, request_key, kind, module_generation, state, created_ms,
                             updated_ms, expires_ms, params_json, result_json, error_json, page_count
                         ) VALUES (
                             'legacy-job', 'legacy-key', 'embed.batch', 1, 'done', 10,
                             20, 120, '{}', '{\"page_count\":1}', NULL, 1
                         )",
                        [],
                    )?;
                    tx.execute(
                        "INSERT INTO job_pages (job_id, page_index, page_json)
                         VALUES ('legacy-job', 0, '{\"page\":0}')",
                        [],
                    )?;
                    Ok(())
                })
                .unwrap();
    }

    let migrated = SynapseStore::open(&descriptor).unwrap();
    let job = migrated.get_job_at("legacy-job", 21).unwrap().unwrap();
    assert_eq!(job.request_digest, "legacy:legacy-job");
    assert_eq!(job.result_retention_ttl_ms, 100);
    assert!(migrated.get_job_page("legacy-job", 0).unwrap().is_some());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn catalog_models_survive_reopen_and_appear_in_snapshot() {
    let (root, descriptor) = temp_descriptor("catalog-models");
    let config = StoredModelConfig {
        model_id: "minilm".to_string(),
        engine: "ort".to_string(),
        task: "embed".to_string(),
        artifact_digest: format!("sha256:{}", "1".repeat(64)),
        artifact_format: "onnx".to_string(),
        tokenizer_sanitized_digest: format!("sha256:{}", "2".repeat(64)),
        model_locator: ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", "1".repeat(64)),
        },
        tokenizer_locator: ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", "3".repeat(64)),
        },
        model_source_url: "file:///tmp/model.onnx".to_string(),
        tokenizer_source_url: "file:///tmp/tokenizer.json".to_string(),
        pooling: "mean".to_string(),
        normalize: true,
        max_tokens: 512,
        quant: "fp32".to_string(),
        pin: true,
        owned_family: None,
        owned_dtype: None,
        owned_execution: None,
        owned_attention_units: None,
        config_locator: None,
        extra_locators: Vec::new(),
        engine_identity: EngineIdentity {
            engine: "ort".to_string(),
            version: "test".to_string(),
            build_flags: BTreeMap::new(),
        },
        numeric_profile_id: NumericProfileId("np-test".to_string()),
        fingerprint: Fingerprint("fp-test".to_string()),
        worker_bin: None,
        worker_runtime_dir: None,
    };

    {
        let store = SynapseStore::open(&descriptor).unwrap();
        store.upsert_model(&config, 10).unwrap();
    }

    let reopened = SynapseStore::open(&descriptor).unwrap();
    let models = reopened.catalog_models().unwrap();
    assert_eq!(models, vec![config.clone()]);
    let snapshot = reopened.catalog_snapshot().unwrap();
    assert_eq!(snapshot.models.len(), 1);
    assert_eq!(snapshot.models[0].model_id, config.model_id);
    assert_eq!(snapshot.models[0].state, "unloaded");
    assert_eq!(snapshot.models[0].fingerprints, vec![config.fingerprint]);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn profile_activation_is_epoch_one_then_single_parent_per_rotation() {
    let (root, descriptor) = temp_descriptor("profile-rotation");
    let store = SynapseStore::open(&descriptor).unwrap();
    let profile_a = MachineProfile {
        os_build: "os-a".to_string(),
        arch: "aarch64".to_string(),
        chip_model: "chip-a".to_string(),
        ram_class: "le_32_gib".to_string(),
        ane_subtype: None,
        engine_identities: Vec::new(),
    };
    let mut profile_b = profile_a.clone();
    profile_b.engine_identities.push(EngineIdentity {
        engine: "owned-metal-decode".to_string(),
        version: "worker-v2".to_string(),
        build_flags: BTreeMap::new(),
    });
    let first = store.observe_profile(&profile_a, 10, 1).unwrap();
    assert_eq!(first.state.profile_activation_epoch, Some(1));
    assert!(!first.rotated);
    let rotated = store.observe_profile(&profile_b, 20, 1).unwrap();
    assert_eq!(rotated.state.profile_activation_epoch, Some(2));
    assert_eq!(
        rotated.state.last_rotation_reason.as_deref(),
        Some("engine_identities")
    );
    assert!(rotated.event.is_some());
    assert_eq!(
        store
            .observe_profile(&profile_b, 21, 1)
            .unwrap()
            .state
            .profile_activation_epoch,
        Some(2)
    );
    let returned = store.observe_profile(&profile_a, 30, 1).unwrap();
    assert_eq!(returned.state.profile_activation_epoch, Some(3));
    assert_eq!(store.rotation_events().unwrap().len(), 2);
    assert_eq!(
        store.profile_state().unwrap().profile_activation_epoch,
        Some(3)
    );
    let _ = std::fs::remove_dir_all(root);
}

fn populate_every_restore_table(store: &SynapseStore, seed: &str) {
    // Differs between the capture and live seeds, so the restore tests can
    // tell a counter copied from the capture from the live one.
    let run_seq = 70 + seed.len();
    store.next_module_generation().unwrap();
    store
            .store
            .with_conn(|connection| {
                connection.execute_batch(&format!(
                    r#"
                    UPDATE module_meta
                    SET module_generation = 71, table_epoch = 72
                    WHERE id = 0;
                    INSERT INTO jobs (
                        job_id, request_key, request_digest, kind, module_generation,
                        state, created_ms, updated_ms, result_retention_ttl_ms,
                        terminal_at_ms, params_json, page_count
                    ) VALUES ('job-{seed}', 'key-{seed}', 'digest-{seed}', 'embed.batch',
                              1, 'done', 1, 2, 100, 2, X'7B7D', 1);
                    INSERT INTO media_objects (
                        id, owner, mime, bytes, sha256, state, received, retained_ms
                    ) VALUES ('object-{seed}', 'owner-{seed}', 'audio/wav', 100,
                              'sha-{seed}', 'committed', 100, 3600000);
                    INSERT INTO media_jobs (
                        id, owner, client_id, binding, lane, object_id, state,
                        accepted_ms, retained_ms, result
                    ) VALUES ('media-{seed}', 'owner-{seed}', 'client-{seed}', '{{}}',
                              'speech-cuda', 'object-{seed}', 'done', 1, 3600000, '{{}}');
                    INSERT INTO media_observation_pages (job_id, part, page, data)
                        VALUES ('media-{seed}', 'encoder_output', 0, X'00000000');
                    INSERT INTO result_pages (
                        request_digest, page_no, page_json, committed_at
                    ) VALUES ('digest-{seed}', 0, X'7B7D', 2);
                    INSERT INTO checkpoints (
                        request_digest, item_id, result, page_no, committed_at
                    ) VALUES ('digest-{seed}', 'item-{seed}', X'7B7D', 0, 2);
                    INSERT INTO models (
                        model_id, engine, task, fingerprint, config_json, created_ms, updated_ms
                    ) VALUES ('model-{seed}', 'llama', 'generate', 'fingerprint-{seed}', X'7B7D', 1, 2);
                    UPDATE profile_state
                    SET snapshot_json = '{{}}', revisioned_machine_profile_hash = 'profile-{seed}',
                        profile_activation_epoch = 1
                    WHERE id = 0;
                    INSERT INTO profile_rotation_events (
                        event_id, new_revisioned_machine_profile_hash,
                        new_profile_activation_epoch, changed_fields_json,
                        current_snapshot_json, observed_at_ms, module_generation, created_at_ms
                    ) VALUES ('rotation-{seed}', 'profile-{seed}', 1, '[]', '{{}}', 1, 1, 1);
                    INSERT INTO catalog_installs (catalog_id, manifest_digest, backend)
                    VALUES ('catalog-{seed}', 'manifest-{seed}', 'metal');
                    INSERT INTO catalog_install_members (
                        catalog_id, manifest_digest, backend, path, digest
                    ) VALUES ('catalog-{seed}', 'manifest-{seed}', 'metal', 'model.safetensors',
                              'blob-{seed}');
                    INSERT INTO catalog_file_verifications VALUES (
                        'catalog-{seed}', 'manifest-{seed}', 'metal', 'model.safetensors',
                        'blob-{seed}', '1', '2', '3', '4', '5');
                    INSERT INTO download_acquisitions (job_id, digest, newly_published)
                    VALUES ('download-{seed}', 'blob-{seed}', 1);
                    INSERT INTO download_key_bindings (request_key, request_digest, job_id)
                    VALUES ('download-key-{seed}', 'download-digest-{seed}', 'download-{seed}');
                    INSERT INTO catalog_self_checks (
                        check_id, catalog_id, manifest_digest, backend, fingerprint,
                        engine_identity_json, os_build, fixture_revision, state, generation
                    ) VALUES ('check-{seed}', 'catalog-{seed}', 'manifest-{seed}', 'metal',
                              'fingerprint-{seed}', '{{}}', 'os', '1', 'passed', 1);
                    UPDATE self_check_run_seq SET value = {run_seq} WHERE id = 0;
                    "#
                ))?;
                Ok(())
            })
            .unwrap();
}

fn restore_application_tables() -> Vec<&'static str> {
    RESTORE_APPLICATION_TABLES.to_vec()
}

fn table_rows(store: &SynapseStore, table: &str) -> Vec<Vec<rusqlite::types::Value>> {
    store
        .store
        .with_conn(|connection| {
            let mut statement =
                connection.prepare(&format!("SELECT * FROM \"{table}\" ORDER BY rowid"))?;
            let columns = statement.column_count();
            let rows = statement
                .query_map([], |row| {
                    (0..columns)
                        .map(|index| row.get(index))
                        .collect::<rusqlite::Result<Vec<_>>>()
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        })
        .unwrap()
}

pub(super) fn table_count(store: &SynapseStore, table: &str) -> i64 {
    store
        .store
        .with_conn(|connection| {
            connection.query_row(&format!("SELECT COUNT(*) FROM \"{table}\""), [], |row| {
                row.get(0)
            })
        })
        .unwrap()
}

#[test]
fn restore_policy_classifies_every_application_table() {
    let application = RESTORE_APPLICATION_TABLES
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let cleared = RESTORE_CLEAR_TABLES
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    assert_eq!(cleared, application);
}

#[test]
fn restore_keeps_live_outbox_and_forward_only_findings_generation() {
    let (capture_root, capture_descriptor) = temp_descriptor("restore-event-capture");
    let capture = SynapseStore::open(&capture_descriptor).unwrap();
    populate_every_restore_table(&capture, "capture");
    capture.store.with_conn_fenced(|tx| tx.execute_batch(
            "UPDATE findings_state SET digest='captured',findings_generation=4; \
             INSERT INTO event_outbox(event_id,subject,body,created_at) VALUES('capture-event','event.synapse.findings_changed.v1','{}',1);"
        )).unwrap();
    let (live_root, live_descriptor) = temp_descriptor("restore-event-live");
    let live = SynapseStore::open(&live_descriptor).unwrap();
    populate_every_restore_table(&live, "live");
    live.store.with_conn_fenced(|tx| tx.execute_batch(
            "UPDATE findings_state SET digest='live',findings_generation=9; \
             INSERT INTO event_outbox(event_id,subject,body,created_at) VALUES('live-event','event.synapse.findings_changed.v1','{}',1);"
        )).unwrap();
    drop(live);
    drop(capture);
    SynapseStore::restore_from_capture(
        &live_descriptor,
        &sqlite_path(&capture_descriptor).unwrap(),
    )
    .unwrap();
    let restored = SynapseStore::open(&live_descriptor).unwrap();
    restored
        .store
        .with_conn(|c| {
            let generation: i64 =
                c.query_row("SELECT findings_generation FROM findings_state", [], |r| {
                    r.get(0)
                })?;
            assert_eq!(generation, 9);
            let digest: String =
                c.query_row("SELECT digest FROM findings_state", [], |r| r.get(0))?;
            assert_eq!(digest, "live");
            let captured: i64 = c.query_row(
                "SELECT count(*) FROM event_outbox WHERE event_id='capture-event'",
                [],
                |r| r.get(0),
            )?;
            let live: i64 = c.query_row(
                "SELECT count(*) FROM event_outbox WHERE event_id='live-event'",
                [],
                |r| r.get(0),
            )?;
            assert_eq!((captured, live), (0, 1));
            Ok(())
        })
        .unwrap();
    restored
        .record_findings_digest("post-restore", "ok", 2)
        .unwrap();
    let generation: i64 = restored
        .store
        .with_conn(|c| {
            c.query_row("SELECT findings_generation FROM findings_state", [], |r| {
                r.get(0)
            })
        })
        .unwrap();
    assert_eq!(generation, 10);
    drop(restored);
    std::fs::remove_dir_all(live_root).unwrap();
    std::fs::remove_dir_all(capture_root).unwrap();
}

#[test]
fn restore_clears_rebuildable_state_and_preserves_live_only_tables() {
    let (capture_root, capture_descriptor) = temp_descriptor("restore-capture-all");
    let capture = SynapseStore::open(&capture_descriptor).unwrap();
    populate_every_restore_table(&capture, "capture");
    for table in restore_application_tables() {
        assert!(
            table_count(&capture, table) > 0,
            "capture table {table} is empty"
        );
    }
    let capture_path = sqlite_path(&capture_descriptor).unwrap();
    drop(capture);

    let (live_root, live_descriptor) = temp_descriptor("restore-live-all");
    let live = SynapseStore::open(&live_descriptor).unwrap();
    populate_every_restore_table(&live, "live");
    let live_only_before = RESTORE_LIVE_ONLY_TABLES
        .iter()
        .map(|table| (*table, table_rows(&live, table)))
        .chain(std::iter::once((
            "sqlite_sequence",
            table_rows(&live, "sqlite_sequence"),
        )))
        .collect::<BTreeMap<_, _>>();
    drop(live);

    let report = SynapseStore::restore_from_capture(&live_descriptor, &capture_path).unwrap();
    let restored = SynapseStore::open(&live_descriptor).unwrap();
    assert!(report.imported_rows.is_empty());
    for table in restore_application_tables() {
        assert_eq!(
            table_count(&restored, table),
            0,
            "restore kept table {table}"
        );
    }
    for (table, rows) in live_only_before {
        assert_eq!(
            table_rows(&restored, table),
            rows,
            "live framework table {table} changed during restore"
        );
    }
    drop(restored);
    let _ = std::fs::remove_dir_all(capture_root);
    let _ = std::fs::remove_dir_all(live_root);
}

#[test]
fn restore_rolls_back_all_tables_after_mid_reset_failure() {
    let (capture_root, capture_descriptor) = temp_descriptor("restore-capture-rollback");
    let capture = SynapseStore::open(&capture_descriptor).unwrap();
    populate_every_restore_table(&capture, "capture");
    let capture_path = sqlite_path(&capture_descriptor).unwrap();
    drop(capture);

    let (live_root, live_descriptor) = temp_descriptor("restore-live-rollback");
    let live = SynapseStore::open(&live_descriptor).unwrap();
    populate_every_restore_table(&live, "live");
    let mut tables = restore_application_tables();
    tables.extend_from_slice(RESTORE_LIVE_ONLY_TABLES);
    tables.push("sqlite_sequence");
    let before = tables
        .iter()
        .map(|table| (*table, table_rows(&live, table)))
        .collect::<BTreeMap<_, _>>();

    FAIL_RESTORE_AFTER_TABLE.with(|table| table.set(Some("jobs")));
    let error = live.import_migrated_capture(&capture_path).unwrap_err();
    FAIL_RESTORE_AFTER_TABLE.with(|table| table.set(None));
    assert!(error.to_string().contains("simulated restore interruption"));
    for (table, rows) in before {
        assert_eq!(
            table_rows(&live, table),
            rows,
            "failed reset changed table {table}"
        );
    }
    drop(live);
    let _ = std::fs::remove_dir_all(capture_root);
    let _ = std::fs::remove_dir_all(live_root);
}

#[test]
fn restore_import_refuses_a_held_target_store_lease_without_changes() {
    let (capture_root, capture_descriptor) = temp_descriptor("restore-capture-lease");
    let capture = SynapseStore::open(&capture_descriptor).unwrap();
    populate_every_restore_table(&capture, "capture");
    let capture_path = sqlite_path(&capture_descriptor).unwrap();
    drop(capture);

    let (live_root, live_descriptor) = temp_descriptor("restore-live-lease");
    let live = SynapseStore::open(&live_descriptor).unwrap();
    populate_every_restore_table(&live, "live");
    let before = table_rows(&live, "jobs");
    let error = SynapseStore::restore_from_capture(&live_descriptor, &capture_path).unwrap_err();
    let rendered = error.to_string();
    assert!(rendered.contains("target store lease"), "{rendered}");
    assert!(rendered.contains("store.db"), "{rendered}");
    assert_eq!(table_rows(&live, "jobs"), before);
    drop(live);
    let _ = std::fs::remove_dir_all(capture_root);
    let _ = std::fs::remove_dir_all(live_root);
}

#[test]
fn restore_import_refuses_a_schema_ahead_capture_by_typed_arm() {
    let (capture_root, capture_descriptor) = temp_descriptor("restore-capture-ahead");
    let chain_max = newest_schema_version();
    let mut longer = MIGRATIONS.to_vec();
    longer.push(Migration {
        version: chain_max + 1,
        statements: "CREATE TABLE future_only (id INTEGER PRIMARY KEY)",
    });
    let capture_store = open_sqlite(&capture_descriptor).unwrap();
    capture_store.migrate(NAMESPACE, &longer).unwrap();
    drop(capture_store);

    let (live_root, live_descriptor) = temp_descriptor("restore-live-ahead");
    let capture_path = sqlite_path(&capture_descriptor).unwrap();
    let error = SynapseStore::restore_from_capture(&live_descriptor, &capture_path).unwrap_err();
    assert!(matches!(
        error,
        SynapseStoreError::SchemaAheadOfBinary {
            recorded,
            chain_max: seen,
        } if recorded == chain_max + 1 && seen == chain_max
    ));
    assert!(!sqlite_path(&live_descriptor).unwrap().exists());
    let _ = std::fs::remove_dir_all(capture_root);
    let _ = std::fs::remove_dir_all(live_root);
}

#[test]
fn restore_import_migrates_a_v19_capture_and_drops_knob_schema() {
    let (capture_root, capture_descriptor) = temp_descriptor("restore-capture-behind");
    let capture_store = open_sqlite(&capture_descriptor).unwrap();
    capture_store.migrate(NAMESPACE, &MIGRATIONS[..19]).unwrap();
    drop(capture_store);

    let (live_root, live_descriptor) = temp_descriptor("restore-live-behind");
    let capture_path = sqlite_path(&capture_descriptor).unwrap();
    let count_knob_objects = |path: &Path| {
        rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .unwrap()
            .query_row(
                "SELECT count(*) FROM sqlite_schema WHERE tbl_name = 'knob_assignments'",
                [],
                |row| row.get::<_, u32>(0),
            )
            .unwrap()
    };
    // Version 19 still has the table, its primary-key autoindex and the lookup index.
    assert_eq!(count_knob_objects(&capture_path), 3);
    SynapseStore::restore_from_capture(&live_descriptor, &capture_path).unwrap();
    assert_eq!(count_knob_objects(&capture_path), 0);
    assert_eq!(
        count_knob_objects(&sqlite_path(&live_descriptor).unwrap()),
        0
    );
    let _ = std::fs::remove_dir_all(capture_root);
    let _ = std::fs::remove_dir_all(live_root);
}

#[test]
fn profile_observation_recreates_the_empty_row_after_restore() {
    let (root, descriptor) = temp_descriptor("restore-empty-profile");
    let store = SynapseStore::open(&descriptor).unwrap();
    store
        .store
        .with_conn(|connection| {
            connection.execute("DELETE FROM profile_state", [])?;
            Ok(())
        })
        .unwrap();
    let profile = MachineProfile {
        os_build: "os".to_string(),
        arch: "arch".to_string(),
        chip_model: "chip".to_string(),
        ram_class: "ram".to_string(),
        ane_subtype: None,
        engine_identities: Vec::new(),
    };
    let activation = store.observe_profile(&profile, 1, 1).unwrap();
    assert_eq!(activation.state.profile_activation_epoch, Some(1));
    assert_eq!(table_count(&store, "profile_state"), 1);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn reopen_above_threshold_reclaims_freelist_and_shrinks_file() {
    let (root, descriptor) = temp_descriptor("reopen-above-threshold");
    let db_path = match &descriptor.backend {
        StorageBackend::Sqlite { path } => PathBuf::from(path),
        _ => unreachable!(),
    };
    let store = SynapseStore::open(&descriptor).unwrap();
    // Insert enough data to exceed RECLAIM_FREELIST_MIN_BYTES (64 MiB = 16,384 pages at 4 KiB).
    // 66 chunks of 1 MiB each = 66 MiB.
    store
        .store
        .with_conn(|conn| {
            conn.execute(
                "CREATE TABLE bloat_seed (id INTEGER PRIMARY KEY, data BLOB)",
                [],
            )?;
            let chunk = vec![0xfeu8; 1024 * 1024];
            let mut stmt = conn.prepare("INSERT INTO bloat_seed (data) VALUES (?1)")?;
            for _ in 0..66 {
                stmt.execute(params![&chunk])?;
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
    drop(store);

    let file_size_before = std::fs::metadata(&db_path).unwrap().len();
    assert!(file_size_before >= 64 * 1024 * 1024);

    let reopened = SynapseStore::open(&descriptor).unwrap();
    let freelist_after = reopened.freelist_count().unwrap();
    let file_size_after = std::fs::metadata(&db_path).unwrap().len();

    assert_eq!(freelist_after, 0);
    assert!(
        file_size_after < file_size_before / 10,
        "expected file to shrink: before={file_size_before}, after={file_size_after}"
    );

    drop(reopened);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn reopen_below_threshold_does_not_vacuum() {
    let (root, descriptor) = temp_descriptor("reopen-below-threshold");
    let store = SynapseStore::open(&descriptor).unwrap();
    // Insert a small amount below 64 MiB: 512 KiB (128 pages).
    store
        .store
        .with_conn(|conn| {
            conn.execute(
                "CREATE TABLE small_bloat (id INTEGER PRIMARY KEY, data BLOB)",
                [],
            )?;
            let chunk = vec![0x42u8; 1024];
            let mut stmt = conn.prepare("INSERT INTO small_bloat (data) VALUES (?1)")?;
            for _ in 0..512 {
                stmt.execute(params![&chunk])?;
            }
            drop(stmt);
            conn.execute("DELETE FROM small_bloat", [])?;
            Ok(())
        })
        .unwrap();

    let freelist_before = store.freelist_count().unwrap();
    let page_count_before = store.page_count().unwrap();
    let page_size = store.page_size().unwrap();
    // Free pages must satisfy the ratio threshold (>= page_count / 2) so that
    // the byte threshold alone protects against vacuuming.
    assert!(freelist_before >= 100);
    assert!(
        freelist_before >= page_count_before / RECLAIM_FREELIST_PAGE_RATIO_DIVISOR,
        "freelist={freelist_before}, page_count={page_count_before}"
    );
    assert!(freelist_before * page_size < RECLAIM_FREELIST_MIN_BYTES);
    drop(store);

    let reopened = SynapseStore::open(&descriptor).unwrap();
    let freelist_after = reopened.freelist_count().unwrap();

    // Freelist count must remain unchanged because no VACUUM ran.
    assert_eq!(freelist_after, freelist_before);

    drop(reopened);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
#[ignore]
fn drill_bloat_reclaim_measured() {
    let (root, descriptor) = temp_descriptor("drill-bloat");
    let db_path = match &descriptor.backend {
        StorageBackend::Sqlite { path } => PathBuf::from(path),
        _ => unreachable!(),
    };
    let store = SynapseStore::open(&descriptor).expect("scratch store opens");
    // Bloat the scratch store past the threshold: 100 MB of blob rows
    store
        .store
        .with_conn(|conn| {
            conn.execute(
                "CREATE TABLE drill_bloat (id INTEGER PRIMARY KEY, payload BLOB)",
                [],
            )?;
            let chunk = vec![0xabu8; 1024 * 1024];
            let mut stmt = conn.prepare("INSERT INTO drill_bloat (payload) VALUES (?1)")?;
            for _ in 0..100 {
                stmt.execute(params![&chunk])?;
            }
            drop(stmt);
            conn.execute("DELETE FROM drill_bloat", [])?;
            Ok(())
        })
        .expect("bloat inserted and deleted");

    let page_size = store.page_size().unwrap();
    let page_count_before = store.page_count().unwrap();
    let freelist_count_before = store.freelist_count().unwrap();
    drop(store);

    let file_size_before = std::fs::metadata(&db_path).unwrap().len();

    println!("\n=== MEASURED DRILL: BEFORE RECLAIM ===");
    println!("Database path: {}", db_path.display());
    println!("Page size: {page_size} bytes");
    println!("Page count before: {page_count_before}");
    println!("Freelist count before: {freelist_count_before}");
    println!(
        "Freelist bytes before: {} bytes ({:.2} MiB)",
        freelist_count_before * page_size,
        (freelist_count_before * page_size) as f64 / (1024.0 * 1024.0)
    );
    println!(
        "File size before: {file_size_before} bytes ({:.2} MiB)",
        file_size_before as f64 / (1024.0 * 1024.0)
    );

    let reopened = SynapseStore::open(&descriptor).expect("reopen triggers guarded vacuum");

    let page_count_after = reopened.page_count().unwrap();
    let freelist_count_after = reopened.freelist_count().unwrap();
    let file_size_after = std::fs::metadata(&db_path).unwrap().len();

    println!("=== MEASURED DRILL: AFTER RECLAIM ===");
    println!("Page count after: {page_count_after}");
    println!("Freelist count after: {freelist_count_after}");
    println!(
        "Freelist bytes after: {} bytes",
        freelist_count_after * page_size
    );
    println!(
        "File size after: {file_size_after} bytes ({:.2} MiB)",
        file_size_after as f64 / (1024.0 * 1024.0)
    );
    println!(
        "Freelist reduction: {} -> {}",
        freelist_count_before, freelist_count_after
    );
    println!(
        "File size reduction: {} -> {} bytes ({:.2} MiB -> {:.2} MiB)",
        file_size_before,
        file_size_after,
        file_size_before as f64 / (1024.0 * 1024.0),
        file_size_after as f64 / (1024.0 * 1024.0)
    );

    assert_eq!(freelist_count_after, 0);
    assert!(file_size_after < file_size_before / 10);
    let _ = std::fs::remove_dir_all(root);
}

/// In-memory stand-in for the model cache: blob sizes by digest and pinned
/// digests.
#[derive(Default)]
struct FakeBlobCache {
    blobs: std::cell::RefCell<BTreeMap<String, u64>>,
    pins: std::cell::RefCell<BTreeSet<String>>,
}

impl FakeBlobCache {
    fn publish(&self, digest: &str, size: u64) {
        self.blobs.borrow_mut().insert(digest.to_string(), size);
    }

    fn has_blob(&self, digest: &str) -> bool {
        self.blobs.borrow().contains_key(digest)
    }

    fn pin(&self, digest: &str) {
        self.pins.borrow_mut().insert(digest.to_string());
    }

    fn pinned(&self, digest: &str) -> bool {
        self.pins.borrow().contains(digest)
    }
}

impl CatalogBlobCache for FakeBlobCache {
    fn blob_size(&self, digest: &str) -> std::io::Result<Option<u64>> {
        Ok(self.blobs.borrow().get(digest).copied())
    }

    fn is_pinned(&self, digest: &str) -> std::io::Result<bool> {
        Ok(self.pinned(digest))
    }

    fn remove_pins(&self, digest: &str) -> std::io::Result<()> {
        self.pins.borrow_mut().remove(digest);
        Ok(())
    }

    fn delete_blob(&self, digest: &str) -> std::io::Result<u64> {
        Ok(self.blobs.borrow_mut().remove(digest).unwrap_or(0))
    }
}

/// A blob digest made of one repeated hex character.
fn blob(seed: char) -> String {
    seed.to_string().repeat(64)
}

fn download_request<'a>(
    request_key: &'a str,
    request_digest: &'a str,
    params_json: &'a Value,
    now_ms: u64,
    entry_complete: bool,
) -> DownloadJobRequest<'a> {
    DownloadJobRequest {
        request_key,
        request_digest,
        module_generation: 1,
        params_json,
        now_ms,
        result_retention_ttl_ms: 1_000,
        entry_complete,
        committed_reuse_ms: None,
    }
}

fn admit_download(
    store: &SynapseStore,
    request_key: &str,
    request_digest: &str,
    now_ms: u64,
) -> JobRecord {
    let params = serde_json::json!({ "request_digest": request_digest });
    store
        .admit_download_job(&download_request(
            request_key,
            request_digest,
            &params,
            now_ms,
            false,
        ))
        .unwrap()
        .record()
        .clone()
}

fn install(catalog_id: &str, backend: &str, members: &[(&str, &str)]) -> CatalogInstallRecord {
    CatalogInstallRecord {
        catalog_id: catalog_id.to_string(),
        manifest_digest: format!("manifest-{catalog_id}"),
        backend: backend.to_string(),
        members: members
            .iter()
            .map(|(path, digest)| CatalogInstallMember {
                path: (*path).to_string(),
                digest: (*digest).to_string(),
            })
            .collect(),
    }
}

fn acquisitions(store: &SynapseStore, job_id: &str) -> Vec<(String, bool)> {
    store
        .download_acquisitions(job_id)
        .unwrap()
        .into_iter()
        .map(|row| (row.digest, row.newly_published))
        .collect()
}

fn job_state(store: &SynapseStore, job_id: &str) -> String {
    store.get_job_at(job_id, 0).unwrap().unwrap().state
}

fn applied(transition: DownloadTransition) -> (JobRecord, DownloadCleanup) {
    match transition {
        DownloadTransition::Applied { record, cleanup } => (record, cleanup),
        other => panic!("expected the transition to apply, got {other:?}"),
    }
}

#[test]
fn download_admission_shares_one_job_per_entry_manifest_and_binds_keys() {
    let (root, descriptor) = temp_descriptor("download-admission");
    let store = SynapseStore::open(&descriptor).unwrap();
    let params = serde_json::json!({ "catalog_id": "gte-modernbert-base" });

    let DownloadAdmission::Created(job) = store
        .admit_download_job(&download_request("key-a", "digest-1", &params, 10, false))
        .unwrap()
    else {
        panic!("the first download of a manifest mints a job");
    };
    assert_eq!(job.kind, DOWNLOAD_JOB_KIND);
    assert_eq!(job.state, DOWNLOAD_STATE_QUEUED);
    assert_eq!(job.request_key, format!("models.download:{}", job.job_id));
    assert_eq!(job.execution_expires_ms, None);
    assert_eq!(job.params_json.as_ref(), Some(&params));

    // A second key for the same manifest attaches to the same job.
    assert_eq!(
        store
            .admit_download_job(&download_request("key-b", "digest-1", &params, 11, false))
            .unwrap(),
        DownloadAdmission::Attached(job.clone())
    );
    // Reusing a key for another manifest is refused.
    match store.admit_download_job(&download_request("key-a", "digest-2", &params, 12, false)) {
        Err(SynapseStoreError::IdempotencyConflict {
            existing_digest,
            requested_digest,
            ..
        }) => {
            assert_eq!(existing_digest, "digest-1");
            assert_eq!(requested_digest, "digest-2");
        }
        other => panic!("expected an idempotency conflict, got {other:?}"),
    }
    // Another manifest gets its own job.
    let other = admit_download(&store, "key-c", "digest-2", 13);
    assert_ne!(other.job_id, job.job_id);

    applied(store.commit_download_job(&job.job_id, &[], 20).unwrap());
    // While the entry is complete the key keeps returning its committed job.
    let DownloadAdmission::Attached(committed) = store
        .admit_download_job(&download_request("key-a", "digest-1", &params, 21, true))
        .unwrap()
    else {
        panic!("a complete entry returns the committed job");
    };
    assert_eq!(committed.job_id, job.job_id);
    assert_eq!(committed.state, DOWNLOAD_STATE_COMMITTED);

    // Once the entry is incomplete the key binds to a fresh job, and a key
    // still bound to the committed job attaches to that fresh job.
    let DownloadAdmission::Created(repair) = store
        .admit_download_job(&download_request("key-a", "digest-1", &params, 22, false))
        .unwrap()
    else {
        panic!("an incomplete entry mints a new job");
    };
    assert_ne!(repair.job_id, job.job_id);
    assert_eq!(
        store.download_key_binding("key-a").unwrap().unwrap().job_id,
        repair.job_id
    );
    assert_eq!(
        store
            .admit_download_job(&download_request("key-b", "digest-1", &params, 23, false))
            .unwrap(),
        DownloadAdmission::Attached(repair.clone())
    );
    assert_eq!(
        store
            .active_download_job("digest-1")
            .unwrap()
            .unwrap()
            .job_id,
        repair.job_id
    );
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn download_jobs_are_exempt_from_execution_ttl_and_purge_drops_their_bindings() {
    let (root, descriptor) = temp_descriptor("download-ttl");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    let download = admit_download(&store, "key-a", "digest-1", 10);
    let running = admit_download(&store, "key-b", "digest-2", 10);
    let load = store
        .admit_job(
            "load-key",
            "load-digest",
            "model.load",
            1,
            &serde_json::json!({}),
            10,
            100,
            1_000,
        )
        .unwrap()
        .record()
        .clone();

    // Far past any execution TTL: the load job expires, downloads do not.
    store.purge_expired_jobs(1_000_000).unwrap();
    assert_eq!(job_state(&store, &load.job_id), JOB_STATE_FAILED_TRANSIENT);
    assert_eq!(
        store
            .get_job_at(&download.job_id, 1_000_000)
            .unwrap()
            .unwrap()
            .state,
        DOWNLOAD_STATE_QUEUED
    );
    // The generic restart sweep leaves downloads to their own startup path.
    store
        .fail_prior_generation_incomplete_jobs(5, &serde_json::json!({}), 1_000_001)
        .unwrap();
    assert_eq!(job_state(&store, &download.job_id), DOWNLOAD_STATE_QUEUED);

    applied(
        store
            .end_download_job(&download.job_id, DownloadEnd::Cancelled, &cache, 2_000_000)
            .unwrap(),
    );
    store.purge_expired_jobs(2_000_999).unwrap();
    assert!(store.get_job_at(&download.job_id, 0).unwrap().is_some());
    assert!(store.download_key_binding("key-a").unwrap().is_some());

    // Retention elapsed: the terminal job and its binding go together; the
    // non-terminal job and its binding stay.
    store.purge_expired_jobs(2_001_000).unwrap();
    assert!(store.get_job_at(&download.job_id, 0).unwrap().is_none());
    assert!(store.download_key_binding("key-a").unwrap().is_none());
    assert_eq!(job_state(&store, &running.job_id), DOWNLOAD_STATE_QUEUED);
    assert_eq!(
        store.download_key_binding("key-b").unwrap().unwrap().job_id,
        running.job_id
    );
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn publication_marks_only_absent_blobs_newly_published_and_stops_once_terminal() {
    let (root, descriptor) = temp_descriptor("download-publication");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    cache.publish(&blob('a'), 5);
    let job = admit_download(&store, "key-a", "digest-1", 10);
    assert!(store
        .advance_download_job(&job.job_id, DOWNLOAD_STATE_DOWNLOADING, 11)
        .unwrap());

    assert_eq!(
        store
            .record_download_publication(&job.job_id, &blob('b'), &cache)
            .unwrap(),
        DownloadPublication::Proceed {
            newly_published: true
        }
    );
    assert_eq!(
        store
            .record_download_publication(&job.job_id, &blob('a'), &cache)
            .unwrap(),
        DownloadPublication::Proceed {
            newly_published: false
        }
    );
    // A prefixed, upper-case digest names the same row.
    let prefixed = format!("sha256:{}", blob('b').to_ascii_uppercase());
    store
        .record_download_publication(&job.job_id, &prefixed, &cache)
        .unwrap();
    assert_eq!(
        acquisitions(&store, &job.job_id),
        vec![(blob('a'), false), (blob('b'), true)]
    );

    applied(
        store
            .end_download_job(&job.job_id, DownloadEnd::Cancelled, &cache, 12)
            .unwrap(),
    );
    let DownloadPublication::Stopped(stopped) = store
        .record_download_publication(&job.job_id, &blob('c'), &cache)
        .unwrap()
    else {
        panic!("a terminal job must not publish");
    };
    assert_eq!(stopped.state, DOWNLOAD_STATE_CANCELLED);
    assert!(acquisitions(&store, &job.job_id).is_empty());
    assert!(!store
        .advance_download_job(&job.job_id, DOWNLOAD_STATE_VERIFYING, 13)
        .unwrap());
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn reuse_root_writes_a_not_newly_published_row_only_for_a_present_blob_of_its_size() {
    let (root, descriptor) = temp_descriptor("download-reuse");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    cache.publish(&blob('a'), 5);
    let job = admit_download(&store, "key-a", "digest-1", 10);

    assert_eq!(
        store
            .root_reused_download_blob(&job.job_id, &blob('b'), 5, &cache)
            .unwrap(),
        DownloadReuse::Absent
    );
    assert_eq!(
        store
            .root_reused_download_blob(&job.job_id, &blob('a'), 6, &cache)
            .unwrap(),
        DownloadReuse::Absent
    );
    assert!(acquisitions(&store, &job.job_id).is_empty());
    assert_eq!(
        store
            .root_reused_download_blob(&job.job_id, &blob('a'), 5, &cache)
            .unwrap(),
        DownloadReuse::Rooted
    );
    assert_eq!(acquisitions(&store, &job.job_id), vec![(blob('a'), false)]);

    // Rooting a blob this job itself published keeps it newly published.
    store
        .record_download_publication(&job.job_id, &blob('b'), &cache)
        .unwrap();
    cache.publish(&blob('b'), 3);
    assert_eq!(
        store
            .root_reused_download_blob(&job.job_id, &blob('b'), 3, &cache)
            .unwrap(),
        DownloadReuse::Rooted
    );
    assert_eq!(
        acquisitions(&store, &job.job_id),
        vec![(blob('a'), false), (blob('b'), true)]
    );

    // Cleanup deletes what the job published and never what it reused.
    let (_, cleanup) = applied(
        store
            .end_download_job(&job.job_id, DownloadEnd::Cancelled, &cache, 11)
            .unwrap(),
    );
    assert_eq!(cleanup.deleted_blobs, vec![blob('b')]);
    assert!(cache.has_blob(&blob('a')));
    assert!(!cache.has_blob(&blob('b')));
    assert!(matches!(
        store
            .root_reused_download_blob(&job.job_id, &blob('a'), 5, &cache)
            .unwrap(),
        DownloadReuse::Stopped(_)
    ));
    assert!(acquisitions(&store, &job.job_id).is_empty());
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn commit_writes_installs_drops_acquisitions_and_wins_exactly_once() {
    let (root, descriptor) = temp_descriptor("download-commit");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    cache.publish(&blob('b'), 2);
    let job = admit_download(&store, "key-a", "digest-1", 10);
    store
        .record_download_publication(&job.job_id, &blob('a'), &cache)
        .unwrap();
    cache.publish(&blob('a'), 1);
    store
        .root_reused_download_blob(&job.job_id, &blob('b'), 2, &cache)
        .unwrap();

    let installs = vec![
        install(
            "gte",
            "metal",
            &[
                ("model.safetensors", &blob('a')),
                ("tokenizer.json", &blob('b')),
            ],
        ),
        install("gte", "ane", &[("tokenizer.json", &blob('b'))]),
    ];
    let (record, cleanup) = applied(
        store
            .commit_download_job(&job.job_id, &installs, 20)
            .unwrap(),
    );
    assert_eq!(record.state, DOWNLOAD_STATE_COMMITTED);
    assert_eq!(record.terminal_at_ms, Some(20));
    assert_eq!(cleanup, DownloadCleanup::default());
    let mut expected = installs.clone();
    expected.sort_by(|left, right| left.backend.cmp(&right.backend));
    assert_eq!(store.catalog_installs("gte").unwrap(), expected);
    assert!(acquisitions(&store, &job.job_id).is_empty());

    // The commit won; a second commit, a cancel and a failure all lose and
    // change nothing.
    assert_eq!(
        store.commit_download_job(&job.job_id, &[], 21).unwrap(),
        DownloadTransition::Unchanged(Some(record.clone()))
    );
    assert_eq!(
        store
            .end_download_job(&job.job_id, DownloadEnd::Cancelled, &cache, 22)
            .unwrap(),
        DownloadTransition::Unchanged(Some(record.clone()))
    );
    let error = serde_json::json!({ "code": "download_failed" });
    assert_eq!(
        store
            .end_download_job(
                &job.job_id,
                DownloadEnd::Failed { error_json: &error },
                &cache,
                23
            )
            .unwrap(),
        DownloadTransition::Unchanged(Some(record))
    );
    assert!(cache.has_blob(&blob('a')) && cache.has_blob(&blob('b')));
    assert_eq!(store.catalog_installs("gte").unwrap(), expected);

    // A later repair commit replaces the member set of the same record.
    let repair = admit_download(&store, "key-a", "digest-1", 30);
    assert_ne!(repair.job_id, job.job_id);
    let replacement = install(
        "gte",
        "metal",
        &[
            ("model.safetensors", &blob('c')),
            ("tokenizer.json", &blob('b')),
        ],
    );
    applied(
        store
            .commit_download_job(&repair.job_id, std::slice::from_ref(&replacement), 31)
            .unwrap(),
    );
    assert_eq!(
        store.catalog_installs("gte").unwrap(),
        vec![expected[0].clone(), replacement]
    );
    assert_eq!(
        store.commit_download_job("job_missing", &[], 32).unwrap(),
        DownloadTransition::Unchanged(None)
    );
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn cancel_cleanup_deletes_only_unreferenced_blobs_the_job_published() {
    let (root, descriptor) = temp_descriptor("download-cancel");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    // e: pre-existing and reused, so never deleted.
    cache.publish(&blob('e'), 50);
    let job = admit_download(&store, "key-a", "digest-1", 10);
    for (seed, size) in [('a', 1), ('b', 2), ('c', 3), ('d', 4)] {
        assert_eq!(
            store
                .record_download_publication(&job.job_id, &blob(seed), &cache)
                .unwrap(),
            DownloadPublication::Proceed {
                newly_published: true
            }
        );
        cache.publish(&blob(seed), size);
    }
    store
        .root_reused_download_blob(&job.job_id, &blob('e'), 50, &cache)
        .unwrap();

    // b: a member row of another entry's install references it.
    let other = admit_download(&store, "key-o", "digest-o", 11);
    applied(
        store
            .commit_download_job(
                &other.job_id,
                &[install("other", "metal", &[("model", &blob('b'))])],
                12,
            )
            .unwrap(),
    );
    // c: a cache.pin holds it.
    cache.pin(&blob('c'));
    // d: a free-form registration names it.
    let mut free_form = registration_fixture("llama-fixture");
    free_form.model_id = "free-form".to_string();
    free_form.model_locator = ModelAssetLocator::CacheDigest {
        digest: format!("sha256:{}", blob('d')),
    };
    store.upsert_model(&free_form, 13).unwrap();

    let (record, cleanup) = applied(
        store
            .end_download_job(&job.job_id, DownloadEnd::Cancelled, &cache, 14)
            .unwrap(),
    );
    assert_eq!(record.state, DOWNLOAD_STATE_CANCELLED);
    assert_eq!(record.error_json, None);
    assert_eq!(
        cleanup,
        DownloadCleanup {
            deleted_blobs: vec![blob('a')],
            freed_bytes: 1,
            handed_off: Vec::new(),
            kept: vec![blob('b'), blob('c'), blob('d')],
            retained: Vec::new(),
        }
    );
    assert!(!cache.has_blob(&blob('a')));
    for seed in ['b', 'c', 'd', 'e'] {
        assert!(cache.has_blob(&blob(seed)), "blob {seed} was deleted");
    }
    assert!(acquisitions(&store, &job.job_id).is_empty());

    // The cancel won: a late commit writes nothing.
    assert!(matches!(
        store
            .commit_download_job(
                &job.job_id,
                &[install("gte", "metal", &[("model", &blob('a'))])],
                15,
            )
            .unwrap(),
        DownloadTransition::Unchanged(Some(_))
    ));
    assert!(store.catalog_installs("gte").unwrap().is_empty());
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn cleanup_hands_a_shared_newly_published_blob_to_the_job_that_reused_it() {
    let (root, descriptor) = temp_descriptor("download-hand-off");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();

    // Job a publishes the blob, job b reuses it, and a is cancelled
    // before commit.
    let job_a = admit_download(&store, "key-a", "digest-a", 10);
    let job_b = admit_download(&store, "key-b", "digest-b", 10);
    store
        .record_download_publication(&job_a.job_id, &blob('a'), &cache)
        .unwrap();
    cache.publish(&blob('a'), 7);
    assert_eq!(
        store
            .root_reused_download_blob(&job_b.job_id, &blob('a'), 7, &cache)
            .unwrap(),
        DownloadReuse::Rooted
    );
    let (_, cleanup) = applied(
        store
            .end_download_job(&job_a.job_id, DownloadEnd::Cancelled, &cache, 11)
            .unwrap(),
    );
    assert_eq!(cleanup.handed_off, vec![blob('a')]);
    assert!(cleanup.deleted_blobs.is_empty());
    assert!(cache.has_blob(&blob('a')));
    assert_eq!(acquisitions(&store, &job_b.job_id), vec![(blob('a'), true)]);
    // b commits with every member present and nothing refetched.
    applied(
        store
            .commit_download_job(
                &job_b.job_id,
                &[install("shared", "metal", &[("model", &blob('a'))])],
                12,
            )
            .unwrap(),
    );
    assert!(cache.has_blob(&blob('a')));

    // Same hand-off, but the job that took the blob over then fails: the blob
    // waits for the next request under that job, which keeps its error.
    let job_c = admit_download(&store, "key-c", "digest-c", 20);
    let job_d = admit_download(&store, "key-d", "digest-d", 20);
    store
        .record_download_publication(&job_c.job_id, &blob('c'), &cache)
        .unwrap();
    cache.publish(&blob('c'), 9);
    store
        .root_reused_download_blob(&job_d.job_id, &blob('c'), 9, &cache)
        .unwrap();
    applied(
        store
            .end_download_job(&job_c.job_id, DownloadEnd::Cancelled, &cache, 21)
            .unwrap(),
    );
    let error = serde_json::json!({
        "code": "download_failed",
        "details": { "reason": "network" },
    });
    let (record, cleanup) = applied(
        store
            .end_download_job(
                &job_d.job_id,
                DownloadEnd::Failed { error_json: &error },
                &cache,
                22,
            )
            .unwrap(),
    );
    assert_eq!(record.state, DOWNLOAD_STATE_FAILED);
    assert_eq!(record.error_json, Some(error));
    assert_eq!(cleanup.retained, vec![blob('c')]);
    assert_eq!(cleanup.freed_bytes, 0);
    assert!(cache.has_blob(&blob('c')));
    assert_eq!(acquisitions(&store, &job_d.job_id), vec![(blob('c'), true)]);
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn quarantine_removes_the_blob_its_installs_members_and_pins_and_fails_holding_jobs() {
    let (root, descriptor) = temp_descriptor("download-quarantine");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    let (bad, shared, other) = (blob('a'), blob('b'), blob('c'));
    cache.publish(&bad, 10);
    cache.publish(&shared, 20);
    cache.publish(&other, 30);
    cache.pin(&bad);
    cache.pin(&shared);
    let setup = admit_download(&store, "key-setup", "digest-setup", 10);
    applied(
        store
            .commit_download_job(
                &setup.job_id,
                &[
                    install("gte", "metal", &[("model", &bad), ("tokenizer", &shared)]),
                    install("qwen", "metal", &[("model", &bad), ("tokenizer", &other)]),
                    install(
                        "rerank",
                        "metal",
                        &[("model", &other), ("tokenizer", &shared)],
                    ),
                ],
                11,
            )
            .unwrap(),
    );
    let mut free_form = registration_fixture("llama-fixture");
    free_form.model_id = "free-form".to_string();
    free_form.model_locator = ModelAssetLocator::CacheDigest {
        digest: format!("sha256:{bad}"),
    };
    store.upsert_model(&free_form, 12).unwrap();

    // A running job that reused the bad blob and published another one,
    // and a running job that never touched it.
    let holder = admit_download(&store, "key-h", "digest-h", 13);
    store
        .root_reused_download_blob(&holder.job_id, &bad, 10, &cache)
        .unwrap();
    store
        .record_download_publication(&holder.job_id, &blob('d'), &cache)
        .unwrap();
    cache.publish(&blob('d'), 4);
    let bystander = admit_download(&store, "key-x", "digest-x", 13);
    store
        .record_download_publication(&bystander.job_id, &blob('e'), &cache)
        .unwrap();
    cache.publish(&blob('e'), 5);

    store
        .store
        .with_conn_fenced(|tx| {
            tx.execute(
                "INSERT INTO catalog_file_verifications
                SELECT catalog_id, manifest_digest, backend, path, digest, '1','2','3','4','5'
                FROM catalog_install_members",
                [],
            )?;
            Ok(())
        })
        .unwrap();
    let verified_before = table_count(&store, "catalog_file_verifications");
    let error = serde_json::json!({ "code": "artifact_invalid" });
    let report = store
        .quarantine_catalog_blob(&format!("sha256:{bad}"), &error, &cache, 20)
        .unwrap();
    assert_eq!(
        report,
        QuarantineReport {
            removed_installs: vec![
                CatalogInstallKey {
                    catalog_id: "gte".to_string(),
                    manifest_digest: "manifest-gte".to_string(),
                    backend: "metal".to_string(),
                },
                CatalogInstallKey {
                    catalog_id: "qwen".to_string(),
                    manifest_digest: "manifest-qwen".to_string(),
                    backend: "metal".to_string(),
                },
            ],
            failed_jobs: vec![holder.job_id.clone()],
            freed_bytes: 10,
        }
    );
    assert_eq!(
        table_count(&store, "catalog_file_verifications"),
        verified_before - 2
    );
    assert!(!cache.has_blob(&bad));
    assert!(!cache.pinned(&bad));
    assert!(cache.pinned(&shared));
    for digest in [&shared, &other, &blob('e')] {
        assert!(cache.has_blob(digest), "blob {digest} was touched");
    }
    assert!(
        cache.has_blob(&blob('d')),
        "the failed job's good file waits for the next request"
    );
    assert!(store.catalog_installs("gte").unwrap().is_empty());
    assert!(store.catalog_installs("qwen").unwrap().is_empty());
    assert_eq!(store.catalog_installs("rerank").unwrap().len(), 1);
    // Only member rows naming the bad blob go; the others keep their blobs
    // rooted so the repair download fetches only the quarantined file.
    let members = store
        .store
        .with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT catalog_id, digest FROM catalog_install_members
                     ORDER BY catalog_id, path",
            )?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
        .unwrap();
    assert_eq!(
        members,
        vec![
            ("gte".to_string(), shared.clone()),
            ("qwen".to_string(), other.clone()),
            ("rerank".to_string(), other.clone()),
            ("rerank".to_string(), shared.clone()),
        ]
    );
    let failed = store.get_job_at(&holder.job_id, 0).unwrap().unwrap();
    assert_eq!(failed.state, DOWNLOAD_STATE_FAILED);
    assert_eq!(failed.error_json, Some(error));
    assert_eq!(
        acquisitions(&store, &holder.job_id),
        vec![(blob('d'), true)]
    );
    assert_eq!(job_state(&store, &bystander.job_id), DOWNLOAD_STATE_QUEUED);
    assert_eq!(
        acquisitions(&store, &bystander.job_id),
        vec![(blob('e'), true)]
    );
    assert!(store
        .catalog_models()
        .unwrap()
        .iter()
        .any(|model| model.model_id == "free-form"));
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn startup_fails_interrupted_download_jobs_and_keeps_what_they_published() {
    let (root, descriptor) = temp_descriptor("download-startup");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    let queued = admit_download(&store, "key-q", "digest-q", 10);
    store
        .record_download_publication(&queued.job_id, &blob('a'), &cache)
        .unwrap();
    cache.publish(&blob('a'), 3);
    let verifying = admit_download(&store, "key-v", "digest-v", 11);
    store
        .advance_download_job(&verifying.job_id, DOWNLOAD_STATE_VERIFYING, 12)
        .unwrap();
    let committed = admit_download(&store, "key-c", "digest-c", 12);
    applied(
        store
            .commit_download_job(&committed.job_id, &[], 13)
            .unwrap(),
    );
    let params = serde_json::json!({});
    let mut current = download_request("key-n", "digest-n", &params, 14, false);
    current.module_generation = 2;
    let current = store.admit_download_job(&current).unwrap().record().clone();

    let error = serde_json::json!({ "code": "module_restarted" });
    let failed = store
        .fail_interrupted_download_jobs(2, &error, &cache, 20)
        .unwrap();
    assert_eq!(
        failed,
        vec![queued.job_id.clone(), verifying.job_id.clone()]
    );
    for job_id in &failed {
        let record = store.get_job_at(job_id, 0).unwrap().unwrap();
        assert_eq!(record.state, DOWNLOAD_STATE_FAILED);
        assert_eq!(record.error_json.as_ref(), Some(&error));
    }
    assert!(cache.has_blob(&blob('a')));
    assert_eq!(
        acquisitions(&store, &queued.job_id),
        vec![(blob('a'), true)]
    );
    assert!(acquisitions(&store, &verifying.job_id).is_empty());
    assert_eq!(
        job_state(&store, &committed.job_id),
        DOWNLOAD_STATE_COMMITTED
    );
    assert_eq!(job_state(&store, &current.job_id), DOWNLOAD_STATE_QUEUED);
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

/// A failed job's files wait for the next download of them, which then answers
/// for them: its commit frees them for `models.remove`, its cancel deletes them.
#[test]
fn a_failed_download_leaves_its_files_to_the_next_request() {
    let (root, descriptor) = temp_descriptor("download-take-over");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    let error = serde_json::json!({ "code": "download_failed" });
    let fail = |key: &str, seed: char, now_ms: u64| {
        let job = admit_download(&store, key, key, now_ms);
        store
            .record_download_publication(&job.job_id, &blob(seed), &cache)
            .unwrap();
        cache.publish(&blob(seed), 5);
        applied(
            store
                .end_download_job(
                    &job.job_id,
                    DownloadEnd::Failed { error_json: &error },
                    &cache,
                    now_ms,
                )
                .unwrap(),
        );
        job
    };
    for commit in [true, false] {
        let failed = fail("digest-a", 'a', 10);
        assert_eq!(acquisitions(&store, &failed.job_id), [(blob('a'), true)]);
        let next = admit_download(&store, "digest-a", "digest-a", 11);
        assert_eq!(
            store
                .root_reused_download_blob(&next.job_id, &blob('a'), 5, &cache)
                .unwrap(),
            DownloadReuse::Rooted
        );
        assert!(acquisitions(&store, &failed.job_id).is_empty());
        assert_eq!(acquisitions(&store, &next.job_id), [(blob('a'), true)]);
        if commit {
            applied(store.commit_download_job(&next.job_id, &[], 12).unwrap());
            assert!(cache.has_blob(&blob('a')));
            assert_eq!(table_count(&store, "download_acquisitions"), 0);
            cache.delete_blob(&blob('a')).unwrap();
        } else {
            let (_, cleanup) = applied(
                store
                    .end_download_job(&next.job_id, DownloadEnd::Cancelled, &cache, 12)
                    .unwrap(),
            );
            assert_eq!(cleanup.deleted_blobs, [blob('a')]);
        }
    }
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn files_of_a_failed_download_are_deleted_after_seven_days_unless_used() {
    let (root, descriptor) = temp_descriptor("download-abandoned");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    // Not published by any job: another program put it into the shared folder.
    cache.publish(&blob('f'), 1);
    let job = admit_download(&store, "key", "digest", 10);
    for seed in ['a', 'b'] {
        store
            .record_download_publication(&job.job_id, &blob(seed), &cache)
            .unwrap();
        cache.publish(&blob(seed), 5);
    }
    let error = serde_json::json!({ "code": "download_failed" });
    let (_, cleanup) = applied(
        store
            .end_download_job(
                &job.job_id,
                DownloadEnd::Failed { error_json: &error },
                &cache,
                1_000,
            )
            .unwrap(),
    );
    assert_eq!(cleanup.retained, [blob('a'), blob('b')]);
    cache.pin(&blob('b'));

    let due = 1_000 + ABANDONED_DOWNLOAD_TTL_MS;
    // The job outlives its own retention of one second, or nobody would know
    // any more what it published.
    admit_download(&store, "other", "other", due - 1);
    assert_eq!(
        store.delete_abandoned_downloads(&cache, due - 1).unwrap(),
        0
    );
    assert!(cache.has_blob(&blob('a')));
    assert_eq!(store.delete_abandoned_downloads(&cache, due).unwrap(), 5);
    assert!(!cache.has_blob(&blob('a')));
    assert!(cache.has_blob(&blob('b')) && cache.has_blob(&blob('f')));
    assert_eq!(table_count(&store, "download_acquisitions"), 0);
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn a_repeated_request_checks_an_installed_model_again_after_the_reuse_time() {
    let (root, descriptor) = temp_descriptor("download-recheck");
    let store = SynapseStore::open(&descriptor).unwrap();
    let params = serde_json::json!({});
    let ask = |key: &str, now_ms: u64, committed_reuse_ms: Option<u64>| {
        let mut request = download_request(key, "digest", &params, now_ms, true);
        request.result_retention_ttl_ms = 1_000_000;
        request.committed_reuse_ms = committed_reuse_ms;
        store.admit_download_job(&request).unwrap().record().clone()
    };
    let first = ask("default", 10, Some(60_000));
    applied(store.commit_download_job(&first.job_id, &[], 100).unwrap());
    assert_eq!(ask("own-key", 101, None).state, DOWNLOAD_STATE_QUEUED);
    let own = ask("own-key", 102, None);
    applied(store.commit_download_job(&own.job_id, &[], 103).unwrap());

    assert_eq!(ask("default", 60_099, Some(60_000)).job_id, first.job_id);
    assert_ne!(ask("default", 60_100, Some(60_000)).job_id, first.job_id);
    assert_eq!(ask("own-key", 900_000, None).job_id, own.job_id);
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn startup_reconciliation_deletes_disallowed_and_unlisted_rows_and_skips_reserved_ids() {
    let (root, descriptor) = temp_descriptor("registration-reconcile");
    let store = SynapseStore::open(&descriptor).unwrap();
    let cache = FakeBlobCache::default();
    let registration = |model_id: &str, engine: &str, task: &str, digests: &[String]| {
        let mut config = registration_fixture("llama-fixture");
        config.model_id = model_id.to_string();
        config.engine = engine.to_string();
        config.task = task.to_string();
        if matches!(model_id, "owned-embed" | "direct-ane-embed") {
            config
                .engine_identity
                .build_flags
                .insert("profile".into(), format!("{model_id}-profile"));
        }
        config.artifact_digest = format!("sha256:{}", digests[0]);
        config.model_locator = ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", digests[0]),
        };
        config.tokenizer_locator = ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", digests[digests.len() - 1]),
        };
        config
    };
    let rows = [
        registration("minilm", "ort", "embed", &[blob('a'), blob('b')]),
        registration("bge-rerank", "llama", "rerank", &[blob('c')]),
        registration("gte-modernbert-base", "owned-metal", "embed", &[blob('d')]),
        registration("owned-embed", "owned-metal", "embed", &[blob('c')]),
        registration(
            "direct-ane-embed",
            synapse_core::ANE_DIRECT_WORKER_ENGINE,
            "embed",
            &[blob('c')],
        ),
        registration("decoder", "llama", "generate", &[blob('e')]),
        registration("removed-generator", "llama", "generate", &[blob('f')]),
    ];
    for (index, row) in rows.iter().enumerate() {
        store.upsert_model(row, 10 + index as u64).unwrap();
    }
    for seed in ['a', 'b', 'c', 'd', 'e', 'f'] {
        cache.pin(&blob(seed));
    }

    let reconciliation = store
        .reconcile_persisted_registrations(
            &|id| id == "gte-modernbert-base",
            &|id| id != "removed-generator",
            &cache,
        )
        .unwrap();
    assert_eq!(
        reconciliation.deleted,
        vec![
            ("minilm".to_string(), "ort".to_string()),
            ("bge-rerank".to_string(), "llama".to_string()),
        ]
    );
    assert_eq!(
        reconciliation
            .registrable
            .iter()
            .map(|model| model.model_id.as_str())
            .collect::<Vec<_>>(),
        vec!["owned-embed", "direct-ane-embed", "decoder"]
    );
    assert_eq!(
        reconciliation.skipped_reserved,
        vec!["gte-modernbert-base".to_string()]
    );
    assert_eq!(reconciliation.unlisted, ["removed-generator"]);
    // c stays pinned: the kept owned-metal row still names it.
    assert_eq!(
        reconciliation.unpinned_digests,
        vec![blob('a'), blob('b'), blob('f')]
    );
    for seed in ['a', 'b', 'f'] {
        assert!(!cache.pinned(&blob(seed)), "pin on {seed} was kept");
    }
    for seed in ['c', 'd', 'e'] {
        assert!(cache.pinned(&blob(seed)), "pin on {seed} was dropped");
    }
    // The reserved row stays in the table; only the disallowed rows go.
    assert_eq!(
        store
            .catalog_models()
            .unwrap()
            .iter()
            .map(|model| model.model_id.as_str())
            .collect::<Vec<_>>(),
        vec![
            "gte-modernbert-base",
            "owned-embed",
            "direct-ane-embed",
            "decoder"
        ]
    );
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

pub(super) fn temp_descriptor(label: &str) -> (std::path::PathBuf, StorageDescriptor) {
    let root = std::env::temp_dir().join(format!(
        "synapse-store-{label}-{}-{}",
        std::process::id(),
        JOB_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let descriptor = StorageDescriptor {
        module_id: "synapse".to_string(),
        storage_namespace: "default".to_string(),
        isolation: Isolation::Module,
        backend: StorageBackend::Sqlite {
            path: root.join("store.db").to_string_lossy().to_string(),
        },
    };
    (root, descriptor)
}
