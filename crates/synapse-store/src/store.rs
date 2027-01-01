use std::{
    collections::BTreeSet,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    damaged_store::KeptStore,
    sqlite_integer::{row_optional_u64, row_u64, sql_i64},
};
use cortexkit_store::{open_sqlite, Migration, SqliteStore, StoreError};
use cortexkit_store_types::StorageDescriptor;
use rusqlite::{params, OptionalExtension, Row};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use synapse_core::{EngineIdentity, Fingerprint, MachineProfile, NumericProfileId};
use thiserror::Error;

#[cfg(test)]
mod job_tests;
mod registration_reconciliation;
#[cfg(test)]
mod sqlite_upgrade_tests;

const NAMESPACE: &str = "synapse_module";

mod catalog_downloads;
mod jobs;
mod model_catalog;
mod profile;
#[cfg(test)]
#[path = "store/store_tests.rs"]
mod tests;

pub use catalog_downloads::{
    derived_verification_path, is_download_non_terminal, CatalogBlobCache, CatalogInstallKey,
    CatalogInstallMember, CatalogInstallRecord, DownloadAcquisition, DownloadAdmission,
    DownloadCleanup, DownloadEnd, DownloadJobRequest, DownloadKeyBinding, DownloadPublication,
    DownloadReuse, DownloadTransition, QuarantineReport, RegistrationReconciliation,
    ABANDONED_DOWNLOAD_TTL_MS, DOWNLOAD_JOB_KIND, DOWNLOAD_STATE_CANCELLED,
    DOWNLOAD_STATE_COMMITTED, DOWNLOAD_STATE_DOWNLOADING, DOWNLOAD_STATE_FAILED,
    DOWNLOAD_STATE_QUEUED, DOWNLOAD_STATE_VERIFYING, OWNED_EMBED_RERANK_ENGINES,
};
pub use jobs::{
    JobAdmission, JobAttemptClaim, JobRecord, JOB_STATE_DONE, JOB_STATE_FAILED_PERMANENT,
    JOB_STATE_FAILED_TRANSIENT, JOB_STATE_QUEUED, JOB_STATE_RUNNING,
};
pub use model_catalog::{
    CatalogSnapshot, ModelAssetLocator, ModelCatalogEntry, RecommendedBatch, StoredModelConfig,
};
pub use profile::{ProfileActivation, ProfileState, RotationLedgerEvent, StorageHealthInputs};

/// Minimum dead-space volume in bytes required before triggering a VACUUM.
///
/// A small store with proportionally many free pages (for example, several
/// megabytes of free space in an otherwise tiny database) is not worth the latency
/// and exclusive I/O of a full SQLite rewrite. A 350 MB VACUUM requires roughly
/// one second of exclusive I/O. Reclaiming free pages is worthwhile only when
/// dead space is substantial (at least 64 MiB), meaningfully cutting disk usage
/// and reducing the size of nightly online backups.
pub const RECLAIM_FREELIST_MIN_BYTES: u64 = 64 * 1024 * 1024;

/// Divisor for the minimum ratio of free pages to total pages required before
/// triggering a VACUUM (specifically, `freelist_count >= page_count / 2`).
///
/// When free pages make up less than half of the database, routine application
/// writes will naturally reuse those free pages without increasing the database
/// file size. VACUUM is reserved for stores where at least 50% of allocated space
/// consists of empty freelist pages.
pub const RECLAIM_FREELIST_PAGE_RATIO_DIVISOR: u64 = 2;

/// Newest schema version this binary can migrate a store to.
///
/// Derived from the migration list rather than restated as a literal: a literal
/// keeps reporting the old number the first time a migration is appended, and a
/// daemon comparing this against a store's actual version would then read a
/// stale binary as current. `max` rather than `last` so it does not depend on
/// the list staying sorted.
pub fn newest_schema_version() -> u32 {
    MIGRATIONS
        .iter()
        .map(|migration| migration.version)
        .max()
        .unwrap_or(0)
}

const MIGRATIONS: &[Migration] = &[
    Migration {
        version: 1,
        statements: "CREATE TABLE module_meta (\
                     id INTEGER PRIMARY KEY CHECK (id = 0),\
                     module_generation INTEGER NOT NULL DEFAULT 0,\
                     table_epoch INTEGER NOT NULL DEFAULT 0\
                 );\
                 INSERT OR IGNORE INTO module_meta (id, module_generation, table_epoch) VALUES (0, 0, 0);\
                 CREATE TABLE jobs (\
                     job_id TEXT PRIMARY KEY,\
                     request_key TEXT NOT NULL UNIQUE,\
                     module_generation INTEGER NOT NULL,\
                     state TEXT NOT NULL,\
                     created_ms INTEGER NOT NULL\
                 );\
                 CREATE TABLE alias_rows (\
                     left_fingerprint TEXT NOT NULL,\
                     right_fingerprint TEXT NOT NULL,\
                     valid_from_epoch INTEGER NOT NULL,\
                     valid_to_epoch_exclusive INTEGER,\
                     PRIMARY KEY (left_fingerprint, right_fingerprint, valid_from_epoch)\
                 );\
                 CREATE TABLE cert_rows (\
                     fingerprint TEXT NOT NULL,\
                     machine_profile_hash TEXT NOT NULL,\
                     certified_shape_json TEXT NOT NULL,\
                     created_ms INTEGER NOT NULL,\
                     PRIMARY KEY (fingerprint, machine_profile_hash)\
                 );",
    },
    Migration {
        version: 2,
        statements: r#"
                 ALTER TABLE jobs RENAME TO jobs_v1;
                 CREATE TABLE jobs (
                     job_id TEXT PRIMARY KEY,
                     request_key TEXT NOT NULL UNIQUE,
                     kind TEXT NOT NULL,
                     module_generation INTEGER NOT NULL,
                     state TEXT NOT NULL,
                     created_ms INTEGER NOT NULL,
                     updated_ms INTEGER NOT NULL,
                     expires_ms INTEGER NOT NULL,
                     params_json BLOB NOT NULL,
                     result_json BLOB,
                     error_json BLOB,
                     page_count INTEGER NOT NULL DEFAULT 0
                 );
                 INSERT INTO jobs (
                     job_id, request_key, kind, module_generation, state, created_ms,
                     updated_ms, expires_ms, params_json, result_json, error_json, page_count
                 )
                 SELECT job_id, request_key, 'unknown', module_generation, state, created_ms,
                        created_ms, created_ms + 86400000, '{}', NULL, NULL, 0
                 FROM jobs_v1;
                 DROP TABLE jobs_v1;
                 CREATE TABLE job_pages (
                     job_id TEXT NOT NULL,
                     page_index INTEGER NOT NULL,
                     page_json BLOB NOT NULL,
                     PRIMARY KEY (job_id, page_index),
                     FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                 );
                 CREATE INDEX jobs_state_generation_idx ON jobs(state, module_generation);
                 CREATE INDEX jobs_expires_idx ON jobs(expires_ms);
        "#,
    },
    Migration {
        version: 3,
        statements: r#"
                 ALTER TABLE alias_rows RENAME TO alias_rows_v2;
                 CREATE TABLE alias_rows (
                     fingerprint_a TEXT NOT NULL,
                     fingerprint_b TEXT NOT NULL,
                     valid_from_ms INTEGER NOT NULL,
                     valid_to_ms INTEGER,
                     evidence_json TEXT NOT NULL DEFAULT '{}',
                     PRIMARY KEY (fingerprint_a, fingerprint_b, valid_from_ms)
                 );
                 INSERT INTO alias_rows (
                     fingerprint_a, fingerprint_b, valid_from_ms, valid_to_ms, evidence_json
                 )
                 SELECT left_fingerprint, right_fingerprint, valid_from_epoch,
                        valid_to_epoch_exclusive, '{}'
                 FROM alias_rows_v2;
                 DROP TABLE alias_rows_v2;
 
                 ALTER TABLE cert_rows RENAME TO cert_rows_v1;
                 CREATE TABLE cert_rows (
                     machine_profile_hash TEXT NOT NULL,
                     numeric_profile_id TEXT NOT NULL,
                     fingerprint TEXT NOT NULL,
                     certified_at_ms INTEGER NOT NULL,
                     evidence_json TEXT NOT NULL,
                     PRIMARY KEY (machine_profile_hash, fingerprint)
                 );
                 INSERT OR IGNORE INTO cert_rows (
                     machine_profile_hash, numeric_profile_id, fingerprint, certified_at_ms, evidence_json
                 )
                 SELECT machine_profile_hash, '', fingerprint, created_ms,
                        json_object('certified_shape_json', certified_shape_json)
                 FROM cert_rows_v1;
                 DROP TABLE cert_rows_v1;
                 CREATE INDEX cert_rows_fingerprint_idx ON cert_rows(fingerprint);
         "#,
    },
    Migration {
        version: 4,
        statements: r#"
                 CREATE TABLE models (
                     model_id TEXT PRIMARY KEY,
                     engine TEXT NOT NULL,
                     task TEXT NOT NULL,
                     fingerprint TEXT NOT NULL,
                     config_json BLOB NOT NULL,
                     created_ms INTEGER NOT NULL,
                     updated_ms INTEGER NOT NULL
                 );
                 CREATE INDEX models_fingerprint_idx ON models(fingerprint);
        "#,
    },
    Migration {
        version: 5,
        statements: r#"
                 DROP INDEX IF EXISTS cert_rows_fingerprint_idx;
                 ALTER TABLE cert_rows RENAME TO cert_rows_v4;
                 CREATE TABLE cert_rows (
                     machine_profile_hash TEXT NOT NULL,
                     numeric_profile_id TEXT NOT NULL,
                     fingerprint TEXT NOT NULL,
                     certified_at_ms INTEGER NOT NULL,
                     os_build TEXT NOT NULL,
                     module_generation INTEGER NOT NULL,
                     evidence_json TEXT NOT NULL,
                     PRIMARY KEY (machine_profile_hash, fingerprint)
                 );
                 INSERT INTO cert_rows (
                     machine_profile_hash, numeric_profile_id, fingerprint, certified_at_ms,
                     os_build, module_generation, evidence_json
                 )
                 SELECT machine_profile_hash, numeric_profile_id, fingerprint, certified_at_ms,
                        '', 0, evidence_json
                 FROM cert_rows_v4;
                 DROP TABLE cert_rows_v4;
                 CREATE INDEX cert_rows_fingerprint_idx ON cert_rows(fingerprint);

                 CREATE TABLE perf_rows (
                     machine_profile_hash TEXT NOT NULL,
                     model_id TEXT NOT NULL,
                     workload TEXT NOT NULL,
                     numeric_profile_id TEXT NOT NULL,
                     fingerprint TEXT NOT NULL,
                     engine TEXT NOT NULL,
                     measured_at_ms INTEGER NOT NULL,
                     os_build TEXT NOT NULL,
                     module_generation INTEGER NOT NULL,
                     throughput_tok_s REAL NOT NULL,
                     cold_load_ms REAL NOT NULL,
                     single_item_latency_p50_ms REAL NOT NULL,
                     details_json TEXT NOT NULL,
                     PRIMARY KEY (machine_profile_hash, fingerprint)
                 );
                 CREATE INDEX perf_rows_fingerprint_idx ON perf_rows(fingerprint);
                 CREATE INDEX perf_rows_workload_idx ON perf_rows(machine_profile_hash, workload);

                 CREATE TABLE knob_assignments (
                     machine_profile_hash TEXT NOT NULL,
                     workload TEXT NOT NULL,
                     knob TEXT NOT NULL,
                     model_id TEXT NOT NULL,
                     numeric_profile_id TEXT NOT NULL,
                     fingerprint TEXT NOT NULL,
                     engine TEXT NOT NULL,
                     measured_at_ms INTEGER NOT NULL,
                     os_build TEXT NOT NULL,
                     module_generation INTEGER NOT NULL,
                     throughput_tok_s REAL NOT NULL,
                     single_item_latency_p50_ms REAL NOT NULL,
                     PRIMARY KEY (machine_profile_hash, workload, knob)
                 );
                 CREATE INDEX knob_assignments_lookup_idx
                     ON knob_assignments(machine_profile_hash, knob, workload);
        "#,
    },
    Migration {
        version: 6,
        statements: r#"
                 DROP INDEX IF EXISTS cert_rows_fingerprint_idx;
                 ALTER TABLE cert_rows RENAME TO cert_rows_v5;
                 CREATE TABLE cert_rows (
                     assurance_class TEXT NOT NULL CHECK (assurance_class IN ('measured', 'declared')),
                     key_hash TEXT NOT NULL,
                     machine_profile_hash TEXT,
                     remote_profile_hash TEXT,
                     numeric_profile_id TEXT NOT NULL,
                     fingerprint TEXT NOT NULL,
                     certified_at_ms INTEGER NOT NULL,
                     os_build TEXT NOT NULL,
                     module_generation INTEGER NOT NULL,
                     evidence_json TEXT NOT NULL,
                     PRIMARY KEY (assurance_class, key_hash, fingerprint),
                     CHECK (
                         (assurance_class = 'measured' AND machine_profile_hash = key_hash AND remote_profile_hash IS NULL)
                         OR
                         (assurance_class = 'declared' AND remote_profile_hash = key_hash AND machine_profile_hash IS NULL)
                     )
                 );
                 INSERT INTO cert_rows (
                     assurance_class, key_hash, machine_profile_hash, remote_profile_hash,
                     numeric_profile_id, fingerprint, certified_at_ms, os_build,
                     module_generation, evidence_json
                 )
                 SELECT 'measured', machine_profile_hash, machine_profile_hash, NULL,
                        numeric_profile_id, fingerprint, certified_at_ms, os_build,
                        module_generation, evidence_json
                 FROM cert_rows_v5;
                 DROP TABLE cert_rows_v5;
                 CREATE INDEX cert_rows_fingerprint_idx ON cert_rows(fingerprint);

                 DROP INDEX IF EXISTS jobs_state_generation_idx;
                 DROP INDEX IF EXISTS jobs_expires_idx;
                 ALTER TABLE jobs RENAME TO jobs_v5;
                 ALTER TABLE job_pages RENAME TO job_pages_v5;
                 CREATE TABLE jobs (
                     job_id TEXT PRIMARY KEY,
                     request_key TEXT NOT NULL,
                     request_digest TEXT NOT NULL,
                     kind TEXT NOT NULL,
                     module_generation INTEGER NOT NULL,
                     state TEXT NOT NULL,
                     created_ms INTEGER NOT NULL,
                     updated_ms INTEGER NOT NULL,
                     execution_expires_ms INTEGER,
                     result_retention_ttl_ms INTEGER NOT NULL,
                     terminal_at_ms INTEGER,
                     active_attempt_id TEXT,
                     logical_handle TEXT,
                     paused_at_ms INTEGER,
                     resume_deadline_ms INTEGER,
                     params_json BLOB NOT NULL,
                     result_json BLOB,
                     error_json BLOB,
                     page_count INTEGER NOT NULL DEFAULT 0
                 );
                 INSERT INTO jobs (
                     job_id, request_key, request_digest, kind, module_generation, state,
                     created_ms, updated_ms, execution_expires_ms, result_retention_ttl_ms,
                     terminal_at_ms, active_attempt_id, logical_handle, paused_at_ms,
                     resume_deadline_ms, params_json, result_json, error_json, page_count
                 )
                 SELECT job_id, request_key, 'legacy:' || job_id, kind, module_generation, state,
                        created_ms, updated_ms,
                        CASE WHEN state IN ('queued', 'running') THEN expires_ms ELSE NULL END,
                        CASE WHEN expires_ms > updated_ms THEN expires_ms - updated_ms ELSE 0 END,
                        CASE WHEN state IN ('done', 'failed_transient', 'failed_permanent')
                             THEN updated_ms ELSE NULL END,
                        NULL, NULL, NULL, NULL, CAST(params_json AS BLOB),
                        CAST(result_json AS BLOB), CAST(error_json AS BLOB), page_count
                 FROM jobs_v5;
                 CREATE INDEX jobs_request_key_idx ON jobs(request_key, created_ms DESC);
                 CREATE INDEX jobs_request_digest_idx ON jobs(request_digest, created_ms DESC);
                 CREATE INDEX jobs_state_generation_idx ON jobs(state, module_generation);
                 CREATE INDEX jobs_execution_expires_idx ON jobs(execution_expires_ms);
                 CREATE INDEX jobs_terminal_retention_idx ON jobs(terminal_at_ms);
                 CREATE INDEX jobs_resume_deadline_idx ON jobs(resume_deadline_ms);

                 CREATE TABLE result_pages (
                     request_digest TEXT NOT NULL,
                     page_no INTEGER NOT NULL,
                     page_json BLOB NOT NULL,
                     provider_request_ids_json BLOB,
                     committed_at INTEGER NOT NULL,
                     PRIMARY KEY (request_digest, page_no)
                 );
                 INSERT INTO result_pages (
                     request_digest, page_no, page_json, provider_request_ids_json, committed_at
                 )
                 SELECT 'legacy:' || job_id, page_index, CAST(page_json AS BLOB), NULL, 0
                 FROM job_pages_v5;
                 DROP TABLE job_pages_v5;
                 DROP TABLE jobs_v5;

                 CREATE TABLE remote_checkpoints (
                     request_digest TEXT NOT NULL,
                     item_id TEXT NOT NULL,
                     result BLOB NOT NULL,
                     page_no INTEGER NOT NULL,
                     provider_request_id TEXT,
                     committed_at INTEGER NOT NULL,
                     PRIMARY KEY (request_digest, item_id),
                     FOREIGN KEY (request_digest, page_no)
                         REFERENCES result_pages(request_digest, page_no)
                 );
                 CREATE INDEX remote_checkpoints_page_idx
                     ON remote_checkpoints(request_digest, page_no);
                 CREATE TRIGGER remote_checkpoint_immutable
                 BEFORE UPDATE ON remote_checkpoints
                 BEGIN
                     SELECT RAISE(ABORT, 'remote checkpoint is immutable');
                 END;

                 CREATE TABLE remote_url_bindings (
                     remote_profile_hash TEXT PRIMARY KEY,
                     last_base_url TEXT NOT NULL,
                     missing_since_ms INTEGER
                 );
                 CREATE TRIGGER remote_url_binding_identity_immutable
                 BEFORE UPDATE OF remote_profile_hash, last_base_url ON remote_url_bindings
                 BEGIN
                     SELECT RAISE(ABORT, 'remote URL binding is immutable');
                 END;
        "#,
    },
    Migration {
        version: 7,
        statements: r#"
                 DROP INDEX IF EXISTS cert_rows_fingerprint_idx;
                 ALTER TABLE cert_rows RENAME TO cert_rows_v6;
                 CREATE TABLE cert_rows (
                     assurance_class TEXT NOT NULL CHECK (assurance_class IN ('measured', 'declared')),
                     key_hash TEXT NOT NULL,
                     machine_profile_hash TEXT NOT NULL,
                     remote_profile_hash TEXT,
                     identity_revision TEXT,
                     numeric_profile_id TEXT NOT NULL,
                     fingerprint TEXT NOT NULL,
                     certified_at_ms INTEGER NOT NULL,
                     os_build TEXT NOT NULL,
                     module_generation INTEGER NOT NULL,
                     evidence_json TEXT NOT NULL,
                     PRIMARY KEY (assurance_class, key_hash, fingerprint),
                     CHECK (
                         (assurance_class = 'measured' AND machine_profile_hash = key_hash
                          AND remote_profile_hash IS NULL AND identity_revision IS NULL)
                         OR
                         (assurance_class = 'declared' AND remote_profile_hash IS NOT NULL
                          AND identity_revision IS NOT NULL)
                     )
                 );
                 INSERT INTO cert_rows (
                     assurance_class, key_hash, machine_profile_hash, remote_profile_hash,
                     identity_revision, numeric_profile_id, fingerprint, certified_at_ms,
                     os_build, module_generation, evidence_json
                 )
                 SELECT assurance_class, key_hash, machine_profile_hash, NULL, NULL,
                        numeric_profile_id, fingerprint, certified_at_ms, os_build,
                        module_generation, evidence_json
                 FROM cert_rows_v6
                 WHERE assurance_class = 'measured';
                 DROP TABLE cert_rows_v6;
                 CREATE INDEX cert_rows_fingerprint_idx ON cert_rows(fingerprint);
        "#,
    },
    Migration {
        version: 8,
        statements: r#"
                  ALTER TABLE cert_rows ADD COLUMN status TEXT NOT NULL DEFAULT 'certified'
                      CHECK (status IN ('certified', 'uncertified'));
         "#,
    },
    Migration {
        version: 9,
        statements: r#"
                  DROP INDEX IF EXISTS cert_rows_fingerprint_idx;
                  ALTER TABLE cert_rows RENAME TO cert_rows_v8;
                  CREATE TABLE cert_rows_rebuilt (
                      row_id INTEGER PRIMARY KEY,
                      certification_class TEXT NOT NULL,
                      assurance_class TEXT NOT NULL,
                      status TEXT NOT NULL CHECK (status IN ('certified', 'uncertified')),
                      key_hash TEXT NOT NULL,
                      machine_profile_hash TEXT,
                      revisioned_machine_profile_hash TEXT,
                      profile_activation_epoch INTEGER,
                      model_id TEXT,
                      decode_fingerprint TEXT,
                      remote_profile_hash TEXT,
                      identity_revision TEXT,
                      numeric_profile_id TEXT,
                      fingerprint TEXT NOT NULL,
                      certified_at_ms INTEGER NOT NULL,
                      os_build TEXT NOT NULL,
                      module_generation INTEGER NOT NULL,
                      evidence_schema_revision TEXT,
                      processing_fingerprint TEXT,
                      runtime_config_digest TEXT,
                      constraint_runtime_identities_json TEXT,
                      worker_path_evidence_json TEXT,
                      g_dec_manifest_revision TEXT,
                      evidence_json TEXT NOT NULL,
                      CHECK (certification_class IN ('measured_owned_decode', 'declared', 'remote', 'embedding', 'rerank', 'legacy_owned_decode')),
                      CHECK (certification_class <> 'measured_owned_decode' OR (
                          revisioned_machine_profile_hash IS NOT NULL
                          AND profile_activation_epoch > 0
                          AND model_id IS NOT NULL
                          AND decode_fingerprint IS NOT NULL
                          AND evidence_schema_revision IS NOT NULL
                      )),
                      CHECK (certification_class <> 'legacy_owned_decode' OR status <> 'certified')
                  );
                  INSERT INTO cert_rows_rebuilt (
                      certification_class, assurance_class, status, key_hash,
                      machine_profile_hash, remote_profile_hash, identity_revision,
                      numeric_profile_id, fingerprint, certified_at_ms, os_build,
                      module_generation, evidence_json
                  )
                  SELECT CASE WHEN assurance_class = 'declared' THEN 'declared' ELSE 'legacy_owned_decode' END,
                         assurance_class,
                         CASE WHEN assurance_class = 'declared' THEN status ELSE 'uncertified' END,
                         key_hash,
                         machine_profile_hash,
                         remote_profile_hash,
                         identity_revision,
                         numeric_profile_id,
                         fingerprint,
                         certified_at_ms,
                         os_build,
                         module_generation,
                         evidence_json
                  FROM cert_rows_v8;
                  DROP TABLE cert_rows_v8;
                  ALTER TABLE cert_rows_rebuilt RENAME TO cert_rows;
                  CREATE UNIQUE INDEX cert_rows_owned_decode_identity_v1
                      ON cert_rows (revisioned_machine_profile_hash, profile_activation_epoch,
                                    model_id, decode_fingerprint, evidence_schema_revision)
                      WHERE certification_class = 'measured_owned_decode';
                  CREATE UNIQUE INDEX cert_rows_declared_identity_v1
                      ON cert_rows (key_hash, fingerprint)
                      WHERE certification_class = 'declared';
                  CREATE UNIQUE INDEX cert_rows_remote_identity_v1
                      ON cert_rows (key_hash, fingerprint)
                      WHERE certification_class = 'remote';
                  CREATE UNIQUE INDEX cert_rows_embedding_identity_v1
                      ON cert_rows (key_hash, fingerprint)
                      WHERE certification_class = 'embedding';
                  CREATE UNIQUE INDEX cert_rows_rerank_identity_v1
                      ON cert_rows (key_hash, fingerprint)
                      WHERE certification_class = 'rerank';
                  CREATE INDEX cert_rows_fingerprint_idx ON cert_rows(fingerprint);

                  CREATE TABLE approvals (
                      row_id INTEGER PRIMARY KEY,
                      schema_revision TEXT NOT NULL,
                      model_id TEXT NOT NULL,
                      decode_fingerprint TEXT NOT NULL,
                      enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
                      grammar_enabled INTEGER NOT NULL CHECK (grammar_enabled IN (0, 1)),
                      disabled_reason TEXT,
                      approved_by TEXT,
                      approved_at_ms INTEGER,
                      updated_at_ms INTEGER NOT NULL,
                      evidence_requirements_revision TEXT NOT NULL,
                      semantic_digest TEXT NOT NULL,
                      generation INTEGER NOT NULL DEFAULT 0,
                      fencing_metadata TEXT NOT NULL DEFAULT '{}',
                      UNIQUE (model_id, decode_fingerprint)
                  );
                  CREATE INDEX approvals_enabled_idx ON approvals(enabled, model_id, decode_fingerprint);
                  CREATE TABLE approval_digest_corruption_events (
                      event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                      model_id TEXT NOT NULL,
                      decode_fingerprint TEXT NOT NULL,
                      observed_digest TEXT NOT NULL,
                      recomputed_digest TEXT NOT NULL,
                      observed_at_ms INTEGER NOT NULL
                  );
                  CREATE TABLE approval_migration_markers (
                      seed_revision TEXT PRIMARY KEY,
                      schema_revision TEXT NOT NULL,
                      seed_digest TEXT NOT NULL,
                      applied_at_ms INTEGER NOT NULL,
                      row_count INTEGER NOT NULL
                  );

                  CREATE TABLE profile_state (
                      id INTEGER PRIMARY KEY CHECK (id = 0),
                      snapshot_json TEXT,
                      revisioned_machine_profile_hash TEXT,
                      profile_activation_epoch INTEGER,
                      previous_revisioned_machine_profile_hash TEXT,
                      last_rotation_reason TEXT,
                      last_rotation_at_ms INTEGER
                  );
                  INSERT INTO profile_state (id) VALUES (0);
                  CREATE TABLE profile_rotation_events (
                      event_id TEXT PRIMARY KEY,
                      old_revisioned_machine_profile_hash TEXT,
                      new_revisioned_machine_profile_hash TEXT NOT NULL,
                      old_profile_activation_epoch INTEGER,
                      new_profile_activation_epoch INTEGER NOT NULL CHECK (new_profile_activation_epoch > 0),
                      changed_fields_json TEXT NOT NULL,
                      previous_snapshot_json TEXT,
                      current_snapshot_json TEXT NOT NULL,
                      observed_at_ms INTEGER NOT NULL,
                      module_generation INTEGER NOT NULL,
                      created_at_ms INTEGER NOT NULL,
                      UNIQUE (new_revisioned_machine_profile_hash, new_profile_activation_epoch)
                  );
                  CREATE TABLE profile_rotation_certification_outcomes (
                      event_id TEXT NOT NULL REFERENCES profile_rotation_events(event_id) ON DELETE CASCADE,
                      model_id TEXT NOT NULL,
                      decode_fingerprint TEXT NOT NULL,
                      outcome_state TEXT NOT NULL CHECK (outcome_state IN ('not_required', 'required', 'in_progress', 'passed', 'failed')),
                      certified_at_ms INTEGER,
                      failure_reason TEXT,
                      PRIMARY KEY (event_id, model_id, decode_fingerprint)
                  );
                  CREATE INDEX profile_rotation_outcomes_order_idx
                      ON profile_rotation_certification_outcomes(event_id, model_id, decode_fingerprint);
                  CREATE TABLE cert_row_rebuild_events (
                      event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                      outcome TEXT NOT NULL,
                      detail TEXT NOT NULL,
                      occurred_at_ms INTEGER NOT NULL
                  );
         "#,
    },
    Migration {
        version: 10,
        statements: r#"
                   DROP INDEX IF EXISTS cert_rows_owned_decode_identity_v1;
                   ALTER TABLE cert_rows
                       ADD COLUMN constraint_runtime_identities_digest TEXT;
                   CREATE UNIQUE INDEX cert_rows_owned_decode_identity_v2
                       ON cert_rows (revisioned_machine_profile_hash, profile_activation_epoch,
                                     model_id, decode_fingerprint, evidence_schema_revision,
                                     constraint_runtime_identities_digest)
                       WHERE certification_class = 'measured_owned_decode';
         "#,
    },
    Migration {
        version: 11,
        statements: r#"
                   CREATE TABLE serving_artifacts (
                       artifact_id TEXT PRIMARY KEY,
                       model_id TEXT NOT NULL,
                       source_format TEXT NOT NULL CHECK (source_format = 'gguf'),
                       source_quantization TEXT NOT NULL CHECK (source_quantization = 'q4_k_m'),
                       source_digest TEXT NOT NULL,
                       derived_digest TEXT,
                       derivation_contract TEXT,
                       deterministic_inputs_digest TEXT,
                       verified_derived_digest TEXT,
                       artifact_json TEXT NOT NULL,
                       gc_pinned INTEGER NOT NULL DEFAULT 0 CHECK (gc_pinned IN (0, 1)),
                       ingested_at_ms INTEGER NOT NULL,
                       CHECK (
                           (derived_digest IS NULL
                            AND derivation_contract IS NULL
                            AND deterministic_inputs_digest IS NULL
                            AND verified_derived_digest IS NULL)
                           OR
                           (derived_digest IS NOT NULL
                            AND derivation_contract = 'q8-ingest-v1'
                            AND deterministic_inputs_digest IS NOT NULL
                            AND verified_derived_digest = derived_digest)
                       )
                   );
                   CREATE UNIQUE INDEX serving_artifacts_source_identity_idx
                       ON serving_artifacts(model_id, source_digest, derived_digest);

                   CREATE TABLE serving_certification_records (
                       certification_record_id TEXT PRIMARY KEY,
                       catalog_fingerprint TEXT NOT NULL,
                       artifact_id TEXT NOT NULL REFERENCES serving_artifacts(artifact_id),
                       record_json TEXT NOT NULL,
                       recorded_at_ms INTEGER NOT NULL
                   );
                   CREATE INDEX serving_certification_catalog_idx
                       ON serving_certification_records(catalog_fingerprint, artifact_id);

                   CREATE TABLE serving_approvals (
                       catalog_fingerprint TEXT PRIMARY KEY,
                       certification_record_id TEXT NOT NULL
                           REFERENCES serving_certification_records(certification_record_id),
                       artifact_id TEXT NOT NULL REFERENCES serving_artifacts(artifact_id),
                       state TEXT NOT NULL CHECK (state IN ('enabled', 'disabled', 'revoked')),
                       reason TEXT,
                       approved_by TEXT NOT NULL,
                       approved_at_ms INTEGER NOT NULL,
                       updated_at_ms INTEGER NOT NULL,
                       generation INTEGER NOT NULL,
                       semantic_digest TEXT NOT NULL,
                       CHECK (
                           (state = 'enabled' AND reason IS NULL)
                           OR
                           (state IN ('disabled', 'revoked') AND reason IS NOT NULL AND length(trim(reason)) > 0)
                       )
                   );
                   CREATE INDEX serving_approvals_certification_idx
                       ON serving_approvals(certification_record_id, artifact_id);

                   CREATE TABLE serving_sessions (
                       session_id TEXT PRIMARY KEY,
                       catalog_fingerprint TEXT NOT NULL,
                       approval_generation INTEGER NOT NULL,
                       state TEXT NOT NULL CHECK (
                           state IN ('active', 'termination_requested', 'finished', 'terminated')
                       ),
                       committed_token_count INTEGER NOT NULL DEFAULT 0,
                       terminal_reason TEXT,
                       created_at_ms INTEGER NOT NULL,
                       updated_at_ms INTEGER NOT NULL,
                       CHECK (
                           (state IN ('active', 'termination_requested') AND terminal_reason IS NULL)
                           OR
                           (state = 'finished' AND terminal_reason = 'completed')
                           OR
                           (state = 'terminated' AND terminal_reason = 'artifact_revoked')
                       )
                   );
                   CREATE INDEX serving_sessions_active_artifact_idx
                       ON serving_sessions(catalog_fingerprint, state);

                   CREATE TABLE serving_retained_states (
                       state_id TEXT PRIMARY KEY,
                       catalog_fingerprint TEXT NOT NULL,
                       valid INTEGER NOT NULL CHECK (valid IN (0, 1)),
                       invalidation_reason TEXT,
                       created_at_ms INTEGER NOT NULL,
                       updated_at_ms INTEGER NOT NULL,
                       CHECK (
                           (valid = 1 AND invalidation_reason IS NULL)
                           OR
                           (valid = 0 AND invalidation_reason IN ('artifact_disabled', 'artifact_revoked'))
                       )
                   );
                   CREATE INDEX serving_retained_states_artifact_idx
                       ON serving_retained_states(catalog_fingerprint, valid);
         "#,
    },
    Migration {
        version: 12,
        statements: r#"
                   ALTER TABLE profile_state
                       ADD COLUMN certification_stale_since_ms INTEGER;
        "#,
    },
    // Catalog installs, catalog download jobs and catalog-lane self-checks.
    // Additive only: no existing table is touched.
    Migration {
        version: 13,
        statements: r#"
                   CREATE TABLE catalog_installs (
                       catalog_id TEXT NOT NULL,
                       manifest_digest TEXT NOT NULL,
                       backend TEXT NOT NULL,
                       PRIMARY KEY (catalog_id, manifest_digest, backend)
                   );
                   CREATE TABLE catalog_install_members (
                       catalog_id TEXT NOT NULL,
                       manifest_digest TEXT NOT NULL,
                       backend TEXT NOT NULL,
                       path TEXT NOT NULL,
                       digest TEXT NOT NULL,
                       PRIMARY KEY (catalog_id, manifest_digest, backend, path)
                   );
                   CREATE INDEX catalog_install_members_digest_idx
                       ON catalog_install_members(digest);

                   CREATE TABLE download_acquisitions (
                       job_id TEXT NOT NULL,
                       digest TEXT NOT NULL,
                       newly_published INTEGER NOT NULL CHECK (newly_published IN (0, 1)),
                       PRIMARY KEY (job_id, digest)
                   );
                   CREATE INDEX download_acquisitions_digest_idx
                       ON download_acquisitions(digest);

                   CREATE TABLE download_key_bindings (
                       request_key TEXT PRIMARY KEY,
                       request_digest TEXT NOT NULL,
                       job_id TEXT NOT NULL
                   );
                   CREATE INDEX download_key_bindings_job_idx
                       ON download_key_bindings(job_id);

                   CREATE TABLE catalog_self_checks (
                       check_id TEXT PRIMARY KEY,
                       catalog_id TEXT NOT NULL,
                       manifest_digest TEXT NOT NULL,
                       backend TEXT NOT NULL,
                       fingerprint TEXT NOT NULL,
                       engine_identity_json TEXT NOT NULL,
                       os_build TEXT NOT NULL,
                       fixture_revision TEXT NOT NULL,
                       state TEXT NOT NULL
                           CHECK (state IN ('pending', 'running', 'passed', 'failed')),
                       generation INTEGER NOT NULL,
                       checked_at_ms INTEGER,
                       reason TEXT
                   );
                   CREATE INDEX catalog_self_checks_lane_idx
                       ON catalog_self_checks(catalog_id, backend);

                   CREATE TABLE self_check_run_seq (
                       id INTEGER PRIMARY KEY CHECK (id = 0),
                       value INTEGER NOT NULL
                   );
                   INSERT INTO self_check_run_seq (id, value) VALUES (0, 0);
        "#,
    },
    Migration {
        version: 14,
        statements: r#"
            CREATE TABLE catalog_file_verifications (
                catalog_id TEXT NOT NULL,
                manifest_digest TEXT NOT NULL,
                backend TEXT NOT NULL,
                path TEXT NOT NULL,
                expected_sha256 TEXT NOT NULL,
                device TEXT NOT NULL,
                inode TEXT NOT NULL,
                size TEXT NOT NULL,
                mtime_ns TEXT NOT NULL,
                ctime_ns TEXT NOT NULL,
                PRIMARY KEY (catalog_id, manifest_digest, backend, path)
            );
            CREATE TRIGGER catalog_member_verification_cleanup
            AFTER DELETE ON catalog_install_members BEGIN
                DELETE FROM catalog_file_verifications
                WHERE catalog_id = OLD.catalog_id AND manifest_digest = OLD.manifest_digest
                  AND backend = OLD.backend AND path = OLD.path;
            END;
        "#,
    },
    Migration {
        version: 15,
        statements: r#"
            DROP TABLE remote_url_bindings;
            DELETE FROM cert_rows
                WHERE assurance_class = 'declared' OR certification_class IN ('declared', 'remote');
            DROP INDEX cert_rows_declared_identity_v1;
            DROP INDEX cert_rows_remote_identity_v1;
            UPDATE jobs SET state = 'failed_permanent', active_attempt_id = NULL,
                terminal_at_ms = updated_ms,
                error_json = CAST('{"code":"invalid_request","class":"permanent","safe_to_retry_same_request":false,"message":"remote providers were removed; modules should call providers directly"}' AS BLOB)
                WHERE state = 'paused_needs_reauth';
            DROP INDEX jobs_resume_deadline_idx;
            ALTER TABLE jobs DROP COLUMN logical_handle;
            ALTER TABLE jobs DROP COLUMN paused_at_ms;
            ALTER TABLE jobs DROP COLUMN resume_deadline_ms;
            ALTER TABLE remote_checkpoints RENAME TO checkpoints;
            ALTER TABLE checkpoints DROP COLUMN provider_request_id;
            ALTER TABLE result_pages DROP COLUMN provider_request_ids_json;
            DROP TRIGGER remote_checkpoint_immutable;
            DROP INDEX remote_checkpoints_page_idx;
            CREATE INDEX checkpoints_page_idx ON checkpoints(request_digest, page_no);
            CREATE TRIGGER checkpoint_immutable BEFORE UPDATE ON checkpoints
            BEGIN
                SELECT RAISE(ABORT, 'checkpoint is immutable');
            END;
        "#,
    },
    Migration {
        version: 16,
        statements: r#"
            CREATE TABLE media_jobs (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                client_id TEXT NOT NULL,
                binding TEXT NOT NULL,
                lane TEXT NOT NULL,
                object_id TEXT NOT NULL,
                state TEXT NOT NULL,
                accepted_ms INTEGER NOT NULL,
                deadline_ms INTEGER,
                retained_ms INTEGER NOT NULL,
                result TEXT,
                failure TEXT,
                expired INTEGER NOT NULL DEFAULT 0,
                UNIQUE(owner, client_id)
            );
            CREATE INDEX media_jobs_lane ON media_jobs(lane, state);
            CREATE TABLE media_objects (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                mime TEXT NOT NULL,
                bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                state TEXT NOT NULL,
                received INTEGER NOT NULL DEFAULT 0,
                retained_ms INTEGER NOT NULL,
                output BLOB
            );
            CREATE TABLE media_observation_pages (
                job_id TEXT NOT NULL REFERENCES media_jobs(id) ON DELETE CASCADE,
                part TEXT NOT NULL,
                page INTEGER NOT NULL,
                data BLOB NOT NULL,
                PRIMARY KEY(job_id, part, page)
            );
        "#,
    },
    Migration {
        version: 17,
        statements: r#"
            ALTER TABLE catalog_self_checks ADD COLUMN self_check_wall_ms INTEGER;
            ALTER TABLE media_jobs ADD COLUMN transcribe_measurements TEXT;
            ALTER TABLE media_jobs ADD COLUMN transcribe_fingerprint TEXT;
        "#,
    },
    Migration {
        version: 18,
        statements: crate::event_outbox::MIGRATION,
    },
    Migration {
        version: 19,
        statements: include_str!("store/retire_legacy_lanes.sql"),
    },
    Migration {
        version: 20,
        statements: "DROP TABLE knob_assignments;",
    },
    Migration {
        version: 21,
        statements: include_str!("store/remove_private_payloads.sql"),
    },
    // The digest of an embedding job's content is computed in another way since
    // this version, so a key kept from before would refuse its own request. The
    // old jobs stay readable by id; their keys are free for new ones.
    Migration {
        version: 22,
        statements: "UPDATE jobs SET request_key = 'before-22:' || job_id
            WHERE kind = 'embed.batch';",
    },
    Migration {
        version: 23,
        statements: r#"
            CREATE INDEX media_jobs_object ON media_jobs(object_id, state);
            CREATE INDEX media_jobs_result ON media_jobs(result_object);
            CREATE INDEX media_jobs_deadline ON media_jobs(state, deadline_ms);
            CREATE INDEX media_objects_retained ON media_objects(state, retained_ms);
        "#,
    },
    Migration {
        version: 24,
        statements: r#"
            ALTER TABLE catalog_self_checks ADD COLUMN seconds_per_minute REAL;
            CREATE TABLE models_changed_state (
                id INTEGER PRIMARY KEY CHECK (id = 0),
                generation INTEGER NOT NULL
            );
            INSERT INTO models_changed_state (id, generation) VALUES (0, 0);
        "#,
    },
    Migration {
        version: 25,
        statements: "ALTER TABLE catalog_self_checks ADD COLUMN seconds_per_table REAL;",
    },
];

static JOB_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum SynapseStoreError {
    #[error("synapse store: {0}")]
    Store(#[from] StoreError),
    #[error("could not replace the damaged synapse store: {0}")]
    ReplaceDamaged(String),
    #[error("synapse store json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("synapse store decode: {0}")]
    Decode(String),
    #[error(
        "synapse store schema is ahead of this binary: store recorded version {recorded}, binary chain ends at {chain_max}; \
         this schema chain rebuilds and drops tables, so an older binary cannot serve it"
    )]
    SchemaAheadOfBinary { recorded: u32, chain_max: u32 },
    #[error("request key '{request_key}' is already bound to a different digest")]
    IdempotencyConflict {
        request_key: String,
        existing_digest: String,
        requested_digest: String,
    },
    #[error("cert_rows_rebuild_failed: {0}")]
    CertRowsRebuildFailed(String),
    #[error("profile state corruption: {0}")]
    ProfileStateCorrupt(String),
}

pub struct SynapseStore {
    pub(crate) store: SqliteStore,
    pub(crate) kept_store: Option<KeptStore>,
}

impl SynapseStore {
    #[cfg(feature = "test-support")]
    pub fn seed_v18_retirement_fixture(
        descriptor: &StorageDescriptor,
        models: &[StoredModelConfig],
        profile: &MachineProfile,
    ) -> Result<(), SynapseStoreError> {
        let store = open_sqlite(descriptor)?;
        store.migrate(NAMESPACE, &MIGRATIONS[..18])?;
        let store = Self {
            store,
            kept_store: None,
        };
        for model in models {
            store.upsert_model(model, 1)?;
        }
        store.observe_profile(profile, 1, 1)?;
        store.store.with_conn_fenced(|tx| {
            tx.execute_batch(include_str!("store/legacy_v18_fixture.sql"))
        })?;
        Ok(())
    }

    /// Modules that own their tables' SQL beside the feature, such as media jobs, access SQLite through this handle.
    pub fn sqlite(&self) -> &SqliteStore {
        &self.store
    }

    pub fn open(descriptor: &StorageDescriptor) -> Result<Self, SynapseStoreError> {
        let kept_store = crate::damaged_store::preflight(descriptor)?;
        let replaced = kept_store.as_ref().is_some_and(KeptStore::needs_seed);
        let open = || Self::open_and_migrate(descriptor, kept_store);
        match open() {
            Err(error)
                if replaced
                    && !matches!(
                        &error,
                        SynapseStoreError::SchemaAheadOfBinary { .. }
                            | SynapseStoreError::Store(
                                StoreError::Lease(_) | StoreError::OwnershipMismatch { .. }
                            )
                    ) =>
            {
                Err(SynapseStoreError::ReplaceDamaged(error.to_string()))
            }
            result => result,
        }
    }

    fn open_and_migrate(
        descriptor: &StorageDescriptor,
        kept_store: Option<KeptStore>,
    ) -> Result<Self, SynapseStoreError> {
        let store = open_sqlite(descriptor)?;
        let outcome = store.migrate(NAMESPACE, MIGRATIONS).map_err(|error| {
            if error.is_damaged() {
                return SynapseStoreError::Store(error);
            }
            let message = error.to_string();
            if message.contains("cert_rows") || message.contains("cert_rows_rebuilt") {
                SynapseStoreError::CertRowsRebuildFailed(message)
            } else {
                SynapseStoreError::Store(error)
            }
        })?;
        // The migrator deliberately does not refuse a store written by a longer
        // chain (that would brick binary rollbacks for additive-only schemas).
        // Ours is not additive-only: migrations have rebuilt cert_rows and
        // dropped the cutover tables, so an older binary would start serving
        // against tables it cannot query. Fail closed instead of serving.
        if outcome.store_ahead() {
            return Err(SynapseStoreError::SchemaAheadOfBinary {
                recorded: outcome.recorded,
                chain_max: outcome.chain_max,
            });
        }
        let synapse_store = Self { store, kept_store };
        synapse_store.seed_replacement_generations()?;
        // Reclaim is housekeeping, never a boot precondition: VACUUM needs an
        // exclusive lock, and a backup reader holding a snapshot at this moment
        // makes it SQLITE_BUSY. Failing open on that would turn a nightly
        // capture into a module that cannot start; the next open or GC sweep
        // retries.
        if let Err(error) = synapse_store.reclaim_freelist_if_needed() {
            tracing::warn!(
                target: "maintenance",
                error = %error,
                "freelist reclaim skipped at open"
            );
        }
        Ok(synapse_store)
    }

    /// Return the current SQLite freelist page count.
    pub fn freelist_count(&self) -> Result<u64, SynapseStoreError> {
        let count = self.store.with_conn(|conn| {
            let count: i64 = conn.query_row("PRAGMA freelist_count", [], |row| row.get(0))?;
            Ok(count.max(0) as u64)
        })?;
        Ok(count)
    }

    /// Return the current SQLite total page count.
    pub fn page_count(&self) -> Result<u64, SynapseStoreError> {
        let count = self.store.with_conn(|conn| {
            let count: i64 = conn.query_row("PRAGMA page_count", [], |row| row.get(0))?;
            Ok(count.max(0) as u64)
        })?;
        Ok(count)
    }

    /// Return the current SQLite database page size in bytes.
    pub fn page_size(&self) -> Result<u64, SynapseStoreError> {
        let size = self.store.with_conn(|conn| {
            let size: i64 = conn.query_row("PRAGMA page_size", [], |row| row.get(0))?;
            Ok(size.max(0) as u64)
        })?;
        Ok(size)
    }

    #[doc(hidden)]
    pub fn pub_connection_for_test<F, T>(&self, op: F) -> Result<T, SynapseStoreError>
    where
        F: FnOnce(&rusqlite::Connection) -> Result<T, rusqlite::Error>,
    {
        let result = self.store.with_conn(|conn| op(conn))?;
        Ok(result)
    }

    /// Reclaim unused database pages by executing VACUUM when free page volume exceeds thresholds
    /// or when a migration asked for it.
    ///
    /// The SQLite online backup API copies every allocated page in the database file,
    /// including free pages on the freelist. When schema migrations or large deletions
    /// leave tens of thousands of free pages behind, every subsequent backup generation
    /// wastes time and storage copying unallocated space.
    ///
    /// To avoid repeated exclusive I/O penalties on an active or data-only store, VACUUM
    /// is otherwise executed only when both of the following criteria are satisfied:
    /// 1. `freelist_count * page_size >= RECLAIM_FREELIST_MIN_BYTES` (at least 64 MiB of free pages).
    /// 2. `freelist_count >= page_count / RECLAIM_FREELIST_PAGE_RATIO_DIVISOR` (at least half of all pages are free).
    ///
    /// The first call after a migration that removed private data runs VACUUM
    /// whatever the size, because deleted values stay readable in free pages. It is
    /// tried again on every call until one succeeds.
    ///
    /// Concurrency and safety:
    /// - Serialized writes: This method executes through `self.store.with_conn`, acquiring
    ///   the store's internal connection mutex. This ensures no serving sessions, writes, or
    ///   other maintenance routines run concurrently.
    /// - Outside transactions: SQLite rejects `VACUUM` inside open transactions. `with_conn`
    ///   provides direct connection access outside of any transaction block.
    /// - WAL mode compatibility: In WAL mode, SQLite performs VACUUM safely into a temporary file
    ///   and replaces the database file. It cannot and does not change the journal mode.
    pub fn reclaim_freelist_if_needed(&self) -> Result<bool, SynapseStoreError> {
        let start = std::time::Instant::now();
        let vacuum_ran = self.store.with_conn(|conn| {
            let page_size: i64 = conn.query_row("PRAGMA page_size", [], |row| row.get(0))?;
            let page_count: i64 = conn.query_row("PRAGMA page_count", [], |row| row.get(0))?;
            let freelist_count: i64 =
                conn.query_row("PRAGMA freelist_count", [], |row| row.get(0))?;

            let page_size_bytes = page_size.max(0) as u64;
            let pages = page_count.max(0) as u64;
            let free_pages = freelist_count.max(0) as u64;
            let free_bytes = free_pages.saturating_mul(page_size_bytes);

            let byte_threshold_met = free_bytes >= RECLAIM_FREELIST_MIN_BYTES;
            let ratio_threshold_met = free_pages >= pages / RECLAIM_FREELIST_PAGE_RATIO_DIVISOR;

            let erase_pending: bool =
                conn.query_row("SELECT vacuum_pending FROM module_meta", [], |row| {
                    row.get(0)
                })?;

            if erase_pending || (byte_threshold_met && ratio_threshold_met) {
                conn.execute_batch(
                    "VACUUM;
                     UPDATE module_meta SET vacuum_pending = 0 WHERE vacuum_pending <> 0;
                     PRAGMA wal_checkpoint(TRUNCATE);",
                )?;
                let after_page_count: i64 =
                    conn.query_row("PRAGMA page_count", [], |row| row.get(0))?;
                let after_freelist_count: i64 =
                    conn.query_row("PRAGMA freelist_count", [], |row| row.get(0))?;
                Ok(Some((
                    pages,
                    after_page_count.max(0) as u64,
                    free_pages,
                    after_freelist_count.max(0) as u64,
                )))
            } else {
                Ok(None)
            }
        })?;

        if let Some((before_pages, after_pages, before_free, after_free)) = vacuum_ran {
            let wall_ms = start.elapsed().as_millis() as u64;
            tracing::info!(
                target: "maintenance",
                before_page_count = before_pages,
                after_page_count = after_pages,
                before_freelist_count = before_free,
                after_freelist_count = after_free,
                wall_ms,
                "vacuum reclaimed free pages"
            );
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

fn unix_now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
