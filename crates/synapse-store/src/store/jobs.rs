use super::*;

pub const JOB_STATE_QUEUED: &str = "queued";
pub const JOB_STATE_RUNNING: &str = "running";
pub const JOB_STATE_DONE: &str = "done";
pub const JOB_STATE_FAILED_TRANSIENT: &str = "failed_transient";
pub const JOB_STATE_FAILED_PERMANENT: &str = "failed_permanent";

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct JobRecord {
    pub job_id: String,
    pub request_key: String,
    pub request_digest: String,
    pub kind: String,
    pub module_generation: u64,
    pub state: String,
    pub created_ms: u64,
    pub updated_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_expires_ms: Option<u64>,
    pub result_retention_ttl_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_attempt_id: Option<String>,
    pub page_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_json: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_json: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params_json: Option<Value>,
}

impl JobRecord {
    #[must_use]
    pub fn is_terminal_failed(&self) -> bool {
        self.state == JOB_STATE_FAILED_TRANSIENT || self.state == JOB_STATE_FAILED_PERMANENT
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobAdmission {
    Existing(JobRecord),
    Admitted(JobRecord),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobAttemptClaim {
    Claimed(JobRecord),
    Attached {
        record: JobRecord,
        active_attempt_id: String,
    },
    NotClaimable(JobRecord),
}

impl JobAdmission {
    #[must_use]
    pub fn record(&self) -> &JobRecord {
        match self {
            JobAdmission::Existing(record) | JobAdmission::Admitted(record) => record,
        }
    }
}

impl SynapseStore {
    #[allow(clippy::too_many_arguments)]
    pub fn admit_job(
        &self,
        request_key: &str,
        request_digest: &str,
        kind: &str,
        module_generation: u64,
        params_json: &Value,
        now_ms: u64,
        execution_ttl_ms: u64,
        result_retention_ttl_ms: u64,
    ) -> Result<JobAdmission, SynapseStoreError> {
        let params_bytes = serde_json::to_vec(params_json)?;
        let admission = self.store.with_conn_fenced(|tx| {
            match attached_job_tx(tx, request_key, request_digest, sql_i64(now_ms)?)? {
                Err(existing_digest) => return Ok(Err(existing_digest)),
                Ok(Some(existing)) => return Ok(Ok(JobAdmission::Existing(existing))),
                Ok(None) => {}
            }

            let job_id = new_job_id(request_key, module_generation, now_ms);
            let page_count = tx.query_row(
                "SELECT COUNT(1) FROM result_pages WHERE request_digest = ?1",
                params![request_digest],
                |row| row.get::<_, i64>(0),
            )?;
            tx.execute(
                "INSERT INTO jobs (
                     job_id, request_key, request_digest, kind, module_generation, state,
                     created_ms, updated_ms, execution_expires_ms,
                     result_retention_ttl_ms, terminal_at_ms, active_attempt_id,
                     params_json,
                     result_json, error_json, page_count
                 ) VALUES (
                     ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7, ?8, ?9, NULL, NULL,
                     ?10, NULL, NULL, ?11
                 )",
                params![
                    job_id,
                    request_key,
                    request_digest,
                    kind,
                    sql_i64(module_generation)?,
                    JOB_STATE_QUEUED,
                    sql_i64(now_ms)?,
                    sql_i64(now_ms.saturating_add(execution_ttl_ms))?,
                    sql_i64(result_retention_ttl_ms)?,
                    params_bytes,
                    page_count,
                ],
            )?;
            Ok(Ok(JobAdmission::Admitted(
                job_by_id_tx(tx, &job_id)?.expect("inserted job is readable"),
            )))
        })?;
        admission.map_err(|existing| key_conflict(request_key, existing, request_digest))
    }

    /// The job that `admit_job` would return for this key instead of starting
    /// a new one.
    pub fn attached_job(
        &self,
        request_key: &str,
        request_digest: &str,
        now_ms: u64,
    ) -> Result<Option<JobRecord>, SynapseStoreError> {
        self.store
            .with_conn_fenced(|tx| {
                attached_job_tx(tx, request_key, request_digest, sql_i64(now_ms)?)
            })?
            .map_err(|existing| key_conflict(request_key, existing, request_digest))
    }

    pub fn mark_job_running(
        &self,
        job_id: &str,
        module_generation: u64,
        now_ms: u64,
    ) -> Result<bool, SynapseStoreError> {
        Ok(matches!(
            self.claim_job_attempt(job_id, module_generation, now_ms)?,
            JobAttemptClaim::Claimed(_)
        ))
    }

    pub fn claim_job_attempt(
        &self,
        job_id: &str,
        module_generation: u64,
        now_ms: u64,
    ) -> Result<JobAttemptClaim, SynapseStoreError> {
        let claim = self.store.with_conn_fenced(|tx| {
            expire_jobs_tx(tx, sql_i64(now_ms)?)?;
            let active_attempt_id = new_job_id(job_id, module_generation, now_ms);
            // Pages belong to the digest, so an attempt starts after every page
            // another job for the same digest committed since this one was admitted.
            let changed = tx.execute(
                "UPDATE jobs SET state = ?1, updated_ms = ?2, active_attempt_id = ?3,
                     page_count = (SELECT COUNT(1) FROM result_pages p
                                   WHERE p.request_digest = jobs.request_digest)
                 WHERE job_id = ?4 AND module_generation = ?5 AND state = ?6
                   AND active_attempt_id IS NULL AND execution_expires_ms > ?2",
                params![
                    JOB_STATE_RUNNING,
                    sql_i64(now_ms)?,
                    active_attempt_id,
                    job_id,
                    sql_i64(module_generation)?,
                    JOB_STATE_QUEUED,
                ],
            )?;
            let record = job_by_id_tx(tx, job_id)?.ok_or(rusqlite::Error::QueryReturnedNoRows)?;
            if changed > 0 {
                return Ok(JobAttemptClaim::Claimed(record));
            }
            if let Some(active_attempt_id) = record.active_attempt_id.clone() {
                return Ok(JobAttemptClaim::Attached {
                    record,
                    active_attempt_id,
                });
            }
            Ok(JobAttemptClaim::NotClaimable(record))
        })?;
        Ok(claim)
    }

    /// Publishes one result page and names the items it holds, so that a later
    /// attempt for the same content can skip them.
    pub fn commit_job_page(
        &self,
        job_id: &str,
        page_no: u32,
        page_json: &[u8],
        item_ids: &[String],
        now_ms: u64,
    ) -> Result<(), SynapseStoreError> {
        self.store.with_conn_fenced(|tx| {
            let now_ms = sql_i64(now_ms)?;
            commit_page_tx(tx, job_id, page_no, page_json, item_ids, false, now_ms)
        })?;
        Ok(())
    }

    /// Publishes a job's last page and marks the job done in one transaction,
    /// so that whoever reads this page also learns that no other follows.
    pub fn commit_last_job_page(
        &self,
        job_id: &str,
        page_no: u32,
        page_json: &[u8],
        item_ids: &[String],
        result_json: &Value,
        now_ms: u64,
    ) -> Result<(), SynapseStoreError> {
        let result_bytes = serde_json::to_vec(result_json)?;
        self.store.with_conn_fenced(|tx| {
            let now_ms = sql_i64(now_ms)?;
            // This refuses the page of a job that has ended, so the job is
            // still active when it is marked done.
            commit_page_tx(tx, job_id, page_no, page_json, item_ids, true, now_ms)?;
            finish_job_tx(tx, job_id, &result_bytes, now_ms).map(drop)
        })?;
        Ok(())
    }

    /// Marks an active job done. Returns `false`, changing nothing, when the
    /// job already ended, including by passing its execution TTL: a recorded
    /// terminal outcome is never replaced.
    pub fn finish_job(
        &self,
        job_id: &str,
        result_json: &Value,
        now_ms: u64,
    ) -> Result<bool, SynapseStoreError> {
        let result_bytes = serde_json::to_vec(result_json)?;
        Ok(self
            .store
            .with_conn_fenced(|tx| finish_job_tx(tx, job_id, &result_bytes, sql_i64(now_ms)?))?)
    }

    /// Records the failure of an active job. A job that already ended,
    /// including by passing its execution TTL, keeps its recorded outcome.
    pub fn fail_job(
        &self,
        job_id: &str,
        transient: bool,
        error_json: &Value,
        now_ms: u64,
    ) -> Result<(), SynapseStoreError> {
        let error_bytes = serde_json::to_vec(error_json)?;
        let state = if transient {
            JOB_STATE_FAILED_TRANSIENT
        } else {
            JOB_STATE_FAILED_PERMANENT
        };
        self.store.with_conn_fenced(|tx| {
            expire_job_tx(tx, job_id, sql_i64(now_ms)?)?;
            tx.execute(
                "UPDATE jobs SET state = ?1, updated_ms = ?2, terminal_at_ms = ?2,
                     execution_expires_ms = NULL, active_attempt_id = NULL,
                     error_json = ?3, result_json = NULL
                 WHERE job_id = ?4 AND state IN (?5, ?6)",
                params![
                    state,
                    sql_i64(now_ms)?,
                    error_bytes,
                    job_id,
                    JOB_STATE_QUEUED,
                    JOB_STATE_RUNNING,
                ],
            )?;
            Ok(())
        })?;
        Ok(())
    }

    pub fn fail_prior_generation_incomplete_jobs(
        &self,
        current_generation: u64,
        error_json: &Value,
        now_ms: u64,
    ) -> Result<usize, SynapseStoreError> {
        let error_bytes = serde_json::to_vec(error_json)?;
        let changed = self.store.with_conn_fenced(|tx| {
            tx.execute(
                "UPDATE jobs SET state = ?1, updated_ms = ?2, terminal_at_ms = ?2,
                     execution_expires_ms = NULL, active_attempt_id = NULL,
                     error_json = ?3, result_json = NULL
                 WHERE module_generation < ?4 AND state IN (?5, ?6) AND kind <> ?7",
                params![
                    JOB_STATE_FAILED_TRANSIENT,
                    sql_i64(now_ms)?,
                    error_bytes,
                    sql_i64(current_generation)?,
                    JOB_STATE_QUEUED,
                    JOB_STATE_RUNNING,
                    // Download jobs fail at startup through
                    // fail_interrupted_download_jobs, which also runs their
                    // staging and blob cleanup.
                    DOWNLOAD_JOB_KIND,
                ],
            )
        })?;
        Ok(changed)
    }

    pub fn purge_expired_jobs(&self, now_ms: u64) -> Result<usize, SynapseStoreError> {
        Ok(self.store.with_conn_fenced(|tx| {
            expire_jobs_tx(tx, sql_i64(now_ms)?)?;
            purge_retained_jobs_tx(tx, sql_i64(now_ms)?)
        })?)
    }

    /// Ends the retention of a finished job at `until_ms`, unless it ends sooner
    /// anyway.
    pub fn keep_job_until(&self, job_id: &str, until_ms: u64) -> Result<(), SynapseStoreError> {
        self.store.with_conn_fenced(|tx| {
            tx.execute(
                "UPDATE jobs SET result_retention_ttl_ms = max(?2 - terminal_at_ms, 0)
                 WHERE job_id = ?1 AND terminal_at_ms + result_retention_ttl_ms > ?2",
                params![job_id, sql_i64(until_ms)?],
            )
        })?;
        Ok(())
    }

    /// The job as a caller may see it now. A job whose retention is over is
    /// unknown from that moment, whether or not a purge has deleted it yet, so
    /// reading one job needs no sweep over all of them.
    pub fn get_job(&self, job_id: &str) -> Result<Option<JobRecord>, SynapseStoreError> {
        self.get_job_at(job_id, unix_now_ms())
    }

    pub(super) fn get_job_at(
        &self,
        job_id: &str,
        now_ms: u64,
    ) -> Result<Option<JobRecord>, SynapseStoreError> {
        let record = self.store.with_conn_fenced(|tx| {
            let now_ms = sql_i64(now_ms)?;
            expire_job_tx(tx, job_id, now_ms)?;
            let sql = format!("{JOB_SELECT_SQL} WHERE job_id = ?2 AND NOT ({RETENTION_OVER_SQL})");
            tx.query_row(&sql, params![now_ms, job_id], row_to_job)
                .optional()
        })?;
        Ok(record)
    }

    pub fn get_job_page(
        &self,
        job_id: &str,
        page_index: u32,
    ) -> Result<Option<Vec<u8>>, SynapseStoreError> {
        let page = self.store.with_conn(|conn| {
            conn.query_row(
                "SELECT p.page_json
                 FROM jobs j
                 JOIN result_pages p ON p.request_digest = j.request_digest
                 WHERE j.job_id = ?1 AND p.page_no = ?2",
                params![job_id, i64::from(page_index)],
                |row| row.get::<_, Vec<u8>>(0),
            )
            .optional()
        })?;
        Ok(page)
    }

    pub fn checkpoint_count(&self, request_digest: &str) -> Result<u64, SynapseStoreError> {
        Ok(self.store.with_conn(|conn| {
            conn.query_row(
                "SELECT COUNT(1) FROM checkpoints WHERE request_digest = ?1",
                params![request_digest],
                |row| row_u64(row, 0),
            )
        })?)
    }

    pub fn committed_item_ids(
        &self,
        request_digest: &str,
    ) -> Result<std::collections::BTreeSet<String>, SynapseStoreError> {
        let ids = self.store.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT item_id FROM checkpoints
                 WHERE request_digest = ?1 ORDER BY page_no, item_id",
            )?;
            let ids = stmt
                .query_map(params![request_digest], |row| row.get::<_, String>(0))?
                .collect::<Result<std::collections::BTreeSet<_>, _>>()?;
            Ok(ids)
        })?;
        Ok(ids)
    }
}

fn key_conflict(
    request_key: &str,
    existing_digest: String,
    requested_digest: &str,
) -> SynapseStoreError {
    SynapseStoreError::IdempotencyConflict {
        request_key: request_key.to_owned(),
        existing_digest,
        requested_digest: requested_digest.to_owned(),
    }
}

/// The job that this key is bound to, unless it has failed and a new attempt is
/// due. The inner error is the digest of the other content that the key names.
fn attached_job_tx(
    tx: &rusqlite::Transaction<'_>,
    request_key: &str,
    request_digest: &str,
    now_ms: i64,
) -> rusqlite::Result<Result<Option<JobRecord>, String>> {
    expire_jobs_tx(tx, now_ms)?;
    purge_retained_jobs_tx(tx, now_ms)?;
    Ok(match job_by_request_key_tx(tx, request_key)? {
        Some(job) if job.request_digest != request_digest => Err(job.request_digest),
        job => Ok(job.filter(|job| !job.is_terminal_failed())),
    })
}

/// Appends a page to an active job. `last` says that the caller ends the job in
/// the same transaction, so nobody sees this page in any other state.
fn commit_page_tx(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
    page_no: u32,
    page_json: &[u8],
    item_ids: &[String],
    last: bool,
    now_ms: i64,
) -> rusqlite::Result<()> {
    if item_ids.is_empty() {
        return Err(rusqlite::Error::InvalidParameterName(
            "page commit must contain at least one checkpoint item".to_string(),
        ));
    }
    // A job past its execution TTL fails here even if no poll or sweep
    // has expired it yet, so a late attempt cannot publish pages.
    expire_job_tx(tx, job_id, now_ms)?;
    let (request_digest, visible_page_count, state, kind): (String, i64, String, String) = tx
        .query_row(
            "SELECT request_digest, page_count, state, kind FROM jobs WHERE job_id = ?1",
            params![job_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )?;
    if visible_page_count != i64::from(page_no) {
        return Err(rusqlite::Error::InvalidParameterName(format!(
            "page {page_no} cannot follow visible page count {visible_page_count}"
        )));
    }
    if state != JOB_STATE_RUNNING && state != JOB_STATE_QUEUED {
        return Err(rusqlite::Error::InvalidParameterName(format!(
            "cannot append a page while job state is {state}"
        )));
    }
    tx.execute(
        "INSERT INTO result_pages (
             request_digest, page_no, page_json, committed_at
         ) VALUES (?1, ?2, ?3, ?4)",
        params![request_digest, i64::from(page_no), page_json, now_ms],
    )?;
    if kind == "embed.batch" {
        // Page rows carry no unique job id, so enqueue here rather than in a page trigger.
        let state = if last { JOB_STATE_DONE } else { &state };
        crate::event_outbox::enqueue_job_page(tx, job_id, page_no, state, now_ms)?;
    }
    let mut checkpoint = tx.prepare(
        "INSERT INTO checkpoints (
             request_digest, item_id, page_no, committed_at
         ) VALUES (?1, ?2, ?3, ?4)",
    )?;
    for item_id in item_ids {
        checkpoint.execute(params![request_digest, item_id, i64::from(page_no), now_ms])?;
    }
    let changed = tx.execute(
        "UPDATE jobs SET page_count = page_count + 1, updated_ms = ?1
         WHERE job_id = ?2 AND page_count = ?3",
        params![now_ms, job_id, i64::from(page_no)],
    )?;
    if changed != 1 {
        return Err(rusqlite::Error::ExecuteReturnedResults);
    }
    Ok(())
}

fn finish_job_tx(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
    result_bytes: &[u8],
    now_ms: i64,
) -> rusqlite::Result<bool> {
    expire_job_tx(tx, job_id, now_ms)?;
    let changed = tx.execute(
        "UPDATE jobs SET state = ?1, updated_ms = ?2, terminal_at_ms = ?2,
             execution_expires_ms = NULL, active_attempt_id = NULL,
             result_json = ?3, error_json = NULL
         WHERE job_id = ?4 AND state IN (?5, ?6)",
        params![
            JOB_STATE_DONE,
            now_ms,
            result_bytes,
            job_id,
            JOB_STATE_QUEUED,
            JOB_STATE_RUNNING,
        ],
    )?;
    Ok(changed > 0)
}

pub(super) fn expire_jobs_tx(
    tx: &rusqlite::Transaction<'_>,
    now_ms: i64,
) -> rusqlite::Result<usize> {
    expire_jobs_where_tx(tx, None, now_ms)
}

fn expire_job_tx(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
    now_ms: i64,
) -> rusqlite::Result<()> {
    expire_jobs_where_tx(tx, Some(job_id), now_ms).map(drop)
}

/// Fails every active job past its execution TTL, or only `job_id` when given.
fn expire_jobs_where_tx(
    tx: &rusqlite::Transaction<'_>,
    job_id: Option<&str>,
    now_ms: i64,
) -> rusqlite::Result<usize> {
    let execution_error = serde_json::to_vec(&serde_json::json!({
        "code": "deadline_exceeded",
        "class": "transient",
        "safe_to_retry_same_request": false,
        "message": "durable job execution TTL expired",
    }))
    .expect("execution expiry error serializes");
    // Download jobs have no execution TTL: they are admitted with a NULL
    // execution_expires_ms, and the kind filter keeps them exempt even if a
    // deadline were ever written. They end only through their own commit,
    // cancel or failure transactions, which also clean up their blobs.
    // A separate predicate per scope keeps the single-job form on the primary key.
    let scope = if job_id.is_some() {
        "job_id = ?7"
    } else {
        "?7 IS NULL"
    };
    tx.execute(
        &format!(
            "UPDATE jobs SET state = ?1, updated_ms = ?2, terminal_at_ms = ?2,
                 execution_expires_ms = NULL, active_attempt_id = NULL, error_json = ?3
             WHERE {scope} AND state IN (?4, ?5) AND execution_expires_ms <= ?2
               AND kind <> ?6"
        ),
        params![
            JOB_STATE_FAILED_TRANSIENT,
            now_ms,
            execution_error,
            JOB_STATE_QUEUED,
            JOB_STATE_RUNNING,
            DOWNLOAD_JOB_KIND,
            job_id,
        ],
    )
}

/// Holds for a job that is no longer kept, with the current time as `?1`.
/// A failed download with files left for the next request stays until those
/// files are taken over or deleted: its end time says when that is due.
pub(super) const RETENTION_OVER_SQL: &str = "terminal_at_ms IS NOT NULL
           AND terminal_at_ms + result_retention_ttl_ms <= ?1
           AND NOT EXISTS (
               SELECT 1 FROM download_acquisitions a WHERE a.job_id = jobs.job_id
           )";

pub(super) fn purge_retained_jobs_tx(
    tx: &rusqlite::Transaction<'_>,
    now_ms: i64,
) -> rusqlite::Result<usize> {
    let mut stmt = tx.prepare(&format!(
        "SELECT job_id, request_digest FROM jobs WHERE {RETENTION_OVER_SQL}"
    ))?;
    let expired = stmt
        .query_map(params![now_ms], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);
    for (job_id, _) in &expired {
        tx.execute("DELETE FROM jobs WHERE job_id = ?1", params![job_id])?;
        // A download request key stays bound to its job only as long as the
        // job row exists; a binding to a purged job would point at nothing.
        tx.execute(
            "DELETE FROM download_key_bindings WHERE job_id = ?1",
            params![job_id],
        )?;
    }
    let digests = expired
        .iter()
        .map(|(_, digest)| digest)
        .collect::<std::collections::BTreeSet<_>>();
    for digest in digests {
        let remaining: i64 = tx.query_row(
            "SELECT COUNT(1) FROM jobs WHERE request_digest = ?1",
            params![digest],
            |row| row.get(0),
        )?;
        if remaining == 0 {
            tx.execute(
                "DELETE FROM checkpoints WHERE request_digest = ?1",
                params![digest],
            )?;
            tx.execute(
                "DELETE FROM result_pages WHERE request_digest = ?1",
                params![digest],
            )?;
        }
    }
    Ok(expired.len())
}

fn job_by_request_key_tx(
    tx: &rusqlite::Transaction<'_>,
    request_key: &str,
) -> rusqlite::Result<Option<JobRecord>> {
    let sql = format!(
        "{JOB_SELECT_SQL} WHERE request_key = ?1 ORDER BY created_ms DESC, rowid DESC LIMIT 1"
    );
    tx.query_row(&sql, params![request_key], row_to_job)
        .optional()
}

pub(super) fn job_by_id_tx(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
) -> rusqlite::Result<Option<JobRecord>> {
    let sql = format!("{JOB_SELECT_SQL} WHERE job_id = ?1");
    tx.query_row(&sql, params![job_id], row_to_job).optional()
}

pub(super) const JOB_SELECT_SQL: &str = "SELECT job_id, request_key, request_digest, kind,
        module_generation, state, created_ms, updated_ms, execution_expires_ms,
        result_retention_ttl_ms, terminal_at_ms, active_attempt_id,
        page_count, result_json, error_json, params_json FROM jobs";

pub(super) fn row_to_job(row: &Row<'_>) -> rusqlite::Result<JobRecord> {
    Ok(JobRecord {
        job_id: row.get(0)?,
        request_key: row.get(1)?,
        request_digest: row.get(2)?,
        kind: row.get(3)?,
        module_generation: row_u64(row, 4)?,
        state: row.get(5)?,
        created_ms: row_u64(row, 6)?,
        updated_ms: row_u64(row, 7)?,
        execution_expires_ms: row_optional_u64(row, 8)?,
        result_retention_ttl_ms: row_u64(row, 9)?,
        terminal_at_ms: row_optional_u64(row, 10)?,
        active_attempt_id: row.get(11)?,
        page_count: row.get(12)?,
        result_json: decode_optional_json(row.get(13)?, 13)?,
        error_json: decode_optional_json(row.get(14)?, 14)?,
        params_json: decode_optional_json(row.get(15)?, 15)?,
    })
}

fn decode_optional_json(bytes: Option<Vec<u8>>, index: usize) -> rusqlite::Result<Option<Value>> {
    bytes
        .map(|bytes| {
            serde_json::from_slice(&bytes).map_err(|error| {
                rusqlite::Error::FromSqlConversionFailure(
                    index,
                    rusqlite::types::Type::Blob,
                    Box::new(error),
                )
            })
        })
        .transpose()
}

pub(super) fn new_job_id(request_key: &str, generation: u64, now_ms: u64) -> String {
    let counter = JOB_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = Sha256::new();
    hasher.update(request_key.as_bytes());
    hasher.update(generation.to_le_bytes());
    hasher.update(now_ms.to_le_bytes());
    hasher.update(counter.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    format!("job_{}", hex::encode(&hasher.finalize()[..16]))
}
