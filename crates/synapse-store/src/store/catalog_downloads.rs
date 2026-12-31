use super::jobs::{
    expire_jobs_tx, job_by_id_tx, new_job_id, purge_retained_jobs_tx, row_to_job, JOB_SELECT_SQL,
    RETENTION_OVER_SQL,
};
use super::*;

// ---------------------------------------------------------------------------
// Catalog installs and catalog download jobs
// ---------------------------------------------------------------------------

/// `jobs.kind` of a catalog `models.download` job.
pub const DOWNLOAD_JOB_KIND: &str = "models.download";
/// Download job states, stored in `jobs.state`. The first three are
/// non-terminal; a job leaves them exactly once, through the commit, cancel or
/// failure transaction.
#[cfg_attr(not(test), allow(dead_code))]
pub const DOWNLOAD_STATE_QUEUED: &str = "queued";
#[cfg_attr(not(test), allow(dead_code))]
pub const DOWNLOAD_STATE_DOWNLOADING: &str = "downloading";
#[cfg_attr(not(test), allow(dead_code))]
pub const DOWNLOAD_STATE_VERIFYING: &str = "verifying";
#[cfg_attr(not(test), allow(dead_code))]
pub const DOWNLOAD_STATE_COMMITTED: &str = "committed";
#[cfg_attr(not(test), allow(dead_code))]
pub const DOWNLOAD_STATE_FAILED: &str = "failed";
#[cfg_attr(not(test), allow(dead_code))]
pub const DOWNLOAD_STATE_CANCELLED: &str = "cancelled";
/// The non-terminal download states as an SQL list, for `state IN ...`.
#[cfg_attr(not(test), allow(dead_code))]
const DOWNLOAD_NON_TERMINAL_SQL: &str = "('queued', 'downloading', 'verifying')";
/// How long the files of a failed download wait for somebody to ask for the
/// model again before they are deleted.
pub const ABANDONED_DOWNLOAD_TTL_MS: u64 = 7 * 24 * 60 * 60 * 1000;

/// Engines a free-form embed or rerank registration may name: the owned
/// accelerated engines, none of which has a CPU execution mode. Embedding and
/// reranking serve only on owned accelerated lanes, so every other engine,
/// including the CPU-bound `ort` and `llama`, is refused for those tasks.
/// The direct-ANE worker is named through its shared constant so this list
/// can't drift from the identity the worker reports.
#[cfg_attr(not(test), allow(dead_code))]
pub const OWNED_EMBED_RERANK_ENGINES: &[&str] = &[
    "owned-metal",
    synapse_core::ANE_DIRECT_WORKER_ENGINE,
    "owned-cuda",
    "owned-vulkan",
    #[cfg(feature = "test-support")]
    "test-deterministic",
];

// Normal builds must never admit the inference double as a serving engine.
#[cfg(not(feature = "test-support"))]
const _: () = assert!(
    !list_contains(OWNED_EMBED_RERANK_ENGINES, "test-deterministic"),
    "production embed/rerank allow-list contains test-deterministic"
);

#[cfg(not(feature = "test-support"))]
const fn list_contains(list: &[&str], needle: &str) -> bool {
    let mut i = 0;
    while i < list.len() {
        let left = list[i].as_bytes();
        let right = needle.as_bytes();
        if left.len() == right.len() {
            let mut j = 0;
            while j < left.len() && left[j] == right[j] {
                j += 1;
            }
            if j == left.len() {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn is_download_non_terminal(state: &str) -> bool {
    matches!(
        state,
        DOWNLOAD_STATE_QUEUED | DOWNLOAD_STATE_DOWNLOADING | DOWNLOAD_STATE_VERIFYING
    )
}

/// The content-addressed model cache as the catalog transactions see it.
///
/// Catalog install members and download acquisitions root blobs that live on
/// disk, outside SQLite, so the cleanup and quarantine transactions touch both.
/// The store calls these methods while its transaction is open, and an error
/// rolls the transaction back. File deletions cannot be rolled back, so every
/// method must be safe to repeat: removing something already gone succeeds.
///
/// Digests are 64 lowercase hex characters with no `sha256:` prefix.
pub trait CatalogBlobCache {
    /// Size in bytes of the published blob, or `None` when it is absent.
    fn blob_size(&self, digest: &str) -> std::io::Result<Option<u64>>;
    /// Whether any pin holds the blob.
    fn is_pinned(&self, digest: &str) -> std::io::Result<bool>;
    /// Drop every pin on the blob.
    fn remove_pins(&self, digest: &str) -> std::io::Result<()>;
    /// Unlink the blob and its cache metadata; returns the bytes unlinked.
    fn delete_blob(&self, digest: &str) -> std::io::Result<u64>;
}

/// One file of an installed catalog backend: the path the catalog gives it and
/// the digest of the cached blob holding its bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogInstallMember {
    pub path: String,
    pub digest: String,
}

/// The install record of one catalog backend for one manifest, with its member
/// rows. Member rows are the only source for which blobs an install references.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogInstallRecord {
    pub catalog_id: String,
    pub manifest_digest: String,
    pub backend: String,
    pub members: Vec<CatalogInstallMember>,
}

/// A blob a download job published or reused and has not yet committed.
/// `newly_published` is true when the job, or another job that ended and passed
/// the blob on to it, created the blob, so the job's cleanup may delete it; a
/// pre-existing blob is never deleted. A failed job keeps the rows of what it
/// published, so that the same download can use those files again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownloadAcquisition {
    pub job_id: String,
    pub digest: String,
    pub newly_published: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownloadKeyBinding {
    pub request_key: String,
    pub request_digest: String,
    pub job_id: String,
}

/// Inputs to [`SynapseStore::admit_download_job`].
#[derive(Clone, Debug)]
pub struct DownloadJobRequest<'a> {
    /// The caller's request key, already defaulted when it was blank.
    pub request_key: &'a str,
    /// The digest of `{catalog_id, manifest_digest}`. All downloads of one
    /// entry manifest share it, which is how they share one job.
    pub request_digest: &'a str,
    pub module_generation: u64,
    pub params_json: &'a Value,
    pub now_ms: u64,
    pub result_retention_ttl_ms: u64,
    /// Whether the entry is complete right now. A key bound to a committed job
    /// returns that job only while this holds; otherwise it binds to a fresh
    /// job that repairs or finishes the install.
    pub entry_complete: bool,
    /// How long after its commit a finished job still answers this request.
    /// After that the request gets a new job, which checks the installed files.
    /// `None` keeps answering with the finished job for as long as it exists.
    pub committed_reuse_ms: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadAdmission {
    /// A new job was minted and the key bound to it.
    Created(JobRecord),
    /// The key now refers to an existing job.
    Attached(JobRecord),
}

impl DownloadAdmission {
    #[must_use]
    pub fn record(&self) -> &JobRecord {
        match self {
            DownloadAdmission::Created(record) | DownloadAdmission::Attached(record) => record,
        }
    }
}

/// Result of [`SynapseStore::record_download_publication`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadPublication {
    /// The acquisition row is written; the caller may publish the blob.
    Proceed { newly_published: bool },
    /// The job is already terminal; nothing was written and the caller must
    /// not publish.
    Stopped(Box<JobRecord>),
}

/// Result of [`SynapseStore::root_reused_download_blob`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadReuse {
    /// The blob is present with its size and now rooted by this job.
    Rooted,
    /// The blob is absent or has the wrong size; nothing was written and the
    /// caller must fetch the file.
    Absent,
    /// The job is already terminal; nothing was written.
    Stopped(Box<JobRecord>),
}

/// How a cancel or failure ends a download job.
#[derive(Clone, Copy, Debug)]
pub enum DownloadEnd<'a> {
    Cancelled,
    Failed { error_json: &'a Value },
}

/// What the end of a job that did not commit did with its acquired blobs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DownloadCleanup {
    /// Newly published blobs nothing else referenced, now unlinked.
    pub deleted_blobs: Vec<String>,
    /// Bytes those unlinks freed.
    pub freed_bytes: u64,
    /// Newly published blobs another running job had also acquired; that job's
    /// acquisition row now carries `newly_published`, so its own end decides
    /// about the blob if it too ends without committing.
    pub handed_off: Vec<String>,
    /// Newly published blobs kept because a member row, a pin or a
    /// free-form registration references them.
    pub kept: Vec<String>,
    /// Newly published blobs of a failed job that nothing else references.
    /// They wait [`ABANDONED_DOWNLOAD_TTL_MS`] for the next request.
    pub retained: Vec<String>,
}

/// Outcome of a compare-and-swap that ends a download job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadTransition {
    /// This call moved the job to its terminal state.
    Applied {
        record: JobRecord,
        cleanup: DownloadCleanup,
    },
    /// The job was already terminal, so the call changed nothing. Carries the
    /// job as it stands, or `None` when no download job has that id.
    Unchanged(Option<JobRecord>),
}

/// The key of one catalog install record.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CatalogInstallKey {
    pub catalog_id: String,
    pub manifest_digest: String,
    pub backend: String,
}

/// What [`SynapseStore::quarantine_catalog_blob`] removed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuarantineReport {
    /// Install records deleted because one of their members named the blob.
    pub removed_installs: Vec<CatalogInstallKey>,
    /// Non-terminal download jobs failed because they had acquired the blob.
    pub failed_jobs: Vec<String>,
    /// Bytes of the quarantined blob.
    pub freed_bytes: u64,
}

/// What [`SynapseStore::reconcile_persisted_registrations`] decided for the
/// persisted `models` rows at startup.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegistrationReconciliation {
    /// Rows the runtime may register, in `catalog_models` order.
    pub registrable: Vec<StoredModelConfig>,
    /// `(model_id, engine)` of embed/rerank rows deleted because their engine
    /// is outside [`OWNED_EMBED_RERANK_ENGINES`].
    pub deleted: Vec<(String, String)>,
    /// Rows deleted because the settings no longer provide their model.
    pub unlisted: Vec<String>,
    /// Blob digests whose pin was dropped with a deleted row.
    pub unpinned_digests: Vec<String>,
    /// Rows kept in the table but not registered because their `model_id` is
    /// catalog-reserved.
    pub skipped_reserved: Vec<String>,
}

// The module's download, serving and startup paths call these; until they are
// wired in, a non-test build sees some of them unused.
#[cfg_attr(not(test), allow(dead_code))]
impl SynapseStore {
    /// Bind a `models.download` request key to a job, minting the job when
    /// needed. At most one non-terminal download job exists per request digest
    /// (that is, per catalog entry manifest), and every key for that digest
    /// attaches to it. A key keeps returning its committed job only while the
    /// entry is complete and [`DownloadJobRequest::committed_reuse_ms`] has not
    /// passed. A key bound to a different digest is an
    /// [`SynapseStoreError::IdempotencyConflict`].
    ///
    /// The job row gets the internal request key `models.download:<job_id>`,
    /// because `jobs.request_key` lookups belong to `admit_job`, and no
    /// execution deadline: download jobs end only through their own
    /// transactions.
    pub fn admit_download_job(
        &self,
        request: &DownloadJobRequest<'_>,
    ) -> Result<DownloadAdmission, SynapseStoreError> {
        enum TxAdmission {
            Ready(Box<DownloadAdmission>),
            Conflict(String),
        }

        let params_bytes = serde_json::to_vec(request.params_json)?;
        let admission = self.store.with_conn_fenced(|tx| {
            let now_ms = sql_i64(request.now_ms)?;
            expire_jobs_tx(tx, now_ms)?;
            purge_retained_jobs_tx(tx, now_ms)?;
            if let Some(binding) = download_key_binding_tx(tx, request.request_key)? {
                if binding.request_digest != request.request_digest {
                    return Ok(TxAdmission::Conflict(binding.request_digest));
                }
                if let Some(job) = job_by_id_tx(tx, &binding.job_id)? {
                    let recent = request.committed_reuse_ms.is_none_or(|reuse_ms| {
                        job.terminal_at_ms
                            .is_some_and(|at| at.saturating_add(reuse_ms) > request.now_ms)
                    });
                    let reusable = is_download_non_terminal(&job.state)
                        || (job.state == DOWNLOAD_STATE_COMMITTED
                            && request.entry_complete
                            && recent);
                    if reusable {
                        return Ok(TxAdmission::Ready(Box::new(DownloadAdmission::Attached(
                            job,
                        ))));
                    }
                }
            }

            let admission = match active_download_job_tx(tx, request.request_digest)? {
                Some(job) => DownloadAdmission::Attached(job),
                None => {
                    let job_id = new_job_id(
                        request.request_key,
                        request.module_generation,
                        request.now_ms,
                    );
                    tx.execute(
                        "INSERT INTO jobs (
                             job_id, request_key, request_digest, kind, module_generation,
                             state, created_ms, updated_ms, execution_expires_ms,
                             result_retention_ttl_ms, terminal_at_ms, active_attempt_id,
                             params_json,
                             result_json, error_json, page_count
                         ) VALUES (
                             ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7, NULL, ?8, NULL, NULL,
                             ?9, NULL, NULL, 0
                         )",
                        params![
                            job_id,
                            format!("{DOWNLOAD_JOB_KIND}:{job_id}"),
                            request.request_digest,
                            DOWNLOAD_JOB_KIND,
                            sql_i64(request.module_generation)?,
                            DOWNLOAD_STATE_QUEUED,
                            now_ms,
                            sql_i64(request.result_retention_ttl_ms)?,
                            &params_bytes,
                        ],
                    )?;
                    DownloadAdmission::Created(
                        job_by_id_tx(tx, &job_id)?.expect("inserted download job is readable"),
                    )
                }
            };
            tx.execute(
                "INSERT INTO download_key_bindings (request_key, request_digest, job_id)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(request_key) DO UPDATE SET
                     request_digest = excluded.request_digest,
                     job_id = excluded.job_id",
                params![
                    request.request_key,
                    request.request_digest,
                    admission.record().job_id,
                ],
            )?;
            Ok(TxAdmission::Ready(Box::new(admission)))
        })?;
        match admission {
            TxAdmission::Ready(admission) => Ok(*admission),
            TxAdmission::Conflict(existing_digest) => Err(SynapseStoreError::IdempotencyConflict {
                request_key: request.request_key.to_string(),
                existing_digest,
                requested_digest: request.request_digest.to_string(),
            }),
        }
    }

    /// Move a non-terminal download job to `downloading` or `verifying`.
    /// Returns false when the job is already terminal.
    pub fn advance_download_job(
        &self,
        job_id: &str,
        state: &str,
        now_ms: u64,
    ) -> Result<bool, SynapseStoreError> {
        if state != DOWNLOAD_STATE_DOWNLOADING && state != DOWNLOAD_STATE_VERIFYING {
            return Err(SynapseStoreError::Decode(format!(
                "download job progress cannot move to state '{state}'"
            )));
        }
        let changed = self.store.with_conn_fenced(|tx| {
            tx.execute(
                &format!(
                    "UPDATE jobs SET state = ?1, updated_ms = ?2
                     WHERE job_id = ?3 AND kind = ?4 AND state IN {DOWNLOAD_NON_TERMINAL_SQL}"
                ),
                params![state, sql_i64(now_ms)?, job_id, DOWNLOAD_JOB_KIND],
            )
        })?;
        Ok(changed > 0)
    }

    /// Write the acquisition row for a blob the job is about to publish.
    ///
    /// The caller holds the job's publish lock, which the commit, cancel and
    /// failure paths also take, and publishes only on `Proceed`. So no blob is
    /// published after the job is terminal, and every published blob has a row
    /// its cleanup will see. `newly_published` is true when the blob is absent
    /// now or a failed job had left it for this download; a row this job
    /// already holds keeps `newly_published` if either write set it.
    pub fn record_download_publication(
        &self,
        job_id: &str,
        digest: &str,
        cache: &dyn CatalogBlobCache,
    ) -> Result<DownloadPublication, SynapseStoreError> {
        let digest = normalize_blob_digest(digest)?;
        let publication = self.store.with_conn_fenced(|tx| {
            if let Some(stopped) = stopped_download_job_tx(tx, job_id)? {
                return Ok(DownloadPublication::Stopped(Box::new(stopped)));
            }
            let newly_published = cache
                .blob_size(&digest)
                .map_err(|error| cache_error("stat blob", &digest, error))?
                .is_none();
            let newly_published = take_over_abandoned_tx(tx, &digest)? || newly_published;
            tx.execute(
                "INSERT INTO download_acquisitions (job_id, digest, newly_published)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(job_id, digest) DO UPDATE SET
                     newly_published = MAX(newly_published, excluded.newly_published)",
                params![job_id, digest, newly_published],
            )?;
            Ok(DownloadPublication::Proceed { newly_published })
        })?;
        Ok(publication)
    }

    /// Root an already-cached blob for this job instead of fetching it.
    ///
    /// In one transaction the job confirms the blob is present with
    /// `size_bytes` and writes its acquisition row, so another job's cleanup
    /// cannot delete the blob before this job commits or ends. `newly_published`
    /// is false, which keeps this job's own cleanup from deleting the blob,
    /// unless a failed job had left it for this download: then this job takes
    /// over the responsibility for it.
    pub fn root_reused_download_blob(
        &self,
        job_id: &str,
        digest: &str,
        size_bytes: u64,
        cache: &dyn CatalogBlobCache,
    ) -> Result<DownloadReuse, SynapseStoreError> {
        let digest = normalize_blob_digest(digest)?;
        let reuse = self.store.with_conn_fenced(|tx| {
            if let Some(stopped) = stopped_download_job_tx(tx, job_id)? {
                return Ok(DownloadReuse::Stopped(Box::new(stopped)));
            }
            let present = cache
                .blob_size(&digest)
                .map_err(|error| cache_error("stat blob", &digest, error))?;
            if present != Some(size_bytes) {
                return Ok(DownloadReuse::Absent);
            }
            let taken_over = take_over_abandoned_tx(tx, &digest)?;
            tx.execute(
                "INSERT INTO download_acquisitions (job_id, digest, newly_published)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(job_id, digest) DO UPDATE SET
                     newly_published = MAX(newly_published, excluded.newly_published)",
                params![job_id, digest, taken_over],
            )?;
            Ok(DownloadReuse::Rooted)
        })?;
        Ok(reuse)
    }

    /// Commit a download job: compare-and-swap from a non-terminal state to
    /// `committed`, in one transaction that writes an install record with its
    /// member rows for every backend in `installs` (the job's target set,
    /// whether or not any byte was fetched), replacing any earlier member set
    /// for the same record, and deletes the job's acquisition rows, whose
    /// blobs the member rows now root. Commit never runs cleanup. If the job
    /// is already terminal nothing changes.
    pub fn commit_download_job(
        &self,
        job_id: &str,
        installs: &[CatalogInstallRecord],
        now_ms: u64,
    ) -> Result<DownloadTransition, SynapseStoreError> {
        let installs = installs
            .iter()
            .map(normalize_install_record)
            .collect::<Result<Vec<_>, _>>()?;
        let transition = self.store.with_conn_fenced(|tx| {
            let changed = tx.execute(
                &format!(
                    "UPDATE jobs SET state = ?1, updated_ms = ?2, terminal_at_ms = ?2,
                         execution_expires_ms = NULL, active_attempt_id = NULL,
                         error_json = NULL
                     WHERE job_id = ?3 AND kind = ?4 AND state IN {DOWNLOAD_NON_TERMINAL_SQL}"
                ),
                params![
                    DOWNLOAD_STATE_COMMITTED,
                    sql_i64(now_ms)?,
                    job_id,
                    DOWNLOAD_JOB_KIND
                ],
            )?;
            if changed == 0 {
                return Ok(DownloadTransition::Unchanged(download_job_tx(tx, job_id)?));
            }
            for install in &installs {
                tx.execute(
                    "DELETE FROM catalog_install_members
                     WHERE catalog_id = ?1 AND manifest_digest = ?2 AND backend = ?3",
                    params![install.catalog_id, install.manifest_digest, install.backend],
                )?;
                tx.execute(
                    "INSERT OR IGNORE INTO catalog_installs (catalog_id, manifest_digest, backend)
                     VALUES (?1, ?2, ?3)",
                    params![install.catalog_id, install.manifest_digest, install.backend],
                )?;
                for member in &install.members {
                    tx.execute(
                        "INSERT INTO catalog_install_members (
                             catalog_id, manifest_digest, backend, path, digest
                         ) VALUES (?1, ?2, ?3, ?4, ?5)",
                        params![
                            install.catalog_id,
                            install.manifest_digest,
                            install.backend,
                            member.path,
                            member.digest,
                        ],
                    )?;
                }
            }
            tx.execute(
                "DELETE FROM download_acquisitions WHERE job_id = ?1",
                params![job_id],
            )?;
            if !installs.is_empty() {
                crate::enqueue_models_changed(tx, now_ms)?;
            }
            Ok(DownloadTransition::Applied {
                record: job_by_id_tx(tx, job_id)?.expect("committed download job is readable"),
                cleanup: DownloadCleanup::default(),
            })
        })?;
        Ok(transition)
    }

    /// Cancel or fail a download job: compare-and-swap from a non-terminal
    /// state, and in the same transaction settle its blobs (see
    /// [`DownloadCleanup`]). A cancelled job's own blobs are deleted; a failed
    /// job's wait for the next request. A job that already committed, or
    /// already ended, is left unchanged.
    pub fn end_download_job(
        &self,
        job_id: &str,
        end: DownloadEnd<'_>,
        cache: &dyn CatalogBlobCache,
        now_ms: u64,
    ) -> Result<DownloadTransition, SynapseStoreError> {
        let (state, error_bytes) = download_end_columns(end)?;
        let transition = self.store.with_conn_fenced(|tx| {
            let Some(cleanup) =
                end_download_job_tx(tx, job_id, state, error_bytes.as_deref(), now_ms, cache)?
            else {
                // Unknown once its retention is over, as for every other reader.
                let over: bool = tx.query_row(
                    &format!(
                        "SELECT EXISTS(SELECT 1 FROM jobs WHERE job_id = ?2 AND {RETENTION_OVER_SQL})"
                    ),
                    params![sql_i64(now_ms)?, job_id],
                    |row| row.get(0),
                )?;
                let job = download_job_tx(tx, job_id)?.filter(|_| !over);
                return Ok(DownloadTransition::Unchanged(job));
            };
            Ok(DownloadTransition::Applied {
                record: job_by_id_tx(tx, job_id)?.expect("ended download job is readable"),
                cleanup,
            })
        })?;
        Ok(transition)
    }

    /// Fail every non-terminal download job minted by an earlier module
    /// generation. Runs at startup, before any new download job exists; a job
    /// whose process died has no one left to finish it, but what it published
    /// stays for the next request. Returns the ids of the failed jobs.
    pub fn fail_interrupted_download_jobs(
        &self,
        current_generation: u64,
        error_json: &Value,
        cache: &dyn CatalogBlobCache,
        now_ms: u64,
    ) -> Result<Vec<String>, SynapseStoreError> {
        self.fail_interrupted_download_jobs_with(
            current_generation,
            |_| error_json.clone(),
            cache,
            now_ms,
        )
    }

    /// Records a restart failure for each unfinished job, letting the caller name
    /// the job's catalog model in its error.
    pub fn fail_interrupted_download_jobs_with(
        &self,
        current_generation: u64,
        error_for_model: impl Fn(Option<&str>) -> Value,
        cache: &dyn CatalogBlobCache,
        now_ms: u64,
    ) -> Result<Vec<String>, SynapseStoreError> {
        let failed = self.store.with_conn_fenced(|tx| {
            let mut stmt = tx.prepare(&format!(
                "SELECT job_id, CASE WHEN json_valid(params_json) THEN
                     CASE WHEN json_type(params_json, '$.catalog_id') = 'text'
                          THEN params_json ->> '$.catalog_id' END
                 END FROM jobs
                 WHERE kind = ?1 AND module_generation < ?2
                   AND state IN {DOWNLOAD_NON_TERMINAL_SQL}
                 ORDER BY created_ms, job_id"
            ))?;
            let jobs = stmt
                .query_map(
                    params![DOWNLOAD_JOB_KIND, sql_i64(current_generation)?],
                    |row| Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?)),
                )?
                .collect::<Result<Vec<_>, _>>()?;
            drop(stmt);
            let mut failed = Vec::new();
            for (job_id, model) in jobs {
                let error_bytes = error_for_model(model.as_deref()).to_string().into_bytes();
                if end_download_job_tx(
                    tx,
                    &job_id,
                    DOWNLOAD_STATE_FAILED,
                    Some(&error_bytes),
                    now_ms,
                    cache,
                )?
                .is_some()
                {
                    failed.push(job_id);
                }
            }
            Ok(failed)
        })?;
        Ok(failed)
    }

    /// Quarantine a cached blob whose bytes no longer match their digest.
    ///
    /// One transaction fails every non-terminal download job holding an
    /// acquisition row for the blob, drops every such row, deletes
    /// every install record with a member naming the blob and the member rows
    /// naming it, drops the blob's pins and unlinks the blob. Other
    /// blobs are untouched: an affected install's other member rows stay, so
    /// those blobs remain rooted and the next download reuses them and fetches
    /// only the quarantined file. The commit that reinstalls the backend
    /// replaces its member set. A free-form registration naming the blob stays
    /// registered; its next load finds the blob missing.
    pub fn quarantine_catalog_blob(
        &self,
        digest: &str,
        job_error_json: &Value,
        cache: &dyn CatalogBlobCache,
        now_ms: u64,
    ) -> Result<QuarantineReport, SynapseStoreError> {
        let digest = normalize_blob_digest(digest)?;
        let error_bytes = serde_json::to_vec(job_error_json)?;
        let report = self.store.with_conn_fenced(|tx| {
            let mut report = QuarantineReport::default();
            let mut stmt = tx.prepare(&format!(
                "SELECT DISTINCT a.job_id FROM download_acquisitions a
                 JOIN jobs j ON j.job_id = a.job_id
                 WHERE a.digest = ?1 AND j.kind = ?2
                   AND j.state IN {DOWNLOAD_NON_TERMINAL_SQL}
                 ORDER BY a.job_id"
            ))?;
            let holders = stmt
                .query_map(params![digest, DOWNLOAD_JOB_KIND], |row| {
                    row.get::<_, String>(0)
                })?
                .collect::<Result<Vec<_>, _>>()?;
            drop(stmt);
            for job_id in holders {
                if end_download_job_tx(
                    tx,
                    &job_id,
                    DOWNLOAD_STATE_FAILED,
                    Some(&error_bytes),
                    now_ms,
                    cache,
                )?
                .is_some()
                {
                    report.failed_jobs.push(job_id);
                }
            }
            // The blob goes, so no row may later claim to have published it.
            tx.execute(
                "DELETE FROM download_acquisitions WHERE digest = ?1",
                params![digest],
            )?;

            let mut stmt = tx.prepare(
                "SELECT DISTINCT catalog_id, manifest_digest, backend
                 FROM catalog_install_members WHERE digest = ?1
                 ORDER BY catalog_id, manifest_digest, backend",
            )?;
            let installs = stmt
                .query_map(params![digest], |row| {
                    Ok(CatalogInstallKey {
                        catalog_id: row.get(0)?,
                        manifest_digest: row.get(1)?,
                        backend: row.get(2)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            drop(stmt);
            for install in &installs {
                tx.execute(
                    "DELETE FROM catalog_installs
                     WHERE catalog_id = ?1 AND manifest_digest = ?2 AND backend = ?3",
                    params![install.catalog_id, install.manifest_digest, install.backend],
                )?;
            }
            report.removed_installs = installs;
            tx.execute(
                "DELETE FROM catalog_install_members WHERE digest = ?1",
                params![digest],
            )?;

            cache
                .remove_pins(&digest)
                .map_err(|error| cache_error("remove pins of", &digest, error))?;
            report.freed_bytes = cache
                .delete_blob(&digest)
                .map_err(|error| cache_error("delete blob", &digest, error))?;
            Ok(report)
        })?;
        Ok(report)
    }

    /// Match derived verification against the expected digest and current file identity.
    pub fn catalog_file_verified(
        &self,
        install: &CatalogInstallRecord,
        path: &str,
        expected: &str,
        stamp: &[String; 5],
    ) -> Result<bool, SynapseStoreError> {
        Ok(self.store.with_conn(|conn| {
            conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM catalog_file_verifications
                 WHERE catalog_id=?1 AND manifest_digest=?2 AND backend=?3 AND path=?4
                   AND expected_sha256=?5 AND device=?6 AND inode=?7 AND size=?8
                   AND mtime_ns=?9 AND ctime_ns=?10)",
                params![
                    install.catalog_id,
                    install.manifest_digest,
                    install.backend,
                    path,
                    expected,
                    stamp[0],
                    stamp[1],
                    stamp[2],
                    stamp[3],
                    stamp[4]
                ],
                |row| row.get(0),
            )
        })?)
    }

    /// The files of an install, downloaded or built, that were hashed and found
    /// right: each with its hash and the identity it had then.
    pub fn catalog_checked_files(
        &self,
        install: &CatalogInstallRecord,
    ) -> Result<Vec<(String, [String; 5])>, SynapseStoreError> {
        Ok(self.store.with_conn(|conn| {
            conn.prepare(
                "SELECT expected_sha256, device, inode, size, mtime_ns, ctime_ns
                 FROM catalog_file_verifications
                 WHERE catalog_id=?1 AND manifest_digest=?2 AND backend=?3",
            )?
            .query_map(
                params![install.catalog_id, install.manifest_digest, install.backend],
                |row| {
                    Ok((
                        row.get(0)?,
                        [
                            row.get(1)?,
                            row.get(2)?,
                            row.get(3)?,
                            row.get(4)?,
                            row.get(5)?,
                        ],
                    ))
                },
            )?
            .collect()
        })?)
    }

    pub fn record_catalog_file_verification(
        &self,
        install: &CatalogInstallRecord,
        path: &str,
        expected: &str,
        stamp: &[String; 5],
    ) -> Result<(), SynapseStoreError> {
        self.store.with_conn_fenced(|tx| {
            tx.execute(
                "INSERT OR REPLACE INTO catalog_file_verifications
                 SELECT catalog_id, manifest_digest, backend, path, ?5, ?6, ?7, ?8, ?9, ?10
                 FROM catalog_install_members WHERE catalog_id=?1 AND manifest_digest=?2
                 AND backend=?3 AND path=?4 AND digest=?5",
                params![
                    install.catalog_id,
                    install.manifest_digest,
                    install.backend,
                    path,
                    expected,
                    stamp[0],
                    stamp[1],
                    stamp[2],
                    stamp[3],
                    stamp[4]
                ],
            )?;
            Ok(())
        })?;
        Ok(())
    }

    /// Remember that a file built from an install (not downloaded with it) was
    /// hashed and matched `expected`. The row's path is
    /// [`derived_verification_path`], which [`Self::catalog_file_verified`]
    /// takes to look it up again.
    pub fn record_catalog_derived_verification(
        &self,
        install: &CatalogInstallRecord,
        name: &str,
        expected: &str,
        stamp: &[String; 5],
    ) -> Result<(), SynapseStoreError> {
        self.store.with_conn_fenced(|tx| {
            tx.execute(
                "INSERT OR REPLACE INTO catalog_file_verifications
                 SELECT catalog_id, manifest_digest, backend, ?4, ?5, ?6, ?7, ?8, ?9, ?10
                 FROM catalog_installs WHERE catalog_id=?1 AND manifest_digest=?2
                 AND backend=?3",
                params![
                    install.catalog_id,
                    install.manifest_digest,
                    install.backend,
                    derived_verification_path(name),
                    expected,
                    stamp[0],
                    stamp[1],
                    stamp[2],
                    stamp[3],
                    stamp[4]
                ],
            )?;
            Ok(())
        })?;
        Ok(())
    }

    /// Forget that an install's files, downloaded or built, were found right, so
    /// that each is hashed again before its next use.
    pub fn forget_catalog_file_verifications(
        &self,
        catalog_id: &str,
        manifest_digest: &str,
        backend: &str,
    ) -> Result<(), SynapseStoreError> {
        self.store.with_conn_fenced(|tx| {
            tx.execute(
                "DELETE FROM catalog_file_verifications WHERE catalog_id=?1
                 AND manifest_digest=?2 AND backend=?3",
                params![catalog_id, manifest_digest, backend],
            )?;
            Ok(())
        })?;
        Ok(())
    }

    /// Whether this backend of a catalog entry is installed from this manifest.
    pub fn catalog_installed(
        &self,
        catalog_id: &str,
        manifest_digest: &str,
        backend: &str,
    ) -> Result<bool, SynapseStoreError> {
        Ok(self.store.with_conn(|conn| {
            conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM catalog_installs
                 WHERE catalog_id = ?1 AND manifest_digest = ?2 AND backend = ?3)",
                params![catalog_id, manifest_digest, backend],
                |row| row.get(0),
            )
        })?)
    }

    /// The keys of all installs, current and stale manifests alike.
    pub fn catalog_install_keys(&self) -> Result<BTreeSet<CatalogInstallKey>, SynapseStoreError> {
        Ok(self.store.with_conn(|conn| {
            conn.prepare("SELECT catalog_id, manifest_digest, backend FROM catalog_installs")?
                .query_map([], |row| {
                    Ok(CatalogInstallKey {
                        catalog_id: row.get(0)?,
                        manifest_digest: row.get(1)?,
                        backend: row.get(2)?,
                    })
                })?
                .collect()
        })?)
    }

    /// Every install record of a catalog entry, current and stale manifests
    /// alike, with its member rows.
    pub fn catalog_installs(
        &self,
        catalog_id: &str,
    ) -> Result<Vec<CatalogInstallRecord>, SynapseStoreError> {
        let installs = self.store.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT manifest_digest, backend FROM catalog_installs
                 WHERE catalog_id = ?1 ORDER BY manifest_digest, backend",
            )?;
            let keys = stmt
                .query_map(params![catalog_id], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            let mut members = conn.prepare(
                "SELECT path, digest FROM catalog_install_members
                 WHERE catalog_id = ?1 AND manifest_digest = ?2 AND backend = ?3
                 ORDER BY path",
            )?;
            let mut installs = Vec::with_capacity(keys.len());
            for (manifest_digest, backend) in keys {
                let rows = members
                    .query_map(params![catalog_id, manifest_digest, backend], |row| {
                        Ok(CatalogInstallMember {
                            path: row.get(0)?,
                            digest: row.get(1)?,
                        })
                    })?
                    .collect::<Result<Vec<_>, _>>()?;
                installs.push(CatalogInstallRecord {
                    catalog_id: catalog_id.to_string(),
                    manifest_digest,
                    backend,
                    members: rows,
                });
            }
            Ok(installs)
        })?;
        Ok(installs)
    }

    /// The acquisition rows a download job holds.
    pub fn download_acquisitions(
        &self,
        job_id: &str,
    ) -> Result<Vec<DownloadAcquisition>, SynapseStoreError> {
        let rows = self.store.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT job_id, digest, newly_published FROM download_acquisitions
                 WHERE job_id = ?1 ORDER BY digest",
            )?;
            let rows = stmt
                .query_map(params![job_id], |row| {
                    Ok(DownloadAcquisition {
                        job_id: row.get(0)?,
                        digest: row.get(1)?,
                        newly_published: row.get(2)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })?;
        Ok(rows)
    }

    pub fn download_key_binding(
        &self,
        request_key: &str,
    ) -> Result<Option<DownloadKeyBinding>, SynapseStoreError> {
        let binding = self
            .store
            .with_conn_fenced(|tx| download_key_binding_tx(tx, request_key))?;
        Ok(binding)
    }

    /// Delete what failed downloads published and nobody has asked for again
    /// within [`ABANDONED_DOWNLOAD_TTL_MS`]. It goes by the rows the jobs left,
    /// never by what lies in the blobs folder, which other programs also use.
    /// Returns the bytes freed.
    pub fn delete_abandoned_downloads(
        &self,
        cache: &dyn CatalogBlobCache,
        now_ms: u64,
    ) -> Result<u64, SynapseStoreError> {
        let freed = self.store.with_conn_fenced(|tx| {
            let mut stmt = tx.prepare(
                "SELECT DISTINCT a.job_id FROM download_acquisitions a
                 JOIN jobs j ON j.job_id = a.job_id
                 WHERE j.kind = ?1 AND j.state = ?2 AND j.terminal_at_ms <= ?3",
            )?;
            let job_ids = stmt
                .query_map(
                    params![
                        DOWNLOAD_JOB_KIND,
                        DOWNLOAD_STATE_FAILED,
                        sql_i64(now_ms.saturating_sub(ABANDONED_DOWNLOAD_TTL_MS))?
                    ],
                    |row| row.get::<_, String>(0),
                )?
                .collect::<Result<Vec<_>, _>>()?;
            drop(stmt);
            let mut freed = 0u64;
            for job_id in job_ids {
                let cleanup = settle_acquisitions_tx(tx, &job_id, cache, false)?;
                freed = freed.saturating_add(cleanup.freed_bytes);
            }
            Ok(freed)
        })?;
        Ok(freed)
    }

    /// Every download job that has not ended yet.
    pub fn active_download_jobs(&self) -> Result<Vec<JobRecord>, SynapseStoreError> {
        let jobs = self.store.with_conn(|conn| {
            let mut stmt = conn.prepare(&format!(
                "{JOB_SELECT_SQL} WHERE kind = ?1 AND state IN {DOWNLOAD_NON_TERMINAL_SQL}"
            ))?;
            let jobs = stmt
                .query_map(params![DOWNLOAD_JOB_KIND], row_to_job)?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(jobs)
        })?;
        Ok(jobs)
    }

    /// The non-terminal download job for a request digest, if one exists.
    pub fn active_download_job(
        &self,
        request_digest: &str,
    ) -> Result<Option<JobRecord>, SynapseStoreError> {
        let job = self
            .store
            .with_conn_fenced(|tx| active_download_job_tx(tx, request_digest))?;
        Ok(job)
    }
}

/// The verification-row path of a file built from an install. The prefix keeps
/// it apart from the install's downloaded members, whose paths have no colon.
pub fn derived_verification_path(name: &str) -> String {
    format!("derived:{name}")
}

fn download_end_columns(
    end: DownloadEnd<'_>,
) -> Result<(&'static str, Option<Vec<u8>>), SynapseStoreError> {
    Ok(match end {
        DownloadEnd::Cancelled => (DOWNLOAD_STATE_CANCELLED, None),
        DownloadEnd::Failed { error_json } => {
            (DOWNLOAD_STATE_FAILED, Some(serde_json::to_vec(error_json)?))
        }
    })
}

/// Compare-and-swap a download job into `state` (cancelled or failed) and
/// settle its blobs. Returns `None`, changing nothing, when the job is not a
/// non-terminal download job.
#[cfg_attr(not(test), allow(dead_code))]
fn end_download_job_tx(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
    state: &str,
    error_bytes: Option<&[u8]>,
    now_ms: u64,
    cache: &dyn CatalogBlobCache,
) -> rusqlite::Result<Option<DownloadCleanup>> {
    let changed = tx.execute(
        &format!(
            "UPDATE jobs SET state = ?1, updated_ms = ?2, terminal_at_ms = ?2,
                 execution_expires_ms = NULL, active_attempt_id = NULL,
                 error_json = ?3, result_json = NULL
             WHERE job_id = ?4 AND kind = ?5 AND state IN {DOWNLOAD_NON_TERMINAL_SQL}"
        ),
        params![
            state,
            sql_i64(now_ms)?,
            error_bytes,
            job_id,
            DOWNLOAD_JOB_KIND
        ],
    )?;
    if changed == 0 {
        return Ok(None);
    }
    settle_acquisitions_tx(tx, job_id, cache, state == DOWNLOAD_STATE_FAILED).map(Some)
}

/// Decide about the blobs of a download job that ended without committing.
///
/// Each newly published blob is handed off when another running job also
/// acquired it (that job's row takes over `newly_published`), and kept when a
/// member row, a pin or a free-form registration references it. Of the
/// rest, `retain` keeps the blob together with this job's row, so that the next
/// download of the same file can take both over; otherwise the blob is
/// unlinked. Blobs the job only reused are pre-existing and never deleted. All
/// the job's other acquisition rows go.
#[cfg_attr(not(test), allow(dead_code))]
fn settle_acquisitions_tx(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
    cache: &dyn CatalogBlobCache,
    retain: bool,
) -> rusqlite::Result<DownloadCleanup> {
    let mut stmt = tx.prepare(
        "SELECT digest FROM download_acquisitions
         WHERE job_id = ?1 AND newly_published = 1 ORDER BY digest",
    )?;
    let published = stmt
        .query_map(params![job_id], |row| row.get::<_, String>(0))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);
    tx.execute(
        "DELETE FROM download_acquisitions WHERE job_id = ?1 AND (newly_published = 0 OR ?2)",
        params![job_id, !retain],
    )?;

    let mut cleanup = DownloadCleanup::default();
    for digest in published {
        let handed_off = tx.execute(
            &format!(
                "UPDATE download_acquisitions SET newly_published = 1
                 WHERE digest = ?1 AND job_id <> ?2 AND job_id IN (
                     SELECT job_id FROM jobs WHERE state IN {DOWNLOAD_NON_TERMINAL_SQL}
                 )"
            ),
            params![digest, job_id],
        )?;
        let member: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM catalog_install_members WHERE digest = ?1)",
            params![digest],
            |row| row.get(0),
        )?;
        let referenced = member
            || cache
                .is_pinned(&digest)
                .map_err(|error| cache_error("read pins of", &digest, error))?
            || free_form_references_digest_tx(tx, &digest)?;
        if handed_off == 0 && !referenced && retain {
            cleanup.retained.push(digest);
            continue;
        }
        // Someone else answers for the blob now, or it is deleted below.
        tx.execute(
            "DELETE FROM download_acquisitions WHERE job_id = ?1 AND digest = ?2",
            params![job_id, digest],
        )?;
        if handed_off > 0 {
            cleanup.handed_off.push(digest);
        } else if referenced {
            cleanup.kept.push(digest);
        } else {
            let freed = cache
                .delete_blob(&digest)
                .map_err(|error| cache_error("delete blob", &digest, error))?;
            cleanup.freed_bytes = cleanup.freed_bytes.saturating_add(freed);
            cleanup.deleted_blobs.push(digest);
        }
    }
    Ok(cleanup)
}

/// Drop the rows that ended jobs left for this blob. True when one of them had
/// published it, so the job that takes the blob over answers for it from now on.
#[cfg_attr(not(test), allow(dead_code))]
fn take_over_abandoned_tx(tx: &rusqlite::Transaction<'_>, digest: &str) -> rusqlite::Result<bool> {
    let dropped = tx.execute(
        &format!(
            "DELETE FROM download_acquisitions
             WHERE digest = ?1 AND newly_published = 1 AND job_id NOT IN (
                 SELECT job_id FROM jobs WHERE state IN {DOWNLOAD_NON_TERMINAL_SQL}
             )"
        ),
        params![digest],
    )?;
    Ok(dropped > 0)
}

/// Whether a persisted free-form registration names the blob. The check is a
/// substring match over the stored config JSON, so it errs towards keeping a
/// blob: any locator, artifact digest or other field carrying the digest
/// counts, in either case and with or without the `sha256:` prefix.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn free_form_references_digest_tx(
    tx: &rusqlite::Transaction<'_>,
    digest: &str,
) -> rusqlite::Result<bool> {
    tx.query_row(
        "SELECT EXISTS(
             SELECT 1 FROM models WHERE instr(lower(CAST(config_json AS TEXT)), ?1) > 0
         )",
        params![digest.to_ascii_lowercase()],
        |row| row.get(0),
    )
}

/// The blob digests a stored registration names: every `digest` or
/// `artifact_digest` string field anywhere in its config that is a sha256.
/// Read from raw JSON so a row this binary can no longer decode still
/// releases its pins.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn registration_blob_digests(config_json: &[u8]) -> BTreeSet<String> {
    fn collect(value: &Value, digests: &mut BTreeSet<String>) {
        match value {
            Value::Object(fields) => {
                for (key, field) in fields {
                    if key == "digest" || key == "artifact_digest" {
                        if let Some(digest) = field
                            .as_str()
                            .and_then(|text| normalize_blob_digest(text).ok())
                        {
                            digests.insert(digest);
                        }
                    }
                    collect(field, digests);
                }
            }
            Value::Array(items) => {
                for item in items {
                    collect(item, digests);
                }
            }
            _ => {}
        }
    }

    let mut digests = BTreeSet::new();
    if let Ok(value) = serde_json::from_slice::<Value>(config_json) {
        collect(&value, &mut digests);
    }
    digests
}

/// The job, when it is a download job that can no longer acquire blobs
/// because it is terminal. `None` means it is still running. An id that names
/// no download job is an error: only a running job's own worker calls this.
#[cfg_attr(not(test), allow(dead_code))]
fn stopped_download_job_tx(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
) -> rusqlite::Result<Option<JobRecord>> {
    let job = download_job_tx(tx, job_id)?.ok_or_else(|| {
        rusqlite::Error::InvalidParameterName(format!("no download job '{job_id}'"))
    })?;
    if is_download_non_terminal(&job.state) {
        Ok(None)
    } else {
        Ok(Some(job))
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn download_job_tx(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
) -> rusqlite::Result<Option<JobRecord>> {
    Ok(job_by_id_tx(tx, job_id)?.filter(|job| job.kind == DOWNLOAD_JOB_KIND))
}

#[cfg_attr(not(test), allow(dead_code))]
fn active_download_job_tx(
    tx: &rusqlite::Transaction<'_>,
    request_digest: &str,
) -> rusqlite::Result<Option<JobRecord>> {
    let sql = format!(
        "{JOB_SELECT_SQL} WHERE kind = ?1 AND request_digest = ?2
           AND state IN {DOWNLOAD_NON_TERMINAL_SQL}
         ORDER BY created_ms DESC, rowid DESC LIMIT 1"
    );
    tx.query_row(&sql, params![DOWNLOAD_JOB_KIND, request_digest], row_to_job)
        .optional()
}

#[cfg_attr(not(test), allow(dead_code))]
fn download_key_binding_tx(
    tx: &rusqlite::Transaction<'_>,
    request_key: &str,
) -> rusqlite::Result<Option<DownloadKeyBinding>> {
    tx.query_row(
        "SELECT request_key, request_digest, job_id FROM download_key_bindings
         WHERE request_key = ?1",
        params![request_key],
        |row| {
            Ok(DownloadKeyBinding {
                request_key: row.get(0)?,
                request_digest: row.get(1)?,
                job_id: row.get(2)?,
            })
        },
    )
    .optional()
}

/// A blob digest in the form the catalog tables store: 64 lowercase hex
/// characters, with any `sha256:` prefix removed.
#[cfg_attr(not(test), allow(dead_code))]
fn normalize_blob_digest(value: &str) -> Result<String, SynapseStoreError> {
    let raw = value.strip_prefix("sha256:").unwrap_or(value);
    if raw.len() != 64 || !raw.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(SynapseStoreError::Decode(format!(
            "blob digest must be 64 hex characters, got '{value}'"
        )));
    }
    Ok(raw.to_ascii_lowercase())
}

#[cfg_attr(not(test), allow(dead_code))]
fn normalize_install_record(
    record: &CatalogInstallRecord,
) -> Result<CatalogInstallRecord, SynapseStoreError> {
    if record.catalog_id.is_empty()
        || record.manifest_digest.is_empty()
        || record.backend.is_empty()
    {
        return Err(SynapseStoreError::Decode(
            "catalog install records need a catalog id, manifest digest and backend".to_string(),
        ));
    }
    let members = record
        .members
        .iter()
        .map(|member| {
            if member.path.is_empty() {
                return Err(SynapseStoreError::Decode(format!(
                    "catalog install member of {} has an empty path",
                    record.catalog_id
                )));
            }
            Ok(CatalogInstallMember {
                path: member.path.clone(),
                digest: normalize_blob_digest(&member.digest)?,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(CatalogInstallRecord {
        members,
        ..record.clone()
    })
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn cache_error(action: &str, subject: &str, error: std::io::Error) -> rusqlite::Error {
    rusqlite::Error::ToSqlConversionFailure(Box::new(std::io::Error::new(
        error.kind(),
        format!("model cache: {action} {subject}: {error}"),
    )))
}
