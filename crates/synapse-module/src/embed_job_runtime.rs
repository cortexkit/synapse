use super::*;

pub(crate) const DEFAULT_ENGINE_BATCH_TOKEN_BUDGET: u64 = 3_072;
pub(crate) const MAX_ENGINE_BATCH_ITEMS: usize = 8;

/// How long a finished job is kept once its caller has fetched the last page and
/// said that it needs nothing after that. It could still lose the reply and ask
/// again. The vectors of a large batch take a gigabyte.
const RELEASED_RESULT_KEPT_MS: u64 = 10 * 60 * 1_000;

/// Wait advised when the queued jobs hold as much as they may.
const JOB_ROOM_RETRY_MS: u64 = 5_000;

/// A job's batch on its loaded model. All lists are in the order of the request.
struct EmbedBatchJobWork {
    model: Arc<EmbeddingModel>,
    request_digest: String,
    ids: Vec<String>,
    tokenized: TokenizedBatch,
}

/// A batch for a catalog lane that its job still has to get ready.
pub(crate) struct CatalogEmbedBatch {
    pub(crate) items: Arc<Vec<EmbedBatchItem>>,
    /// The tokens from the check of the request, which are the ones to embed.
    pub(crate) sequences: Option<request_tokenization::CatalogSequences>,
    pub(crate) constraints: EmbedConstraints,
}

/// What a caller demands of the model besides its name.
#[derive(Default)]
pub(crate) struct EmbedConstraints {
    pub(crate) target_fingerprint: Option<String>,
    pub(crate) required_fingerprint: Option<String>,
    pub(crate) required_epoch: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct EmbedResultParams {
    job_id: String,
    #[serde(default)]
    page: Option<u32>,
    /// The caller stores what it reads and won't come back for this job.
    #[serde(default)]
    release: bool,
}

fn update_digest_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

/// Names the content of an embedding job, whichever way the job is admitted.
/// Jobs with the same digest share their result pages, so everything that can
/// change a vector or its row belongs in here, and the request key doesn't.
pub(crate) fn compute_request_digest(
    op: &str,
    lane: &str,
    fingerprint: &str,
    constraints: &EmbedConstraints,
    items: &[EmbedBatchItem],
) -> String {
    let mut hasher = Sha256::new();
    update_digest_bytes(&mut hasher, b"synapse-request-digest-v2");
    update_digest_bytes(&mut hasher, op.as_bytes());
    update_digest_bytes(&mut hasher, lane.as_bytes());
    update_digest_bytes(&mut hasher, fingerprint.as_bytes());
    let epoch = constraints.required_epoch.map(|epoch| epoch.to_string());
    for constraint in [
        &constraints.target_fingerprint,
        &constraints.required_fingerprint,
        &epoch,
    ] {
        // Tells a constraint that wasn't given from an empty one.
        hasher.update([u8::from(constraint.is_some())]);
        update_digest_bytes(
            &mut hasher,
            constraint.as_deref().unwrap_or_default().as_bytes(),
        );
    }
    hasher.update((items.len() as u64).to_be_bytes());
    for item in items {
        update_digest_bytes(&mut hasher, item.id.as_bytes());
        hasher.update(Sha256::digest(item.text.as_bytes()));
    }
    hex::encode(hasher.finalize())
}

fn job_request_key(request_key: Option<String>) -> Result<String, HandlerOutcome> {
    request_key
        .filter(|key| !key.trim().is_empty())
        .ok_or_else(|| {
            channel_error(
                "invalid_request",
                "job-shaped embed.batch requires a non-empty request_key",
            )
        })
}

/// Records a job for this key and content, or finds the one that the key
/// already has. Only a new job comes with a hold; the caller has to start it and
/// to keep the hold until the job's task ends.
fn admit_embed_job(
    state: &ModuleState,
    model_id: &str,
    request_key: &str,
    digest: &str,
    items: &[EmbedBatchItem],
) -> Result<(JobRecord, Option<embed_job::JobHold>), HandlerOutcome> {
    let now = now_ms();
    let text_bytes = items.iter().map(|item| item.text.len() as u64).sum::<u64>();
    let texts = state.runtime.embed_job_texts.reserve(text_bytes);
    let admission = if texts.is_some() {
        // Texts are private, so the store gets counts and sizes only. The job
        // reads its texts from memory, and a restart fails it, so nothing needs
        // them later.
        let params = json!({
            "model": model_id,
            "items": items.len(),
            "request_bytes": request_bytes_for_texts(items.iter().map(|item| item.text.as_str())),
        });
        state
            .store
            .admit_job(
                request_key,
                digest,
                "embed.batch",
                state.module_generation,
                &params,
                now,
                state.runtime.jobs.execution_ttl_ms,
                state.runtime.jobs.result_retention_ttl_ms,
            )
            .map(Some)
    } else {
        // There is no room for a new job, but a caller that asks again for one
        // that exists needs none.
        state
            .store
            .attached_job(request_key, digest, now)
            .map(|job| job.map(JobAdmission::Existing))
    };
    match admission {
        Ok(Some(JobAdmission::Admitted(record))) => {
            state.runtime.admission_telemetry.record_job_minted();
            log_job_admitted(model_id, &record.job_id);
            let model = resolved_catalog_lane(&state.runtime, model_id).map(|(entry, _)| {
                embed_job::CatalogJob::register(&state.runtime, &record.job_id, &entry.id)
            });
            let hold = texts.map(|texts| embed_job::JobHold {
                _texts: texts,
                _model: model,
            });
            Ok((record, hold))
        }
        Ok(Some(JobAdmission::Existing(record))) => Ok((record, None)),
        Ok(None) => {
            let error = WireOperationError::from_stable(
                StableError::queue_full(Some(JOB_ROOM_RETRY_MS)),
                "the embedding jobs that are queued or running hold as much text as they may",
            );
            record_admission_refusal(&state.runtime, model_id, None, &error.code);
            Err(result_outcome(error_payload(state, error)))
        }
        Err(SynapseStoreError::IdempotencyConflict { .. }) => Err(result_outcome(error_payload(
            state,
            WireOperationError::from_stable(
                StableError::idempotency_conflict(),
                format!(
                    "request_key '{request_key}' was already used for other content, other \
                     constraints or another fingerprint of the model; use a new request_key"
                ),
            ),
        ))),
        Err(error) => Err(channel_error("store_failure", error.to_string())),
    }
}

/// Admits a job for a batch whose model is loaded and whose texts are tokenized.
pub(crate) fn submit_embed_batch_job(
    state: Arc<ModuleState>,
    request_key: Option<String>,
    model: Arc<EmbeddingModel>,
    items: Arc<Vec<EmbedBatchItem>>,
    tokenized: TokenizedBatch,
    constraints: &EmbedConstraints,
) -> HandlerOutcome {
    let request_key = match job_request_key(request_key) {
        Ok(key) => key,
        Err(refusal) => return refusal,
    };
    let request_digest = compute_request_digest(
        "embed.batch",
        &model.model_id,
        &model.fingerprint.0,
        constraints,
        &items,
    );
    let admitted = admit_embed_job(
        &state,
        &model.model_id,
        &request_key,
        &request_digest,
        &items,
    );
    let (record, hold) = match admitted {
        Ok(admitted) => admitted,
        Err(refusal) => return refusal,
    };
    let response = job_status_payload(&state, &record);
    if let Some(hold) = hold {
        let deadline = embed_job::execution_deadline(&record);
        let work = EmbedBatchJobWork {
            model,
            request_digest,
            ids: item_ids(items),
            tokenized,
        };
        tokio::spawn(async move {
            let _hold = hold;
            execute_embed_batch_job(state, record.job_id, deadline, work).await;
        });
    }
    result_outcome(response)
}

fn job_store_error(step: &str, error: SynapseStoreError) -> WireOperationError {
    WireOperationError::from_stable(
        StableError::engine_crashed(Some(100)),
        format!("{step}: {error}"),
    )
}

async fn execute_embed_batch_job(
    state: Arc<ModuleState>,
    job_id: String,
    deadline: tokio::time::Instant,
    work: EmbedBatchJobWork,
) {
    // Jobs sharing a digest share its pages; the claim below then counts the
    // pages an earlier writer committed.
    let _writer = state
        .runtime
        .embed_digest_writers
        .acquire(&work.request_digest)
        .await;
    let claim = state
        .store
        .claim_job_attempt(&job_id, state.module_generation, now_ms());
    let ended = match claim {
        Ok(JobAttemptClaim::Claimed(record)) => {
            run_claimed_job(&state, &record, deadline, work).await
        }
        // The attempt that holds the job accounts for its end.
        Ok(JobAttemptClaim::Attached { .. }) => return,
        // The job ended while it waited for its turn, normally at its execution
        // TTL. Nothing else has counted that end.
        Ok(JobAttemptClaim::NotClaimable(_)) => Err(embed_job::ended_error()),
        Err(error) => Err(job_store_error("start the stored job", error)),
    };
    if let Err(error) = ended {
        fail_job_with_wire_error(&state, &job_id, true, error);
    }
}

async fn run_claimed_job(
    state: &ModuleState,
    record: &JobRecord,
    deadline: tokio::time::Instant,
    work: EmbedBatchJobWork,
) -> Result<(), WireOperationError> {
    let EmbedBatchJobWork {
        model,
        request_digest,
        ids,
        tokenized,
    } = work;
    let _pause_guard = lane_pause::admit(&state.runtime, &model.model_id)?;
    let started = Instant::now();
    let requested_tokens = tokenized
        .real_token_counts
        .iter()
        .map(|tokens| u64::from(*tokens))
        .sum::<u64>();
    let committed = state
        .store
        .committed_item_ids(&request_digest)
        .map_err(|error| job_store_error("read the items that are done", error))?;
    let (rows, items) = ids
        .into_iter()
        .zip(tokenized.batch.items)
        .zip(tokenized.embedded_texts)
        .zip(tokenized.submitted_sha256s)
        .zip(tokenized.real_token_counts)
        .zip(tokenized.disclosures)
        .filter(|(((((id, _), _), _), _), _)| !committed.contains(id))
        .map(
            |(((((id, tokens), text), submitted_sha256), real_tokens), disclosure)| {
                let row = JobRow {
                    id,
                    text,
                    submitted_sha256,
                    real_tokens,
                    disclosure,
                };
                (row, tokens)
            },
        )
        .unzip::<_, _, Vec<_>, Vec<_>>();

    let mut batch = TokenBatch { items };
    let mut pages = JobPages::new(state, &model, record, rows.len());
    for indices in plan_bulk_calls(&state.runtime, &batch) {
        let vectors = execute_bulk_call(
            &state.runtime,
            &model,
            &mut batch,
            &indices,
            Some(deadline),
            Some(&record.job_id),
        )
        .await?;
        for (&index, vector) in indices.iter().zip(vectors) {
            pages.push(&rows[index], vector)?;
        }
    }
    ane_lane_timing(
        "bulk_execution_total",
        &model.model_id,
        Some(&record.job_id),
        started,
    );
    pages.finish()?;
    state.runtime.admission_telemetry.record_job_completed();
    log_job_done(
        &model.model_id,
        &record.job_id,
        execution_lane(&model),
        requested_tokens,
        started,
    );
    Ok(())
}

/// Runs a whole batch in bounded engine calls and returns the vectors in the
/// order of the batch.
pub(crate) async fn execute_embedding_quanta(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    mut batch: TokenBatch,
    deadline: Option<tokio::time::Instant>,
    job_id: Option<&str>,
) -> Result<Vectors, WireOperationError> {
    let started = Instant::now();
    let mut all_vectors = vec![Vec::new(); batch.items.len()];
    for indices in plan_bulk_calls(runtime, &batch) {
        let vectors =
            execute_bulk_call(runtime, model, &mut batch, &indices, deadline, job_id).await?;
        for (&index, vector) in indices.iter().zip(vectors) {
            all_vectors[index] = vector;
        }
    }
    ane_lane_timing("bulk_execution_total", &model.model_id, job_id, started);
    Ok(all_vectors)
}

fn plan_bulk_calls(runtime: &RuntimeState, batch: &TokenBatch) -> Vec<Vec<usize>> {
    let token_budget = runtime
        .jobs
        .bulk_quantum_tokens
        .clamp(1, DEFAULT_ENGINE_BATCH_TOKEN_BUDGET);
    plan_embedding_engine_batches(batch, token_budget)
}

/// One engine call of a batch. It takes and releases the lane and the permit by
/// itself, so searches get their turn between two calls. The tokens move out of
/// `batch`, so that a large batch is never in memory twice.
async fn execute_bulk_call(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    batch: &mut TokenBatch,
    indices: &[usize],
    deadline: Option<tokio::time::Instant>,
    job_id: Option<&str>,
) -> Result<Vectors, WireOperationError> {
    // Expired work starts no further engine call; one already dispatched drains
    // under its own guards.
    if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
        return Err(WireOperationError::from_stable(
            StableError::deadline_exceeded(),
            "execution deadline passed between embedding quanta",
        ));
    }
    let items = indices
        .iter()
        .map(|&index| std::mem::take(&mut batch.items[index]))
        .collect::<Vec<_>>();
    let tokens = items.iter().map(Vec::len).sum::<usize>();
    let started = Instant::now();
    let vectors = execute_embedding(
        runtime,
        model,
        TokenBatch { items },
        QueueClass::Bulk,
        deadline,
        job_id,
    )
    .await?;
    ane_lane_timing("bulk_engine_call", &model.model_id, job_id, started);
    if embedding_profile_enabled() {
        tracing::debug!(
            target: "perf",
            items = indices.len(),
            tokens,
            engine_ms = format_args!("{:.3}", started.elapsed().as_secs_f64() * 1_000.0),
            "quanta"
        );
    }
    if vectors.len() != indices.len() {
        return Err(WireOperationError::from_stable(
            StableError::engine_crashed(None),
            format!(
                "engine returned {} vectors for {} items",
                vectors.len(),
                indices.len()
            ),
        ));
    }
    // Give the async runtime a boundary between bounded engine calls.
    tokio::task::yield_now().await;
    Ok(vectors)
}

pub(crate) fn plan_embedding_engine_batches(
    batch: &TokenBatch,
    token_budget: u64,
) -> Vec<Vec<usize>> {
    let mut order = (0..batch.items.len()).collect::<Vec<_>>();
    order.sort_by_key(|&index| batch.items[index].len());
    let token_budget = token_budget.max(1);
    let mut batches = Vec::new();
    let mut start = 0_usize;
    while start < order.len() {
        let mut end = start;
        let mut tokens = 0_u64;
        while end < order.len() {
            let item_tokens = batch.items[order[end]].len().max(1) as u64;
            if end > start
                && (end - start >= MAX_ENGINE_BATCH_ITEMS
                    || tokens.saturating_add(item_tokens) > token_budget)
            {
                break;
            }
            tokens = tokens.saturating_add(item_tokens);
            end += 1;
        }
        batches.push(order[start..end].to_vec());
        start = end;
    }
    batches
}

#[cfg(test)]
pub(crate) fn batch_token_cost(batch: &TokenBatch) -> u64 {
    batch
        .items
        .iter()
        .map(|item| item.len().max(1) as u64)
        .sum::<u64>()
        .max(1)
}

/// What a text's result row says besides the vector.
struct JobRow {
    id: String,
    text: String,
    submitted_sha256: String,
    real_tokens: u32,
    disclosure: TruncationDisclosure,
}

/// Turns finished vectors into result pages and stores each page once it is
/// full. A retry of the job starts after the stored pages, and only the rows of
/// the open page are in memory.
struct JobPages<'a> {
    state: &'a ModuleState,
    model: &'a EmbeddingModel,
    job_id: &'a str,
    page_no: u32,
    /// Rows still to come, including those of later engine calls.
    expected: usize,
    dims: u32,
    item_ids: Vec<String>,
    // The members of the open page, as JSON list elements separated by commas.
    vectors: String,
    token_counts: String,
    disclosures: String,
}

impl<'a> JobPages<'a> {
    fn new(
        state: &'a ModuleState,
        model: &'a EmbeddingModel,
        record: &'a JobRecord,
        expected: usize,
    ) -> Self {
        Self {
            state,
            model,
            job_id: &record.job_id,
            page_no: record.page_count,
            expected,
            dims: 0,
            item_ids: Vec::new(),
            vectors: String::new(),
            token_counts: String::new(),
            disclosures: String::new(),
        }
    }

    fn push(&mut self, row: &JobRow, vector: Vec<f32>) -> Result<(), WireOperationError> {
        let limit = self.state.runtime.jobs.result_page_bytes;
        self.dims = vector.len() as u32;
        let vector = serde_json::to_string(&EmbedVector {
            id: row.id.clone(),
            vector,
            content_sha256: sha256_text(&row.text),
            submitted_sha256: row.submitted_sha256.clone(),
        })
        .expect("a vector row serializes");
        let tokens = row.real_tokens.to_string();
        let disclosure = json!(row.disclosure).to_string();
        let row_bytes = vector.len() + tokens.len() + disclosure.len();
        if !self.item_ids.is_empty() && self.open_bytes() + row_bytes > limit {
            self.commit()?;
        }
        for (members, member) in [
            (&mut self.vectors, vector),
            (&mut self.token_counts, tokens),
            (&mut self.disclosures, disclosure),
        ] {
            if !members.is_empty() {
                members.push(',');
            }
            members.push_str(&member);
        }
        self.item_ids.push(row.id.clone());
        self.expected -= 1;
        // The last page stays open for `finish`.
        if self.open_bytes() >= limit && self.expected > 0 {
            self.commit()?;
        }
        Ok(())
    }

    fn open_bytes(&self) -> usize {
        self.vectors.len() + self.token_counts.len() + self.disclosures.len()
    }

    /// Closes the open page: its JSON and the ids of its items. The members that
    /// depend on when a page is read are added by `embed.result`.
    fn take_page(&mut self) -> (Vec<u8>, Vec<String>) {
        let envelope = ResponseEnvelope {
            fingerprint: self.model.fingerprint.clone(),
            table_epoch: FROZEN_TABLE_EPOCH,
            dims: self.dims,
            provenance: ResponseProvenance {
                engine: self.model.engine_identity.clone(),
                owned_decode: Default::default(),
            },
            module_generation: self.state.module_generation,
            equivalent_to: Vec::new(),
            payload: json!({}),
        };
        let mut page = serde_json::to_string(&envelope).expect("embed job page serializes");
        // The rows go into the same object, before its closing brace.
        page.pop();
        page.push_str(&format!(
            ",\"vectors\":[{}],\"real_token_counts\":[{}],\"truncation_disclosures\":[{}]}}",
            std::mem::take(&mut self.vectors),
            std::mem::take(&mut self.token_counts),
            std::mem::take(&mut self.disclosures),
        ));
        (page.into_bytes(), std::mem::take(&mut self.item_ids))
    }

    fn commit(&mut self) -> Result<(), WireOperationError> {
        let (page, item_ids) = self.take_page();
        self.state
            .store
            .commit_job_page(self.job_id, self.page_no, &page, &item_ids, now_ms())
            .map_err(|error| job_store_error("store a result page", error))?;
        self.page_no += 1;
        Ok(())
    }

    /// Stores what is left and marks the job done.
    fn finish(mut self) -> Result<(), WireOperationError> {
        let store = &self.state.store;
        let summary = |page_count: u32| {
            json!({
                "job_id": self.job_id,
                "state": JOB_STATE_DONE,
                "page_count": page_count,
                "module_generation": self.state.module_generation,
            })
        };
        // An earlier job for the same content can have done every item.
        if self.item_ids.is_empty() {
            return match store.finish_job(self.job_id, &summary(self.page_no), now_ms()) {
                Ok(true) => Ok(()),
                Ok(false) => Err(embed_job::ended_error()),
                Err(error) => Err(job_store_error("finish the job", error)),
            };
        }
        let summary = summary(self.page_no + 1);
        let (page, item_ids) = self.take_page();
        store
            .commit_last_job_page(
                self.job_id,
                self.page_no,
                &page,
                &item_ids,
                &summary,
                now_ms(),
            )
            .map_err(|error| job_store_error("store the last result page", error))
    }
}

pub(crate) fn fail_job_with_wire_error(
    state: &ModuleState,
    job_id: &str,
    transient: bool,
    error: WireOperationError,
) {
    log_stored_embed_failure(state, job_id, &error.code);
    embed_job::record_failure(
        state,
        job_id,
        transient,
        serde_json::to_value(error).expect("wire error serializes"),
    );
    state.runtime.admission_telemetry.record_job_failed();
}

fn log_stored_embed_failure(state: &ModuleState, job_id: &str, code: &str) {
    let record = state.store.get_job(job_id).ok().flatten();
    // Emit a closing perf event only for embedding jobs, including failures
    // before an execution attempt claims the durable job record.
    if record.as_ref().is_some_and(|r| r.kind != "embed.batch") {
        return;
    }
    let model_id = record
        .as_ref()
        .and_then(|r| r.params_json.as_ref())
        .and_then(|p| p["model"].as_str())
        .unwrap_or("unknown");
    let lane = model_slot_snapshot(&state.runtime, model_id)
        .map(|s| execution_lane_for_engine(&s.spec.engine))
        .unwrap_or("unknown");
    let wall_ms = record
        .as_ref()
        .map(|r| now_ms().saturating_sub(r.created_ms))
        .unwrap_or(0);
    log_job_failed(model_id, job_id, lane, code, wall_ms);
}

fn job_status_payload(state: &ModuleState, record: &JobRecord) -> Value {
    let mut payload = json!({
        "module_generation": state.module_generation,
        "job_id": record.job_id,
        "state": record.state,
        "request_key": record.request_key,
        "pages_available": record.page_count,
    });
    if let Value::Object(map) = &mut payload {
        if record.state == JOB_STATE_DONE {
            map.insert("page_count".to_string(), Value::from(record.page_count));
        }
        if record.state == JOB_STATE_FAILED_TRANSIENT || record.state == JOB_STATE_FAILED_PERMANENT
        {
            map.insert(
                "error".to_string(),
                record.error_json.clone().unwrap_or_else(|| {
                    serde_json::to_value(WireOperationError::from_stable(
                        StableError::engine_crashed(Some(100)),
                        "durable job failed without a stored typed error",
                    ))
                    .expect("fallback error serializes")
                }),
            );
        }
    }
    payload
}

/// Keeps the results of a finished job, whose caller has read them to the end and
/// released them, only for as long as a lost reply may need them.
fn release_result(state: &ModuleState, record: &JobRecord) {
    let until = now_ms().saturating_add(RELEASED_RESULT_KEPT_MS);
    if let Err(error) = state.store.keep_job_until(&record.job_id, until) {
        // The results then stay as long as those of any other job.
        tracing::warn!(target: "jobs", job_id = %record.job_id, %error,
            "could not shorten the time for which a released result is kept");
    }
}

pub(crate) async fn embed_result(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let params: EmbedResultParams = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid embed.result params: {error}"),
            )
        }
    };
    let record = match state.store.get_job(&params.job_id) {
        Ok(Some(record)) => record,
        Ok(None) => return channel_error("invalid_request", "unknown or expired job_id"),
        Err(error) => return channel_error("store_failure", error.to_string()),
    };

    let requested_page = params.page.unwrap_or(0);
    if requested_page < record.page_count {
        let bytes = match state.store.get_job_page(&record.job_id, requested_page) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return channel_error("store_failure", "job result page is missing"),
            Err(error) => return channel_error("store_failure", error.to_string()),
        };
        let mut value: Value = match serde_json::from_slice(&bytes) {
            Ok(value) => value,
            Err(error) => return channel_error("store_failure", error.to_string()),
        };
        if params.release
            && record.state == JOB_STATE_DONE
            && requested_page + 1 == record.page_count
        {
            release_result(&state, &record);
        }
        if let Value::Object(map) = &mut value {
            map.insert("job_id".to_string(), Value::String(record.job_id.clone()));
            map.insert(
                "module_generation".to_string(),
                Value::from(state.module_generation),
            );
            map.insert(
                "job_module_generation".to_string(),
                Value::from(record.module_generation),
            );
            map.insert("state".to_string(), Value::String(record.state.clone()));
            map.insert("page".to_string(), Value::from(requested_page));
            map.insert("page_count".to_string(), Value::from(record.page_count));
            map.insert(
                "pages_available".to_string(),
                Value::from(record.page_count),
            );
        }
        return result_outcome(value);
    }

    match record.state.as_str() {
        JOB_STATE_QUEUED
        | JOB_STATE_RUNNING
        | JOB_STATE_FAILED_TRANSIENT
        | JOB_STATE_FAILED_PERMANENT => result_outcome(job_status_payload(&state, &record)),
        // A reader that took the last page while the job was still running asks
        // for this one next, and has to learn that there is nothing more.
        JOB_STATE_DONE if requested_page == record.page_count => {
            if params.release {
                release_result(&state, &record);
            }
            result_outcome(job_status_payload(&state, &record))
        }
        JOB_STATE_DONE => channel_error(
            "invalid_request",
            format!(
                "embed.result page {requested_page} is outside available page_count {}",
                record.page_count
            ),
        ),
        other => channel_error(
            "store_failure",
            format!("job {} has unknown state {other}", record.job_id),
        ),
    }
}

/// Runs an admitted catalog embed job: readies its lane within the job's
/// execution budget, executes it, and always finalizes the job record, whatever
/// the outcome.
pub(crate) async fn run_catalog_embed_job(
    state: Arc<ModuleState>,
    record: JobRecord,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    batch: CatalogEmbedBatch,
    digest: String,
) {
    // Before anything that can take time, so that no step gets time that an
    // earlier one has used up.
    let deadline = embed_job::execution_deadline(&record);
    let job = record.job_id;
    let prepared = async {
        let _pause_guard = lane_pause::admit(&state.runtime, &backend.lane_id(&entry.id))?;
        let fingerprint = backend.fingerprint.clone();
        let loading = tokio::spawn(ensure_catalog_lane_ready(
            state.clone(),
            entry,
            backend,
            Some(deadline),
        ));
        let model = tokio::time::timeout_at(deadline, loading)
            .await
            .map_err(|_| {
                WireOperationError::from_stable(
                    StableError::deadline_exceeded(),
                    "catalog batch execution deadline expired",
                )
            })?
            .map_err(|e| {
                WireOperationError::from_stable(
                    StableError::engine_crashed(Some(250)),
                    e.to_string(),
                )
            })??;
        // The lane was chosen to satisfy the caller's fingerprint constraints,
        // and the digest names the lane's own.
        check_fingerprint_constraints(
            &model,
            None,
            Some(&fingerprint),
            batch.constraints.required_epoch,
        )?;
        let mut tokenized =
            prepare_embed_batch(model.clone(), batch.items.clone(), batch.sequences).await?;
        compose_catalog_embed(&model, &mut tokenized)?;
        apply_owned_tokenizer_policy(&model, &mut tokenized);
        Ok::<_, WireOperationError>(EmbedBatchJobWork {
            model,
            request_digest: digest,
            ids: item_ids(batch.items),
            tokenized,
        })
    }
    .await;
    match prepared {
        Ok(work) => execute_embed_batch_job(state, job, deadline, work).await,
        Err(e) => fail_job_with_wire_error(&state, &job, e.class == ErrorClass::Transient, e),
    }
}

pub(crate) async fn submit_catalog_embed_job(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    request_key: Option<String>,
    batch: CatalogEmbedBatch,
) -> HandlerOutcome {
    let key = match job_request_key(request_key) {
        Ok(key) => key,
        Err(refusal) => return refusal,
    };
    // Admission waits for a lock and writes the store. The job is started in the
    // same task: a caller that goes away in between must not leave a recorded
    // job that never runs.
    tokio::task::spawn_blocking(move || {
        start_catalog_embed_job(state, entry, backend, &key, batch)
            .unwrap_or_else(|refusal| refusal)
    })
    .await
    .unwrap_or_else(|error| channel_error("store_failure", format!("admitting the job: {error}")))
}

fn start_catalog_embed_job(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    key: &str,
    batch: CatalogEmbedBatch,
) -> Result<HandlerOutcome, HandlerOutcome> {
    let digest = compute_request_digest(
        "embed.batch",
        &backend.lane_id(&entry.id),
        &backend.fingerprint,
        &batch.constraints,
        &batch.items,
    );
    let (record, hold) =
        admit_catalog_embed_job(&state, &entry, &backend, key, &digest, &batch.items)?;
    let response = job_status_payload(&state, &record);
    if let Some(hold) = hold {
        tokio::spawn(async move {
            let _hold = hold;
            run_catalog_embed_job(state, record, entry, backend, batch, digest).await;
        });
    }
    Ok(result_outcome(response))
}

/// Checks the install and admits the job, both under `catalog_disk`, so a
/// removal either precedes the check or finds the job. Blocks on that lock.
fn admit_catalog_embed_job(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    key: &str,
    digest: &str,
    items: &[EmbedBatchItem],
) -> Result<(JobRecord, Option<embed_job::JobHold>), HandlerOutcome> {
    let lane = backend.lane_id(&entry.id);
    let _disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    if let Err(e) = select_catalog_lane(
        state,
        Some(&lane),
        ModelTask::Embed,
        Some(&backend.fingerprint),
        None,
    ) {
        return Err(result_outcome(error_payload(state, e)));
    }
    admit_embed_job(state, &lane, key, digest, items)
}
