use super::*;

pub(crate) const DEFAULT_ENGINE_BATCH_TOKEN_BUDGET: u64 = 3_072;
pub(crate) const MAX_ENGINE_BATCH_ITEMS: usize = 8;

pub(crate) struct EmbedBatchJobWork {
    pub(crate) model: Arc<EmbeddingModel>,
    pub(crate) request_digest: String,
    pub(crate) ids: Vec<String>,
    pub(crate) tokenized: TokenizedBatch,
    pub(crate) request_bytes: u64,
    pub(crate) total_tokens: u64,
}

pub(crate) struct PreparedJobPage {
    pub(crate) page_no: u32,
    pub(crate) bytes: Vec<u8>,
    /// The items this page holds; a retry skips them.
    pub(crate) item_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct EmbedResultParams {
    job_id: String,
    #[serde(default)]
    page: Option<u32>,
}

fn update_digest_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn update_digest_json(hasher: &mut Sha256, value: &Value) {
    match value {
        Value::Null => hasher.update([0]),
        Value::Bool(value) => hasher.update([1, u8::from(*value)]),
        Value::Number(value) => {
            hasher.update([2]);
            update_digest_bytes(hasher, value.to_string().as_bytes());
        }
        Value::String(value) => {
            hasher.update([3]);
            update_digest_bytes(hasher, value.as_bytes());
        }
        Value::Array(values) => {
            hasher.update([4]);
            hasher.update((values.len() as u64).to_be_bytes());
            for value in values {
                update_digest_json(hasher, value);
            }
        }
        Value::Object(values) => {
            hasher.update([5]);
            hasher.update((values.len() as u64).to_be_bytes());
            let mut keys = values.keys().collect::<Vec<_>>();
            keys.sort_unstable();
            for key in keys {
                update_digest_bytes(hasher, key.as_bytes());
                update_digest_json(hasher, &values[key]);
            }
        }
    }
}

pub(crate) fn compute_request_digest(
    op: &str,
    synapse_model_id: &str,
    constraints: &Value,
    items: &[(String, String)],
) -> String {
    let mut hasher = Sha256::new();
    update_digest_bytes(&mut hasher, b"synapse-request-digest-v1");
    update_digest_bytes(&mut hasher, op.as_bytes());
    update_digest_bytes(&mut hasher, synapse_model_id.as_bytes());
    // Keep these two bytes zero so existing durable request digests remain stable.
    hasher.update([0, 0]);
    update_digest_json(&mut hasher, constraints);
    hasher.update((items.len() as u64).to_be_bytes());
    for (item_id, content_hash) in items {
        update_digest_bytes(&mut hasher, item_id.as_bytes());
        update_digest_bytes(&mut hasher, content_hash.as_bytes());
    }
    hex::encode(hasher.finalize())
}

pub(crate) async fn submit_embed_batch_job(
    state: Arc<ModuleState>,
    request_key: Option<String>,
    work: EmbedBatchJobWork,
) -> HandlerOutcome {
    let Some(request_key) = request_key.filter(|key| !key.trim().is_empty()) else {
        return channel_error(
            "invalid_request",
            "job-shaped embed.batch requires a non-empty request_key",
        );
    };
    let now = now_ms();
    let admission = match state.store.admit_job(&request_key, &work.request_digest, "embed.batch", state.module_generation, &json!({
        "model": work.model.model_id.clone(),
        "items": work.ids.len(),
        "request_bytes": work.request_bytes,
        "total_tokens": work.total_tokens,
    }), now, state.runtime.jobs.execution_ttl_ms, state.runtime.jobs.result_retention_ttl_ms) {
        Ok(admission) => admission,
        Err(SynapseStoreError::IdempotencyConflict { .. }) => {
            return result_outcome(error_payload(
                &state,
                WireOperationError::from_stable(
                    StableError::idempotency_conflict(),
                    format!("request_key '{request_key}' was already used for different request content"),
                ),
            ))
        }
        Err(error) => return channel_error("store_failure", error.to_string()),
    };

    let record = admission.record().clone();
    let job_minted = matches!(admission, JobAdmission::Admitted(_));
    if let Err(error) =
        embed_job::refuse_foreign_retained_pages(&state, &admission, &work.model.fingerprint.0)
    {
        return result_outcome(error_payload(&state, error));
    }
    if job_minted {
        state.runtime.admission_telemetry.record_job_minted();
        log_job_admitted(&work.model.model_id, &record.job_id);
        let task_state = Arc::clone(&state);
        let task_job_id = record.job_id.clone();
        tokio::spawn(async move {
            execute_embed_batch_job(task_state, task_job_id, work).await;
        });
    }

    result_outcome(job_status_payload(&state, &record))
}

async fn execute_embed_batch_job(
    state: Arc<ModuleState>,
    job_id: String,
    mut work: EmbedBatchJobWork,
) {
    // Jobs sharing a digest share its pages; the claim below then counts the
    // pages an earlier writer committed.
    let _writer = state
        .runtime
        .embed_digest_writers
        .acquire(&work.request_digest)
        .await;
    let record = match state
        .store
        .claim_job_attempt(&job_id, state.module_generation, now_ms())
    {
        Ok(JobAttemptClaim::Claimed(record)) => record,
        Ok(JobAttemptClaim::Attached { .. } | JobAttemptClaim::NotClaimable(_)) => return,
        Err(error) => {
            fail_job_with_wire_error(
                &state,
                &job_id,
                true,
                WireOperationError::from_stable(
                    StableError::engine_crashed(Some(100)),
                    format!("start the stored job: {error}"),
                ),
            );
            return;
        }
    };
    if let Err(error) =
        embed_job::check_retained_fingerprint(&state.store, &record, &work.model.fingerprint.0)
    {
        let transient = error.class == ErrorClass::Transient;
        fail_job_with_wire_error(&state, &job_id, transient, error);
        return;
    }

    let _pause_guard = match lane_pause::admit(&state.runtime, &work.model.model_id) {
        Ok(guard) => guard,
        Err(error) => {
            fail_job_with_wire_error(&state, &job_id, true, error);
            return;
        }
    };

    let started = Instant::now();
    let requested_tokens = work.total_tokens;
    let deadline = embed_job::execution_deadline(&record);
    let committed_ids = match state.store.committed_item_ids(&record.request_digest) {
        Ok(ids) => ids,
        Err(error) => {
            fail_job_with_wire_error(
                &state,
                &job_id,
                true,
                WireOperationError::from_stable(
                    StableError::engine_crashed(Some(100)),
                    format!("read committed checkpoint ids: {error}"),
                ),
            );
            return;
        }
    };
    let pending_indices = work
        .ids
        .iter()
        .enumerate()
        .filter_map(|(index, id)| (!committed_ids.contains(id)).then_some(index))
        .collect::<Vec<_>>();
    work.ids = pending_indices
        .iter()
        .map(|index| work.ids[*index].clone())
        .collect();
    work.tokenized.batch.items = pending_indices
        .iter()
        .map(|index| work.tokenized.batch.items[*index].clone())
        .collect();
    work.tokenized.disclosures = pending_indices
        .iter()
        .map(|index| work.tokenized.disclosures[*index].clone())
        .collect();
    work.tokenized.real_token_counts = pending_indices
        .iter()
        .map(|index| work.tokenized.real_token_counts[*index])
        .collect();
    work.tokenized.embedded_texts = pending_indices
        .iter()
        .map(|index| work.tokenized.embedded_texts[*index].clone())
        .collect();
    work.tokenized.submitted_sha256s = pending_indices
        .iter()
        .map(|index| work.tokenized.submitted_sha256s[*index].clone())
        .collect();
    work.total_tokens = work
        .tokenized
        .real_token_counts
        .iter()
        .map(|tokens| u64::from(*tokens))
        .sum();

    if work.ids.is_empty() {
        let summary = json!({
            "job_id": job_id,
            "state": JOB_STATE_DONE,
            "page_count": record.page_count,
            "module_generation": state.module_generation,
        });
        match state.store.finish_job(&job_id, &summary, now_ms()) {
            Ok(true) => {
                state.runtime.admission_telemetry.record_job_completed();
                log_job_done(
                    &work.model.model_id,
                    &job_id,
                    execution_lane(&work.model),
                    requested_tokens,
                    started,
                );
            }
            Ok(false) => fail_job_with_wire_error(&state, &job_id, true, embed_job::ended_error()),
            Err(error) => fail_job_with_wire_error(
                &state,
                &job_id,
                true,
                WireOperationError::from_stable(
                    StableError::engine_crashed(Some(100)),
                    format!("finish resumed checkpoint-only job: {error}"),
                ),
            ),
        }
        return;
    }

    let vectors = match execute_embedding_quanta(
        &state.runtime,
        &work.model,
        work.tokenized.batch.clone(),
        work.total_tokens,
        work.request_bytes,
        deadline,
        Some(&job_id),
    )
    .await
    {
        Ok(vectors) => vectors,
        Err(error) => {
            fail_job_with_wire_error(&state, &job_id, true, error);
            return;
        }
    };
    if vectors.len() != work.ids.len() {
        fail_job_with_wire_error(
            &state,
            &job_id,
            true,
            WireOperationError::from_stable(
                StableError::engine_crashed(None),
                format!(
                    "engine returned {} vectors for {} requested job items",
                    vectors.len(),
                    work.ids.len()
                ),
            ),
        );
        return;
    }

    let (summary, pages) = match embed_result_pages(
        &state,
        &work.model,
        work.ids,
        vectors,
        work.tokenized,
        &job_id,
        record.page_count,
    ) {
        Ok(pages) => pages,
        Err(error) => {
            fail_job_with_wire_error(&state, &job_id, false, error);
            return;
        }
    };
    for page in pages {
        if let Err(error) = state.store.commit_job_page(
            &job_id,
            page.page_no,
            &page.bytes,
            &page.item_ids,
            now_ms(),
        ) {
            fail_job_with_wire_error(
                &state,
                &job_id,
                true,
                WireOperationError::from_stable(
                    StableError::engine_crashed(Some(100)),
                    format!("atomically commit job page: {error}"),
                ),
            );
            return;
        }
    }
    match state.store.finish_job(&job_id, &summary, now_ms()) {
        Ok(true) => {
            state.runtime.admission_telemetry.record_job_completed();
            log_job_done(
                &work.model.model_id,
                &job_id,
                execution_lane(&work.model),
                requested_tokens,
                started,
            );
        }
        // The job ended first, normally at its execution TTL; that outcome stands.
        Ok(false) => fail_job_with_wire_error(&state, &job_id, true, embed_job::ended_error()),
        Err(error) => fail_job_with_wire_error(
            &state,
            &job_id,
            true,
            WireOperationError::from_stable(
                StableError::engine_crashed(Some(100)),
                format!("finish completed job pages: {error}"),
            ),
        ),
    }
}

pub(crate) async fn execute_embedding_quanta(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    batch: TokenBatch,
    _total_tokens: u64,
    request_bytes: u64,
    deadline: Option<tokio::time::Instant>,
    job_id: Option<&str>,
) -> Result<Vectors, WireOperationError> {
    let profile = embedding_profile_enabled();
    let started = Instant::now();
    let item_count = batch.items.len();
    let scheduler_quantum_tokens = runtime.jobs.bulk_quantum_tokens.max(1);
    let engine_batch_tokens = scheduler_quantum_tokens.clamp(1, DEFAULT_ENGINE_BATCH_TOKEN_BUDGET);
    let engine_batches = plan_embedding_engine_batches(&batch, engine_batch_tokens);
    let mut scheduler = LaneScheduler::new(SchedulerConfig {
        byte_budget: request_bytes.max(1),
        bulk_quantum_tokens: scheduler_quantum_tokens,
        max_concurrent_workers: 1,
        default_execution_ms: runtime.inline.estimated_execution_ms,
        ..SchedulerConfig::default()
    });
    // One scheduler dispatch represents one bounded engine batch. Accounting is
    // deliberately independent of item lengths so length sorting can improve
    // padding without causing the scheduler to finish before all items run.
    let scheduled_tokens =
        scheduler_quantum_tokens.saturating_mul(engine_batches.len().max(1) as u64);
    scheduler
        .admit(
            &SystemClock,
            WorkRequest {
                queue_class: QueueClass::Bulk,
                deadline_ms: None,
                max_queue_ms: runtime.inline.max_queue_ms,
                request_bytes,
                token_cost: scheduled_tokens,
                estimated_execution_ms: runtime.inline.estimated_execution_ms,
                payload: (),
            },
        )
        .map_err(|rejection| WireOperationError::from_stable(rejection.error, rejection.reason))?;

    let mut all_vectors = vec![Vec::new(); batch.items.len()];
    let mut batch_cursor = 0_usize;
    let mut dispatch_count = 0_usize;
    let mut scheduler_wait_ms = 0.0_f64;
    while batch_cursor < engine_batches.len() {
        // Expired work starts no further quanta; an engine call already
        // dispatched drains under its own guards.
        if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
            return Err(WireOperationError::from_stable(
                StableError::deadline_exceeded(),
                "execution deadline passed between embedding quanta",
            ));
        }
        let wait_started = Instant::now();
        let Some(dispatch) = scheduler.next_dispatch(&SystemClock) else {
            scheduler_wait_ms += wait_started.elapsed().as_secs_f64() * 1_000.0;
            tokio::task::yield_now().await;
            continue;
        };
        scheduler_wait_ms += wait_started.elapsed().as_secs_f64() * 1_000.0;
        ane_lane_timing(
            "bulk_scheduler_dispatch",
            &model.model_id,
            job_id,
            wait_started,
        );
        dispatch_count += 1;
        let indices = &engine_batches[batch_cursor];
        batch_cursor += 1;
        let quantum_tokens = indices
            .iter()
            .map(|&index| batch.items[index].len().max(1) as u64)
            .sum::<u64>();
        let quantum_items = indices
            .iter()
            .map(|&index| batch.items[index].clone())
            .collect::<Vec<_>>();
        let call_started = Instant::now();
        let quantum_item_count = quantum_items.len();
        let mut vectors = execute_embedding(
            runtime,
            model,
            TokenBatch {
                items: quantum_items,
            },
            deadline,
            job_id,
        )
        .await?;
        ane_lane_timing("bulk_engine_call", &model.model_id, job_id, call_started);
        if profile {
            tracing::debug!(
                target: "perf",
                dispatch = dispatch_count,
                items = quantum_item_count,
                tokens = quantum_tokens,
                scheduler_quantum = dispatch.quantum_tokens,
                engine_ms = format_args!("{:.3}", call_started.elapsed().as_secs_f64() * 1_000.0),
                "quanta"
            );
        }
        for (&index, vector) in indices.iter().zip(vectors.drain(..)) {
            all_vectors[index] = vector;
        }
        scheduler.complete_dispatch(&dispatch);
        // Give the async runtime a boundary between bounded engine calls. The
        // scheduler remains the source of class ordering and quantum fairness.
        tokio::task::yield_now().await;
    }
    ane_lane_timing("bulk_execution_total", &model.model_id, job_id, started);
    if profile {
        tracing::debug!(
            target: "perf",
            total_items = item_count,
            dispatches = dispatch_count,
            scheduler_wait_ms = format_args!("{scheduler_wait_ms:.3}"),
            total_ms = format_args!("{:.3}", started.elapsed().as_secs_f64() * 1_000.0),
            "quanta"
        );
    }
    Ok(all_vectors)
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn embed_result_pages(
    state: &ModuleState,
    model: &EmbeddingModel,
    ids: Vec<String>,
    vectors: Vectors,
    tokenized: TokenizedBatch,
    job_id: &str,
    first_page_no: u32,
) -> Result<(Value, Vec<PreparedJobPage>), WireOperationError> {
    let dims = vectors.first().map(Vec::len).unwrap_or(0) as u32;
    let equivalent_to = Vec::new();
    let response_vectors = ids
        .into_iter()
        .zip(vectors)
        .zip(&tokenized.embedded_texts)
        .zip(&tokenized.submitted_sha256s)
        .map(|(((id, vector), text), submitted_sha256)| EmbedVector {
            id,
            vector,
            content_sha256: sha256_text(text),
            submitted_sha256: submitted_sha256.clone(),
        })
        .collect::<Vec<_>>();
    let page_ranges = page_ranges(
        &response_vectors,
        &tokenized.real_token_counts,
        state.runtime.jobs.result_page_bytes.max(1),
    );
    let page_count = first_page_no.saturating_add(page_ranges.len() as u32);
    let mut pages = Vec::with_capacity(page_ranges.len());
    for (page_offset, (start, end)) in page_ranges.iter().copied().enumerate() {
        let page_no = first_page_no.saturating_add(page_offset as u32);
        let payload = EmbedResponsePayload {
            vectors: response_vectors[start..end].to_vec(),
            real_token_counts: tokenized.real_token_counts[start..end].to_vec(),
            truncation_disclosures: tokenized.disclosures[start..end].to_vec(),
        };
        let item_ids = payload.vectors.iter().map(|v| v.id.clone()).collect();
        let envelope = ResponseEnvelope {
            fingerprint: model.fingerprint.clone(),
            table_epoch: FROZEN_TABLE_EPOCH,
            dims,
            provenance: ResponseProvenance {
                engine: model.engine_identity.clone(),
                owned_decode: Default::default(),
            },
            module_generation: state.module_generation,
            equivalent_to: equivalent_to.clone(),
            payload,
        };
        let mut value = serde_json::to_value(envelope).expect("embed job page serializes");
        if let Value::Object(map) = &mut value {
            map.insert("job_id".to_string(), Value::String(job_id.to_string()));
            map.insert(
                "state".to_string(),
                Value::String(JOB_STATE_RUNNING.to_string()),
            );
            map.insert("page".to_string(), Value::from(page_no));
            map.insert("page_count".to_string(), Value::from(page_count));
            map.insert(
                "pages_available".to_string(),
                Value::from(page_no.saturating_add(1)),
            );
            map.insert(
                "job_module_generation".to_string(),
                Value::from(state.module_generation),
            );
        }
        pages.push(PreparedJobPage {
            page_no,
            bytes: serde_json::to_vec(&value).map_err(|error| {
                WireOperationError::from_stable(
                    StableError::artifact_invalid(),
                    format!("serialize embed job page: {error}"),
                )
            })?,
            item_ids,
        });
    }
    Ok((
        json!({
            "job_id": job_id,
            "state": JOB_STATE_DONE,
            "page_count": page_count,
            "dims": dims,
            "module_generation": state.module_generation,
        }),
        pages,
    ))
}

fn page_ranges(
    vectors: &[EmbedVector],
    token_counts: &[u32],
    max_bytes: usize,
) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0_usize;
    while start < vectors.len() {
        let mut end = start;
        let mut bytes = 0_usize;
        while end < vectors.len() {
            let item_bytes = vectors[end]
                .vector
                .len()
                .saturating_mul(std::mem::size_of::<f32>())
                .saturating_add(vectors[end].id.len())
                .saturating_add(
                    usize::try_from(token_counts.get(end).copied().unwrap_or(0)).unwrap_or(0),
                )
                .saturating_add(256);
            if end > start && bytes.saturating_add(item_bytes) > max_bytes {
                break;
            }
            bytes = bytes.saturating_add(item_bytes);
            end += 1;
        }
        ranges.push((start, end.max(start + 1).min(vectors.len())));
        start = ranges.last().map(|(_, end)| *end).unwrap_or(vectors.len());
    }
    ranges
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
    if let Err(error) = state.store.purge_expired_jobs(now_ms()) {
        return channel_error("store_failure", error.to_string());
    }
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
            map.insert("page_count".to_string(), Value::from(record.page_count));
            map.insert(
                "pages_available".to_string(),
                Value::from(record.page_count),
            );
        }
        return result_outcome(value);
    }

    match record.state.as_str() {
        JOB_STATE_QUEUED | JOB_STATE_RUNNING => result_outcome(job_status_payload(&state, &record)),
        JOB_STATE_FAILED_TRANSIENT | JOB_STATE_FAILED_PERMANENT => {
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
/// execution budget, executes it, and always finalizes the job record and its
/// `catalog_jobs` registration, whatever the outcome.
pub(crate) async fn run_catalog_embed_job(
    state: Arc<ModuleState>,
    record: store::JobRecord,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    params: Value,
    digest: String,
) {
    let job = record.job_id.clone();
    let prepared = async {
        let _pause_guard = lane_pause::admit(&state.runtime, &backend.lane_id(&entry.id))?;
        let budget = record
            .execution_expires_ms
            .unwrap_or(now_ms())
            .saturating_sub(now_ms());
        if budget == 0 {
            return Err(WireOperationError::from_stable(
                StableError::deadline_exceeded(),
                "catalog batch execution deadline expired",
            ));
        }
        let parsed: EmbedBatchParams =
            serde_json::from_value(params).map_err(|e| artifact_invalid_error(e.to_string()))?;
        let items =
            Arc::new(batch_items(parsed.items, parsed.texts).map_err(artifact_invalid_error)?);
        let lane = backend.lane_id(&entry.id);
        let sequences = preflight_catalog(
            &state,
            Some(&lane),
            parsed.required_fingerprint.as_deref(),
            parsed.target_fingerprint.as_deref(),
            items.clone(),
            |items| (None, items.iter().map(|item| item.text.as_str()).collect()),
        )
        .await?;
        debug_assert!(sequences.is_some(), "catalog job lane");
        let task_state = state.clone();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(budget);
        let loading = tokio::spawn(async move {
            ensure_catalog_lane_ready(task_state, entry, backend, Some(deadline)).await
        });
        let model = tokio::time::timeout(Duration::from_millis(budget), loading)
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
        let request_bytes = request_bytes_for_texts(items.iter().map(|item| item.text.as_str()));
        let mut tokenized = prepare_embed_batch(model.clone(), items.clone(), sequences).await?;
        compose_catalog_embed(&model, &mut tokenized)?;
        apply_owned_tokenizer_policy(&model, &mut tokenized);
        let total_tokens = tokenized
            .real_token_counts
            .iter()
            .map(|n| u64::from(*n))
            .sum();
        check_fingerprint_constraints(
            &model,
            parsed.target_fingerprint.as_deref(),
            parsed.required_fingerprint.as_deref(),
            parsed.required_epoch,
        )?;
        Ok::<_, WireOperationError>(EmbedBatchJobWork {
            model,
            request_digest: digest,
            ids: Arc::unwrap_or_clone(items)
                .into_iter()
                .map(|i| i.id)
                .collect(),
            tokenized,
            request_bytes,
            total_tokens,
        })
    }
    .await;
    match prepared {
        Ok(work) => execute_embed_batch_job(state.clone(), job.clone(), work).await,
        Err(e) => fail_job_with_wire_error(&state, &job, e.class == ErrorClass::Transient, e),
    }
    state
        .runtime
        .catalog_jobs
        .lock()
        .expect("catalog jobs")
        .remove(&job);
}

pub(crate) async fn submit_catalog_embed_job(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    params: Value,
) -> HandlerOutcome {
    let Some(key) = params["request_key"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
    else {
        return channel_error(
            "invalid_request",
            "job-shaped embed.batch requires a non-empty request_key",
        );
    };
    let key = key.to_owned();
    // Admission waits for a lock and writes the store. The job is started in the
    // same task: a caller that goes away in between must not leave a recorded
    // job that never runs.
    tokio::task::spawn_blocking(move || {
        start_catalog_embed_job(state, entry, backend, params, &key)
            .unwrap_or_else(|refusal| refusal)
    })
    .await
    .unwrap_or_else(|error| channel_error("store_failure", format!("admitting the job: {error}")))
}

fn start_catalog_embed_job(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    params: Value,
    key: &str,
) -> Result<HandlerOutcome, HandlerOutcome> {
    let digest = compute_request_digest("embed.batch", &backend.lane_id(&entry.id), &params, &[]);
    let texts = params["items"].as_array().map_or(&[][..], Vec::as_slice);
    // The store is part of every backup, so it gets counts and sizes only. The
    // job reads its texts from memory; a restart fails it, so nothing needs
    // them later.
    let stored_params = json!({
        "model": backend.lane_id(&entry.id),
        "items": texts.len(),
        "request_bytes": request_bytes_for_texts(
            texts.iter().filter_map(|item| item["text"].as_str()),
        ),
    });
    let admission =
        admit_catalog_embed_job(&state, &entry, &backend, key, &digest, &stored_params)?;
    let record = admission.record().clone();
    if let Err(error) =
        embed_job::refuse_foreign_retained_pages(&state, &admission, &backend.fingerprint)
    {
        state
            .runtime
            .catalog_jobs
            .lock()
            .expect("catalog jobs")
            .remove(&record.job_id);
        return Err(result_outcome(error_payload(&state, error)));
    }
    let response = job_status_payload(&state, &record);
    if matches!(admission, JobAdmission::Admitted(_)) {
        state.runtime.admission_telemetry.record_job_minted();
        tokio::spawn(run_catalog_embed_job(
            state, record, entry, backend, params, digest,
        ));
    }
    Ok(result_outcome(response))
}

/// Records the job and registers it as a holder of its model, both under
/// `catalog_disk`, so a removal either precedes the install check or finds the
/// job. Blocks on that lock.
fn admit_catalog_embed_job(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    key: &str,
    digest: &str,
    stored_params: &Value,
) -> Result<JobAdmission, HandlerOutcome> {
    let _disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    if let Err(e) = select_catalog_lane(
        state,
        Some(&backend.lane_id(&entry.id)),
        ModelTask::Embed,
        Some(&backend.fingerprint),
        None,
    ) {
        return Err(result_outcome(error_payload(state, e)));
    }
    let admission = state
        .store
        .admit_job(
            key,
            digest,
            "embed.batch",
            state.module_generation,
            stored_params,
            now_ms(),
            state.runtime.jobs.execution_ttl_ms,
            state.runtime.jobs.result_retention_ttl_ms,
        )
        .map_err(|e| match e {
            SynapseStoreError::IdempotencyConflict { .. } => result_outcome(error_payload(
                state,
                WireOperationError::from_stable(StableError::idempotency_conflict(), e.to_string()),
            )),
            _ => channel_error("store_failure", e.to_string()),
        })?;
    if matches!(admission, JobAdmission::Admitted(_)) {
        state
            .runtime
            .catalog_jobs
            .lock()
            .expect("catalog jobs")
            .insert(admission.record().job_id.clone(), entry.id.clone());
    }
    Ok(admission)
}
