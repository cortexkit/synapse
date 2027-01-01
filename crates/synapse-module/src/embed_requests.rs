use super::*;

#[derive(Clone, Debug, Serialize)]
pub(crate) struct EmbedVector {
    pub(crate) id: String,
    #[serde(serialize_with = "short_numbers")]
    pub(crate) vector: Vec<f32>,
    pub(crate) content_sha256: String,
    pub(crate) submitted_sha256: String,
}

/// Writes each number with only the digits that tell its f32 from all others.
/// JSON values hold f64, and an f32 widened to f64 has about twice as many
/// digits, which would double every reply and every stored page for nothing.
fn short_numbers<S: serde::Serializer>(vector: &[f32], serializer: S) -> Result<S::Ok, S::Error> {
    use std::fmt::Write;

    let mut digits = String::new();
    serializer.collect_seq(vector.iter().map(|&number| {
        digits.clear();
        write!(digits, "{number}").expect("writing to a string");
        digits.parse::<f64>().unwrap_or(f64::from(number))
    }))
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct EmbedResponsePayload {
    pub(crate) vectors: Vec<EmbedVector>,
    pub(crate) real_token_counts: Vec<u32>,
    pub(crate) truncation_disclosures: Vec<TruncationDisclosure>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct EmbedQueryParams {
    pub(crate) text: String,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    deadline_ms: Option<u64>,
    #[serde(default)]
    max_queue_ms: Option<u64>,
    #[serde(default)]
    target_fingerprint: Option<String>,
    #[serde(default)]
    required_fingerprint: Option<String>,
    #[serde(default)]
    required_epoch: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct EmbedBatchParams {
    #[serde(default)]
    pub(crate) items: Vec<EmbedBatchItemParam>,
    #[serde(default)]
    pub(crate) texts: Vec<String>,
    #[serde(default)]
    request_key: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    deadline_ms: Option<u64>,
    #[serde(default)]
    max_queue_ms: Option<u64>,
    #[serde(default)]
    pub(crate) target_fingerprint: Option<String>,
    #[serde(default)]
    pub(crate) required_fingerprint: Option<String>,
    #[serde(default)]
    pub(crate) required_epoch: Option<u64>,
    /// Nobody is waiting for the result, as for a first index.
    #[serde(default)]
    can_wait: bool,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum EmbedBatchItemParam {
    Object { id: String, text: String },
    Text(String),
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct EmbedBatchItem {
    pub(crate) id: String,
    pub(crate) text: String,
}

/// The model a request names. `models.list` and the other operations say
/// `model_id`, so an embedding request may say that, too: ignoring it would
/// answer with vectors of the default model instead.
fn named_model(model: Option<String>, model_id: Option<String>) -> Result<Option<String>, String> {
    match (model, model_id) {
        (Some(model), Some(model_id)) if model != model_id => Err(format!(
            "the request names two models: model is '{model}' and model_id is '{model_id}'; \
             send only one of them"
        )),
        (model, model_id) => Ok(model.or(model_id)),
    }
}

pub(crate) async fn embed_query(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let request_started = tokio::time::Instant::now();
    let mut params: EmbedQueryParams = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid embed.query params: {error}"),
            )
        }
    };
    params.model = match named_model(params.model.take(), params.model_id.take()) {
        Ok(model) => model,
        Err(message) => return channel_error("invalid_request", message),
    };
    let _pause_guard = match catalog_default::pin_request(
        &state,
        ModelTask::Embed,
        &mut params.model,
        params.required_fingerprint.as_deref(),
        params.target_fingerprint.as_deref(),
    ) {
        Ok(guard) => guard,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    let params = Arc::new(params);
    let catalog_sequences = match preflight_catalog(
        &state,
        params.model.as_deref(),
        params.required_fingerprint.as_deref(),
        params.target_fingerprint.as_deref(),
        params.clone(),
        |params| (None, vec![params.text.as_str()]),
    )
    .await
    {
        Ok(sequences) => sequences,
        Err(mut error) => {
            if let Some(details) = error.details.as_mut() {
                if error.code == "sequence_too_long" {
                    details["item_id"] = json!(params.id.as_deref().unwrap_or("query"));
                }
            }
            return result_outcome(error_payload(&state, error));
        }
    };
    let request_deadline = request_started
        + Duration::from_millis(
            params
                .deadline_ms
                .unwrap_or(state.runtime.inline.deadline_ms),
        );
    let model = match resolve_serving_model_until(
        Arc::clone(&state),
        params.model.as_deref(),
        ModelTask::Embed,
        params.required_fingerprint.as_deref(),
        params.target_fingerprint.as_deref(),
        request_deadline,
    )
    .await
    {
        Ok(model) => model,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    // Certification, admission and execution share the deadline used by resolution.
    let certify_deadline = Some(request_deadline);
    if let Err(error) = check_fingerprint_constraints(
        &model,
        params.target_fingerprint.as_deref(),
        params.required_fingerprint.as_deref(),
        params.required_epoch,
    ) {
        return result_outcome(error_payload(&state, error));
    }

    let request_bytes = request_bytes_for_texts([params.text.as_str()]);
    let job_id = state
        .runtime
        .activity_telemetry
        .next_inline_job_id(state.module_generation);
    let started = Instant::now();
    let admission = match state.runtime.admit_inline_until(
        &model.model_id,
        Some(&job_id),
        QueueClass::Interactive,
        request_bytes,
        request_deadline,
        params.max_queue_ms,
    ) {
        Ok(admission) => admission,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    let mut tokenized = match catalog_sequences
        .map(|sequences| catalog_embed_batch(&[params.text.as_str()], sequences.ids))
        .map(Ok)
        .unwrap_or_else(|| model.tokenizer.tokenize_batch([params.text.as_str()]))
    {
        Ok(tokenized) => tokenized,
        Err(error) => {
            return failed_admitted_outcome(
                &state,
                &model,
                &job_id,
                started,
                WireOperationError::from_stable(StableError::artifact_invalid(), error.to_string()),
            )
        }
    };
    ane_lane_timing(
        "query_admission_and_tokenize",
        &model.model_id,
        Some(&job_id),
        started,
    );
    if let Err(mut error) = compose_catalog_embed(&model, &mut tokenized) {
        if let Some(details) = error.details.as_mut() {
            details["item_id"] = json!(params.id.as_deref().unwrap_or("query"));
        }
        return failed_admitted_outcome(&state, &model, &job_id, started, error);
    }
    if let Err(error) =
        ensure_profile_request_certified(state.clone(), &model, certify_deadline).await
    {
        return failed_admitted_outcome(&state, &model, &job_id, started, error);
    }
    apply_owned_tokenizer_policy(&model, &mut tokenized);
    let ids = vec![params.id.clone().unwrap_or_else(|| "query".to_string())];
    let outcome = embed_tokenized(
        state,
        model,
        ids,
        tokenized,
        QueueClass::Interactive,
        InlineWorkBudget {
            deadline: Some(admission.deadline()),
            job_id,
            started,
        },
    )
    .await;
    synapse_engine_owned::gpu_wake::search_text_answered();
    outcome
}

pub(crate) fn sha256_text(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

pub(crate) async fn embed_batch(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let resolution_started = Instant::now();
    let request_started = tokio::time::Instant::now();
    let mut params: EmbedBatchParams = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid embed.batch params: {error}"),
            )
        }
    };
    params.model = match named_model(params.model.take(), params.model_id.take()) {
        Ok(model) => model,
        Err(message) => return channel_error("invalid_request", message),
    };
    let items = match batch_items(params.items, params.texts) {
        Ok(items) => items,
        Err(message) => return channel_error("invalid_request", message),
    };
    if items.is_empty() {
        return channel_error("invalid_request", "embed.batch requires at least one item");
    }
    let _pause_guard = match catalog_default::pin_request(
        &state,
        ModelTask::Embed,
        &mut params.model,
        params.required_fingerprint.as_deref(),
        params.target_fingerprint.as_deref(),
    ) {
        Ok(guard) => guard,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    if params.can_wait {
        if let Err(error) = battery::admit_background(&state.runtime, params.model.as_deref()) {
            return result_outcome(error_payload(&state, error));
        }
    }
    let items = Arc::new(items);
    let catalog_sequences = match preflight_catalog(
        &state,
        params.model.as_deref(),
        params.required_fingerprint.as_deref(),
        params.target_fingerprint.as_deref(),
        items.clone(),
        |items| (None, items.iter().map(|item| item.text.as_str()).collect()),
    )
    .await
    {
        Ok(sequences) => sequences,
        Err(mut error) => {
            if error.code == "sequence_too_long" {
                if let Some(details) = error.details.as_mut() {
                    if let Some(index) = details["item_id"]
                        .as_str()
                        .and_then(|id| id.parse::<usize>().ok())
                    {
                        details["item_id"] = json!(items[index].id);
                    }
                }
            }
            return result_outcome(error_payload(&state, error));
        }
    };
    let catalog_lane = params
        .model
        .as_deref()
        .and_then(|lane| resolved_catalog_lane(&state.runtime, lane));
    // The tokens are those the model gets, so a batch over either limit becomes a
    // job here, before its model is loaded.
    let composed_tokens = catalog_sequences.as_ref().map_or(0, |sequences| {
        sequences
            .ids
            .iter()
            .map(|ids| ids.len() as u64)
            .sum::<u64>()
    });
    let over_budget = items.len() > state.runtime.inline.max_items
        || composed_tokens > state.runtime.inline.max_tokens;
    if let Some((entry, backend)) = catalog_lane.filter(|_| over_budget) {
        let (entry, backend) = (entry.clone(), backend.clone());
        let batch = CatalogEmbedBatch {
            items,
            sequences: catalog_sequences,
            constraints: EmbedConstraints {
                target_fingerprint: params.target_fingerprint,
                required_fingerprint: params.required_fingerprint,
                required_epoch: params.required_epoch,
            },
        };
        return submit_catalog_embed_job(state, entry, backend, params.request_key, batch).await;
    }

    let request_deadline = request_started
        + Duration::from_millis(
            params
                .deadline_ms
                .unwrap_or(state.runtime.inline.deadline_ms),
        );
    let model = match resolve_serving_model_until(
        Arc::clone(&state),
        params.model.as_deref(),
        ModelTask::Embed,
        params.required_fingerprint.as_deref(),
        params.target_fingerprint.as_deref(),
        request_deadline,
    )
    .await
    {
        Ok(model) => model,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    // Certification, admission and execution share the deadline used by resolution.
    let certify_deadline = Some(request_deadline);
    if let Err(error) = check_fingerprint_constraints(
        &model,
        params.target_fingerprint.as_deref(),
        params.required_fingerprint.as_deref(),
        params.required_epoch,
    ) {
        return result_outcome(error_payload(&state, error));
    }

    let request_bytes = request_bytes_for_texts(items.iter().map(|item| item.text.as_str()));
    ane_lane_timing("batch_resolve", &model.model_id, None, resolution_started);
    let tokenize_started = Instant::now();
    let mut tokenized =
        match prepare_embed_batch(model.clone(), items.clone(), catalog_sequences).await {
            Ok(tokenized) => tokenized,
            Err(error) => return result_outcome(error_payload(&state, error)),
        };
    ane_lane_timing("batch_tokenize", &model.model_id, None, tokenize_started);
    let prepare_started = Instant::now();
    if let Err(mut error) = compose_catalog_embed(&model, &mut tokenized) {
        if let Some(details) = error.details.as_mut() {
            if let Some(index) = details["item_id"]
                .as_str()
                .and_then(|id| id.parse::<usize>().ok())
            {
                details["item_id"] = json!(items[index].id);
            }
        }
        return result_outcome(error_payload(&state, error));
    }
    if let Err(error) =
        ensure_profile_request_certified(state.clone(), &model, certify_deadline).await
    {
        return result_outcome(error_payload(&state, error));
    }
    apply_owned_tokenizer_policy(&model, &mut tokenized);
    let total_tokens = tokenized
        .real_token_counts
        .iter()
        .map(|tokens| u64::from(*tokens))
        .sum::<u64>();
    // Composition and tokenizer policy, after tokenization.
    ane_lane_timing("batch_prepare", &model.model_id, None, prepare_started);

    // Preloaded models only: their tokens aren't known before they are loaded.
    if items.len() > state.runtime.inline.max_items
        || total_tokens > state.runtime.inline.max_tokens
    {
        let constraints = EmbedConstraints {
            target_fingerprint: params.target_fingerprint,
            required_fingerprint: params.required_fingerprint,
            required_epoch: params.required_epoch,
        };
        return submit_embed_batch_job(
            state,
            params.request_key,
            model,
            items,
            tokenized,
            &constraints,
        );
    }
    let ids = item_ids(items);

    let job_id = state
        .runtime
        .activity_telemetry
        .next_inline_job_id(state.module_generation);
    let started = Instant::now();
    let admission = match state.runtime.admit_inline_until(
        &model.model_id,
        Some(&job_id),
        QueueClass::Bulk,
        request_bytes,
        request_deadline,
        params.max_queue_ms,
    ) {
        Ok(admission) => admission,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    ane_lane_timing("batch_admission", &model.model_id, Some(&job_id), started);
    embed_tokenized(
        state,
        model,
        ids,
        tokenized,
        QueueClass::Bulk,
        InlineWorkBudget {
            deadline: Some(admission.deadline()),
            job_id,
            started,
        },
    )
    .await
}

async fn embed_tokenized(
    state: Arc<ModuleState>,
    model: Arc<EmbeddingModel>,
    ids: Vec<String>,
    tokenized: TokenizedBatch,
    class: QueueClass,
    budget: InlineWorkBudget,
) -> HandlerOutcome {
    let InlineWorkBudget {
        deadline,
        job_id,
        started,
    } = budget;
    let total_tokens = tokenized
        .real_token_counts
        .iter()
        .map(|&tokens| u64::from(tokens))
        .sum::<u64>();
    let observation = state.runtime.certify_observation.then(|| {
        json!({
            "input_ids": tokenized.batch.items,
        })
    });
    let executed = match class {
        QueueClass::Bulk => {
            execute_embedding_quanta(
                &state.runtime,
                &model,
                tokenized.batch,
                deadline,
                Some(&job_id),
            )
            .await
        }
        QueueClass::Interactive => {
            execute_embedding(
                &state.runtime,
                &model,
                tokenized.batch,
                class,
                deadline,
                Some(&job_id),
            )
            .await
        }
    };
    let vectors = match executed {
        Ok(vectors) => vectors,
        Err(error) => return failed_admitted_outcome(&state, &model, &job_id, started, error),
    };
    if vectors.len() != ids.len() {
        return failed_admitted_outcome(
            &state,
            &model,
            &job_id,
            started,
            WireOperationError::from_stable(
                StableError::engine_crashed(None),
                format!(
                    "engine returned {} vectors for {} requested items",
                    vectors.len(),
                    ids.len()
                ),
            ),
        );
    }
    let reply_started = Instant::now();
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
    let payload = EmbedResponsePayload {
        vectors: response_vectors,
        real_token_counts: tokenized.real_token_counts,
        truncation_disclosures: tokenized.disclosures,
    };
    let envelope = ResponseEnvelope {
        fingerprint: model.fingerprint.clone(),
        table_epoch: FROZEN_TABLE_EPOCH,
        dims,
        provenance: ResponseProvenance {
            engine: model.engine_identity.clone(),
            owned_decode: Default::default(),
        },
        module_generation: state.module_generation,
        equivalent_to,
        payload,
    };
    log_job_done(
        &model.model_id,
        &job_id,
        execution_lane(&model),
        total_tokens,
        started,
    );
    let mut response = serde_json::to_value(envelope).expect("embed envelope should serialize");
    attach_certify_observation(&mut response, observation);
    // Building the reply value (row hashes, envelope, JSON value tree) and
    // encoding it to bytes are timed separately: the second is pure codec cost.
    ane_lane_timing("reply_build", &model.model_id, Some(&job_id), reply_started);
    let encode_started = Instant::now();
    let outcome = result_outcome(response);
    ane_lane_timing(
        "reply_encode",
        &model.model_id,
        Some(&job_id),
        encode_started,
    );
    outcome
}

pub(crate) fn apply_owned_tokenizer_policy(model: &EmbeddingModel, tokenized: &mut TokenizedBatch) {
    if model.engine_identity.build_flags.contains_key("profile") {
        return;
    }
    let Some(terminal) = model
        .owned_tokenizer_policy
        .and_then(|policy| policy.terminal_token_id)
    else {
        return;
    };
    for (index, ids) in tokenized.batch.items.iter_mut().enumerate() {
        let already_terminal = ids.last() == Some(&terminal);
        if already_terminal {
            ids.pop();
        }
        ids.truncate(model.tokenizer.max_tokens());
        ids.push(terminal);
        let effective = ids.len().min(u32::MAX as usize) as u32;
        tokenized.real_token_counts[index] = effective;
        tokenized.disclosures[index].effective_tokens = effective;
        if !already_terminal {
            tokenized.disclosures[index].submitted_tokens = tokenized.disclosures[index]
                .submitted_tokens
                .saturating_add(1);
        }
        tokenized.disclosures[index].truncated =
            tokenized.disclosures[index].submitted_tokens > effective;
    }
}

pub(crate) async fn execute_embedding_with_catalog_guard(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    batch: TokenBatch,
    class: QueueClass,
    deadline: Option<tokio::time::Instant>,
    job_id: Option<&str>,
    held_guard: Option<HeldLaneGate>,
) -> Result<Vectors, WireOperationError> {
    let profile = embedding_profile_enabled();
    let tokens = batch
        .items
        .iter()
        .map(|item| item.len().max(1) as u64)
        .sum::<u64>();
    let _activity = runtime.activity_telemetry.begin(&model.model_id);
    let lane_started = Instant::now();
    let catalog_lane = resolved_catalog_lane(runtime, &model.model_id).is_some();
    let (catalog_guard, lane_execution) =
        lane_execution_guards(runtime, model, catalog_lane, held_guard, class, deadline).await?;
    let fault_lane = catalog_lane.then(|| model.model_id.clone());
    ane_lane_timing("execution_lane_wait", &model.model_id, job_id, lane_started);
    let permit_started = Instant::now();
    let permit = upfront_execution_permit(runtime, model, class, deadline).await?;
    ane_lane_timing(
        "execution_permit_wait",
        &model.model_id,
        job_id,
        permit_started,
    );
    let result = match &model.backend {
        EmbedBackend::Cpu(engine) => {
            if let Some(id) = fault_lane.as_deref() {
                catalog_engine_fault(id, "serve").map_err(engine_error_to_wire)?;
            }
            engine
                .embed(batch, class, deadline, (catalog_guard, _activity))
                .await
        }
        #[cfg(feature = "test-support")]
        EmbedBackend::TestDeterministic(engine) => {
            let engine = Arc::clone(engine);
            let loaded = model.loaded_model.clone();
            let model_id = model.model_id.clone();
            let job_id = job_id.map(str::to_owned);
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let _catalog_guard = catalog_guard;
                let _lane_execution = lane_execution;
                // The test engine's own compute, so profiles can separate it
                // from the module's dispatch overhead around each engine call.
                let compute_started = Instant::now();
                let result = engine.embed_batch(&loaded, batch);
                ane_lane_timing(
                    "test_engine_compute",
                    &model_id,
                    job_id.as_deref(),
                    compute_started,
                );
                result
            })
            .await
            .map_err(|error| artifact_invalid_error(error.to_string()))?
            .map_err(engine_error_to_wire)
        }
        EmbedBackend::Owned(engine) => {
            let engine = Arc::clone(engine);
            let loaded_model = model.loaded_model.clone();
            let submitted_at = Instant::now();
            let handle = tokio::task::spawn_blocking(move || {
                let _activity = _activity;
                let entered_at = Instant::now();
                if profile {
                    tracing::debug!(
                        target: "perf",
                        backend = "owned",
                        wait_ms = format_args!("{:.3}", submitted_at.elapsed().as_secs_f64() * 1_000.0),
                        "spawn_entry"
                    );
                }
                let _permit = permit;
                let _catalog_guard = catalog_guard;
                let _lane_execution = lane_execution;
                if let Some(id) = fault_lane.as_deref() {
                    catalog_engine_fault(id, "serve")?;
                }
                let mutex_started = Instant::now();
                let engine = engine.lock().map_err(|_| EngineError {
                    stage: EngineErrorStage::Inference,
                    risk_class: synapse_core::EngineRiskClass::AbortSafe,
                    message: "owned-metal engine mutex was poisoned during inference".to_string(),
                    retry_after_ms: Some(100),
                    safe_to_retry_same_request: true,
                })?;
                if profile {
                    tracing::debug!(
                        target: "perf",
                        backend = "owned",
                        wait_ms = format_args!("{:.3}", mutex_started.elapsed().as_secs_f64() * 1_000.0),
                        "mutex_acquired"
                    );
                }
                // The task may start late in the blocking pool or wait on the
                // engine mutex; never begin GPU work for a caller already gone.
                worker_dispatch_deadline(deadline)?;
                let inference_started = Instant::now();
                let result = engine.embed_batch(&loaded_model, batch);
                if profile {
                    tracing::debug!(
                        target: "perf",
                        backend = "owned",
                        inference_ms = format_args!("{:.3}", inference_started.elapsed().as_secs_f64() * 1_000.0),
                        worker_ms = format_args!("{:.3}", entered_at.elapsed().as_secs_f64() * 1_000.0),
                        "engine_return"
                    );
                }
                result
            });
            // No catalog lane id: owned Metal errors keep the plain engine mapping.
            await_worker_completion(handle, deadline, None).await
        }
        #[cfg(unix)]
        EmbedBackend::DirectAne(engine) => {
            if let Some(id) = fault_lane.as_deref() {
                catalog_engine_fault(id, "serve").map_err(engine_error_to_wire)?;
            }
            let roundtrip_started = Instant::now();
            let _ = (permit, lane_execution);
            let result = if packed_lane_enabled(runtime, model) {
                engine
                    .serving
                    .infer_packed_permitted(
                        batch.items,
                        class,
                        deadline,
                        (catalog_guard, _activity),
                        Some(direct_ane_permit_source(runtime, class)),
                    )
                    .await
            } else {
                engine
                    .infer_permitted(
                        batch.items,
                        false,
                        class,
                        deadline,
                        (catalog_guard, _activity),
                        Some(direct_ane_permit_source(runtime, class)),
                    )
                    .await
            };
            ane_lane_timing(
                "direct_ane_roundtrip",
                &model.model_id,
                job_id,
                roundtrip_started,
            );
            result.map_err(|error| ane_lane_error_to_wire(error, &model.model_id))
        }
        EmbedBackend::Worker(engine) => {
            let engine = Arc::clone(engine);
            let loaded_model = model.loaded_model.clone();
            let submitted_at = Instant::now();
            let job_id = job_id.map(str::to_owned);
            let handle = tokio::task::spawn_blocking(move || {
                let _activity = _activity;
                let entered_at = Instant::now();
                if profile {
                    tracing::debug!(
                        target: "perf",
                        backend = "worker",
                        wait_ms = format_args!("{:.3}", submitted_at.elapsed().as_secs_f64() * 1_000.0),
                        "spawn_entry"
                    );
                }
                let _permit = permit;
                let _catalog_guard = catalog_guard;
                let _lane_execution = lane_execution;
                if let Some(id) = fault_lane.as_deref() {
                    catalog_engine_fault(id, "serve")?;
                }
                let mutex_started = Instant::now();
                let engine = engine.lock().map_err(|_| EngineError {
                    stage: EngineErrorStage::Inference,
                    risk_class: synapse_core::EngineRiskClass::AbortCapable,
                    message: "worker engine mutex was poisoned during inference".to_string(),
                    retry_after_ms: Some(100),
                    safe_to_retry_same_request: true,
                })?;
                if profile {
                    tracing::debug!(
                        target: "perf",
                        backend = "worker",
                        wait_ms = format_args!("{:.3}", mutex_started.elapsed().as_secs_f64() * 1_000.0),
                        "mutex_acquired"
                    );
                }
                worker_dispatch_deadline(deadline)?;
                let inference_started = Instant::now();
                let result = engine.embed_batch_with_job(&loaded_model, batch, job_id.as_deref());
                if profile {
                    tracing::debug!(
                        target: "perf",
                        backend = "worker",
                        inference_ms = format_args!("{:.3}", inference_started.elapsed().as_secs_f64() * 1_000.0),
                        worker_ms = format_args!("{:.3}", entered_at.elapsed().as_secs_f64() * 1_000.0),
                        "engine_return"
                    );
                }
                result
            });
            await_worker_completion(
                handle,
                deadline,
                catalog_lane.then_some(model.model_id.as_str()),
            )
            .await
        }
    };
    let vectors = result?;
    require_numbers(&model.model_id, vectors.iter().flatten())?;
    runtime.activity_telemetry.record_completed_tokens(tokens);
    Ok(vectors)
}

pub(crate) fn item_ids(items: Arc<Vec<EmbedBatchItem>>) -> Vec<String> {
    Arc::unwrap_or_clone(items)
        .into_iter()
        .map(|item| item.id)
        .collect()
}

pub(crate) fn batch_items(
    items: Vec<EmbedBatchItemParam>,
    texts: Vec<String>,
) -> Result<Vec<EmbedBatchItem>, String> {
    if !items.is_empty() && !texts.is_empty() {
        return Err("embed.batch accepts either items or texts, not both".to_string());
    }
    if !items.is_empty() {
        let items = items
            .into_iter()
            .enumerate()
            .map(|(index, item)| match item {
                EmbedBatchItemParam::Object { id, text } => EmbedBatchItem { id, text },
                EmbedBatchItemParam::Text(text) => EmbedBatchItem {
                    id: index.to_string(),
                    text,
                },
            })
            .collect::<Vec<_>>();
        // Results and checkpoints are keyed by item id, so two inputs sharing
        // one id could not both be stored or resumed. Ids synthesized from a
        // bare string's position count too.
        let mut seen = BTreeSet::new();
        if let Some(duplicate) = items.iter().find(|item| !seen.insert(item.id.as_str())) {
            return Err(format!(
                "embed.batch item id '{}' is used by more than one item",
                duplicate.id
            ));
        }
        return Ok(items);
    }
    Ok(texts
        .into_iter()
        .enumerate()
        .map(|(index, text)| EmbedBatchItem {
            id: index.to_string(),
            text,
        })
        .collect())
}
