use super::*;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MicroLlmOneshotParams {
    #[serde(default, alias = "model_id")]
    model: Option<String>,
    prompt: String,
    max_tokens: u32,
    #[serde(default)]
    grammar: Option<String>,
    #[serde(default)]
    deadline_ms: Option<u64>,
    #[serde(default)]
    max_queue_ms: Option<u64>,
    #[serde(default)]
    target_fingerprint: Option<String>,
    #[serde(default)]
    required_fingerprint: Option<String>,
    #[serde(default, rename = "allow_equivalent")]
    _allow_equivalent: bool,
    #[serde(default)]
    required_epoch: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
struct MicroLlmOneshotPayload {
    text: String,
    finish_reason: String,
    n_prompt: usize,
    n_gen: usize,
    generated_token_ids: Vec<u32>,
    real_token_counts: Vec<u32>,
    truncation_disclosures: Vec<TruncationDisclosure>,
}

pub(crate) async fn microllm_oneshot(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let _pause_guard = match lane_pause::admit_params(&state, &params, ModelTask::Generate) {
        Ok(guard) => guard,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    let request_started = tokio::time::Instant::now();
    let params: MicroLlmOneshotParams = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid microllm.oneshot params: {error}"),
            )
        }
    };
    let ceiling = state.runtime.microllm_max_tokens;
    if params.max_tokens > ceiling {
        return channel_error(
            "invalid_request",
            format!(
                "microllm.oneshot max_tokens {} exceeds configured ceiling {}",
                params.max_tokens, ceiling
            ),
        );
    }
    if params
        .grammar
        .as_deref()
        .is_some_and(|grammar| !grammar.trim().is_empty())
    {
        return channel_error(
            "grammar_disabled",
            "microllm.oneshot constrained decoding is disabled in module config",
        );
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
        ModelTask::Generate,
        params.required_fingerprint.as_deref(),
        params.target_fingerprint.as_deref(),
        request_deadline,
    )
    .await
    {
        Ok(model) => model,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    if model.task != ModelTask::Generate {
        return result_outcome(error_payload(
            &state,
            WireOperationError::from_stable(
                StableError::artifact_invalid(),
                format!(
                    "model '{}' is not configured for microllm.oneshot",
                    model.model_id
                ),
            ),
        ));
    }
    if let Err(error) = check_fingerprint_constraints(
        &model,
        params.target_fingerprint.as_deref(),
        params.required_fingerprint.as_deref(),
        params.required_epoch,
    ) {
        return result_outcome(error_payload(&state, error));
    }

    let request_bytes = request_bytes_for_texts([params.prompt.as_str()]);
    let tokenized = match model.tokenizer.tokenize_batch([params.prompt.as_str()]) {
        Ok(tokenized) => tokenized,
        Err(error) => {
            return result_outcome(error_payload(
                &state,
                WireOperationError::from_stable(StableError::artifact_invalid(), error.to_string()),
            ))
        }
    };
    let prompt_tokens = tokenized
        .real_token_counts
        .first()
        .copied()
        .unwrap_or_default() as u64;
    let total_tokens = prompt_tokens.saturating_add(u64::from(params.max_tokens));
    if total_tokens > state.runtime.inline.max_tokens {
        return inline_budget::refuse_microllm(&state, total_tokens);
    }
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

    let mut prompt_items = tokenized.batch.items.clone();
    let prompt = prompt_items.pop().unwrap_or_default();
    let output = match execute_generate(
        &state.runtime,
        &model,
        GenerateRequest {
            prompt,
            max_tokens: params.max_tokens,
            grammar: None, // grammar requests are rejected before worker dispatch
        },
        Some(admission.deadline()),
        Some(&job_id),
    )
    .await
    {
        Ok(output) => output,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    let equivalent_to = Vec::new();
    let completed_tokens = (output.n_prompt as u64).saturating_add(output.n_gen as u64);
    let payload = MicroLlmOneshotPayload {
        text: output.text,
        finish_reason: output.finish_reason,
        n_prompt: output.n_prompt,
        n_gen: output.n_gen,
        generated_token_ids: output.generated_token_ids,
        real_token_counts: tokenized.real_token_counts,
        truncation_disclosures: tokenized.disclosures,
    };
    let envelope = ResponseEnvelope {
        fingerprint: model.fingerprint.clone(),
        table_epoch: FROZEN_TABLE_EPOCH,
        dims: 0,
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
        completed_tokens,
        started,
    );
    result_outcome(serde_json::to_value(envelope).expect("microllm envelope should serialize"))
}

async fn execute_generate(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    request: GenerateRequest,
    deadline: Option<tokio::time::Instant>,
    job_id: Option<&str>,
) -> Result<GenerateOutput, WireOperationError> {
    let _activity = runtime.activity_telemetry.begin(&model.model_id);
    let catalog_lane = resolved_catalog_lane(runtime, &model.model_id).is_some();
    // Serving-gate read guard, then the lane execution lock, then the
    // execution permit (see `lane_serving_gate`).
    let (catalog_guard, lane_execution) = lane_execution_guards(
        runtime,
        model,
        catalog_lane,
        None,
        QueueClass::Bulk,
        deadline,
    )
    .await?;
    let fault_lane = catalog_lane.then(|| model.model_id.clone());
    let permit = acquire_execution_permit(runtime, QueueClass::Bulk, deadline).await?;
    let result = match &model.backend {
        #[cfg(unix)]
        EmbedBackend::DirectAne(_) => Err(artifact_invalid_error(
            "direct-ANE does not support generation",
        )),
        #[cfg(feature = "test-support")]
        EmbedBackend::TestDeterministic(_) => Err(artifact_invalid_error(
            "test-deterministic does not generate",
        )),
        EmbedBackend::Owned(_) => Err(WireOperationError::from_stable(
            StableError::artifact_invalid(),
            format!(
                "model '{}' does not support the legacy microllm.oneshot path",
                model.model_id
            ),
        )),
        EmbedBackend::Worker(engine) => {
            let engine = Arc::clone(engine);
            let loaded_model = model.loaded_model.clone();
            let job_id = job_id.map(str::to_owned);
            let handle = tokio::task::spawn_blocking(move || {
                let _activity = _activity;
                let _permit = permit;
                let _catalog_guard = catalog_guard;
                let _lane_execution = lane_execution;
                if let Some(id) = fault_lane.as_deref() {
                    catalog_engine_fault(id, "serve")?;
                }
                let engine = engine.lock().map_err(|_| EngineError {
                    stage: EngineErrorStage::Inference,
                    risk_class: synapse_core::EngineRiskClass::AbortCapable,
                    message: "worker engine mutex was poisoned during generate".to_string(),
                    retry_after_ms: Some(100),
                    safe_to_retry_same_request: true,
                })?;
                worker_dispatch_deadline(deadline)?;
                engine.generate_with_job(&loaded_model, request, job_id.as_deref())
            });
            await_worker_completion(
                handle,
                deadline,
                catalog_lane.then_some(model.model_id.as_str()),
            )
            .await
        }
    };
    if let Ok(output) = &result {
        runtime
            .activity_telemetry
            .record_completed_tokens((output.n_prompt as u64).saturating_add(output.n_gen as u64));
    }
    result
}
