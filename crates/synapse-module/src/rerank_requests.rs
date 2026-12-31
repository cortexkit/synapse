use super::*;

#[derive(Debug, Deserialize)]
pub(crate) struct RerankScoreParams {
    #[serde(default, alias = "model_id")]
    model: Option<String>,
    pub(crate) query: String,
    #[serde(default)]
    pub(crate) candidates: Vec<String>,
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

#[derive(Clone, Debug, Serialize)]
struct RerankScorePayload {
    scores: Vec<f32>,
    real_token_counts: Vec<u32>,
    truncation_disclosures: Vec<TruncationDisclosure>,
}

pub(crate) async fn rerank_score(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let request_started = tokio::time::Instant::now();
    let mut params: RerankScoreParams = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid rerank.score params: {error}"),
            )
        }
    };
    if params.candidates.is_empty() {
        return channel_error(
            "invalid_request",
            "rerank.score requires at least one candidate",
        );
    }
    // The fixed candidate limit needs no tokenization, so it refuses before
    // the catalog preflight composes and tokenizes every query/document pair.
    if params.candidates.len() > state.runtime.inline.max_items {
        return inline_budget::refuse_rerank(&state, params.candidates.len(), None);
    }
    let _pause_guard = match catalog_default::pin_request(
        &state,
        ModelTask::Rerank,
        &mut params.model,
        params.required_fingerprint.as_deref(),
        params.target_fingerprint.as_deref(),
    ) {
        Ok(guard) => guard,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    let params = Arc::new(params);
    let catalog_pairs = match preflight_catalog(
        &state,
        params.model.as_deref(),
        params.required_fingerprint.as_deref(),
        params.target_fingerprint.as_deref(),
        params.clone(),
        |params| {
            (
                Some(&params.query),
                request_tokenization::text_refs(&params.candidates),
            )
        },
    )
    .await
    {
        Ok(pairs) => pairs,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    let catalog_request = catalog_pairs.is_some();
    // The composed pairs are already counted, so a request over the budget is
    // refused before its model is loaded for nothing.
    if let Some(pairs) = &catalog_pairs {
        let tokens = pairs.ids.iter().map(|pair| pair.len() as u64).sum::<u64>();
        if tokens > state.runtime.inline.max_tokens {
            return inline_budget::refuse_rerank(&state, params.candidates.len(), Some(tokens));
        }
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
        ModelTask::Rerank,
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

    let (owned_pairs, reusable_request) = match catalog_pairs {
        Some(preflight) => (Some(preflight.ids), preflight.rerank_request),
        None => match owned_rerank_pairs(&model, &params.query, &params.candidates) {
            Ok(pairs) => (pairs, None),
            Err(error) => return result_outcome(error_payload(&state, error)),
        },
    };
    if let Err(error) =
        ensure_profile_request_certified(state.clone(), &model, certify_deadline).await
    {
        return result_outcome(error_payload(&state, error));
    }
    let request_bytes = request_bytes_for_texts(
        std::iter::once(params.query.as_str()).chain(params.candidates.iter().map(String::as_str)),
    );
    let reused = reusable_request.and_then(|request| {
        reused_rerank_disclosures(&model.tokenizer, &request)
            .map(|(counts, disclosures)| (request, counts, disclosures))
    });
    let reply_inputs = if let Some(reused) = reused {
        Ok(reused)
    } else if catalog_request {
        let model = model.clone();
        let params = params.clone();
        tokenize_blocking(move || tokenize_rerank_reply(&model.tokenizer, &params)).await
    } else {
        tokenize_rerank_reply(&model.tokenizer, &params)
    };
    let (request, real_token_counts, truncation_disclosures) = match reply_inputs {
        Ok(inputs) => inputs,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };
    let candidate_token_counts = if catalog_request {
        owned_pairs
            .as_ref()
            .expect("catalog composed pairs")
            .iter()
            .map(|pair| pair.len() as u64)
            .sum()
    } else {
        request
            .candidates
            .iter()
            .map(|candidate| {
                candidate
                    .len()
                    .saturating_add(request.query.len())
                    .saturating_add(3) as u64
            })
            .sum::<u64>()
    };
    if candidate_token_counts > state.runtime.inline.max_tokens {
        return inline_budget::refuse_rerank(
            &state,
            params.candidates.len(),
            Some(candidate_token_counts),
        );
    }
    let queue_class = if params.candidates.len() <= 20 {
        QueueClass::Interactive
    } else {
        QueueClass::Bulk
    };
    let job_id = state
        .runtime
        .activity_telemetry
        .next_inline_job_id(state.module_generation);
    let started = Instant::now();
    let admission = match state.runtime.admit_inline_until(
        &model.model_id,
        Some(&job_id),
        queue_class,
        request_bytes,
        request_deadline,
        params.max_queue_ms,
    ) {
        Ok(admission) => admission,
        Err(error) => return result_outcome(error_payload(&state, error)),
    };

    let observation = if state.runtime.certify_observation {
        let mut observation = match &owned_pairs {
            Some(pairs) => json!({"input_ids": pairs}),
            None => json!({"query_ids": request.query, "candidate_ids": request.candidates}),
        };
        if let Some(profile_id) = model.engine_identity.build_flags.get("profile") {
            if let Ok(profile) = CatalogProfile::load(profile_id) {
                let readout = &profile.model()["grammar"]["readout"];
                if readout["yes"]["id"].is_u64() && readout["no"]["id"].is_u64() {
                    observation["readout_ids"] = json!([readout["yes"]["id"], readout["no"]["id"]]);
                }
            }
        }
        Some(observation)
    } else {
        None
    };
    let scores = match execute_rerank(
        &state.runtime,
        &model,
        request,
        owned_pairs,
        queue_class,
        Some(admission.deadline()),
        Some(&job_id),
    )
    .await
    {
        Ok(scores) => scores,
        Err(error) => return failed_admitted_outcome(&state, &model, &job_id, started, error),
    };
    if scores.scores.len() != params.candidates.len() {
        return failed_admitted_outcome(
            &state,
            &model,
            &job_id,
            started,
            WireOperationError::from_stable(
                StableError::engine_crashed(None),
                format!(
                    "engine returned {} rerank scores for {} candidates",
                    scores.scores.len(),
                    params.candidates.len()
                ),
            ),
        );
    }
    let equivalent_to = Vec::new();
    let payload = RerankScorePayload {
        scores: scores.scores,
        real_token_counts,
        truncation_disclosures,
    };
    let envelope = ResponseEnvelope {
        fingerprint: model.fingerprint.clone(),
        table_epoch: FROZEN_TABLE_EPOCH,
        dims: 1,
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
        candidate_token_counts,
        started,
    );
    let mut response = serde_json::to_value(envelope).expect("rerank envelope should serialize");
    attach_certify_observation(&mut response, observation);
    result_outcome(response)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RerankReadout {
    Legacy,
    CatalogLogits,
    CatalogProbability,
}

impl RerankReadout {
    pub(crate) fn select(catalog_owned: bool, identity: &EngineIdentity) -> Self {
        if !catalog_owned {
            return Self::Legacy;
        }
        // Native Metal returns the classifier's raw logit and needs sigmoid.
        // Profile-loaded Metal, ANE, CUDA and Vulkan already return probabilities.
        if identity.engine == "owned-metal" && !identity.build_flags.contains_key("profile") {
            Self::CatalogLogits
        } else {
            Self::CatalogProbability
        }
    }

    pub(crate) fn apply(
        self,
        mut scores: synapse_core::RerankScores,
    ) -> synapse_core::RerankScores {
        if self == Self::CatalogLogits {
            for score in &mut scores.scores {
                *score = 1.0 / (1.0 + (-*score).exp());
            }
        }
        scores
    }
}

pub(crate) async fn execute_rerank(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    request: RerankRequest,
    owned_pairs: Option<Vec<Vec<u32>>>,
    class: QueueClass,
    deadline: Option<tokio::time::Instant>,
    job_id: Option<&str>,
) -> Result<synapse_core::RerankScores, WireOperationError> {
    execute_rerank_with_catalog_guard(
        runtime,
        model,
        request,
        owned_pairs,
        class,
        deadline,
        job_id,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_rerank_with_catalog_guard(
    runtime: &RuntimeState,
    model: &EmbeddingModel,
    request: RerankRequest,
    owned_pairs: Option<Vec<Vec<u32>>>,
    class: QueueClass,
    deadline: Option<tokio::time::Instant>,
    job_id: Option<&str>,
    held_guard: Option<HeldLaneGate>,
) -> Result<synapse_core::RerankScores, WireOperationError> {
    let tokens = request
        .candidates
        .iter()
        .map(|candidate| request.query.len().saturating_add(candidate.len()) as u64)
        .sum();
    let _activity = runtime.activity_telemetry.begin(&model.model_id);
    let catalog_lane = resolved_catalog_lane(runtime, &model.model_id).is_some();
    let (catalog_guard, lane_execution) =
        lane_execution_guards(runtime, model, catalog_lane, held_guard, class, deadline).await?;
    let fault_lane = catalog_lane.then(|| model.model_id.clone());
    let permit = upfront_execution_permit(runtime, model, class, deadline).await?;
    let result = match &model.backend {
        EmbedBackend::Cpu(_) => Err(artifact_invalid_error("processor engine only embeds text")),
        #[cfg(feature = "test-support")]
        EmbedBackend::TestDeterministic(engine) => {
            let _permit = permit;
            let _catalog_guard = catalog_guard;
            let _lane_execution = lane_execution;
            synapse_core::RerankEngine::rerank(&**engine, &model.loaded_model, request)
                .map_err(engine_error_to_wire)
        }
        #[cfg(unix)]
        EmbedBackend::DirectAne(engine) => {
            if let Some(id) = fault_lane.as_deref() {
                catalog_engine_fault(id, "serve").map_err(engine_error_to_wire)?;
            }
            let pairs = owned_pairs.ok_or_else(|| {
                artifact_invalid_error("direct-ANE rerank requires composed pairs")
            })?;
            let _ = (permit, lane_execution);
            let values = engine
                .infer_permitted(
                    pairs,
                    true,
                    class,
                    deadline,
                    (catalog_guard, _activity),
                    Some(direct_ane_permit_source(runtime, class)),
                )
                .await
                .map_err(|error| ane_lane_error_to_wire(error, &model.model_id))?;
            Ok(synapse_core::RerankScores {
                scores: values.into_iter().map(|v| v[0]).collect(),
            })
        }
        EmbedBackend::Owned(engine) => {
            let pairs = owned_pairs.ok_or_else(|| {
                WireOperationError::from_stable(
                    StableError::artifact_invalid(),
                    format!(
                        "model '{}' has no module-framed rerank token IDs",
                        model.model_id
                    ),
                )
            })?;
            let engine = Arc::clone(engine);
            let loaded_model = model.loaded_model.clone();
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
                    message: "owned-metal engine mutex was poisoned during rerank".to_string(),
                    retry_after_ms: Some(100),
                    safe_to_retry_same_request: true,
                })?;
                // As for embedding: no GPU work starts after the caller's deadline.
                worker_dispatch_deadline(deadline)?;
                engine.rerank_pairs(&loaded_model, pairs)
            });
            // No catalog lane id: owned Metal errors keep the plain engine mapping.
            await_worker_completion(handle, deadline, None).await
        }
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
                    message: "worker engine mutex was poisoned during rerank".to_string(),
                    retry_after_ms: Some(100),
                    safe_to_retry_same_request: true,
                })?;
                let request = if let Some(pairs) = owned_pairs {
                    RerankRequest {
                        query: Vec::new(),
                        candidates: pairs,
                    }
                } else {
                    request
                };
                worker_dispatch_deadline(deadline)?;
                engine.rerank_with_job(&loaded_model, request, job_id.as_deref())
            });
            await_worker_completion(
                handle,
                deadline,
                catalog_lane.then_some(model.model_id.as_str()),
            )
            .await
        }
    };
    let scores = result?;
    require_numbers(&model.model_id, &scores.scores)?;
    runtime.activity_telemetry.record_completed_tokens(tokens);
    // Serving and certification share this boundary. A lane resolved from the
    // release catalog must return probabilities; an ordinary preload keeps its
    // engine's bytes. Native catalog lanes have no profile flag, so that flag
    // cannot distinguish catalog serving from legacy serving.
    Ok(RerankReadout::select(catalog_lane, &model.engine_identity).apply(scores))
}
