use super::*;

// The alias table was removed, but consumers may have persisted the last epoch they saw.
pub(crate) const FROZEN_TABLE_EPOCH: u64 = 2;

pub(crate) fn check_fingerprint_constraints(
    model: &EmbeddingModel,
    target_fingerprint: Option<&str>,
    required_fingerprint: Option<&str>,
    required_epoch: Option<u64>,
) -> Result<(), WireOperationError> {
    if let Some(required_epoch) = required_epoch.filter(|epoch| *epoch > FROZEN_TABLE_EPOCH) {
        return Err(WireOperationError::from_stable(
            StableError::migration_required(),
            format!("request requires alias table epoch {required_epoch}, but module is at epoch {FROZEN_TABLE_EPOCH}"),
        ));
    }
    if let Some(requested) = required_fingerprint.or(target_fingerprint) {
        if requested != model.fingerprint.0 {
            return Err(WireOperationError::from_stable(
                StableError::substitution_rejected(),
                format!(
                    "requested fingerprint {requested} does not match loaded model fingerprint {}",
                    model.fingerprint.0
                ),
            ));
        }
    }
    Ok(())
}

pub(crate) async fn ensure_profile_request_certified(
    state: Arc<ModuleState>,
    model: &EmbeddingModel,
    deadline: Option<tokio::time::Instant>,
) -> Result<(), WireOperationError> {
    if release_profile(&model.engine_identity).is_some() {
        ensure_profile_preload_ready(state.clone(), &model.model_id, deadline).await?;
        check_profile_preload_certified(&state, model)?;
    }
    Ok(())
}

pub(crate) fn check_profile_preload_certified(
    state: &ModuleState,
    model: &EmbeddingModel,
) -> Result<(), WireOperationError> {
    if let Some(profile) = release_profile(&model.engine_identity) {
        if resolved_catalog_lane(&state.runtime, &model.model_id).is_none() {
            let (id, _) = profile_preload_check_key(state, model, profile)?;
            let status = profile_preload_check_status(state, &id)?;
            if status != "passed" {
                return Err(profile_preload_check_error(profile, &status));
            }
        }
    }
    Ok(())
}

pub(crate) fn cosine(left: &[f32], right: &[f32]) -> f64 {
    if left.len() != right.len() || left.is_empty() {
        return 0.0;
    }
    let dot = left
        .iter()
        .zip(right)
        .map(|(left, right)| f64::from(*left) * f64::from(*right))
        .sum::<f64>();
    let left_norm = left
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        .sqrt();
    let right_norm = right
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        .sqrt();
    dot / (left_norm * right_norm + 1e-12)
}

pub(crate) fn catalog_lane_lock(runtime: &RuntimeState, id: &str) -> Arc<tokio::sync::Mutex<()>> {
    runtime
        .catalog_locks
        .lock()
        .expect("catalog lock map")
        .entry(id.into())
        .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
        .clone()
}

// A model for text, from the catalog or the settings, uses three locks, always
// taken in this order:
// 1. `catalog_lane_lock`: lane lifecycle (verify and load, numerical self-check,
//    unload, failed-load acknowledgement). Serving inference never takes it, so
//    request resolution waits on it only for real lifecycle work.
// 2. `lane_serving_gate`: in-flight lifetime. Serving holds a read guard until
//    the engine reply has drained (a cancelled caller's detached direct-ANE task
//    keeps it). The self-check holds the write guard while it runs, and unload
//    needs `try_write`, so neither overlaps an inference.
// 3. `lane_execution_lock`: same-lane serialisation for engines that run one
//    call at a time, taken before the execution permit so a queued request
//    does not hold a permit. Direct-ANE lanes skip it: their worker stream
//    serialises calls, and they take the permit after that stream. Of the
//    startup models only one that generates text takes this lock.
//
// The execution lock (or worker stream) and then the execution permit are the
// last locks an embedding or reranking call takes. Each has a turnstile in
// front of it, where bulk work queues so that a search passes it: turnstile,
// its lock, next turnstile, its lock. A turnstile is held only while waiting
// for the lock behind it, so nothing may be acquired between the two (see
// `synapse_core::Turnstile`).
//
// No embedding or reranking path takes the lane lock while it holds a
// serving-gate guard. A speech lane does: its job keeps the serving guard and
// the host owner while a first load runs under the lane lock.
pub(crate) fn lane_serving_gate(runtime: &RuntimeState, id: &str) -> Arc<tokio::sync::RwLock<()>> {
    runtime
        .serving_gates
        .lock()
        .expect("serving gate map")
        .entry(id.into())
        .or_insert_with(|| Arc::new(tokio::sync::RwLock::new(())))
        .clone()
}

/// A lane's execution lock and the turnstile where bulk work queues for it.
#[derive(Default)]
pub(crate) struct LaneExecutionLock {
    turnstile: Turnstile,
    lock: Arc<tokio::sync::Mutex<()>>,
}

fn lane_execution_lock(runtime: &RuntimeState, id: &str) -> Arc<LaneExecutionLock> {
    runtime
        .lane_execution_locks
        .lock()
        .expect("lane execution lock map")
        .entry(id.into())
        .or_default()
        .clone()
}

/// The exclusive serving-gate guard a self-check holds. The check runs its
/// reference inputs through the normal execution path, which reuses this guard
/// instead of waiting for a shared one that the check itself blocks.
pub(crate) type HeldLaneGate = Arc<tokio::sync::OwnedRwLockWriteGuard<()>>;

/// What one execution holds on its model's serving gate.
#[allow(dead_code)] // Held only for its drop; never read.
pub(crate) enum LaneServingGuard {
    Shared(tokio::sync::OwnedRwLockReadGuard<()>),
    Exclusive(HeldLaneGate),
}

pub(crate) async fn acquire_lane_serving(
    runtime: &RuntimeState,
    lane: &str,
    deadline: Option<tokio::time::Instant>,
) -> Result<LaneServingGuard, WireOperationError> {
    let gate = lane_serving_gate(runtime, lane);
    let guard = match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline, gate.read_owned())
            .await
            .map_err(|_| {
                // Only a self-check or an unload holds the write guard. Inline
                // requests meet a self-check earlier, in certification, and are
                // answered model_loading there; admitted jobs must never fail
                // with model_loading, so this wait reports the budget instead.
                WireOperationError::from_stable(
                    StableError::deadline_exceeded(),
                    format!("deadline exceeded waiting for catalog lane '{lane}'"),
                )
            })?,
        None => gate.read_owned().await,
    };
    Ok(LaneServingGuard::Shared(guard))
}

pub(crate) async fn acquire_lane_execution(
    runtime: &RuntimeState,
    lane: &str,
    class: QueueClass,
    deadline: Option<tokio::time::Instant>,
) -> Result<tokio::sync::OwnedMutexGuard<()>, WireOperationError> {
    let execution = lane_execution_lock(runtime, lane);
    let acquired = execution
        .turnstile
        .wait(class, execution.lock.clone().lock_owned());
    match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline, acquired)
            .await
            .map_err(|_| {
                WireOperationError::from_stable(
                    StableError::deadline_exceeded(),
                    format!("deadline exceeded waiting for model '{lane}'"),
                )
            }),
        None => Ok(acquired.await),
    }
}

/// The self-check id of a key without a GPU driver.
pub(crate) fn catalog_self_check_id(
    catalog_id: &str,
    manifest_digest: &str,
    backend: &str,
    fingerprint: &str,
    engine_identity: &Value,
    os_build: &str,
    fixture_revision: &str,
) -> Result<String, String> {
    self_check_key_id(&json!({
        "catalog_id": catalog_id,
        "manifest_digest": manifest_digest,
        "backend": backend,
        "fingerprint": fingerprint,
        "engine_identity": engine_identity,
        "os_build": os_build,
        "fixture_revision": fixture_revision,
    }))
}

pub(crate) fn self_check_key_id(key: &Value) -> Result<String, String> {
    Ok(sha256_hex(catalog::jcs(key)?.as_bytes()))
}

/// Add the GPU that a model runs on and its driver release to a self-check key.
/// A key without them stays byte for byte what it was before drivers counted, so
/// an installed model whose driver isn't known, or that needs none, isn't checked
/// again for that.
pub(crate) fn add_gpu_driver(state: &ModuleState, backend: &str, model: &str, key: &mut Value) {
    if let Some(gpu_driver) = state.runtime.backends.gpu_driver(backend, model) {
        key["gpu_driver"] = gpu_driver;
    }
}

pub(crate) fn catalog_self_check_key(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Result<(String, Value), WireOperationError> {
    if entry.task == "transcribe" {
        return transcribe_self_check::key(state, &catalog_transcribe_lane(entry, backend)?);
    }
    if entry.task == "read_page" {
        return page_read::self_check_key(state, entry, backend);
    }
    let identity = if backend.engine == cpu_host::ENGINE {
        cpu_host::identity()
    } else if let Some(profile) = backend.profile.as_deref() {
        CatalogProfile::load(profile)
            .and_then(|profile| profile.owned_config(backend.execution.as_deref(), None))
            .map_err(|error| artifact_invalid_error(error.to_string()))?
            .identity_override
            .expect("profile identity")
    } else {
        let family = OwnedFamily::parse(backend.family.as_deref().expect("family"))
            .map_err(|e| artifact_invalid_error(e.to_string()))?;
        let dtype = OwnedDType::parse(backend.dtype.as_deref().expect("dtype"))
            .map_err(|e| artifact_invalid_error(e.to_string()))?;
        engine_identity_with_projections(family, dtype, catalog_projection_dtype(family, dtype))
    };
    #[cfg(feature = "test-support")]
    let identity = {
        let mut identity = identity;
        if let Ok(version) = env::var("SYNAPSE_TEST_ENGINE_IDENTITY") {
            identity.version = version;
        }
        identity
    };
    let fixture_revision = if backend.engine == cpu_host::ENGINE {
        cpu_host::fixture_revision()
    } else if let Some(profile) = backend.profile.as_deref() {
        synapse_certify::self_check::seal_digest(profile)
            .map_err(|error| artifact_invalid_error(error.to_string()))?
    } else {
        entry
            .self_check
            .as_ref()
            .expect("self-check")
            .fixture_revision
            .to_string()
    };
    let mut key = json!({"catalog_id":entry.id,"manifest_digest":entry.manifest_digest(),"backend":backend.backend,"fingerprint":backend.fingerprint,"engine_identity":identity,"os_build":state.machine_profile.os_build,"fixture_revision":fixture_revision});
    add_gpu_driver(state, &backend.backend, &entry.id, &mut key);
    Ok((self_check_key_id(&key).map_err(catalog_store_error)?, key))
}
pub(crate) fn catalog_self_check_projection(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Result<Value, WireOperationError> {
    if entry.task == "transcribe" {
        return transcribe_self_check::projection(state, &catalog_transcribe_lane(entry, backend)?);
    }
    stored_self_check(state, &catalog_self_check_key(state, entry, backend)?.0)
}

/// The stored self-check of a startup model, which need not be loaded.
pub(crate) fn preload_self_check_projection(
    state: &ModuleState,
    spec: &StoredModelConfig,
    profile: &str,
) -> Result<Value, WireOperationError> {
    let (id, _) = preload_check_key(
        state,
        &spec.model_id,
        &spec.fingerprint,
        &spec.engine_identity,
        profile,
    )?;
    stored_self_check(state, &id)
}

pub(super) fn stored_self_check(
    state: &ModuleState,
    id: &str,
) -> Result<Value, WireOperationError> {
    use rusqlite::OptionalExtension;
    let row = state
        .store
        .sqlite()
        .with_conn(|conn| {
            conn.query_row(
                "SELECT state, checked_at_ms, reason FROM catalog_self_checks WHERE check_id=?1",
                [id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        crate::sqlite_integer::row_optional_u64(r, 1)?,
                        r.get::<_, Option<String>>(2)?,
                    ))
                },
            )
            .optional()
        })
        .map_err(catalog_store_error)?;
    let (status, checked, reason) = row.unwrap_or(("pending".into(), None, None));
    Ok(json!({"state":status,"checked_at_ms":checked,"reason":reason}))
}
pub(crate) fn catalog_self_check_failed(
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    check_id: &str,
    reason: &Value,
) -> WireOperationError {
    let error = catalog_wire_error(
        "self_check_failed",
        json!({"model_id":backend.lane_id(&entry.id),"backend":backend.backend,"check_id":check_id,"reason":reason}),
        "catalog numerical self-check failed",
    );
    if output_mismatch(reason) {
        error.because(causes::model_check_failed(entry.into()))
    } else {
        error
    }
}

/// Distinguishes a checked but wrong output from a failed reference fixture.
/// The stored reasons predate causes and are also part of the existing wire.
pub(crate) fn output_mismatch(reason: &Value) -> bool {
    reason.as_str().is_some_and(|reason| {
        reason == "numerical_mismatch"
            || reason.starts_with("certification_refused: speech self-check mismatch: ")
            || serde_json::from_str::<Value>(reason).is_ok_and(|report| {
                let gates = &report["evaluation"]["gates"];
                gates["complete"] == true
                    && [
                        "dimension",
                        "finite",
                        "unit_norm",
                        "cosine",
                        "score",
                        "ranking",
                        "semantics",
                    ]
                    .iter()
                    .any(|gate| gates[*gate] == false)
            })
    })
}
pub(crate) fn catalog_check_generation(
    state: &ModuleState,
    id: &str,
    key: &Value,
) -> Result<u64, WireOperationError> {
    invalidate_validated_readiness(&state.runtime);
    let result = state.store.sqlite().with_conn_fenced(|tx| {
        tx.execute("UPDATE self_check_run_seq SET value=value+1 WHERE id=0",[])?;
        let generation = tx.query_row("SELECT value FROM self_check_run_seq WHERE id=0",[],|r| crate::sqlite_integer::row_u64(r, 0))?;
        tx.execute("INSERT INTO catalog_self_checks (check_id,catalog_id,manifest_digest,backend,fingerprint,engine_identity_json,os_build,fixture_revision,state,generation,checked_at_ms,reason) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,'running',?9,NULL,NULL) ON CONFLICT(check_id) DO UPDATE SET state='running',generation=excluded.generation,checked_at_ms=NULL,reason=NULL",rusqlite::params![id,key["catalog_id"].as_str(),key["manifest_digest"].as_str(),key["backend"].as_str(),key["fingerprint"].as_str(),key["engine_identity"].to_string(),key["os_build"].as_str(),key["fixture_revision"].as_str(),crate::sqlite_integer::sql_i64(generation)?])?;
        Ok(generation)
    }).map_err(catalog_store_error);
    invalidate_validated_readiness(&state.runtime);
    result
}
pub(crate) fn catalog_complete_check(
    state: &ModuleState,
    id: &str,
    generation: u64,
    status: &str,
    reason: Option<&str>,
) -> Result<bool, WireOperationError> {
    invalidate_validated_readiness(&state.runtime);
    let result = state.store.sqlite().with_conn_fenced(|tx| {
        if status == "pending" {
            tx.execute("UPDATE self_check_run_seq SET value=value+1 WHERE id=0",[])?;
            Ok(tx.execute("UPDATE catalog_self_checks SET state='pending',generation=(SELECT value FROM self_check_run_seq WHERE id=0),checked_at_ms=NULL,reason=NULL WHERE check_id=?1 AND state='running' AND generation=?2",rusqlite::params![id,crate::sqlite_integer::sql_i64(generation)?])? > 0)
        } else {
            let now = now_ms();
            let changed = tx.execute("UPDATE catalog_self_checks SET state=?3,checked_at_ms=?4,reason=?5 WHERE check_id=?1 AND state='running' AND generation=?2",rusqlite::params![id,crate::sqlite_integer::sql_i64(generation)?,status,crate::sqlite_integer::sql_i64(now)?,reason])? > 0;
            if changed && matches!(status, "passed" | "failed") {
                store::enqueue_models_changed(tx, now)?;
            }
            Ok(changed)
        }
    }).map_err(catalog_store_error);
    invalidate_validated_readiness(&state.runtime);
    if matches!(result, Ok(true)) {
        state.runtime.findings_changed.notify_one();
    }
    result
}
fn owned_numerical_catalog_check(
    model: &EmbeddingModel,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Result<(bool, f64, f64), WireOperationError> {
    catalog_call_fault(&model.model_id, "self_check")?;
    if let EmbedBackend::Cpu(engine) = &model.backend {
        return engine.self_check(&model.tokenizer);
    }
    let EmbedBackend::Owned(engine) = &model.backend else {
        return Err(artifact_invalid_error(
            "catalog self-check requires an owned engine",
        ));
    };
    let engine = engine
        .lock()
        .map_err(|_| transient_model_load_error("owned engine mutex poisoned"))?;
    numerical_catalog_check(
        model,
        entry,
        backend,
        |batch| engine.embed_batch(&model.loaded_model, batch),
        |pairs| engine.rerank_pairs(&model.loaded_model, pairs),
    )
}

pub(crate) fn numerical_catalog_check(
    model: &EmbeddingModel,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    embed_batch: impl Fn(TokenBatch) -> Result<Vec<Vec<f32>>, EngineError>,
    rerank_pairs: impl Fn(Vec<Vec<u32>>) -> Result<synapse_core::RerankScores, EngineError>,
) -> Result<(bool, f64, f64), WireOperationError> {
    let check = entry.self_check.as_ref().expect("self-check");
    if entry.task == "embed" {
        let texts = check
            .inputs
            .iter()
            .map(|i| match i {
                catalog::SelfCheckInput::Text(s) => s.as_str(),
                _ => unreachable!(),
            })
            .collect::<Vec<_>>();
        let mut tokenized = model
            .tokenizer
            .tokenize_batch(texts)
            .map_err(|e| artifact_invalid_error(e.to_string()))?;
        apply_owned_tokenizer_policy(model, &mut tokenized);
        let vectors = embed_batch(tokenized.batch).map_err(engine_error_to_wire)?;
        let references = check.reference.vectors.as_ref().expect("embed references");
        let shape = vectors.len() == 8
            && vectors.iter().all(|v| {
                v.len() == backend.dims.expect("dims") as usize && v.iter().all(|x| x.is_finite())
            });
        let min = if shape {
            vectors
                .iter()
                .zip(references)
                .map(|(v, r)| cosine(v, r))
                .fold(1.0f64, f64::min)
        } else {
            -1.0
        };
        Ok((shape && min.is_finite() && min >= 0.999, min, 0.999))
    } else {
        let profile_id = backend.profile_id(&entry.id);
        let profile = CatalogProfile::load(&profile_id)
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        let tolerance = synapse_parity::evaluator::rerank_tolerance(
            profile.typed.profiles[&profile_id].rerank_tolerance_class,
        );
        let mut max = 0.0f64;
        let mut passed = true;
        for (input, reference) in check
            .inputs
            .iter()
            .zip(check.reference.scores.as_ref().expect("rerank references"))
        {
            let catalog::SelfCheckInput::Rerank(input) = input else {
                unreachable!()
            };
            let pairs =
                owned_rerank_pairs(model, &input.query, &input.candidates)?.expect("owned pairs");
            let raw = rerank_pairs(pairs).map_err(engine_error_to_wire)?;
            let raw_finite = raw.scores.iter().all(|score| score.is_finite());
            let scores = RerankReadout::select(true, &model.engine_identity)
                .apply(raw)
                .scores
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>();
            if scores.len() != reference.len() || !raw_finite {
                passed = false;
                continue;
            }
            for (s, r) in scores.iter().zip(reference) {
                max = max.max((s - r).abs());
            }
            for i in 0..scores.len() {
                for j in i + 1..scores.len() {
                    if (reference[i] - reference[j]).abs() >= tolerance
                        && (scores[i] - scores[j]) * (reference[i] - reference[j]) < 0.0
                    {
                        passed = false;
                    }
                }
            }
        }
        Ok((passed && max <= tolerance, max, tolerance))
    }
}

pub(crate) fn resolved_catalog_lane<'a>(
    runtime: &'a RuntimeState,
    id: &str,
) -> Option<(&'a catalog::CatalogEntry, &'a catalog::CatalogBackend)> {
    let (entry, backend) = runtime.release_catalog.resolve_reserved(id)?;
    Some((entry, entry.backend(backend?)?))
}
pub(crate) fn select_catalog_lane(
    state: &ModuleState,
    requested: Option<&str>,
    task: ModelTask,
    required: Option<&str>,
    target: Option<&str>,
) -> Result<(catalog::CatalogEntry, catalog::CatalogBackend), WireOperationError> {
    let (entry, backend) =
        catalog_default::select_requested(state, requested, task, required, target)?;
    let lane = backend.lane_id(&entry.id);
    let ready_model = model_slot_snapshot(&state.runtime, &lane)
        .filter(|slot| matches!(slot.state, ModelRuntimeState::Ready))
        .and_then(|slot| slot.loaded);
    let ready_passed = ready_model
        .as_ref()
        .map(|model| validated_model_readiness(state, model))
        .transpose()?
        .unwrap_or(false);
    if ready_passed {
        // A numerical check can pass for a config preload even when the catalog's
        // pinned files were never installed. Skip the install-row lookup only after
        // this selector has found that row once for this model instance. Removal
        // takes the model out of its Ready slot before it deletes the installation.
        if state
            .runtime
            .validated_readiness
            .lock()
            .expect("validated readiness")
            .models
            .get(&lane)
            .is_some_and(|passed| {
                passed.install_validated
                    && passed.model.upgrade().is_some_and(|current| {
                        Arc::ptr_eq(&current, ready_model.as_ref().expect("passed Ready model"))
                    })
            })
        {
            return Ok((entry.clone(), backend.clone()));
        }
    }
    let revision = state
        .runtime
        .validated_readiness
        .lock()
        .expect("validated readiness")
        .revision;
    if !catalog_installed(state, entry, &backend.backend)? {
        return Err(catalog_default::missing_install(
            state,
            entry,
            Some(backend),
        ));
    }
    if ready_passed {
        let mut cache = state
            .runtime
            .validated_readiness
            .lock()
            .expect("validated readiness");
        // An installation that ended since it was found must not be remembered.
        let unchanged = cache.revision == revision;
        if let Some(passed) = cache.models.get_mut(&lane).filter(|_| unchanged) {
            if passed.model.upgrade().is_some_and(|current| {
                Arc::ptr_eq(&current, ready_model.as_ref().expect("passed Ready model"))
            }) {
                passed.install_validated = true;
            }
        }
    }
    let check = catalog_self_check_projection(state, entry, backend)?;
    if check["state"] == "failed" {
        return Err(catalog_self_check_failed(
            entry,
            backend,
            &catalog_self_check_key(state, entry, backend)?.0,
            &check["reason"],
        ));
    }
    Ok((entry.clone(), backend.clone()))
}
fn profile_preload_check_error(profile: &str, reason: &str) -> WireOperationError {
    catalog_wire_error(
        "self_check_failed",
        json!({"profile": profile, "reason": reason}),
        format!("profile preload numerical self-check failed for {profile}: {reason}"),
    )
}

pub(crate) fn profile_preload_check_key(
    state: &ModuleState,
    model: &EmbeddingModel,
    profile: &str,
) -> Result<(String, Value), WireOperationError> {
    preload_check_key(
        state,
        &model.model_id,
        &model.fingerprint,
        &model.engine_identity,
        profile,
    )
}

/// Loading a model takes these three from its settings unchanged, so the key is
/// the same before and after.
fn preload_check_key(
    state: &ModuleState,
    model_id: &str,
    fingerprint: &Fingerprint,
    engine_identity: &EngineIdentity,
    profile: &str,
) -> Result<(String, Value), WireOperationError> {
    let seal = synapse_certify::self_check::seal_digest(profile)
        .map_err(|error| profile_preload_check_error(profile, &error.to_string()))?;
    let catalog = CatalogProfile::load(profile)
        .map_err(|error| profile_preload_check_error(profile, &error.to_string()))?;
    let mut key = json!({"catalog_id": model_id, "manifest_digest": catalog.typed.manifest_digest(), "backend": catalog.profile()["lane"], "fingerprint": fingerprint.0, "engine_identity": engine_identity, "os_build": state.machine_profile.os_build, "fixture_revision": seal});
    let field = |name: &str| catalog.profile()[name].as_str();
    if let (Some(lane), Some(model)) = (field("lane"), field("model")) {
        let backend = lane.strip_prefix("owned-").unwrap_or(lane);
        add_gpu_driver(state, backend, model, &mut key);
    }
    Ok((self_check_key_id(&key).map_err(catalog_store_error)?, key))
}

pub(crate) fn profile_preload_check_status(
    state: &ModuleState,
    id: &str,
) -> Result<String, WireOperationError> {
    use rusqlite::OptionalExtension;
    state
        .store
        .sqlite()
        .with_conn(|conn| {
            conn.query_row(
                "SELECT state FROM catalog_self_checks WHERE check_id=?1",
                [id],
                |row| row.get::<_, String>(0),
            )
            .optional()
        })
        .map(|row| row.unwrap_or_else(|| "pending".into()))
        .map_err(catalog_store_error)
}

pub(crate) fn complete_profile_preload_check(
    state: &ModuleState,
    profile: &str,
    id: &str,
    generation: u64,
    evaluation: &synapse_parity::evaluator::SubsetEvaluation,
) -> Result<(), WireOperationError> {
    let passed = evaluation.passed();
    let report = serde_json::to_string(evaluation).map_err(catalog_store_error)?;
    if !catalog_complete_check(
        state,
        id,
        generation,
        if passed { "passed" } else { "failed" },
        Some(&report),
    )? {
        return Err(profile_preload_check_error(
            profile,
            "self-check generation changed",
        ));
    }
    if passed {
        Ok(())
    } else {
        let error = profile_preload_check_error(profile, &report);
        let catalog = &state.runtime.release_catalog;
        let model = catalog.entry(&evaluation.evaluation.model);
        if let (true, Some(entry)) = (output_mismatch(&json!(report)), model) {
            Err(error.because(causes::model_check_failed(entry.into())))
        } else {
            Err(error)
        }
    }
}

async fn numerical_profile_preload_check(
    state: &ModuleState,
    model: &EmbeddingModel,
    profile: &str,
    references: synapse_certify::self_check::References,
    held_guard: Option<HeldLaneGate>,
) -> Result<synapse_parity::evaluator::SubsetEvaluation, ProfileCheckError> {
    use synapse_parity::evaluator::{ObservedCase, Output};
    let mut outputs = BTreeMap::new();
    for case in &references.cases {
        let id = case["id"].as_str().expect("sealed case id");
        let (output, input_ids, readout) = if model.task == ModelTask::Embed {
            let text = case["text"].as_str().expect("sealed embed text");
            let mut tokenized = model
                .tokenizer
                .tokenize_batch(vec![text])
                .map_err(|error| artifact_invalid_error(error.to_string()))?;
            compose_catalog_embed(model, &mut tokenized)?;
            apply_owned_tokenizer_policy(model, &mut tokenized);
            let input_ids = tokenized.batch.items[0].clone();
            let vectors = execute_embedding_with_catalog_guard(
                &state.runtime,
                model,
                tokenized.batch,
                QueueClass::Bulk,
                None,
                None,
                held_guard.clone(),
            )
            .await
            .map_err(ProfileCheckError::Interrupted)?;
            let vector = vectors
                .into_iter()
                .next()
                .ok_or_else(|| profile_preload_check_error(profile, "missing self-check vector"))?;
            (
                Output::Embedding(vector.into_iter().map(f64::from).collect()),
                input_ids,
                None,
            )
        } else {
            let query = case["query"].as_str().expect("sealed rerank query");
            let candidates = vec![case["document"]
                .as_str()
                .expect("sealed rerank document")
                .to_string()];
            let pairs = owned_rerank_pairs(model, query, &candidates)?
                .ok_or_else(|| profile_preload_check_error(profile, "missing composed pairs"))?;
            let input_ids = pairs[0].clone();
            let scores = execute_rerank_with_catalog_guard(
                &state.runtime,
                model,
                RerankRequest {
                    query: vec![],
                    candidates: pairs.clone(),
                },
                Some(pairs),
                QueueClass::Bulk,
                None,
                None,
                held_guard.clone(),
            )
            .await
            .map_err(ProfileCheckError::Interrupted)?;
            let score =
                scores.scores.into_iter().next().ok_or_else(|| {
                    profile_preload_check_error(profile, "missing self-check score")
                })?;
            let readout = &references
                .manifest
                .model(&references.manifest.profiles[profile].model)
                .expect("sealed model")
                .grammar()
                .expect("a rerank model has a token grammar")
                .readout;
            let readout = readout
                .yes
                .as_ref()
                .zip(readout.no.as_ref())
                .map(|(yes, no)| (yes.id, no.id));
            (Output::Score(f64::from(score)), input_ids, readout)
        };
        outputs.insert(
            id.to_string(),
            ObservedCase {
                output,
                input_ids,
                readout,
            },
        );
    }
    synapse_parity::evaluator::evaluate_subset(
        &references.manifest,
        profile,
        &model.fingerprint.0,
        &references.fixtures,
        &outputs,
    )
    .map_err(|error| profile_preload_check_error(profile, &error.to_string()).into())
}

/// Why a numerical self-check produced no evaluation.
enum ProfileCheckError {
    /// Running a reference input failed, for example because the worker
    /// crashed. The check never compared any output, so it stays pending and
    /// the next request runs it again.
    Interrupted(WireOperationError),
    /// The references, inputs or outputs themselves were unusable; the check
    /// is recorded as failed for its key.
    Rejected(WireOperationError),
}

impl From<WireOperationError> for ProfileCheckError {
    fn from(error: WireOperationError) -> Self {
        Self::Rejected(error)
    }
}

pub(crate) async fn ensure_profile_preload_ready(
    state: Arc<ModuleState>,
    model_id: &str,
    deadline: Option<tokio::time::Instant>,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    // Once the check has passed, serving takes no lane lock and starts nothing.
    if let Some(model) = profile_check_passed(&state, model_id)? {
        return Ok(model);
    }
    let loading = || {
        WireOperationError::from_stable(
            StableError::model_loading(Some(250)),
            format!("catalog lane '{model_id}' is running its numerical self-check"),
        )
    };
    #[cfg(test)]
    {
        let gate = state.runtime.fast_path_gate.lock().unwrap().take();
        if let Some((reached, proceed)) = gate {
            reached.notify_one();
            proceed.notified().await;
        }
    }
    let mut outcome = join_lane_check(&state, model_id);
    let finished = async move {
        outcome
            .wait_for(Option::is_some)
            .await
            .map(|outcome| outcome.clone().expect("waited for an outcome"))
    };
    let joined = match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline, finished)
            .await
            .map_err(|_| loading())?,
        None => finished.await,
    };
    // The check and the timer can both be ready in the same poll; a check that
    // finished after the deadline still leaves this request expired.
    if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
        return Err(loading());
    }
    joined.map_err(|_| {
        WireOperationError::from_stable(
            StableError::engine_crashed(Some(250)),
            format!("catalog lane '{model_id}' self-check task ended without an outcome"),
        )
    })?
}

/// The loaded model when its numerical self-check has already passed.
pub(crate) fn profile_check_passed(
    state: &ModuleState,
    model_id: &str,
) -> Result<Option<Arc<EmbeddingModel>>, WireOperationError> {
    let Some(model) = model_slot_snapshot(&state.runtime, model_id)
        .filter(|slot| matches!(slot.state, ModelRuntimeState::Ready))
        .and_then(|slot| slot.loaded)
    else {
        return Ok(None);
    };
    Ok(validated_model_readiness(state, &model)?.then_some(model))
}

pub(crate) fn invalidate_validated_readiness(runtime: &RuntimeState) {
    let mut cache = runtime
        .validated_readiness
        .lock()
        .expect("validated readiness");
    cache.revision = cache.revision.wrapping_add(1);
    cache.models.clear();
}

/// Delete a damaged file, and with it the installations that need it. A lane
/// chosen while it was loaded doesn't ask the store for its installation again,
/// so that choice has to end here.
pub(crate) fn quarantine_catalog_file(
    state: &ModuleState,
    digest: &str,
    error: &WireOperationError,
) -> Result<(), WireOperationError> {
    invalidate_validated_readiness(&state.runtime);
    let result = state
        .store
        .quarantine_catalog_blob(
            digest,
            &serde_json::to_value(error).expect("wire error"),
            &CatalogCache(&state.model_cache),
            now_ms(),
        )
        .map(drop)
        .map_err(catalog_store_error);
    invalidate_validated_readiness(&state.runtime);
    result
}

/// Reuse a passed check only for its current key and the same Ready model instance.
/// Check-generation writes invalidate the cache before and after their transaction,
/// so a store read racing a new check cannot publish an obsolete passed generation.
pub(crate) fn validated_model_readiness(
    state: &ModuleState,
    model: &Arc<EmbeddingModel>,
) -> Result<bool, WireOperationError> {
    use rusqlite::OptionalExtension;
    let key_started = Instant::now();
    tracing::debug!(model_id = %model.model_id, stage = "readiness_key_start", "catalog readiness");
    let id = if let Some((entry, backend)) = resolved_catalog_lane(&state.runtime, &model.model_id)
    {
        catalog_self_check_key(state, entry, backend)?.0
    } else {
        profile_check_identity(state, model)?.0
    };
    tracing::debug!(model_id = %model.model_id, stage = "readiness_key_finish",
        wall_ms = key_started.elapsed().as_secs_f64() * 1000.0, "catalog readiness");
    let same_ready_model = || {
        model_slot_snapshot(&state.runtime, &model.model_id).is_some_and(|slot| {
            matches!(slot.state, ModelRuntimeState::Ready)
                && slot
                    .loaded
                    .is_some_and(|current| Arc::ptr_eq(&current, model))
        })
    };
    if !same_ready_model() {
        return Ok(false);
    }
    let revision = {
        let cache = state
            .runtime
            .validated_readiness
            .lock()
            .expect("validated readiness");
        if let Some(passed) = cache.models.get(&model.model_id) {
            if passed.check_id == id
                && passed
                    .model
                    .upgrade()
                    .is_some_and(|current| Arc::ptr_eq(&current, model))
            {
                tracing::debug!(model_id = %model.model_id, check_id = %id,
                    generation = passed.generation, stage = "validated_readiness_reuse",
                    "catalog readiness");
                return Ok(true);
            }
        }
        cache.revision
    };
    let started = Instant::now();
    tracing::debug!(model_id = %model.model_id, stage = "readiness_store_start", "catalog readiness");
    let passed_generation =
        state
            .store
            .sqlite()
            .with_conn(|conn| {
                conn.query_row(
            "SELECT generation FROM catalog_self_checks WHERE check_id=?1 AND state='passed'",
            [&id], |row| crate::sqlite_integer::row_u64(row, 0),
        ).optional()
            })
            .map_err(catalog_store_error)?;
    tracing::debug!(model_id = %model.model_id, check_id = %id, stage = "readiness_store",
        wall_ms = started.elapsed().as_secs_f64() * 1000.0, "catalog readiness");
    let Some(generation) = passed_generation else {
        return Ok(false);
    };
    let mut cache = state
        .runtime
        .validated_readiness
        .lock()
        .expect("validated readiness");
    if cache.revision != revision || !same_ready_model() {
        return Ok(false);
    }
    cache.models.insert(
        model.model_id.clone(),
        ValidatedReadiness {
            model: Arc::downgrade(model),
            check_id: id,
            generation,
            install_validated: false,
        },
    );
    Ok(true)
}

pub(crate) type LaneCheckOutcome = Option<Result<Arc<EmbeddingModel>, WireOperationError>>;

/// Removes a lane's in-flight check entry when its task ends, even by panic.
struct LaneCheckEntry {
    runtime: Arc<RuntimeState>,
    lane: String,
}

impl Drop for LaneCheckEntry {
    fn drop(&mut self) {
        if let Ok(mut checks) = self.runtime.lane_checks.lock() {
            checks.remove(&self.lane);
        }
    }
}

/// Subscribes to the lane's in-flight lifecycle check, starting it if none
/// is running. At most one check task runs per lane: callers that give up
/// leave nothing queued behind it.
fn join_lane_check(
    state: &Arc<ModuleState>,
    model_id: &str,
) -> tokio::sync::watch::Receiver<LaneCheckOutcome> {
    let mut checks = state.runtime.lane_checks.lock().expect("lane checks");
    if let Some(outcome) = checks.get(model_id) {
        return outcome.clone();
    }
    // The caller's fast path may have seen the check pending just before it
    // passed and left this map. Decide again here, where no new check can
    // start concurrently, so a passed check is never run a second time.
    match profile_check_passed(state, model_id) {
        Ok(Some(model)) => return tokio::sync::watch::channel(Some(Ok(model))).1,
        Ok(None) => {}
        Err(error) => return tokio::sync::watch::channel(Some(Err(error))).1,
    }
    let (publish, outcome) = tokio::sync::watch::channel(None);
    checks.insert(model_id.to_string(), outcome.clone());
    drop(checks);
    #[cfg(test)]
    state
        .runtime
        .lane_check_tasks
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let entry = LaneCheckEntry {
        runtime: state.runtime.clone(),
        lane: model_id.to_string(),
    };
    let state = state.clone();
    let model_id = model_id.to_string();
    tokio::spawn(async move {
        let result = run_lane_check(&state, &model_id).await;
        // Leave the map before publishing, so a caller that sees this outcome
        // and asks again takes the fast path or starts a fresh check.
        drop(entry);
        let _ = publish.send(Some(result));
    });
    outcome
}

/// The lane lifecycle work behind certification: under the lane lock, run the
/// numerical self-check unless it has already been decided.
pub(crate) async fn run_lane_check(
    state: &Arc<ModuleState>,
    model_id: &str,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    let guard = catalog_lane_lock(&state.runtime, model_id)
        .lock_owned()
        .await;
    // Never load here. Requests load lanes through resolution; a check that
    // was queued before an unload must not bring the lane back.
    let model = model_slot_snapshot(&state.runtime, model_id)
        .filter(|slot| matches!(slot.state, ModelRuntimeState::Ready))
        .and_then(|slot| slot.loaded)
        .ok_or_else(|| {
            WireOperationError::from_stable(
                StableError::model_loading(Some(250)),
                format!("model '{model_id}' is not loaded"),
            )
        })?;
    match check_profile_model(state, model.clone()).await {
        Ok(()) => {
            drop(guard);
            start_ready_lane_work(&state.runtime, &model);
            Ok(model)
        }
        Err(error) => {
            let (id, _) = profile_check_identity(state, &model)?;
            if profile_preload_check_status(state, &id)? == "failed" {
                let gate = lane_serving_gate(&state.runtime, model_id).write_owned();
                retire_failed_model(&state.runtime, model, &error, guard, gate).await;
            }
            Err(error)
        }
    }
}

/// Unloads a model whose self-check failed: it won't serve again under this
/// check, so it must not keep its memory or stand in the way of removing the
/// model. The caller holds the lane lock and hands it over with the serving
/// gate, so nothing uses the engine while it stops.
async fn retire_failed_model(
    runtime: &RuntimeState,
    model: Arc<EmbeddingModel>,
    error: &WireOperationError,
    guard: tokio::sync::OwnedMutexGuard<()>,
    gate: impl std::future::Future<Output = tokio::sync::OwnedRwLockWriteGuard<()>>,
) {
    let lane = model.model_id.clone();
    // Requests for a catalog lane read the failed check before they load. A
    // startup model has no such lookup, so its slot keeps the failure itself;
    // otherwise each request would load the model again only to refuse it.
    let state = if resolved_catalog_lane(runtime, &lane).is_some() {
        ModelRuntimeState::Unloaded
    } else {
        ModelRuntimeState::Failed(error.clone())
    };
    set_model_slot_state(runtime, &lane, state);
    let gate = gate.await;
    let unloaded = tokio::task::spawn_blocking(move || {
        let _guards = (guard, gate);
        unload_embedding_model_blocking(model)
    })
    .await;
    match unloaded {
        Ok(Ok(())) => {}
        Ok(Err(error)) => tracing::warn!(target: "lifecycle", model_id = %lane,
            code = %error.code, "could not unload a model that failed its self-check"),
        Err(error) => tracing::warn!(target: "lifecycle", model_id = %lane, %error,
            "unloading a model that failed its self-check panicked"),
    }
}

/// Background work for a lane whose numerical self-check has passed: packed
/// preparation and the direct-ANE prewarm. Each does nothing for a lane it
/// does not apply to and ignores a repeated start for the same lane load.
fn start_ready_lane_work(runtime: &Arc<RuntimeState>, model: &Arc<EmbeddingModel>) {
    start_packed_preparation(runtime, model);
    start_direct_ane_prewarm(runtime, model);
}

/// Whether [`start_direct_ane_prewarm`] applies to `model`: a direct-ANE
/// catalog lane.
fn direct_ane_prewarm_enabled(runtime: &RuntimeState, model: &EmbeddingModel) -> bool {
    is_direct_ane(model) && resolved_catalog_lane(runtime, &model.model_id).is_some()
}

/// Called when a lane finishes loading. A lane whose self-check already
/// passed under its current key (persisted from an earlier run, which is the
/// usual case after a restart) is ready at once: requests take the
/// passed-check fast path and `run_lane_check` never runs for this load. The
/// work `run_lane_check` starts after a passing check is started here
/// instead, once the load owner has released the lane's lifecycle lock. A
/// lane whose check has not passed gets that work from `run_lane_check`.
pub(crate) fn start_work_for_already_checked_lane(
    state: &Arc<ModuleState>,
    model: &Arc<EmbeddingModel>,
) {
    if !packed_lane_enabled(&state.runtime, model)
        && !direct_ane_prewarm_enabled(&state.runtime, model)
    {
        return;
    }
    let state = state.clone();
    // Only the lane's name: a task that kept the model while it waits for the
    // lane lock would look like a live request to whoever unloads the lane
    // under that lock.
    let lane = model.model_id.clone();
    tokio::spawn(async move {
        let guard = catalog_lane_lock(&state.runtime, &lane).lock_owned().await;
        drop(guard);
        if let Ok(Some(model)) = profile_check_passed(&state, &lane) {
            start_ready_lane_work(&state.runtime, &model);
        }
    });
}

/// Once a direct-ANE catalog lane is ready (its self-check passed), its
/// common short shapes are loaded in the background at the lowest priority,
/// so that later requests at those lengths usually find them resident. The
/// supervisor loads them only while no request waits and only into free
/// budget, and ignores a repeated call for the same worker.
fn start_direct_ane_prewarm(runtime: &Arc<RuntimeState>, model: &EmbeddingModel) {
    #[cfg(unix)]
    if let EmbedBackend::DirectAne(engine) = &model.backend {
        if direct_ane_prewarm_enabled(runtime, model) {
            // Packed preparation that gave up while a prewarm admission held
            // the worker or its budget is retried when that admission ends;
            // the launcher does nothing for a lane without packing.
            let weak = Arc::downgrade(runtime);
            let model_id = model.model_id.clone();
            let notify: worker_host::ane_residency::PrewarmNotify = Arc::new(move || {
                if let Some(runtime) = weak.upgrade() {
                    runtime.activity_telemetry.prepare_when_idle(&model_id);
                }
            });
            if let Err(error) = engine.prewarm(&model.model_id, Some(notify)) {
                tracing::warn!(target: "worker", lane = %model.model_id, %error,
                    "direct-ANE prewarm could not start");
            }
        }
    }
    #[cfg(not(unix))]
    let _ = (runtime, model);
}

/// The numerical self-check's persisted id and key for a profile model.
pub(crate) fn profile_check_identity(
    state: &ModuleState,
    model: &EmbeddingModel,
) -> Result<(String, Value), WireOperationError> {
    let profile = model
        .engine_identity
        .build_flags
        .get("profile")
        .expect("profile preload");
    if let Some((entry, backend)) = resolved_catalog_lane(&state.runtime, &model.model_id) {
        catalog_self_check_key(state, entry, backend)
    } else {
        profile_preload_check_key(state, model, profile)
    }
}

// Catalog installs and startup preloads must compare model output against the
// same load-time fp32 reference inputs and expected outputs. These cases are
// copied from bench/parity, checked by SHA-256 and embedded in synapse-certify.
// Use the production execution path so validation exercises the same worker
// and hardware routing as serving requests, not a separate implementation.
// The caller holds the lane lock.
async fn check_profile_model(
    state: &ModuleState,
    model: Arc<EmbeddingModel>,
) -> Result<(), WireOperationError> {
    let profile = model
        .engine_identity
        .build_flags
        .get("profile")
        .expect("profile preload");
    let (id, key) = profile_check_identity(state, &model)?;
    let references = match synapse_certify::self_check::load(profile) {
        Ok(references) => references,
        Err(error) => {
            let generation = catalog_check_generation(state, &id, &key)?;
            catalog_complete_check(state, &id, generation, "failed", Some(&error.to_string()))?;
            return Err(profile_preload_check_error(profile, &error.to_string()));
        }
    };
    match profile_preload_check_status(state, &id)?.as_str() {
        "passed" => return Ok(()),
        "failed" => {
            return Err(profile_preload_check_error(
                profile,
                "persisted numerical failure",
            ))
        }
        _ => {}
    }
    let generation = catalog_check_generation(state, &id, &key)?;
    // Exclusive for the whole check: waits for in-flight inference to drain
    // and keeps new requests out until the reference cases have run.
    let gate = Arc::new(
        lane_serving_gate(&state.runtime, &model.model_id)
            .write_owned()
            .await,
    );
    let evaluation =
        match numerical_profile_preload_check(state, &model, profile, references, Some(gate)).await
        {
            Ok(evaluation) => evaluation,
            Err(ProfileCheckError::Interrupted(error)) => {
                // No output was compared, so a persisted failure would wrongly
                // disable the lane for this key after the engine recovers.
                catalog_complete_check(state, &id, generation, "pending", None)?;
                return Err(error);
            }
            Err(ProfileCheckError::Rejected(error)) => {
                let reason = serde_json::to_string(&error).expect("wire error serializes");
                catalog_complete_check(state, &id, generation, "failed", Some(&reason))?;
                return Err(profile_preload_check_error(profile, &reason));
            }
        };
    // A mock worker cannot reproduce the reference outputs, so tests that need
    // a passing numerical self-check still run every reference case and then
    // record the check as passed instead of evaluating the outputs.
    #[cfg(test)]
    if *state
        .runtime
        .profile_check_passes_for_test
        .lock()
        .expect("verdict override")
    {
        return catalog_complete_check(state, &id, generation, "passed", None).map(|_| ());
    }
    complete_profile_preload_check(state, profile, &id, generation, &evaluation)
}

/// Refuses what a model from the settings can't answer, before it is loaded or
/// used. For catalog lanes the lane choice refuses the same.
fn check_preload_request(
    runtime: &RuntimeState,
    model_id: &str,
    task: ModelTask,
    required: Option<&str>,
    target: Option<&str>,
) -> Result<(), WireOperationError> {
    if let Some(configured) = model_slot_snapshot(runtime, model_id)
        .map(|slot| slot.spec.task)
        .filter(|configured| configured != task.as_str())
    {
        return Err(artifact_invalid_error(format!(
            "model '{model_id}' is configured for task '{configured}', not for '{}'",
            task.as_str()
        )));
    }
    if let Some((required, target)) = required.zip(target).filter(|(r, t)| r != t) {
        return Err(WireOperationError::from_stable(
            StableError::substitution_rejected(),
            format!("required_fingerprint {required} and target_fingerprint {target} differ"),
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) async fn resolve_serving_model(
    state: Arc<ModuleState>,
    requested: Option<&str>,
    task: ModelTask,
    required: Option<&str>,
    target: Option<&str>,
    deadline_ms: Option<u64>,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    let deadline = tokio::time::Instant::now()
        + Duration::from_millis(deadline_ms.unwrap_or(state.runtime.inline.deadline_ms));
    resolve_serving_model_until(state, requested, task, required, target, deadline).await
}

pub(crate) async fn resolve_serving_model_until(
    state: Arc<ModuleState>,
    requested: Option<&str>,
    task: ModelTask,
    required: Option<&str>,
    target: Option<&str>,
    deadline: tokio::time::Instant,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    let preload = requested.filter(|id| {
        task == ModelTask::Generate || !state.runtime.release_catalog.is_reserved_id(id)
    });
    if let Some(model_id) = preload {
        check_preload_request(&state.runtime, model_id, task, required, target)?;
        if model_slot_snapshot(&state.runtime, model_id).is_some_and(|slot| {
            !state.runtime.release_catalog.is_reserved_id(model_id)
                && slot
                    .spec
                    .engine_identity
                    .build_flags
                    .contains_key("profile")
        }) {
            return ensure_model_loaded_until(
                state,
                model_id,
                deadline,
                remaining_request_ms(deadline),
            )
            .await;
        }
    }
    if task == ModelTask::Generate || preload.is_some() {
        return resolve_model_for_request(state, preload, task).await;
    }
    let (entry, backend) = select_catalog_lane(&state, requested, task, required, target)?;
    let lane = backend.lane_id(&entry.id);
    if tokio::time::Instant::now() >= deadline {
        return Err(expired_before_loading(state, entry, backend, deadline));
    }
    let mut loading_capped = !catalog_lane_is_ready(&state.runtime, &lane)
        && !catalog_lane_check_running(&state.runtime, &lane);
    // Only unresolved loading work has the wire contract's five-second cap.
    // Both lifecycle queueing and the detached load consume this one cap, which
    // never extends the request deadline. Ready lanes and running numerical checks
    // use the request deadline instead.
    let mut resolution_deadline = if loading_capped {
        deadline.min(tokio::time::Instant::now() + Duration::from_secs(5))
    } else {
        deadline
    };
    tracing::debug!(model_id = %lane, stage = "resolver_budget", loading_capped,
        remaining_ms = remaining_request_ms(resolution_deadline), "catalog resolver");
    let started = std::time::Instant::now();
    let mut locked =
        catalog_resolution_guard_until(&state.runtime, &lane, resolution_deadline, deadline).await;
    if locked.is_err()
        && loading_capped
        && catalog_lane_is_ready(&state.runtime, &lane)
        && tokio::time::Instant::now() < deadline
    {
        locked = catalog_resolution_guard_until(&state.runtime, &lane, deadline, deadline).await;
    }
    let (guard, waited) = locked?;
    ane_lane_timing("resolver_lane_wait", &lane, None, started);
    tracing::debug!(model_id = %lane, stage = "lifecycle_acquired", waited,
        wall_ms = started.elapsed().as_secs_f64() * 1000.0, "catalog resolver");
    if let Some(error) = catalog_failed_load(&state.runtime, &lane, !waited) {
        return Err(error);
    }
    // The lifecycle lock may have been held by an unload after selection saw
    // Ready. Re-evaluate the load budget under that lock before starting work.
    let needs_load = !catalog_lane_is_ready(&state.runtime, &lane)
        && !catalog_lane_check_running(&state.runtime, &lane);
    if needs_load && !loading_capped {
        loading_capped = true;
        resolution_deadline = deadline.min(tokio::time::Instant::now() + Duration::from_secs(5));
    } else if !needs_load {
        loading_capped = false;
        resolution_deadline = deadline;
    }
    if tokio::time::Instant::now() >= deadline {
        return Err(catalog_resolution_expired(&state.runtime, &lane, deadline));
    }
    let task_state = state.clone();
    // Only the lock owner starts detached work. A timed-out waiter must not
    // stay queued and start a new load after the attempt it was waiting for fails.
    let owner = tracing::debug_span!("catalog_readiness_owner", model_id = %lane);
    tracing::debug!(model_id = %lane, stage = "readiness_spawn", "catalog resolver");
    let mut handle = tokio::spawn(
        async move {
            tracing::debug!(stage = "readiness_start", "catalog resolver");
            let result = ensure_catalog_lane_ready_owned(task_state, entry, backend, guard).await;
            tracing::debug!(
                stage = "readiness_finish",
                wall_ms = started.elapsed().as_secs_f64() * 1000.0,
                code = result.as_ref().err().map(|error| error.code.as_str()),
                "catalog resolver"
            );
            result
        }
        .instrument(owner),
    );
    let mut readiness = tokio::time::timeout_at(resolution_deadline, &mut handle).await;
    // A cold attempt can publish Ready before its bookkeeping task settles.
    // Once loading has ended, delayed bookkeeping must not masquerade as a load.
    if readiness.is_err()
        && loading_capped
        && catalog_lane_is_ready(&state.runtime, &lane)
        && tokio::time::Instant::now() < deadline
    {
        readiness = tokio::time::timeout_at(deadline, &mut handle).await;
    }
    match readiness {
        Ok(Ok(result)) => {
            if tokio::time::Instant::now() >= deadline {
                Err(catalog_resolution_expired(&state.runtime, &lane, deadline))
            } else {
                if let Err(error) = &result {
                    note_told_failure(&state.runtime, &lane, error);
                }
                result
            }
        }
        Ok(Err(e)) => Err(WireOperationError::from_stable(
            StableError::engine_crashed(Some(250)),
            format!("catalog load task failed: {e}"),
        )),
        Err(_) => Err(catalog_resolution_expired(&state.runtime, &lane, deadline)),
    }
}

/// Answers a request whose time was over before its lane was even looked at.
///
/// Counting the tokens of the first request reads the tokenizer, which takes a slow
/// computer seconds for a large vocabulary. A caller that never waits so long must
/// still get the model one day, so the load starts here and nobody waits for it.
fn expired_before_loading(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    deadline: tokio::time::Instant,
) -> WireOperationError {
    let lane = backend.lane_id(&entry.id);
    let error = unready_lane_error(&state.runtime, &lane, deadline);
    if catalog_lane_is_ready(&state.runtime, &lane) {
        return error;
    }
    // Whoever holds the lock loads or unloads the lane right now.
    let Ok(guard) = catalog_lane_lock(&state.runtime, &lane).try_lock_owned() else {
        return error;
    };
    if let Some(failed) = catalog_failed_load(&state.runtime, &lane, true) {
        return failed;
    }
    tracing::debug!(model_id = %lane, stage = "readiness_spawn", "catalog resolver");
    tokio::spawn(ensure_catalog_lane_ready_owned(
        state, entry, backend, guard,
    ));
    error
}

#[cfg(all(test, unix))]
pub(crate) async fn catalog_resolution_guard(
    runtime: &RuntimeState,
    lane: &str,
    budget: u64,
) -> Result<(tokio::sync::OwnedMutexGuard<()>, bool), WireOperationError> {
    let deadline = tokio::time::Instant::now() + Duration::from_millis(budget);
    catalog_resolution_guard_until(runtime, lane, deadline, deadline).await
}

/// A timed-out waiter leaves the lifecycle queue and cannot start another load.
/// The loading cap and the request deadline share this same queueing budget.
async fn catalog_resolution_guard_until(
    runtime: &RuntimeState,
    lane: &str,
    resolution_deadline: tokio::time::Instant,
    request_deadline: tokio::time::Instant,
) -> Result<(tokio::sync::OwnedMutexGuard<()>, bool), WireOperationError> {
    let lock = catalog_lane_lock(runtime, lane);
    tracing::debug!(model_id = %lane, stage = "lifecycle_wait", "catalog resolver");
    match lock.clone().try_lock_owned() {
        Ok(guard) => Ok((guard, false)),
        Err(_) => Ok((
            tokio::time::timeout_at(resolution_deadline, lock.lock_owned())
                .await
                .map_err(|_| catalog_resolution_expired(runtime, lane, request_deadline))?,
            true,
        )),
    }
}

pub(crate) fn remaining_request_ms(deadline: tokio::time::Instant) -> u64 {
    // A fractional millisecond is still usable budget. Round up only for
    // millisecond accounting; timers continue to use the absolute deadline.
    deadline
        .saturating_duration_since(tokio::time::Instant::now())
        .as_nanos()
        .div_ceil(1_000_000)
        .min(u64::MAX as u128) as u64
}

fn catalog_lane_is_ready(runtime: &RuntimeState, lane: &str) -> bool {
    model_slot_snapshot(runtime, lane)
        .is_some_and(|slot| matches!(slot.state, ModelRuntimeState::Ready) && slot.loaded.is_some())
}

fn catalog_lane_check_running(runtime: &RuntimeState, lane: &str) -> bool {
    runtime
        .lane_checks
        .lock()
        .expect("lane checks")
        .get(lane)
        .is_some_and(|outcome| outcome.borrow().is_none())
}

/// Answers a request that has waited for the lane for as long as it could.
pub(crate) fn catalog_resolution_expired(
    runtime: &RuntimeState,
    lane: &str,
    deadline: tokio::time::Instant,
) -> WireOperationError {
    if let Some(error) = catalog_failed_load(runtime, lane, false) {
        tracing::debug!(model_id = %lane, stage = "resolver_expired", branch = "failed",
            code = %error.code, "catalog resolver");
        return error;
    }
    unready_lane_error(runtime, lane, deadline)
}

/// Why a lane that isn't known to have failed can't serve a request in time.
fn unready_lane_error(
    runtime: &RuntimeState,
    lane: &str,
    deadline: tokio::time::Instant,
) -> WireOperationError {
    let ready = catalog_lane_is_ready(runtime, lane);
    let checking = catalog_lane_check_running(runtime, lane);
    let error = if !checking && (ready || tokio::time::Instant::now() >= deadline) {
        WireOperationError::from_stable(
            StableError::deadline_exceeded(),
            "catalog admission deadline expired",
        )
        .because(causes::took_too_long())
    } else if checking {
        WireOperationError::from_stable(
            StableError::model_loading(Some(250)),
            format!("model '{lane}' is running its numerical self-check"),
        )
        .because(causes::model_getting_ready(
            Some(causes::Model::for_lane(runtime, lane)),
            None,
        ))
    } else {
        WireOperationError::from_stable(
            StableError::model_loading(Some(250)),
            format!("catalog lane '{lane}' is loading"),
        )
        .because(causes::model_getting_ready(
            Some(causes::Model::for_lane(runtime, lane)),
            None,
        ))
    };
    tracing::debug!(model_id = %lane, stage = "resolver_expired", ready, checking,
        code = %error.code, "catalog resolver");
    error
}

/// The failure of the lane's last load, for a request that holds the lane's lock
/// or could wait no longer.
///
/// Whoever waited for that load gets its failure. A fresh request (`acknowledge`)
/// empties the slot, so that a load can start, and gets the failure only if nobody
/// has heard it: the request that started the load may have left before its end.
/// It never gets the refusal of a lane that rests after repeated worker crashes:
/// that one names the time that was left when the load was refused, and only a
/// new load learns what is left now.
pub(crate) fn catalog_failed_load(
    runtime: &RuntimeState,
    lane: &str,
    acknowledge: bool,
) -> Option<WireOperationError> {
    let mut catalog = runtime.catalog.lock().expect("runtime catalog");
    let slot = catalog.get_mut(lane)?;
    let ModelRuntimeState::Failed(error) = &slot.state else {
        return None;
    };
    let error = error.clone();
    let mut told = runtime
        .told_load_failures
        .lock()
        .expect("told load failures");
    if !acknowledge {
        told.insert(lane.into());
        return Some(error);
    }
    let was_told = told.remove(lane);
    let rests = diagnostics_findings::cached_quarantine(&slot.state);
    if rests {
        runtime.findings_changed.notify_one();
    }
    slot.state = ModelRuntimeState::Unloaded;
    slot.notify.notify_waiters();
    (!was_told && !rests).then_some(error)
}

/// Remembers that the request which started the lane's load has got its failure.
fn note_told_failure(runtime: &RuntimeState, lane: &str, error: &WireOperationError) {
    let catalog = runtime.catalog.lock().expect("runtime catalog");
    // A refusal from another step, or a slot that has moved on, isn't this failure.
    if catalog.get(lane).is_some_and(
        |slot| matches!(&slot.state, ModelRuntimeState::Failed(failed) if failed == error),
    ) {
        runtime
            .told_load_failures
            .lock()
            .expect("told load failures")
            .insert(lane.into());
    }
}

/// Lists a running self-check as a holder of its lane.
struct SelfCheckHolder {
    runtime: Arc<RuntimeState>,
    lane: String,
}
impl Drop for SelfCheckHolder {
    fn drop(&mut self) {
        self.runtime
            .self_check_holders
            .lock()
            .expect("self-check holders")
            .remove(&self.lane);
    }
}
struct CatalogInvocation {
    _holder: SelfCheckHolder,
    guard: tokio::sync::OwnedMutexGuard<()>,
    gate: tokio::sync::OwnedRwLockWriteGuard<()>,
}
pub(crate) async fn ensure_catalog_lane_ready(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    deadline: Option<tokio::time::Instant>,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    let lane = backend.lane_id(&entry.id);
    let lock = catalog_lane_lock(&state.runtime, &lane);
    // A job whose budget has run out must leave the queue rather than load
    // the lane later, possibly after an operator has unloaded it.
    let (guard, waited) = match lock.clone().try_lock_owned() {
        Ok(guard) => (guard, false),
        Err(_) => match deadline {
            Some(deadline) => (
                tokio::time::timeout_at(deadline, lock.lock_owned())
                    .await
                    .map_err(|_| {
                        WireOperationError::from_stable(
                            StableError::deadline_exceeded(),
                            "catalog batch execution deadline expired",
                        )
                    })?,
                true,
            ),
            None => (lock.lock_owned().await, true),
        },
    };
    // The lock can be granted in the same poll as the expired timer, or be
    // free for a job that was already out of budget. Either way the job must
    // not go on to load the lane.
    if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
        drop(guard);
        return Err(WireOperationError::from_stable(
            StableError::deadline_exceeded(),
            "catalog batch execution deadline expired",
        ));
    }
    if let Some(error) = catalog_failed_load(&state.runtime, &lane, !waited) {
        return Err(error);
    }
    let profile_backed = backend.profile.is_some();
    let resolved = ensure_catalog_lane_ready_owned(state.clone(), entry, backend, guard).await;
    if let Err(error) = &resolved {
        // A job whose budget has run out has ended without waiting for this.
        if deadline.is_none_or(|deadline| tokio::time::Instant::now() < deadline) {
            note_told_failure(&state.runtime, &lane, error);
        }
    }
    let model = resolved?;
    if profile_backed {
        // Never loads, and the job's own timer bounds this wait; a deadline
        // here could fail an admitted job with model_loading.
        ensure_profile_preload_ready(state, &lane, None).await
    } else {
        Ok(model)
    }
}

/// Whether both paths are names of the same file, not copies of each other.
pub(crate) fn same_catalog_file(one: &Path, other: &Path) -> bool {
    catalog_file_stamp(one).is_some_and(|stamp| catalog_file_stamp(other) == Some(stamp))
}

pub(crate) fn catalog_file_stamp(path: &Path) -> Option<[String; 5]> {
    synapse_core::checked_files::file_stamp(&std::fs::File::open(path).ok()?)
}

/// The load setting that tells a worker which files of the lane are known to be
/// right, so that it doesn't hash them again. `None` when nothing is known.
pub(crate) fn checked_files_setting(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Option<String> {
    // What the store can't say, the worker hashes.
    let install = current_catalog_install(state, entry, &backend.backend).ok()??;
    let files = state.store.catalog_checked_files(&install).ok()?;
    synapse_core::checked_files::CheckedFiles::new(files).to_load()
}

/// Adds [`checked_files_setting`] to the settings of a load.
pub(crate) fn tell_checked_files(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    load: &mut RuntimeConfig,
) {
    if let Some(files) = checked_files_setting(state, entry, backend) {
        load.values.insert(
            synapse_core::checked_files::LOAD_CHECKED_FILES.into(),
            files,
        );
    }
}

/// The SHA-256 of an installed file, or `None` when it is missing. Whoever gets
/// another hash than expected may delete the file as damaged, so a file that
/// could not be read, or that changed meanwhile, is a transient error instead.
pub(crate) fn verified_catalog_file_digest<E: std::fmt::Display>(
    store: &SynapseStore,
    install: &store::CatalogInstallRecord,
    member_path: &str,
    expected: &str,
    path: &Path,
    hash: impl FnOnce(&Path) -> Result<String, E>,
) -> Result<Option<String>, WireOperationError> {
    recorded_file_digest(store, install, member_path, expected, path, hash, |stamp| {
        store.record_catalog_file_verification(install, member_path, expected, stamp)
    })
}

/// [`verified_catalog_file_digest`] for a file built from an install, which has
/// no member row to belong to. `name` tells the install's built files apart.
pub(crate) fn verified_derived_file_digest<E: std::fmt::Display>(
    store: &SynapseStore,
    install: &store::CatalogInstallRecord,
    name: &str,
    expected: &str,
    path: &Path,
    hash: impl FnOnce(&Path) -> Result<String, E>,
) -> Result<Option<String>, WireOperationError> {
    let record = store::derived_verification_path(name);
    recorded_file_digest(store, install, &record, expected, path, hash, |stamp| {
        store.record_catalog_derived_verification(install, name, expected, stamp)
    })
}

/// The digest of a file in a package built from the lane's download, taken from
/// the store's record while the file is unchanged.
pub(crate) fn package_file_digest(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &str,
    name: &str,
    expected: &str,
    path: &Path,
    hash: impl FnOnce(&Path) -> std::io::Result<String>,
) -> Result<Option<String>, WireOperationError> {
    match current_catalog_install(state, entry, backend)? {
        Some(install) => verified_derived_file_digest(
            &state.store,
            &install,
            &format!("package/{name}"),
            expected,
            path,
            hash,
        ),
        None => settled_file_digest(path, hash),
    }
}

/// After a failed load, makes the next one read the lane's files again: the
/// download, and what was built from it.
///
/// A file can go bad on the disk without a new stamp, and its record would vouch
/// for it for ever. An engine refuses a wrong file or, where it can't be read,
/// dies of it; a wrong download shows in the file that is built from it. Another
/// crash only costs one more read. A full GPU, or a worker that isn't started for
/// some minutes because it crashed repeatedly, says nothing about the files.
pub(crate) fn distrust_files(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    error: &WireOperationError,
) {
    let another_cause = error.details.as_ref().is_some_and(|details| {
        details["quarantined"] == true || details["reason"] == "device_memory_exhausted"
    });
    if matches!(error.code.as_str(), "engine_crashed" | "artifact_invalid") && !another_cause {
        // If the store fails, the next load fails as this one did and comes here again.
        let _ = state.store.forget_catalog_file_verifications(
            &entry.id,
            &entry.manifest_digest(),
            &backend.backend,
        );
    }
}

/// [`package_file_digest`] for the load of an engine.
pub(crate) fn recorded_copy_digest(
    state: &Arc<ModuleState>,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Arc<CopyDigest> {
    let (state, entry, backend) = (Arc::clone(state), entry.clone(), backend.backend.clone());
    Arc::new(move |name: &str, expected: &str, path: &Path| {
        package_file_digest(
            &state,
            &entry,
            &backend,
            name,
            expected,
            path,
            hash_model_file,
        )
    })
}

fn recorded_file_digest<E: std::fmt::Display>(
    store: &SynapseStore,
    install: &store::CatalogInstallRecord,
    record_path: &str,
    expected: &str,
    path: &Path,
    hash: impl FnOnce(&Path) -> Result<String, E>,
    remember: impl FnOnce(&[String; 5]) -> Result<(), SynapseStoreError>,
) -> Result<Option<String>, WireOperationError> {
    let stamp = catalog_file_stamp(path);
    if let Some(stamp) = &stamp {
        if store
            .catalog_file_verified(install, record_path, expected, stamp)
            .map_err(catalog_store_error)?
        {
            return Ok(Some(expected.to_owned()));
        }
    }
    let digest = settled_file_digest(path, hash)?;
    if digest.as_deref() == Some(expected) {
        // Taken before the hash: a later change gives the file another stamp,
        // so what is recorded here can never vouch for changed bytes.
        if let Some(stamp) = &stamp {
            remember(stamp).map_err(catalog_store_error)?;
        }
    }
    Ok(digest)
}

async fn ensure_catalog_lane_ready_owned(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    guard: tokio::sync::OwnedMutexGuard<()>,
) -> Result<Arc<EmbeddingModel>, WireOperationError> {
    use store::CatalogBlobCache;
    let lane = backend.lane_id(&entry.id);
    #[cfg(test)]
    {
        let delay = state.runtime.resolver_ready_delay.lock().unwrap().take();
        if let Some(delay) = delay {
            tokio::time::sleep(delay).await;
        }
    }
    let key_started = Instant::now();
    if let Some(model) = model_slot_snapshot(&state.runtime, &lane)
        .filter(|slot| matches!(slot.state, ModelRuntimeState::Ready))
        .and_then(|slot| slot.loaded)
    {
        if validated_model_readiness(&state, &model)? {
            tracing::debug!(model_id = %lane, branch = "ready_passed", stage = "readiness_return",
                wall_ms = key_started.elapsed().as_secs_f64() * 1000.0, "catalog resolver");
            return Ok(model);
        }
    }
    tracing::debug!(model_id = %lane, branch = "consult_readiness", stage = "readiness_key",
        wall_ms = key_started.elapsed().as_secs_f64() * 1000.0, "catalog resolver");
    if model_slot_snapshot(&state.runtime, &lane).is_none() {
        sync_installed_catalog_slots(&state)?;
    }
    let (check_id, key) = catalog_self_check_key(&state, &entry, &backend)?;
    let projection_started = Instant::now();
    let projection = catalog_self_check_projection(&state, &entry, &backend)?;
    tracing::debug!(model_id = %lane, stage = "readiness_projection",
        wall_ms = projection_started.elapsed().as_secs_f64() * 1000.0, "catalog resolver");
    if projection["state"] == "failed" {
        return Err(catalog_self_check_failed(
            &entry,
            &backend,
            &check_id,
            &projection["reason"],
        ));
    }
    let model = if let Some(model) =
        model_slot_snapshot(&state.runtime, &lane).and_then(|s| s.loaded)
    {
        model
    } else {
        tracing::debug!(model_id = %lane, branch = "cold_load", stage = "validation_start", "catalog resolver");
        set_model_slot_state(&state.runtime, &lane, ModelRuntimeState::Validating);
        let verify_state = state.clone();
        let verify_entry = entry.clone();
        let verify_backend = backend.clone();
        let verify_lane = lane.clone();
        let verified = tokio::task::spawn_blocking(move || {
            let state = verify_state;
            let entry = verify_entry;
            let backend = verify_backend;
            let lane = verify_lane;
            let lock_started = std::time::Instant::now();
            let (install, lease) = catalog_disk::begin_catalog_load(&state, &entry, &backend)?;
            catalog_validation_timing(&lane, "disk_lock", lock_started);
            let preparation = catalog_disk::catalog_preparation_lock(&state.runtime, &entry.id);
            let _preparation = catalog_disk::hold_preparation(&preparation);
            for (_, file) in entry.backend_named_files(&backend.backend) {
                let member = install
                    .members
                    .iter()
                    .find(|m| m.path == file.path)
                    .ok_or_else(|| catalog_artifact_error(file, None, None))?;
                let path = state.model_cache.blob_path(&member.digest);
                let checked = catalog_file_stamp(&path);
                let size = CatalogCache(&state.model_cache)
                    .blob_size(&member.digest)
                    .map_err(catalog_store_error)?;
                let hash_started = std::time::Instant::now();
                let digest = verified_catalog_file_digest(
                    &state.store,
                    &install,
                    &file.path,
                    &file.sha256,
                    &path,
                    hash_model_file,
                )?;
                catalog_validation_timing(&lane, &file.path, hash_started);
                if size != Some(file.size_bytes)
                    || digest.as_deref() != Some(member.digest.as_str())
                    || member.digest != file.sha256
                {
                    let error = catalog_artifact_error(file, digest, size);
                    let _disk = state
                        .runtime
                        .catalog_disk
                        .lock()
                        .expect("catalog disk lock");
                    // The file was read without the lock. Delete only the file
                    // that was found bad, not one published in its place since.
                    if catalog_file_stamp(&path) == checked {
                        quarantine_catalog_file(&state, &member.digest, &error)?;
                    }
                    return Err(error);
                }
            }
            let parameters_started = std::time::Instant::now();
            let spec = catalog_lane_spec(&state, &entry, &backend, true)?;
            catalog_validation_timing(&lane, "parameters", parameters_started);
            validate_catalog_lane_fingerprint(&entry, &backend, &spec.fingerprint)?;
            if let Some(slot) = state
                .runtime
                .catalog
                .lock()
                .expect("runtime catalog")
                .get_mut(&lane)
            {
                slot.spec = spec;
                if diagnostics_findings::cached_quarantine(&slot.state) {
                    state.runtime.findings_changed.notify_one();
                }
                slot.state = ModelRuntimeState::Loading;
            }
            Ok(lease)
        })
        .await
        .unwrap_or_else(|error| {
            Err(WireOperationError::from_stable(
                StableError::engine_crashed(Some(250)),
                format!("catalog verification task failed: {error}"),
            ))
        });
        // Kept until the engine has opened the files.
        let _lease = match verified {
            Ok(lease) => lease,
            Err(error) => {
                distrust_files(&state, &entry, &backend, &error);
                set_model_slot_state(
                    &state.runtime,
                    &lane,
                    ModelRuntimeState::Failed(error.clone()),
                );
                return Err(error);
            }
        };
        let load_state = state.clone();
        let load_lane = lane.clone();
        // The lane guard belongs to this task, not the waiting request. A request
        // timeout cannot allow another load while a blocking engine load runs.
        let load_started = Instant::now();
        let loaded = load_catalog_model_task(load_state, load_lane).await?;
        tracing::debug!(model_id = %lane, stage = "load_finish",
            wall_ms = load_started.elapsed().as_secs_f64() * 1000.0, "catalog resolver");
        loaded
    };
    if backend.profile.is_some() {
        // Delay inference on the load-time reference cases until serving has
        // counted the full model input, including special tokens. A request over
        // 8192 tokens must be refused before compiling Neural Engine programs,
        // even the programs for a short reference case.
        return Ok(model);
    }
    if projection["state"] == "passed" {
        return Ok(model);
    }
    let generation = catalog_check_generation(&state, &check_id, &key)?;
    // No serving inference may overlap the check; see `lane_serving_gate`.
    let gate = lane_serving_gate(&state.runtime, &lane).write_owned().await;
    state
        .runtime
        .self_check_holders
        .lock()
        .expect("self-check holders")
        .insert(lane.clone(), check_id.clone());
    let invocation = CatalogInvocation {
        _holder: SelfCheckHolder {
            runtime: state.runtime.clone(),
            lane: lane.clone(),
        },
        guard,
        gate,
    };
    let call_model = model.clone();
    let call_entry = entry.clone();
    let call_backend = backend.clone();
    let handle = tokio::task::spawn_blocking(move || {
        let _invocation = invocation;
        let result = owned_numerical_catalog_check(&call_model, &call_entry, &call_backend);
        (result, _invocation)
    });
    match handle.await {
        Ok((Ok((passed, observed, threshold)), invocation)) => {
            let reason = if passed {
                None
            } else {
                Some("numerical_mismatch")
            };
            if !catalog_complete_check(
                &state,
                &check_id,
                generation,
                if passed { "passed" } else { "failed" },
                reason,
            )? {
                return Err(WireOperationError::from_stable(
                    StableError::engine_crashed(Some(250)),
                    "self-check generation changed",
                ));
            }
            if passed {
                Ok(model)
            } else {
                tracing::warn!(model_id=%lane,backend=%backend.backend,%check_id,observed,threshold,key=%key,"catalog numerical self-check failed");
                let error = catalog_self_check_failed(
                    &entry,
                    &backend,
                    &check_id,
                    &json!("numerical_mismatch"),
                );
                let CatalogInvocation { guard, gate, .. } = invocation;
                retire_failed_model(
                    &state.runtime,
                    model,
                    &error,
                    guard,
                    std::future::ready(gate),
                )
                .await;
                Err(error)
            }
        }
        other => {
            catalog_complete_check(&state, &check_id, generation, "pending", None)?;
            let message = match other {
                Err(e) => e.to_string(),
                Ok((Err(e), _invocation)) => e.message,
                _ => unreachable!(),
            };
            Err(WireOperationError::from_stable(
                StableError::engine_crashed(Some(250)),
                message,
            ))
        }
    }
}
