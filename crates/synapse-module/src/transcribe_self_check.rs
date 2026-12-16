use super::*;
use transcribe_host::{TranscribeHost, TranscribeHostError};

#[derive(Clone)]
pub(crate) struct Lane {
    pub catalog_id: String,
    pub backend: String,
    pub profile: String,
    pub fingerprint: String,
    pub manifest_digest: String,
    pub engine_identity: Value,
}

pub(super) fn key(state: &ModuleState, lane: &Lane) -> Result<(String, Value), WireOperationError> {
    let revision = format!(
        "{}:{}",
        lane.profile,
        if lane.catalog_id == catalog::qwen_asr::MODEL {
            synapse_certify::self_check::qwen_asr::revision()
        } else {
            synapse_certify::self_check::speech::revision()
        }
    );
    let id = catalog_self_check_id(
        &lane.catalog_id,
        &lane.manifest_digest,
        &lane.backend,
        &lane.fingerprint,
        &lane.engine_identity,
        &state.machine_profile.os_build,
        &revision,
    )
    .map_err(catalog_store_error)?;
    Ok((
        id,
        json!({"catalog_id": lane.catalog_id, "manifest_digest": lane.manifest_digest,
        "backend": lane.backend, "fingerprint": lane.fingerprint,
        "engine_identity": lane.engine_identity, "os_build": state.machine_profile.os_build,
        "fixture_revision": revision}),
    ))
}

fn failed(lane: &Lane, id: &str, reason: &str) -> WireOperationError {
    catalog_wire_error(
        "self_check_failed",
        json!({
            "model_id": catalog::lane_id(&lane.catalog_id, &lane.backend),
            "backend": lane.backend, "check_id": id, "reason": reason,
        }),
        "speech numerical self-check failed",
    )
}

fn crashed(reason: impl Into<String>) -> WireOperationError {
    WireOperationError::from_stable(StableError::engine_crashed(Some(1000)), reason)
}

pub(crate) fn projection(state: &ModuleState, lane: &Lane) -> Result<Value, WireOperationError> {
    use rusqlite::OptionalExtension;
    let (id, _) = key(state, lane)?;
    let row = state
        .store
        .sqlite()
        .with_conn(|conn| {
            conn.query_row(
                "SELECT state, checked_at_ms, reason FROM catalog_self_checks WHERE check_id=?1",
                [&id],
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
    Ok(json!({"check_id": id, "state": status, "checked_at_ms": checked, "reason": reason}))
}

/// Run in a blocking task that owns the engine, not in the request future.
/// The lane lock, host and shape lease live until inference drains, even past the ceiling.
/// Catalog removal/download clears the existing persisted rows; key rotation
/// naturally makes a previous decision inapplicable.
pub(crate) fn ensure(
    state: &ModuleState,
    lane: &Lane,
    load: impl FnOnce() -> Result<TranscribeHost, TranscribeHostError>,
    phase: impl FnMut(&'static str),
) -> Result<TranscribeHost, WireOperationError> {
    ensure_using(
        state,
        lane,
        load,
        phase,
        synapse_certify::self_check::speech::load,
    )
}

pub(crate) fn wall_ms(state: &ModuleState, lane: &Lane) -> Result<Option<u64>, WireOperationError> {
    use rusqlite::OptionalExtension;
    let (id, _) = key(state, lane)?;
    state.store.sqlite().with_conn(|conn| {
        conn.query_row("SELECT self_check_wall_ms FROM catalog_self_checks WHERE check_id=?1 AND state='passed'", [&id], |r| crate::sqlite_integer::row_optional_u64(r, 0)).optional().map(Option::flatten)
    }).map_err(catalog_store_error)
}

fn ensure_using(
    state: &ModuleState,
    lane: &Lane,
    load: impl FnOnce() -> Result<TranscribeHost, TranscribeHostError>,
    phase: impl FnMut(&'static str),
    references: impl FnOnce(
        &str,
    )
        -> synapse_certify::Result<Vec<synapse_certify::self_check::speech::Case>>,
) -> Result<TranscribeHost, WireOperationError> {
    ensure_direct(
        state,
        lane,
        || references(&lane.profile),
        || {
            let host = load().map_err(|error| {
                crate::transcribe_host::in_process_memory_refusal(&error)
                    .unwrap_or_else(|| transcribe_load_error_to_wire(error))
            })?;
            if host.profile().id != lane.profile {
                return Err(crashed("self-check host profile differs from lane"));
            }
            Ok(host)
        },
        phase,
        |host, references, phase| {
            let frames = references
                .iter()
                .map(|c| c.valid_encoder_frames)
                .max()
                .expect("sealed cases");
            if host.profile().lane == "ane-direct-worker" {
                phase("shape_compiling");
            }
            let admission = host.admit_self_check(frames).map_err(|e| {
                #[cfg(unix)]
                if let TranscribeHostError::Ane(error) = e {
                    let wire = ane_residency_error_to_wire(error);
                    if wire.code == "shape_compiling" {
                        return wire;
                    }
                    return crashed(wire.message);
                }
                crashed(e.to_string())
            })?;
            phase("self_check");
            let start = Instant::now();
            let mut mismatch = None;
            for case in references {
                let result = admission.transcribe(&case.wav);
                if let Err(error) = &result {
                    if let Some(refusal) = crate::transcribe_host::in_process_memory_refusal(error)
                        .or_else(|| crate::worker_error::transcribe_worker_memory_error(error))
                    {
                        return Err(refusal);
                    }
                }
                // Count work after load and shape admission, including audio preparation.
                if start.elapsed() > Duration::from_millis(2000) {
                    return Err(crashed("speech self-check exceeded 2000 ms"));
                }
                let result = result.map_err(|e| crashed(e.to_string()))?;
                let triples = result
                    .output
                    .triples
                    .iter()
                    .map(|t| [t.token_id, t.frame_index, t.duration])
                    .collect::<Vec<_>>();
                if let Err(error) = synapse_certify::self_check::speech::compare(
                    case,
                    &triples,
                    &result.transcript.text,
                ) {
                    mismatch = Some(error.to_string());
                    break;
                }
            }
            Ok((start.elapsed(), mismatch))
        },
    )
}

/// Share persistent state and the lane lock across speech engines. Callers load
/// their engines without a served job and check each engine's own output.
pub(crate) fn ensure_direct<T, C>(
    state: &ModuleState,
    lane: &Lane,
    references: impl FnOnce() -> synapse_certify::Result<C>,
    load: impl FnOnce() -> Result<T, WireOperationError>,
    mut phase: impl FnMut(&'static str),
    check: impl FnOnce(
        &mut T,
        &C,
        &mut dyn FnMut(&'static str),
    ) -> Result<(Duration, Option<String>), WireOperationError>,
) -> Result<T, WireOperationError> {
    let model_id = catalog::lane_id(&lane.catalog_id, &lane.backend);
    let _guard = catalog_lane_lock(&state.runtime, &model_id).blocking_lock_owned();
    let (id, key) = key(state, lane)?;
    let saved = projection(state, lane)?;
    if saved["state"] == "failed" {
        return Err(failed(
            lane,
            &id,
            saved["reason"].as_str().unwrap_or("reference mismatch"),
        ));
    }
    let cached = saved["state"] == "passed" && wall_ms(state, lane)?.is_some();
    let generation = if cached {
        None
    } else {
        Some(catalog_check_generation(state, &id, &key)?)
    };
    let references = match references() {
        Ok(references) => references,
        Err(error) => {
            let reason = error.to_string();
            let generation = match generation {
                Some(generation) => generation,
                None => catalog_check_generation(state, &id, &key)?,
            };
            if !catalog_complete_check(state, &id, generation, "failed", Some(&reason))? {
                return Err(crashed("speech self-check generation changed"));
            }
            return Err(failed(lane, &id, &reason));
        }
    };
    let mut elapsed_ms = None;
    let execution = (|| {
        phase("loading");
        let mut host = load()?;
        if cached {
            return Ok((host, None));
        }
        let (elapsed, mismatch) = check(&mut host, &references, &mut phase)?;
        elapsed_ms = Some(u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX));
        Ok((host, mismatch))
    })();
    match execution {
        Ok((host, mismatch)) => {
            let status = if mismatch.is_some() {
                "failed"
            } else {
                "passed"
            };
            if let Some(generation) = generation {
                state.store.sqlite().with_conn_fenced(|tx| {
                    tx.execute("UPDATE catalog_self_checks SET self_check_wall_ms=?3 WHERE check_id=?1 AND generation=?2 AND state='running'", rusqlite::params![id,crate::sqlite_integer::sql_i64(generation)?,elapsed_ms.map(crate::sqlite_integer::sql_i64).transpose()?])?;
                    Ok(())
                }).map_err(catalog_store_error)?;
                if !catalog_complete_check(state, &id, generation, status, mismatch.as_deref())? {
                    return Err(crashed("speech self-check generation changed"));
                }
            }
            if let Some(reason) = mismatch {
                return Err(failed(lane, &id, &reason));
            }
            phase("ready");
            Ok(host)
        }
        Err(error) => {
            if let Some(generation) = generation {
                catalog_complete_check(state, &id, generation, "pending", None)?;
            }
            Err(error)
        }
    }
}

#[cfg(test)]
#[path = "transcribe_self_check_tests.rs"]
mod tests;
