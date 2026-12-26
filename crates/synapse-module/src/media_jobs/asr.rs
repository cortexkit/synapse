//! Qwen3-ASR serves text; its same-backend Parakeet lane supplies timing and
//! speech detection. Both passes belong to one media job.
use super::*;
#[cfg(test)]
use catalog::qwen_asr::host;
use cortexkit_role_media::{
    bias::{BiasApplied, BiasLimit, BiasUnit},
    describe::language_matches,
    jobs::{TranscribeInput, TranscribeOutput, Word},
};
use synapse_speech::qwen;

#[cfg(test)]
pub(super) mod tests;

#[cfg(test)]
pub(super) type TestEngine = dyn Fn(&str, synapse_core::AsrTranscribeRequest<'_>) -> Result<Vec<u32>, WireOperationError>
    + Send
    + Sync;

/// Stands in for the load of a Qwen3-ASR engine.
#[cfg(test)]
pub(super) type TestHostLoader = dyn Fn() -> Result<host::Host, WireOperationError> + Send + Sync;

pub(super) fn bias_limit() -> BiasLimit {
    BiasLimit::new(BiasUnit::Phrase, qwen::NAME_LIST_LIMIT as u64)
}

pub(super) fn resolve_companion<'a>(
    runtime: &'a RuntimeState,
    backend: &catalog::CatalogBackend,
) -> Answer<(&'a catalog::CatalogEntry, &'a catalog::CatalogBackend)> {
    let companion = &backend.asr.as_ref().expect("Qwen3-ASR lane").companion;
    runtime
        .release_catalog
        .entry(companion)
        .and_then(|entry| Some((entry, entry.backend(&backend.backend)?)))
        .ok_or_else(|| {
            companion_failure(
                fault("model_not_installed", None),
                &catalog::lane_id(companion, &backend.backend),
            )
        })
}

pub(super) fn languages(runtime: &RuntimeState, backend: &catalog::CatalogBackend) -> Vec<String> {
    resolve_companion(runtime, backend)
        .ok()
        .and_then(|(entry, _)| entry.languages.as_ref())
        .into_iter()
        .flatten()
        .filter(|language| qwen::language_name(language).is_ok())
        .cloned()
        .collect()
}

pub(super) struct Options {
    terms: Vec<String>,
    bias_applied: Option<BiasApplied>,
    language: Option<String>,
}

impl Options {
    pub(super) fn new(
        runtime: &RuntimeState,
        backend: &catalog::CatalogBackend,
        input: &TranscribeInput,
    ) -> Answer<Self> {
        let language = input.language.clone();
        if language.as_ref().is_some_and(|hint| {
            !languages(runtime, backend)
                .iter()
                .any(|code| language_matches(code, hint))
        }) {
            return Err(unsupported("input.language"));
        }
        let (terms, bias_applied) = if let Some(bias) = &input.bias {
            let trimmed = qwen::trim_name_list(bias).map_err(|_| invalid("input.bias"))?;
            let applied = BiasApplied::new(trimmed.kept.len(), trimmed.dropped.len(), false);
            (
                trimmed.kept.iter().map(|term| term.text.clone()).collect(),
                Some(applied),
            )
        } else {
            (Vec::new(), None)
        };
        Ok(Self {
            terms,
            bias_applied,
            language,
        })
    }
}

pub(super) struct Pass {
    companion: Companion,
    options: Options,
    duration_ms: f64,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

struct Companion {
    id: String,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
    cached: tokio::sync::OwnedMutexGuard<Lane>,
    _guard: AdmissionGuard,
    _lease: AdmissionLease,
}

/// Acquire the regular Parakeet lane owner, then one execution permit for
/// both engines. Until these are ready the job can still cancel or time out.
pub(super) async fn wait(
    state: &Arc<ModuleState>,
    job: &str,
    backend: &catalog::CatalogBackend,
    options: Options,
    duration_ms: f64,
) -> Option<Answer<Pass>> {
    let (entry, backend) = match resolve_companion(&state.runtime, backend) {
        Ok((entry, backend)) => (entry.clone(), backend.clone()),
        Err(error) => return Some(Err(error)),
    };
    let id = backend.lane_id(&entry.id);
    let admission = blocking({
        let (state, entry, backend, id) =
            (state.clone(), entry.clone(), backend.clone(), id.clone());
        move || {
            let _disk = state.runtime.catalog_disk.lock().expect("catalog disk");
            guard_installed(&state, &entry, &backend, &id)
        }
    })
    .await;
    let (_guard, _lease) = match admission {
        Ok(guards) => guards,
        Err(error) => return Some(Err(companion_failure(error, &id))),
    };
    let cached = wait_for_lane(state, job, &id).await?;
    let permit = state.runtime.execution_turnstile.wait(
        QueueClass::Bulk,
        state.runtime.execution.clone().acquire_owned(),
    );
    let permit = wait_while_queued(state, job, permit).await?;
    Some(
        permit
            .map(|_permit| Pass {
                companion: Companion {
                    id,
                    entry,
                    backend,
                    cached,
                    _guard,
                    _lease,
                },
                options,
                duration_ms,
                _permit,
            })
            .map_err(internal),
    )
}

fn companion_failure(mut error: Fault, id: &str) -> Fault {
    error.0["detail"]["companion_lane_id"] = json!(id);
    error
}

impl Companion {
    /// `text` is the job's own Qwen3-ASR lane. The job holds it, but its model
    /// rests until this pass is over.
    fn transcribe(
        mut self,
        state: &ModuleState,
        audio: &Recording,
        text: &mut Lane,
        text_lane: &str,
    ) -> Answer<synapse_speech::Transcript> {
        let lane = &self.id;
        let result = (|| {
            check_self_check(state, &self.entry, &self.backend)?;
            self.cached.check_available(&state.runtime, lane)?;
            let check = catalog_transcribe_lane(&self.entry, &self.backend).map_err(wire)?;
            let step = || {
                ensure_host(state, &self.entry, &self.backend, &check, &mut self.cached)
                    .map_err(|error| engine_fault(&state.runtime, lane, error))?;
                let host = self.cached.host.as_ref().expect("loaded companion");
                // Timing comes from Parakeet's decoded words. The intermediate
                // encoder and decoder outputs used for certification aren't needed.
                host.transcribe_self_check(audio, |progress| {
                    tracing::trace!(target: "media", lane_id = lane, ?progress, "speech engine progress");
                }).map_err(|error| {
                    if let Some(refusal) = worker_error::transcribe_worker_memory_error(&error) {
                        return wire(refusal);
                    }
                    if let Some(retry) = state.runtime.lane_crashes(lane).rest_ms() {
                        return quarantined(lane, retry);
                    }
                    if let Some(refusal) = transcribe_host::in_process_memory_refusal(&error) {
                        return wire(refusal);
                    }
                    tracing::warn!(target: "media", lane_id = lane, %error, "speech companion failed");
                    match error {
                        transcribe_host::TranscribeHostError::Audio(_) => invalid("audio"),
                        _ => fault("engine_crashed", None),
                    }
                })
            };
            let result = pair::with_room(step, || text.make_room(&state.runtime, text_lane))?;
            tracing::trace!(target: "media", lane_id = lane, longest_progress_interval_ms = result.timing.longest_ms(), "speech engine progress summary");
            if !result.transcript.no_speech && result.transcript.words.is_empty() {
                return Err(fault("engine_empty_result", None));
            }
            Ok(result.transcript)
        })();
        result.map_err(|error| companion_failure(error, lane))
    }
}

pub(super) fn run(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    audio: &Recording,
    cached: &mut Lane,
    pass: Pass,
) -> Answer<Value> {
    let Pass {
        companion,
        options,
        duration_ms,
        _permit,
    } = pass;
    // The worker may have begun its rest after repeated crashes while this job
    // waited. Then the companion's pass would be for nothing.
    cached.check_available(&state.runtime, &backend.lane_id(&entry.id))?;
    let companion_id = companion.id.clone();
    let timing = companion.transcribe(state, audio, cached, &backend.lane_id(&entry.id))?;
    #[cfg(test)]
    if !timing.no_speech {
        // The published media conformance tests script complete results,
        // including results larger than the real decoder's token budget.
        let run = state.runtime.media.runner.lock().unwrap().clone();
        if let Some(run) = run {
            return checked_output(run(&backend.lane_id(&entry.id), &audio.wav)?);
        }
    }
    let (mut output, language) = if timing.no_speech {
        (
            TranscribeOutput::new(String::new(), Vec::new(), true),
            options.language,
        )
    } else {
        let lane = backend.lane_id(&entry.id);
        let parsed = transcribe(state, entry, backend, audio, cached, &options, &lane)?;
        if parsed.text.trim().is_empty() {
            // Parakeet heard speech. An empty ASR continuation is a failure,
            // not a silence verdict or permission to serve Parakeet's text.
            return Err(fault("engine_empty_result", None));
        }
        let words = qwen::align_words(&parsed.text, &timing.words, duration_ms)
            .map_err(|_| companion_failure(fault("engine_empty_result", None), &companion_id))?
            .into_iter()
            .map(|w| Word::new(w.word, w.start_ms as u64, w.end_ms as u64))
            .collect();
        (
            TranscribeOutput::new(parsed.text, words, false),
            parsed.language,
        )
    };
    if let Some(language) = language {
        output = output.with_language(language);
    }
    if let Some(applied) = options.bias_applied {
        output = output.with_bias_applied(applied);
    }
    checked_output(serde_json::to_value(output).map_err(internal)?)
}

pub(super) fn observe(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    mut cached: tokio::sync::OwnedMutexGuard<Lane>,
    command: catalog::qwen_asr::host::ObservationCommand,
    duration: u64,
) -> Answer<Value> {
    let lane = backend.lane_id(&entry.id);
    let failed = |error| engine_fault(&state.runtime, &lane, error);
    if matches!(command, catalog::qwen_asr::host::ObservationCommand::Load) {
        ensure_asr(state, entry, backend, &mut cached).map_err(failed)?;
    } else if cached.asr.is_none() {
        return Err(fault("model_not_loaded", None));
    }
    cached
        .asr
        .as_mut()
        .expect("loaded ASR host")
        .observe(command, duration)
        .map_err(failed)
}

/// Loads the lane's engine through its self-check unless one is cached that
/// passed the current one.
fn ensure_asr(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    cached: &mut Lane,
) -> Result<(), WireOperationError> {
    let lane = catalog_transcribe_lane(entry, backend)?;
    let (check, _) = transcribe_self_check::key(state, &lane)?;
    cached.retire_outdated(&state.runtime, &backend.lane_id(&entry.id), &check);
    if cached.asr.is_some() {
        return Ok(());
    }
    let load = || {
        #[cfg(test)]
        {
            let loader = state.runtime.media.asr_loader.lock().unwrap().clone();
            if let Some(loader) = loader {
                return loader();
            }
        }
        catalog::qwen_asr::ensure_host(state, entry, backend)
    };
    cached.asr = Some(cached.finish_load(state, entry, backend, check, load())?);
    Ok(())
}

/// Runs the lane's self-check if it is still needed: a recording may have
/// loaded the engine, and so checked it, while this waited for the lane.
pub(super) fn revalidate(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    cached: &mut Lane,
) -> Result<(), WireOperationError> {
    if cached.asr.is_some() {
        return ensure_asr(state, entry, backend, cached);
    }
    if catalog_self_check_projection(state, entry, backend)?["state"] == "passed" {
        return Ok(());
    }
    ensure_asr(state, entry, backend, cached)?;
    // Nobody asked for this large model yet, so it doesn't stay in memory.
    cached.release(&state.runtime, &backend.lane_id(&entry.id));
    Ok(())
}

fn transcribe(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    audio: &Recording,
    cached: &mut Lane,
    options: &Options,
    lane: &str,
) -> Answer<qwen::ParsedTranscript> {
    pair::with_room(
        || transcribe_once(state, entry, backend, audio, cached, options, lane),
        || {
            residency::companion_lane(&state.runtime, backend)
                .is_some_and(|resting| pair::unload_resting(state, &resting))
        },
    )
}

fn transcribe_once(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    audio: &Recording,
    cached: &mut Lane,
    options: &Options,
    lane: &str,
) -> Answer<qwen::ParsedTranscript> {
    let error = |e: WireOperationError| {
        if e.details
            .as_ref()
            .is_some_and(|d| d["reason"] == "decode_limit_reached")
        {
            fault("decode_limit_reached", None)
        } else {
            engine_fault(&state.runtime, lane, e)
        }
    };
    #[cfg(test)]
    {
        let engine = state.runtime.media.asr_engine.lock().unwrap().clone();
        if let Some(engine) = engine {
            return host::transcribe_samples(
                audio.samples_16khz(),
                &options.terms,
                options.language.as_deref(),
                qwen::Tokenizer::pinned(),
                |request| engine(lane, request),
            )
            .map_err(error);
        }
    }
    ensure_asr(state, entry, backend, cached).map_err(error)?;
    let host = cached.asr.as_mut().expect("loaded Qwen3-ASR host");
    host.transcribe_samples(
        audio.samples_16khz(),
        &options.terms,
        options.language.as_deref(),
        lane,
    )
    .map_err(error)
}
