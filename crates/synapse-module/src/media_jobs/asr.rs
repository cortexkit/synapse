//! Qwen3-ASR decides what was said. The same-backend Parakeet lane can add
//! timing without changing the text, language, or silence verdict.
use super::*;
#[cfg(test)]
use catalog::qwen_asr::host;
use cortexkit_role_media::{
    bias::{BiasApplied, BiasLimit, BiasUnit},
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

pub(super) struct Options {
    terms: Vec<String>,
    bias_applied: Option<BiasApplied>,
    language: Option<String>,
    words: bool,
}

impl Options {
    pub(super) fn new(input: &TranscribeInput) -> Answer<Self> {
        let language = input.language.clone();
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
            words: input.words.unwrap_or(false),
        })
    }
}

pub(super) struct Pass<'a> {
    pub state: &'a Arc<ModuleState>,
    pub entry: &'a catalog::CatalogEntry,
    pub backend: &'a catalog::CatalogBackend,
    pub audio: &'a Recording,
    pub job: &'a str,
}

fn companion_failure(mut error: Fault, id: &str) -> Fault {
    error.0["detail"]["companion_lane_id"] = json!(id);
    error
}

impl Pass<'_> {
    fn words(
        &self,
        parsed: &qwen::ParsedTranscript,
        duration_ms: f64,
        text: &mut Lane,
        text_lane: &str,
    ) -> Answer<Vec<Word>> {
        let Self {
            state,
            backend,
            audio,
            job,
            ..
        } = *self;
        if parsed.text.is_empty() {
            return Err(fault("no_speech", None));
        }
        let language = parsed
            .language
            .as_deref()
            .ok_or_else(|| fault("language_unknown", None))?;
        let (entry, backend) = resolve_companion(&state.runtime, backend)?;
        let id = backend.lane_id(&entry.id);
        if !knows_language(entry, language) {
            return Err(companion_failure(
                fault("language_not_supported", None),
                &id,
            ));
        }
        let (_guard, _lease) = {
            let _disk = state.runtime.catalog_disk.lock().expect("catalog disk");
            guard_installed(state, entry, backend, &id)
        }
        .map_err(|error| companion_failure(error, &id))?;
        // A recording that asked for words can wait for timing. Do not keep
        // Qwen3-ASR's execution slot while waiting for the Parakeet lane.
        let (mut cached, permit) = tokio::runtime::Handle::current()
            .block_on(async {
                let cached = wait_while_active(
                    state,
                    job,
                    "running",
                    lane_cache(&state.runtime, &id).lock_owned(),
                )
                .await?;
                let permit = wait_while_active(state, job, "running", speech_permit(state)).await?;
                Some((cached, permit))
            })
            .ok_or_else(|| fault("job_not_active", None))?;
        let _permit = permit?;
        let timing = (|| {
            check_self_check(state, entry, backend)?;
            cached.check_waited(&state.runtime, &id)?;
            parakeet::Pass {
                state,
                entry,
                backend,
                id: &id,
            }
            .serving(audio, &mut cached, job, Some((text, text_lane)))
        })();
        residency::finished(state, id.clone());
        let timing = timing.map_err(|error| companion_failure(error, &id))?;
        if timing.no_speech {
            return Err(companion_failure(fault("companion_no_speech", None), &id));
        }
        if timing.words.is_empty() {
            return Err(companion_failure(fault("engine_empty_result", None), &id));
        }
        Ok(qwen::align_words(&parsed.text, &timing.words, duration_ms)
            .map_err(|_| companion_failure(fault("invalid_word_timing", None), &id))?
            .into_iter()
            .map(|w| Word::new(w.word, w.start_ms as u64, w.end_ms as u64))
            .collect())
    }

    pub(super) fn run(
        self,
        cached: &mut Lane,
        options: Options,
        duration_ms: f64,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) -> Answer<Value> {
        let Self {
            state,
            entry,
            backend,
            audio,
            ..
        } = self;
        let lane = backend.lane_id(&entry.id);
        cached.check_waited(&state.runtime, &lane)?;
        #[cfg(test)]
        {
            // The conformance tests script complete results, including results
            // larger than the real decoder's token budget.
            let run = state.runtime.media.runner.lock().unwrap().clone();
            if let Some(run) = run {
                return checked_output(run(&lane, &audio.wav)?);
            }
        }
        let parsed = transcribe(state, entry, backend, audio, cached, &options, &lane)?;
        drop(permit);
        if let Some(code) = &parsed.language {
            if !knows_language(entry, code) {
                return Err(language_failure(code));
            }
            if parsed.text.is_empty() {
                return Err(fault("engine_empty_result", None));
            }
        }
        let mut words = Vec::new();
        if options.words {
            match self.words(&parsed, duration_ms, cached, &lane) {
                Ok(timed) => words = timed,
                Err(reason) => tracing::info!(target: "media", lane_id = %lane,
                    code = %reason.0["code"], detail = %reason.0["detail"], "word times unavailable"),
            }
        }
        let no_speech = parsed.text.is_empty();
        let mut output = TranscribeOutput::new(parsed.text, words, no_speech);
        if let Some(language) = parsed.language {
            output = output.with_language(language);
        }
        if let Some(applied) = options.bias_applied {
            output = output.with_bias_applied(applied);
        }
        checked_output(serde_json::to_value(output).map_err(internal)?)
    }
}

fn language_failure(code: &str) -> Fault {
    let mut error = fault("language_not_supported", None);
    let name = qwen::language_name(code).unwrap_or(code);
    error.0["message"] = json!(format!(
        "The recording is in {name} ({code}), which this model isn't tested for."
    ));
    error.0["detail"]["language"] = json!(code);
    error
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
        ensure_asr(state, entry, backend, &mut cached, false).map_err(failed)?;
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
pub(super) fn ensure_asr(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    cached: &mut Lane,
    background: bool,
) -> Result<(), WireOperationError> {
    let lane = catalog_transcribe_lane(entry, backend)?;
    let (check, _) = transcribe_self_check::key(state, &lane)?;
    cached.retire_outdated(&state.runtime, &backend.lane_id(&entry.id), &check);
    if cached.asr.is_some() && !background {
        return Ok(());
    }
    let existing = cached.asr.take();
    let load = || {
        #[cfg(test)]
        {
            let loader = state.runtime.media.asr_loader.lock().unwrap().clone();
            if let Some(loader) = loader {
                return existing.map_or_else(|| loader(), Ok);
            }
        }
        if background {
            catalog::qwen_asr::host::ensure_host_with(state, entry, backend, existing, true)
        } else {
            catalog::qwen_asr::ensure_host(state, entry, backend)
        }
    };
    cached.asr = Some(cached.finish_load(state, entry, backend, check, load())?);
    Ok(())
}

/// Does what the next recording would otherwise wait for besides the model: the
/// first use after a program start builds the word-piece table, and a list of names
/// stands before the sound.
pub(super) fn read_ahead(cached: &mut Lane) -> Result<(), WireOperationError> {
    let Some(host) = &mut cached.asr else {
        return Ok(());
    };
    qwen::Tokenizer::pinned();
    if cached.names.is_empty() {
        return Ok(());
    }
    host.read_ahead(&cached.names)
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
    ensure_asr(state, entry, backend, cached, false).map_err(error)?;
    if !options.terms.is_empty() {
        cached.names.clone_from(&options.terms);
    }
    let host = cached.asr.as_mut().expect("loaded Qwen3-ASR host");
    host.transcribe_samples(
        audio.samples_16khz(),
        &options.terms,
        options.language.as_deref(),
        lane,
    )
    .map_err(error)
}
