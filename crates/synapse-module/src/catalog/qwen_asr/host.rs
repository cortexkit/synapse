//! Catalog-installed ASR artifacts and quiet direct first-load verification.

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use cortexkit_role_media::bias::{Bias, BiasTerm};
use sha2::{Digest, Sha256};
use synapse_certify::self_check::qwen_asr as reference;
use synapse_core::{
    AsrAudioSpan, AsrTranscribeRequest, LoadedModel, RuntimeConfig, ValidatedArtifact,
    QWEN3_ASR_FORMAT,
};
use synapse_quant::{io_cause, q8asr::load_verified_asr_artifacts, ArtifactError};
use synapse_speech::qwen::{self, Frontend, PromptRequest, Tokenizer};
use synapse_worker_host::worker_host::{AsrTranscribeInput, WorkerEngine, WorkerHostError};

use super::{
    super::{
        package::{assemble_source_package, PackageDigests},
        CatalogFile,
    },
    CatalogBackend, CatalogEntry,
};
#[path = "observation.rs"]
mod observation;
use crate::{
    artifact_invalid_error, catalog_disk,
    catalog_readiness::tell_checked_files,
    catalog_runtime::{
        catalog_transcribe_lane, catalog_wire_error, validate_catalog_lane_fingerprint,
    },
    conversion_write_error, hash_model_file, io_to_load_error, media_jobs,
    resolve_worker_binary_sibling, sha256_hex, store, transcribe_self_check,
    transient_model_load_error, verified_catalog_file_digest, verified_derived_file_digest,
    worker_binary_env_var, worker_runtime_dir_env_var, ModuleState, WireOperationError,
    QWEN_ASR_DERIVED,
};
pub(crate) use observation::Command as ObservationCommand;

pub(crate) struct Host {
    backend: Backend,
    observation: observation::Buffers,
}

enum Backend {
    #[cfg(target_os = "macos")]
    Metal(crate::transcribe_host::MetalAsrTranscribeHost),
    Worker(WorkerEngine, LoadedModel),
}

pub(crate) fn ensure_host(
    state: &ModuleState,
    entry: &CatalogEntry,
    backend: &CatalogBackend,
) -> Result<Host, WireOperationError> {
    ensure_host_with(state, entry, backend, None, false)
}

pub(crate) fn ensure_host_with(
    state: &ModuleState,
    entry: &CatalogEntry,
    backend: &CatalogBackend,
    cached: Option<Host>,
    background: bool,
) -> Result<Host, WireOperationError> {
    let lane = catalog_transcribe_lane(entry, backend)?;
    media_jobs::track_load(&state.runtime, &backend.lane_id(&entry.id), || {
        let load = || {
            if let Some(host) = cached {
                return Ok(host);
            }
            // The load lease protects artifact reads without holding the disk lock.
            let (install, _lease) = catalog_disk::begin_catalog_load(state, entry, backend)?;
            let digests = InstallDigests {
                state,
                install: &install,
            };
            Host::load(state, entry, backend, &digests)
        };
        let check =
            |host: &mut Host, cases: &[reference::Case], phase: &mut dyn FnMut(&'static str)| {
                phase("self_check");
                check_cases(Tokenizer::pinned(), cases, |request| {
                    host.backend.transcribe(request, None)
                })
            };
        if background {
            transcribe_self_check::ensure_direct_measured(
                state,
                &lane,
                reference::load,
                load,
                |_| {},
                |host, cases, phase| check(host, cases, phase),
                |host| media_jobs::speed::while_installed(state, entry, backend, || host.measure()),
            )
        } else {
            transcribe_self_check::ensure_direct(
                state,
                &lane,
                reference::load,
                load,
                |_| {},
                |host, cases, phase| check(host, cases, phase),
            )
        }
    })
}

/// Digests of the files behind an install, taken from the store's record of
/// checked files while a file is unchanged.
struct InstallDigests<'a> {
    state: &'a ModuleState,
    install: &'a store::CatalogInstallRecord,
}

impl InstallDigests<'_> {
    fn built(
        &self,
        name: &str,
        expected: &str,
        path: &Path,
        hash: impl FnOnce(&Path) -> std::io::Result<String>,
    ) -> Result<Option<String>, WireOperationError> {
        verified_derived_file_digest(&self.state.store, self.install, name, expected, path, hash)
    }

    /// For the two weight files converted from the source package.
    fn converted(&self, path: &Path, expected: &str) -> anyhow::Result<String> {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        // What is missing or can't be read has no digest and matches no pin.
        let read = |path: &Path| Ok(hash_model_file(path).unwrap_or_default());
        self.built(&format!("converted/{name}"), expected, path, read)
            .map(Option::unwrap_or_default)
            // Typed as a file's error: it says nothing about the model.
            .map_err(|error| std::io::Error::other(error.message).into())
    }
}

impl PackageDigests for InstallDigests<'_> {
    fn downloaded(
        &self,
        file: &CatalogFile,
        path: &Path,
    ) -> Result<Option<String>, WireOperationError> {
        verified_catalog_file_digest(
            &self.state.store,
            self.install,
            &file.path,
            &file.sha256,
            path,
            hash_model_file,
        )
    }

    fn copied(
        &self,
        file: &CatalogFile,
        path: &Path,
    ) -> Result<Option<String>, WireOperationError> {
        let name = format!("package/{}", file.path);
        self.built(&name, &file.sha256, path, hash_model_file)
    }
}

impl Host {
    fn load(
        state: &ModuleState,
        entry: &CatalogEntry,
        backend: &CatalogBackend,
        digests: &InstallDigests<'_>,
    ) -> Result<Self, WireOperationError> {
        let declaration = backend
            .asr
            .as_ref()
            .ok_or_else(|| artifact_invalid_error("missing Qwen3-ASR declaration"))?;
        validate_catalog_lane_fingerprint(entry, backend, &declaration.fingerprint(backend))?;
        // One load of this model at a time from here until its weights are
        // converted; the CUDA and Vulkan lanes write the same files.
        let preparation = catalog_disk::catalog_preparation_lock(&state.runtime, &entry.id);
        let preparing = catalog_disk::hold_preparation(&preparation);
        let source = &assemble_source_package(entry, backend, &state.model_cache, digests)?;
        let cache = state.model_cache.root().join(QWEN_ASR_DERIVED);
        let backend = if backend.backend == "metal" {
            #[cfg(target_os = "macos")]
            {
                // This boundary checks both derived weights before the Metal engine opens them.
                Backend::Metal(
                    crate::transcribe_host::MetalAsrTranscribeHost::load(
                        source,
                        &cache,
                        &backend.lane_id(&entry.id),
                        declaration.resident_device.bound_bytes,
                        &|path, expected| digests.converted(path, expected),
                    )
                    .map_err(metal_error)?,
                )
            }
            #[cfg(not(target_os = "macos"))]
            return Err(artifact_invalid_error("the Metal ASR lane requires macOS"));
        } else {
            let verified = load_verified_asr_artifacts(source, &cache, &|path, expected| {
                digests.converted(path, expected)
            })
            .map_err(derivation_error)?;
            let directory =
                verified.q8.object_path.parent().ok_or_else(|| {
                    artifact_invalid_error("Qwen3-ASR artifact directory missing")
                })?;
            let lineage = &verified.q8.metadata_path;
            let digest = hash_model_file(lineage)
                .map_err(|error| io_to_load_error("read", lineage, &error))?;
            if Some(digest.as_str()) != declaration.lineage_digest.strip_prefix("sha256:") {
                // The next load makes a missing one again, together with the weights.
                let _ = fs::remove_file(lineage);
                return Err(poisoned("Qwen3-ASR tensor lineage differs from its pin"));
            }
            let bytes =
                serde_json::to_vec(&declaration.load_manifest()).expect("typed ASR manifest");
            let digest = sha256_hex(&bytes);
            let manifest = directory.join(format!("load-{digest}.json"));
            if fs::read(&manifest).ok().as_deref() != Some(bytes.as_slice()) {
                // Publish atomically: a different ASR lane can reload the same
                // immutable manifest if its worker connection is replaced.
                let staging = directory.join(format!(".load-{}.tmp", std::process::id()));
                let published =
                    fs::write(&staging, &bytes).and_then(|_| fs::rename(&staging, &manifest));
                if let Err(error) = published {
                    let _ = fs::remove_file(staging);
                    return Err(crate::conversion_write_error_for_model(
                        &error,
                        entry.into(),
                    ));
                }
            }
            drop(preparing);
            let lane = backend.lane_id(&entry.id);
            let binary = std::env::var_os(worker_binary_env_var(&backend.engine))
                .map(Into::into)
                .or_else(|| resolve_worker_binary_sibling(&backend.engine))
                .ok_or_else(|| {
                    crashed("Qwen3-ASR worker binary unavailable")
                        .because(crate::causes::engine_part_missing())
                })?;
            let runtime_dir = std::env::var_os(worker_runtime_dir_env_var(&backend.engine))
                .map(Into::into)
                .unwrap_or_else(synapse_core::default_worker_runtime_dir);
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let mut config = media_jobs::worker_config(&state.runtime, &lane, binary, runtime_dir);
            config.worker_id = format!("synapse-{lane}-{}", NEXT.fetch_add(1, Ordering::Relaxed));
            let worker = WorkerEngine::new(config).map_err(worker_error)?;
            let mut spec = RuntimeConfig {
                values: BTreeMap::from([
                    (
                        "artifact_path".into(),
                        manifest.to_string_lossy().into_owned(),
                    ),
                    (
                        "profile".into(),
                        backend.profile.clone().expect("ASR profile"),
                    ),
                    ("operation".into(), "transcribe".into()),
                    ("asr_revision".into(), declaration.revision.clone()),
                    (
                        synapse_core::ASR_RESIDENT_BOUND_BYTES.into(),
                        declaration.resident_device.bound_bytes.to_string(),
                    ),
                    (
                        "max_duration_ms".into(),
                        backend
                            .effective_max_duration_ms()
                            .expect("ASR duration")
                            .to_string(),
                    ),
                ]),
            };
            tell_checked_files(state, entry, backend, &mut spec);
            let artifact = ValidatedArtifact {
                format: QWEN3_ASR_FORMAT.into(),
                digest: format!("sha256:{digest}"),
            };
            let loaded = worker
                .load_transcribe(&artifact, &spec)
                .map_err(worker_error)?;
            Backend::Worker(worker, loaded)
        };
        Ok(Self {
            backend,
            observation: observation::Buffers::default(),
        })
    }

    #[cfg(all(test, unix))]
    pub(crate) fn worker_for_test(worker: WorkerEngine, loaded: LoadedModel) -> Self {
        Self {
            backend: Backend::Worker(worker, loaded),
            observation: observation::Buffers::default(),
        }
    }

    pub(crate) fn transcribe_samples(
        &mut self,
        samples_16khz: &[f32],
        terms: &[String],
        language: Option<&str>,
        lane: &str,
    ) -> Result<qwen::ParsedTranscript, WireOperationError> {
        transcribe_samples(
            samples_16khz,
            terms,
            language,
            Tokenizer::pinned(),
            |request| self.backend.transcribe(request, Some(lane)),
        )
    }

    /// Calculates what a recording with these names begins with, so that it
    /// waits only for its own sound. Engines in a worker don't do this.
    pub(crate) fn read_ahead(&mut self, terms: &[String]) -> Result<(), WireOperationError> {
        match &mut self.backend {
            #[cfg(target_os = "macos")]
            Backend::Metal(engine) => {
                let terms = terms.iter().map(String::as_str).collect::<Vec<_>>();
                let prompt = Tokenizer::pinned()
                    .render(PromptRequest {
                        terms: &terms,
                        prompt: None,
                        language: None,
                        audio_tokens: 1,
                        bias_limit: usize::MAX,
                    })
                    .map_err(|error| artifact_invalid_error(error.to_string()))?;
                engine
                    .read_ahead(&prompt.ids[..prompt.span.start])
                    .map_err(metal_error)
            }
            Backend::Worker(..) => {
                let _ = terms;
                Ok(())
            }
        }
    }

    fn measure(&mut self) -> Option<Duration> {
        let samples = transcribe_self_check::measurement_pcm();
        let tokenizer = Tokenizer::pinned();
        let token = *tokenizer.encode(" the").ok()?.first()?;
        // Repeated audio can make free decoding loop. A minute of speech costs
        // about 200 generated tokens, so keep the decoder work reproducible.
        let ids = [token; 200];
        transcribe_self_check::measure_second_run(|| {
            let features = Frontend::new()
                .process_samples(&samples)
                .map_err(|error| artifact_invalid_error(error.to_string()))?;
            let prompt = tokenizer
                .render(PromptRequest {
                    terms: &[],
                    prompt: None,
                    language: None,
                    audio_tokens: features.audio_tokens,
                    bias_limit: 0,
                })
                .map_err(|error| artifact_invalid_error(error.to_string()))?;
            self.backend
                .transcribe(
                    AsrTranscribeRequest {
                        mel: &features.values,
                        mel_frames: features.mel_frames,
                        valid_mel_frames: features.valid_mel_frames,
                        prompt_ids: &prompt.ids,
                        span: AsrAudioSpan {
                            start: prompt.span.start,
                            len: prompt.span.len,
                        },
                        // The engines predict one token after the last forced one.
                        max_new_tokens: ids.len() + 1,
                        observe: true,
                        forced_ids: Some(&ids),
                    },
                    None,
                )
                .map(|_| ())
        })
    }

    pub(crate) fn unload(&mut self) -> Result<(), WireOperationError> {
        match &mut self.backend {
            Backend::Worker(worker, _) => worker
                .shutdown_for_pause()
                .map_err(|error| transient_model_load_error(error.to_string())),
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => Ok(()), // The in-process engine retires on drop.
        }
    }
}

pub(crate) fn transcribe_samples(
    samples_16khz: &[f32],
    terms: &[String],
    language: Option<&str>,
    tokenizer: &Tokenizer,
    transcribe: impl FnOnce(AsrTranscribeRequest<'_>) -> Result<Vec<u32>, WireOperationError>,
) -> Result<qwen::ParsedTranscript, WireOperationError> {
    let invalid = |error: synapse_speech::Error| artifact_invalid_error(error.to_string());
    let features = Frontend::new()
        .process_samples(samples_16khz)
        .map_err(invalid)?;
    let terms = terms.iter().map(String::as_str).collect::<Vec<_>>();
    let prompt = tokenizer
        .render(PromptRequest {
            terms: &terms,
            prompt: None,
            language,
            audio_tokens: features.audio_tokens,
            bias_limit: usize::MAX,
        })
        .map_err(invalid)?;
    let cap = generation_cap(features.samples_16khz);
    let ids = transcribe(AsrTranscribeRequest {
        mel: &features.values,
        mel_frames: features.mel_frames,
        valid_mel_frames: features.valid_mel_frames,
        prompt_ids: &prompt.ids,
        span: AsrAudioSpan {
            start: prompt.span.start,
            len: prompt.span.len,
        },
        max_new_tokens: cap,
        observe: false,
        forced_ids: None,
    })?;
    if !reference::stopped(&ids, cap) {
        return Err(decode_limit());
    }
    tokenizer
        .parse(&ids, language)
        .map_err(|error| crashed(error.to_string()))
}

fn generation_cap(samples_16khz: usize) -> usize {
    64 + (25 * samples_16khz).div_ceil(16_000)
}

impl Backend {
    fn transcribe(
        &mut self,
        request: AsrTranscribeRequest<'_>,
        lane: Option<&str>,
    ) -> Result<Vec<u32>, WireOperationError> {
        match self {
            #[cfg(target_os = "macos")]
            Self::Metal(engine) => engine
                .transcribe_prepared(request, |progress| {
                    if let Some(lane) = lane {
                        tracing::trace!(target: "media", lane_id = lane, ?progress, "speech engine progress");
                    }
                    Ok(())
                })
                .map(|out| out.tokens.ids)
                .map_err(metal_error),
            Self::Worker(engine, loaded) => engine
                .asr_transcribe_with_frames(
                    loaded,
                    AsrTranscribeInput {
                        mel: request.mel,
                        mel_frames: request.mel_frames,
                        valid_mel_frames: request.valid_mel_frames,
                        observe: request.observe,
                        prompt_ids: request.prompt_ids.to_vec(),
                        span: request.span,
                        max_new_tokens: request.max_new_tokens,
                        forced_ids: request.forced_ids.map(<[u32]>::to_vec),
                    },
                )
                .map(|out| {
                    if let Some(lane) = lane {
                        tracing::trace!(target: "media", lane_id = lane, longest_progress_interval_ms = out.progress_timing.longest_ms(), "speech engine progress summary");
                    }
                    out.tokens.ids
                })
                .map_err(worker_error),
        }
    }
}

fn poisoned(message: &str) -> WireOperationError {
    catalog_wire_error(
        "artifact_invalid",
        serde_json::json!({"reason":"artifact_poisoned"}),
        message,
    )
}

/// The engine died, failed in its work or answered nonsense. `model_loading`
/// would tell the caller to wait for something that isn't on its way.
fn crashed(message: impl Into<String>) -> WireOperationError {
    WireOperationError::from_stable(
        synapse_core::StableError::engine_crashed(Some(1000)),
        message,
    )
}

fn decode_limit() -> WireOperationError {
    catalog_wire_error(
        "artifact_invalid",
        serde_json::json!({"reason":"decode_limit_reached"}),
        "Qwen3-ASR did not stop within the generation cap",
    )
}

/// Why the weights for a worker could not be prepared.
pub(crate) fn derivation_error(error: anyhow::Error) -> WireOperationError {
    if let Some(cause) = io_cause(&error) {
        return conversion_write_error(cause);
    }
    match error.downcast_ref::<ArtifactError>() {
        Some(ArtifactError::ArtifactPoisoned) => poisoned("derived weights differ from their pins"),
        None => artifact_invalid_error(error.to_string()),
    }
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn metal_error(error: synapse_core::AsrEngineError) -> WireOperationError {
    match error {
        synapse_core::AsrEngineError::Files(cause) => conversion_write_error(&cause),
        synapse_core::AsrEngineError::ArtifactPoisoned => {
            poisoned("derived weights differ from their pins")
        }
        synapse_core::AsrEngineError::DecodeLimitReached => decode_limit(),
        synapse_core::AsrEngineError::DeviceMemoryExhausted {
            needed_bytes,
            free_bytes,
        } => {
            let mut wire = WireOperationError::from_stable(
                synapse_core::StableError::engine_crashed(Some(
                    synapse_core::SPEECH_MEMORY_RETRY_AFTER_MS,
                )),
                error.to_string(),
            );
            wire.details = Some(
                serde_json::json!({"reason": "device_memory_exhausted", "needed_bytes": needed_bytes, "free_bytes": free_bytes}),
            );
            wire.because(crate::causes::memory_full(
                None,
                crate::causes::Memory::Computer,
            ))
        }
        _ => crashed(error.to_string()),
    }
}

fn worker_error(error: WorkerHostError) -> WireOperationError {
    match &error {
        WorkerHostError::DeviceMemoryExhausted { .. } => crate::worker_error::engine_error_to_wire(
            error.to_engine_error(synapse_core::EngineErrorStage::Inference),
        )
        .because(crate::causes::memory_full(
            None,
            crate::causes::Memory::Unspecified,
        )),
        WorkerHostError::EngineCrashed { stage, .. }
            if matches!(
                stage.as_str(),
                "transcribe" | "asr_transcribe" | "inference"
            ) =>
        {
            crashed(error.to_string()).because(crate::causes::work_crashed())
        }
        WorkerHostError::WorkerErr { code, .. } if code == "decode_limit_reached" => decode_limit(),
        _ => crashed(error.to_string()),
    }
}

fn check_cases(
    tokenizer: &Tokenizer,
    cases: &[reference::Case],
    mut transcribe: impl FnMut(AsrTranscribeRequest<'_>) -> Result<Vec<u32>, WireOperationError>,
) -> Result<(Duration, Option<String>), WireOperationError> {
    let start = Instant::now();
    let frontend = Frontend::new();
    for case in cases {
        let mismatch = |reason: &str| Ok((start.elapsed(), Some(format!("{}: {reason}", case.id))));
        let audio = synapse_speech::decode_wav(case.wav)
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        let samples = audio
            .samples_16khz()
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        let mut hash = Sha256::new();
        samples
            .iter()
            .for_each(|sample| hash.update(sample.to_le_bytes()));
        if format!("{:x}", hash.finalize()) != case.teacher.audio_sha256 {
            return mismatch("WAV samples differ from teacher input");
        }
        let features = frontend
            .process_samples(&samples)
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        let bias = Bias::new(
            case.terms
                .iter()
                .map(|term| BiasTerm::new(term.clone(), 1.0))
                .collect(),
        );
        let trimmed = qwen::trim_name_list(&bias)
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        if !trimmed.dropped.is_empty() {
            return mismatch("sealed name list exceeds the lane limit");
        }
        let terms = trimmed
            .kept
            .iter()
            .map(|term| term.text.as_str())
            .collect::<Vec<_>>();
        let prompt = tokenizer
            .render(PromptRequest {
                terms: &terms,
                prompt: None,
                language: case.language_hint.as_deref(),
                audio_tokens: features.audio_tokens,
                bias_limit: usize::MAX,
            })
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        let cap = generation_cap(features.samples_16khz);
        if prompt.ids != case.teacher.prompt_ids
            || prompt.span.start != case.teacher.span.start
            || prompt.span.len != case.teacher.span.len
            || cap != case.teacher.cap
        {
            return mismatch(
                "rendered prompt, audio span or generation cap differs from the teacher",
            );
        }
        let request = AsrTranscribeRequest {
            mel: &features.values,
            mel_frames: features.mel_frames,
            valid_mel_frames: features.valid_mel_frames,
            prompt_ids: &prompt.ids,
            span: AsrAudioSpan {
                start: prompt.span.start,
                len: prompt.span.len,
            },
            max_new_tokens: cap,
            observe: false,
            forced_ids: None,
        };
        let generated = match transcribe(request) {
            Ok(ids) => ids,
            Err(error)
                if error
                    .details
                    .as_ref()
                    .is_some_and(|d| d["reason"] == "decode_limit_reached") =>
            {
                return mismatch("engine reached the decode cap without stopping");
            }
            Err(error) => return Err(error),
        };
        if !reference::stopped(&generated, cap) {
            return mismatch("engine did not return a valid stopped continuation");
        }
        let Ok(parsed) = tokenizer.parse(&generated, case.language_hint.as_deref()) else {
            return mismatch("invalid generated transcript");
        };
        if case.near_silence {
            if reference::has_listed_name(&parsed.text, &case.terms) {
                return mismatch("engine emitted a listed name on near-silence");
            }
        } else if parsed.text != case.teacher.text
            || parsed.language.as_deref()
                != case
                    .teacher
                    .language
                    .as_deref()
                    .and_then(qwen::language_code)
        {
            return mismatch("parsed text or language differs from the reference");
        }
    }
    Ok((start.elapsed(), None))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_memory_admission_qwen_metal_maps_to_transient_wire_error() {
        let wire = metal_error(synapse_core::AsrEngineError::DeviceMemoryExhausted {
            needed_bytes: 42,
            free_bytes: 41,
        });
        assert_eq!(wire.code, "engine_crashed");
        assert_eq!(wire.retry_after_ms, Some(30_000));
        let mut details = wire.details.unwrap();
        crate::cause_baseline_tests::assert_causes(&details, &["memory_full"]);
        crate::cause_baseline_tests::strip_causes(&mut details);
        assert_eq!(
            details,
            serde_json::json!({"reason": "device_memory_exhausted", "needed_bytes": 42, "free_bytes": 41})
        );
    }

    #[test]
    fn catalog_qwen_asr_self_check_calls_the_direct_engine_for_all_three_cases() {
        let tokenizer = Tokenizer::pinned();
        let cases = reference::load().unwrap();
        let mut calls = 0;
        let (_, mismatch) = check_cases(tokenizer, &cases, |request| {
            assert!(!request.observe);
            assert!(request.forced_ids.is_none());
            assert_eq!(request.mel.len(), request.mel_frames * 128);
            calls += 1;
            Ok(match calls {
                1 => vec![11528, 6364, 151704, 58929, 558, 13, 151645],
                2 => vec![1519, 8788, 1105, 2176, 13, 151645],
                3 => vec![11528, 2240, 151704, 151645],
                _ => panic!("unexpected additional direct ASR call"),
            })
        })
        .unwrap();
        assert_eq!(mismatch, None);
        assert_eq!(calls, 3);
    }

    #[test]
    fn catalog_qwen_asr_self_check_refuses_name_on_near_silence() {
        let tokenizer = Tokenizer::pinned();
        let cases = reference::load().unwrap();
        let (_, mismatch) = check_cases(tokenizer, &cases[2..], |_| {
            let mut ids = vec![11528, 2240, 151704];
            ids.extend(tokenizer.encode("Sorval!").unwrap());
            ids.push(151645);
            Ok(ids)
        })
        .unwrap();
        assert_eq!(
            mismatch.as_deref(),
            Some("near-silence-00: engine emitted a listed name on near-silence")
        );
    }
}
