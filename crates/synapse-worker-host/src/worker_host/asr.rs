use std::collections::BTreeMap;

use synapse_core::{
    decode_asr_tokens_frame, encode_f32_frame, AsrAudioSpan, AsrTokenFrame, LoadedModel,
    WorkerRequest, WorkerResponse, ASR_ENCODER_WIDTH, QWEN3_ASR_FORMAT,
};

use super::{liveness::TranscribeFrames, WorkerEngine, WorkerHost, WorkerHostError};
use crate::exchange::ProgressTiming;

const REVISION: &str = "asr_revision";

fn refusal(code: &str, msg: &str) -> WorkerHostError {
    WorkerHostError::WorkerErr {
        code: code.into(),
        msg: msg.into(),
    }
}

pub(super) fn validate_load_envelope(
    config: &BTreeMap<String, String>,
    max_frame: u32,
) -> Result<(), WorkerHostError> {
    if config
        .get(REVISION)
        .is_none_or(|value| value.trim().is_empty())
    {
        return Err(refusal(
            "asr_profile_invalid",
            "missing pinned asr_revision",
        ));
    }
    let tokens = config
        .get("max_duration_ms")
        .and_then(|ms| ms.parse::<u64>().ok())
        .and_then(|ms| ms.checked_mul(16))
        .map(synapse_speech::qwen::mel_frames)
        .filter(|&frames| frames > 0)
        .map(synapse_speech::qwen::audio_tokens)
        .ok_or_else(|| refusal("asr_profile_invalid", "invalid ASR max_duration_ms"))?;
    if tokens
        .checked_mul((ASR_ENCODER_WIDTH * 4) as u64)
        .is_none_or(|bytes| bytes > u64::from(max_frame))
    {
        return Err(refusal(
            "asr_frame_limit",
            "largest ASR_ENCODER_OUTPUT exceeds negotiated max_frame",
        ));
    }
    Ok(())
}

pub(super) fn validate_loaded(
    config: &BTreeMap<String, String>,
    actual: Option<&str>,
) -> Result<(), WorkerHostError> {
    if actual.is_none_or(|rev| {
        rev.trim().is_empty() || config.get(REVISION).map(String::as_str) != Some(rev)
    }) {
        return Err(refusal(
            "asr_revision_mismatch",
            "LOADED asr_revision differs from the profile",
        ));
    }
    Ok(())
}

pub struct AsrTranscribeInput<'a> {
    pub mel: &'a [f32],
    pub mel_frames: usize,
    pub valid_mel_frames: usize,
    pub observe: bool,
    pub prompt_ids: Vec<u32>,
    pub span: AsrAudioSpan,
    pub max_new_tokens: usize,
    pub forced_ids: Option<Vec<u32>>,
}

#[derive(Debug)]
pub struct AsrTranscription {
    pub tokens: AsrTokenFrame,
    /// Exact worker bytes, retained for certification hashing.
    pub encoder_output: Option<Vec<u8>>,
    pub progress_timing: ProgressTiming,
    pub peak_device_memory_bytes: Option<u64>,
}

impl WorkerHost {
    async fn asr_transcribe(
        &mut self,
        model: &LoadedModel,
        input: AsrTranscribeInput<'_>,
    ) -> Result<AsrTranscription, WorkerHostError> {
        let loaded = self
            .loaded_models
            .get(&model.model_id)
            .ok_or_else(|| refusal("model_not_loaded", "unknown ASR model"))?;
        if loaded.artifact.format != QWEN3_ASR_FORMAT {
            return Err(refusal(
                synapse_core::ERR_MODEL_UNSUPPORTED,
                "ASR_TRANSCRIBE requires a Qwen3-ASR LOAD",
            ));
        }
        // A model reference exists only after revision validation, including
        // when a replacement connection reloads the same stable host handle.
        let (model_ref, crash_key) = self.ensure_worker_model(model).await?;
        let request = WorkerRequest::AsrTranscribe {
            req_id: self.next_req_id("asr-transcribe"),
            model_ref,
            mel_frames: input.mel_frames,
            valid_mel_frames: input.valid_mel_frames,
            observe: input.observe,
            prompt_ids: input.prompt_ids,
            span: input.span,
            max_new_tokens: input.max_new_tokens,
            forced_ids: input.forced_ids,
        };
        let mut frames = TranscribeFrames::default();
        let response = self
            .send_request_collect(
                request,
                Some(encode_f32_frame(input.mel)),
                Some(&mut frames),
            )
            .await;
        match response {
            Ok((
                WorkerResponse::AsrTokens {
                    count,
                    observe,
                    peak_device_memory_bytes,
                    ..
                },
                Some(raw),
            )) => {
                let tokens = decode_asr_tokens_frame(&raw, count, observe)
                    .map_err(|error| WorkerHostError::Protocol(error.to_string()))?;
                self.crashes().strikes.remove(&crash_key);
                Ok(AsrTranscription {
                    tokens,
                    encoder_output: frames.parts.pop().map(|(_, raw)| raw),
                    progress_timing: frames.timing,
                    peak_device_memory_bytes,
                })
            }
            Ok((response @ WorkerResponse::Err { .. }, _)) => {
                if let Some(refusal) = self.speech_memory_refusal(&response) {
                    return Err(refusal);
                }
                let WorkerResponse::Err { code, msg, .. } = response else {
                    unreachable!()
                };
                Err(WorkerHostError::WorkerErr { code, msg })
            }
            Ok(_) => Err(WorkerHostError::Protocol(
                "missing terminal ASR_TOKENS".into(),
            )),
            Err(error @ WorkerHostError::EngineCrashed { .. }) => {
                self.record_crash_and_maybe_restart(crash_key).await;
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
}

impl WorkerEngine {
    pub fn asr_residency(
        &self,
        model: &LoadedModel,
    ) -> Result<Option<synapse_core::worker_protocol::AsrResidency>, WorkerHostError> {
        Ok(self
            .lock_host()?
            .loaded_models
            .get(&model.model_id)
            .and_then(|loaded| loaded.asr_residency))
    }

    /// Run Qwen3-ASR using a handle negotiated by `load_transcribe`.
    pub fn asr_transcribe_with_frames(
        &self,
        model: &LoadedModel,
        input: AsrTranscribeInput<'_>,
    ) -> Result<AsrTranscription, WorkerHostError> {
        self.runtime()
            .block_on(self.lock_host()?.asr_transcribe(model, input))
    }
}

#[cfg(all(test, unix))]
#[path = "asr_tests.rs"]
mod tests;
