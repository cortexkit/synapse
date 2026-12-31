//! The loaded ASR host runs forced decoding and exchanges mel and encoder bytes
//! in bounded pages so a long clip does not exceed the RPC message limit.
use super::{worker_error, Backend, Host};
use crate::{artifact_invalid_error, WireOperationError};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::Deserialize;
use serde_json::{json, Value};
use synapse_core::{decode_f32_frame, AsrAudioSpan};

const PAGE: usize = 512 * 1024;

#[derive(Default)]
pub(super) struct Buffers {
    mel: Vec<u8>,
    encoder: Vec<u8>,
}

#[cfg(target_os = "macos")]
fn metal_request(
    engine: &mut crate::transcribe_host::MetalAsrTranscribeHost,
    request: synapse_core::AsrTranscribeRequest<'_>,
    measure: bool,
) -> Result<(synapse_core::AsrTranscribeOutput, u64), WireOperationError> {
    use synapse_engine_owned::qwen3_asr::MetalAsrEngine;

    let allocation = MetalAsrEngine::device_allocated_bytes;
    let mut peak = allocation();
    // Sample between progress points as well: encoder scratch can be released
    // before a completed layer group notifies the host.
    let (done, sampling) = std::sync::mpsc::channel::<()>();
    let sampler = measure.then(|| {
        std::thread::spawn(move || {
            let mut peak = allocation();
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                sampling.recv_timeout(std::time::Duration::from_millis(5))
            {
                peak = peak.max(allocation());
            }
            peak
        })
    });
    let out = engine.transcribe_prepared(request, |_| {
        peak = peak.max(allocation());
        Ok(())
    });
    drop(done);
    if let Some(sampler) = sampler {
        peak = peak.max(
            sampler
                .join()
                .map_err(|_| artifact_invalid_error("Metal allocation sampler failed"))?,
        );
    }
    Ok((out.map_err(super::metal_error)?, peak.max(allocation())))
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Command {
    Load,
    Prompt {
        terms: Vec<String>,
        audio_tokens: usize,
    },
    Mel {
        offset: usize,
        data: String,
    },
    Run {
        mel_frames: usize,
        valid_mel_frames: usize,
        prompt_ids: Vec<u32>,
        span: AsrAudioSpan,
        cap: usize,
        forced_ids: Option<Vec<u32>>,
        capture_encoder: bool,
    },
    Encoder {
        offset: usize,
    },
}

impl Host {
    pub(crate) fn observe(
        &mut self,
        command: Command,
        max_ms: u64,
    ) -> Result<Value, WireOperationError> {
        let fail = artifact_invalid_error;
        match command {
            Command::Load => {
                let residency = match &self.backend {
                    #[cfg(target_os = "macos")]
                    Backend::Metal(engine) => Some(engine.asr_residency()),
                    Backend::Worker(worker, model) => {
                        worker.asr_residency(model).map_err(worker_error)?
                    }
                };
                Ok(
                    json!({"residency":residency.ok_or_else(|| fail("ASR residency not observed"))?}),
                )
            }
            Command::Prompt {
                terms,
                audio_tokens,
            } => {
                use synapse_speech::qwen;
                if terms.len() != qwen::NAME_LIST_LIMIT
                    || terms
                        .iter()
                        .any(|t| t.is_empty() || t.chars().count() > 256)
                    || audio_tokens as u64 != qwen::audio_tokens(qwen::mel_frames(max_ms * 16))
                {
                    return Err(fail(
                        "ASR peak requires a full serving list and the lane's maximum duration",
                    ));
                }
                let terms = terms.iter().map(String::as_str).collect::<Vec<_>>();
                let prompt = qwen::Tokenizer::pinned()
                    .render(qwen::PromptRequest {
                        terms: &terms,
                        prompt: None,
                        language: None,
                        audio_tokens,
                        bias_limit: usize::MAX,
                    })
                    .map_err(|_| fail("invalid ASR maximum-duration prompt"))?;
                Ok(
                    json!({"prompt_ids":prompt.ids,"span":{"start":prompt.span.start,"len":prompt.span.len}}),
                )
            }
            Command::Mel { offset, data } => {
                if offset == 0 {
                    self.observation.mel.clear();
                    self.observation.encoder.clear();
                }
                if offset != self.observation.mel.len() || data.len() > PAGE.div_ceil(3) * 4 {
                    return Err(fail("invalid ASR mel page offset or size"));
                }
                let bytes = STANDARD
                    .decode(data)
                    .map_err(|_| fail("invalid ASR mel page"))?;
                if bytes.is_empty()
                    || bytes.len() > PAGE
                    || offset + bytes.len() > synapse_core::DEFAULT_MAX_FRAME_BYTES as usize
                {
                    return Err(fail("ASR mel upload exceeds observation cap"));
                }
                self.observation.mel.extend(bytes);
                Ok(json!({"received":self.observation.mel.len()}))
            }
            Command::Run {
                mel_frames,
                valid_mel_frames,
                prompt_ids,
                span,
                cap,
                forced_ids,
                capture_encoder,
            } => {
                if valid_mel_frames == 0
                    || valid_mel_frames as u64 > synapse_speech::qwen::mel_frames(max_ms * 16)
                {
                    return Err(fail("ASR observation audio exceeds the catalog duration"));
                }
                self.observation.encoder.clear();
                let mel = decode_f32_frame(&std::mem::take(&mut self.observation.mel))
                    .map_err(|_| fail("invalid ASR mel frame"))?;
                let (tokens, encoder, peak) = match &mut self.backend {
                    #[cfg(target_os = "macos")]
                    Backend::Metal(engine) => {
                        let request = synapse_core::AsrTranscribeRequest {
                            mel: &mel,
                            mel_frames,
                            valid_mel_frames,
                            prompt_ids: &prompt_ids,
                            span,
                            max_new_tokens: cap,
                            observe: true,
                            forced_ids: forced_ids.as_deref(),
                        };
                        let measure =
                            !capture_encoder && forced_ids.as_ref().is_some_and(Vec::is_empty);
                        let (out, peak) = metal_request(engine, request, measure)?;
                        (
                            out.tokens,
                            out.encoder_output
                                .map(|e| synapse_core::encode_f32_frame(&e)),
                            Some(peak),
                        )
                    }
                    Backend::Worker(worker, model) => {
                        let out = worker
                            .asr_transcribe_with_frames(
                                model,
                                synapse_worker_host::worker_host::AsrTranscribeInput {
                                    mel: &mel,
                                    mel_frames,
                                    valid_mel_frames,
                                    observe: true,
                                    prompt_ids,
                                    span,
                                    max_new_tokens: cap,
                                    forced_ids: forced_ids.clone(),
                                },
                            )
                            .map_err(worker_error)?;
                        (out.tokens, out.encoder_output, out.peak_device_memory_bytes)
                    }
                };
                let encoder = encoder.ok_or_else(|| fail("missing ASR encoder observation"))?;
                if Some(encoder.len()) != span.len.checked_mul(synapse_core::ASR_ENCODER_WIDTH * 4)
                {
                    return Err(fail("ASR encoder observation has the wrong shape"));
                }
                let steps = tokens
                    .observations
                    .ok_or_else(|| fail("missing ASR token observation"))?;
                if steps.len() != tokens.ids.len()
                    || steps
                        .iter()
                        .zip(&tokens.ids)
                        .any(|(s, id)| s.top1_id != *id)
                {
                    return Err(fail("inconsistent ASR top-1 observation"));
                }
                let text = if forced_ids.is_none() {
                    if !super::reference::stopped(&tokens.ids, cap) {
                        return Err(super::decode_limit());
                    }
                    Some(
                        synapse_speech::qwen::Tokenizer::pinned()
                            .parse(&tokens.ids, None)
                            .map_err(|_| fail("invalid direct ASR text"))?
                            .text,
                    )
                } else {
                    None
                };
                let seal = capture_encoder
                    .then(|| json!({"bytes":encoder.len(), "sha256":crate::sha256_hex(&encoder)}));
                if capture_encoder {
                    self.observation.encoder = encoder;
                }
                Ok(json!({"ids":tokens.ids, "encoder":seal, "text":text, "peak_device_bytes":peak}))
            }
            Command::Encoder { offset } => {
                let bytes = &self.observation.encoder;
                if offset >= bytes.len() || offset % PAGE != 0 {
                    return Err(fail("invalid ASR encoder page offset"));
                }
                let end = (offset + PAGE).min(bytes.len());
                let result = json!({"data": STANDARD.encode(&bytes[offset..end])});
                if end == bytes.len() {
                    self.observation.encoder.clear();
                }
                Ok(result)
            }
        }
    }
}
