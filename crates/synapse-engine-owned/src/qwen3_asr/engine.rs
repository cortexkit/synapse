use std::{
    path::Path,
    time::{Duration, Instant},
};

use synapse_core::{
    AsrEngineError, AsrProgress, AsrTokenFrame, AsrTokenObservation, AsrTranscribeEngine,
    AsrTranscribeOutput, AsrTranscribeRequest,
};
use synapse_quant::{
    q8asr::load_verified_asr_artifacts, q8ingest::Q8IngestRegistry, ArtifactError,
};

use super::{
    encoder::MetalEncoder, metal::rss, report_decode_progress, validate_mel, DecodeInput,
    DecodeLimitReached, DecodeProgress, LoadMemory, MetalDecoder,
};

/// A loaded in-process Qwen3-ASR model: f16 encoder weights with f32
/// activations, and an 8-bit block-quantized causal decoder (Q8_0).
pub struct MetalAsrEngine {
    encoder: MetalEncoder,
    decoder: MetalDecoder,
    load_memory: LoadMemory,
    stage_timing: Option<MetalAsrStageTiming>,
}

/// Wall time for the most recent successful request, excluding input validation
/// and output assembly. Prefill includes allocating the request's cache and
/// predicting the first token; decode times the subsequent positions.
#[derive(Clone, Copy, Debug)]
pub struct MetalAsrStageTiming {
    pub encoder: Duration,
    pub prefill: Duration,
    pub decode: Duration,
}

impl MetalAsrEngine {
    /// Verify the derived artifacts on every load. The cache root is the same
    /// directory used by the quantizer, not the directory of a derived object.
    pub fn load(checkpoint: &Path, artifact_cache: &Path) -> Result<Self, AsrEngineError> {
        Self::load_model(checkpoint, artifact_cache).map_err(|error| {
            if matches!(
                error.downcast_ref::<ArtifactError>(),
                Some(ArtifactError::ArtifactPoisoned)
            ) {
                AsrEngineError::ArtifactPoisoned
            } else {
                AsrEngineError::Load(format!("{error:#}"))
            }
        })
    }

    fn load_model(checkpoint: &Path, artifact_cache: &Path) -> anyhow::Result<Self> {
        let mut registry = Q8IngestRegistry::default();
        let artifacts = load_verified_asr_artifacts(checkpoint, artifact_cache, &mut registry)?;
        let decoder = MetalDecoder::load(checkpoint, &artifacts)?;
        let encoder = MetalEncoder::load(&artifacts.f16_path)?;
        let mut load_memory = decoder.load_memory();
        load_memory.host_rss_after_bytes = rss()?;
        load_memory.device_allocated_after_bytes = Self::device_allocated_bytes();
        load_memory.device_weight_bytes += encoder.weight_bytes();
        Ok(Self {
            encoder,
            decoder,
            load_memory,
            stage_timing: None,
        })
    }

    pub fn load_memory(&self) -> LoadMemory {
        self.load_memory
    }

    pub fn stage_timing(&self) -> Option<MetalAsrStageTiming> {
        self.stage_timing
    }

    /// Metal's device-wide allocation counter. Sample it during a request on
    /// an isolated device to include both encoder and decoder workspace.
    pub fn device_allocated_bytes() -> u64 {
        super::encoder::device_allocated_bytes()
    }
}

impl AsrTranscribeEngine for MetalAsrEngine {
    fn transcribe_asr(
        &mut self,
        request: AsrTranscribeRequest<'_>,
        progress: &mut dyn FnMut(AsrProgress) -> Result<(), AsrEngineError>,
    ) -> Result<AsrTranscribeOutput, AsrEngineError> {
        self.stage_timing = None;
        let span = validate_mel(&request)?;
        self.decoder
            .validate_prompt(&request, span.clone())
            .map_err(|error| AsrEngineError::InvalidInput(error.to_string()))?;
        let started = Instant::now();
        let encoder_vectors =
            self.encoder
                .encode(request.mel, request.valid_mel_frames, span.len(), progress)?;
        let encoded = Instant::now();
        let mut prefilled = None;
        let trace = self
            .decoder
            .decode(
                DecodeInput {
                    prompt_ids: request.prompt_ids,
                    audio_span: span,
                    encoder_vectors: &encoder_vectors,
                    max_new_tokens: request.max_new_tokens,
                    forced_ids: request.forced_ids,
                },
                |event| {
                    report_decode_progress(event, progress)?;
                    if event
                        == (DecodeProgress::Prefill {
                            positions: request.prompt_ids.len(),
                        })
                    {
                        prefilled = Some(Instant::now());
                    }
                    Ok(())
                },
            )
            .map_err(|error| {
                if error.is::<DecodeLimitReached>() {
                    AsrEngineError::DecodeLimitReached
                } else {
                    error
                        .downcast::<AsrEngineError>()
                        .unwrap_or_else(|error| AsrEngineError::Inference(format!("{error:#}")))
                }
            })?;
        self.stage_timing = prefilled.map(|prefilled| MetalAsrStageTiming {
            encoder: encoded.duration_since(started),
            prefill: prefilled.duration_since(encoded),
            decode: prefilled.elapsed(),
        });
        Ok(AsrTranscribeOutput {
            tokens: AsrTokenFrame {
                ids: trace.iter().map(|step| step.top_id).collect(),
                observations: request.observe.then(|| {
                    trace
                        .iter()
                        .map(|step| AsrTokenObservation {
                            top1_id: step.top_id,
                            margin: step.margin,
                        })
                        .collect()
                }),
            },
            encoder_output: request.observe.then_some(encoder_vectors),
        })
    }
}
