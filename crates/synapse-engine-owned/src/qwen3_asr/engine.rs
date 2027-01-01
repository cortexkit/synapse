use std::{
    path::Path,
    time::{Duration, Instant},
};

use synapse_core::{
    AsrEngineError, AsrProgress, AsrTokenFrame, AsrTokenObservation, AsrTranscribeEngine,
    AsrTranscribeOutput, AsrTranscribeRequest,
};
use synapse_quant::{
    q8asr::{load_verified_asr_artifacts, FileDigest},
    ArtifactError,
};

use crate::speech_memory::{self, MemoryRefusal, ReadFreeBytes, READ_FREE_BYTES};

use super::{
    encoder::{MetalEncoder, SEGMENT_FRAMES},
    metal::rss,
    report_decode_progress, validate_mel, DecodeInput, DecodeLimitReached, DecodeProgress,
    LoadMemory, MetalDecoder,
};

// Device memory on an M5 Max: the loaded model, and its peak with a recording
// of 60 seconds, which fills one encoder segment. Longer recordings only add
// decoder memory, which is counted exactly.
const MEASURED_PEAK_DEVICE_BYTES: u64 = 3_960_000_000;
const MEASURED_RESIDENT_DEVICE_BYTES: u64 = 3_086_303_232;

/// A loaded in-process Qwen3-ASR model: f16 encoder weights with f32
/// activations, and an 8-bit block-quantized causal decoder (Q8_0).
pub struct MetalAsrEngine {
    encoder: MetalEncoder,
    decoder: MetalDecoder,
    load_memory: LoadMemory,
    stage_timing: Option<MetalAsrStageTiming>,
    lane: String,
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
    /// Verify the derived artifacts on every load, reading their digests through
    /// `digest`. The cache root is the same directory used by the quantizer, not
    /// the directory of a derived object.
    pub fn load(
        checkpoint: &Path,
        artifact_cache: &Path,
        lane: &str,
        resident_bound_bytes: u64,
        digest: FileDigest<'_>,
    ) -> Result<Self, AsrEngineError> {
        admit_load(lane, resident_bound_bytes, READ_FREE_BYTES, || {
            Self::load_model(checkpoint, artifact_cache, lane, digest)
        })
    }

    fn load_model(
        checkpoint: &Path,
        artifact_cache: &Path,
        lane: &str,
        digest: FileDigest<'_>,
    ) -> anyhow::Result<Self> {
        let artifacts = load_verified_asr_artifacts(checkpoint, artifact_cache, digest)?;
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
            lane: lane.to_owned(),
        })
    }

    pub fn load_memory(&self) -> LoadMemory {
        self.load_memory
    }

    /// Calculates a prompt up to its audio, so that the next recording with the
    /// same list of names doesn't wait for it.
    pub fn read_ahead(&mut self, prompt_start: &[u32]) -> Result<(), AsrEngineError> {
        self.decoder
            .read_ahead(prompt_start)
            .map_err(|error| AsrEngineError::Inference(format!("{error:#}")))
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

fn admit_load<T>(
    lane: &str,
    resident_bytes: u64,
    read_free: ReadFreeBytes,
    load: impl FnOnce() -> anyhow::Result<T>,
) -> Result<T, AsrEngineError> {
    speech_memory::require(lane, resident_bytes, read_free).map_err(asr_refusal)?;
    load().map_err(|error| {
        if matches!(
            error.downcast_ref::<ArtifactError>(),
            Some(ArtifactError::ArtifactPoisoned)
        ) {
            AsrEngineError::ArtifactPoisoned
        } else if let Some(cause) = synapse_quant::io_cause(&error) {
            AsrEngineError::Files(std::io::Error::new(cause.kind(), format!("{error:#}")))
        } else {
            AsrEngineError::Load(format!("{error:#}"))
        }
    })
}

fn asr_refusal(error: MemoryRefusal) -> AsrEngineError {
    AsrEngineError::DeviceMemoryExhausted {
        needed_bytes: error.needed_bytes,
        free_bytes: error.free_bytes,
    }
}

unsafe extern "C" {
    pub(super) fn synapse_asr_encoder_rung(frames: usize) -> usize;
    fn synapse_asr_encoder_explicit_bytes(frames: usize) -> u64;
}

fn request_memory_bytes(frames: usize, rows: usize, decoder_bytes: u64) -> u64 {
    // SAFETY: these sizing functions only do integer arithmetic, and frames
    // is bounded by the validated mel envelope.
    let segment = frames.min(SEGMENT_FRAMES);
    let (rung, max_rung, encoder) = unsafe {
        (
            synapse_asr_encoder_rung(segment),
            synapse_asr_encoder_rung(SEGMENT_FRAMES),
            synapse_asr_encoder_explicit_bytes(segment),
        )
    };
    let audio_vectors = (rows * synapse_core::ASR_ENCODER_WIDTH * size_of::<f32>()) as u64;
    // The encoder takes a long recording in segments, and its workspace drops
    // before the decoder allocates. The encoded audio is live in both phases.
    audio_vectors
        + encoder.max(decoder_bytes)
        + speech_memory::graph_allowance(
            MEASURED_PEAK_DEVICE_BYTES,
            MEASURED_RESIDENT_DEVICE_BYTES,
            rung,
            max_rung,
        )
}

fn admit_request<T>(
    lane: &str,
    frames: usize,
    rows: usize,
    decoder_bytes: u64,
    read_free: ReadFreeBytes,
    run: impl FnOnce() -> Result<T, AsrEngineError>,
) -> Result<T, AsrEngineError> {
    speech_memory::require(
        lane,
        request_memory_bytes(frames, rows, decoder_bytes),
        read_free,
    )
    .map_err(asr_refusal)?;
    run()
}

impl AsrTranscribeEngine for MetalAsrEngine {
    fn transcribe_asr(
        &mut self,
        request: AsrTranscribeRequest<'_>,
        progress: &mut dyn FnMut(AsrProgress) -> Result<(), AsrEngineError>,
    ) -> Result<AsrTranscribeOutput, AsrEngineError> {
        self.stage_timing = None;
        let span = validate_mel(&request)?;
        let decoder_bytes = self
            .decoder
            .request_bytes(&request, span.clone())
            .map_err(|error| AsrEngineError::InvalidInput(error.to_string()))?;
        let Self {
            lane,
            encoder,
            decoder,
            stage_timing,
            ..
        } = self;
        admit_request(
            lane,
            request.valid_mel_frames,
            span.len(),
            decoder_bytes,
            READ_FREE_BYTES,
            || Self::transcribe_admitted(encoder, decoder, stage_timing, request, span, progress),
        )
    }
}

impl MetalAsrEngine {
    fn transcribe_admitted(
        encoder: &mut MetalEncoder,
        decoder: &mut MetalDecoder,
        stage_timing: &mut Option<MetalAsrStageTiming>,
        request: AsrTranscribeRequest<'_>,
        span: std::ops::Range<usize>,
        progress: &mut dyn FnMut(AsrProgress) -> Result<(), AsrEngineError>,
    ) -> Result<AsrTranscribeOutput, AsrEngineError> {
        crate::gpu_wake::end();
        let started = Instant::now();
        let encoder_vectors =
            encoder.encode(request.mel, request.valid_mel_frames, span.len(), progress)?;
        let encoded = Instant::now();
        let mut prefilled = None;
        let trace = decoder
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
        *stage_timing = prefilled.map(|prefilled| MetalAsrStageTiming {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_memory_admission_qwen_refuses_load_and_request_before_allocating(
    ) -> Result<(), AsrEngineError> {
        const LANE: &str = "qwen3-asr-1.7b-metal";
        let low = || Ok(1_000_000);
        let available = || Ok(3_758_096_384);
        const RESIDENT_BYTES: u64 = 3_758_096_384;
        assert!(matches!(
            admit_load(LANE, RESIDENT_BYTES, low, || -> anyhow::Result<()> {
                panic!("LOAD must not allocate")
            }),
            Err(AsrEngineError::DeviceMemoryExhausted {
                needed_bytes: RESIDENT_BYTES,
                free_bytes: 1_000_000
            })
        ));
        assert_eq!(
            admit_load(LANE, RESIDENT_BYTES, available, || Ok("loaded"))?,
            "loaded"
        );

        let (frames, rows, decoder_bytes) = (100, 13, 30_000_000);
        let error = admit_request(
            LANE,
            frames,
            rows,
            decoder_bytes,
            low,
            || -> Result<(), AsrEngineError> {
                panic!("a memory refusal must not enter the allocation path")
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            AsrEngineError::DeviceMemoryExhausted {
                needed_bytes: 298_541_952,
                free_bytes: 1_000_000
            }
        ));
        assert_eq!(
            admit_request(LANE, frames, rows, decoder_bytes, available, || Ok(
                "transcribed"
            ))?,
            "transcribed"
        );
        Ok(())
    }

    #[test]
    fn a_full_disk_during_the_conversion_keeps_its_kind() {
        let full = std::io::Error::from(std::io::ErrorKind::StorageFull);
        let error = admit_load(
            "qwen3-asr-1.7b-metal",
            1,
            || Ok(1_000_000_000_000),
            || Err::<(), _>(anyhow::Error::new(full).context("flush private Q8 object")),
        );
        assert!(
            matches!(&error, Err(AsrEngineError::Files(cause)) if synapse_core::is_storage_full(cause)),
            "{error:?}"
        );
    }
}
