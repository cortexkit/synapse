use std::time::Duration;

use synapse_core::{
    read_json, read_raw, write_json, write_raw, WorkerProgressPhase, WorkerRequest, WorkerResponse,
};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::time::Instant;

use super::silence::Silence;
use super::{ensure_req_id, WorkerHostError};

// INFERENCE_IDLE bounds silence between completed-work signals, not total time.
// A completed transformer layer renews it even inside a slow 8,192-token row;
// the window leaves headroom for backend work while still bounding a stalled
// stream. Only validated completed work renews it, never a heartbeat.
// Supported hardware needing a larger gap requires a measured code change.
pub(super) const INFERENCE_IDLE: Duration = Duration::from_secs(120);
// SETUP_IDLE allows 600s of silence inside native load/setup/compiler calls
// that cannot report mid-call. Each completed layer compile renews that timer.
// The larger setup window leaves headroom for opaque native calls and cold
// compilers. It bounds the gap between completed setup steps, not their total
// duration; the caller's absolute deadline is a separate limit.
pub(super) const SETUP_IDLE: Duration = Duration::from_secs(600);

/// Checks what an exchange would send before anything is written: the
/// serialized request header and its raw frame must each fit `max_frame` (the
/// limit negotiated with this worker), and a transcription's raw mel frame must
/// match its header. A failure is the caller's invalid request, answered like a
/// worker's own `invalid_request`; it is not a worker fault, so the caller
/// neither restarts the worker nor charges it a crash.
pub(super) fn preflight(
    request: &WorkerRequest,
    raw: Option<&[u8]>,
    max_frame: u32,
) -> Result<(), WorkerHostError> {
    let invalid = |msg: String| WorkerHostError::WorkerErr {
        code: "invalid_request".into(),
        msg,
    };
    if let WorkerRequest::Load {
        format,
        runtime_config,
        ..
    } = request
    {
        if format == synapse_core::QWEN3_ASR_FORMAT {
            super::asr::validate_load_envelope(runtime_config, max_frame)?;
        }
    }
    if is_transcribe(request) {
        let raw = raw
            .ok_or_else(|| invalid(format!("{} requires a raw mel frame", request.wire_type())))?;
        request
            .validate_raw_frame(raw)
            .map_err(|error| invalid(error.to_string()))?;
    }
    let header = serde_json::to_vec(request)
        .map_err(|error| invalid(format!("encode request header: {error}")))?;
    for (frame, len) in [
        ("request header", Some(header.len())),
        ("raw frame", raw.map(<[u8]>::len)),
    ] {
        if len.is_some_and(|len| len > max_frame as usize) {
            return Err(invalid(format!(
                "{} {frame} of {} bytes exceeds the worker frame limit of {max_frame} bytes",
                request.wire_type(),
                len.unwrap_or_default()
            )));
        }
    }
    Ok(())
}

fn is_transcribe(request: &WorkerRequest) -> bool {
    matches!(
        request,
        WorkerRequest::Transcribe { .. } | WorkerRequest::AsrTranscribe { .. }
    )
}

pub(super) async fn exchange<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    request: &WorkerRequest,
    raw: Option<&[u8]>,
    max_frame: u32,
    cuda: bool,
    test_idle: Option<(Duration, Duration)>,
) -> Result<(WorkerResponse, Option<Vec<u8>>), WorkerHostError> {
    exchange_collect(stream, request, raw, max_frame, cuda, test_idle, None).await
}

/// Each observation header stays paired with its raw frame until the transcript
/// has drained. Ordinary exchanges retain their single-response interface.
#[derive(Default, Debug)]
pub(super) struct TranscribeFrames {
    pub parts: Vec<(WorkerResponse, Vec<u8>)>,
    pub progress: Vec<WorkerResponse>,
    pub timing: crate::exchange::ProgressTiming,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn exchange_collect<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    request: &WorkerRequest,
    raw: Option<&[u8]>,
    max_frame: u32,
    cuda: bool,
    test_idle: Option<(Duration, Duration)>,
    mut collection: Option<&mut TranscribeFrames>,
) -> Result<(WorkerResponse, Option<Vec<u8>>), WorkerHostError> {
    let observe = matches!(
        request,
        WorkerRequest::Transcribe { observe: true, .. }
            | WorkerRequest::AsrTranscribe { observe: true, .. }
    );
    let mut observation_part = 0;
    if is_transcribe(request) {
        request
            .validate_raw_frame(raw.ok_or_else(|| {
                WorkerHostError::Protocol(format!(
                    "{} requires a raw mel frame",
                    request.wire_type()
                ))
            })?)
            .map_err(|error| WorkerHostError::Protocol(error.to_string()))?;
    }
    let inference = matches!(
        request,
        WorkerRequest::EmbedBatch { .. }
            | WorkerRequest::EmbedPacked { .. }
            | WorkerRequest::Rerank { .. }
            | WorkerRequest::RerankSequences { .. }
            | WorkerRequest::Generate { .. }
            | WorkerRequest::ReadPage { .. }
            | WorkerRequest::PageLayout { .. }
            | WorkerRequest::Transcribe { .. }
            | WorkerRequest::AsrTranscribe { .. }
    );
    let setup = matches!(
        request,
        WorkerRequest::Load { .. }
            | WorkerRequest::AneAdmitShape { .. }
            | WorkerRequest::AneAdmitPacked { .. }
            | WorkerRequest::AneEvictShape { .. }
            | WorkerRequest::AneEvictPacked { .. }
    );
    let mut phase = if setup || (inference && cuda) {
        WorkerProgressPhase::Setup
    } else if inference {
        WorkerProgressPhase::Inference
    } else {
        WorkerProgressPhase::Control
    };
    #[cfg(not(any(test, feature = "test-support")))]
    let _ = test_idle;
    let window = |phase| {
        #[cfg(any(test, feature = "test-support"))]
        if let Some((inference, setup)) = test_idle {
            return if phase == WorkerProgressPhase::Setup {
                setup
            } else {
                inference
            };
        }
        if phase == WorkerProgressPhase::Setup {
            SETUP_IDLE
        } else {
            INFERENCE_IDLE
        }
    };
    let req_id = request
        .req_id()
        .ok_or_else(|| WorkerHostError::Protocol("exchange has no request id".into()))?;
    let started = Instant::now();
    let mut last = started;
    let mut timing_last = started;
    let mut silence = Silence::new(window(phase));
    let mut completed = 0;
    let mut max_gap = Duration::ZERO;
    let fault = |completed, phase| {
        WorkerHostError::Protocol(format!(
        "no-progress hang: {} req_id={req_id} completed={completed} phase={phase:?} idle_window_ms={}",
        request.wire_type(), window(phase).as_millis()))
    };
    silence
        .bound(async {
            write_json(stream, request, max_frame).await?;
            if let Some(raw) = raw {
                write_raw(stream, raw, max_frame).await?;
            }
            Ok::<_, WorkerHostError>(())
        })
        .await
        .ok_or_else(|| fault(completed, phase))??;
    loop {
        let response: WorkerResponse = silence
            .bound(read_json(stream, max_frame))
            .await
            .ok_or_else(|| fault(completed, phase))??;
        ensure_req_id(req_id, response.req_id().unwrap_or_default())?;
        if let WorkerResponse::Progress {
            completed: next,
            phase: next_phase,
            ..
        } = response
        {
            if observation_part != 0 {
                return Err(WorkerHostError::Protocol(
                    "PROGRESS after transcription observation started".into(),
                ));
            }
            if next <= completed
                || !(next_phase == phase
                    || (cuda
                        && inference
                        && phase == WorkerProgressPhase::Setup
                        && next_phase == WorkerProgressPhase::Inference))
            {
                return Err(WorkerHostError::Protocol(
                    "nonmonotonic progress or invalid phase".into(),
                ));
            }
            max_gap = max_gap.max(last.elapsed());
            // Trace, not info: a direct-ANE worker reports once per layer of every
            // row, about 300 lines per embed call, which filled gigabytes of log a
            // day at info. Raise `worker_liveness=trace` in CK_LOG to measure gaps.
            tracing::trace!(target: "worker_liveness", operation = request.wire_type(), req_id,
                phase = ?phase, gap_ms = last.elapsed().as_secs_f64() * 1000.0,
                completed = next, "completed work received");
            completed = next;
            if let Some(collection) = collection.as_deref_mut() {
                if next_phase == WorkerProgressPhase::Inference {
                    collection.timing.signal(timing_last.elapsed());
                }
                collection.progress.push(response);
            }
            timing_last = Instant::now();
            phase = next_phase;
            last = Instant::now();
            silence = Silence::new(window(phase));
            continue;
        }
        if is_transcribe(request) {
            match (request, &response) {
                (WorkerRequest::Transcribe { .. }, WorkerResponse::EncoderOutput { .. })
                    if observe && observation_part == 0 => {}
                (WorkerRequest::Transcribe { .. }, WorkerResponse::DecodeTrace { .. })
                    if observe && observation_part == 1 => {}
                (WorkerRequest::Transcribe { .. }, WorkerResponse::Transcript { .. })
                    if observation_part == if observe { 2 } else { 0 } => {}
                (
                    WorkerRequest::AsrTranscribe { span, .. },
                    WorkerResponse::AsrEncoderOutput { audio_tokens, .. },
                ) if observe && observation_part == 0 && *audio_tokens == span.len => {}
                (
                    WorkerRequest::AsrTranscribe { .. },
                    WorkerResponse::AsrTokens {
                        count,
                        observe: observed,
                        ..
                    },
                ) if observation_part == usize::from(observe) => {
                    request
                        .validate_asr_tokens(*count, *observed)
                        .map_err(|error| WorkerHostError::Protocol(error.to_string()))?;
                }
                (_, WorkerResponse::Err { .. }) => {}
                _ => {
                    return Err(WorkerHostError::Protocol(
                        "missing or out-of-order transcription response".into(),
                    ))
                }
            }
            if response.carries_raw_frame() {
                let raw = silence
                    .bound(read_raw(stream, max_frame))
                    .await
                    .ok_or_else(|| fault(completed, phase))??;
                response
                    .validate_raw_frame(&raw)
                    .map_err(|error| WorkerHostError::Protocol(error.to_string()))?;
                if matches!(
                    response,
                    WorkerResponse::Transcript { .. } | WorkerResponse::AsrTokens { .. }
                ) {
                    if let Some(collection) = collection.as_deref_mut() {
                        collection.timing.finish(timing_last.elapsed());
                    }
                    return Ok((response, Some(raw)));
                }
                observation_part += 1;
                if let Some(collection) = collection.as_deref_mut() {
                    collection.timing.signal(timing_last.elapsed());
                    collection.parts.push((response, raw));
                }
                timing_last = Instant::now();
                continue;
            }
        }
        let valid = matches!(
            (request, &response),
            (_, WorkerResponse::Err { .. })
                | (WorkerRequest::Load { .. }, WorkerResponse::Loaded { .. })
                | (
                    WorkerRequest::EmbedBatch { .. } | WorkerRequest::EmbedPacked { .. },
                    WorkerResponse::Vectors { .. }
                )
                | (
                    WorkerRequest::Rerank { .. } | WorkerRequest::RerankSequences { .. },
                    WorkerResponse::Scores { .. }
                )
                | (WorkerRequest::Generate { .. }, WorkerResponse::Text { .. })
                | (
                    WorkerRequest::ReadPage { .. },
                    WorkerResponse::PageText { .. }
                )
                | (
                    WorkerRequest::PageLayout { .. },
                    WorkerResponse::PageBlocks { .. }
                )
                | (
                    WorkerRequest::Transcribe { .. },
                    WorkerResponse::Transcript { .. }
                )
                | (WorkerRequest::Ping { .. }, WorkerResponse::Pong { .. })
                | (
                    WorkerRequest::Unload { .. },
                    WorkerResponse::Unloaded { .. }
                )
                | (
                    WorkerRequest::AneAdmitShape { .. } | WorkerRequest::AneAdmitPacked { .. },
                    WorkerResponse::Admitted { .. }
                )
                | (
                    WorkerRequest::AneEvictShape { .. } | WorkerRequest::AneEvictPacked { .. },
                    WorkerResponse::Evicted { .. }
                )
        );
        if !valid {
            return Err(WorkerHostError::Protocol(
                "unexpected terminal response".into(),
            ));
        }
        let raw = if response.carries_raw_frame() {
            Some(
                silence
                    .bound(read_raw(stream, max_frame))
                    .await
                    .ok_or_else(|| fault(completed, phase))??,
            )
        } else {
            None
        };
        let expected_bytes = match (request, &response) {
            (
                WorkerRequest::EmbedBatch { items, .. } | WorkerRequest::EmbedPacked { items, .. },
                WorkerResponse::Vectors { n, dims, .. },
            ) if *n == items.len() && *dims > 0 => {
                n.checked_mul(*dims).and_then(|n| n.checked_mul(4))
            }
            (WorkerRequest::Rerank { candidates, .. }, WorkerResponse::Scores { .. }) => {
                candidates.len().checked_mul(4)
            }
            (WorkerRequest::RerankSequences { sequences, .. }, WorkerResponse::Scores { .. }) => {
                sequences.len().checked_mul(4)
            }
            (WorkerRequest::Transcribe { .. }, WorkerResponse::Transcript { count, .. }) => {
                count.checked_mul(synapse_core::TRANSCRIPT_RECORD_BYTES)
            }
            (_, WorkerResponse::Vectors { .. }) => {
                return Err(WorkerHostError::Protocol(
                    "vector row count or dimensions mismatch".into(),
                ))
            }
            _ => None,
        };
        if response.carries_raw_frame()
            && (expected_bytes.is_none() || raw.as_ref().map(Vec::len) != expected_bytes)
        {
            return Err(WorkerHostError::Protocol(
                "terminal raw payload size mismatch".into(),
            ));
        }
        max_gap = max_gap.max(last.elapsed());
        // Debug: the per-request "job done" line already reports each request at
        // info; this one adds the gap measurements for investigating hangs.
        tracing::debug!(target: "worker_liveness", operation = request.wire_type(), req_id,
            progress_units = completed, max_gap_ms = max_gap.as_secs_f64() * 1000.0,
            phase = ?phase, gap_ms = last.elapsed().as_secs_f64() * 1000.0,
            elapsed_ms = started.elapsed().as_secs_f64() * 1000.0, "worker exchange drained");
        return Ok((response, raw));
    }
}

/// Decodes the vectors or scores of a reply and refuses useless ones: another
/// width than the model's, or a value that isn't finite. `None` for a reply
/// without them. A host asks this before it counts a reply as served work, or
/// a worker that only computes garbage would never be given a rest.
pub(super) fn served_values(
    response: &WorkerResponse,
    raw: Option<&[u8]>,
    expected_dims: Option<usize>,
) -> Result<Option<Vec<f32>>, String> {
    match response {
        WorkerResponse::Vectors { dims, .. } => {
            if expected_dims.is_some_and(|expected| expected != *dims) {
                return Err("inference output dimensions do not match the model".into());
            }
        }
        WorkerResponse::Scores { .. } => {}
        _ => return Ok(None),
    }
    let raw = raw.ok_or("missing inference raw frame")?;
    let values = synapse_core::decode_f32_frame(raw).map_err(|error| error.to_string())?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err("nonfinite inference output".into());
    }
    Ok(Some(values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn transcribe_progress_intervals_include_observations_and_both_boundaries() {
        for observe in [false, true] {
            let (mut module, mut worker) = tokio::io::duplex(8192);
            let peer = tokio::spawn(async move {
                let _: WorkerRequest = read_json(&mut worker, 8192).await.unwrap();
                read_raw(&mut worker, 8192).await.unwrap();
                if observe {
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    write_json(
                        &mut worker,
                        &WorkerResponse::Progress {
                            req_id: "speech".into(),
                            completed: 1,
                            phase: WorkerProgressPhase::Inference,
                        },
                        8192,
                    )
                    .await
                    .unwrap();
                    tokio::time::sleep(Duration::from_millis(29)).await;
                    write_json(
                        &mut worker,
                        &WorkerResponse::EncoderOutput {
                            req_id: "speech".into(),
                            frames: 1,
                        },
                        8192,
                    )
                    .await
                    .unwrap();
                    write_raw(&mut worker, &[0; 4096], 8192).await.unwrap();
                    tokio::time::sleep(Duration::from_millis(11)).await;
                    write_json(
                        &mut worker,
                        &WorkerResponse::DecodeTrace {
                            req_id: "speech".into(),
                            steps: 0,
                        },
                        8192,
                    )
                    .await
                    .unwrap();
                    write_raw(&mut worker, &[], 8192).await.unwrap();
                }
                tokio::time::sleep(Duration::from_millis(43)).await;
                write_json(
                    &mut worker,
                    &WorkerResponse::Transcript {
                        req_id: "speech".into(),
                        valid_encoder_frames: 1,
                        count: 0,
                        peak_device_memory_bytes: None,
                        peak_storage_buffer_bytes: None,
                    },
                    8192,
                )
                .await
                .unwrap();
                write_raw(&mut worker, &[], 8192).await.unwrap();
            });
            let mut collection = TranscribeFrames::default();
            exchange_collect(
                &mut module,
                &transcribe(observe),
                Some(&[0; 512]),
                8192,
                true,
                None,
                Some(&mut collection),
            )
            .await
            .unwrap();
            peer.await.unwrap();
            assert_eq!(collection.timing.longest_ms(), 43);
        }
    }
    use synapse_core::{encode_f32_frame, encode_i32_frame, WorkerPooling, WorkerTokenItem};

    fn transcribe(observe: bool) -> WorkerRequest {
        WorkerRequest::Transcribe {
            req_id: "speech".into(),
            model_ref: "speech:0".into(),
            mel_frames: 1,
            valid_mel_frames: 1,
            observe,
        }
    }

    #[tokio::test]
    async fn transcribe_terminal_frame_is_length_checked_and_keeps_stream_aligned() {
        for len in [8, 12, 16] {
            let (mut module, mut worker) = tokio::io::duplex(4096);
            let peer = tokio::spawn(async move {
                let request: WorkerRequest = read_json(&mut worker, 4096).await.unwrap();
                assert_eq!(request, transcribe(false));
                assert_eq!(read_raw(&mut worker, 4096).await.unwrap().len(), 512);
                write_json(
                    &mut worker,
                    &WorkerResponse::Transcript {
                        req_id: "speech".into(),
                        valid_encoder_frames: 1,
                        count: 1,
                        peak_device_memory_bytes: None,
                        peak_storage_buffer_bytes: None,
                    },
                    4096,
                )
                .await
                .unwrap();
                write_raw(&mut worker, &vec![0; len], 4096).await.unwrap();
                if len == 12 {
                    let ping: WorkerRequest = read_json(&mut worker, 4096).await.unwrap();
                    assert!(matches!(ping, WorkerRequest::Ping { .. }));
                    write_json(
                        &mut worker,
                        &WorkerResponse::Pong {
                            req_id: "ping".into(),
                            rss_mb: 0,
                            models_loaded: 1,
                            placement_share: None,
                            buckets: None,
                            ane_resident_shapes: None,
                        },
                        4096,
                    )
                    .await
                    .unwrap();
                }
            });
            let result = exchange(
                &mut module,
                &transcribe(false),
                Some(&[0; 512]),
                4096,
                false,
                None,
            )
            .await;
            if len == 12 {
                let (response, raw) = result.unwrap();
                assert!(matches!(
                    response,
                    WorkerResponse::Transcript {
                        valid_encoder_frames: 1,
                        count: 1,
                        ..
                    }
                ));
                assert_eq!(raw.unwrap(), vec![0; 12]);
                let (pong, _) = exchange(
                    &mut module,
                    &WorkerRequest::Ping {
                        req_id: "ping".into(),
                    },
                    None,
                    4096,
                    false,
                    None,
                )
                .await
                .unwrap();
                assert!(matches!(pong, WorkerResponse::Pong { .. }));
            } else {
                assert!(matches!(result, Err(WorkerHostError::Protocol(_))));
            }
            drop(module);
            peer.await.unwrap();
        }
    }

    fn request() -> WorkerRequest {
        WorkerRequest::EmbedBatch {
            req_id: "current".into(),
            model_ref: "model".into(),
            pooling: WorkerPooling::Mean,
            normalize: true,
            items: vec![WorkerTokenItem {
                id: "0".into(),
                n_tokens: 1,
            }],
        }
    }

    async fn frames(
        frames: Vec<WorkerResponse>,
        delay: Duration,
    ) -> Result<(WorkerResponse, Option<Vec<u8>>), WorkerHostError> {
        let (mut module, mut worker) = tokio::io::duplex(4096);
        let peer = tokio::spawn(async move {
            let _: WorkerRequest = read_json(&mut worker, 4096).await.unwrap();
            read_raw(&mut worker, 4096).await.unwrap();
            for frame in frames {
                tokio::time::sleep(delay).await;
                if write_json(&mut worker, &frame, 4096).await.is_err() {
                    return;
                }
            }
            if write_json(
                &mut worker,
                &WorkerResponse::Vectors {
                    req_id: "current".into(),
                    dims: 1,
                    n: 1,
                },
                4096,
            )
            .await
            .is_ok()
            {
                let _ = write_raw(&mut worker, &encode_f32_frame(&[9.0]), 4096).await;
            }
        });
        let result = exchange(
            &mut module,
            &request(),
            Some(&encode_i32_frame(&[9])),
            4096,
            false,
            Some((Duration::from_millis(400), Duration::from_millis(400))),
        )
        .await;
        drop(module);
        peer.await.unwrap();
        result
    }

    fn progress(id: &str, completed: u64, phase: WorkerProgressPhase) -> WorkerResponse {
        WorkerResponse::Progress {
            req_id: id.into(),
            completed,
            phase,
        }
    }

    #[tokio::test]
    async fn validated_progress_renews_silence_window_not_total_budget() {
        let work = (1..=8)
            .map(|n| progress("current", n, WorkerProgressPhase::Inference))
            .collect();
        let (_, raw) = frames(work, Duration::from_millis(80)).await.unwrap();
        assert_eq!(raw.unwrap(), encode_f32_frame(&[9.0]));
    }

    #[tokio::test]
    async fn stale_duplicate_zero_or_invalid_phase_progress_is_a_protocol_fault() {
        for work in [
            vec![progress("old", 1, WorkerProgressPhase::Inference)],
            vec![progress("current", 0, WorkerProgressPhase::Inference)],
            vec![
                progress("current", 1, WorkerProgressPhase::Inference),
                progress("current", 1, WorkerProgressPhase::Inference),
            ],
            vec![progress("current", 1, WorkerProgressPhase::Setup)],
        ] {
            assert!(matches!(
                frames(work, Duration::ZERO).await,
                Err(WorkerHostError::Protocol(_))
            ));
        }
    }
}
