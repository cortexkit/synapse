use std::time::Duration;

use synapse_core::{
    encode_asr_tokens_frame, AsrTokenObservation, RuntimeConfig, ValidatedArtifact,
    WorkerProgressPhase, ERR_MODEL_UNSUPPORTED,
};

use super::*;
use crate::worker_host::{test_support::attach_mock_worker_frames, WorkerHostConfig};

const STOP: u32 = 151645;

fn host() -> WorkerHost {
    let mut config = WorkerHostConfig::new("unused-worker", std::env::temp_dir());
    config.crash_budget.max_crashes = 1;
    WorkerHost::new(config)
}

fn artifact(format: &str) -> ValidatedArtifact {
    ValidatedArtifact {
        format: format.into(),
        digest: "sha256:test-manifest".into(),
    }
}

fn config() -> RuntimeConfig {
    let mut config = RuntimeConfig::default();
    config.values.extend([
        ("artifact_path".into(), "/models/asr/load.json".into()),
        ("max_duration_ms".into(), "600000".into()),
        (REVISION.into(), "unit-asr-v1".into()),
    ]);
    config
}

fn input(observe: bool, forced_ids: Option<Vec<u32>>) -> AsrTranscribeInput<'static> {
    AsrTranscribeInput {
        mel: &[0.0; 128],
        mel_frames: 1,
        valid_mel_frames: 1,
        observe,
        prompt_ids: vec![100, 101, 102],
        span: AsrAudioSpan { start: 1, len: 1 },
        max_new_tokens: 8,
        forced_ids,
    }
}

fn loaded(req_id: &str, revision: Option<&str>) -> (WorkerResponse, Option<Vec<u8>>) {
    let mut response =
        WorkerResponse::loaded(req_id.into(), "worker-asr".into(), 2048, 0, None, None);
    if let WorkerResponse::Loaded { asr_revision, .. } = &mut response {
        *asr_revision = revision.map(str::to_owned);
    }
    (response, None)
}

fn progress(req_id: &str, completed: u64) -> (WorkerResponse, Option<Vec<u8>>) {
    (
        WorkerResponse::Progress {
            req_id: req_id.into(),
            completed,
            phase: WorkerProgressPhase::Inference,
        },
        None,
    )
}

fn observation(req_id: &str) -> (WorkerResponse, Option<Vec<u8>>) {
    (
        WorkerResponse::AsrEncoderOutput {
            req_id: req_id.into(),
            audio_tokens: 1,
        },
        Some(vec![0; 8192]),
    )
}

#[tokio::test]
async fn speech_memory_asr_request_refusal_keeps_the_loaded_worker_usable() {
    let mut host = host();
    let peer = attach_mock_worker_frames(&mut host, |request, _| {
        let req_id = request.req_id().unwrap();
        match request {
            WorkerRequest::Load { .. } => vec![loaded(req_id, Some("unit-asr-v1"))],
            WorkerRequest::AsrTranscribe {
                max_new_tokens: 8, ..
            } => vec![(
                synapse_core::SpeechMemoryRefusal {
                    needed_bytes: 4096,
                    free_bytes: 2048,
                }
                .response(req_id.into()),
                None,
            )],
            WorkerRequest::AsrTranscribe {
                max_new_tokens: 1, ..
            } => vec![(
                WorkerResponse::AsrTokens {
                    req_id: req_id.into(),
                    count: 1,
                    observe: false,
                    peak_device_memory_bytes: None,
                },
                Some(encode_asr_tokens_frame(&[STOP], None).unwrap()),
            )],
            _ => panic!("unexpected ASR worker request"),
        }
    });
    let model = host
        .load_model(&artifact(QWEN3_ASR_FORMAT), &config())
        .await
        .unwrap();
    let refused = host
        .asr_transcribe(&model, input(false, None))
        .await
        .unwrap_err();
    let error = refused.to_engine_error(synapse_core::EngineErrorStage::Inference);
    assert_eq!(
        error.stage,
        synapse_core::EngineErrorStage::DeviceMemoryExhausted
    );
    assert_eq!(error.retry_after_ms, Some(30_000));
    assert_eq!(host.health_snapshot().crash_count_window, 0);
    assert_eq!(host.health_snapshot().quarantined_models, 0);
    let mut shorter = input(false, None);
    shorter.max_new_tokens = 1;
    let output = host.asr_transcribe(&model, shorter).await.unwrap();
    assert_eq!(output.tokens.ids, [STOP]);
    host.kill_current().await;
    assert_eq!(
        peer.await.unwrap().len(),
        3,
        "recovery must not require another LOAD"
    );
}

#[test]
fn asr_load_envelope_reserves_the_full_post_projection_frame() {
    let mut cfg = config();
    assert!(validate_load_envelope(&cfg.values, synapse_core::DEFAULT_MAX_FRAME_BYTES).is_ok());
    assert!(validate_load_envelope(&cfg.values, 63_897_600).is_ok());
    assert_eq!(
        validate_load_envelope(&cfg.values, 63_897_599)
            .unwrap_err()
            .code(),
        Some("asr_frame_limit")
    );
    cfg.values.insert("max_duration_ms".into(), "600010".into());
    assert_eq!(
        validate_load_envelope(&cfg.values, 63_897_600)
            .unwrap_err()
            .code(),
        Some("asr_frame_limit")
    );
    cfg.values
        .insert("max_duration_ms".into(), u64::MAX.to_string());
    assert_eq!(
        validate_load_envelope(&cfg.values, u32::MAX)
            .unwrap_err()
            .code(),
        Some("asr_profile_invalid")
    );
}

#[tokio::test]
async fn asr_host_requires_current_qwen_load_and_matching_revision() {
    let mut host = host();
    let peer = attach_mock_worker_frames(&mut host, |request, _| {
        assert!(matches!(request, WorkerRequest::Load { .. }));
        vec![loaded(request.req_id().unwrap(), Some("unit-asr-v1"))]
    });
    let model = host
        .load_model(&artifact("safetensors-package"), &config())
        .await
        .unwrap();
    assert_eq!(
        host.asr_transcribe(&model, input(false, None))
            .await
            .unwrap_err()
            .code(),
        Some(ERR_MODEL_UNSUPPORTED)
    );
    let asr = host
        .load_model(&artifact(QWEN3_ASR_FORMAT), &config())
        .await
        .unwrap();
    host.kill_current().await;
    let requests = peer.await.unwrap();
    assert_eq!(requests.len(), 2);
    assert!(
        matches!(&requests[1].0, WorkerRequest::Load { artifact_path, artifact_digest, format, .. }
        if artifact_path == "/models/asr/load.json" && artifact_digest == "sha256:test-manifest" && format == QWEN3_ASR_FORMAT)
    );

    for revision in [None, Some("wrong-revision")] {
        let peer = attach_mock_worker_frames(&mut host, move |request, _| {
            assert!(matches!(request, WorkerRequest::Load { .. }));
            vec![loaded(request.req_id().unwrap(), revision)]
        });
        assert_eq!(
            host.asr_transcribe(&asr, input(false, None))
                .await
                .unwrap_err()
                .code(),
            Some("asr_revision_mismatch")
        );
        assert_eq!(peer.await.unwrap().len(), 1);
    }
}

#[tokio::test]
async fn asr_host_refuses_a_small_negotiated_frame_before_sending_load() {
    let mut host = host();
    let peer =
        attach_mock_worker_frames(&mut host, |_, _| panic!("undersized LOAD reached worker"));
    host.connection.as_mut().unwrap().max_frame = 63_897_599;
    let refusal = host
        .load_model(&artifact(QWEN3_ASR_FORMAT), &config())
        .await
        .unwrap_err();
    assert_eq!(refusal.code(), Some("asr_frame_limit"));
    host.kill_current().await;
    assert!(peer.await.unwrap().is_empty());
}

#[tokio::test]
async fn asr_host_accepts_immediate_stop_empty_forcing_and_multi_token_trace() {
    for (observe, forced, output_ids) in [
        (false, None, vec![STOP]),
        (true, None, vec![STOP]),
        (true, Some(vec![]), vec![STOP]),
        (true, Some(vec![41, 79]), vec![41, 79, STOP]),
    ] {
        let mut host = host();
        let sent_ids = output_ids.clone();
        let sent_forcing = forced.clone();
        let peer = attach_mock_worker_frames(&mut host, move |request, raw| {
            let req_id = request.req_id().unwrap();
            match request {
                WorkerRequest::Load { .. } => vec![loaded(req_id, Some("unit-asr-v1"))],
                WorkerRequest::AsrTranscribe {
                    forced_ids,
                    model_ref,
                    ..
                } => {
                    assert_eq!(model_ref, "worker-asr");
                    assert_eq!(forced_ids, &sent_forcing);
                    assert_eq!(raw.unwrap(), [0; 512]);
                    let mut frames = vec![progress(req_id, 1)];
                    let steps = observe.then(|| {
                        vec![
                            AsrTokenObservation {
                                top1_id: STOP,
                                margin: 0.75
                            };
                            sent_ids.len()
                        ]
                    });
                    if observe {
                        frames.push(observation(req_id));
                    }
                    frames.push((
                        WorkerResponse::AsrTokens {
                            req_id: req_id.into(),
                            count: sent_ids.len(),
                            observe,
                            peak_device_memory_bytes: observe.then_some(4096),
                        },
                        Some(encode_asr_tokens_frame(&sent_ids, steps.as_deref()).unwrap()),
                    ));
                    frames
                }
                other => panic!("unexpected request {other:?}"),
            }
        });
        let model = host
            .load_model(&artifact(QWEN3_ASR_FORMAT), &config())
            .await
            .unwrap();
        let out = host
            .asr_transcribe(&model, input(observe, forced))
            .await
            .unwrap();
        assert_eq!(out.tokens.ids, output_ids);
        assert_eq!(out.peak_device_memory_bytes, observe.then_some(4096));
        assert_eq!(
            out.tokens.observations.as_ref().map(Vec::len),
            observe.then_some(output_ids.len())
        );
        assert_eq!(
            out.encoder_output.as_ref().map(Vec::len),
            observe.then_some(8192)
        );
        host.kill_current().await;
        assert_eq!(peer.await.unwrap().len(), 2);
    }
}

#[tokio::test]
async fn asr_host_rejects_late_progress_and_wrong_forced_count() {
    for late_progress in [true, false] {
        let mut host = host();
        let peer = attach_mock_worker_frames(&mut host, move |request, _| {
            let req_id = request.req_id().unwrap();
            if matches!(request, WorkerRequest::Load { .. }) {
                return vec![loaded(req_id, Some("unit-asr-v1"))];
            }
            let mut frames = vec![progress(req_id, 1), observation(req_id)];
            if late_progress {
                frames.push(progress(req_id, 2));
            } else {
                // Zero is a valid raw frame length for this header but never a
                // valid forced response, even when the forced input list is empty.
                frames.push((
                    WorkerResponse::AsrTokens {
                        req_id: req_id.into(),
                        count: 0,
                        observe: true,
                        peak_device_memory_bytes: None,
                    },
                    Some(vec![]),
                ));
            }
            frames
        });
        let model = host
            .load_model(&artifact(QWEN3_ASR_FORMAT), &config())
            .await
            .unwrap();
        let error = host
            .asr_transcribe(&model, input(true, Some(vec![])))
            .await
            .unwrap_err();
        let WorkerHostError::EngineCrashed { detail, .. } = error else {
            panic!("{error:?}");
        };
        assert!(
            detail.contains(if late_progress {
                "PROGRESS after transcription observation started"
            } else {
                "one entry after prefill and each forced id"
            }),
            "{detail}"
        );
        assert_eq!(peer.await.unwrap().len(), 2);
    }
}

#[tokio::test]
async fn asr_host_reports_injected_prefill_stall_as_no_progress_hang() {
    let mut host = host();
    let peer = attach_mock_worker_frames(&mut host, |request, _| {
        let req_id = request.req_id().unwrap();
        match request {
            WorkerRequest::Load { .. } => vec![loaded(req_id, Some("unit-asr-v1"))],
            WorkerRequest::AsrTranscribe { .. } => vec![progress(req_id, 3)],
            other => panic!("unexpected request {other:?}"),
        }
    });
    let model = host
        .load_model(&artifact(QWEN3_ASR_FORMAT), &config())
        .await
        .unwrap();
    host.test_idle_window = Some(Duration::from_millis(100));
    let error = host
        .asr_transcribe(&model, input(true, None))
        .await
        .unwrap_err();
    let WorkerHostError::EngineCrashed { stage, detail, .. } = error else {
        panic!("{error:?}");
    };
    assert_eq!(stage, "asr_transcribe");
    assert!(
        detail.contains("no-progress hang: ASR_TRANSCRIBE"),
        "{detail}"
    );
    assert!(detail.contains("completed=3 phase=Inference"), "{detail}");
    assert_eq!(host.health_snapshot().crash_count_window, 1);
    assert_eq!(peer.await.unwrap().len(), 2);
}
