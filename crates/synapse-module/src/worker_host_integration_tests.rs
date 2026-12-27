use crate::worker_host::ane_residency::{AneResidencyError, AneShapeWorker};
use crate::worker_host::test_support::{progress::*, quarantine::*};
use crate::worker_host::*;
use crate::*;
use std::time::{Duration, Instant};
use synapse_core::{EngineErrorStage, TokenBatch};

#[tokio::test]
async fn vulkan_load_oom_is_retryable_without_counting_as_a_crash() {
    use synapse_core::{
        ValidatedArtifact, WorkerRequest, WorkerResponse, VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED,
    };

    let lane = "catalog-test-vulkan";
    let mut config = WorkerHostConfig::new("/bin/false", std::env::temp_dir());
    config.catalog_lane = Some(lane.into());
    let mut host = WorkerHost::new(config);
    let peer = crate::worker_host::test_support::attach_mock_worker(&mut host, |request, _| {
        let WorkerRequest::Load {
            req_id,
            artifact_path,
            ..
        } = request
        else {
            panic!("expected LOAD")
        };
        if artifact_path == "fixture-admission" {
            return (
                synapse_core::SpeechMemoryRefusal {
                    needed_bytes: 4096,
                    free_bytes: 2048,
                }
                .response(req_id.clone()),
                None,
            );
        }
        let code = if artifact_path == "fixture-oom" {
            VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED
        } else {
            artifact_path.strip_prefix("fixture-").unwrap()
        };
        (
            WorkerResponse::Err {
                req_id: Some(req_id.clone()),
                code: code.into(),
                msg: code.into(),
                memory_admission: None,
            },
            None,
        )
    });
    let artifact = ValidatedArtifact {
        digest: "mock".into(),
        format: "safetensors".into(),
    };
    let cfg = |path: &str| RuntimeConfig {
        values: BTreeMap::from([("artifact_path".into(), path.into())]),
    };
    for _ in 0..2 {
        let error = host
            .load_model(&artifact, &cfg("fixture-oom"))
            .await
            .unwrap_err();
        let engine = error.to_engine_error(EngineErrorStage::Load);
        assert_eq!(engine.stage, EngineErrorStage::DeviceMemoryExhausted);
        let wire = crate::worker_error_to_wire(engine, Some(lane));
        assert_eq!(wire.code, "engine_crashed");
        assert!(matches!(wire.class, crate::ErrorClass::Transient));
        assert_eq!(wire.retry_after_ms, Some(250));
        assert_eq!(
            wire.details,
            Some(serde_json::json!({"reason":"device_memory_exhausted"}))
        );
        assert!(wire.safe_to_retry_same_request);
    }
    let error = host
        .load_model(&artifact, &cfg("fixture-admission"))
        .await
        .unwrap_err();
    let wire =
        crate::worker_error_to_wire(error.to_engine_error(EngineErrorStage::Load), Some(lane));
    assert_eq!(wire.code, "engine_crashed");
    assert_eq!(wire.retry_after_ms, Some(30_000));
    assert_eq!(
        wire.details,
        Some(serde_json::json!({"reason":"device_memory_exhausted"}))
    );
    assert!(wire.safe_to_retry_same_request);
    let error = host
        .load_model(&artifact, &cfg("fixture-package_digest_mismatch"))
        .await
        .unwrap_err();
    let wire =
        crate::worker_error_to_wire(error.to_engine_error(EngineErrorStage::Load), Some(lane));
    assert_eq!(wire.code, "artifact_invalid");
    for code in ["vulkan_load_failed", "cuda_probe_failed:CUDA_ERROR_UNKNOWN"] {
        let error = host
            .load_model(&artifact, &cfg(&format!("fixture-{code}")))
            .await
            .unwrap_err();
        let wire =
            crate::worker_error_to_wire(error.to_engine_error(EngineErrorStage::Load), Some(lane));
        assert_eq!(wire.code, "engine_crashed", "{code}");
        assert!(matches!(wire.class, crate::ErrorClass::Transient));
        assert!(wire.safe_to_retry_same_request);
    }
    assert_eq!(host.health_snapshot().crash_count_window, 0);
    assert_eq!(host.health_snapshot().quarantined_models, 0);
    drop(host);
    assert_eq!(peer.await.unwrap().len(), 6);
}

// A worker that dies or stops reporting while it loads proves nothing about the
// model's files, so the caller is told to try again, not that the model is bad.
#[tokio::test(start_paused = true)]
async fn a_worker_that_dies_or_stalls_while_loading_is_retryable() {
    let artifact = synapse_core::ValidatedArtifact {
        digest: "mock".into(),
        format: "safetensors".into(),
    };
    let cfg = RuntimeConfig {
        values: BTreeMap::from([("artifact_path".into(), "fixture".into())]),
    };
    for stalls in [false, true] {
        let mut host = WorkerHost::new(WorkerHostConfig::new("/bin/false", std::env::temp_dir()));
        // This worker reads the request and never answers. Ending its task
        // closes the connection, as a dying process does.
        let worker =
            crate::worker_host::test_support::attach_mock_worker_frames(&mut host, |_, _| vec![]);
        if !stalls {
            worker.abort();
            let _ = worker.await;
        }
        let error = host.load_model(&artifact, &cfg).await.unwrap_err();
        assert!(
            matches!(&error, WorkerHostError::EngineCrashed { stage, .. } if stage == "load"),
            "{error}"
        );
        assert_eq!(host.health_snapshot().crash_count_window, 1);
        let wire = crate::worker_error_to_wire(
            error.to_engine_error(EngineErrorStage::Load),
            Some("catalog-test-cuda"),
        );
        assert_eq!(wire.code, "engine_crashed", "stalls: {stalls}");
        assert!(matches!(wire.class, crate::ErrorClass::Transient));
        assert!(wire.retry_after_ms.is_some() && wire.safe_to_retry_same_request);
    }
}

#[tokio::test]
async fn quarantined_catalog_lane_returns_transient_engine_crashed_with_remaining_cooldown() {
    let (mut host, model, root) = quarantined_host(true).await;
    let before = host.request_count();
    let error = host.embed_batch(&model, batch()).await.unwrap_err();
    let wire = crate::worker_error_to_wire(
        error.to_engine_error(EngineErrorStage::Inference),
        Some("catalog-test-vulkan"),
    );
    assert_eq!(wire.code, "engine_crashed");
    assert!(matches!(wire.class, crate::ErrorClass::Transient));
    assert_eq!(wire.retry_after_ms, Some(600_000));
    let mut details = wire.details.unwrap();
    crate::cause_baseline_tests::assert_causes(&details, &["model_resting"]);
    crate::cause_baseline_tests::strip_causes(&mut details);
    assert_eq!(
        details,
        serde_json::json!({"lane_id":"catalog-test-vulkan","quarantined":true})
    );
    assert!(wire.safe_to_retry_same_request);
    assert_eq!(
        host.request_count(),
        before,
        "quarantine must refuse without worker dispatch"
    );
    std::fs::remove_dir_all(root).unwrap();
}

// Preload lanes (llama generation) have no manual re-check either, so a
// quarantine must answer transiently and lift after the same cool-down.
#[tokio::test]
async fn quarantined_preload_lane_answers_transiently_and_recovers_after_cooldown() {
    let (mut host, model, root) = quarantined_host(false).await;
    let error = host.embed_batch(&model, batch()).await.unwrap_err();
    let wire =
        crate::worker_error_to_wire(error.to_engine_error(EngineErrorStage::Inference), None);
    assert_eq!(wire.code, "engine_crashed");
    assert!(matches!(wire.class, crate::ErrorClass::Transient));
    assert_eq!(wire.retry_after_ms, Some(600_000));
    crate::cause_baseline_tests::assert_error_sample("search-worker-rests", "embed.query", &wire);
    let detail = wire.details.unwrap();
    assert_eq!(detail["quarantined"], true);
    crate::cause_baseline_tests::assert_causes(&detail, &["model_resting"]);
    host.advance_clock_for_test(QUARANTINE_COOLDOWN);
    assert_eq!(host.health_snapshot().quarantined_models, 1);
    let after = host.embed_batch(&model, batch()).await;
    assert!(
        !matches!(after, Err(WorkerHostError::Quarantined { .. })),
        "quarantine must lift after the cool-down: {after:?}"
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn live_worker_deadline_drains_before_next_correct_response() {
    // Three 50 ms progress units: the work outlasts the 100 ms deadline.
    let (host, model, peer) = live_host_with_work(3, Duration::from_millis(50)).await;
    let owner_host = Arc::clone(&host);
    let first_model = model.clone();
    let started = Instant::now();
    let owner = tokio::spawn(async move {
        owner_host
            .lock()
            .await
            .embed_batch(
                &first_model,
                TokenBatch {
                    items: vec![vec![7]],
                },
            )
            .await
            .map_err(|error| error.to_engine_error(EngineErrorStage::Inference))
    });
    let error = crate::await_worker_completion(
        owner,
        Some(tokio::time::Instant::now() + Duration::from_millis(100)),
        None,
    )
    .await
    .unwrap_err();
    assert_eq!(error.code, "deadline_exceeded");
    // The deadline_exceeded code is what shows the caller was answered before
    // the work finished; the bound only catches a hang on a loaded runner.
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "deadline must answer before native work finishes"
    );
    let mut host = host.lock().await;
    let result = host
        .embed_batch(
            &model,
            TokenBatch {
                items: vec![vec![9]],
            },
        )
        .await
        .unwrap();
    assert_eq!(
        result,
        vec![vec![9.0]],
        "the second caller must not receive the abandoned result 7"
    );
    assert_eq!(host.health_snapshot().crash_count_window, 0);
    assert_eq!(host.worker_generation_for_test(), 1);
    host.shutdown_for_test().await;
    peer.await.unwrap();
}

#[tokio::test]
async fn two_consecutive_ane_hangs_use_catalog_quarantine() {
    let (channel, _, starts) = worker_host::ane_residency::ane_quarantine_support::channel().await;
    for _ in 0..2 {
        assert!(matches!(
            worker_host::ane_residency::ane_quarantine_support::infer(&channel).await,
            Err(AneResidencyError::Channel(_))
        ));
        channel.restart().await.unwrap();
    }
    assert_eq!(
        starts.load(Ordering::Relaxed),
        2,
        "quarantine confirms exit without spawning again"
    );
    let error = worker_host::ane_residency::ane_quarantine_support::infer(&channel)
        .await
        .unwrap_err();
    assert!(matches!(error, AneResidencyError::Quarantined { .. }));
    let wire = crate::ane_lane_error_to_wire(error, "catalog-ane-test");
    assert_eq!(wire.code, "engine_crashed");
    assert!(wire.retry_after_ms.unwrap() > 0);
    let mut details = wire.details.unwrap();
    crate::cause_baseline_tests::assert_causes(&details, &["model_resting"]);
    crate::cause_baseline_tests::strip_causes(&mut details);
    assert_eq!(
        details,
        serde_json::json!({"lane_id":"catalog-ane-test","quarantined":true})
    );
}
