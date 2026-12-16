#![cfg(test)]

#[cfg(unix)]
use super::test_support::*;
use super::*;

#[test]
fn nonce_is_hex16() {
    let nonce = nonce_hex16();
    assert_eq!(nonce.len(), 16);
    assert!(nonce.chars().all(|ch| ch.is_ascii_hexdigit()));
}

/// Dropping a `WorkerEngine` from a thread that is driving a tokio
/// runtime must not panic. The fleet hit exactly this: module state
/// teardown under `serve_with_handle` dropped engine values held in
/// collections, and the old Drop called `Runtime::block_on` (and then
/// implicitly `Runtime::drop`) on the async worker thread — both panic
/// there, and a panic in Drop truncates the rest of state teardown.
#[tokio::test]
async fn worker_engine_drop_inside_async_context_does_not_panic() {
    let engine = WorkerEngine::new(WorkerHostConfig::new("unused-worker", std::env::temp_dir()))
        .expect("engine constructs");
    // Directly dropping in the async context reproduces the fleet panic
    // with the old Drop; with the teardown-thread Drop it must succeed.
    drop(engine);
}

/// The engine must WAIT for its teardown thread, not merely start it.
///
/// Holding the host mutex stalls teardown deterministically, which stands in
/// for the real stall (a wedged child that will not reap). If `Drop` returns
/// promptly the wait is gone, and shutdown is back to racing `main` with the
/// child reaped only by socket EOF. The assertion is on ELAPSED TIME rather
/// than on an error, because a drop that skipped the wait still succeeds.
#[tokio::test]
async fn worker_engine_drop_waits_for_its_teardown_thread() {
    let budget = Duration::from_millis(400);
    let mut engine =
        WorkerEngine::new(WorkerHostConfig::new("unused-worker", std::env::temp_dir()))
            .expect("engine constructs");
    engine.teardown_budget = budget;
    let host = Arc::clone(&engine.host);

    let held = host.lock().expect("host mutex");
    let started = Instant::now();
    drop(engine);
    let waited = started.elapsed();
    drop(held);

    assert!(
        waited >= budget,
        "drop returned in {waited:?} without waiting out its {budget:?} budget, so the \
             teardown thread was started and abandoned"
    );
    // An upper bound as well: waiting materially past the budget would mean
    // the bound is not doing its job either.
    assert!(
        waited < budget * 5,
        "drop waited {waited:?}, far past its {budget:?} budget"
    );
}

/// The companion: with nothing stalling teardown, the drop must return
/// quickly rather than always paying the budget. Without this, the test
/// above would pass over an implementation that slept unconditionally.
#[tokio::test]
async fn worker_engine_drop_returns_promptly_when_teardown_is_free() {
    let mut engine =
        WorkerEngine::new(WorkerHostConfig::new("unused-worker", std::env::temp_dir()))
            .expect("engine constructs");
    engine.teardown_budget = Duration::from_secs(30);

    let started = Instant::now();
    drop(engine);
    let waited = started.elapsed();

    assert!(
        waited < Duration::from_secs(5),
        "an unobstructed teardown took {waited:?}; drop is paying its budget rather than \
             waiting for completion"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn rejects_stale_worker_nonce() {
    use synapse_core::worker_framing::write_json_frame;
    use synapse_core::worker_socket_path;
    use synapse_core::{WorkerHello, WORKER_PROTOCOL_VERSION};
    use tokio::net::UnixStream;

    let tmp = PathBuf::from(format!("/tmp/synh-{}", nonce_hex16()));
    let path = worker_socket_path(&tmp, "nonce-test");
    let listener = synapse_core::bind_listener(&path).unwrap();
    let client = tokio::spawn(async move {
        let mut stream = UnixStream::connect(&path).await.unwrap();
        let hello = WorkerHello {
            v: WORKER_PROTOCOL_VERSION,
            nonce: "wrongnonce00000".to_string(),
            engine: EngineIdentity {
                engine: "test".to_string(),
                version: "0".to_string(),
                build_flags: BTreeMap::new(),
            },
            pid: 1,
            max_frame: DEFAULT_MAX_FRAME_BYTES,
            manifest_digest: None,
            kernel_revision: None,
            packed: None,
        };
        write_json_frame(&mut stream, &hello, DEFAULT_MAX_FRAME_BYTES)
            .await
            .unwrap();
    });
    let error: WorkerHostError = synapse_core::accept_worker_handshake(
        listener,
        "expectednonce000",
        DEFAULT_MAX_FRAME_BYTES,
        Duration::from_secs(1),
    )
    .await
    .expect_err("wrong nonce must be rejected")
    .into();
    assert!(
        matches!(error, WorkerHostError::Protocol(message) if message.contains("rejected worker HELLO"))
    );
    client.await.unwrap();
}

#[test]
fn owned_cuda_model_ids_isolate_crash_keys_for_equal_specs() {
    let path = PathBuf::from("/models/shared.safetensors");
    let mut runtime = RuntimeConfig::default();
    runtime
        .values
        .insert("runtime_revision".to_string(), "v1".to_string());
    let first = crash_key(&path, &runtime, Some("synapse-owned-cuda-first"));
    let second = crash_key(&path, &runtime, Some("synapse-owned-cuda-second"));
    assert_ne!(first, second);
    assert!(first.contains("stable_model_worker_id"));
}

#[tokio::test(start_paused = true)]
async fn quarantine_and_release_notify_findings_only_on_transitions() {
    let notify = Arc::new(tokio::sync::Notify::new());
    let mut config = WorkerHostConfig::new("unused-worker", ".");
    config.catalog_lane = Some("lane".into());
    config.crash_budget = CrashBudget { max_crashes: 1 };
    config.findings_changed = Some(notify.clone());
    let mut host = WorkerHost::new(config);
    let now = Instant::now();
    host.clock = Some(now);
    assert!(host.record_crash("model".into()));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), notify.notified())
            .await
            .is_ok()
    );
    assert!(host.record_crash("model".into()));
    assert!(
        tokio::time::timeout(Duration::from_millis(1), notify.notified())
            .await
            .is_err()
    );
    host.clock = Some(now + QUARANTINE_COOLDOWN);
    assert!(host.quarantine_error("model").is_none());
    assert!(
        tokio::time::timeout(Duration::from_millis(1), notify.notified())
            .await
            .is_ok()
    );
    assert!(host.quarantine_error("model").is_none());
    assert!(
        tokio::time::timeout(Duration::from_millis(1), notify.notified())
            .await
            .is_err()
    );
}

#[test]
fn fault_health_does_not_recover_with_elapsed_time() {
    let mut config = WorkerHostConfig::new("/bin/false", "/tmp/synh-health");
    config.crash_budget = CrashBudget { max_crashes: 3 };
    let mut host = WorkerHost::new(config);

    assert!(!host.health_snapshot().degraded);
    assert!(!host.record_crash("model-a".to_string()));
    let degraded = host.health_snapshot();
    assert!(degraded.degraded);
    assert_eq!(degraded.crash_count_window, 1);

    std::thread::sleep(Duration::from_millis(10));
    let recovered = host.health_snapshot();
    assert!(recovered.degraded);
    assert_eq!(recovered.crash_count_window, 1);
}

#[test]
fn worker_crash_preserves_models_for_lazy_reload() {
    let mut host = WorkerHost::new(WorkerHostConfig::new(
        "/bin/false",
        "/tmp/synh-preserve-models",
    ));
    let mut runtime_config = RuntimeConfig::default();
    runtime_config
        .values
        .insert("artifact_path".to_string(), "/tmp/model.gguf".to_string());
    host.loaded_models.insert(
        "stable-model".to_string(),
        LoadedWorkerModel {
            crash_key: "model-key".to_string(),
            asr_residency: None,
            artifact: ValidatedArtifact {
                digest: "sha256:test".to_string(),
                format: "gguf".to_string(),
            },
            runtime_config,
            worker_model_ref: Some("worker-model-0".to_string()),
            dims: 0,
            cold_load_ms: 0,
            buckets: None,
        },
    );

    host.forget_worker_model_refs();

    let tracked = host.loaded_models.get("stable-model").unwrap();
    assert_eq!(tracked.crash_key, "model-key");
    assert_eq!(tracked.artifact.format, "gguf");
    assert!(tracked.worker_model_ref.is_none());
}

#[cfg(unix)]
fn host_for_engine(engine: &str) -> WorkerHost {
    let mut config = WorkerHostConfig::new("/bin/false", std::env::temp_dir());
    config.engine_identity = Some(EngineIdentity {
        engine: engine.to_string(),
        version: "test".to_string(),
        build_flags: BTreeMap::new(),
    });
    WorkerHost::new(config)
}

#[cfg(unix)]
fn runtime_config(extra: &[(&str, &str)]) -> RuntimeConfig {
    let mut config = RuntimeConfig::default();
    config
        .values
        .insert("artifact_path".to_string(), "/tmp/model.bin".to_string());
    for (key, value) in extra {
        config.values.insert(key.to_string(), value.to_string());
    }
    config
}

#[cfg(unix)]
fn artifact() -> ValidatedArtifact {
    ValidatedArtifact {
        digest: "sha256:package".to_string(),
        format: "safetensors-package".to_string(),
    }
}

/// Answers LOAD with LOADED (or with the ERR code named by the
/// `test_error` runtime key), and scores each rerank input by the sum of
/// its ids so a test can tell which ids were scored in which order.
#[cfg(unix)]
fn rerank_mock(request: &WorkerRequest, raw: Option<&[u8]>) -> (WorkerResponse, Option<Vec<u8>>) {
    match request {
        WorkerRequest::Load {
            req_id,
            runtime_config,
            ..
        } => match runtime_config.get("test_error") {
            Some(code) => (
                WorkerResponse::Err {
                    req_id: Some(req_id.clone()),
                    code: code.clone(),
                    msg: "refused before reading weights".to_string(),
                    memory_admission: None,
                },
                None,
            ),
            None => (
                WorkerResponse::Loaded {
                    req_id: req_id.clone(),
                    model_ref: "mock:0".to_string(),
                    dims: 0,
                    cold_load_ms: 0,
                    buckets: None,
                    ane_cached_shapes: None,
                    transcribe_revision: None,
                    asr_revision: None,
                    asr_residency: None,
                },
                None,
            ),
        },
        WorkerRequest::RerankSequences {
            req_id, sequences, ..
        } => {
            let ids = synapse_core::decode_i32_frame(raw.unwrap()).unwrap();
            let mut offset = 0;
            let scores = sequences
                .iter()
                .map(|sequence| {
                    let slice = &ids[offset..offset + sequence.n_tokens];
                    offset += sequence.n_tokens;
                    slice.iter().sum::<i32>() as f32
                })
                .collect::<Vec<_>>();
            assert_eq!(offset, ids.len(), "raw frame holds exactly the sequences");
            (
                WorkerResponse::Scores {
                    req_id: req_id.clone(),
                },
                Some(synapse_core::encode_f32_frame(&scores)),
            )
        }
        WorkerRequest::Rerank {
            req_id, candidates, ..
        } => (
            WorkerResponse::Scores {
                req_id: req_id.clone(),
            },
            Some(synapse_core::encode_f32_frame(&vec![0.5; candidates.len()])),
        ),
        other => (WorkerResponse::unsupported_request(other), None),
    }
}

#[cfg(unix)]
#[tokio::test]
async fn owned_lanes_send_composed_sequences_and_keep_candidate_order() {
    let sequences: Vec<Vec<u32>> = vec![
        vec![1, 500, 2, 900, 901, 2],
        vec![1, 500, 2, 7, 2],
        vec![1, 500, 2, 40, 41, 42, 43, 2],
        vec![1, 500, 2, 3000, 2],
    ];
    for engine in synapse_core::OWNED_WORKER_HELLO_ENGINES {
        let mut host = host_for_engine(engine);
        let mock = attach_mock_worker(&mut host, rerank_mock);
        assert_eq!(host.request_count(), 0);
        let model = host
            .load_model(&artifact(), &runtime_config(&[]))
            .await
            .unwrap();
        let scores = host
            .rerank(
                &model,
                RerankRequest {
                    query: Vec::new(),
                    candidates: sequences.clone(),
                },
            )
            .await
            .unwrap();
        let expected: Vec<f32> = sequences
            .iter()
            .map(|sequence| sequence.iter().sum::<u32>() as f32)
            .collect();
        assert_eq!(
            scores.scores, expected,
            "{engine} scores keep candidate order"
        );
        let requests = host.request_count();
        drop(host);

        let seen = mock.await.unwrap();
        assert_eq!(requests, seen.len() as u64);
        assert_eq!(requests, 2);
        let (request, raw) = &seen[1];
        let WorkerRequest::RerankSequences {
            sequences: sent, ..
        } = request
        else {
            panic!("{engine} must receive RERANK_SEQUENCES, got {request:?}");
        };
        assert_eq!(sent.len(), sequences.len());
        let ids = synapse_core::decode_i32_frame(raw.as_deref().unwrap()).unwrap();
        let mut offset = 0;
        for (sent, fixture) in sent.iter().zip(&sequences) {
            let delivered = &ids[offset..offset + sent.n_tokens];
            offset += sent.n_tokens;
            let fixture: Vec<i32> = fixture.iter().map(|id| *id as i32).collect();
            assert_eq!(
                delivered,
                fixture.as_slice(),
                "{engine} sequences arrive unchanged"
            );
        }
        assert_eq!(offset, ids.len());
    }
}

#[cfg(unix)]
#[tokio::test]
async fn llama_lane_keeps_the_segment_rerank_frame() {
    let mut host = host_for_engine(LLAMA_WORKER_ENGINE);
    let mock = attach_mock_worker(&mut host, rerank_mock);
    let model = host
        .load_model(&artifact(), &runtime_config(&[]))
        .await
        .unwrap();
    host.rerank(
        &model,
        RerankRequest {
            query: vec![10, 11],
            candidates: vec![vec![20], vec![30, 31, 32]],
        },
    )
    .await
    .unwrap();
    drop(host);
    let seen = mock.await.unwrap();
    let (request, raw) = &seen[1];
    assert!(matches!(
        request,
        WorkerRequest::Rerank { query_n_tokens: 2, candidates, .. } if candidates.len() == 2
    ));
    assert_eq!(
        synapse_core::decode_i32_frame(raw.as_deref().unwrap()).unwrap(),
        vec![10, 11, 20, 30, 31, 32]
    );
}

#[cfg(unix)]
#[tokio::test]
async fn owned_rerank_refuses_an_uncomposed_query_segment() {
    let mut host = host_for_engine("owned-vulkan");
    let _mock = attach_mock_worker(&mut host, rerank_mock);
    let model = host
        .load_model(&artifact(), &runtime_config(&[]))
        .await
        .unwrap();
    let error = host
        .rerank(
            &model,
            RerankRequest {
                query: vec![1, 2],
                candidates: vec![vec![3]],
            },
        )
        .await
        .expect_err("owned lanes never assemble pairs themselves");
    assert!(matches!(error, WorkerHostError::Protocol(message) if message.contains("composed")));
}

#[cfg(unix)]
#[tokio::test]
async fn load_forwards_profile_and_operation_and_surfaces_typed_refusals() {
    let mut host = host_for_engine("ane-direct-worker");
    let mock = attach_mock_worker(&mut host, rerank_mock);
    host.load_model(
        &artifact(),
        &runtime_config(&[
            (
                synapse_core::LOAD_RUNTIME_PROFILE,
                "gte-reranker-modernbert-base.ane-direct-worker",
            ),
            (synapse_core::LOAD_RUNTIME_OPERATION, "rerank"),
        ]),
    )
    .await
    .unwrap();
    for code in [
        synapse_core::ERR_MODEL_UNSUPPORTED,
        synapse_core::ERR_OPERATION_MISMATCH,
        synapse_core::ERR_PACKAGE_DIGEST_MISMATCH,
        synapse_core::ERR_HEAD_TENSOR_MISSING,
    ] {
        let error = host
            .load_model(&artifact(), &runtime_config(&[("test_error", code)]))
            .await
            .expect_err("the worker refuses this LOAD");
        assert!(
            matches!(&error, WorkerHostError::WorkerErr { code: got, .. } if got == code),
            "{code}: {error}"
        );
        assert_eq!(error.code(), Some(code));
        assert!(error.to_string().contains(code));
    }
    drop(host);
    let seen = mock.await.unwrap();
    let WorkerRequest::Load {
        runtime_config,
        artifact_digest,
        ..
    } = &seen[0].0
    else {
        panic!("first request is LOAD");
    };
    assert_eq!(
        runtime_config.get("profile").map(String::as_str),
        Some("gte-reranker-modernbert-base.ane-direct-worker")
    );
    assert_eq!(
        runtime_config.get("operation").map(String::as_str),
        Some("rerank")
    );
    assert_eq!(artifact_digest, "sha256:package");
}

#[cfg(unix)]
#[tokio::test]
async fn hello_binding_refusal_is_distinct_from_load_refusals() {
    use synapse_core::worker_framing::write_json_frame;
    use tokio::net::UnixStream;

    let tmp = PathBuf::from(format!("/tmp/synh-bind-{}", nonce_hex16()));
    let path = synapse_core::worker_socket_path(&tmp, "binding-test");
    let listener = synapse_core::bind_listener(&path).unwrap();
    let client_path = path.clone();
    let client = tokio::spawn(async move {
        let mut stream = UnixStream::connect(&client_path).await.unwrap();
        let hello = serde_json::json!({
            "v": synapse_core::WORKER_PROTOCOL_VERSION,
            "nonce": "0123456789abcdef",
            "engine": { "engine": "owned-cuda", "version": "0", "build_flags": {} },
            "pid": 1,
            "max_frame": DEFAULT_MAX_FRAME_BYTES,
            "manifest_digest": "b".repeat(64),
            "kernel_revision": "cuda-kernel-v1",
        });
        write_json_frame(&mut stream, &hello, DEFAULT_MAX_FRAME_BYTES)
            .await
            .unwrap();
    });
    let expected = ExpectedHelloBinding {
        manifest_digest: "a".repeat(64),
        kernel_revision: "cuda-kernel-v1".to_string(),
    };
    let error: WorkerHostError =
        synapse_core::accept_worker_handshake_with_engine_and_protocol_version(
            listener,
            "0123456789abcdef",
            DEFAULT_MAX_FRAME_BYTES,
            Duration::from_secs(1),
            Some("owned-cuda"),
            None,
            Some(&expected),
        )
        .await
        .expect_err("a worker built from another manifest is refused")
        .into();
    assert!(matches!(
        &error,
        WorkerHostError::HelloRefused { code, .. } if code == synapse_core::ERR_MANIFEST_MISMATCH
    ));
    assert_eq!(error.code(), Some(synapse_core::ERR_MANIFEST_MISMATCH));
    assert!(error
        .to_engine_error(EngineErrorStage::Load)
        .retry_after_ms
        .is_none());
    client.await.unwrap();
    let _ = std::fs::remove_file(path);
}
