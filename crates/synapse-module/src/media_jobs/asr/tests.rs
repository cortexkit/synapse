use super::*;
use crate::media_jobs::tests::{
    audio, call, cleanup, done, duration_request, fixture, request, MODEL,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use synapse_core::{
    EngineError, TranscribeOutput as EngineOutput, TranscribeRequest, TranscriptRecord,
};
use transcribe_host::{TranscribeHost, TranscribeProfile};

const ASR: &str = catalog::qwen_asr::MODEL;

pub(in crate::media_jobs) fn asr_fixture(
    label: &str,
    companion_installed: bool,
) -> (PathBuf, Arc<ModuleState>) {
    let (root, mut state) = fixture(label, companion_installed);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    // Include a language Qwen supports but Parakeet does not, and leave Thai untested.
    runtime
        .release_catalog
        .models
        .iter_mut()
        .find(|entry| entry.id == ASR)
        .unwrap()
        .languages = Some(["en", "ja"].map(str::to_owned).to_vec());
    let entry = state.runtime.release_catalog.entry(ASR).unwrap();
    state
        .store
        .sqlite()
        .with_conn_fenced(|tx| {
            for backend in &entry.backends {
                tx.execute(
                    "INSERT INTO catalog_installs VALUES(?1,?2,?3)",
                    params![entry.id, entry.manifest_digest(), backend.backend],
                )?;
            }
            Ok(())
        })
        .unwrap();
    *state.runtime.media.runner.lock().unwrap() = None;
    (root, state)
}

fn asr_request(id: &str) -> Value {
    let mut params = request(id);
    params["model"] = json!(ASR);
    params
}

fn companion_backend(state: &ModuleState) -> (&catalog::CatalogEntry, &catalog::CatalogBackend) {
    let (_, backend) = select(state, ASR).unwrap();
    resolve_companion(&state.runtime, &backend).unwrap()
}

pub(in crate::media_jobs) async fn preload_companion(
    state: &ModuleState,
    run: impl Fn(TranscribeRequest) -> Result<EngineOutput, EngineError> + Send + 'static,
) {
    let (entry, backend) = companion_backend(state);
    let profile = TranscribeProfile::pinned(backend.profile.as_deref().unwrap()).unwrap();
    lane_cache(&state.runtime, &backend.lane_id(&entry.id))
        .lock()
        .await
        .host = Some(TranscribeHost::in_process_for_test(profile, run));
}

fn output(request: TranscribeRequest, triples: Vec<TranscriptRecord>) -> EngineOutput {
    assert!(
        !request.observe,
        "the companion does not need certification tensors"
    );
    EngineOutput {
        valid_encoder_frames: synapse_speech::valid_encoder_frames(
            request.valid_mel_frames as u64 * 160,
        ) as usize,
        triples,
        observation: None,
    }
}

pub(in crate::media_jobs) fn heard_speech(
    request: TranscribeRequest,
) -> Result<EngineOutput, EngineError> {
    let token_id = |piece: &str| {
        let tokenizer = synapse_speech::Tokenizer::pinned();
        (0..8192)
            .find(|&id| tokenizer.piece(id).is_ok_and(|value| value == piece))
            .unwrap() as i32
    };
    Ok(output(
        request,
        vec![
            TranscriptRecord {
                token_id: token_id("▁the"),
                frame_index: 1,
                duration: 1,
            },
            TranscriptRecord {
                token_id: token_id("▁and"),
                frame_index: 4,
                duration: 1,
            },
        ],
    ))
}

fn generated(text: &str, hinted: bool) -> Vec<u32> {
    generated_in(text, (!hinted).then_some("English"))
}

fn generated_in(text: &str, language: Option<&str>) -> Vec<u32> {
    let tokenizer = qwen::Tokenizer::pinned();
    let mut ids = Vec::new();
    if let Some(language) = language {
        ids = tokenizer.encode(&format!("language {language}")).unwrap();
        ids.push(qwen::ASR_TEXT);
    }
    ids.extend(tokenizer.encode(text).unwrap());
    ids.push(151645);
    ids
}

async fn submit_and_wait(state: &Arc<ModuleState>, params: Value) -> (String, Value) {
    let job = call(state, "alice", "media.submit", params).await.unwrap();
    let id = job["job_id"].as_str().unwrap().to_owned();
    let status = done(state, &id).await;
    (id, status)
}

#[tokio::test]
async fn media_asr_declares_phrase_bias_and_entry_languages() {
    let (root, state) = asr_fixture("media-asr-declaration", true);
    let declaration = call(&state, "alice", "role.describe", json!({}))
        .await
        .unwrap();
    let actual = declaration["engines"].as_array().unwrap();
    let qwen_engines: Vec<_> = actual
        .iter()
        .filter(|e| e["model"].as_str().unwrap().starts_with(ASR))
        .collect();
    assert!(qwen_engines.iter().any(|e| e["model"] == ASR));
    for engine in qwen_engines {
        let (_, backend) = select(&state, engine["model"].as_str().unwrap()).unwrap();
        assert_eq!(engine["bias_limit"], json!({"unit":"phrase","max":100}));
        assert_eq!(
            engine["max_duration_ms"],
            backend.effective_max_duration_ms().unwrap()
        );
        assert_eq!(engine["languages"], json!(["en", "ja"]));
    }
    assert!(actual
        .iter()
        .filter(|e| e["model"].as_str().unwrap().starts_with(MODEL))
        .all(|e| e.get("bias_limit").is_none()));
    let mut params = asr_request("unsupported-language");
    params["input"]["language"] = json!("th");
    let refusal = call(&state, "alice", "media.submit", params)
        .await
        .unwrap_err();
    assert_eq!(refusal.0["code"], "unsupported");
    assert_eq!(refusal.0["detail"]["field"], "input.language");
    cleanup(root, state).await;
}

fn ranked_terms() -> Vec<String> {
    (0..102).map(|i| format!("Name {i}")).collect()
}

fn with_bias(params: &mut Value) {
    params["input"]["bias"] = json!({
        "terms": ranked_terms().iter().map(|name| json!({"text": name, "weight": 1.0})).collect::<Vec<_>>(),
        "prompt": "not forwarded under a phrase limit"
    });
}

#[tokio::test]
async fn media_asr_silence_skips_word_timing_and_keeps_trim_receipt() {
    let (root, state) = asr_fixture("media-asr-silence", true);
    let asr_calls = Arc::new(AtomicUsize::new(0));
    preload_companion(&state, |_| panic!("silence does not need word times")).await;
    for (name, ids) in [
        ("language-none", generated_in("", Some("None"))),
        ("immediate-stop", vec![151645]),
    ] {
        let count = asr_calls.clone();
        *state.runtime.media.asr_engine.lock().unwrap() = Some(Arc::new(move |_, _| {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(ids.clone())
        }));
        let mut params = asr_request(name);
        params["input"]["words"] = json!(true);
        with_bias(&mut params);
        let (id, status) = submit_and_wait(&state, params).await;
        assert_eq!(status["status"], "done", "{status}");
        let result = call(&state, "alice", "media.result", json!({"job_id":id}))
            .await
            .unwrap();
        assert_eq!(result["no_speech"], true);
        assert_eq!(result["text"], "");
        assert_eq!(result["words"], json!([]));
        assert!(result.get("language").is_none());
        assert_eq!(
            result["bias_applied"],
            json!({"terms_used":100,"terms_dropped":2,"prompt_used":false})
        );
    }
    assert_eq!(asr_calls.load(Ordering::SeqCst), 2);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_asr_aligns_requested_words_after_qwen() {
    let (root, state) = asr_fixture("media-asr-speech", true);
    assert_eq!(state.runtime.execution.available_permits(), 2);
    let (_, backend) = select(&state, ASR).unwrap();
    let lane = backend.lane_id(ASR);
    let calls = Arc::new(AtomicUsize::new(0));
    let companion_calls = calls.clone();
    let execution = state.runtime.execution.clone();
    let samples = synapse_speech::decode_wav(&audio())
        .unwrap()
        .samples_16khz()
        .unwrap();
    let parakeet = synapse_speech::Frontend::new()
        .process_samples(&samples)
        .unwrap();
    preload_companion(&state, move |request| {
        assert_eq!(request.mel, parakeet.values);
        assert_eq!(execution.available_permits(), 1);
        let _embed_permit = execution
            .try_acquire()
            .expect("second permit is free during companion pass");
        assert_eq!(
            companion_calls.fetch_add(1, Ordering::SeqCst),
            1,
            "Qwen must run first, once"
        );
        heard_speech(request)
    })
    .await;
    *state.runtime.media.loader.lock().unwrap() =
        Some(Arc::new(|_| panic!("the loaded companion must be reused")));
    let execution = state.runtime.execution.clone();
    let features = qwen::Frontend::new().process_samples(&samples).unwrap();
    let ranked = ranked_terms();
    let retained: Vec<_> = ranked[..100].iter().map(String::as_str).collect();
    let expected = qwen::Tokenizer::pinned()
        .render(qwen::PromptRequest {
            terms: &retained,
            prompt: None,
            language: Some("en"),
            audio_tokens: features.audio_tokens,
            bias_limit: usize::MAX,
        })
        .unwrap();
    *state.runtime.media.asr_engine.lock().unwrap() = Some(Arc::new(move |selected, request| {
        assert_eq!(selected, lane);
        assert_eq!(calls.fetch_add(1, Ordering::SeqCst), 0);
        assert_eq!(execution.available_permits(), 1);
        let _embed_permit = execution
            .try_acquire()
            .expect("second permit is free during ASR pass");
        assert_eq!(request.mel, features.values);
        assert_eq!(request.prompt_ids, expected.ids);
        assert_eq!(
            (request.span.start, request.span.len),
            (expected.span.start, expected.span.len)
        );
        assert!(!request.observe);
        Ok(generated("the Eira and", true))
    }));
    let mut params = asr_request("speech");
    params["input"]["words"] = json!(true);
    params["input"]["language"] = json!("en");
    with_bias(&mut params);
    let (id, status) = submit_and_wait(&state, params).await;
    assert_eq!(status["status"], "done", "{status}");
    let result = call(&state, "alice", "media.result", json!({"job_id":id}))
        .await
        .unwrap();
    assert_eq!(
        result,
        json!({
            "text":"the Eira and", "language":"en", "no_speech":false,
            "words":[{"text":"the","start_ms":80,"end_ms":160}, {"text":"Eira","start_ms":160,"end_ms":320}, {"text":"and","start_ms":320,"end_ms":400}],
            "bias_applied":{"terms_used":100,"terms_dropped":2,"prompt_used":false}
        })
    );
    assert_eq!(state.runtime.execution.available_permits(), 2);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_asr_companion_failures_leave_requested_words_empty() {
    for mode in [
        "missing",
        "self-check",
        "inference",
        "silence",
        "language",
        "metal-load-memory",
        "metal-request-memory",
    ] {
        let (root, state) = asr_fixture(&format!("media-asr-companion-{mode}"), mode != "missing");
        let (entry, backend) = companion_backend(&state);
        let companion = backend.lane_id(&entry.id);
        let profile = TranscribeProfile::pinned(backend.profile.as_deref().unwrap()).unwrap();
        let qwen_calls = Arc::new(AtomicUsize::new(0));
        let count = qwen_calls.clone();
        *state.runtime.media.asr_engine.lock().unwrap() = Some(Arc::new(move |_, _| {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(generated_in(
                "Qwen heard speech",
                Some(if mode == "language" {
                    "Japanese"
                } else {
                    "English"
                }),
            ))
        }));
        if mode == "self-check" {
            let companion = companion.clone();
            *state.runtime.media.loader.lock().unwrap() = Some(Arc::new(move |lane| {
                assert_eq!(lane, companion);
                // A silence reply doesn't match the speech expected from this fixture.
                Ok(TranscribeHost::in_process_for_test(
                    profile.clone(),
                    |request| Ok(output(request, vec![])),
                ))
            }));
        } else if mode == "metal-load-memory" {
            *state.runtime.media.loader.lock().unwrap() = Some(Arc::new(move |_| {
                Err(transcribe_host::TranscribeHostError::Engine(
                    metal_memory_refusal(),
                ))
            }));
        } else if matches!(mode, "inference" | "metal-request-memory") {
            preload_companion(&state, move |_| {
                if mode == "metal-request-memory" {
                    return Err(metal_memory_refusal());
                }
                Err(EngineError {
                    stage: synapse_core::EngineErrorStage::Inference,
                    risk_class: synapse_core::EngineRiskClass::AbortSafe,
                    message: "injected companion failure".into(),
                    retry_after_ms: None,
                    safe_to_retry_same_request: true,
                })
            })
            .await;
        } else if mode == "silence" {
            preload_companion(&state, |request| Ok(output(request, vec![]))).await;
        } else {
            *state.runtime.media.loader.lock().unwrap() = Some(Arc::new(|_| {
                panic!("absent or incompatible companion must not load")
            }));
        }
        let mut params = asr_request(mode);
        params["input"]["words"] = json!(true);
        let (id, status) = submit_and_wait(&state, params).await;
        assert_eq!(status["status"], "done", "{mode}: {status}");
        let result = call(&state, "alice", "media.result", json!({"job_id":id}))
            .await
            .unwrap();
        assert_eq!(result["text"], "Qwen heard speech");
        assert_eq!(result["words"], json!([]));
        assert_eq!(qwen_calls.load(Ordering::SeqCst), 1);
        cleanup(root, state).await;
    }
}

fn metal_memory_refusal() -> EngineError {
    EngineError {
        stage: synapse_core::EngineErrorStage::DeviceMemoryExhausted,
        risk_class: synapse_core::EngineRiskClass::AbortSafe,
        message: "injected Metal speech memory refusal".into(),
        retry_after_ms: Some(30_000),
        safe_to_retry_same_request: true,
    }
}

#[tokio::test]
async fn media_asr_full_disk_at_first_use_is_named_and_remembered() {
    let full = || std::io::Error::from(std::io::ErrorKind::StorageFull);
    let refusals = [
        // For the workers, and for the Mac's engine.
        host::derivation_error(anyhow::Error::new(full()).context("flush private Q8 object")),
        host::metal_error(synapse_core::AsrEngineError::Files(full())),
    ];
    for mut refusal in refusals {
        // Longer than this test takes.
        refusal.retry_after_ms = Some(60_000);
        let (root, state) = asr_fixture("media-asr-full-disk", true);
        let (entry, backend) = select(&state, ASR).unwrap();
        let passes = Arc::new(AtomicUsize::new(0));
        let loads = Arc::new(AtomicUsize::new(0));
        let count = passes.clone();
        preload_companion(&state, move |request| {
            count.fetch_add(1, Ordering::SeqCst);
            heard_speech(request)
        })
        .await;
        let count = loads.clone();
        *state.runtime.media.asr_loader.lock().unwrap() = Some(Arc::new(move || {
            count.fetch_add(1, Ordering::SeqCst);
            Err(refusal.clone())
        }));
        let (_, status) = submit_and_wait(&state, asr_request("first")).await;
        assert_eq!(status["failure"]["code"], "download_failed", "{status}");
        assert_eq!(status["failure"]["class"], "transient");
        assert_eq!(status["failure"]["detail"]["reason"], "storage_full");

        // Submits look at the lane only while no job holds it.
        let lane = lane_cache(&state.runtime, &backend.lane_id(&entry.id));
        drop(lane.lock().await);
        let refused = call(&state, "alice", "media.submit", asr_request("second")).await;
        let refused = refused.unwrap_err().0;
        assert_eq!(refused["code"], "download_failed", "{refused}");
        assert_eq!(refused["detail"]["reason"], "storage_full");
        assert_eq!(passes.load(Ordering::SeqCst), 0);
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        cleanup(root, state).await;
    }
}

#[tokio::test]
async fn media_asr_recording_that_waited_gets_its_own_try_after_a_failed_load() {
    let (root, state) = asr_fixture("media-asr-own-try", true);
    preload_companion(&state, heard_speech).await;
    let loads = Arc::new(AtomicUsize::new(0));
    let count = loads.clone();
    *state.runtime.media.asr_loader.lock().unwrap() = Some(Arc::new(move || {
        count.fetch_add(1, Ordering::SeqCst);
        let refusal = StableError::engine_crashed(Some(30_000));
        Err(WireOperationError::from_stable(refusal, "the GPU is full"))
    }));
    let (entry, backend) = select(&state, ASR).unwrap();
    let lane = lane_cache(&state.runtime, &backend.lane_id(&entry.id));
    let busy = lane.lock().await;
    let mut jobs = Vec::new();
    for id in ["first", "second"] {
        let job = call(&state, "alice", "media.submit", asr_request(id)).await;
        jobs.push(job.unwrap()["job_id"].as_str().unwrap().to_owned());
    }
    drop(busy);
    for job in &jobs {
        let status = done(&state, job).await;
        assert_eq!(status["failure"]["code"], "engine_crashed", "{status}");
    }
    assert_eq!(loads.load(Ordering::SeqCst), 2);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_asr_known_language_with_empty_text_fails_without_fallback() {
    let (root, state) = asr_fixture("media-asr-empty", true);
    preload_companion(&state, heard_speech).await;
    *state.runtime.media.asr_engine.lock().unwrap() =
        Some(Arc::new(|_, _| Ok(generated("", false))));
    let (id, status) = submit_and_wait(&state, asr_request("empty")).await;
    assert_eq!(status["status"], "failed");
    assert_eq!(status["failure"]["code"], "engine_empty_result");
    assert_eq!(status["failure"]["class"], "transient");
    assert!(call(&state, "alice", "media.result", json!({"job_id":id}))
        .await
        .is_err());
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_asr_unhinted_output_exposes_only_stopped_and_parsed_text() {
    let (root, state) = asr_fixture("media-asr-unhinted", true);
    preload_companion(&state, heard_speech).await;
    for (name, mut ids, expected_error) in [
        ("stopped", generated("the and", false), None),
        (
            "no-marker",
            generated("the and", true),
            Some("engine_crashed"),
        ),
        (
            "no-stop",
            generated("the and", false),
            Some("decode_limit_reached"),
        ),
    ] {
        if name == "no-stop" {
            ids.pop();
        }
        *state.runtime.media.asr_engine.lock().unwrap() =
            Some(Arc::new(move |_, _| Ok(ids.clone())));
        let (id, status) = submit_and_wait(&state, asr_request(name)).await;
        let result = call(&state, "alice", "media.result", json!({"job_id":id})).await;
        if let Some(code) = expected_error {
            assert_eq!(status["status"], "failed", "{status}");
            assert_eq!(status["failure"]["code"], code);
            assert!(result.is_err());
        } else {
            assert_eq!(status["status"], "done", "{status}");
            let result = result.unwrap();
            assert_eq!(result["language"], "en");
            assert_eq!(result["text"], "the and");
            assert_eq!(result["words"], json!([]));
            assert!(result.get("bias_applied").is_none());
        }
    }
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_asr_refuses_an_untested_recognized_language() {
    let (root, state) = asr_fixture("media-asr-refused-language", false);
    *state.runtime.media.asr_engine.lock().unwrap() = Some(Arc::new(|_, _| {
        Ok(generated_in("transcribed", Some("Thai")))
    }));
    let (_, status) = submit_and_wait(&state, asr_request("thai")).await;
    assert_eq!(status["status"], "failed");
    assert_eq!(status["failure"]["code"], "language_not_supported");
    assert_eq!(status["failure"]["class"], "permanent");
    assert_eq!(status["failure"]["detail"]["language"], "th");
    assert_eq!(
        status["failure"]["message"],
        "The recording is in Thai (th), which this model isn't tested for."
    );
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_asr_without_words_does_not_wait_for_busy_parakeet() {
    let (root, state) = asr_fixture("media-asr-busy-companion", true);
    let (entry, backend) = companion_backend(&state);
    let _busy = lane_cache(&state.runtime, &backend.lane_id(&entry.id))
        .lock_owned()
        .await;
    *state.runtime.media.asr_engine.lock().unwrap() = Some(Arc::new(|_, _| {
        Ok(generated_in("transcribed", Some("None")))
    }));
    let (id, status) = submit_and_wait(&state, asr_request("no-timing")).await;
    assert_eq!(status["status"], "done");
    let result = call(&state, "alice", "media.result", json!({"job_id":id}))
        .await
        .unwrap();
    assert_eq!(
        result,
        json!({"text":"transcribed", "no_speech":false, "words":[]})
    );
    drop(_busy);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_asr_duration_refusal_precedes_both_engines() {
    let (root, state) = asr_fixture("media-asr-duration", true);
    let (_, backend) = select(&state, ASR).unwrap();
    let cap = backend.effective_max_duration_ms().unwrap();
    let mut params = duration_request(&state, "actual-over-cap", cap as u32 + 1).await;
    params["model"] = json!(ASR);
    *state.runtime.media.loader.lock().unwrap() = Some(Arc::new(|_| {
        panic!("over-limit audio must not load Parakeet")
    }));
    *state.runtime.media.asr_engine.lock().unwrap() = Some(Arc::new(|_, _| {
        panic!("over-limit audio must not reach Qwen")
    }));
    let (_, status) = submit_and_wait(&state, params).await;
    assert_eq!(status["status"], "failed", "{status}");
    assert_eq!(status["failure"]["code"], "input_too_large");
    assert_eq!(status["failure"]["detail"]["field"], "input.audio");
    assert_eq!(status["failure"]["detail"]["limit"], "max_duration_ms");
    assert_eq!(
        status["failure"]["detail"]["duration_ms"],
        (cap + 1).to_string()
    );
    assert_eq!(
        status["failure"]["detail"]["max_duration_ms"],
        cap.to_string()
    );
    cleanup(root, state).await;
}

/// An engine whose worker process never starts.
#[cfg(unix)]
fn stand_in(state: &ModuleState, lane: &str, rests: bool) -> host::Host {
    let config = worker_config(&state.runtime, lane, "unused".into(), "unused".into());
    let worker = worker_host::WorkerEngine::new(config).unwrap();
    let model = worker.insert_loaded_model_for_test("asr".into(), 0, 0, None);
    if rests {
        worker.quarantine_transcribe_for_test(&model);
    }
    host::Host::worker_for_test(worker, model)
}

/// An engine whose worker is a mock that answers each recording with `answer`.
#[cfg(unix)]
async fn mock_engine(
    config: worker_host::WorkerHostConfig,
    answer: impl Fn(String) -> (synapse_core::WorkerResponse, Option<Vec<u8>>) + Send + 'static,
) -> host::Host {
    use synapse_core::{WorkerRequest, WorkerResponse};
    tokio::task::spawn_blocking(move || {
        let worker = worker_host::WorkerEngine::new(config).unwrap();
        worker.attach_mock_worker_for_test(move |request, _| {
            let req_id = request.req_id().unwrap().to_owned();
            if !matches!(request, WorkerRequest::Load { .. }) {
                return answer(req_id);
            }
            let mut loaded = WorkerResponse::loaded(req_id, "mock".into(), 2048, 0, None, None);
            if let WorkerResponse::Loaded { asr_revision, .. } = &mut loaded {
                *asr_revision = Some("mock".into());
            }
            (loaded, None)
        });
        let mut spec = RuntimeConfig::default();
        spec.values.extend([
            ("artifact_path".into(), "unused".into()),
            ("max_duration_ms".into(), "600000".into()),
            ("asr_revision".into(), "mock".into()),
        ]);
        let artifact = ValidatedArtifact {
            format: synapse_core::QWEN3_ASR_FORMAT.into(),
            digest: "sha256:unused".into(),
        };
        let model = worker.load_transcribe(&artifact, &spec).unwrap();
        host::Host::worker_for_test(worker, model)
    })
    .await
    .unwrap()
}

#[cfg(unix)]
#[tokio::test]
async fn media_asr_worker_that_fails_is_reported_as_crashed_and_not_as_loading() {
    let (root, state) = asr_fixture("media-asr-crash", true);
    preload_companion(&state, heard_speech).await;
    let (entry, backend) = select(&state, ASR).unwrap();
    let lane = backend.lane_id(&entry.id);
    let dying = crate::test_binaries::DyingWorker::new("sac");
    let (program, folder) = (dying.program.clone(), dying.folder.clone());
    // The mock answers nonsense, and the worker that replaces it dies in its load.
    let config = worker_config(&state.runtime, &lane, program, folder);
    let engine = mock_engine(config, |req_id| {
        (synapse_core::WorkerResponse::Unloaded { req_id }, None)
    });
    lane_cache(&state.runtime, &lane).lock().await.asr = Some(engine.await);
    for (id, quarantined) in [("nonsense", Value::Null), ("death", json!("true"))] {
        let (_, status) = submit_and_wait(&state, asr_request(id)).await;
        assert_eq!(
            status["failure"]["code"], "engine_crashed",
            "{id}: {status}"
        );
        assert_eq!(status["failure"]["class"], "transient", "{id}");
        assert_eq!(status["failure"]["detail"]["quarantined"], quarantined);
        crate::cause_baseline_tests::assert_causes(
            &status,
            &[if id == "nonsense" {
                "work_crashed"
            } else {
                "model_resting"
            }],
        );
    }
    unload(&state.runtime, None, false, ()).await.unwrap();
    cleanup(root, state).await;
}

#[cfg(unix)]
#[tokio::test]
async fn media_asr_startup_check_leaves_a_model_alone_that_a_recording_loaded_meanwhile() {
    let (root, state) = asr_fixture("media-asr-recheck", true);
    let (entry, backend) = select(&state, ASR).unwrap();
    let lane = backend.lane_id(&entry.id);
    let check = catalog_self_check_key(&state, &entry, &backend).unwrap().0;
    *state.runtime.media.asr_loader.lock().unwrap() =
        Some(Arc::new(|| panic!("a recording already loaded this lane")));
    let mut recording = lane_cache(&state.runtime, &lane).lock_owned().await;
    let recheck = revalidate_catalog_lane(state.clone(), entry, backend);
    let (checked, ()) = tokio::join!(recheck, async {
        // The first poll of the check left it waiting for the lane.
        recording.asr = Some(stand_in(&state, &lane, false));
        recording.passed = Some(check);
        set_lane_state(&state.runtime, &lane, ModelRuntimeState::Ready);
        drop(recording);
    });
    // These files can't be loaded, so a second engine would have failed.
    checked.unwrap();
    let left = lane_state(&state.runtime, &lane);
    assert!(matches!(left, ModelRuntimeState::Ready), "{left:?}");
    assert!(lane_cache(&state.runtime, &lane).lock().await.asr.is_some());
    unload(&state.runtime, None, false, ()).await.unwrap();
    cleanup(root, state).await;
}

#[cfg(unix)]
#[tokio::test]
async fn media_asr_worker_that_rests_refuses_new_and_waiting_recordings() {
    let (root, state) = asr_fixture("media-asr-rest", true);
    preload_companion(&state, |_| panic!("a refused recording needs no timing")).await;
    let (entry, backend) = select(&state, ASR).unwrap();
    let lane = backend.lane_id(&entry.id);
    let mut busy = lane_cache(&state.runtime, &lane).lock_owned().await;
    let waiting = call(&state, "alice", "media.submit", asr_request("waiting"))
        .await
        .unwrap();
    busy.asr = Some(stand_in(&state, &lane, true));
    drop(busy);
    let status = done(&state, waiting["job_id"].as_str().unwrap()).await;
    assert_eq!(status["failure"]["code"], "engine_crashed", "{status}");
    assert_eq!(status["failure"]["detail"]["quarantined"], "true");
    assert_eq!(status["failure"]["detail"]["lane_id"], lane);

    // Submits look at the rest only while no job holds the lane.
    drop(lane_cache(&state.runtime, &lane).lock().await);
    let refusal = call(&state, "alice", "media.submit", asr_request("new"))
        .await
        .unwrap_err();
    assert_eq!(refusal.0["code"], "engine_crashed");
    assert_eq!(refusal.0["detail"]["quarantined"], true);
    assert!(refusal.0["detail"]["retry_after_ms"].as_u64().unwrap() > 60_000);

    // Its process is gone, so unloading it makes no room for another model.
    assert!(!pair::unload_resting(&state, &lane));
    assert!(lane_cache(&state.runtime, &lane).lock().await.asr.is_some());
    unload(&state.runtime, None, false, ()).await.unwrap();
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_asr_without_gpu_memory_for_both_models_unloads_a_resting_companion() {
    let (root, state) = asr_fixture("media-asr-takes-turns", true);
    let (entry, backend) = companion_backend(&state);
    let companion = backend.lane_id(&entry.id);
    let unloads = Arc::new(AtomicUsize::new(0));
    let profile = TranscribeProfile::pinned(backend.profile.as_deref().unwrap()).unwrap();
    let host = TranscribeHost::in_process_for_test(profile, heard_speech);
    lane_cache(&state.runtime, &companion).lock().await.host = Some({
        let unloads = unloads.clone();
        host.with_unload_hook_for_test(move || {
            unloads.fetch_add(1, Ordering::SeqCst);
        })
    });
    let attempts = Arc::new(AtomicUsize::new(0));
    *state.runtime.media.asr_engine.lock().unwrap() = Some(Arc::new({
        let (attempts, unloads) = (attempts.clone(), unloads.clone());
        move |_, _| {
            attempts.fetch_add(1, Ordering::SeqCst);
            if unloads.load(Ordering::SeqCst) == 0 {
                return Err(crate::catalog::qwen_asr::host::metal_error(
                    synapse_core::AsrEngineError::DeviceMemoryExhausted {
                        needed_bytes: 4096,
                        free_bytes: 1024,
                    },
                ));
            }
            Ok(generated("the and", false))
        }
    }));

    // Another recording waits for the companion.
    let waiting = lane_serving_gate(&state.runtime, &companion)
        .try_read_owned()
        .unwrap();
    let (_, status) = submit_and_wait(&state, asr_request("busy")).await;
    assert_eq!(status["failure"]["code"], "engine_crashed", "{status}");
    crate::cause_baseline_tests::assert_causes(&status, &["memory_full"]);
    assert_eq!(
        status["failure"]["detail"]["reason"],
        "device_memory_exhausted"
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 1);
    assert_eq!(unloads.load(Ordering::SeqCst), 0);

    drop(waiting);
    let (_, status) = submit_and_wait(&state, asr_request("resting")).await;
    assert_eq!(status["status"], "done", "{status}");
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
    assert_eq!(unloads.load(Ordering::SeqCst), 1);
    cleanup(root, state).await;
}

#[cfg(unix)]
#[tokio::test]
async fn media_asr_worker_whose_gpu_fills_up_during_the_work_gets_the_companions_memory() {
    use synapse_core::WorkerResponse;
    let (root, state) = asr_fixture("media-asr-full-gpu", true);
    preload_companion(&state, heard_speech).await;
    let (entry, backend) = select(&state, ASR).unwrap();
    let lane = backend.lane_id(&entry.id);
    let config = worker_config(&state.runtime, &lane, "unused".into(), "unused".into());
    let attempts = AtomicUsize::new(0);
    let engine = mock_engine(config, move |req_id| {
        if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
            // A failed allocation, so there are no numbers of a check in advance.
            let full = WorkerResponse::Err {
                req_id: Some(req_id),
                code: synapse_core::VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED.into(),
                msg: "the GPU is full".into(),
                memory_admission: None,
            };
            return (full, None);
        }
        let ids = generated("the and", false);
        let tokens = WorkerResponse::AsrTokens {
            req_id,
            count: ids.len(),
            observe: false,
            peak_device_memory_bytes: None,
        };
        let raw = synapse_core::encode_asr_tokens_frame(&ids, None).unwrap();
        (tokens, Some(raw))
    });
    lane_cache(&state.runtime, &lane).lock().await.asr = Some(engine.await);
    let companion = {
        let (entry, backend) = companion_backend(&state);
        lane_cache(&state.runtime, &backend.lane_id(&entry.id))
    };
    let (_, status) = submit_and_wait(&state, asr_request("full")).await;
    assert_eq!(status["status"], "done", "{status}");
    assert!(companion.lock().await.host.is_none());
    unload(&state.runtime, None, false, ()).await.unwrap();
    cleanup(root, state).await;
}

#[cfg(unix)]
#[tokio::test]
async fn media_parakeet_without_gpu_memory_unloads_a_resting_qwen_model() {
    for model in [ASR, MODEL] {
        let (root, state) = asr_fixture("media-parakeet-takes-turns", true);
        let attempts = AtomicUsize::new(0);
        preload_companion(&state, move |request| {
            if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(metal_memory_refusal());
            }
            Ok(EngineOutput {
                valid_encoder_frames: request.valid_mel_frames.div_ceil(8),
                ..Default::default()
            })
        })
        .await;
        let (entry, backend) = select(&state, ASR).unwrap();
        let lane = backend.lane_id(&entry.id);
        let qwen = lane_cache(&state.runtime, &lane);
        qwen.lock().await.asr = Some(stand_in(&state, &lane, false));
        if model == ASR {
            *state.runtime.media.asr_engine.lock().unwrap() =
                Some(Arc::new(|_, _| Ok(generated("the and", false))));
        }
        let mut params = request(model);
        params["model"] = json!(model);
        params["input"]["words"] = json!(true);
        let (_, status) = submit_and_wait(&state, params).await;
        assert_eq!(status["status"], "done", "{model}: {status}");
        assert!(qwen.lock().await.asr.is_none(), "{model}");
        cleanup(root, state).await;
    }
}
