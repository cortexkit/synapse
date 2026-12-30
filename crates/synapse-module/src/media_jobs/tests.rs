use super::*;

mod conformance;
mod request_paths;
mod result_files;
mod results;
mod storage;
mod unwritten;

pub(super) async fn cleanup(root: PathBuf, state: Arc<ModuleState>) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    // The inference task can hold the SQLite connection briefly after publishing
    // a terminal result. Wait for it before deleting files, including on Windows.
    while Arc::strong_count(&state) > 1 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "media owner did not drain"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
use std::sync::atomic::{AtomicUsize, Ordering};
pub(super) const MODEL: &str = "parakeet-tdt-0.6b-v3";

#[tokio::test]
async fn qwen_asr_certification_observation_is_disabled_by_default() {
    let (root, state) = fixture("qwen-asr-observation-disabled", false);
    assert!(!state.runtime.certify_observation);
    let reply = crate::certify_observations::handle(
        state.clone(),
        json!({"qwen_asr":{"lane_id":"qwen3-asr-1.7b-metal","command":{"action":"load"}}}),
    )
    .await;
    assert!(
        matches!(reply, HandlerOutcome::Error { code, .. } if code == "certify_observation_disabled")
    );
    assert!(state.runtime.media.lanes.lock().unwrap().is_empty());
    cleanup(root, state).await;
}

#[test]
fn catalog_transcribe_runtime_config_names_cached_assets() {
    let (root, state) = fixture("media-cache-config", false);
    let entry = state.runtime.release_catalog.entry(MODEL).unwrap();
    let backend = entry
        .backends
        .iter()
        .find(|b| b.backend == "metal")
        .unwrap();
    let profile = backend.profile.as_deref().unwrap();
    let mut spec = catalog_profile_lane_spec(&state, entry, backend, profile, false).unwrap();

    // Ingest tiny stand-ins in the download cache; only the load inputs are tested.
    let ingest = |name, format: &str, bytes: &[u8]| {
        let source = root.join(name);
        fs::write(&source, bytes).unwrap();
        state
            .model_cache
            .ingest_owned(synapse_core::OwnedCacheFile {
                path: &source,
                digest: &hex::encode(Sha256::digest(bytes)),
                source_url: local_file_url(&source),
                format: format.into(),
            })
            .unwrap()
            .digest
    };
    let weights = ingest("model.safetensors", "safetensors", b"test weights");
    let config_bytes = br#"{"model_type":"parakeet_tdt","encoder_config":{"hidden_size":1024,"num_hidden_layers":24},"decoder_hidden_size":640}"#;
    let config = ingest("config.json", "json", config_bytes);
    let weights_path = state.model_cache.blob_path(&weights);
    let config_path = state.model_cache.blob_path(&config);
    spec.model_locator = ModelAssetLocator::CacheDigest { digest: weights };
    assert!(spec.config_locator.is_some());
    spec.config_locator = Some(ModelAssetLocator::CacheDigest { digest: config });

    assert!(weights_path.is_file());
    assert!(weights_path.extension().is_none());
    assert!(!weights_path.with_file_name("config.json").exists());
    let load =
        transcribe_runtime_config(&spec, &state.model_cache, DEFAULT_MICROLLM_MAX_TOKENS).unwrap();
    let runtime = transcribe_host::TranscribeProfile::pinned(profile)
        .unwrap()
        .runtime_config(&load.runtime);
    assert_eq!(Path::new(&runtime.values["model_path"]), weights_path);
    assert_eq!(Path::new(&runtime.values["artifact_path"]), weights_path);
    let configured = runtime
        .values
        .get("config_path")
        .expect("catalog transcribe config path must be passed to the engine");
    assert_eq!(Path::new(configured), config_path);
    assert_eq!(fs::read(configured).unwrap(), config_bytes);

    drop(load);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

pub(super) fn fixture(label: &str, installed: bool) -> (PathBuf, Arc<ModuleState>) {
    let (root, mut state) = catalog_runtime_tests::isolated_catalog_state(label, false);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    #[cfg(target_os = "macos")]
    {
        runtime.backends.set_runnable(["metal", "ane"]);
    }
    #[cfg(not(target_os = "macos"))]
    {
        runtime.backends.set_runnable(["cuda", "vulkan"]);
        runtime.backends.set_observed(
            "cuda",
            json!({"driver_api":13020,"compute_capability":{"major":9,"minor":0}}),
        );
        runtime.backends.set_observed(
            "vulkan",
            json!({"device_local_heaps":[u64::MAX],"max_storage_buffer_range":u64::MAX}),
        );
    }
    if installed {
        let entry = state.runtime.release_catalog.entry(MODEL).unwrap();
        state
            .store
            .sqlite()
            .with_conn_fenced(|t| {
                for b in &entry.backends {
                    t.execute(
                        "INSERT INTO catalog_installs VALUES(?1,?2,?3)",
                        params![entry.id, entry.manifest_digest(), b.backend],
                    )?;
                }
                Ok(())
            })
            .unwrap();
    }
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(|_, _| {
        Ok(json!({"text":"hello","words":[],"no_speech":false}))
    }));
    startup(&state).unwrap();
    (root, state)
}
pub(super) fn audio() -> Vec<u8> {
    cortexkit_role_media_conformance::fixtures::AudioFixture::Tone.wav()
}
fn media(bytes: &[u8]) -> Value {
    json!({"mime":"audio/wav","bytes":bytes.len(),"sha256":format!("{:x}",Sha256::digest(bytes)),"data":base64_encode(bytes)})
}
pub(super) fn request(id: &str) -> Value {
    json!({"client_job_id":id,"kind":"transcribe","model":MODEL,"input":{"audio":media(&audio())}})
}
pub(super) async fn call(
    state: &Arc<ModuleState>,
    owner: &str,
    method: &str,
    params: Value,
) -> Answer<Value> {
    match handle(state.clone(), Some(owner), method, params).await {
        HandlerOutcome::Response(body) => {
            cortexkit_role_media::wire::read_reply(&body).map_err(internal)
        }
        HandlerOutcome::ErrorWithDetail {
            code,
            message,
            detail,
        } => Err(Fault(
            json!({"code":code,"message":message,"detail":detail}),
        )),
        other => panic!("unexpected response {other:?}"),
    }
}
pub(super) async fn done(state: &Arc<ModuleState>, id: &str) -> Value {
    done_as(state, "alice", id).await
}
fn first(state: &ModuleState) -> String {
    select(state, MODEL).unwrap().1.backend
}

#[tokio::test]
async fn certify_snapshot_includes_a_loaded_transcribe_only_lane() {
    use transcribe_host::{ObservationMode, TranscribeHost, TranscribeProfile};

    let runtime = RuntimeState::from_catalog(
        ModuleConfig {
            certify_observation: true,
            ..Default::default()
        },
        vec![],
    )
    .unwrap();
    let lane = catalog::lane_id(MODEL, "metal");
    let cache = lane_cache(&runtime, &lane);
    assert_eq!(
        certify_observations::snapshot(&runtime).await["available"],
        true,
        "an unloaded lane has done no engine work, so the snapshot is complete"
    );

    let profile = TranscribeProfile::pinned("parakeet-tdt-0.6b-v3.owned-metal").unwrap();
    let wav = audio();
    let frames = transcribe_host::prepare_wav(&profile, &wav, ObservationMode::Certification)
        .unwrap()
        .valid_encoder_frames;
    let host = TranscribeHost::in_process_for_test(profile, move |_| {
        Ok(synapse_core::TranscribeOutput {
            valid_encoder_frames: frames,
            ..Default::default()
        })
    });
    host.transcribe(&Recording::decode(wav).unwrap(), |_| {})
        .unwrap();
    cache.lock().await.host = Some(host);

    let snapshot = certify_observations::snapshot(&runtime).await;
    assert_eq!(snapshot["available"], true);
    assert_eq!(snapshot["worker_requests"], json!({}));
    assert_eq!(
        snapshot["in_process_transcribe_engine_invocations"],
        json!({lane: 1})
    );
}

fn ane_fixture(label: &str, certify_observation: bool) -> (PathBuf, Arc<ModuleState>) {
    let (root, mut state) = fixture(label, true);
    Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime)
        .unwrap()
        .certify_observation = certify_observation;
    state.runtime.backends.set_runnable(["ane"]);
    (root, state)
}

pub(super) async fn duration_request(
    state: &Arc<ModuleState>,
    id: &str,
    duration_ms: u32,
) -> Value {
    let samples = duration_ms * 16;
    let size = samples * 2;
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&(size + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend_from_slice(&16_000u32.to_le_bytes());
    wav.extend_from_slice(&32_000u32.to_le_bytes());
    wav.extend_from_slice(b"\x02\0\x10\0data");
    wav.extend_from_slice(&size.to_le_bytes());
    wav.resize(size as usize + 44, 0);
    let sha = format!("{:x}", Sha256::digest(&wav));
    let upload = call(
        state,
        "alice",
        "media.upload_begin",
        json!({"mime":"audio/wav","bytes":wav.len(),"sha256":sha}),
    )
    .await
    .unwrap()["upload_id"]
        .clone();
    let mut received = 0;
    for chunk in wav.chunks(2 * 1024 * 1024) {
        call(
            state,
            "alice",
            "media.upload_append",
            json!({"upload_id":upload,"offset":received,"data":base64_encode(chunk)}),
        )
        .await
        .unwrap();
        received += chunk.len();
    }
    call(
        state,
        "alice",
        "media.upload_commit",
        json!({"upload_id":upload}),
    )
    .await
    .unwrap();
    json!({"client_job_id":id,"kind":"transcribe","model":format!("{MODEL}-ane"),
        "input":{"audio":{"mime":"audio/wav","bytes":wav.len(),"sha256":sha,"object_id":upload}}})
}

#[tokio::test]
async fn media_ane_certified_duration_refuses_before_host_or_shape_admission() {
    let (root, state) = ane_fixture("media-ane-over-cap", true);
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    // The inference hook runs before loading a host or asking the Neural Engine
    // scheduler to admit and compile an audio shape.
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        count.fetch_add(1, Ordering::SeqCst);
        Err(internal("over-limit audio reached inference"))
    }));
    let request = duration_request(&state, "one-frame-over", 81_860).await;
    let job = call(&state, "alice", "media.submit", request)
        .await
        .unwrap();
    let status = done(&state, job["job_id"].as_str().unwrap()).await;
    assert_eq!(status["status"], "failed");
    assert_eq!(status["failure"]["code"], "input_too_large");
    assert_eq!(status["failure"]["detail"]["field"], "input.audio");
    assert_eq!(status["failure"]["detail"]["limit"], "max_duration_ms");
    assert_eq!(status["failure"]["detail"]["duration_ms"], "81860");
    assert_eq!(status["failure"]["detail"]["max_duration_ms"], "81850");
    // The frame limit belongs to the same capped duration, not the profile's 600 s.
    assert_eq!(status["failure"]["detail"]["max_encoder_frames"], "1024");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(lane_cache(&state.runtime, &format!("{MODEL}-ane"))
        .lock()
        .await
        .host
        .is_none());
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_ane_certified_duration_stated_refusal_and_declaration() {
    let (root, state) = ane_fixture("media-ane-stated-cap", true);
    let described = call(&state, "alice", "role.describe", json!({}))
        .await
        .unwrap();
    let engines = described["engines"].as_array().unwrap();
    assert_eq!(engines.len(), 2);
    assert!(engines
        .iter()
        .all(|engine| engine["max_duration_ms"] == 81_850));
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        count.fetch_add(1, Ordering::SeqCst);
        Err(internal("over-limit audio reached inference"))
    }));
    let mut request = request("stated-one-frame-over");
    request["model"] = json!(format!("{MODEL}-ane"));
    request["input"]["audio"]["duration_ms"] = json!(81_860);
    let error = call(&state, "alice", "media.submit", request)
        .await
        .unwrap_err();
    assert_eq!(error.0["code"], "input_too_large");
    assert_eq!(error.0["detail"]["field"], "input.audio");
    assert_eq!(error.0["detail"]["limit"], "max_duration_ms");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_ane_certified_duration_accepts_exact_cap() {
    let (root, state) = ane_fixture("media-ane-exact-cap", true);
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |lane, _| {
        assert_eq!(lane, format!("{MODEL}-ane"));
        count.fetch_add(1, Ordering::SeqCst);
        Ok(json!({"text":"hello","words":[],"no_speech":false}))
    }));
    let mut request = duration_request(&state, "exact-cap", 81_850).await;
    request["input"]["audio"]["duration_ms"] = json!(81_850);
    let job = call(&state, "alice", "media.submit", request)
        .await
        .unwrap();
    let status = done(&state, job["job_id"].as_str().unwrap()).await;
    assert_eq!(status["status"], "done");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_ane_serves_pieces_past_the_single_pass_limit() {
    let (root, state) = ane_fixture("media-ane-long-recording", false);
    let result = call(&state, "alice", "role.describe", json!({}))
        .await
        .unwrap();
    assert!(result["engines"]
        .as_array()
        .unwrap()
        .iter()
        .all(|e| e["max_duration_ms"] == 600_000));
    let lane = &format!("{MODEL}-ane");
    let (_, backend) = select(&state, lane).unwrap();
    let profile =
        transcribe_host::TranscribeProfile::pinned(backend.profile.as_deref().unwrap()).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    let host = transcribe_host::TranscribeHost::in_process_for_test(profile, move |request| {
        assert!(request.valid_mel_frames <= 3000);
        match count.fetch_add(1, Ordering::SeqCst) {
            // All-zero energy picks the first window at 15.0–15.4 s.
            0 | 2 => asr::tests::heard_speech(request),
            _ => Ok(synapse_core::TranscribeOutput {
                valid_encoder_frames: request.valid_mel_frames.div_ceil(8),
                ..Default::default()
            }),
        }
    });
    lane_cache(&state.runtime, lane).lock().await.host = Some(host);
    *state.runtime.media.runner.lock().unwrap() = None;
    let params = duration_request(&state, "past-single-pass-limit", 82_000).await;
    let job = call(&state, "alice", "media.submit", params).await.unwrap();
    let id = job["job_id"].as_str().unwrap();
    let status = done(&state, id).await;
    assert_eq!(status["status"], "done", "{status}");
    assert_eq!(calls.load(Ordering::SeqCst), 5);
    let result = call(&state, "alice", "media.result", json!({"job_id":id}))
        .await
        .unwrap();
    assert_eq!(result["text"], "the and the and");
    assert_eq!(result["no_speech"], false);
    assert_eq!(
        result["words"][0],
        json!({"text":"the","start_ms":80,"end_ms":160})
    );
    assert_eq!(
        result["words"][2],
        json!({"text":"the","start_ms":30_480,"end_ms":30_560})
    );
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_parakeet_hears_a_voice_without_words_again() {
    for ane in [false, true] {
        let (root, state) = if ane {
            ane_fixture("media-ane-unwritten", false)
        } else {
            fixture("media-unwritten", true)
        };
        let lane = &format!("{MODEL}-{}", if ane { "ane".into() } else { first(&state) });
        let (_, backend) = select(&state, lane).unwrap();
        let profile =
            transcribe_host::TranscribeProfile::pinned(backend.profile.as_deref().unwrap())
                .unwrap();
        let heard = Arc::new(Mutex::new(Vec::new()));
        let lengths = heard.clone();
        let host = transcribe_host::TranscribeHost::in_process_for_test(profile, move |request| {
            lengths.lock().unwrap().push(request.valid_mel_frames);
            asr::tests::heard_speech(request)
        });
        lane_cache(&state.runtime, lane).lock().await.host = Some(host);
        *state.runtime.media.runner.lock().unwrap() = None;
        // Eight seconds of voice, but the words end after 0.4 seconds.
        let mut wav = results::wav(8 * 16_000);
        for sample in wav[44..].as_chunks_mut().0 {
            *sample = 8_000i16.to_le_bytes();
        }
        let mut params = request("unwritten");
        params["model"] = json!(lane);
        params["input"]["audio"] = media(&wav);
        let job = call(&state, "alice", "media.submit", params).await.unwrap();
        let id = job["job_id"].as_str().unwrap();
        let status = done(&state, id).await;
        assert_eq!(status["status"], "done", "{status}");
        // Only the rest is heard again, with silence up to the first length on
        // the Neural Engine, which would have to compile for a new one.
        assert_eq!(*heard.lock().unwrap(), [800, if ane { 800 } else { 768 }]);
        let result = call(&state, "alice", "media.result", json!({"job_id":id}))
            .await
            .unwrap();
        assert_eq!(result["text"], "the and the and");
        assert_eq!(
            result["words"][2],
            json!({"text":"the","start_ms":400,"end_ms":480})
        );
        cleanup(root, state).await;
    }
}

#[tokio::test]
async fn media_declaration_selection_and_five_states() {
    let (root, state) = fixture("media-states", false);
    let described = call(&state, "alice", "role.describe", json!({}))
        .await
        .unwrap();
    let described: cortexkit_role_media::describe::Describe =
        serde_json::from_value(described).unwrap();
    cortexkit_role_media::describe::check_describe(&described).unwrap();
    let languages: Vec<String> =
        "bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk"
            .split_whitespace()
            .map(str::to_owned)
            .collect();
    assert!(described
        .engines
        .iter()
        .filter(|e| e.model.starts_with(MODEL))
        .all(|e| e.languages.as_ref() == Some(&languages)));
    assert!(described
        .engines
        .iter()
        .all(|e| e.local && e.provider == "local" && e.formats == ["audio/wav"]));
    assert!(described
        .engines
        .iter()
        .filter(|e| e.model.starts_with(MODEL))
        .all(|e| e.bias_limit.is_none()));
    let selected = first(&state);
    assert_eq!(
        selected,
        if cfg!(target_os = "macos") {
            "metal"
        } else {
            "cuda"
        }
    );
    let err = call(&state, "alice", "media.submit", request("absent"))
        .await
        .unwrap_err();
    assert_eq!(err.0["code"], "model_not_installed");
    assert_eq!(err.0["detail"]["download_op"], "models.download");
    crate::cause_baseline_tests::assert_causes(&err.0["detail"], &["model_not_downloaded"]);
    let mut sample_request = request("absent");
    sample_request["input"]["audio"]["data"] = json!("<base64 WAV>");
    crate::cause_baseline_tests::assert_sample(
        "media-model-not-downloaded",
        "media.submit",
        sample_request,
        err.0,
    );
    let entry = state.runtime.release_catalog.entry(MODEL).unwrap();
    let backend = entry.backend(&selected).unwrap();
    state
        .store
        .sqlite()
        .with_conn_fenced(|t| {
            t.execute(
                "INSERT INTO catalog_installs VALUES(?1,?2,?3)",
                params![entry.id, entry.manifest_digest(), backend.backend],
            )?;
            Ok(())
        })
        .unwrap();
    let (check, key) = catalog_self_check_key(&state, entry, backend).unwrap();
    let generation = catalog_check_generation(&state, &check, &key).unwrap();
    catalog_complete_check(
        &state,
        &check,
        generation,
        "failed",
        Some("numeric mismatch"),
    )
    .unwrap();
    assert_eq!(
        call(&state, "alice", "media.submit", request("failed"))
            .await
            .unwrap_err()
            .0["code"],
        "self_check_failed"
    );
    // Permanent self-check evidence wins over a transient retry cache.
    lane_cache(&state.runtime, &catalog::lane_id(MODEL, &selected))
        .lock()
        .await
        .retry = Some((
        Instant::now() + Duration::from_secs(60),
        fault("engine_crashed", None),
    ));
    assert_eq!(
        call(&state, "alice", "media.submit", request("still-failed"))
            .await
            .unwrap_err()
            .0["code"],
        "self_check_failed"
    );
    state
        .store
        .sqlite()
        .with_conn_fenced(|t| {
            t.execute("DELETE FROM catalog_self_checks", [])?;
            Ok(())
        })
        .unwrap();
    assert_eq!(
        call(&state, "alice", "media.submit", request("crashed"))
            .await
            .unwrap_err()
            .0["code"],
        "engine_crashed"
    );
    lane_cache(&state.runtime, &catalog::lane_id(MODEL, &selected))
        .lock()
        .await
        .retry = None;
    let id = call(&state, "alice", "media.submit", request("ready"))
        .await
        .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(done(&state, &id).await["status"], "done");
    cleanup(root, state).await;
    let (root, mut state) = fixture("media-no-backend", false);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.backends.set_runnable([]);
    assert!(engines(runtime).is_empty());
    assert_eq!(
        call(&state, "alice", "media.submit", request("unavailable"))
            .await
            .unwrap_err()
            .0["code"],
        "unsupported"
    );
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_undeclared_model_refuses_before_storing_or_starting_work() {
    let (root, state) = fixture("media-undeclared-model", true);
    let undeclared_lane = catalog::lane_id(
        MODEL,
        if cfg!(target_os = "macos") {
            "cuda"
        } else {
            "ane"
        },
    );
    let declared = call(&state, "alice", "role.describe", json!({}))
        .await
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        seen.fetch_add(1, Ordering::SeqCst);
        panic!("an undeclared engine must never start");
    }));
    for model in ["unknown-model", undeclared_lane.as_str()] {
        assert!(!declared["engines"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["model"] == model));
        let mut p = request(model);
        p["model"] = json!(model);
        let error = call(&state, "alice", "media.submit", p).await.unwrap_err();
        assert_eq!(error.0["code"], "unsupported", "{model}");
        assert_eq!(error.0["detail"]["field"], "model", "{model}");
        assert_eq!(error.0["detail"]["class"], "permanent", "{model}");
        let rows: (i64, i64) = state.store.sqlite().with_conn(|c| {
            c.query_row("SELECT (SELECT count(*) FROM media_jobs), (SELECT count(*) FROM media_objects)", [], |r| Ok((r.get(0)?, r.get(1)?)))
        }).unwrap();
        assert_eq!(rows, (0, 0), "{model}");
        assert_eq!(calls.load(Ordering::SeqCst), 0, "{model}");
    }
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_undeclared_facts_refuse_before_storing_work() {
    let (root, state) = fixture("media-undeclared-facts", true);
    for (name, field, value) in [
        ("mime", "input.audio.mime", json!("audio/unknown")),
        ("language", "input.language", json!("ja")),
    ] {
        let mut p = request(name);
        if name == "mime" {
            p["input"]["audio"]["mime"] = value;
        } else {
            p["input"][name] = value;
        }
        let error = call(&state, "alice", "media.submit", p).await.unwrap_err();
        assert_eq!(error.0["code"], "unsupported", "{name}");
        assert_eq!(error.0["detail"]["field"], field, "{name}");
        assert_eq!(error.0["detail"]["class"], "permanent", "{name}");
        let jobs: i64 = state
            .store
            .sqlite()
            .with_conn(|c| c.query_row("SELECT count(*) FROM media_jobs", [], |r| r.get(0)))
            .unwrap();
        assert_eq!(jobs, 0, "{name}");
    }
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_declared_mime_with_malformed_audio_is_invalid_params() {
    let (root, state) = fixture("media-malformed-audio", true);
    for name in ["undecodable", "base64", "field-type"] {
        let mut p = request(name);
        match name {
            "undecodable" => p["input"]["audio"] = media(b"not a WAV"),
            "base64" => p["input"]["audio"]["data"] = json!("***"),
            _ => p["input"]["audio"]["mime"] = json!(7),
        }
        let error = call(&state, "alice", "media.submit", p).await.unwrap_err();
        assert_eq!(error.0["code"], "invalid_params", "{name}");
    }
    let jobs: i64 = state
        .store
        .sqlite()
        .with_conn(|c| c.query_row("SELECT count(*) FROM media_jobs", [], |r| r.get(0)))
        .unwrap();
    assert_eq!(jobs, 0);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_replay_is_principal_scoped_and_checks_raw_members_before_validation() {
    let (root, state) = fixture("media-replay", true);
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        count.fetch_add(1, Ordering::SeqCst);
        Ok(json!({"text":"hello","words":[],"no_speech":false}))
    }));
    let p = request("same");
    let id = call(&state, "alice", "media.submit", p.clone())
        .await
        .unwrap()["job_id"]
        .clone();
    assert_eq!(done(&state, id.as_str().unwrap()).await["status"], "done");
    for field in [
        "kind",
        "input",
        "model",
        "decision_id",
        "deadline_ms",
        "agent_id",
    ] {
        let mut changed = p.clone();
        changed[field] = json!({"invalid":"even malformed reused members must not start work"});
        let e = call(&state, "alice", "media.submit", changed)
            .await
            .unwrap_err();
        assert_eq!(e.0["code"], "client_job_id_reuse");
        assert_eq!(e.0["detail"]["field"], field);
    }
    assert_eq!(
        call(&state, "alice", "media.submit", p.clone())
            .await
            .unwrap()["job_id"],
        id
    );
    for method in ["media.status", "media.result", "media.cancel"] {
        assert_eq!(
            call(&state, "bob", method, json!({"job_id":id}))
                .await
                .unwrap_err()
                .0["code"],
            "unknown_job"
        );
    }
    let other = call(&state, "bob", "media.submit", p).await.unwrap()["job_id"].clone();
    assert_ne!(other, id);
    assert_eq!(
        done_as(&state, "bob", other.as_str().unwrap()).await["status"],
        "done"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    cleanup(root, state).await;
}
async fn done_as(state: &Arc<ModuleState>, owner: &str, id: &str) -> Value {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let v = call(state, owner, "media.status", json!({"job_id":id}))
                .await
                .unwrap();
            // The contract's own type must read every answer. It refuses the whole
            // answer if a failure's detail holds anything but strings.
            let typed: cortexkit_role_media::jobs::StatusAnswer =
                serde_json::from_value(v.clone()).unwrap_or_else(|error| panic!("{error}: {v}"));
            if let Some(failure) = &typed.failure {
                cortexkit_role_media::errors::check_failure(failure).unwrap();
            }
            if !matches!(v["status"].as_str(), Some("queued" | "running")) {
                return v;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn media_queue_bound_cancel_drains_and_keeps_one_owner_per_lane() {
    let (root, state) = fixture("media-queue", true);
    let started = Arc::new(AtomicUsize::new(0));
    let count = started.clone();
    let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let held = release.clone();
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        count.fetch_add(1, Ordering::SeqCst);
        let (lock, wake) = &*held;
        let mut released = lock.lock().unwrap();
        while !*released {
            released = wake.wait(released).unwrap();
        }
        Ok(json!({"text":"discard me","words":[],"no_speech":false}))
    }));
    let mut ids = Vec::new();
    for n in 0..LANE_MAX {
        let mut p = request(&format!("q{n}"));
        if n % 2 == 1 {
            p["model"] = json!(catalog::lane_id(MODEL, &first(&state)));
        }
        ids.push(call(&state, "alice", "media.submit", p).await.unwrap()["job_id"].clone());
    }
    let before = fs::read_dir(persistence::directory(&state).unwrap())
        .unwrap()
        .count();
    let error = call(&state, "alice", "media.submit", request("overflow"))
        .await
        .unwrap_err();
    assert_eq!(error.0["code"], "queue_full");
    assert!(error.0["detail"]["retry_after_ms"].as_u64().unwrap() > 0);
    assert_eq!(
        fs::read_dir(persistence::directory(&state).unwrap())
            .unwrap()
            .count(),
        before
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        while started.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(started.load(Ordering::SeqCst), 1);
    assert_eq!(
        call(&state, "alice", "media.cancel", json!({"job_id":ids[0]}))
            .await
            .unwrap()["status"],
        "cancelled"
    );
    assert_eq!(
        call(&state, "alice", "media.result", json!({"job_id":ids[0]}))
            .await
            .unwrap_err()
            .0["code"],
        "job_not_done"
    );
    for id in ids.iter().skip(1) {
        call(&state, "alice", "media.cancel", json!({"job_id":id}))
            .await
            .unwrap();
    }
    *release.0.lock().unwrap() = true;
    release.1.notify_all();
    let cache = lane_cache(&state.runtime, &catalog::lane_id(MODEL, &first(&state)));
    let _drained = cache.lock().await;
    assert_eq!(
        call(&state, "alice", "media.status", json!({"job_id":ids[0]}))
            .await
            .unwrap()["status"],
        "cancelled"
    );
    assert_eq!(started.load(Ordering::SeqCst), 1);
    drop(_drained);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_audio_options_upload_capacity_permissions_retention_and_restart() {
    let (root, state) = fixture("media-objects", true);
    let mut bad = request("bad");
    bad["input"]["audio"] = media(b"not a WAV");
    let e = call(&state, "alice", "media.submit", bad)
        .await
        .unwrap_err();
    assert_eq!(e.0["detail"]["field"], "audio");
    let bytes = audio();
    let facts = media(&bytes);
    let begun = call(
        &state,
        "alice",
        "media.upload_begin",
        json!({"mime":"audio/wav","bytes":bytes.len(),"sha256":facts["sha256"]}),
    )
    .await
    .unwrap();
    let object = begun["upload_id"].clone();
    let oversized = call(
        &state,
        "alice",
        "media.upload_append",
        json!({"upload_id":object,"offset":0,"data":base64_encode(&vec![0;2*1024*1024+1])}),
    )
    .await
    .unwrap_err();
    assert_eq!(oversized.0["code"], "upload_chunk_too_large");
    call(
        &state,
        "alice",
        "media.upload_append",
        json!({"upload_id":object,"offset":0,"data":facts["data"]}),
    )
    .await
    .unwrap();
    call(
        &state,
        "alice",
        "media.upload_commit",
        json!({"upload_id":object}),
    )
    .await
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = persistence::directory(&state).unwrap();
        assert_eq!(
            fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(dir.join(object.as_str().unwrap()))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
    let mut p = request("object");
    p["input"]["audio"] = facts.clone();
    p["input"]["audio"].as_object_mut().unwrap().remove("data");
    p["input"]["audio"]["object_id"] = object.clone();
    p["input"]["language"] = json!("en-GB");
    let id = call(&state, "alice", "media.submit", p.clone())
        .await
        .unwrap()["job_id"]
        .clone();
    assert_eq!(done(&state, id.as_str().unwrap()).await["status"], "done");
    let result = call(&state, "alice", "media.result", json!({"job_id":id}))
        .await
        .unwrap();
    assert!(result.get("language").is_none());
    startup(&state).unwrap();
    assert_eq!(
        call(&state, "alice", "media.submit", p).await.unwrap()["job_id"],
        id
    );
    assert_eq!(
        call(&state, "alice", "media.result", json!({"job_id":id}))
            .await
            .unwrap(),
        result
    );
    assert_eq!(
        call(
            &state,
            "alice",
            "media.read",
            json!({"object_id":object,"offset":0,"length":bytes.len()})
        )
        .await
        .unwrap()["data"],
        facts["data"]
    );
    // Reserve the full budget using four maximum-size open uploads; no payload
    // allocation is needed to test rejection before the fifth file is created.
    state
        .store
        .sqlite()
        .with_conn_fenced(|t| {
            t.execute("UPDATE media_objects SET state='gone'", [])?;
            Ok(())
        })
        .unwrap();
    for _ in 0..4 {
        call(
            &state,
            "alice",
            "media.upload_begin",
            json!({"mime":"audio/wav","bytes":UPLOAD_MAX,"sha256":"0".repeat(64)}),
        )
        .await
        .unwrap();
    }
    let files = fs::read_dir(persistence::directory(&state).unwrap())
        .unwrap()
        .count();
    assert_eq!(
        call(
            &state,
            "alice",
            "media.upload_begin",
            json!({"mime":"audio/wav","bytes":1,"sha256":"0".repeat(64)})
        )
        .await
        .unwrap_err()
        .0["code"],
        "queue_full"
    );
    assert_eq!(
        fs::read_dir(persistence::directory(&state).unwrap())
            .unwrap()
            .count(),
        files
    );
    startup(&state).unwrap();
    persistence::sweep(&state, now_ms() + RETENTION_MS + 1).unwrap();
    assert_eq!(
        fs::read_dir(persistence::directory(&state).unwrap())
            .unwrap()
            .count(),
        0
    );
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_observation_pages_reassemble_and_unload_releases_cached_host() {
    let (root, mut state) = fixture("media-observation", true);
    Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime)
        .unwrap()
        .certify_observation = true;
    let bytes = vec![37u8; PAGE + 31];
    let expected = bytes.clone();
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |lane, _| {
        Ok(
            json!({"text":"hello","words":[],"no_speech":false,"_observation":{"lane_id":lane,"fingerprint":"pin","valid_encoder_frames":1,"triples":"","encoder_output":base64_encode(&bytes),"decode_trace":""}}),
        )
    }));
    let id = call(&state, "alice", "media.submit", request("observation"))
        .await
        .unwrap()["job_id"]
        .clone();
    assert_eq!(done(&state, id.as_str().unwrap()).await["status"], "done");
    let result = call(&state, "alice", "media.result", json!({"job_id":id}))
        .await
        .unwrap();
    assert_eq!(result["observation"]["encoder_output"]["pages"], 2);
    let mut all = Vec::new();
    for page in 0..2 {
        let data = call(
            &state,
            "alice",
            "certify.transcribe_observation",
            json!({"job_id":id,"part":"encoder_output","page":page}),
        )
        .await
        .unwrap();
        all.extend(STANDARD.decode(data["data"].as_str().unwrap()).unwrap());
    }
    assert_eq!(all, expected);
    assert_eq!(
        result["observation"]["encoder_output"]["sha256"],
        format!("{:x}", Sha256::digest(&all))
    );
    let dropped = Arc::new(AtomicUsize::new(0));
    struct DropMark(Arc<AtomicUsize>);
    impl Drop for DropMark {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let marker = DropMark(dropped.clone());
    let selected = first(&state);
    let lane = catalog::lane_id(MODEL, &selected);
    let profile = transcribe_host::TranscribeProfile::pinned(
        state
            .runtime
            .release_catalog
            .entry(MODEL)
            .unwrap()
            .backend(&selected)
            .unwrap()
            .profile
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    lane_cache(&state.runtime, &lane).lock().await.host = Some(
        transcribe_host::TranscribeHost::in_process_for_test(profile, move |_| {
            let _ = &marker;
            unreachable!()
        }),
    );
    let result = crate::tests::response_result(
        model_unload(state.clone(), json!({"model_id":lane})).await,
        "model.unload",
    );
    assert_eq!(result["state"], "unloaded");
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_restart_fails_only_nonterminal_work_and_retains_objects_for_one_hour() {
    let (root, state) = fixture("media-recovery", true);
    let lane = catalog::lane_id(MODEL, &first(&state));
    let bytes = audio();
    let m: objects::MediaValue = serde_json::from_value(media(&bytes)).unwrap();
    let mut ids = Vec::new();
    for name in ["queued", "running", "cancelled", "done"] {
        let p = request(name);
        let typed = serde_json::from_value(p.clone()).unwrap();
        let staged = persistence::stage(&state, &bytes).unwrap();
        let id = persistence::admit(
            &state,
            "alice",
            &typed,
            &persistence::binding(&p),
            &lane,
            &m,
            Some(&staged),
        )
        .unwrap();
        if name == "running" {
            assert!(persistence::start(&state, &id).unwrap());
        }
        if name == "cancelled" {
            persistence::job_answer(&state, "alice", "media.cancel", json!({"job_id":id})).unwrap();
        }
        if name == "done" {
            super::results::finish(
                &state,
                &id,
                Ok(json!({"text":"saved","words":[],"no_speech":false})),
            );
        }
        ids.push(id);
    }
    fs::write(
        persistence::directory(&state).unwrap().join("orphan"),
        b"private orphan",
    )
    .unwrap();
    startup(&state).unwrap();
    for id in &ids[..2] {
        let v = call(&state, "alice", "media.status", json!({"job_id":id}))
            .await
            .unwrap();
        assert_eq!(v["status"], "failed");
        assert_eq!(v["failure"]["code"], "module_restarted");
        assert_eq!(v["failure"]["class"], "transient");
        crate::cause_baseline_tests::assert_causes(&v, &["work_interrupted"]);
        if id == &ids[0] {
            let body = cortexkit_role_media::wire::reply_body(&v).unwrap();
            crate::cause_baseline_tests::assert_sample(
                "media-work-interrupted",
                "media.status",
                json!({"job_id":"<job>"}),
                serde_json::from_slice(&body).unwrap(),
            );
        }
    }
    assert_eq!(
        call(&state, "alice", "media.status", json!({"job_id":ids[2]}))
            .await
            .unwrap()["status"],
        "cancelled"
    );
    assert_eq!(
        call(&state, "alice", "media.result", json!({"job_id":ids[3]}))
            .await
            .unwrap()["text"],
        "saved"
    );
    super::results::finish(&state, &ids[0], Ok(json!({"text":"late result"})));
    assert_eq!(
        call(&state, "alice", "media.status", json!({"job_id":ids[0]}))
            .await
            .unwrap()["failure"]["code"],
        "module_restarted"
    );
    let earliest: u64 = state
        .store
        .sqlite()
        .with_conn(|c| {
            c.query_row(
                "SELECT min(retained_ms) FROM media_objects WHERE state='committed'",
                [],
                |r| crate::sqlite_integer::row_u64(r, 0),
            )
        })
        .unwrap();
    persistence::sweep(&state, earliest - 1).unwrap();
    // Four recordings and the result of the finished job.
    assert_eq!(
        fs::read_dir(persistence::directory(&state).unwrap())
            .unwrap()
            .count(),
        5
    );
    persistence::sweep(&state, now_ms() + RETENTION_MS + 1).unwrap();
    assert_eq!(
        fs::read_dir(persistence::directory(&state).unwrap())
            .unwrap()
            .count(),
        0
    );
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_large_result_is_a_retained_checksummed_object() {
    let (root, state) = fixture("media-output-object", true);
    let output =
        json!({"text":"x".repeat(cortexkit_role_media::MESSAGE_MAX),"words":[],"no_speech":false});
    let expected = serde_json::to_vec(&output).unwrap();
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| Ok(output.clone())));
    let id = call(&state, "alice", "media.submit", request("large"))
        .await
        .unwrap()["job_id"]
        .clone();
    assert_eq!(done(&state, id.as_str().unwrap()).await["status"], "done");
    let output = call(&state, "alice", "media.result", json!({"job_id":id}))
        .await
        .unwrap();
    let object = &output["output_object"];
    assert_eq!(object["mime"], "application/json");
    assert_eq!(object["bytes"], expected.len());
    assert_eq!(object["sha256"], format!("{:x}", Sha256::digest(&expected)));
    let mut all = Vec::new();
    while all.len() < expected.len() {
        let part = call(
            &state,
            "alice",
            "media.read",
            json!({"object_id":object["object_id"],"offset":all.len(),"length":2*1024*1024}),
        )
        .await
        .unwrap();
        all.extend(STANDARD.decode(part["data"].as_str().unwrap()).unwrap());
    }
    assert_eq!(all, expected);
    cleanup(root, state).await;
}

#[cfg(unix)]
#[tokio::test]
async fn a_speech_worker_that_dies_in_two_loads_in_a_row_gets_a_rest() {
    use synapse_core::{worker_engine_names::CUDA_WORKER_ENGINE, EngineIdentity};
    use transcribe_host::{ObservationMode, TranscribeHost, TranscribeProfile};

    let (root, state) = fixture("media-cold-crashes", true);
    let dying = crate::test_binaries::DyingWorker::new("ssc");
    *state.runtime.media.runner.lock().unwrap() = None;
    *state.runtime.media.loader.lock().unwrap() = Some(Arc::new({
        let runtime = Arc::downgrade(&state.runtime);
        let (program, folder) = (dying.program.clone(), dying.folder.clone());
        move |lane: &str| {
            let runtime = runtime.upgrade().unwrap();
            let mut config = worker_config(&runtime, lane, program.clone(), folder.clone());
            config.engine_identity = Some(EngineIdentity {
                engine: CUDA_WORKER_ENGINE.into(),
                version: "test".into(),
                build_flags: Default::default(),
            });
            let artifact = ValidatedArtifact {
                digest: "sha256:unused".into(),
                format: "safetensors-package".into(),
            };
            let mut spec = RuntimeConfig::default();
            spec.values.insert("artifact_path".into(), "unused".into());
            let profile = TranscribeProfile::pinned("parakeet-tdt-0.6b-v3.owned-cuda").unwrap();
            TranscribeHost::load_worker(profile, config, &artifact, &spec, ObservationMode::Serving)
        }
    }));
    let lane = catalog::lane_id(MODEL, &first(&state));
    let cache = lane_cache(&state.runtime, &lane);
    for (name, quarantined) in [("first", Value::Null), ("second", json!("true"))] {
        let job = call(&state, "alice", "media.submit", request(name)).await;
        let status = done(&state, job.unwrap()["job_id"].as_str().unwrap()).await;
        assert_eq!(status["failure"]["code"], "engine_crashed", "{status}");
        assert_eq!(status["failure"]["detail"]["quarantined"], quarantined);
        // Ends the wait after a failed load, but not the count: the engine also
        // retires in this way to make room for another model.
        cache.lock().await.release(&state.runtime, &lane);
    }
    let refusal = call(&state, "alice", "media.submit", request("third")).await;
    let refusal = refusal.unwrap_err().0;
    assert_eq!(refusal["detail"]["quarantined"], true, "{refusal}");
    assert!(refusal["detail"]["retry_after_ms"].as_u64().unwrap() > 500_000);
    assert_eq!(dying.starts(), 2, "a resting lane starts no worker");

    unload(&state.runtime, Some(&lane), false, ())
        .await
        .unwrap();
    let job = call(&state, "alice", "media.submit", request("fourth")).await;
    let status = done(&state, job.unwrap()["job_id"].as_str().unwrap()).await;
    assert_eq!(status["failure"]["detail"]["quarantined"], Value::Null);
    assert_eq!(dying.starts(), 3, "an unload ends the rest");
    cleanup(root, state).await;
}

#[cfg(unix)]
#[tokio::test]
async fn a_resting_speech_worker_is_a_finding_until_its_lane_retires() {
    let (root, state) = fixture("media-rest-finding", true);
    let (entry, backend) = select(&state, MODEL).unwrap();
    let lane = backend.lane_id(&entry.id);
    let config = worker_config(&state.runtime, &lane, "unused".into(), "unused".into());
    let engine = worker_host::WorkerEngine::new(config).unwrap();
    let model = engine.insert_loaded_model_for_test("speech".into(), 0, 0, None);
    engine.quarantine_transcribe_for_test(&model);
    let profile =
        transcribe_host::TranscribeProfile::pinned(backend.profile.as_deref().unwrap()).unwrap();
    lane_cache(&state.runtime, &lane).lock().await.host = Some(
        transcribe_host::TranscribeHost::worker_for_test(profile, engine, model),
    );
    let findings = || {
        crate::tests::response_result(
            crate::diagnostics_findings::handle(&state, Value::Null),
            "diagnostics.findings",
        )["findings"]
            .clone()
    };
    let woken = || {
        use std::future::Future;
        let mut notified = std::pin::pin!(state.runtime.findings_changed.notified());
        notified
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
            .is_ready()
    };

    revalidate(state.clone(), entry, backend).await.unwrap();
    assert!(woken(), "entering the rest must wake the findings event");
    // A running recording holds the lane, and the diagnosis doesn't wait for it.
    let running = lane_cache(&state.runtime, &lane).lock_owned().await;
    let reported = findings();
    assert_eq!(reported[0]["check"], "worker_quarantined", "{reported}");
    crate::cause_baseline_tests::assert_causes(&reported[0], &["model_resting"]);
    assert_eq!(
        reported[0]["samples"],
        json!([{"lane_id":lane,"cached":false}])
    );
    drop(running);

    unload(&state.runtime, None, false, ()).await.unwrap();
    assert!(woken(), "leaving the rest must wake the findings event");
    assert_eq!(findings(), json!([]));
    cleanup(root, state).await;
}

#[cfg(unix)]
#[tokio::test]
async fn media_quarantine_never_falls_back_and_submit_does_not_store() {
    let (root, state) = fixture("media-quarantine", true);
    let backend = first(&state);
    let lane = catalog::lane_id(MODEL, &backend);
    let cfg = worker_config(&state.runtime, &lane, "unused".into(), root.join("worker"));
    let engine = worker_host::WorkerEngine::new(cfg).unwrap();
    let model = engine.insert_loaded_model_for_test("speech".into(), 0, 0, None);
    engine.quarantine_transcribe_for_test(&model);
    let profile = transcribe_host::TranscribeProfile::pinned(
        state
            .runtime
            .release_catalog
            .entry(MODEL)
            .unwrap()
            .backend(&backend)
            .unwrap()
            .profile
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    lane_cache(&state.runtime, &lane).lock().await.host = Some(
        transcribe_host::TranscribeHost::worker_for_test(profile, engine, model),
    );
    for id in [MODEL.to_string(), lane.clone()] {
        let mut p = request(&id);
        p["model"] = json!(id);
        let e = call(&state, "alice", "media.submit", p).await.unwrap_err();
        assert_eq!(e.0["code"], "engine_crashed");
        assert_eq!(e.0["detail"]["lane_id"], lane);
        assert_eq!(e.0["detail"]["quarantined"], true);
        let retry = e.0["detail"]["retry_after_ms"].as_u64().unwrap();
        assert!((599000..=600000).contains(&retry));
    }
    let jobs: i64 = state
        .store
        .sqlite()
        .with_conn(|c| c.query_row("SELECT count(*) FROM media_jobs", [], |r| r.get(0)))
        .unwrap();
    assert_eq!(jobs, 0);
    assert_eq!(
        fs::read_dir(persistence::directory(&state).unwrap())
            .unwrap()
            .count(),
        0
    );
    unload(&state.runtime, None, false, ()).await.unwrap();
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_decoded_duration_overflow_fails_accepted_job_without_loading_engine() {
    let (root, state) = fixture("media-duration", true);
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        count.fetch_add(1, Ordering::SeqCst);
        unreachable!("over-limit audio must not reach a host")
    }));
    let samples = 600_001u32 * 16;
    let size = samples * 2;
    let mut wav = Vec::with_capacity(size as usize + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(size + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&32000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&size.to_le_bytes());
    wav.resize(size as usize + 44, 0);
    let sha = format!("{:x}", Sha256::digest(&wav));
    let id = call(
        &state,
        "alice",
        "media.upload_begin",
        json!({"mime":"audio/wav","bytes":wav.len(),"sha256":sha}),
    )
    .await
    .unwrap()["upload_id"]
        .clone();
    let mut received = 0;
    for chunk in wav.chunks(2 * 1024 * 1024) {
        call(
            &state,
            "alice",
            "media.upload_append",
            json!({"upload_id":id,"offset":received,"data":base64_encode(chunk)}),
        )
        .await
        .unwrap();
        received += chunk.len();
    }
    call(
        &state,
        "alice",
        "media.upload_commit",
        json!({"upload_id":id}),
    )
    .await
    .unwrap();
    let mut p = request("long");
    p["input"]["audio"] = json!({"mime":"audio/wav","bytes":wav.len(),"sha256":sha,"object_id":id});
    let job = call(&state, "alice", "media.submit", p.clone())
        .await
        .unwrap()["job_id"]
        .clone();
    let status = done(&state, job.as_str().unwrap()).await;
    assert_eq!(status["status"], "failed");
    assert_eq!(status["failure"]["code"], "input_too_large");
    assert_eq!(status["failure"]["detail"]["field"], "input.audio");
    assert_eq!(status["failure"]["detail"]["limit"], "max_duration_ms");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    p["client_job_id"] = json!("stated");
    p["input"]["audio"]["duration_ms"] = json!(600001);
    let e = call(&state, "alice", "media.submit", p).await.unwrap_err();
    assert_eq!(e.0["code"], "input_too_large");
    assert_eq!(e.0["detail"]["limit"], "max_duration_ms");
    assert!(
        lane_cache(&state.runtime, &catalog::lane_id(MODEL, &first(&state)))
            .lock()
            .await
            .host
            .is_none()
    );
    cleanup(root, state).await;
}
