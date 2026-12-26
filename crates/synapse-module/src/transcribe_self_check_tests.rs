#![cfg(test)]

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use transcribe_host::TranscribeProfile;

fn fixture(label: &str, backend: &str) -> (PathBuf, Arc<ModuleState>, Lane) {
    let (root, descriptor) = crate::tests::test_storage_descriptor(label);
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = crate::tests::test_machine_profile("speech-check-os");
    store.activate_profile(&profile, 1, 1000).unwrap();
    let state = crate::tests::test_module_state(store, profile);
    let engine = if backend == "metal" {
        "owned-metal"
    } else {
        "owned-cuda"
    };
    let lane = Lane {
        catalog_id: "parakeet-tdt-0.6b-v3".into(),
        backend: backend.into(),
        profile: format!("parakeet-tdt-0.6b-v3.{engine}"),
        fingerprint: "test-pin".into(),
        manifest_digest: "test-manifest".into(),
        engine_identity: json!({"engine":engine}),
    };
    (root, state, lane)
}

#[derive(Clone, Copy)]
enum Behavior {
    Pass,
    Mismatch,
    Runtime,
}

fn output(
    request: &synapse_core::TranscribeRequest,
    behavior: Behavior,
    index: usize,
) -> Result<synapse_core::TranscribeOutput, EngineError> {
    assert!(
        !request.observe,
        "certification mode must not leak into a self-check"
    );
    assert_eq!(request.mel.len(), request.mel_frames * 128);
    assert!(request.mel.iter().all(|n| n.is_finite()));
    if matches!(behavior, Behavior::Runtime) {
        return Err(EngineError {
            stage: EngineErrorStage::Inference,
            risk_class: synapse_core::EngineRiskClass::AbortSafe,
            message: "runtime fixture".into(),
            retry_after_ms: None,
            safe_to_retry_same_request: false,
        });
    }
    let cases =
        synapse_certify::self_check::speech::load("parakeet-tdt-0.6b-v3.owned-metal").unwrap();
    let case = &cases[index];
    assert_eq!(
        request.valid_mel_frames.div_ceil(8),
        case.valid_encoder_frames
    );
    let mut triples = case
        .triples
        .iter()
        .map(|t| synapse_core::TranscriptRecord {
            token_id: t[0],
            frame_index: t[1],
            duration: t[2],
        })
        .collect::<Vec<_>>();
    if matches!(behavior, Behavior::Mismatch) {
        triples.push(synapse_core::TranscriptRecord {
            token_id: 380,
            frame_index: 0,
            duration: 1,
        });
    }
    Ok(synapse_core::TranscribeOutput {
        valid_encoder_frames: case.valid_encoder_frames,
        triples,
        observation: None,
    })
}

fn host(lane: &Lane, behavior: Behavior, calls: Arc<AtomicUsize>) -> TranscribeHost {
    let profile = TranscribeProfile::pinned(&lane.profile).unwrap();
    #[cfg(unix)]
    if lane.backend == "cuda" {
        let engine = worker_host::WorkerEngine::new(worker_host::WorkerHostConfig::new(
            "/bin/false",
            "unused",
        ))
        .unwrap();
        let model = engine.insert_loaded_model_for_test("speech-check".into(), 1024, 0, None);
        engine.attach_mock_worker_for_test(move |request, raw| {
            let synapse_core::WorkerRequest::Transcribe {
                req_id,
                mel_frames,
                valid_mel_frames,
                observe,
                ..
            } = request
            else {
                panic!("expected TRANSCRIBE")
            };
            let request = synapse_core::TranscribeRequest {
                mel: synapse_core::decode_f32_frame(raw.unwrap()).unwrap(),
                mel_frames: *mel_frames,
                valid_mel_frames: *valid_mel_frames,
                observe: *observe,
            };
            let index = calls.fetch_add(1, Ordering::SeqCst);
            match output(&request, behavior, index) {
                Ok(out) => (
                    synapse_core::WorkerResponse::Transcript {
                        req_id: req_id.clone(),
                        valid_encoder_frames: out.valid_encoder_frames,
                        count: out.triples.len(),
                        peak_device_memory_bytes: None,
                        peak_storage_buffer_bytes: None,
                    },
                    Some(synapse_core::encode_transcript_frame(&out.triples)),
                ),
                Err(_) => (
                    synapse_core::WorkerResponse::Err {
                        req_id: Some(req_id.clone()),
                        code: "engine_crashed".into(),
                        msg: "runtime fixture".into(),
                        memory_admission: None,
                    },
                    None,
                ),
            }
        });
        return TranscribeHost::worker_for_test(profile, engine, model);
    }
    TranscribeHost::in_process_for_test(profile, move |request| {
        output(&request, behavior, calls.fetch_add(1, Ordering::SeqCst))
    })
}

fn outcomes(backend: &str) {
    for (name, behavior, code) in [
        ("pass", Behavior::Pass, None),
        ("mismatch", Behavior::Mismatch, Some("self_check_failed")),
        ("runtime", Behavior::Runtime, Some("engine_crashed")),
    ] {
        let (root, state, lane) = fixture(&format!("speech-{backend}-{name}"), backend);
        let calls = Arc::new(AtomicUsize::new(0));
        let mut phases = Vec::new();
        let result = ensure(
            &state,
            &lane,
            || Ok(host(&lane, behavior, calls.clone())),
            |p| phases.push(p),
        );
        if let Some(code) = code {
            let error = result.err().unwrap();
            assert_eq!(error.code, code);
            if code == "self_check_failed" {
                assert_eq!(error.class, ErrorClass::Permanent);
                assert!(error.retry_after_ms.is_none());
                let details = error.details.unwrap();
                assert_eq!(details["backend"], backend);
                assert_eq!(
                    details["model_id"],
                    catalog::lane_id(&lane.catalog_id, backend)
                );
                assert_eq!(
                    details["check_id"],
                    projection(&state, &lane).unwrap()["check_id"]
                );
                assert!(details["reason"].as_str().unwrap().contains("silence-1s"));
                assert_eq!(projection(&state, &lane).unwrap()["state"], "failed");
                assert_eq!(
                    ensure(
                        &state,
                        &lane,
                        || panic!("permanent failures never load again"),
                        |_| {}
                    )
                    .err()
                    .unwrap()
                    .code,
                    code
                );
            } else {
                assert_eq!(error.class, ErrorClass::Transient);
                assert!(error.retry_after_ms.is_some());
                assert_eq!(projection(&state, &lane).unwrap()["state"], "pending");
            }
        } else {
            drop(result.unwrap());
            assert_eq!(calls.load(Ordering::SeqCst), 3);
            assert_eq!(phases, ["loading", "self_check", "ready"]);
            assert_eq!(projection(&state, &lane).unwrap()["state"], "passed");
            let (check_id, _) = key(&state, &lane).unwrap();
            let generation = || {
                state
                    .store
                    .sqlite()
                    .with_conn(|conn| {
                        conn.query_row(
                            "SELECT generation FROM catalog_self_checks WHERE check_id=?1",
                            [&check_id],
                            |row| crate::sqlite_integer::row_u64(row, 0),
                        )
                    })
                    .unwrap()
            };
            let checked_generation = generation();
            let checked_at = projection(&state, &lane).unwrap()["checked_at_ms"].clone();
            let checked_wall = wall_ms(&state, &lane).unwrap().unwrap();
            assert_ne!(json!(checked_wall), checked_at);
            drop(
                ensure(
                    &state,
                    &lane,
                    || Ok(host(&lane, Behavior::Runtime, calls.clone())),
                    |_| {},
                )
                .unwrap(),
            );
            assert_eq!(
                calls.load(Ordering::SeqCst),
                3,
                "cached pass runs no inference"
            );
            assert_eq!(wall_ms(&state, &lane).unwrap(), Some(checked_wall));
            assert_eq!(
                generation(),
                checked_generation,
                "reusing evidence starts no new check"
            );
            assert_eq!(
                projection(&state, &lane).unwrap()["checked_at_ms"],
                checked_at
            );
        }
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn speech_self_check_in_process_outcomes() {
    outcomes("metal");
}

#[test]
fn speech_self_check_background_measures_a_cached_pass_without_rechecking() {
    let (root, state, lane) = fixture("speech-speed", "metal");
    let calls = Arc::new(AtomicUsize::new(0));
    let load = || Ok(host(&lane, Behavior::Pass, calls.clone()));
    drop(ensure(&state, &lane, load, |_| {}).unwrap());
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert!(seconds_per_minute(&state, &lane).unwrap().is_none());

    let mut runs = 0;
    drop(
        ensure_measured(
            &state,
            &lane,
            load,
            |_| {},
            |_| {
                measure_second_run(|| {
                    runs += 1;
                    if runs == 2 {
                        Err(())
                    } else {
                        Ok(())
                    }
                })
            },
        )
        .unwrap(),
    );
    assert_eq!(runs, 2);
    assert!(seconds_per_minute(&state, &lane).unwrap().is_none());
    assert_eq!(projection(&state, &lane).unwrap()["state"], "passed");

    drop(
        ensure_measured(
            &state,
            &lane,
            load,
            |_| {},
            |_| Some(Duration::from_millis(1549)),
        )
        .unwrap(),
    );
    assert_eq!(seconds_per_minute(&state, &lane).unwrap(), Some(1.5));
    drop(
        ensure_measured(
            &state,
            &lane,
            load,
            |_| {},
            |_| panic!("a measured pass isn't measured again"),
        )
        .unwrap(),
    );
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let events = state.store.sqlite().with_conn(|conn| conn.query_row(
        "SELECT group_concat(json_extract(body, '$.generation')) FROM (SELECT body FROM event_outbox WHERE subject=?1 ORDER BY rowid)",
        [store::MODELS_CHANGED_SUBJECT], |row| row.get::<_, String>(0),
    )).unwrap();
    assert_eq!(events, "1,2", "one check event and one speed event");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn speech_self_check_mock_worker_outcomes() {
    outcomes("cuda");
}

#[test]
fn speech_self_check_reference_failure_persists_until_key_change_or_download() {
    reference_failures("metal");
    #[cfg(unix)]
    reference_failures("cuda");
}

fn reference_failures(backend: &str) {
    for invalid in [false, true] {
        let (root, state, mut lane) = fixture(
            if invalid {
                "speech-seal"
            } else {
                "speech-absent"
            },
            backend,
        );
        let error = ensure_using(
            &state,
            &lane,
            || panic!("bad references never infer"),
            |_| {},
            |_| {
                if invalid {
                    Err(synapse_certify::Error("invalid seal".into()))
                } else {
                    synapse_certify::self_check::speech::load("absent")
                }
            },
            None::<fn(&mut TranscribeHost) -> Option<Duration>>,
        )
        .err()
        .unwrap();
        assert_eq!(error.code, "self_check_failed");
        assert!(error.retry_after_ms.is_none());
        assert_eq!(
            ensure(
                &state,
                &lane,
                || panic!("failed reference stays failed"),
                |_| {}
            )
            .err()
            .unwrap(),
            error
        );
        let old = projection(&state, &lane).unwrap()["check_id"].clone();
        lane.fingerprint = "rotated".into();
        assert_ne!(projection(&state, &lane).unwrap()["check_id"], old);
        drop(
            ensure(
                &state,
                &lane,
                || Ok(host(&lane, Behavior::Pass, Arc::new(AtomicUsize::new(0)))),
                |_| {},
            )
            .unwrap(),
        );
        lane.fingerprint = "test-pin".into();
        // This is the same catalog-id reset used by model removal/download.
        state
            .store
            .sqlite()
            .with_conn_fenced(|tx| {
                tx.execute(
                    "DELETE FROM catalog_self_checks WHERE catalog_id=?1",
                    [&lane.catalog_id],
                )
            })
            .unwrap();
        drop(
            ensure(
                &state,
                &lane,
                || Ok(host(&lane, Behavior::Pass, Arc::new(AtomicUsize::new(0)))),
                |_| {},
            )
            .unwrap(),
        );
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn speech_self_check_load_failure_is_retryable_and_precedes_execution() {
    load_failure("metal");
    #[cfg(unix)]
    load_failure("cuda");
}

fn load_failure(backend: &str) {
    let (root, state, lane) = fixture("speech-load", backend);
    let error = ensure(
        &state,
        &lane,
        || Err(TranscribeHostError::Profile("load fixture".into())),
        |_| {},
    )
    .err()
    .unwrap();
    assert_eq!(error.code, "engine_crashed");
    assert!(error.retry_after_ms.is_some());
    assert_eq!(projection(&state, &lane).unwrap()["state"], "pending");
    drop(
        ensure(
            &state,
            &lane,
            || Ok(host(&lane, Behavior::Pass, Arc::new(AtomicUsize::new(0)))),
            |_| {},
        )
        .unwrap(),
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// Uses the actual Metal engine rather than a test callback.
#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires pinned model and SYNAPSE_METAL_SPEECH_GPU=1 hardware opt-in"]
fn speech_self_check_real_metal() {
    assert_eq!(env::var("SYNAPSE_METAL_SPEECH_GPU").as_deref(), Ok("1"));
    let (root, state, lane) = fixture("speech-real-metal", "metal");
    let cfg = RuntimeConfig {
        values: [
            (
                "model_path".into(),
                env::var("SYNAPSE_METAL_SPEECH_MODEL").unwrap(),
            ),
            (
                "config_path".into(),
                Path::new(&env::var("SYNAPSE_METAL_SPEECH_MODEL").unwrap())
                    .with_file_name("config.json")
                    .display()
                    .to_string(),
            ),
        ]
        .into(),
    };
    drop(
        ensure(
            &state,
            &lane,
            || {
                TranscribeHost::load_metal(
                    TranscribeProfile::pinned(&lane.profile).unwrap(),
                    &synapse_core::ValidatedArtifact {
                        format: "safetensors-package".into(),
                        digest: "test".into(),
                    },
                    &cfg,
                    transcribe_host::ObservationMode::Certification,
                )
            },
            |_| {},
        )
        .unwrap(),
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
