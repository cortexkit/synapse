use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use synapse_core::worker_framing_sync::{read_frame, read_json_frame};
use synapse_core::{
    decode_asr_tokens_frame, AsrLoadArtifact, AsrLoadManifest, DEFAULT_MAX_FRAME_BYTES,
};
use synapse_engine_cuda::qwen3_asr::AsrObservation;

use super::{profile::*, *};

pub(super) struct Scratch(pub(super) PathBuf);

impl Scratch {
    pub(super) fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../target/scratch/cuda-asr-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn runtime() -> BTreeMap<String, String> {
    [
        ("profile", PROFILE),
        ("operation", "transcribe"),
        ("asr_revision", REVISION),
        ("max_duration_ms", "600000"),
    ]
    .map(|(key, value)| (key.into(), value.into()))
    .into()
}

#[test]
fn asr_load_envelope_requires_maximum_encoder_frame_and_matching_revision() {
    let mut config = runtime();
    assert_eq!(check_runtime(&config, 63_897_600), Ok(60_000));
    assert_eq!(check_runtime(&config, 63_897_599), Err("asr_frame_limit"));
    config.insert("max_duration_ms".into(), "600001".into());
    assert_eq!(
        check_runtime(&config, DEFAULT_MAX_FRAME_BYTES),
        Err("asr_profile_invalid")
    );
    config.insert("asr_revision".into(), "caller-selected".into());
    assert_eq!(
        check_runtime(&config, DEFAULT_MAX_FRAME_BYTES),
        Err("asr_revision_mismatch")
    );
}

#[test]
fn asr_load_refuses_self_consistent_manifest_naming_foreign_file() {
    let dir = Scratch::new();
    let pinned = pinned_manifest();
    let mut offered = pinned.clone();
    offered.q8_0.path = "foreign.bin".into();
    for entry in [
        &mut offered.q8_0,
        &mut offered.tensor_index,
        &mut offered.f16,
    ] {
        let contents = format!("test bytes for {}", entry.path);
        fs::write(dir.0.join(&entry.path), &contents).unwrap();
        entry.digest = hash(contents.as_bytes());
    }
    let bytes = serde_json::to_vec(&offered).unwrap();
    let path = dir.0.join("load.json");
    fs::write(&path, &bytes).unwrap();
    let digest = hash(&bytes);

    // Both the offered LOAD digest and every listed artifact digest are honest.
    // The refusal must come from comparing against the worker's own profile.
    let Err(error) = verify_package(&path, &digest, &pinned, Default::default()) else {
        panic!("a foreign artifact was accepted")
    };
    assert_eq!(
        error.to_string(),
        "ASR LOAD manifest differs from the embedded profile"
    );

    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    {
        let mut state = crate::WorkerState::default();
        let response = crate::handle_load_with_probe(
            &mut state,
            "bad-load".into(),
            path.to_str().unwrap().into(),
            digest,
            synapse_core::QWEN3_ASR_FORMAT.into(),
            runtime(),
            crate::LoadEnvironment {
                probe: || panic!("foreign manifest must be refused before probing CUDA"),
                max_frame: DEFAULT_MAX_FRAME_BYTES,
            },
        )
        .unwrap();
        assert!(
            matches!(response, WorkerResponse::Err { code, .. } if code == "package_digest_mismatch")
        );
        assert!(state.loaded.is_none());
    }
}

#[test]
fn asr_load_hashes_each_listed_file_after_verifying_the_manifest() {
    let dir = Scratch::new();
    let artifact = |name: &str| {
        fs::write(dir.0.join(name), name).unwrap();
        AsrLoadArtifact {
            path: name.into(),
            digest: hash(name.as_bytes()),
        }
    };
    let pins = AsrLoadManifest {
        q8_0: artifact("weights.q8_0"),
        tensor_index: artifact("lineage.json"),
        f16: artifact("remaining.f16.safetensors"),
    };
    let manifest = serde_json::to_vec(&pins).unwrap();
    let digest = hash(&manifest);
    let load_path = dir.0.join("load.json");
    fs::write(&load_path, &manifest).unwrap();
    let verified = verify_package(&load_path, &digest, &pins, Default::default()).unwrap();
    assert_eq!(
        verified.paths().lineage,
        dir.0.join(&pins.tensor_index.path)
    );
    for path in [&pins.q8_0.path, &pins.tensor_index.path, &pins.f16.path] {
        fs::write(dir.0.join(path), "different bytes").unwrap();
        let Err(error) = verify_package(&load_path, &digest, &pins, Default::default()) else {
            panic!("changed {path} was accepted")
        };
        assert_eq!(
            error.to_string(),
            format!("ASR artifact {path} differs from the embedded profile")
        );
        fs::write(dir.0.join(path), path).unwrap();
    }
    fs::write(&load_path, [manifest.as_slice(), b"\n"].concat()).unwrap();
    assert!(verify_package(&load_path, &digest, &pins, Default::default()).is_err());
}

fn request(observe: bool, forced_ids: Option<&[u32]>) -> AsrRequest<'_> {
    AsrRequest {
        mel: &[0.0; 128],
        mel_frames: 1,
        valid_mel_frames: 1,
        prompt_ids: &[1, 151_676, 3],
        span: 1..2,
        max_new_tokens: 8,
        observe,
        forced_ids,
    }
}

#[test]
fn asr_transcribe_forwards_progress_before_observations_and_preserves_forced_count() {
    const LIMIT: u32 = DEFAULT_MAX_FRAME_BYTES;
    for (forcing, ids) in [
        (&[][..], vec![151_645]),
        (&[19, 20][..], vec![151_645, 8, 151_643]),
    ] {
        let mut bytes = Vec::new();
        run(
            &mut bytes,
            LIMIT,
            "asr",
            request(true, Some(forcing)),
            |request, progress| {
                assert_eq!(request.forced_ids, Some(forcing));
                progress()?;
                progress()?;
                Ok(AsrOutput {
                    peak_device_memory_bytes: request.observe.then_some(4096),
                    generated_ids: ids.clone(),
                    observation: Some(AsrObservation {
                        encoder_output: vec![1.0; ASR_ENCODER_WIDTH],
                        top_two_margins: vec![0.5; ids.len()],
                    }),
                })
            },
        )
        .unwrap();
        let mut wire = Cursor::new(&bytes);
        for expected in [1, 2] {
            assert!(matches!(read_json_frame(&mut wire, LIMIT).unwrap(),
                WorkerResponse::Progress { req_id, completed, phase: WorkerProgressPhase::Inference }
                if req_id == "asr" && completed == expected));
        }
        assert!(matches!(read_json_frame(&mut wire, LIMIT).unwrap(),
            WorkerResponse::AsrEncoderOutput { req_id, audio_tokens: 1 } if req_id == "asr"));
        let encoder = read_frame(&mut wire, LIMIT).unwrap();
        assert_eq!(encoder, 1.0_f32.to_le_bytes().repeat(ASR_ENCODER_WIDTH));
        assert!(matches!(read_json_frame(&mut wire, LIMIT).unwrap(),
            WorkerResponse::AsrTokens { req_id, count, observe: true, peak_device_memory_bytes: Some(4096) } if req_id == "asr" && count == ids.len()));
        let output =
            decode_asr_tokens_frame(&read_frame(&mut wire, LIMIT).unwrap(), ids.len(), true)
                .unwrap();
        assert_eq!(output.ids, ids);
        let observed_ids: Vec<_> = output
            .observations
            .unwrap()
            .into_iter()
            .map(|step| {
                assert_eq!(step.margin, 0.5);
                step.top1_id
            })
            .collect();
        assert_eq!(observed_ids, ids);
        assert_eq!(wire.position() as usize, bytes.len());
    }
}

#[test]
fn asr_transcribe_without_stop_returns_decode_limit_reached_not_partial_tokens() {
    const LIMIT: u32 = DEFAULT_MAX_FRAME_BYTES;
    let mut bytes = Vec::new();
    run(
        &mut bytes,
        LIMIT,
        "no-stop",
        request(false, None),
        |_, progress| {
            progress()?;
            Err(AsrError::DecodeLimitReached.into())
        },
    )
    .unwrap();
    let mut wire = Cursor::new(&bytes);
    assert!(matches!(
        read_json_frame(&mut wire, LIMIT).unwrap(),
        WorkerResponse::Progress { .. }
    ));
    assert!(matches!(read_json_frame(&mut wire, LIMIT).unwrap(),
        WorkerResponse::Err { req_id: Some(req_id), code, .. }
        if req_id == "no-stop" && code == "decode_limit_reached"));
    assert_eq!(wire.position() as usize, bytes.len());
}

#[test]
fn asr_transcribe_ends_the_session_when_cuda_is_lost_but_not_when_memory_is_full() {
    const LIMIT: u32 = DEFAULT_MAX_FRAME_BYTES;
    let mut bytes = Vec::new();
    let lost = CudaFailure::ProcessUnusable("the launch timed out and was terminated".into());
    let ended = run(&mut bytes, LIMIT, "lost", request(false, None), |_, _| {
        Err(lost.clone().into())
    });
    assert_eq!(ended.unwrap_err().downcast_ref(), Some(&lost));
    assert!(bytes.is_empty(), "a lost GPU must not be answered");

    run(&mut bytes, LIMIT, "full", request(false, None), |_, _| {
        Err(CudaFailure::OutOfMemory("out of memory".into()).into())
    })
    .unwrap();
    assert!(
        matches!(read_json_frame(&mut Cursor::new(&bytes), LIMIT).unwrap(),
        WorkerResponse::Err { req_id: Some(req_id), code, .. }
        if req_id == "full" && code == synapse_core::VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED)
    );
}
