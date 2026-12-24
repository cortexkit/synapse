use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use synapse_core::{decode_f32_frame, worker_framing_sync::read_frame, WorkerRequest};
use synapse_engine_cuda::{manifest, qwen3_asr::OwnedCudaQwen3AsrEngine, HardwareFloorProbe};

use super::{
    profile, refuse, run, AsrError, AsrRequest, CudaFailure, WorkerResponse, ASR_ENCODER_WIDTH,
};
use crate::{error_response, LoadEnvironment, LoadedEngine, LoadedModel, WorkerState};

pub(crate) struct LoadedAsr {
    engine: OwnedCudaQwen3AsrEngine,
    max_mel_frames: usize,
}

pub(crate) fn floor_envelope(observed: Result<HardwareFloorProbe>) -> serde_json::Value {
    let profile = manifest::Profile {
        id: profile::PROFILE.into(),
        model: manifest::MANIFEST["models"][profile::MODEL].clone(),
        package_digest: profile::hash(&serde_json::to_vec(&profile::pinned_manifest()).unwrap()),
        floor: manifest::HardwareFloor {
            driver_api: 13_020,
            compute_major: 7,
            compute_minor: 5,
        },
    };
    manifest::floor_envelope_for_profile(observed, &profile)
}

pub(crate) fn load(
    state: &mut WorkerState,
    req_id: String,
    path: &str,
    digest: &str,
    config: &BTreeMap<String, String>,
    environment: LoadEnvironment,
) -> Result<WorkerResponse> {
    let started = Instant::now();
    let max_mel_frames = match profile::check_runtime(config, environment.max_frame) {
        Ok(frames) => frames,
        Err(code) => {
            return Ok(error_response(
                Some(req_id),
                code,
                "CUDA ASR LOAD profile refused",
            ))
        }
    };
    let verified =
        match profile::verify_package(Path::new(path), digest, &profile::pinned_manifest()) {
            Ok(verified) => verified,
            Err(error) => {
                return Ok(error_response(
                    Some(req_id),
                    "package_digest_mismatch",
                    &error.to_string(),
                ))
            }
        };
    let envelope = floor_envelope((environment.probe)());
    if envelope["status"] != "ok" {
        return Ok(error_response(
            Some(req_id),
            envelope["code"].as_str().unwrap(),
            "CUDA floor refused ASR load",
        ));
    }
    let resident_bound = match config
        .get(synapse_core::ASR_RESIDENT_BOUND_BYTES)
        .map(|bound| bound.parse::<u64>())
        .transpose()
    {
        Ok(bound) if bound != Some(0) => bound,
        _ => {
            return Ok(error_response(
                Some(req_id),
                "asr_profile_invalid",
                "invalid ASR resident memory bound",
            ))
        }
    };
    let engine =
        match OwnedCudaQwen3AsrEngine::load_with_resident_bound(verified.paths(), resident_bound) {
            Ok(engine) => engine,
            Err(error) => {
                if let Some(refusal) = error.downcast_ref::<synapse_core::SpeechMemoryRefusal>() {
                    return Ok(refusal.response(req_id));
                }
                if let Some(failure) = error.downcast_ref::<CudaFailure>() {
                    return crate::failure::load_reply(req_id, failure);
                }
                let message = error.to_string();
                let code = if matches!(
                    error.downcast_ref::<AsrError>(),
                    Some(AsrError::PackageDigestMismatch(_))
                ) {
                    "package_digest_mismatch"
                } else if message.starts_with("cuda_") {
                    message.as_str()
                } else {
                    "artifact_invalid"
                };
                return Ok(error_response(Some(req_id), code, &message));
            }
        };
    let model_ref = format!("{}:{digest}", profile::PROFILE);
    let residency = engine
        .resident_device_memory_bytes()
        .ok()
        .zip(synapse_core::worker_protocol::asr_host_rss_bytes())
        .map(
            |(device_bytes, host_rss_bytes)| synapse_core::worker_protocol::AsrResidency {
                device_bytes,
                host_rss_bytes,
            },
        );
    state.loaded = Some(LoadedModel {
        model_ref: model_ref.clone(),
        engine: LoadedEngine::Asr(LoadedAsr {
            engine,
            max_mel_frames,
        }),
    });
    let mut response = WorkerResponse::loaded(
        req_id,
        model_ref,
        ASR_ENCODER_WIDTH,
        started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
        None,
        None,
    );
    if let WorkerResponse::Loaded {
        asr_revision,
        asr_residency,
        ..
    } = &mut response
    {
        *asr_revision = Some(profile::REVISION.into());
        *asr_residency = residency;
    }
    Ok(response)
}

pub(crate) fn serve(
    stream: &mut (impl Read + Write),
    max_frame: u32,
    state: &WorkerState,
    request: WorkerRequest,
) -> Result<()> {
    let raw = read_frame(stream, max_frame).context("read ASR mel frame")?;
    let validation = request.validate_raw_frame(&raw);
    let WorkerRequest::AsrTranscribe {
        req_id,
        model_ref,
        mel_frames,
        valid_mel_frames,
        observe,
        prompt_ids,
        span,
        max_new_tokens,
        forced_ids,
    } = request
    else {
        unreachable!()
    };
    if let Err(error) = validation {
        return refuse(
            stream,
            max_frame,
            &req_id,
            "invalid_request",
            &error.to_string(),
        );
    }
    let Some(model) = state.loaded.as_ref().filter(|m| m.model_ref == model_ref) else {
        return refuse(
            stream,
            max_frame,
            &req_id,
            "model_not_loaded",
            "unknown ASR model reference",
        );
    };
    let LoadedEngine::Asr(asr) = &model.engine else {
        return refuse(
            stream,
            max_frame,
            &req_id,
            "operation_mismatch",
            "ASR_TRANSCRIBE requires a Qwen3-ASR model",
        );
    };
    if valid_mel_frames > asr.max_mel_frames {
        return refuse(
            stream,
            max_frame,
            &req_id,
            "duration_limit",
            "audio exceeds the ASR LOAD duration limit",
        );
    }
    let Some(end) = span.start.checked_add(span.len) else {
        return refuse(
            stream,
            max_frame,
            &req_id,
            "invalid_request",
            "ASR audio span overflows",
        );
    };
    let mel = decode_f32_frame(&raw)?;
    drop(raw);
    let input = AsrRequest {
        mel: &mel,
        mel_frames,
        valid_mel_frames,
        prompt_ids: &prompt_ids,
        span: span.start..end,
        max_new_tokens,
        observe,
        forced_ids: forced_ids.as_deref(),
    };
    run(stream, max_frame, &req_id, input, |request, progress| {
        asr.engine.transcribe_with_progress(request, progress)
    })
}
