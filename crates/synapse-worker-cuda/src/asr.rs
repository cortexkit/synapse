use std::io::Write;

use anyhow::{ensure, Result};
use synapse_core::worker_framing_sync::{write_frame, write_json_frame, ProgressWriter};
use synapse_core::{
    encode_asr_tokens_frame, encode_f32_frame, AsrTokenObservation, WorkerProgressPhase,
    WorkerResponse, ASR_ENCODER_WIDTH,
};
use synapse_engine_cuda::{
    qwen3_asr::{AsrError, AsrOutput, AsrRequest},
    CudaFailure,
};

use crate::error_response;

mod profile;
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
mod worker;
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub(super) use self::{profile::MODEL, worker::*};

#[cfg(all(test, target_os = "linux"))]
mod hardware;
#[cfg(test)]
mod tests;

fn run(
    stream: &mut impl Write,
    max_frame: u32,
    req_id: &str,
    request: AsrRequest<'_>,
    transcribe: impl FnOnce(AsrRequest<'_>, &mut dyn FnMut() -> Result<()>) -> Result<AsrOutput>,
) -> Result<()> {
    let observe = request.observe;
    let audio_tokens = request.span.len();
    let forced_count = request.forced_ids.map(|ids| ids.len() + 1);
    let cap = request.max_new_tokens;
    let result = {
        let mut writer = ProgressWriter::new(stream, req_id, max_frame);
        let result = transcribe(request, &mut || {
            writer.completed(WorkerProgressPhase::Inference)?;
            Ok(())
        });
        ensure!(!writer.failed(), "ASR progress stream write failed");
        result
    };
    let output = match result {
        Ok(output) => output,
        Err(error) => {
            if let Some(refusal) = error.downcast_ref::<synapse_core::SpeechMemoryRefusal>() {
                return Ok(write_json_frame(
                    stream,
                    &refusal.response(req_id.into()),
                    max_frame,
                )?);
            }
            if let Some(failure) = error.downcast_ref::<CudaFailure>() {
                let reply = crate::failure::inference_reply(req_id.into(), failure)?;
                return Ok(write_json_frame(stream, &reply, max_frame)?);
            }
            let message = error.to_string();
            return refuse(stream, max_frame, req_id, inference_error(&error), &message);
        }
    };
    let count = output.generated_ids.len();
    ensure!(
        (1..=cap).contains(&count) && forced_count.is_none_or(|expected| count == expected),
        "unexpected CUDA ASR token count"
    );
    ensure!(
        observe == output.observation.is_some(),
        "unexpected CUDA ASR observation"
    );
    let observations = output.observation.as_ref().map(|obs| {
        output
            .generated_ids
            .iter()
            .copied()
            .zip(obs.top_two_margins.iter().copied())
            .map(|(top1_id, margin)| AsrTokenObservation { top1_id, margin })
            .collect::<Vec<_>>()
    });
    let token_bytes = encode_asr_tokens_frame(&output.generated_ids, observations.as_deref())?;
    // The engine has finished all work and the progress writer is gone before
    // any observation goes on the wire. The host rejects later progress.
    if let Some(obs) = output.observation {
        ensure!(
            obs.encoder_output.len() == audio_tokens * ASR_ENCODER_WIDTH
                && obs.top_two_margins.len() == count,
            "unexpected CUDA ASR observation shape"
        );
        write_json_frame(
            stream,
            &WorkerResponse::AsrEncoderOutput {
                req_id: req_id.into(),
                audio_tokens,
            },
            max_frame,
        )?;
        write_frame(stream, &encode_f32_frame(&obs.encoder_output), max_frame)?;
    }
    write_json_frame(
        stream,
        &WorkerResponse::AsrTokens {
            req_id: req_id.into(),
            count,
            observe,
            peak_device_memory_bytes: output.peak_device_memory_bytes,
        },
        max_frame,
    )?;
    write_frame(stream, &token_bytes, max_frame)?;
    Ok(())
}

fn inference_error(error: &anyhow::Error) -> &'static str {
    match error.downcast_ref::<AsrError>() {
        Some(AsrError::DecodeLimitReached) => "decode_limit_reached",
        Some(AsrError::AudioTooLong) => "duration_limit",
        Some(AsrError::PackageDigestMismatch(_)) => "package_digest_mismatch",
        None => match error.to_string().as_str() {
            "invalid ASR mel shape"
            | "ASR mel values must be finite and fit in f16"
            | "invalid ASR prompt or audio span"
            | "invalid ASR decode cap"
            | "invalid ASR forced trace" => "invalid_request",
            _ => "engine_crashed",
        },
    }
}

fn refuse(
    stream: &mut impl Write,
    max_frame: u32,
    req_id: &str,
    code: &str,
    msg: &str,
) -> Result<()> {
    write_json_frame(
        stream,
        &error_response(Some(req_id.into()), code, msg),
        max_frame,
    )?;
    Ok(())
}
