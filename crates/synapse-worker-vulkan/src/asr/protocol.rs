use std::{collections::BTreeMap, io::Write, path::Path, time::Instant};

use synapse_core::{
    checked_files::CheckedFiles,
    worker_framing_sync::{write_frame, write_json_frame, ProgressWriter},
    AsrTokenObservation, WorkerProgressPhase, WorkerRequest, WorkerResponse, ASR_ENCODER_WIDTH,
};
use synapse_parity::manifest::Operation;

use super::{Loaded, LoadedEngine, RequestError};
use crate::{
    asr::{
        artifacts::Artifacts,
        request::{load_envelope, Request},
    },
    runtime, ASR_REVISION,
};

pub(super) fn load(
    path: &Path,
    digest: &str,
    config: &BTreeMap<String, String>,
    max_frame: u32,
    _diagnostic: Option<&Path>,
) -> Result<Loaded, RequestError> {
    let start = Instant::now();
    let duration = load_envelope(config, ASR_REVISION, max_frame)?;
    let resident_bound = config
        .get(synapse_core::ASR_RESIDENT_BOUND_BYTES)
        .map(|bound| bound.parse::<u64>())
        .transpose()
        .map_err(|_| "asr_profile_invalid")?;
    if resident_bound == Some(0) {
        return Err("asr_profile_invalid".into());
    }
    let verified =
        Artifacts::verify(path, digest, &CheckedFiles::from_load(config)).map_err(|error| {
            eprintln!("qwen3-asr-vulkan artifact verification: {error:#}");
            RequestError::from(synapse_core::ERR_PACKAGE_DIGEST_MISMATCH)
        })?;
    let required = runtime::asr::requirements(duration);
    #[cfg(all(target_os = "macos", feature = "moltenvk-diagnostic"))]
    let prepared = match _diagnostic {
        Some(loader) => runtime::prepare_moltenvk_parity(loader, required),
        None => runtime::prepare(required),
    };
    #[cfg(not(all(target_os = "macos", feature = "moltenvk-diagnostic")))]
    let prepared = runtime::prepare(required);
    let engine = runtime::asr::Engine::load(
        prepared.map_err(RequestError::from_load)?,
        verified,
        duration,
        resident_bound,
    )
    .map_err(RequestError::from_load)?;
    Ok(Loaded {
        model_ref: super::digest(digest).into(),
        operation: Operation::Transcribe,
        dims: ASR_ENCODER_WIDTH,
        engine: LoadedEngine::Asr(Box::new(engine)),
        asr_cold_load_ms: start.elapsed().as_millis() as u64,
    })
}

pub(super) fn serve(
    stream: &mut impl Write,
    max_frame: u32,
    loaded: Option<&mut Loaded>,
    request: &WorkerRequest,
    raw: &[u8],
) -> anyhow::Result<()> {
    let WorkerRequest::AsrTranscribe {
        req_id,
        model_ref,
        observe,
        ..
    } = request
    else {
        unreachable!()
    };
    let mut writer = ProgressWriter::new(stream, req_id, max_frame);
    let result = (|| {
        let model = loaded
            .filter(|model| &model.model_ref == model_ref)
            .ok_or("model_not_loaded")?;
        let LoadedEngine::Asr(engine) = &mut model.engine else {
            return Err("operation_mismatch".into());
        };
        let plan = Request::parse(request, engine.max_duration_ms)?;
        let mel = synapse_core::decode_f32_frame(raw).map_err(|_| "invalid_mel_frames")?;
        plan.validate_mel(&mel)?;
        engine
            .transcribe(&plan, &mel, &mut || {
                writer
                    .completed(WorkerProgressPhase::Inference)
                    .map_err(Into::into)
            })
            .map_err(RequestError::from_inference)
    })();
    if writer.failed() {
        anyhow::bail!("progress stream write failed");
    }
    let output = match result {
        Ok(output) => output,
        Err(error) => {
            return Ok(write_json_frame(
                stream,
                &error.response(req_id)?,
                max_frame,
            )?)
        }
    };
    let ids: Vec<_> = output.positions.iter().map(|pos| pos.id).collect();
    let observations = observe.then(|| {
        output
            .positions
            .iter()
            .map(|pos| AsrTokenObservation {
                top1_id: pos.id,
                margin: pos.margin,
            })
            .collect::<Vec<_>>()
    });
    request.validate_asr_tokens(ids.len(), *observe)?;
    if let Some(encoder) = output.encoder {
        let header = WorkerResponse::AsrEncoderOutput {
            req_id: req_id.clone(),
            audio_tokens: encoder.len() / ASR_ENCODER_WIDTH,
        };
        write_json_frame(stream, &header, max_frame)?;
        write_frame(stream, &synapse_core::encode_f32_frame(&encoder), max_frame)?;
    }
    let header = WorkerResponse::AsrTokens {
        req_id: req_id.clone(),
        count: ids.len(),
        observe: *observe,
        peak_device_memory_bytes: observe.then_some(output.peak_device_memory_bytes),
    };
    write_json_frame(stream, &header, max_frame)?;
    write_frame(
        stream,
        &synapse_core::encode_asr_tokens_frame(&ids, observations.as_deref())?,
        max_frame,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn asr_load_replies_package_digest_mismatch_for_self_consistent_substitute() {
        let dir = tempfile::tempdir().unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        let bytes = b"not the pinned q8 blocks";
        std::fs::write(file.path(), bytes).unwrap();
        let mut manifest = crate::asr_load_manifest();
        manifest.q8_0.path = file.path().to_str().unwrap().to_string();
        manifest.q8_0.digest = format!("sha256:{:x}", Sha256::digest(bytes));
        let path = dir.path().join("load.json");
        let raw = serde_json::to_vec(&manifest).unwrap();
        std::fs::write(&path, &raw).unwrap();
        let error = load(
            &path,
            &format!("sha256:{:x}", Sha256::digest(raw)),
            &BTreeMap::from([
                ("asr_revision".into(), ASR_REVISION.into()),
                ("max_duration_ms".into(), "600000".into()),
            ]),
            synapse_core::DEFAULT_MAX_FRAME_BYTES,
            None,
        )
        .err()
        .unwrap();
        assert!(matches!(error.response("fixture").unwrap(),
            WorkerResponse::Err { code, .. } if code == synapse_core::ERR_PACKAGE_DIGEST_MISMATCH));
    }
}
