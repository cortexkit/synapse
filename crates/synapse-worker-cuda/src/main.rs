#![forbid(unsafe_code)]

#[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
mod asr;
#[cfg(any(feature = "cuda", test))]
mod failure;
mod transcribe;
#[cfg(feature = "cuda")]
use transcribe::load_transcribe;
use transcribe::serve_transcribe;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
#[cfg(unix)]
use synapse_core::worker_framing_sync::read_json_frame;
use synapse_core::worker_framing_sync::{read_request, write_frame, write_json_frame};
#[cfg(unix)]
use synapse_core::WorkerHelloAck;
use synapse_core::{
    decode_i32_frame, encode_f32_frame, owned_cuda_engine_identity, WorkerHello, WorkerRequest,
    WorkerResponse, DEFAULT_MAX_FRAME_BYTES, WORKER_PROTOCOL_VERSION,
};
#[cfg(feature = "cuda")]
use synapse_core::{EmbedEngine, RuntimeConfig, TokenBatch, ValidatedArtifact};
#[cfg(feature = "cuda")]
use synapse_engine_cuda::manifest::Profile;
use synapse_engine_cuda::manifest::{floor_envelope, manifest_digest};
#[cfg(feature = "cuda")]
use synapse_engine_cuda::{CudaFailure, ModelFamily, OwnedCudaEmbedEngine};

const KERNEL_REVISION: &str = "4d0ded67c30286fe2be37cc7413359ad745dd751";

#[derive(Parser, Debug)]
#[command(name = "ck-synapse-worker-cuda")]
struct Args {
    #[arg(long)]
    socket: Option<PathBuf>,
    #[cfg(windows)]
    #[arg(long)]
    pipe: Option<String>,
    #[arg(long)]
    nonce: String,
}

#[derive(Default)]
struct WorkerState {
    loaded: Option<LoadedModel>,
}

struct LoadEnvironment {
    probe: fn() -> Result<synapse_engine_cuda::HardwareFloorProbe>,
    max_frame: u32,
}

struct LoadedModel {
    model_ref: String,
    #[cfg(feature = "cuda")]
    engine: LoadedEngine,
}

#[cfg(feature = "cuda")]
enum LoadedEngine {
    Tokens {
        dims: usize,
        operation: String,
        engine: OwnedCudaEmbedEngine,
        engine_model: synapse_core::LoadedModel,
    },
    Transcribe {
        engine: synapse_engine_cuda::transcribe::OwnedCudaTranscribeEngine,
        engine_model: synapse_core::LoadedModel,
    },
    #[cfg(not(target_os = "macos"))]
    Asr(asr::LoadedAsr),
}

fn version_probe() -> bool {
    if std::env::args().skip(1).any(|arg| arg == "--version") {
        println!(
            "{} {} features={} manifest_digest={}",
            env!("CARGO_BIN_NAME"),
            env!("CARGO_PKG_VERSION"),
            if cfg!(feature = "cuda") {
                "cuda"
            } else {
                "none"
            },
            manifest_digest()
        );
        true
    } else {
        false
    }
}

/// Load NVIDIA's libraries as serving does and say whether that worked. Unlike
/// `--probe-floor` this needs no driver and no GPU, so a release build can check
/// its package on a computer without either.
fn probe_libraries() -> Result<()> {
    if let Err(error) = synapse_engine_cuda::load_math_libraries() {
        println!(
            "{}",
            serde_json::json!({"status": "refused", "code": error.to_string()})
        );
        std::process::exit(2);
    }
    println!("{}", serde_json::json!({"status": "ok"}));
    Ok(())
}

fn probe_floor() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let model = args
        .windows(2)
        .find(|pair| pair[0] == "--model")
        .map(|pair| pair[1].as_str());
    let observed = synapse_engine_cuda::probe_hardware_floor();
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    let mut envelope = if model == Some(asr::MODEL) {
        asr::floor_envelope(observed)
    } else {
        floor_envelope(observed, model)
    };
    #[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
    let mut envelope = floor_envelope(observed, model);
    if envelope["status"] == "ok" {
        // The module repeats a model's self-check when either of these changes.
        if let Some(driver) = synapse_engine_cuda::driver_identity() {
            envelope["observed"]["device_name"] = driver.device_name.into();
            envelope["observed"]["driver_version"] = driver.driver_version.into();
        }
    }
    println!("{}", envelope);
    if envelope["status"] != "ok" {
        std::process::exit(2);
    }
    Ok(())
}

/// Build the identity announced in the worker HELLO handshake.
pub fn engine_identity() -> synapse_core::EngineIdentity {
    owned_cuda_engine_identity("worker", "f16", KERNEL_REVISION)
}

fn main() -> Result<()> {
    synapse_core::thread_guard::protect_current_thread_or_abort();
    if version_probe() {
        return Ok(());
    }
    // The package carries its own CUDA libraries. Never pick up another CUDA
    // version from the user's PATH.
    #[cfg(all(feature = "cuda", windows))]
    synapse_engine_cuda::load_only_beside_program();
    if std::env::args().skip(1).any(|arg| arg == "--probe-floor") {
        return probe_floor();
    }
    if std::env::args()
        .skip(1)
        .any(|arg| arg == "--probe-libraries")
    {
        return probe_libraries();
    }
    let args = Args::parse();
    let hello = worker_hello(args.nonce.clone());
    #[cfg(unix)]
    {
        let socket = args
            .socket
            .as_ref()
            .context("owned-CUDA worker requires --socket on Unix")?;
        let mut stream = std::os::unix::net::UnixStream::connect(socket)
            .with_context(|| format!("connect worker socket {}", socket.display()))?;
        write_json_frame(&mut stream, &hello, DEFAULT_MAX_FRAME_BYTES)?;
        let ack: WorkerHelloAck = read_json_frame(&mut stream, DEFAULT_MAX_FRAME_BYTES)?;
        validate_ack(&ack)?;
        worker_request_loop(&mut stream, ack.max_frame)
    }
    #[cfg(windows)]
    {
        let pipe = args
            .pipe
            .as_deref()
            .context("owned-CUDA worker requires --pipe on Windows")?;
        let (mut stream, max_frame) =
            synapse_core::worker_transport::windows_client::connect_and_handshake(
                pipe,
                &hello,
                DEFAULT_MAX_FRAME_BYTES,
            )?;
        worker_request_loop(&mut stream, max_frame)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (args, hello);
        anyhow::bail!("owned-CUDA worker transport is unsupported on this target");
    }
}

#[cfg(unix)]
fn validate_ack(ack: &WorkerHelloAck) -> Result<()> {
    if ack.v != WORKER_PROTOCOL_VERSION {
        anyhow::bail!("module replied with unsupported protocol v{}", ack.v);
    }
    if !ack.accept {
        anyhow::bail!("module rejected owned-CUDA worker handshake");
    }
    Ok(())
}

fn worker_request_loop<S: Read + Write>(stream: &mut S, max_frame: u32) -> Result<()> {
    worker_request_loop_with_probe(stream, max_frame, synapse_engine_cuda::probe_hardware_floor)
}
fn worker_request_loop_with_probe<S: Read + Write>(
    stream: &mut S,
    max_frame: u32,
    probe: fn() -> Result<synapse_engine_cuda::HardwareFloorProbe>,
) -> Result<()> {
    let mut state = WorkerState::default();
    while let Some((request, raw)) =
        read_request(stream, max_frame).context("read owned-CUDA request")?
    {
        let (response, vectors) = match request {
            WorkerRequest::Load {
                req_id,
                artifact_path,
                artifact_digest,
                format,
                runtime_config,
            } => (
                handle_load_with_probe(
                    &mut state,
                    req_id,
                    artifact_path,
                    artifact_digest,
                    format,
                    runtime_config,
                    LoadEnvironment { probe, max_frame },
                )?,
                None,
            ),
            WorkerRequest::EmbedBatch {
                req_id,
                model_ref,
                items,
                ..
            } => {
                let ids = decode_i32_frame(&raw)
                    .map_err(|error| error.to_string())
                    .and_then(|ids| {
                        ids.into_iter()
                            .map(|id| {
                                u32::try_from(id).map_err(|_| format!("token id {id} is negative"))
                            })
                            .collect::<Result<Vec<_>, _>>()
                    });
                match ids {
                    Ok(ids) => {
                        let progress_id = req_id.clone();
                        let mut writer = synapse_core::worker_framing_sync::ProgressWriter::new(
                            stream,
                            &progress_id,
                            max_frame,
                        );
                        let result = handle_sequences(
                            &state,
                            req_id,
                            &model_ref,
                            &items,
                            &ids,
                            false,
                            &mut || {
                                writer
                                    .completed(synapse_core::WorkerProgressPhase::Inference)
                                    .map_err(|error| error.to_string())
                            },
                        );
                        if writer.failed() {
                            anyhow::bail!("progress stream write failed");
                        }
                        result?
                    }
                    Err(message) => (
                        error_response(Some(req_id), "invalid_request", &message),
                        None,
                    ),
                }
            }
            request @ WorkerRequest::Transcribe { .. } => {
                serve_transcribe(stream, max_frame, &state, request, raw)?;
                continue;
            }
            #[cfg(all(feature = "cuda", not(target_os = "macos")))]
            request @ WorkerRequest::AsrTranscribe { .. } => {
                asr::serve(stream, max_frame, &state, request, raw)?;
                continue;
            }
            WorkerRequest::Generate { req_id, .. } => (
                error_response(
                    Some(req_id),
                    "backend_missing",
                    "owned-CUDA worker v1 does not expose generation",
                ),
                None,
            ),
            WorkerRequest::Unload { req_id, model_ref } => {
                if state
                    .loaded
                    .as_ref()
                    .is_some_and(|model| model.model_ref == model_ref)
                {
                    #[cfg(feature = "cuda")]
                    if let Some(mut model) = state.loaded.take() {
                        match &mut model.engine {
                            LoadedEngine::Tokens {
                                engine,
                                engine_model,
                                ..
                            } => engine.unload(engine_model),
                            LoadedEngine::Transcribe {
                                engine,
                                engine_model,
                            } => synapse_core::TranscribeEngine::unload(engine, engine_model),
                            #[cfg(not(target_os = "macos"))]
                            LoadedEngine::Asr(_) => (), // Dropping the native handle unloads it.
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        state.loaded = None;
                    }
                    (WorkerResponse::Unloaded { req_id }, None)
                } else {
                    (
                        error_response(Some(req_id), "model_not_loaded", "unknown model reference"),
                        None,
                    )
                }
            }
            WorkerRequest::Ping { req_id } => (
                WorkerResponse::Pong {
                    req_id,
                    rss_mb: 0,
                    models_loaded: usize::from(state.loaded.is_some()),
                    placement_share: None,
                    // This lane accepts any sequence up to the model's
                    // configured maximum, so it advertises no bucket ladder.
                    buckets: None,
                    ane_resident_shapes: None,
                },
                None,
            ),
            WorkerRequest::Shutdown {} => break,
            WorkerRequest::RerankSequences {
                req_id,
                model_ref,
                sequences,
            } => match decode_i32_frame(&raw) {
                Ok(ids) => match ids
                    .into_iter()
                    .map(|id| u32::try_from(id).map_err(|_| "negative token id"))
                    .collect::<Result<Vec<_>, _>>()
                {
                    Ok(ids) => {
                        let items: Vec<_> = sequences
                            .iter()
                            .enumerate()
                            .map(|(i, s)| synapse_core::WorkerTokenItem {
                                id: i.to_string(),
                                n_tokens: s.n_tokens,
                            })
                            .collect();
                        let progress_id = req_id.clone();
                        let mut writer = synapse_core::worker_framing_sync::ProgressWriter::new(
                            stream,
                            &progress_id,
                            max_frame,
                        );
                        let result = handle_sequences(
                            &state,
                            req_id,
                            &model_ref,
                            &items,
                            &ids,
                            true,
                            &mut || {
                                writer
                                    .completed(synapse_core::WorkerProgressPhase::Inference)
                                    .map_err(|error| error.to_string())
                            },
                        );
                        if writer.failed() {
                            anyhow::bail!("progress stream write failed");
                        }
                        result?
                    }
                    Err(error) => (error_response(Some(req_id), "invalid_request", error), None),
                },
                Err(error) => (
                    error_response(Some(req_id), "invalid_request", &error.to_string()),
                    None,
                ),
            },
            unsupported => (WorkerResponse::unsupported_request(&unsupported), None),
        };
        write_json_frame(stream, &response, max_frame)?;
        if let Some(vectors) = vectors {
            write_frame(stream, &encode_f32_frame(&vectors), max_frame)?;
        }
    }
    Ok(())
}

fn handle_load_with_probe(
    state: &mut WorkerState,
    req_id: String,
    artifact_path: String,
    artifact_digest: String,
    format: String,
    runtime_config: BTreeMap<String, String>,
    environment: LoadEnvironment,
) -> Result<WorkerResponse> {
    let LoadEnvironment { probe, max_frame } = environment;
    if format == synapse_core::QWEN3_ASR_FORMAT {
        #[cfg(all(feature = "cuda", not(target_os = "macos")))]
        return asr::load(
            state,
            req_id,
            &artifact_path,
            &artifact_digest,
            &runtime_config,
            LoadEnvironment { probe, max_frame },
        );
        #[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
        return Ok(error_response(
            Some(req_id),
            synapse_core::ERR_MODEL_UNSUPPORTED,
            "Qwen3-ASR is not supported by this worker",
        ));
    }
    if artifact_path.trim().is_empty() || format.trim().is_empty() {
        return Ok(error_response(
            Some(req_id),
            "artifact_invalid",
            "model artifact path and format are required",
        ));
    }
    if artifact_digest.trim().is_empty() {
        return Ok(error_response(
            Some(req_id),
            "artifact_invalid",
            "model artifact digest is required",
        ));
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            state,
            artifact_path,
            artifact_digest,
            format,
            runtime_config,
            probe,
            max_frame,
        );
        Ok(error_response(
            Some(req_id),
            "backend_missing",
            "owned-CUDA worker was built without the cuda feature",
        ))
    }

    #[cfg(feature = "cuda")]
    {
        let profile = match Profile::select(
            runtime_config
                .get("profile")
                .map(String::as_str)
                .unwrap_or(""),
            Some(
                runtime_config
                    .get("operation")
                    .map(String::as_str)
                    .unwrap_or(""),
            ),
        ) {
            Ok(p) => p,
            Err(e) => return Ok(error_response(Some(req_id), &e.to_string(), &e.to_string())),
        };
        let envelope = synapse_engine_cuda::manifest::floor_envelope_for_profile(probe(), &profile);
        if envelope["status"] != "ok" {
            return Ok(error_response(
                Some(req_id),
                envelope["code"].as_str().unwrap(),
                "CUDA floor refused load",
            ));
        }
        if profile.operation() == "transcribe" {
            return load_transcribe(
                state,
                req_id,
                artifact_path,
                artifact_digest,
                format,
                runtime_config,
                max_frame,
            );
        }
        let family = match profile.model["architecture"]["family"].as_str() {
            Some("modernbert") => ModelFamily::GteModernBert,
            Some("qwen3") => ModelFamily::Qwen3,
            _ => {
                return Ok(error_response(
                    Some(req_id),
                    "model_unsupported",
                    "unsupported manifest family",
                ))
            }
        };
        let mut engine = OwnedCudaEmbedEngine::serving(family);
        let mut runtime = RuntimeConfig {
            values: runtime_config,
        };
        runtime
            .values
            .insert("model_path".into(), artifact_path.clone());
        runtime
            .values
            .insert("artifact_path".into(), artifact_path.clone());
        let started = Instant::now();
        let engine_model = match engine.load(
            &ValidatedArtifact {
                digest: artifact_digest,
                format,
            },
            &runtime,
        ) {
            Ok(model) => model,
            Err(error) => {
                if let Some(failure) = CudaFailure::from_engine_error(&error) {
                    return failure::load_reply(req_id, &failure);
                }
                let code = match error.message.as_str() {
                    "model_unsupported"
                    | "operation_mismatch"
                    | "package_digest_mismatch"
                    | "head_tensor_missing" => error.message.as_str(),
                    // The driver or its libraries refused, not the package.
                    code if code.starts_with("cuda_") => code,
                    _ => "artifact_invalid",
                };
                return Ok(error_response(Some(req_id), code, &error.message));
            }
        };
        let Some(_) = engine.dimensions(&engine_model) else {
            return Ok(error_response(
                Some(req_id),
                "artifact_invalid",
                "owned-CUDA engine did not report embedding dimensions",
            ));
        };
        let dims = profile.model["output"]["dimension"].as_u64().unwrap() as usize;
        let model_ref = engine_model.model_id.clone();
        state.loaded = Some(LoadedModel {
            model_ref: model_ref.clone(),
            engine: LoadedEngine::Tokens {
                dims,
                operation: profile.operation().into(),
                engine,
                engine_model,
            },
        });
        Ok(WorkerResponse::loaded(
            req_id,
            model_ref,
            dims,
            started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
            None,
            None,
        ))
    }
}

#[cfg(any(feature = "cuda", test))]
fn forward_with_progress<T>(
    progress: &mut dyn FnMut() -> Result<(), String>,
    forward: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    // The RTX 5090 rental measured 8192-token warm RPCs at 0.19/0.23/0.31/0.33 s
    // and first shape use, including plan/graph setup, at 0.81-0.91 s. A GPU at our
    // supported compute-capability 7.5 floor is expected to be slower, but not the
    // >130x first-use or >360x cached-shape slowdown relative to those RTX 5090
    // timings needed to exhaust the host's 120-second inference idle window.
    // That margin is reasoning, not a measurement on a floor GPU.
    // The unchanged native ABI combines upload/setup/compute, so switch to inference
    // before calling it. Forward already waits for output; report its completion
    // afterward without adding GPU events, capture callbacks or synchronization.
    progress()?;
    let result = forward()?;
    progress()?;
    Ok(result)
}

fn handle_sequences(
    state: &WorkerState,
    req_id: String,
    model_ref: &str,
    items: &[synapse_core::WorkerTokenItem],
    ids: &[u32],
    rerank: bool,
    progress: &mut dyn FnMut() -> Result<(), String>,
) -> Result<(WorkerResponse, Option<Vec<f32>>)> {
    #[cfg(not(feature = "cuda"))]
    let _ = progress;
    let Some(model) = state.loaded.as_ref() else {
        return Ok((
            error_response(
                Some(req_id),
                "model_not_loaded",
                "no model specification is loaded",
            ),
            None,
        ));
    };
    if model.model_ref != model_ref {
        return Ok((
            error_response(Some(req_id), "model_not_loaded", "unknown model reference"),
            None,
        ));
    }
    let expected_ids = items.iter().map(|item| item.n_tokens).sum::<usize>();
    if expected_ids != ids.len() || items.iter().any(|item| item.n_tokens == 0) {
        return Ok((
            error_response(
                Some(req_id),
                "invalid_request",
                "token-id frame does not match non-empty item lengths",
            ),
            None,
        ));
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model, ids, rerank);
        Ok((
            error_response(
                Some(req_id),
                "backend_missing",
                "owned-CUDA worker was built without the cuda feature",
            ),
            None,
        ))
    }

    #[cfg(feature = "cuda")]
    {
        let LoadedEngine::Tokens {
            dims,
            operation,
            engine,
            engine_model,
        } = &model.engine
        else {
            return Ok((
                error_response(
                    Some(req_id),
                    "operation_mismatch",
                    "transcribe model cannot serve token requests",
                ),
                None,
            ));
        };
        if (operation == "rerank") != rerank {
            return Ok((
                error_response(
                    Some(req_id),
                    "operation_mismatch",
                    "request does not match manifest operation",
                ),
                None,
            ));
        }
        if items
            .iter()
            .any(|item| item.n_tokens > synapse_engine_cuda::manifest::max_context_tokens())
        {
            return Ok((
                error_response(
                    Some(req_id),
                    "sequence_too_long",
                    "input exceeds 8192 tokens",
                ),
                None,
            ));
        }
        let mut offset = 0;
        let batch = TokenBatch {
            items: items
                .iter()
                .map(|item| {
                    let end = offset + item.n_tokens;
                    let tokens = ids[offset..end].to_vec();
                    offset = end;
                    tokens
                })
                .collect(),
        };
        let mut failure = None;
        Ok(
            match forward_with_progress(progress, || {
                engine.embed_batch(engine_model, batch).map_err(|error| {
                    failure = CudaFailure::from_engine_error(&error);
                    error.message
                })
            }) {
                Ok(vectors)
                    if vectors.len() == items.len()
                        && vectors.iter().all(|vector| vector.len() == *dims) =>
                {
                    let values = vectors.into_iter().flatten().collect();
                    (
                        if rerank {
                            WorkerResponse::Scores { req_id }
                        } else {
                            WorkerResponse::Vectors {
                                req_id,
                                dims: *dims,
                                n: items.len(),
                            }
                        },
                        Some(values),
                    )
                }
                Ok(_) => (
                    error_response(
                        Some(req_id),
                        "engine_crashed",
                        "owned-CUDA engine returned an unexpected vector shape",
                    ),
                    None,
                ),
                Err(error) => (
                    match failure {
                        Some(failure) => failure::inference_reply(req_id, &failure)?,
                        None => error_response(Some(req_id), "engine_crashed", &error),
                    },
                    None,
                ),
            },
        )
    }
}

fn error_response(req_id: Option<String>, code: &str, msg: &str) -> WorkerResponse {
    WorkerResponse::error(req_id, code, msg)
}

#[cfg(test)]
mod progress_tests {
    use super::forward_with_progress;
    use std::cell::RefCell;

    #[test]
    fn transition_precedes_forward_and_completion_follows() {
        let events = RefCell::new(Vec::new());
        let result = forward_with_progress(
            &mut || {
                events.borrow_mut().push("progress");
                Ok(())
            },
            || {
                assert_eq!(*events.borrow(), ["progress"]);
                events.borrow_mut().push("forward");
                Ok(vec![7.0])
            },
        )
        .unwrap();
        assert_eq!(result, vec![7.0]);
        assert_eq!(*events.borrow(), ["progress", "forward", "progress"]);
    }

    #[test]
    fn failed_forward_reports_transition_without_completion() {
        let mut progress = 0;
        let result = forward_with_progress::<()>(
            &mut || {
                progress += 1;
                Ok(())
            },
            || Err("forward failed".into()),
        );
        assert_eq!(result.unwrap_err(), "forward failed");
        assert_eq!(progress, 1);
    }

    #[test]
    fn failed_transition_does_not_launch_forward() {
        let mut launched = false;
        let result = forward_with_progress(&mut || Err("stream closed".into()), || {
            launched = true;
            Ok(())
        });
        assert_eq!(result.unwrap_err(), "stream closed");
        assert!(!launched);
    }

    #[test]
    fn failed_completion_write_rejects_result() {
        let mut progress = 0;
        let result = forward_with_progress(
            &mut || {
                progress += 1;
                if progress == 2 {
                    Err("stream closed".into())
                } else {
                    Ok(())
                }
            },
            || Ok(vec![7.0]),
        );
        assert_eq!(result.unwrap_err(), "stream closed");
        assert_eq!(progress, 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_core::{worker_engine_names::CUDA_WORKER_ENGINE, OWNED_CUDA_PTX_VIRTUAL_ARCH};

    #[test]
    fn producer_identity_matches_catalog_engine_and_owned_cuda_ptx() {
        let identity = engine_identity();
        assert_eq!(identity.engine, CUDA_WORKER_ENGINE);
        assert_eq!(identity.build_flags["backend"], "cuda-ptx");
        assert_eq!(
            identity.build_flags["ptx_virtual_arch"],
            OWNED_CUDA_PTX_VIRTUAL_ARCH
        );
        assert_eq!(identity.build_flags["risk_class"], "abort_capable");
    }

    #[test]
    #[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
    fn asr_load_refuses_before_cuda_probe() {
        let mut state = WorkerState::default();
        let response = handle_load_with_probe(
            &mut state,
            "asr-load".into(),
            "/nonexistent/asr/load.json".into(),
            "sha256:test-manifest".into(),
            synapse_core::QWEN3_ASR_FORMAT.into(),
            BTreeMap::new(),
            LoadEnvironment {
                probe: || panic!("unsupported ASR LOAD must not probe CUDA"),
                max_frame: DEFAULT_MAX_FRAME_BYTES,
            },
        )
        .unwrap();
        assert!(
            matches!(response, WorkerResponse::Err { req_id: Some(req_id), code, .. }
            if req_id == "asr-load" && code == synapse_core::ERR_MODEL_UNSUPPORTED)
        );
        assert!(state.loaded.is_none());
    }

    #[test]
    #[cfg(not(feature = "cuda"))]
    fn missing_feature_refuses_load_without_creating_model_state() {
        let mut state = WorkerState::default();
        let response = handle_load_with_probe(
            &mut state,
            "load-1".to_string(),
            "/tmp/model".to_string(),
            "sha256:abc".to_string(),
            "safetensors".to_string(),
            BTreeMap::new(),
            LoadEnvironment {
                probe: synapse_engine_cuda::probe_hardware_floor,
                max_frame: DEFAULT_MAX_FRAME_BYTES,
            },
        )
        .unwrap();
        assert!(
            matches!(response, WorkerResponse::Err { ref code, .. } if code == "backend_missing")
        );
        assert!(state.loaded.is_none());
    }
}

fn worker_hello(nonce: String) -> WorkerHello {
    WorkerHello {
        v: WORKER_PROTOCOL_VERSION,
        nonce,
        engine: engine_identity(),
        pid: std::process::id(),
        max_frame: DEFAULT_MAX_FRAME_BYTES,
        manifest_digest: Some(manifest_digest()),
        kernel_revision: Some(KERNEL_REVISION.into()),
        packed: None,
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use std::io;
    struct Duplex {
        input: std::io::Cursor<Vec<u8>>,
        output: Vec<u8>,
    }
    impl Read for Duplex {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            self.input.read(bytes)
        }
    }
    impl Write for Duplex {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.output.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    fn missing_driver() -> Result<synapse_engine_cuda::HardwareFloorProbe> {
        anyhow::bail!("cuda_no_driver")
    }
    #[test]
    fn transcribe_unknown_model_drains_mel_before_next_ping() {
        let mut input = Vec::new();
        write_json_frame(
            &mut input,
            &WorkerRequest::Transcribe {
                req_id: "speech".into(),
                model_ref: "missing".into(),
                mel_frames: 1,
                valid_mel_frames: 1,
                observe: true,
            },
            DEFAULT_MAX_FRAME_BYTES,
        )
        .unwrap();
        write_frame(
            &mut input,
            &encode_f32_frame(&[0.; 128]),
            DEFAULT_MAX_FRAME_BYTES,
        )
        .unwrap();
        write_json_frame(
            &mut input,
            &WorkerRequest::Ping {
                req_id: "after-speech".into(),
            },
            DEFAULT_MAX_FRAME_BYTES,
        )
        .unwrap();
        write_json_frame(
            &mut input,
            &WorkerRequest::Shutdown {},
            DEFAULT_MAX_FRAME_BYTES,
        )
        .unwrap();
        let mut stream = Duplex {
            input: std::io::Cursor::new(input),
            output: Vec::new(),
        };
        worker_request_loop_with_probe(&mut stream, DEFAULT_MAX_FRAME_BYTES, missing_driver)
            .unwrap();
        let mut output = std::io::Cursor::new(stream.output);
        assert!(
            matches!(synapse_core::worker_framing_sync::read_json_frame::<_, WorkerResponse>(&mut output, DEFAULT_MAX_FRAME_BYTES).unwrap(),
            WorkerResponse::Err { req_id: Some(id), code, .. } if id == "speech" && code == "model_not_loaded")
        );
        assert!(
            matches!(synapse_core::worker_framing_sync::read_json_frame::<_, WorkerResponse>(&mut output, DEFAULT_MAX_FRAME_BYTES).unwrap(),
            WorkerResponse::Pong { req_id, .. } if req_id == "after-speech")
        );
        assert_eq!(output.position(), output.get_ref().len() as u64);
    }
    #[test]
    fn a_refused_generation_leaves_the_next_request_readable() {
        let mut input = Vec::new();
        for request in [
            WorkerRequest::Generate {
                req_id: "text".into(),
                model_ref: "missing".into(),
                max_tokens: 1,
                grammar: None,
            },
            WorkerRequest::Ping {
                req_id: "after-text".into(),
            },
            WorkerRequest::Shutdown {},
        ] {
            write_json_frame(&mut input, &request, DEFAULT_MAX_FRAME_BYTES).unwrap();
            if request.carries_raw_frame() {
                let ids = synapse_core::encode_i32_frame(&[1, 2, 3]);
                write_frame(&mut input, &ids, DEFAULT_MAX_FRAME_BYTES).unwrap();
            }
        }
        let mut stream = Duplex {
            input: std::io::Cursor::new(input),
            output: Vec::new(),
        };
        worker_request_loop_with_probe(&mut stream, DEFAULT_MAX_FRAME_BYTES, missing_driver)
            .unwrap();
        let mut output = std::io::Cursor::new(stream.output);
        let mut reply = || {
            synapse_core::worker_framing_sync::read_json_frame::<_, WorkerResponse>(
                &mut output,
                DEFAULT_MAX_FRAME_BYTES,
            )
            .unwrap()
        };
        assert!(matches!(reply(),
            WorkerResponse::Err { req_id: Some(id), code, .. } if id == "text" && code == "backend_missing"));
        assert!(matches!(reply(), WorkerResponse::Pong { req_id, .. } if req_id == "after-text"));
    }
    #[test]
    fn hello_and_ping_succeed_with_injected_missing_driver() {
        assert_eq!(
            floor_envelope(missing_driver(), None)["code"],
            "cuda_no_driver"
        );
        let hello = worker_hello("driverless".into());
        assert_eq!(hello.nonce, "driverless");
        assert!(hello.manifest_digest.is_some());
        let mut input = Vec::new();
        write_json_frame(
            &mut input,
            &WorkerRequest::Ping {
                req_id: "ping".into(),
            },
            DEFAULT_MAX_FRAME_BYTES,
        )
        .unwrap();
        write_json_frame(
            &mut input,
            &WorkerRequest::Shutdown {},
            DEFAULT_MAX_FRAME_BYTES,
        )
        .unwrap();
        let mut stream = Duplex {
            input: std::io::Cursor::new(input),
            output: Vec::new(),
        };
        worker_request_loop_with_probe(&mut stream, DEFAULT_MAX_FRAME_BYTES, missing_driver)
            .unwrap();
        let mut output = std::io::Cursor::new(stream.output);
        assert!(
            matches!(synapse_core::worker_framing_sync::read_json_frame::<_,WorkerResponse>(&mut output,DEFAULT_MAX_FRAME_BYTES).unwrap(),WorkerResponse::Pong{req_id,..} if req_id=="ping")
        );
    }
}

#[cfg(all(test, feature = "cuda"))]
mod load_floor_tests {
    use super::*;
    #[test]
    fn missing_driver_refuses_before_artifact_open() {
        fn no_driver() -> Result<synapse_engine_cuda::HardwareFloorProbe> {
            anyhow::bail!("cuda_no_driver")
        }
        let p = Profile::select("gte-modernbert-base.owned-cuda", Some("embed")).unwrap();
        let response = handle_load_with_probe(
            &mut WorkerState::default(),
            "sentinel".into(),
            "artifact-open-must-not-happen/model.safetensors".into(),
            p.package_digest,
            "safetensors-package".into(),
            BTreeMap::from([
                ("profile".into(), p.id),
                ("operation".into(), "embed".into()),
            ]),
            LoadEnvironment {
                probe: no_driver,
                max_frame: DEFAULT_MAX_FRAME_BYTES,
            },
        )
        .unwrap();
        assert!(matches!(response,WorkerResponse::Err{code,..} if code=="cuda_no_driver"));
    }
}
