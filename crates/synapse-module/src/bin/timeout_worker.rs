#![forbid(unsafe_code)]

use std::{
    io::{self, Read, Write},
    thread,
    time::Duration,
};

use anyhow::{bail, Context, Result};
#[cfg(unix)]
use synapse_core::worker_framing_sync::read_json_frame;
use synapse_core::worker_framing_sync::{read_frame, write_frame, write_json_frame};
#[cfg(unix)]
use synapse_core::WorkerHelloAck;
use synapse_core::{
    encode_f32_frame, EngineIdentity, WorkerHello, WorkerProgressPhase, WorkerRequest,
    WorkerResponse, DEFAULT_MAX_FRAME_BYTES, WORKER_PROTOCOL_VERSION,
};

fn argument(name: &str) -> Result<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == name {
            return args
                .next()
                .with_context(|| format!("{name} requires a value"));
        }
    }
    bail!("missing required argument {name}")
}

fn optional_milliseconds(name: &str) -> Result<u64> {
    match argument(name) {
        Ok(value) => value.parse().with_context(|| format!("invalid {name}")),
        Err(_) => Ok(0),
    }
}

fn optional_count(name: &str) -> Result<usize> {
    match argument(name) {
        Ok(value) => value.parse().with_context(|| format!("invalid {name}")),
        Err(_) => Ok(0),
    }
}

fn emit_stderr_fixture(lines: usize, final_delay_ms: u64) -> Result<()> {
    let mut stderr = io::stderr().lock();
    for index in 0..lines {
        writeln!(stderr, "fixture stderr line {index}")?;
    }
    stderr.flush()?;
    if final_delay_ms > 0 {
        thread::sleep(Duration::from_millis(final_delay_ms));
        writeln!(stderr, "fixture stderr after flood")?;
        stderr.flush()?;
    }
    Ok(())
}

/// The timeout worker is shared by tests for several catalog engines. Match
/// the host's expected identity (and, for manifest-bound lanes, its expected
/// manifest digest and kernel revision) so the mock exercises request behavior
/// instead of being rejected during the handshake.
fn worker_hello(nonce: String) -> WorkerHello {
    let engine = std::env::var("SYNAPSE_WORKER_EXPECTED_ENGINE")
        .unwrap_or_else(|_| "timeout-mock".to_string());
    WorkerHello {
        v: WORKER_PROTOCOL_VERSION,
        nonce,
        engine: EngineIdentity {
            engine,
            version: "test".to_string(),
            build_flags: Default::default(),
        },
        pid: std::process::id(),
        max_frame: DEFAULT_MAX_FRAME_BYTES,
        manifest_digest: std::env::var("SYNAPSE_WORKER_EXPECTED_MANIFEST_DIGEST").ok(),
        kernel_revision: std::env::var("SYNAPSE_WORKER_EXPECTED_KERNEL_REVISION").ok(),
        packed: None,
    }
}

fn run_worker<S: Read + Write>(
    stream: &mut S,
    max_frame: u32,
    load_sleep_ms: u64,
    embed_sleep_ms: u64,
) -> Result<()> {
    if let Some(path) = std::env::var_os("SYNAPSE_TIMEOUT_WORKER_START_LOG") {
        std::fs::write(path, std::env::current_exe()?.to_string_lossy().as_bytes())
            .context("record mock worker executable")?;
    }
    if let Ok(path) = argument("--pid-log") {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        writeln!(file, "{}", std::process::id())?;
    }
    let embed_dims = std::env::var("SYNAPSE_TIMEOUT_WORKER_EMBED_DIMS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let embed_n = std::env::var("SYNAPSE_TIMEOUT_WORKER_EMBED_N")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let abort_on_embed = std::env::var("SYNAPSE_TIMEOUT_WORKER_ABORT_ON_EMBED")
        .ok()
        .is_some_and(|value| value == "1");
    let buckets: Option<Vec<usize>> = if std::env::var("SYNAPSE_TIMEOUT_WORKER_NO_BUCKETS")
        .ok()
        .is_some_and(|value| value == "1")
    {
        None
    } else {
        std::env::var("SYNAPSE_TIMEOUT_WORKER_BUCKETS")
            .ok()
            .map(|val| {
                val.split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect()
            })
            .or_else(|| Some(vec![128, 256, 512]))
    };

    loop {
        let frame = match read_frame(stream, max_frame) {
            Ok(frame) => frame,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(error) => return Err(error).context("read mock worker request"),
        };
        let request: WorkerRequest = serde_json::from_slice(&frame).context("decode request")?;
        match request {
            WorkerRequest::Load { req_id, .. } => {
                if optional_count("--abort-on-load")? != 0 {
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(load_sleep_ms));
                write_json_frame(
                    stream,
                    &WorkerResponse::Loaded {
                        req_id,
                        model_ref: "mock-model-0".to_string(),
                        dims: embed_dims,
                        cold_load_ms: load_sleep_ms,
                        buckets: buckets.clone(),
                        ane_cached_shapes: None,
                        transcribe_revision: None,
                        asr_revision: None,
                        asr_residency: None,
                    },
                    max_frame,
                )?;
            }
            WorkerRequest::EmbedBatch { req_id, .. } => {
                let ids = read_frame(stream, max_frame).context("read embed ids")?;
                if abort_on_embed {
                    return Ok(());
                }
                let progress_ms = optional_milliseconds("--progress-ms")?;
                let hang = optional_count("--hang-on-embed")? != 0
                    || argument("--hang-file")
                        .ok()
                        .and_then(|path| std::fs::read_to_string(path).ok())
                        .is_some_and(|value| value == "hang");
                if progress_ms > 0 || hang {
                    let mut progress = synapse_core::worker_framing_sync::ProgressWriter::new(
                        stream, &req_id, max_frame,
                    );
                    progress.completed(WorkerProgressPhase::Inference)?;
                    if hang {
                        loop {
                            thread::park();
                        }
                    }
                    let mut remaining = embed_sleep_ms;
                    while remaining > 0 {
                        let step = remaining.min(progress_ms);
                        thread::sleep(Duration::from_millis(step));
                        remaining -= step;
                        progress.completed(WorkerProgressPhase::Inference)?;
                    }
                } else {
                    thread::sleep(Duration::from_millis(embed_sleep_ms));
                }
                write_json_frame(
                    stream,
                    &WorkerResponse::Vectors {
                        req_id,
                        dims: embed_dims,
                        n: embed_n,
                    },
                    max_frame,
                )?;
                let value = if optional_count("--echo-tokens")? != 0 {
                    synapse_core::decode_i32_frame(&ids)?.iter().sum::<i32>() as f32
                } else {
                    1.0
                };
                let values = vec![value; embed_dims.saturating_mul(embed_n)];
                write_frame(stream, &encode_f32_frame(&values), max_frame)?;
            }
            WorkerRequest::Generate {
                req_id, max_tokens, ..
            } => {
                let prompt = read_frame(stream, max_frame).context("read generate ids")?;
                let generated_token_ids = (max_tokens > 0).then_some(2).into_iter().collect();
                write_json_frame(
                    stream,
                    &WorkerResponse::Text {
                        req_id,
                        text: "fallback".to_string(),
                        n_prompt: prompt.len() / std::mem::size_of::<i32>(),
                        n_gen: usize::from(max_tokens > 0),
                        finish_reason: "stop".to_string(),
                        generated_token_ids,
                    },
                    max_frame,
                )?;
            }
            WorkerRequest::Shutdown {} => return Ok(()),
            WorkerRequest::Ping { req_id } => {
                write_json_frame(
                    stream,
                    &WorkerResponse::Pong {
                        req_id,
                        rss_mb: 0,
                        models_loaded: 1,
                        placement_share: None,
                        buckets: buckets.clone(),
                        ane_resident_shapes: None,
                    },
                    max_frame,
                )?;
            }
            WorkerRequest::Unload { req_id, .. } => {
                write_json_frame(stream, &WorkerResponse::Unloaded { req_id }, max_frame)?;
            }
            unsupported @ (WorkerRequest::RerankSequences { .. }
            | WorkerRequest::Transcribe { .. }
            | WorkerRequest::AsrTranscribe { .. }
            | WorkerRequest::ReadPage { .. }
            | WorkerRequest::PageLayout { .. }
            | WorkerRequest::EmbedPacked { .. }
            | WorkerRequest::AneAdmitPacked { .. }
            | WorkerRequest::AneEvictPacked { .. }
            | WorkerRequest::AneAdmitShape { .. }
            | WorkerRequest::AneEvictShape { .. }) => {
                if unsupported.carries_raw_frame() {
                    let _ = read_frame(stream, max_frame).context("read unsupported raw frame")?;
                }
                write_json_frame(
                    stream,
                    &WorkerResponse::unsupported_request(&unsupported),
                    max_frame,
                )?;
            }
            other => {
                let req_id = match other {
                    WorkerRequest::Rerank { req_id, .. } => Some(req_id),
                    WorkerRequest::Load { .. }
                    | WorkerRequest::EmbedBatch { .. }
                    | WorkerRequest::Unload { .. }
                    | WorkerRequest::Ping { .. }
                    | WorkerRequest::Generate { .. }
                    | WorkerRequest::Transcribe { .. }
                    | WorkerRequest::AsrTranscribe { .. }
                    | WorkerRequest::ReadPage { .. }
                    | WorkerRequest::PageLayout { .. }
                    | WorkerRequest::RerankSequences { .. }
                    | WorkerRequest::EmbedPacked { .. }
                    | WorkerRequest::AneAdmitPacked { .. }
                    | WorkerRequest::AneEvictPacked { .. }
                    | WorkerRequest::AneAdmitShape { .. }
                    | WorkerRequest::AneEvictShape { .. }
                    | WorkerRequest::Shutdown {} => None,
                };
                write_json_frame(
                    stream,
                    &WorkerResponse::Err {
                        req_id,
                        code: "unsupported".to_string(),
                        msg: "timeout mock only supports LOAD, EMBED_BATCH, and GENERATE"
                            .to_string(),
                        memory_admission: None,
                    },
                    max_frame,
                )?;
            }
        }
    }
}

#[cfg(unix)]
fn main() -> Result<()> {
    use std::{os::unix::net::UnixStream, path::PathBuf};

    let socket = PathBuf::from(argument("--socket")?);
    let hello = worker_hello(argument("--nonce")?);
    let load_sleep_ms = optional_milliseconds("--load-sleep-ms")?;
    let embed_sleep_ms = optional_milliseconds("--embed-sleep-ms")?;
    let stderr_lines = optional_count("--stderr-lines")?;
    let stderr_final_delay_ms = optional_milliseconds("--stderr-final-delay-ms")?;
    let mut stream = UnixStream::connect(&socket)
        .with_context(|| format!("connect mock worker socket {}", socket.display()))?;
    write_json_frame(&mut stream, &hello, DEFAULT_MAX_FRAME_BYTES)?;
    let ack: WorkerHelloAck = read_json_frame(&mut stream, DEFAULT_MAX_FRAME_BYTES)?;
    if !ack.accept {
        bail!("mock worker handshake rejected");
    }
    let max_frame = ack.max_frame.min(DEFAULT_MAX_FRAME_BYTES);
    emit_stderr_fixture(stderr_lines, stderr_final_delay_ms)?;
    run_worker(&mut stream, max_frame, load_sleep_ms, embed_sleep_ms)
}

#[cfg(windows)]
fn main() -> Result<()> {
    let pipe = argument("--pipe")?;
    let hello = worker_hello(argument("--nonce")?);
    let load_sleep_ms = optional_milliseconds("--load-sleep-ms")?;
    let embed_sleep_ms = optional_milliseconds("--embed-sleep-ms")?;
    let stderr_lines = optional_count("--stderr-lines")?;
    let stderr_final_delay_ms = optional_milliseconds("--stderr-final-delay-ms")?;
    let (mut stream, max_frame) =
        synapse_core::worker_transport::windows_client::connect_and_handshake(
            &pipe,
            &hello,
            DEFAULT_MAX_FRAME_BYTES,
        )
        .with_context(|| format!("connect mock worker pipe {pipe}"))?;
    emit_stderr_fixture(stderr_lines, stderr_final_delay_ms)?;
    run_worker(&mut stream, max_frame, load_sleep_ms, embed_sleep_ms)
}

#[cfg(not(any(unix, windows)))]
fn main() {
    tracing::error!(
        target: "worker",
        "timeout mock worker requires a supported local transport"
    );
}
