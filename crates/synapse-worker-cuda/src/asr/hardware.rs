#![cfg(test)]

use std::fs;
use std::io;
use std::os::unix::{
    fs::symlink,
    net::{UnixListener, UnixStream},
};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use synapse_core::worker_framing_sync::{
    read_frame, read_json_frame, write_frame, write_json_frame,
};
use synapse_core::{
    decode_asr_tokens_frame, AsrAudioSpan, AsrTokenFrame, WorkerHello, WorkerHelloAck,
    WorkerRequest, WorkerResponse, DEFAULT_MAX_FRAME_BYTES as LIMIT, WORKER_PROTOCOL_VERSION,
};
use synapse_engine_cuda::qwen3_asr::STOP_IDS;
use synapse_speech::qwen::audio_tokens;

use super::{profile, tests::Scratch};

#[path = "hardware_memory.rs"]
mod memory;

const INFERENCE_IDLE: Duration = Duration::from_secs(120);
const SETUP_IDLE: Duration = Duration::from_secs(600);
const MEL_ROW_BYTES: usize = 128 * 4;

struct Worker(Child);

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn input(key: &str) -> PathBuf {
    std::env::var_os(key)
        .unwrap_or_else(|| panic!("run scripts/qwen3-asr-hardware.py to set {key}"))
        .into()
}

fn spawn(socket: &Path) -> Result<(Worker, UnixStream)> {
    let listener = UnixListener::bind(socket)?;
    listener.set_nonblocking(true)?;
    let mut worker = Worker(
        Command::new(input("SYNAPSE_CUDA_ASR_WORKER"))
            .arg("--socket")
            .arg(socket)
            .args(["--nonce", "cuda-asr-hardware"])
            .spawn()?,
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut stream = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                ensure!(
                    worker.0.try_wait()?.is_none() && Instant::now() < deadline,
                    "CUDA worker failed to connect"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error.into()),
        }
    };
    stream.set_read_timeout(Some(INFERENCE_IDLE))?;
    let hello: WorkerHello = read_json_frame(&mut stream, LIMIT)?;
    ensure!(
        hello.v == WORKER_PROTOCOL_VERSION
            && hello.nonce == "cuda-asr-hardware"
            && hello.pid == worker.0.id()
            && hello.max_frame >= LIMIT,
        "unexpected worker HELLO"
    );
    write_json_frame(
        &mut stream,
        &WorkerHelloAck {
            v: WORKER_PROTOCOL_VERSION,
            accept: true,
            max_frame: LIMIT,
        },
        LIMIT,
    )?;
    Ok((worker, stream))
}

fn load(stream: &mut UnixStream, path: &Path, digest: String) -> Result<String> {
    write_json_frame(
        stream,
        &WorkerRequest::Load {
            req_id: "load".into(),
            artifact_path: path.to_str().context("non-UTF8 manifest path")?.into(),
            artifact_digest: digest,
            format: synapse_core::QWEN3_ASR_FORMAT.into(),
            runtime_config: [
                ("profile", profile::PROFILE),
                ("operation", "transcribe"),
                ("asr_revision", profile::REVISION),
                ("max_duration_ms", "600000"),
            ]
            .map(|(key, value)| (key.into(), value.into()))
            .into(),
        },
        LIMIT,
    )?;
    stream.set_read_timeout(Some(SETUP_IDLE))?;
    match read_json_frame(stream, LIMIT)? {
        WorkerResponse::Loaded {
            req_id,
            model_ref,
            dims: 2048,
            asr_revision,
            ..
        } if req_id == "load" && asr_revision.as_deref() == Some(profile::REVISION) => {
            Ok(model_ref)
        }
        response => bail!("unexpected LOAD response: {response:?}"),
    }
}

#[derive(Deserialize)]
struct Teacher {
    fp32_trace_sha256: String,
    prompt_ids: Vec<u32>,
    span: AsrAudioSpan,
    generated_ids: Vec<u32>,
    cap: usize,
}

#[derive(Deserialize)]
struct Seal {
    cache_path: String,
    sha256: String,
    bytes: usize,
}

#[derive(Deserialize)]
struct Reference {
    mel_frames: usize,
    valid_mel_frames: usize,
    mel: Seal,
}

struct Fixture {
    teacher: Teacher,
    reference: Reference,
    mel: Vec<u8>,
}

impl Fixture {
    fn read(id: &str) -> Result<Self> {
        let file = format!("{id}.json");
        let teacher: Teacher =
            serde_json::from_slice(&fs::read(input("SYNAPSE_CUDA_ASR_TEACHERS").join(&file))?)?;
        let trace = fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench/parity/fixtures/qwen3-asr-1.7b/traces")
                .join(file),
        )?;
        ensure!(
            profile::hash(&trace) == format!("sha256:{}", teacher.fp32_trace_sha256),
            "{id}: wrong FP32 trace"
        );
        let reference: Reference = serde_json::from_slice(&trace)?;
        let mel = fs::read(input("SYNAPSE_CUDA_ASR_TENSORS").join(&reference.mel.cache_path))?;
        ensure!(
            mel.len() == reference.mel.bytes
                && profile::hash(&mel) == format!("sha256:{}", reference.mel.sha256),
            "{id}: wrong public mel tensor"
        );
        Ok(Self {
            teacher,
            reference,
            mel,
        })
    }

    fn extend_to_max_duration(&mut self) {
        // Keep the entire bias list, change only the audio span. Repeat the
        // start of the public clip to fill the final 30 seconds for peak measurement.
        const FRAMES: usize = 60_000;
        let extra = (FRAMES - self.reference.valid_mel_frames) * MEL_ROW_BYTES;
        self.mel
            .truncate(self.reference.valid_mel_frames * MEL_ROW_BYTES);
        self.mel.extend_from_within(..extra);
        self.reference.mel_frames = FRAMES;
        self.reference.valid_mel_frames = FRAMES;
        // The public corpus calibrated the serving cap to 64 plus 25 tokens per second.
        self.teacher.cap = 64 + 25 * (FRAMES / 100);
        let audio_tokens = audio_tokens(FRAMES as u64) as usize;
        let end = self.teacher.span.start + self.teacher.span.len;
        self.teacher.prompt_ids.splice(
            end..end,
            std::iter::repeat_n(151_676, audio_tokens - self.teacher.span.len),
        );
        self.teacher.span.len = audio_tokens;
    }

    fn request(&self, id: &str, model: &str, forced_ids: Option<Vec<u32>>) -> WorkerRequest {
        WorkerRequest::AsrTranscribe {
            req_id: id.into(),
            model_ref: model.into(),
            mel_frames: self.reference.mel_frames,
            valid_mel_frames: self.reference.valid_mel_frames,
            observe: forced_ids.is_some(),
            prompt_ids: self.teacher.prompt_ids.clone(),
            span: self.teacher.span,
            max_new_tokens: self.teacher.cap,
            forced_ids,
        }
    }

    fn forced_ids(&self) -> Vec<u32> {
        self.teacher.generated_ids[..self.teacher.generated_ids.len() - 1].to_vec()
    }
}

fn exchange(
    stream: &mut UnixStream,
    request: &WorkerRequest,
    mel: &[u8],
    stall: Option<(u32, u64)>,
) -> Result<(WorkerResponse, Option<AsrTokenFrame>, u64)> {
    let req_id = request.req_id().unwrap();
    write_json_frame(stream, request, LIMIT)?;
    write_frame(stream, mel, LIMIT)?;
    stream.set_read_timeout(Some(SETUP_IDLE))?;
    let WorkerRequest::AsrTranscribe { span, .. } = request else {
        unreachable!()
    };
    let mut ticks = 0;
    let mut observed = false;
    let mut last = Instant::now();
    let mut max_gap = Duration::ZERO;
    loop {
        let response: WorkerResponse = match read_json_frame(stream, LIMIT) {
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                bail!("no-progress hang: {req_id}, completed={ticks}")
            }
            other => other?,
        };
        max_gap = max_gap.max(last.elapsed());
        ensure!(
            response.req_id() == Some(req_id),
            "response request id differs from {req_id}"
        );
        match response {
            WorkerResponse::Progress {
                completed,
                phase: synapse_core::WorkerProgressPhase::Inference,
                ..
            } => {
                ensure!(
                    !observed && completed == ticks + 1,
                    "invalid progress for {req_id}"
                );
                ticks = completed;
                if let Some((pid, tick)) = stall.filter(|&(_, tick)| tick == ticks) {
                    // This is the child we just spawned. Stop it after a real
                    // prefill completion, not after a timer-based heartbeat.
                    ensure!(
                        Command::new("kill")
                            .args(["-STOP", &pid.to_string()])
                            .status()?
                            .success(),
                        "injecting prefill stall failed at tick {tick}"
                    );
                    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
                } else if stall.is_none_or(|(_, tick)| ticks < tick) {
                    stream.set_read_timeout(Some(INFERENCE_IDLE))?;
                }
                last = Instant::now();
            }
            WorkerResponse::AsrEncoderOutput { audio_tokens, .. } => {
                ensure!(
                    !observed && audio_tokens == span.len,
                    "wrong encoder output for {req_id}"
                );
                response.validate_raw_frame(&read_frame(stream, LIMIT)?)?;
                observed = true;
            }
            WorkerResponse::AsrTokens { count, observe, .. } => {
                request.validate_asr_tokens(count, observe)?;
                ensure!(
                    observed == observe,
                    "missing or unexpected observation for {req_id}"
                );
                let tokens = decode_asr_tokens_frame(&read_frame(stream, LIMIT)?, count, observe)?;
                println!(
                    "{req_id}: {count} tokens, {ticks} progress frames, max_frame_gap_ms={}",
                    max_gap.as_millis()
                );
                return Ok((response, Some(tokens), ticks));
            }
            WorkerResponse::Err { .. } => return Ok((response, None, ticks)),
            _ => bail!("unexpected ASR response: {response:?}"),
        }
    }
}

fn expected_ticks(fixture: &Fixture, output_tokens: usize) -> u64 {
    (fixture.reference.valid_mel_frames.div_ceil(800)
        + 24
        + fixture.teacher.prompt_ids.len().div_ceil(512)
        + output_tokens / 16) as u64
}

#[test]
#[ignore = "requires real NVIDIA hardware and sealed public Qwen3-ASR artifacts"]
fn asr_worker_hardware() -> Result<()> {
    let dir = Scratch::new();
    let package = profile::pinned_manifest();
    for role in [&package.q8_0, &package.tensor_index, &package.f16] {
        symlink(
            input("SYNAPSE_CUDA_ASR_WEIGHTS").join(&role.path),
            dir.0.join(&role.path),
        )?;
    }
    let path = dir.0.join("load.json");
    let package = serde_json::to_vec(&package)?;
    fs::write(&path, &package)?;
    // Keep the Unix socket pathname short even in deeply nested checkouts.
    let socket = Path::new("../../target/scratch")
        .join(dir.0.file_name().unwrap())
        .join("w.sock");
    let (worker, mut stream) = spawn(&socket)?;
    let model = load(&mut stream, &path, profile::hash(&package))?;
    let pid = worker.0.id();
    let resident = memory::sample(pid)?;
    println!(
        "post_load_host_rss_bytes={} post_load_device_bytes={}",
        resident.host, resident.device
    );

    let short = Fixture::read("frontend-short")?;
    let short_request = short.request("empty-forcing", &model, Some(vec![]));
    let (_, tokens, ticks) = exchange(&mut stream, &short_request, &short.mel, None)?;
    let tokens = tokens.context("empty forced trace was refused")?;
    ensure!(
        tokens.ids.len() == 1 && ticks == expected_ticks(&short, 1),
        "wrong empty forced trace"
    );

    // This fixture's first predicted id is not a stop. A cap of one forces
    // the real decoder down the no-stop-at-cap path, without changing its logits.
    ensure!(
        !STOP_IDS.contains(&tokens.ids[0]),
        "no-stop fixture predicted a stop at its first step"
    );
    let mut short_request = short.request("no-stop", &model, None);
    if let WorkerRequest::AsrTranscribe { max_new_tokens, .. } = &mut short_request {
        *max_new_tokens = 1;
    }
    let (response, tokens, _) = exchange(&mut stream, &short_request, &short.mel, None)?;
    ensure!(
        tokens.is_none()
            && matches!(response, WorkerResponse::Err { ref code, .. } if code == "decode_limit_reached"),
        "expected decode_limit_reached, got {response:?}"
    );

    let mut long = Fixture::read("long-form-570-list")?;
    let (_, tokens, ticks) = exchange(
        &mut stream,
        &long.request("570s-full-list", &model, None),
        &long.mel,
        None,
    )?;
    let tokens = tokens.context("570s full-list transcription did not complete")?;
    ensure!(
        tokens.ids.last().is_some_and(|id| STOP_IDS.contains(id))
            && ticks == expected_ticks(&long, tokens.ids.len()),
        "wrong 570s progress or stop token"
    );

    long.extend_to_max_duration();
    let request = long.request("600s-full-list", &model, Some(long.forced_ids()));
    let ((_, tokens, ticks), peak, samples) =
        memory::measure(pid, || exchange(&mut stream, &request, &long.mel, None))?;
    let tokens = tokens.context("600s forced trace was refused")?;
    let steps = tokens
        .observations
        .context("600s forced trace omitted per-step observations")?;
    ensure!(
        steps
            .iter()
            .zip(&tokens.ids)
            .all(|(step, id)| step.top1_id == *id && step.margin.is_finite() && step.margin >= 0.0),
        "invalid 600s forced observation"
    );
    ensure!(
        ticks == expected_ticks(&long, tokens.ids.len()),
        "wrong 600s progress count"
    );
    println!("max_duration_ms=600000 sampled_peak_host_rss_bytes={} sampled_peak_device_bytes={} samples={samples}", peak.host, peak.device);
    memory::check_limit("RESIDENT", resident.device)?;
    memory::check_limit("PEAK", peak.device)?;

    let prefill_tick = (short.reference.valid_mel_frames.div_ceil(800) + 24 + 1) as u64;
    let mut request = short.request("injected-prefill-stall", &model, None);
    if let WorkerRequest::AsrTranscribe {
        prompt_ids, span, ..
    } = &mut request
    {
        // Use the short clip with the long fixture's list so the stall lands
        // between two prefill chunks without repeating the long encoder pass.
        let context = &long.teacher.prompt_ids;
        let start = long.teacher.span.start;
        let end = start + long.teacher.span.len;
        *prompt_ids = context[..start]
            .iter()
            .copied()
            .chain(std::iter::repeat_n(151_676, span.len))
            .chain(context[end..].iter().copied())
            .collect();
        span.start = start;
        ensure!(
            prompt_ids.len() > 512,
            "stall fixture needs at least two prefill chunks"
        );
    }
    let error = exchange(&mut stream, &request, &short.mel, Some((pid, prefill_tick)))
        .expect_err("injected prefill stall was not flagged");
    let completed = error
        .to_string()
        .strip_prefix("no-progress hang: injected-prefill-stall, completed=")
        .and_then(|n| n.parse::<u64>().ok());
    ensure!(
        completed.is_some_and(|n| n >= prefill_tick),
        "wrong prefill stall result: {error:#}"
    );
    println!("{error}");
    Ok(())
}
