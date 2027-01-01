#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Write};
use std::num::NonZeroU32;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::Parser;
use llama_cpp_2::{
    context::{
        params::{LlamaAttentionType, LlamaContextParams, LlamaPoolingType},
        LlamaContext,
    },
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{params::LlamaModelParams, LlamaModel},
    mtmd::MtmdContext,
    sampling::LlamaSampler,
    token::LlamaToken,
    TokenToStringError,
};
use llama_cpp_sys_2::{
    llama_flash_attn_type, LLAMA_FLASH_ATTN_TYPE_AUTO, LLAMA_FLASH_ATTN_TYPE_DISABLED,
    LLAMA_FLASH_ATTN_TYPE_ENABLED,
};
#[cfg(unix)]
use synapse_core::WorkerHelloAck;
use synapse_core::{
    checked_files::CheckedFiles, decode_i32_frame, worker_engine_names::LLAMA_WORKER_ENGINE,
    EngineIdentity, WorkerHello, WorkerRequest, WorkerResponse, DEFAULT_MAX_FRAME_BYTES,
    PAGE_LAYOUT_FORMAT, WORKER_PROTOCOL_VERSION,
};

const ENGINE_VERSION: &str = synapse_core::worker_engine_names::LLAMA_WORKER_VERSION;
const BACKEND_UNAVAILABLE_REASON: &str = "backend_unavailable";
const DEFAULT_MAX_GENERATE_TOKENS: u32 = 512;

#[path = "page_image.rs"]
mod page_image;
#[path = "page_layout/mod.rs"]
mod page_layout;
#[path = "page_reader.rs"]
mod page_reader;
#[path = "page_repeat.rs"]
mod page_repeat;

#[derive(Parser)]
#[command(name = "ck-synapse-worker-llama")]
struct Args {
    #[arg(long)]
    socket: Option<PathBuf>,
    #[cfg(windows)]
    #[arg(long)]
    pipe: Option<String>,
    #[arg(long)]
    nonce: String,
    #[arg(long = "test-abort", hide = true)]
    test_abort: bool,
    #[arg(long, hide = true)]
    test_abort_on_request: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FlashAttentionSetting {
    Auto,
    Enabled,
    Disabled,
}

#[derive(Clone, Debug)]
struct WorkerRuntimeConfig {
    ctx_size: usize,
    batch_size: usize,
    ubatch_size: usize,
    gpu_layers: usize,
    threads: usize,
    flash_attention: FlashAttentionSetting,
    max_generate_tokens: u32,
}

struct LoadedRuntime {
    projector: Option<MtmdContext>,
    model: LlamaModel,
    backend: LlamaBackend,
    config: WorkerRuntimeConfig,
}

struct WorkerState {
    models: HashMap<String, LoadedRuntime>,
    layout: Option<(String, page_layout::Model)>,
    next_model: u64,
}

impl WorkerState {
    fn new() -> Self {
        Self {
            models: HashMap::new(),
            layout: None,
            next_model: 0,
        }
    }
}

impl FlashAttentionSetting {
    fn raw_policy(self) -> llama_flash_attn_type {
        match self {
            Self::Auto => LLAMA_FLASH_ATTN_TYPE_AUTO,
            Self::Enabled => LLAMA_FLASH_ATTN_TYPE_ENABLED,
            Self::Disabled => LLAMA_FLASH_ATTN_TYPE_DISABLED,
        }
    }
}

impl WorkerRuntimeConfig {
    fn from_map(values: &BTreeMap<String, String>) -> Result<Self> {
        Ok(Self {
            ctx_size: parse_usize(values, "ctx_size", 512)?,
            batch_size: parse_usize(values, "batch_size", 4096)?,
            ubatch_size: parse_usize(values, "ubatch_size", 1024)?,
            gpu_layers: parse_usize(values, "gpu_layers", default_gpu_layers())?,
            threads: parse_usize(values, "threads", default_threads())?,
            flash_attention: match values
                .get("flash_attention")
                .map(String::as_str)
                .unwrap_or("auto")
            {
                "auto" => FlashAttentionSetting::Auto,
                "enabled" => FlashAttentionSetting::Enabled,
                "disabled" => FlashAttentionSetting::Disabled,
                other => bail!("invalid flash_attention '{other}'"),
            },
            max_generate_tokens: parse_u32(
                values,
                "microllm_max_tokens",
                DEFAULT_MAX_GENERATE_TOKENS,
            )?,
        })
    }
}

pub fn main() -> Result<()> {
    let args = Args::parse();
    let hello = WorkerHello {
        v: WORKER_PROTOCOL_VERSION,
        nonce: args.nonce.clone(),
        engine: engine_identity(),
        pid: std::process::id(),
        max_frame: DEFAULT_MAX_FRAME_BYTES,
        // The llama worker is not bound to the model manifest.
        manifest_digest: None,
        kernel_revision: None,
        packed: None,
    };
    run_worker_loop(args, hello)?;
    Ok(())
}

#[cfg(unix)]
fn run_worker_loop(args: Args, hello: WorkerHello) -> Result<u32> {
    let socket = args
        .socket
        .as_ref()
        .context("worker requires --socket on unix")?;
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connect worker socket {}", socket.display()))?;
    synapse_core::worker_framing_sync::write_json_frame(
        &mut stream,
        &hello,
        DEFAULT_MAX_FRAME_BYTES,
    )?;
    let ack: WorkerHelloAck =
        synapse_core::worker_framing_sync::read_json_frame(&mut stream, DEFAULT_MAX_FRAME_BYTES)?;
    ensure!(
        ack.v == WORKER_PROTOCOL_VERSION,
        "module replied with protocol v{}",
        ack.v
    );
    ensure!(ack.accept, "module rejected worker handshake");
    let max_frame = ack.max_frame.min(DEFAULT_MAX_FRAME_BYTES);
    worker_request_loop(&mut stream, max_frame, &args)
}

#[cfg(windows)]
fn run_worker_loop(args: Args, hello: WorkerHello) -> Result<u32> {
    let pipe = args
        .pipe
        .as_deref()
        .context("worker requires --pipe on windows")?;
    let (mut stream, max_frame) =
        synapse_core::worker_transport::windows_client::connect_and_handshake(
            pipe,
            &hello,
            DEFAULT_MAX_FRAME_BYTES,
        )
        .with_context(|| format!("connect worker pipe {pipe}"))?;
    worker_request_loop(&mut stream, max_frame, &args)
}

fn worker_request_loop<S: Read + Write>(
    stream: &mut S,
    max_frame: u32,
    args: &Args,
) -> Result<u32> {
    let mut state = WorkerState::new();
    while let Some((request, raw)) =
        synapse_core::worker_framing_sync::read_request(stream, max_frame)
            .context("read request")?
    {
        let should_abort = args.test_abort_on_request
            || (args.test_abort && !matches!(request, WorkerRequest::Load { .. }));
        if should_abort {
            std::process::abort();
        }
        match request {
            WorkerRequest::Load {
                req_id,
                artifact_path,
                artifact_digest,
                format,
                runtime_config,
            } => {
                let response = match handle_load(
                    &mut state,
                    req_id.clone(),
                    &artifact_path,
                    &artifact_digest,
                    &format,
                    &runtime_config,
                ) {
                    Ok(response) => response,
                    Err(error) => WorkerResponse::Err {
                        req_id: Some(req_id),
                        code: classify_load_error(&error).to_string(),
                        msg: error.to_string(),
                        memory_admission: None,
                    },
                };
                synapse_core::worker_framing_sync::write_json_frame(stream, &response, max_frame)?;
            }
            WorkerRequest::Generate {
                req_id,
                model_ref,
                max_tokens,
                grammar,
            } => {
                let progress_id = req_id.clone();
                let mut writer = synapse_core::worker_framing_sync::ProgressWriter::new(
                    stream,
                    &progress_id,
                    max_frame,
                );
                let response = match handle_generate(
                    &mut state,
                    &req_id,
                    &model_ref,
                    max_tokens,
                    grammar.as_deref(),
                    &raw,
                    &mut || {
                        writer
                            .completed(synapse_core::WorkerProgressPhase::Inference)
                            .map_err(Into::into)
                    },
                ) {
                    Ok(response) => response,
                    Err(error) => WorkerResponse::Err {
                        req_id: Some(req_id),
                        code: "inference_failed".to_string(),
                        msg: error.to_string(),
                        memory_admission: None,
                    },
                };
                if writer.failed() {
                    bail!("progress stream write failed");
                }
                synapse_core::worker_framing_sync::write_json_frame(stream, &response, max_frame)?;
            }
            request @ WorkerRequest::ReadPage { .. } => {
                page_reader::respond(stream, max_frame, &state, request, &raw)?;
            }
            request @ WorkerRequest::PageLayout { .. } => {
                page_layout::respond(stream, max_frame, state.layout.as_ref(), request, &raw)?;
            }
            WorkerRequest::Unload { req_id, model_ref } => {
                state.models.remove(&model_ref);
                if state
                    .layout
                    .as_ref()
                    .is_some_and(|(reference, _)| *reference == model_ref)
                {
                    state.layout = None;
                }
                synapse_core::worker_framing_sync::write_json_frame(
                    stream,
                    &WorkerResponse::Unloaded { req_id },
                    max_frame,
                )?;
            }
            WorkerRequest::Ping { req_id } => {
                synapse_core::worker_framing_sync::write_json_frame(
                    stream,
                    &WorkerResponse::Pong {
                        req_id,
                        rss_mb: 0,
                        models_loaded: state.models.len() + usize::from(state.layout.is_some()),
                        placement_share: None,
                        // This lane accepts any sequence up to the model's
                        // configured maximum, so it advertises no bucket ladder.
                        buckets: None,
                        ane_resident_shapes: None,
                    },
                    max_frame,
                )?;
            }
            WorkerRequest::Shutdown {} => break,
            unsupported => {
                synapse_core::worker_framing_sync::write_json_frame(
                    stream,
                    &WorkerResponse::unsupported_request(&unsupported),
                    max_frame,
                )?;
            }
        }
    }
    Ok(max_frame)
}

fn compiled_backend() -> &'static str {
    if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(feature = "vulkan") {
        "vulkan"
    } else if cfg!(all(feature = "cpu", target_os = "macos")) {
        // On macOS, the CPU feature selects Metal so the Metal dependency
        // remains available in the default workspace build. On Linux and
        // Windows, the CPU feature selects the CPU backend.
        "metal"
    } else {
        "cpu"
    }
}

/// A LOAD refusal with its own error code for the module.
#[derive(Debug)]
#[cfg_attr(target_os = "macos", allow(dead_code))]
struct LoadRefusal {
    code: String,
    detail: String,
}

impl std::fmt::Display for LoadRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.detail)
    }
}

impl std::error::Error for LoadRefusal {}

#[cfg(all(feature = "vulkan", any(target_os = "linux", windows)))]
#[path = "vulkan_devices.rs"]
mod vulkan_devices;

/// Build the identity announced in the worker HELLO handshake.
pub fn engine_identity() -> EngineIdentity {
    let backend = compiled_backend().to_string();
    let mut build_flags = BTreeMap::new();
    build_flags.insert("risk_class".to_string(), "abort_capable".to_string());
    build_flags.insert("backend".to_string(), backend.clone());
    build_flags.insert("compiled_backend".to_string(), backend);
    EngineIdentity {
        engine: LLAMA_WORKER_ENGINE.to_string(),
        version: ENGINE_VERSION.to_string(),
        build_flags,
    }
}

fn handle_load(
    state: &mut WorkerState,
    req_id: String,
    artifact_path: &str,
    artifact_digest: &str,
    format: &str,
    runtime_config: &BTreeMap<String, String>,
) -> Result<WorkerResponse> {
    if format == PAGE_LAYOUT_FORMAT {
        ensure!(
            state.models.is_empty() && state.layout.is_none(),
            "page layout requires a dedicated worker"
        );
        let started = Instant::now();
        let path = Path::new(artifact_path);
        verify_digest(
            path,
            artifact_digest,
            &CheckedFiles::from_load(runtime_config),
        )?;
        let layout = page_layout::Model::load(path)?;
        let model_ref = format!("page-layout:{}", state.next_model);
        state.next_model += 1;
        state.layout = Some((model_ref.clone(), layout));
        return Ok(WorkerResponse::loaded(
            req_id,
            model_ref,
            0,
            started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
            None,
            None,
        ));
    }
    ensure!(
        state.layout.is_none(),
        "page layout requires a dedicated worker"
    );
    ensure!(
        format == "gguf",
        "llama worker does not load {format} artifacts"
    );
    validate_requested_backend(runtime_config)?;
    #[cfg(all(feature = "vulkan", any(target_os = "linux", windows)))]
    let vulkan_devices = vulkan_devices::gpu_selection()?;
    let started = Instant::now();
    let path = Path::new(artifact_path);
    let checked = CheckedFiles::from_load(runtime_config);
    verify_digest(path, artifact_digest, &checked)?;
    let projector_path = page_reader::verify_projector(runtime_config, &checked)?;
    let config = WorkerRuntimeConfig::from_map(runtime_config)?;
    ensure!(config.ctx_size > 0, "ctx_size must be > 0");
    ensure!(config.batch_size > 0, "batch_size must be > 0");
    ensure!(config.ubatch_size > 0, "ubatch_size must be > 0");
    ensure!(config.threads > 0, "threads must be > 0");

    let backend = LlamaBackend::init().context("llama backend init")?;
    let model_params = LlamaModelParams::default().with_n_gpu_layers(
        u32::try_from(config.gpu_layers).context("gpu_layers does not fit into u32")?,
    );
    #[cfg(all(feature = "vulkan", any(target_os = "linux", windows)))]
    let model_params = match vulkan_devices {
        Some(devices) => model_params.with_devices(&devices)?,
        None => model_params,
    };
    let model = LlamaModel::load_from_file(&backend, path, &model_params)
        .with_context(|| format!("load gguf model {}", path.display()))?;
    let projector = projector_path
        .map(|path| page_reader::load_projector(path, &model, &config))
        .transpose()?;
    if std::env::var_os("SYNAPSE_LLAMA_FULL_LOG").is_none() {
        synapse_llama_log::keep_warnings_only();
    }
    let dims = usize::try_from(model.n_embd()).context("model embedding dims do not fit usize")?;
    let model_ref = format!("llama:{}", state.next_model);
    state.next_model += 1;
    state.models.insert(
        model_ref.clone(),
        LoadedRuntime {
            projector,
            backend,
            model,
            config,
        },
    );
    Ok(WorkerResponse::loaded(
        req_id,
        model_ref,
        dims,
        started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
        None,
        None,
    ))
}

fn handle_generate(
    state: &mut WorkerState,
    req_id: &str,
    model_ref: &str,
    max_tokens: u32,
    grammar: Option<&str>,
    raw: &[u8],
    progress: &mut impl FnMut() -> Result<()>,
) -> Result<WorkerResponse> {
    let runtime = state
        .models
        .get(model_ref)
        .ok_or_else(|| anyhow!("unknown model_ref '{model_ref}'"))?;
    let ceiling = runtime.config.max_generate_tokens;
    ensure!(
        max_tokens <= ceiling,
        "max_tokens must be <= configured ceiling {ceiling}"
    );
    let grammar_rule = grammar.filter(|value| !value.trim().is_empty());
    let prompt_ids = decode_i32_frame(raw).map_err(|error| anyhow!(error.to_string()))?;
    ensure!(!prompt_ids.is_empty(), "GENERATE prompt has zero tokens");

    let n_prompt = prompt_ids.len();
    let total_capacity = n_prompt
        .checked_add(usize::try_from(max_tokens).context("max_tokens does not fit usize")?)
        .context("prompt + max_tokens overflowed")?
        .max(1);
    let mut context = new_context(runtime, total_capacity)?;
    let prompt_tokens = prompt_ids
        .iter()
        .copied()
        .map(LlamaToken::new)
        .collect::<Vec<_>>();
    let mut prompt_batch = LlamaBatch::new(n_prompt, 1);
    prompt_batch
        .add_sequence(&prompt_tokens, 0, false)
        .context("add prompt to llama batch")?;
    context
        .decode(&mut prompt_batch)
        .context("llama_decode prompt failed")?;
    progress()?;

    let mut sampler = build_generate_sampler(&runtime.model, grammar_rule)?;
    sampler.accept_many(&prompt_tokens);
    let mut position = i32::try_from(n_prompt).context("prompt length does not fit into i32")?;
    let (generated, finish_reason) = generate_tokens(max_tokens, |last| {
        if let Some(last) = last {
            let mut next_batch = LlamaBatch::new(1, 1);
            next_batch
                .add(last, position, &[0], true)
                .context("add generated token to llama batch")?;
            position = position
                .checked_add(1)
                .context("generation position overflowed")?;
            context
                .decode(&mut next_batch)
                .context("llama_decode generated token failed")?;
            progress()?;
        }
        let token = sampler.sample(&context, -1);
        if runtime.model.is_eog_token(token) {
            return Ok(None);
        }
        sampler.accept(token);
        Ok(Some(token))
    })?;
    let text = decode_generated_text(&runtime.model, &generated)?;
    Ok(WorkerResponse::Text {
        req_id: req_id.to_string(),
        text,
        n_prompt,
        n_gen: generated.len(),
        finish_reason: finish_reason.to_string(),
        generated_token_ids: generated.into_iter().map(|token| token.0 as u32).collect(),
    })
}

/// Collect at most `max_tokens` tokens and say why the text ended. `next` runs
/// the model on the token that it gets, if any, and returns the one that
/// follows, or `None` at the end of the text. The model never runs on the last
/// allowed token: nothing may follow that one.
fn generate_tokens(
    max_tokens: u32,
    mut next: impl FnMut(Option<LlamaToken>) -> Result<Option<LlamaToken>>,
) -> Result<(Vec<LlamaToken>, &'static str)> {
    let mut generated = Vec::new();
    for _ in 0..max_tokens {
        match next(generated.last().copied())? {
            Some(token) => generated.push(token),
            None => return Ok((generated, "stop")),
        }
    }
    Ok((generated, "length"))
}

fn decode_generated_text(model: &LlamaModel, tokens: &[LlamaToken]) -> Result<String> {
    let mut bytes = Vec::new();
    for token in tokens {
        bytes.extend(decode_token_piece_bytes(model, *token, false)?);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn decode_token_piece_bytes(
    model: &LlamaModel,
    token: LlamaToken,
    special: bool,
) -> Result<Vec<u8>> {
    match model.token_to_piece_bytes(token, 8, special, None) {
        Ok(bytes) => Ok(bytes),
        Err(TokenToStringError::InsufficientBufferSpace(size)) => model
            .token_to_piece_bytes(
                token,
                usize::try_from(-size).context("token piece size does not fit usize")?,
                special,
                None,
            )
            .context("decode generated token"),
        Err(error) => Err(anyhow!(error)).context("decode generated token"),
    }
}

fn new_context(runtime: &LoadedRuntime, total_tokens: usize) -> Result<LlamaContext<'_>> {
    let ctx_size = runtime.config.ctx_size.max(total_tokens).max(1);
    let ctx_size =
        NonZeroU32::new(u32::try_from(ctx_size).context("ctx_size does not fit into u32")?)
            .context("ctx_size must be > 0")?;
    let batch_size = runtime.config.batch_size.max(total_tokens).max(1);
    let ubatch_size = runtime.config.ubatch_size.min(batch_size).max(1);
    let threads = i32::try_from(runtime.config.threads).context("threads does not fit into i32")?;
    let params = LlamaContextParams::default()
        .with_n_ctx(Some(ctx_size))
        .with_n_batch(u32::try_from(batch_size).context("batch_size does not fit into u32")?)
        .with_n_ubatch(u32::try_from(ubatch_size).context("ubatch_size does not fit into u32")?)
        .with_n_seq_max(1)
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_embeddings(false)
        .with_pooling_type(LlamaPoolingType::None)
        .with_attention_type(LlamaAttentionType::Causal)
        .with_flash_attention_policy(runtime.config.flash_attention.raw_policy());
    runtime
        .model
        .new_context(&runtime.backend, params)
        .context("create llama context")
}

fn parse_usize(values: &BTreeMap<String, String>, key: &str, default: usize) -> Result<usize> {
    values
        .get(key)
        .map(|value| {
            value
                .parse::<usize>()
                .with_context(|| format!("invalid {key} '{value}'"))
        })
        .unwrap_or(Ok(default))
}

fn parse_u32(values: &BTreeMap<String, String>, key: &str, default: u32) -> Result<u32> {
    values
        .get(key)
        .map(|value| {
            value
                .parse::<u32>()
                .with_context(|| format!("invalid {key} '{value}'"))
        })
        .unwrap_or(Ok(default))
}

fn build_generate_sampler(model: &LlamaModel, grammar: Option<&str>) -> Result<LlamaSampler> {
    if let Some(grammar_str) = grammar {
        let grammar_sampler = LlamaSampler::grammar(model, grammar_str, "root")
            .map_err(|error| anyhow!("grammar sampler init failed: {error}"))?;
        return Ok(LlamaSampler::chain_simple([
            grammar_sampler,
            LlamaSampler::greedy(),
        ]));
    }
    Ok(LlamaSampler::greedy())
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .div_ceil(2)
        .max(1)
}

fn default_gpu_layers() -> usize {
    if compiled_backend() == "cpu" {
        0
    } else {
        99
    }
}

fn validate_requested_backend(values: &BTreeMap<String, String>) -> Result<()> {
    let declared = values
        .get("backend")
        .or_else(|| values.get("compiled_backend"))
        .map(String::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let Some(declared) = declared else {
        bail!("{BACKEND_UNAVAILABLE_REASON}: model manifest does not declare a compiled backend");
    };
    let compiled = compiled_backend();
    ensure!(
        declared == compiled,
        "{BACKEND_UNAVAILABLE_REASON}: model requests backend '{declared}', but this worker was compiled with '{compiled}'"
    );
    Ok(())
}

fn classify_load_error(error: &anyhow::Error) -> &str {
    if let Some(refusal) = error.downcast_ref::<LoadRefusal>() {
        return &refusal.code;
    }
    let message = error.to_string();
    if message.contains(BACKEND_UNAVAILABLE_REASON) {
        // `unsupported` is the wire status; the stable refusal reason remains
        // in the message so capability reporting can distinguish this from a
        // malformed artifact or runtime configuration.
        "unsupported"
    } else if message.contains("digest mismatch") || message.contains("only loads gguf") {
        "artifact_invalid"
    } else if message.contains("invalid") || message.contains("must be") {
        "config_invalid"
    } else {
        "artifact_invalid"
    }
}

fn verify_digest(path: &Path, digest: &str, checked: &CheckedFiles) -> Result<()> {
    if digest.trim().is_empty() {
        return Ok(());
    }
    let right = File::open(path)
        .and_then(|mut file| checked.verify(&mut file, digest))
        .with_context(|| format!("hash {}", path.display()))?;
    ensure!(
        right,
        "digest mismatch for {}: expected {digest}",
        path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn producer_identity_matches_catalog_engine_and_compiled_backend() {
        let identity = engine_identity();
        assert_eq!(identity.engine, LLAMA_WORKER_ENGINE);
        assert_eq!(
            identity.build_flags.get("backend").map(String::as_str),
            Some(compiled_backend())
        );
        assert_eq!(
            identity
                .build_flags
                .get("compiled_backend")
                .map(String::as_str),
            Some(compiled_backend())
        );
    }

    #[test]
    fn the_model_runs_only_on_tokens_that_another_may_follow() {
        // What the model would say, and `None` once its text has ended.
        for (limit, text, finish_reason) in [
            (0, 0, "length"),
            (1, 5, "length"),
            (2, 5, "length"),
            (5, 5, "length"),
            (5, 3, "stop"),
            (5, 0, "stop"),
        ] {
            let mut runs = Vec::new();
            let mut sampled = 0;
            let (tokens, reason) = generate_tokens(limit, |last| {
                runs.extend(last.map(|token| token.0));
                sampled += 1;
                Ok((sampled <= text).then(|| LlamaToken::new(sampled)))
            })
            .unwrap();
            assert_eq!(reason, finish_reason, "{limit} {text}");
            let mut tokens: Vec<i32> = tokens.iter().map(|token| token.0).collect();
            assert_eq!(tokens.len() as i32, text.min(limit as i32));
            if reason == "length" {
                tokens.pop();
            }
            assert_eq!(runs, tokens, "{limit} {text}");
        }
    }

    #[test]
    fn missing_backend_is_unsupported_and_backend_unavailable() {
        let error = validate_requested_backend(&BTreeMap::new()).expect_err("backend is required");
        assert!(error.to_string().contains(BACKEND_UNAVAILABLE_REASON));
        assert_eq!(classify_load_error(&error), "unsupported");
    }

    #[test]
    fn mismatched_backend_is_unsupported_and_backend_unavailable() {
        let requested = if compiled_backend() == "cpu" {
            "cuda"
        } else {
            "cpu"
        };
        let values = BTreeMap::from([(String::from("backend"), String::from(requested))]);
        let error = validate_requested_backend(&values).expect_err("backend mismatch must refuse");
        assert!(error.to_string().contains(BACKEND_UNAVAILABLE_REASON));
        assert_eq!(classify_load_error(&error), "unsupported");
    }

    #[test]
    fn module_runtime_config_satisfies_worker_backend_contract_without_assets() {
        use std::{
            fs,
            time::{SystemTime, UNIX_EPOCH},
        };
        use tokenizers::{models::bpe::BPE, Tokenizer};

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after the Unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "synapse-llama-backend-contract-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&root).expect("create contract-test directory");
        let model_path = root.join("model.gguf");
        let tokenizer_path = root.join("tokenizer.json");
        fs::write(
            &model_path,
            b"not a model; catalog construction only hashes this file",
        )
        .expect("write contract-test model placeholder");

        let tokenizer = Tokenizer::new(BPE::default());
        tokenizer
            .save(&tokenizer_path, false)
            .expect("write contract-test tokenizer");

        let backend = compiled_backend();
        let config = synapse_module::llama_backend_contract_runtime_config(
            &model_path,
            &tokenizer_path,
            Some(backend),
        )
        .expect("module should build the llama runtime config");
        assert_eq!(
            config.values.get("backend").map(String::as_str),
            Some(backend),
            "the producer must pass the certified backend declaration to the worker"
        );
        validate_requested_backend(&config.values)
            .expect("the worker must accept the module's matching declaration");

        let legacy_config = synapse_module::llama_backend_contract_runtime_config(
            &model_path,
            &tokenizer_path,
            None,
        )
        .expect("module should build a legacy llama runtime config");
        let default_backend = if cfg!(target_os = "macos") {
            "metal"
        } else {
            "cpu"
        };
        assert_eq!(
            legacy_config.values.get("backend").map(String::as_str),
            Some(default_backend),
            "legacy rows must use the default worker declaration"
        );

        let mut missing_declaration = config.values.clone();
        missing_declaration.remove("backend");
        missing_declaration.remove("compiled_backend");
        let error = validate_requested_backend(&missing_declaration)
            .expect_err("a missing declaration must be refused");
        assert_eq!(
            error.to_string(),
            format!(
                "{BACKEND_UNAVAILABLE_REASON}: model manifest does not declare a compiled backend"
            )
        );

        fs::remove_dir_all(root).expect("remove contract-test directory");
    }
}
