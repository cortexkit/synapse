//! End-to-end generation on a hardware Vulkan GPU, using the released worker
//! if supplied. The GPU evidence must come from the child, not the test host.
//! SYNAPSE_LLAMA_VULKAN_DEVICE names the start of the expected device name
//! (default "NVIDIA ", for example "AMD " on a Radeon).
#![cfg(any(target_os = "linux", windows))]

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use llama_cpp_2::{
    llama_backend::LlamaBackend,
    model::{params::LlamaModelParams, AddBos, LlamaModel},
};
use synapse_core::{
    accept_worker_handshake_with_engine_and_protocol_version,
    dev_binary::{ckdev_binary, ckdev_binary_hard_link},
    encode_i32_frame, prepare_listener, read_json,
    worker_engine_names::LLAMA_WORKER_ENGINE,
    write_json, write_raw, WorkerRequest, WorkerResponse, WorkerTransportStream,
    DEFAULT_MAX_FRAME_BYTES,
};
use tokio::{process::Command, time::timeout};

const MAX_FRAME: u32 = DEFAULT_MAX_FRAME_BYTES;
const WAIT: Duration = Duration::from_secs(120);
const MAX_TOKENS: u32 = 32;

#[tokio::test]
#[ignore = "requires a hardware Vulkan GPU and SYNAPSE_LLAMA_VULKAN_GGUF"]
async fn vulkan_worker_generates_on_hardware_gpu() {
    let model = PathBuf::from(env::var_os("SYNAPSE_LLAMA_VULKAN_GGUF").expect("set the GGUF path"));
    let prompt = tokenize_prompt(&model);

    let nonce = format!(
        "llama-vk-{}-{:x}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos(),
    );
    let root = env::temp_dir().join(&nonce);
    fs::create_dir(&root).unwrap();
    let stderr = root.join("worker.stderr");
    eprintln!("worker stderr: {}", stderr.display());

    let worker = match env::var_os("SYNAPSE_LLAMA_VULKAN_WORKER") {
        Some(path) => {
            let path = PathBuf::from(path).canonicalize().unwrap();
            // Keep the test alias on the candidate's volume and execute the
            // exact extracted binary, not a Cargo rebuild or a copy.
            let aliases = path.parent().unwrap().join("vulkan-test-aliases");
            ckdev_binary_hard_link(&path, aliases).expect("hard-link candidate under a ckdev- name")
        }
        None => ckdev_binary(env!("CARGO_BIN_EXE_ck-synapse-worker-llama"), &root).unwrap(),
    };
    let (endpoint, listener) = prepare_listener(&root, &nonce).unwrap();
    let mut child = Command::new(worker)
        .arg(if cfg!(windows) { "--pipe" } else { "--socket" })
        .arg(&endpoint)
        .arg("--nonce")
        .arg(&nonce)
        // The proof of the graphics card below reads lines of every generation.
        .env("SYNAPSE_LLAMA_FULL_LOG", "1")
        .stderr(fs::File::create(&stderr).unwrap())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut stream = accept_worker_handshake_with_engine_and_protocol_version(
        listener,
        &nonce,
        MAX_FRAME,
        Duration::from_secs(30),
        Some(LLAMA_WORKER_ENGINE),
        None,
        None,
    )
    .await
    .unwrap();

    let load = WorkerRequest::Load {
        req_id: "load".into(),
        artifact_path: model.to_str().expect("UTF-8 GGUF path").into(),
        artifact_digest: String::new(),
        format: "gguf".into(),
        runtime_config: BTreeMap::from([
            ("backend".into(), "vulkan".into()),
            ("ctx_size".into(), "256".into()),
        ]),
    };
    write_json(&mut stream, &load, MAX_FRAME).await.unwrap();
    let loaded = response(&mut stream, "load").await;
    let WorkerResponse::Loaded { model_ref, .. } = loaded else {
        panic!("expected LOADED, got {loaded:?}");
    };

    let first = generate(&mut stream, &model_ref, &prompt, "generate-1").await;
    let second = generate(&mut stream, &model_ref, &prompt, "generate-2").await;
    assert_eq!(
        first, second,
        "identical greedy requests must return identical text"
    );

    let unload = WorkerRequest::Unload {
        req_id: "unload".into(),
        model_ref,
    };
    write_json(&mut stream, &unload, MAX_FRAME).await.unwrap();
    let unloaded = response(&mut stream, "unload").await;
    assert!(
        matches!(unloaded, WorkerResponse::Unloaded { .. }),
        "{unloaded:?}"
    );
    write_json(&mut stream, &WorkerRequest::Shutdown {}, MAX_FRAME)
        .await
        .unwrap();
    assert!(timeout(WAIT, child.wait())
        .await
        .unwrap()
        .unwrap()
        .success());
    assert_gpu_execution(&fs::read_to_string(stderr).unwrap());
    fs::remove_dir_all(&root).unwrap();
}

fn tokenize_prompt(model: &Path) -> Vec<i32> {
    // Text generation uses a raw token-id frame. Read only the vocabulary in
    // the test host; the worker, not the test host, runs inference.
    let backend = LlamaBackend::init().unwrap();
    let params = LlamaModelParams::default()
        .with_vocab_only(true)
        .with_devices(&[])
        .unwrap();
    let vocab = LlamaModel::load_from_file(&backend, model, &params).unwrap();
    vocab
        .str_to_token(
            "<|im_start|>user\nWrite a short story about a fox.<|im_end|>\n<|im_start|>assistant\n",
            AddBos::Never,
        )
        .unwrap()
        .into_iter()
        .map(|token| token.0)
        .collect()
}

async fn generate(
    stream: &mut WorkerTransportStream,
    model_ref: &str,
    prompt: &[i32],
    req_id: &str,
) -> String {
    let generate = WorkerRequest::Generate {
        req_id: req_id.into(),
        model_ref: model_ref.into(),
        max_tokens: MAX_TOKENS,
        grammar: None,
    };
    write_json(stream, &generate, MAX_FRAME).await.unwrap();
    write_raw(stream, &encode_i32_frame(prompt), MAX_FRAME)
        .await
        .unwrap();
    let generated = response(stream, req_id).await;
    let WorkerResponse::Text {
        text,
        n_prompt,
        n_gen,
        ..
    } = generated
    else {
        panic!("expected TEXT, got {generated:?}");
    };
    assert_eq!(n_prompt, prompt.len());
    assert!(!text.trim().is_empty() && (1..=MAX_TOKENS as usize).contains(&n_gen));
    eprintln!("{req_id}: {n_gen} tokens: {text:?}");
    text
}

async fn response(stream: &mut WorkerTransportStream, req_id: &str) -> WorkerResponse {
    timeout(WAIT, async {
        loop {
            let response: WorkerResponse = read_json(stream, MAX_FRAME).await.unwrap();
            assert_eq!(response.req_id(), Some(req_id));
            if !matches!(response, WorkerResponse::Progress { .. }) {
                return response;
            }
        }
    })
    .await
    .expect("worker request timed out")
}

fn assert_gpu_execution(log: &str) {
    // ggml can advertise software as a Vulkan GPU. Require the device that
    // llama.cpp actually used for the model to be the expected make, then verify
    // positive layer offload and Vulkan compute buffers, not just enumeration.
    let make = env::var("SYNAPSE_LLAMA_VULKAN_DEVICE").unwrap_or_else(|_| "NVIDIA ".into());
    let used = log.lines().find_map(|line| {
        let (_, device) = line.split_once(": using device ")?;
        let (name, description) = device.split_once(" (")?;
        (name.starts_with("Vulkan") && description.starts_with(&make)).then_some((name, line))
    });
    let (device, device_line) =
        used.unwrap_or_else(|| panic!("no {make:?} Vulkan device used:\n{log}"));
    let offload_line = log
        .lines()
        .find(|line| {
            let Some((_, count)) = line.split_once(": offloaded ") else {
                return false;
            };
            let Some((layers, total)) = count
                .strip_suffix(" layers to GPU")
                .and_then(|count| count.split_once('/'))
            else {
                return false;
            };
            layers == total && layers.parse::<usize>().is_ok_and(|n| n > 0)
        })
        .unwrap_or_else(|| panic!("llama.cpp must offload all layers to the GPU:\n{log}"));
    let compute = log
        .lines()
        .filter(|line| {
            line.split_once(": ")
                .and_then(|(_, body)| body.trim_start().strip_prefix(device))
                .and_then(|body| body.strip_prefix(" compute buffer size ="))
                .and_then(|size| size.split_whitespace().next())
                .is_some_and(|size| size.parse::<f32>().is_ok_and(|n| n > 0.0))
        })
        .collect::<Vec<_>>();
    assert!(
        compute.len() >= 2,
        "expected Vulkan compute buffers for both generations:\n{log}"
    );
    eprintln!("{device_line}\n{offload_line}\n{}", compute.join("\n"));
}
