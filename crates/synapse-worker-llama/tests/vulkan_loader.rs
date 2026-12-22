//! Missing Vulkan loaders and unusable Vulkan devices must refuse LOAD without
//! reading the model or taking down the worker connection.
#![cfg(all(target_os = "linux", feature = "vulkan"))]

use std::{collections::BTreeMap, path::Path, time::Duration};

use synapse_core::{
    accept_worker_handshake_with_engine_and_protocol_version, prepare_listener, read_json,
    worker_engine_names::LLAMA_WORKER_ENGINE, write_json, WorkerRequest, WorkerResponse,
    WorkerTransportStream, DEFAULT_MAX_FRAME_BYTES,
};
use tokio::process::{Child, Command};

#[tokio::test]
async fn load_without_vulkan_loader_is_refused_and_the_worker_survives() {
    let nonce = format!("no-vulkan-{}", std::process::id());
    let root = std::path::Path::new("/tmp").join(&nonce);
    // The dynamic loader stops at the first file with the right name. A file
    // that is no library therefore hides any loader installed on the machine.
    let libraries = root.join("libraries");
    std::fs::create_dir_all(&libraries).unwrap();
    std::fs::write(libraries.join("libvulkan.so.1"), "not a library").unwrap();
    let (child, mut stream) = start_worker(&root, &nonce, |command| {
        command.env("LD_LIBRARY_PATH", &libraries);
    })
    .await;

    // The second refusal shows that the first one left the worker running.
    for req_id in ["first", "second"] {
        expect_refusal(&mut stream, req_id, "vulkan_runtime_missing:libvulkan.so.1").await;
    }
    shutdown(child, &mut stream).await;
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn load_refuses_no_vulkan_gpu_before_reading_the_model() {
    let nonce = format!("no-vulkan-gpu-{}", std::process::id());
    let root = Path::new("/tmp").join(&nonce);
    let mut cases = vec![(root.join("no-driver.json"), "vulkan_no_device")];
    if let Some(icd) = std::env::var_os("SYNAPSE_TEST_LAVAPIPE_ICD") {
        cases.push((icd.into(), "vulkan_software_device"));
    }
    for (icd, code) in cases {
        let (child, mut stream) = start_worker(&root, &nonce, |command| {
            // Use at most one Vulkan driver, even on a host with a real GPU. Selecting
            // index 0 would otherwise make ggml accept lavapipe as a GPU.
            command
                .env("VK_DRIVER_FILES", &icd)
                .env("VK_ICD_FILENAMES", &icd)
                .env("GGML_VK_VISIBLE_DEVICES", "0");
        })
        .await;
        expect_refusal(&mut stream, "load", code).await;
        shutdown(child, &mut stream).await;
    }
    let _ = std::fs::remove_dir_all(&root);
}

async fn start_worker(
    root: &Path,
    nonce: &str,
    configure: impl FnOnce(&mut Command),
) -> (Child, WorkerTransportStream) {
    let (endpoint, listener) = prepare_listener(root, nonce).unwrap();
    let worker =
        synapse_core::dev_binary::ckdev_binary(env!("CARGO_BIN_EXE_ck-synapse-worker-llama"), root)
            .unwrap();
    let mut command = Command::new(worker);
    command
        .arg("--socket")
        .arg(&endpoint)
        .arg("--nonce")
        .arg(nonce)
        .kill_on_drop(true);
    configure(&mut command);
    let child = command.spawn().unwrap();
    let stream = accept_worker_handshake_with_engine_and_protocol_version(
        listener,
        nonce,
        DEFAULT_MAX_FRAME_BYTES,
        Duration::from_secs(30),
        Some(LLAMA_WORKER_ENGINE),
        None,
        None,
    )
    .await
    .expect("the worker starts without a usable Vulkan runtime");
    (child, stream)
}

async fn expect_refusal(stream: &mut WorkerTransportStream, req_id: &str, expected: &str) {
    let load = WorkerRequest::Load {
        req_id: req_id.into(),
        artifact_path: "/nonexistent/model.gguf".into(),
        // A nonempty digest would make the worker open the model immediately
        // after device admission. A device error must win over the I/O error.
        artifact_digest: "sha256:unused".into(),
        format: "gguf".into(),
        runtime_config: BTreeMap::from([("backend".into(), "vulkan".into())]),
    };
    write_json(stream, &load, DEFAULT_MAX_FRAME_BYTES)
        .await
        .unwrap();
    let response: WorkerResponse = tokio::time::timeout(
        Duration::from_secs(30),
        read_json(stream, DEFAULT_MAX_FRAME_BYTES),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(response.req_id(), Some(req_id));
    let WorkerResponse::Err { code, msg, .. } = response else {
        panic!("LOAD must be refused, got {response:?}");
    };
    assert_eq!(code, expected, "{msg}");
}

async fn shutdown(mut child: Child, stream: &mut WorkerTransportStream) {
    write_json(stream, &WorkerRequest::Shutdown {}, DEFAULT_MAX_FRAME_BYTES)
        .await
        .unwrap();
    assert!(child.wait().await.unwrap().success());
}
