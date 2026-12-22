//! A computer without a usable Vulkan loader: the worker starts, refuses LOAD
//! with a code that names the file, and keeps serving the connection.
#![cfg(all(target_os = "linux", feature = "vulkan"))]

use std::{collections::BTreeMap, time::Duration};

use synapse_core::{
    accept_worker_handshake_with_engine_and_protocol_version, prepare_listener, read_json,
    worker_engine_names::LLAMA_WORKER_ENGINE, write_json, WorkerRequest, WorkerResponse,
    DEFAULT_MAX_FRAME_BYTES,
};

#[tokio::test]
async fn load_without_vulkan_loader_is_refused_and_the_worker_survives() {
    let nonce = format!("no-vulkan-{}", std::process::id());
    let root = std::path::Path::new("/tmp").join(&nonce);
    let (endpoint, listener) = prepare_listener(&root, &nonce).unwrap();
    // The dynamic loader stops at the first file with the right name. A file
    // that is no library therefore hides any loader installed on the machine.
    let libraries = root.join("libraries");
    std::fs::create_dir_all(&libraries).unwrap();
    std::fs::write(libraries.join("libvulkan.so.1"), "not a library").unwrap();
    let worker = synapse_core::dev_binary::ckdev_binary(
        env!("CARGO_BIN_EXE_ck-synapse-worker-llama"),
        &root,
    )
    .unwrap();
    let mut child = tokio::process::Command::new(worker)
        .arg("--socket")
        .arg(&endpoint)
        .arg("--nonce")
        .arg(&nonce)
        .env("LD_LIBRARY_PATH", &libraries)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut stream = accept_worker_handshake_with_engine_and_protocol_version(
        listener,
        &nonce,
        DEFAULT_MAX_FRAME_BYTES,
        Duration::from_secs(30),
        Some(LLAMA_WORKER_ENGINE),
        None,
        None,
    )
    .await
    .expect("the worker starts without a Vulkan loader");

    // The second refusal shows that the first one left the worker running.
    for req_id in ["first", "second"] {
        let load = WorkerRequest::Load {
            req_id: req_id.into(),
            artifact_path: "/nonexistent/model.gguf".into(),
            artifact_digest: String::new(),
            format: "gguf".into(),
            runtime_config: BTreeMap::from([("backend".into(), "vulkan".into())]),
        };
        write_json(&mut stream, &load, DEFAULT_MAX_FRAME_BYTES)
            .await
            .unwrap();
        let response: WorkerResponse = read_json(&mut stream, DEFAULT_MAX_FRAME_BYTES)
            .await
            .unwrap();
        let WorkerResponse::Err { code, msg, .. } = response else {
            panic!("LOAD must be refused, got {response:?}");
        };
        assert_eq!(code, "vulkan_runtime_missing:libvulkan.so.1", "{msg}");
    }
    write_json(
        &mut stream,
        &WorkerRequest::Shutdown {},
        DEFAULT_MAX_FRAME_BYTES,
    )
    .await
    .unwrap();
    assert!(child.wait().await.unwrap().success());
    let _ = std::fs::remove_dir_all(&root);
}
