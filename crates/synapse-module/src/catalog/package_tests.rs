use std::collections::BTreeMap;
use std::fs;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::CatalogFile;
use crate::catalog_runtime_tests::isolated_catalog_state;
use crate::tests::response_result;
use crate::{
    current_catalog_install, models_catalog, models_download, sha256_file, sha256_hex, store,
};

const ASR: &str = "qwen3-asr-1.7b";
const PARAKEET: &str = "parakeet-tdt-0.6b-v3";

#[test]
fn catalog_qwen_asr_pins_all_three_backends_without_changing_the_default() {
    let catalog = super::compiled_catalog().unwrap();
    let entry = catalog.entry(ASR).unwrap();
    assert!(!entry.default_for_task);
    assert!(catalog.entry(PARAKEET).unwrap().default_for_task);
    assert_eq!(
        entry
            .backends
            .iter()
            .map(|b| b.backend.as_str())
            .collect::<Vec<_>>(),
        ["metal", "cuda", "vulkan"]
    );
    for backend in &entry.backends {
        let declaration = backend.asr.as_ref().unwrap();
        assert_eq!(declaration.companion, PARAKEET);
        assert!(catalog
            .entry(PARAKEET)
            .unwrap()
            .backend(&backend.backend)
            .is_some());
        assert_eq!(
            entry
                .backend_named_files(&backend.backend)
                .filter(|(_, file)| file.role == "model")
                .count(),
            2
        );
        // The native Vulkan worker reported this digest for the compact manifest.
        assert_eq!(
            sha256_hex(&serde_json::to_vec(&declaration.load_manifest()).unwrap()),
            "1186e2204c72f022c01a04feda8343d9325f97e955c88b8db8f86b5f8a44e2f5"
        );
    }
}

#[tokio::test]
async fn catalog_qwen_asr_download_installs_only_qwen_and_schedules_its_check() {
    let (root, mut state) = isolated_catalog_state("asr-without-companion", true);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime
        .backends
        .set_observed("metal", json!({"physical_memory_bytes": 16_u64 << 30}));
    runtime.hf_endpoint = format!("http://{}", listener.local_addr().unwrap());
    let mut responses = BTreeMap::new();
    let mut asr_total = 0;
    for entry in runtime
        .release_catalog
        .models
        .iter_mut()
        .filter(|e| matches!(e.id.as_str(), ASR | PARAKEET))
    {
        for file in &mut entry.files {
            let body = format!("{}/{}", entry.id, file.path);
            file.sha256 = sha256_hex(body.as_bytes());
            file.size_bytes = body.len() as u64;
            if entry.id == ASR {
                asr_total += file.size_bytes;
            }
            responses.insert(
                format!(
                    "/{}/resolve/{}/{}",
                    entry.upstream.hf_repo, entry.upstream.revision, file.path
                ),
                body,
            );
        }
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let requests = seen.clone();
    let server = tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffer = [0; 4096];
            let n = stream.read(&mut buffer).await.unwrap();
            let wire = std::str::from_utf8(&buffer[..n]).unwrap();
            let path = wire.split_whitespace().nth(1).unwrap();
            let body = &responses[path];
            requests.lock().unwrap().push(path.to_owned());
            let reply = format!(
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(reply.as_bytes()).await.unwrap();
        }
    });
    let accepted = response_result(
        models_download(state.clone(), json!({"catalog_id":ASR})).await,
        "models.download",
    );
    assert_eq!(accepted["download_bytes"], asr_total);
    let job = accepted["job_id"].as_str().unwrap();
    wait_for_asr_download(&state, job, Duration::from_secs(15)).await;
    let entry = state.runtime.release_catalog.entry(ASR).unwrap();
    let installs = state.store.catalog_installs(ASR).unwrap();
    assert_eq!(installs.len(), 1);
    assert!(current_catalog_install(&state, entry, "metal")
        .unwrap()
        .is_some());
    assert_eq!(installs[0].members.len(), entry.files.len());
    assert!(state.store.catalog_installs(PARAKEET).unwrap().is_empty());
    assert!(crate::catalog_runtime::catalog_entry_complete(&state, entry).unwrap());
    for file in &entry.files {
        assert_eq!(
            sha256_file(&state.model_cache.blob_path(&file.sha256)).unwrap(),
            file.sha256
        );
    }
    assert_eq!(seen.lock().unwrap().len(), entry.files.len());
    let row = response_result(
        models_catalog(state.clone(), json!({"query":ASR})).await,
        "models.catalog",
    );
    assert_eq!(row["models"][0]["download_bytes"], asr_total);
    assert_eq!(row["models"][0]["install_state"], "installed");
    // The test download contains no valid checkpoint, so preparation cannot
    // pass, but it should have started a check before any recording was sent.
    let attempts = state
        .store
        .sqlite()
        .with_conn(|conn| {
            conn.query_row(
                "SELECT count(*) FROM catalog_self_checks WHERE catalog_id=?1 AND backend='metal'",
                [ASR],
                |r| r.get::<_, i64>(0),
            )
        })
        .unwrap();
    assert_eq!(attempts, 1);
    server.abort();
    let _ = server.await;
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn catalog_qwen_asr_languages_accept_model_codes_and_refuse_unknown_codes() {
    let mut document: serde_json::Value =
        serde_json::from_str(super::COMPILED_CATALOG_JSON).unwrap();
    let index = document["models"]
        .as_array()
        .unwrap()
        .iter()
        .position(|row| row["id"] == ASR)
        .unwrap();
    document["models"][index]["languages"] = json!(["yue", "mk", "fil"]);
    assert!(super::load_schema_valid(&document.to_string()).is_ok());
    document["models"][index]["languages"] = json!(["yue", "xx"]);
    let error = super::load_schema_valid(&document.to_string()).unwrap_err();
    assert!(
        error.to_string().contains("known Qwen3-ASR language codes"),
        "{error}"
    );
}

async fn wait_for_asr_download(state: &Arc<crate::ModuleState>, job: &str, limit: Duration) {
    let deadline = tokio::time::Instant::now() + limit;
    loop {
        let record = state.store.get_job(job).unwrap().unwrap();
        if !store::is_download_non_terminal(&record.state) {
            assert_eq!(record.state, "committed", "{record:?}");
            if Arc::strong_count(state) == 1 {
                return;
            }
        }
        assert!(tokio::time::Instant::now() < deadline, "{record:?}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[cfg(target_os = "macos")]
#[tokio::test]
#[ignore = "downloads real pinned checkpoints and runs the Metal GPU"]
async fn catalog_qwen_asr_cold_download_reaches_first_metal_load() {
    assert_eq!(
        std::env::var("SYNAPSE_ASR_COLD_DOWNLOAD").as_deref(),
        Ok("1")
    );
    let (root, mut state) = isolated_catalog_state("asr-cold-load", true);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.hf_endpoint = crate::default_hf_endpoint();
    let accepted = response_result(
        models_download(state.clone(), json!({"catalog_id":ASR})).await,
        "models.download",
    );
    wait_for_asr_download(
        &state,
        accepted["job_id"].as_str().unwrap(),
        Duration::from_secs(1200),
    )
    .await;
    let entry = state.runtime.release_catalog.entry(ASR).unwrap().clone();
    let backend = entry.backend("metal").unwrap().clone();
    let lane = crate::catalog_transcribe_lane(&entry, &backend).unwrap();
    assert_eq!(
        crate::transcribe_self_check::projection(&state, &lane).unwrap()["state"],
        "pending"
    );
    let load_state = state.clone();
    tokio::task::spawn_blocking(move || {
        // Keeping the source cache cold until this call proves LOAD needs no
        // fixture checkpoint path or external pre-derived engine package.
        assert!(!load_state
            .model_cache
            .root()
            .join("qwen3-asr-derived")
            .exists());
        super::qwen_asr::ensure_host(&load_state, &entry, &backend).map(|_| ())
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(
        crate::transcribe_self_check::projection(&state, &lane).unwrap()["state"],
        "passed"
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn catalog_multishard_download_installs_only_pins_and_checks_every_file() {
    // Use a runnable catalog entry with the Qwen3-ASR file names to exercise
    // repeated file roles without adding a new model to the release catalog.
    let manifest = synapse_parity::manifest::Manifest::from_slice(include_bytes!(
        "../../../../bench/parity/models.json"
    ))
    .unwrap();
    let source = manifest.model("qwen3-asr-1.7b").unwrap();
    for corrupt in std::iter::once(None).chain((0..source.files.len()).map(Some)) {
        let (root, mut state) = isolated_catalog_state("multishard-download", true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
        runtime.hf_endpoint = endpoint;
        let entry = runtime
            .release_catalog
            .models
            .iter_mut()
            .find(|e| e.id == "gte-modernbert-base")
            .unwrap();
        entry.backends.retain(|backend| backend.backend == "metal");
        entry.files = source
            .files
            .keys()
            .map(|name| {
                let body = format!("catalog-only bytes for {name}");
                CatalogFile {
                    path: name.clone(),
                    role: if name.ends_with(".safetensors") {
                        "model"
                    } else if name == "vocab.json" {
                        "tokenizer"
                    } else {
                        "config"
                    }
                    .into(),
                    sha256: sha256_hex(body.as_bytes()),
                    size_bytes: body.len() as u64,
                    backends: vec!["metal".into()],
                    upstream: None,
                }
            })
            .collect();
        let files = entry.files.clone();
        let responses = files
            .iter()
            .enumerate()
            .map(|(index, file)| {
                let path = format!(
                    "/{}/resolve/{}/{}",
                    entry.upstream.hf_repo, entry.upstream.revision, file.path
                );
                let body = if corrupt == Some(index) {
                    "x".repeat(file.size_bytes as usize)
                } else {
                    format!("catalog-only bytes for {}", file.path)
                };
                (path, body)
            })
            .collect::<BTreeMap<_, _>>();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let requests = seen.clone();
        let server = tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buffer = [0u8; 4096];
                let size = stream.read(&mut buffer).await.unwrap();
                let request = String::from_utf8_lossy(&buffer[..size]);
                let path = request.split_whitespace().nth(1).unwrap().to_string();
                let body = responses
                    .get(&path)
                    .expect("only catalog-pinned paths may be requested");
                requests.lock().unwrap().push(path);
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                stream.write_all(body.as_bytes()).await.unwrap();
            }
        });
        let accepted = response_result(
            models_download(
                state.clone(),
                json!({"catalog_id":"gte-modernbert-base","request_key":"pinned"}),
            )
            .await,
            "models.download",
        );
        let job = accepted["job_id"].as_str().unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        let terminal = loop {
            let record = state.store.get_job(job).unwrap().unwrap();
            if !store::is_download_non_terminal(&record.state) {
                break record;
            }
            assert!(tokio::time::Instant::now() < deadline, "{record:?}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        if let Some(index) = corrupt {
            let error = terminal.error_json.unwrap();
            assert_eq!(error["code"], "artifact_invalid");
            assert_eq!(error["details"]["file"], files[index].path);
            assert!(state
                .store
                .catalog_installs("gte-modernbert-base")
                .unwrap()
                .is_empty());
            assert!(!state.model_cache.blob_path(&files[index].sha256).exists());
        } else {
            assert_eq!(terminal.state, "committed");
            assert_eq!(seen.lock().unwrap().len(), files.len());
            let installs = state.store.catalog_installs("gte-modernbert-base").unwrap();
            assert_eq!(installs.len(), 1);
            assert_eq!(installs[0].members.len(), files.len());
            for file in &files {
                assert!(installs[0]
                    .members
                    .iter()
                    .any(|member| member.path == file.path && member.digest == file.sha256));
                assert_eq!(
                    sha256_file(&state.model_cache.blob_path(&file.sha256)).unwrap(),
                    file.sha256
                );
            }
        }
        server.abort();
        let _ = server.await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while Arc::strong_count(&state) > 1 {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }
}
