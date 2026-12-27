//! Downloads over real connections, against a server on this computer.

use super::*;
use crate::tests::response_result;
use catalog_runtime_tests::isolated_catalog_state;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const GTE: &str = "gte-modernbert-base";
const QWEN: &str = "qwen3-embedding-0.6b";
/// The file both models list last, so that others are finished when it begins.
const LAST: &str = "config.json";

/// What the server does with one request.
enum Serve {
    All,
    /// Sends this many bytes of the requested part, then closes.
    Cut(usize),
    /// Sends this many bytes of the requested part, then nothing more.
    Stall(usize),
    Refuse(u16),
}

type Requests = Arc<Mutex<Vec<(String, u64)>>>;

struct Fixture {
    root: PathBuf,
    state: Arc<ModuleState>,
    /// The path and the first byte of every request.
    requests: Requests,
    server: tokio::task::JoinHandle<()>,
}

/// Bytes that differ for every path, with the same length.
fn content(path: &str) -> Vec<u8> {
    let digest = sha256_hex(path.as_bytes());
    digest.repeat(4).into_bytes()
}

impl Fixture {
    /// `serve` decides about each request by its path, its first byte and the
    /// number of earlier requests for that path.
    async fn start(
        label: &str,
        serve: impl Fn(&str, u64, usize) -> Serve + Send + Sync + 'static,
    ) -> Self {
        let (root, mut state) = isolated_catalog_state(label, true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
        runtime.hf_endpoint = format!("http://{}", listener.local_addr().unwrap());
        runtime.download_timing = catalog_fetch::Timing {
            idle: Duration::from_secs(30),
            first_pause: Duration::from_millis(1),
            look: Duration::from_millis(5),
        };
        for entry in &mut runtime.release_catalog.models {
            entry.upstream.revision = "a".repeat(40);
            for file in &mut entry.files {
                let bytes = content(&file.path);
                file.sha256 = sha256_hex(&bytes);
                file.size_bytes = bytes.len() as u64;
            }
        }
        let requests = Requests::default();
        let seen = requests.clone();
        let serve = Arc::new(serve);
        let server = tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                tokio::spawn(answer(stream, seen.clone(), serve.clone()));
            }
        });
        Self {
            root,
            state,
            requests,
            server,
        }
    }

    async fn download(&self, id: &str, key: &str) -> String {
        let accepted = response_result(
            models_download(
                self.state.clone(),
                json!({"catalog_id":id,"request_key":key}),
            )
            .await,
            "models.download",
        );
        accepted["job_id"].as_str().unwrap().to_owned()
    }

    async fn cancel(&self, job: &str) {
        let reply = models_download_cancel(self.state.clone(), json!({"job_id":job})).await;
        let reply = response_result(reply, "models.download.cancel");
        assert_eq!(reply["state"], "cancelled", "{reply}");
    }

    async fn end(&self, job: &str) -> JobRecord {
        let mut record = None;
        until("the job to end", || {
            record = self.state.store.get_job(job).unwrap();
            !store::is_download_non_terminal(&record.as_ref().unwrap().state)
        })
        .await;
        record.unwrap()
    }

    fn requests_for(&self, path: &str) -> Vec<u64> {
        let requests = self.requests.lock().unwrap();
        requests
            .iter()
            .filter(|(requested, _)| requested == path)
            .map(|(_, offset)| *offset)
            .collect()
    }

    fn blob(&self, path: &str) -> PathBuf {
        self.state
            .model_cache
            .blob_path(&sha256_hex(&content(path)))
    }

    fn partial(&self, path: &str) -> PathBuf {
        self.state
            .model_cache
            .partial_path(&sha256_hex(&content(path)))
    }

    /// Names of the finished files and number of the partial ones.
    fn on_disk(&self) -> (usize, usize) {
        let count = |folder: &str| {
            fs::read_dir(self.root.join("cache").join(folder)).map_or(0, Iterator::count)
        };
        (count("blobs"), count("catalog-partial"))
    }

    async fn close(self) {
        self.server.abort();
        let state = self.state;
        until("the download tasks to end", || {
            Arc::strong_count(&state) == 1
        })
        .await;
        drop(state);
        fs::remove_dir_all(self.root).unwrap();
    }
}

/// The bound only guards against a hang.
async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "waited too long for {what}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn answer(
    mut stream: tokio::net::TcpStream,
    requests: Requests,
    serve: Arc<impl Fn(&str, u64, usize) -> Serve>,
) {
    let mut head = Vec::new();
    while !head.windows(4).any(|window| window == b"\r\n\r\n") {
        let mut buffer = [0u8; 1024];
        let read = stream.read(&mut buffer).await.unwrap();
        head.extend_from_slice(&buffer[..read]);
    }
    let head = String::from_utf8(head).unwrap().to_lowercase();
    let url = head.split_whitespace().nth(1).unwrap();
    let path = url.split_once(&"a".repeat(40)).unwrap().1[1..].to_owned();
    let offset = head
        .lines()
        .find_map(|line| line.strip_prefix("range: bytes="))
        .map(|range| range.trim_end_matches('-').parse::<u64>().unwrap());
    let start = offset.unwrap_or(0);
    let earlier = {
        let mut requests = requests.lock().unwrap();
        let earlier = requests.iter().filter(|(seen, _)| *seen == path).count();
        requests.push((path.clone(), start));
        earlier
    };
    let bytes = content(&path);
    let part = &bytes[start as usize..];
    let (status, send, stall) = match serve(&path, start, earlier) {
        Serve::All => (200, part.len(), false),
        Serve::Cut(send) => (200, send, false),
        Serve::Stall(send) => (200, send, true),
        Serve::Refuse(status) => (status, 0, false),
    };
    let status = match offset {
        Some(start) if status == 200 => format!(
            "206 Partial\r\nContent-Range: bytes {start}-{}/{}",
            bytes.len() - 1,
            bytes.len()
        ),
        _ => format!("{status} Status"),
    };
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        part.len()
    );
    let _ = stream.write_all(header.as_bytes()).await;
    let _ = stream.write_all(&part[..send]).await;
    if stall {
        std::future::pending::<()>().await;
    }
}

#[tokio::test]
async fn a_failed_download_continues_with_the_next_request() {
    // The connection breaks after 10 bytes of the last file, and then the
    // server refuses it once.
    let fixture = Fixture::start("download-continues", |path, _, earlier| {
        match (path, earlier) {
            (LAST, 0) => Serve::Cut(10),
            (LAST, 1) => Serve::Refuse(403),
            _ => Serve::All,
        }
    })
    .await;
    let first = fixture.download(GTE, "one").await;
    let failed = fixture.end(&first).await;
    assert_eq!(failed.state, "failed");
    let error = failed.error_json.unwrap();
    assert_eq!(error["code"], "download_failed", "{error}");
    assert_eq!(error["details"]["http_status"], 403, "{error}");
    assert_eq!(error["details"]["file"], LAST, "{error}");
    crate::cause_baseline_tests::assert_causes(&error["details"], &["download_refused"]);
    assert_eq!(error["details"]["causes"][0]["values"]["status"], "403");
    crate::cause_baseline_tests::assert_reply("download-refused", json!({"error": error}));
    let mut status = response_result(
        model_status(fixture.state.clone(), json!({"job_id":first})).await,
        "model.status",
    );
    status["job_id"] = json!("<job>");
    crate::cause_baseline_tests::assert_sample(
        "download-refused",
        "model.status",
        json!({"job_id":"<job>"}),
        json!({"result":status}),
    );
    assert_eq!(fs::read(fixture.partial(LAST)).unwrap().len(), 10);

    let again = fixture.download(GTE, "two").await;
    let done = fixture.end(&again).await;
    assert_eq!(done.state, "committed", "{done:?}");
    assert_eq!(fixture.requests_for(LAST), [0, 10, 10]);
    assert_eq!(fs::read(fixture.blob(LAST)).unwrap(), content(LAST));
    // The other files arrived once and were used again.
    let requests = fixture.requests.lock().unwrap().len();
    assert_eq!(requests, 3 + 2);
    assert_eq!(fixture.on_disk(), (3, 0));
    fixture.close().await;
}

/// The same full disk can stop a download and then refuse the record of its
/// failure. The job must still end, or every later request would attach to it.
#[tokio::test]
async fn a_download_failure_the_store_refuses_is_written_later() {
    let fixture = Fixture::start("download-unwritten-failure", |path, _, earlier| {
        match (path, earlier) {
            (LAST, 0) => Serve::Refuse(403),
            _ => Serve::All,
        }
    })
    .await;
    let sql = |sql: &str| {
        let store = fixture.state.store.sqlite();
        store.with_conn(|c| c.execute_batch(sql)).unwrap();
    };
    sql(
        "CREATE TRIGGER disk_full BEFORE UPDATE ON jobs WHEN NEW.state='failed' \
         BEGIN SELECT RAISE(ABORT,'database or disk is full'); END;",
    );
    let job = fixture.download(GTE, "one").await;
    until("the download task to end", || {
        Arc::strong_count(&fixture.state) == 1
    })
    .await;
    let state = || fixture.state.store.get_job(&job).unwrap().unwrap().state;
    retry_unwritten_download_failures(&fixture.state);
    assert!(store::is_download_non_terminal(&state()), "{}", state());
    assert_eq!(fixture.download(GTE, "two").await, job);

    sql("DROP TRIGGER disk_full;");
    retry_unwritten_download_failures(&fixture.state);
    let failed = fixture.end(&job).await;
    assert_eq!(failed.state, "failed");
    assert_eq!(failed.error_json.unwrap()["code"], "download_failed");
    let again = fixture.download(GTE, "three").await;
    assert_ne!(again, job);
    assert_eq!(fixture.end(&again).await.state, "committed");
    fixture.close().await;
}

#[tokio::test]
async fn cancel_deletes_the_partial_file_and_the_files_only_this_job_had_published() {
    let fixture = Fixture::start("download-cancel-files", |path, _, _| match path {
        LAST => Serve::Stall(10),
        _ => Serve::All,
    })
    .await;
    let job = fixture.download(GTE, "one").await;
    until("the last file to begin", || {
        fs::metadata(fixture.partial(LAST)).is_ok_and(|metadata| metadata.len() == 10)
    })
    .await;
    assert_eq!(fixture.on_disk(), (2, 1));
    fixture.cancel(&job).await;
    assert_eq!(fixture.on_disk(), (0, 0));
    fixture.close().await;
}

/// Two models share a file. One download fetches it, the other waits; either
/// can be cancelled without harm to the one that goes on.
#[tokio::test]
async fn two_downloads_of_one_file_fetch_it_once_and_can_be_cancelled_alone() {
    for cancel_first in [true, false] {
        let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let released = release.clone();
        let fixture = Fixture::start("download-shared-file", move |path, _, earlier| {
            match (path, earlier) {
                (LAST, 0) => Serve::Stall(10),
                (LAST, _) => {
                    assert!(released.load(Ordering::Relaxed), "fetched twice at a time");
                    Serve::All
                }
                _ => Serve::All,
            }
        })
        .await;
        let first = fixture.download(GTE, "one").await;
        until("the first download to reach the last file", || {
            fs::metadata(fixture.partial(LAST)).is_ok_and(|metadata| metadata.len() == 10)
        })
        .await;
        let second = fixture.download(QWEN, "two").await;
        // Time enough to look for the file many times.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(fixture.requests_for(LAST), [0]);

        release.store(true, Ordering::Relaxed);
        if cancel_first {
            fixture.cancel(&first).await;
            let done = fixture.end(&second).await;
            assert_eq!(done.state, "committed", "{done:?}");
            assert_eq!(fixture.requests_for(LAST), [0, 10]);
            assert_eq!(fs::read(fixture.blob(LAST)).unwrap(), content(LAST));
        } else {
            fixture.cancel(&second).await;
            assert!(fixture.partial(LAST).exists(), "the first still needs it");
            fixture.cancel(&first).await;
        }
        assert_eq!(fixture.on_disk().1, 0);
        fixture.close().await;
    }
}

#[tokio::test]
async fn asking_again_for_an_installed_model_repairs_a_damaged_file() {
    let fixture = Fixture::start("download-repairs", |_, _, _| Serve::All).await;
    let first = fixture.download(GTE, "one").await;
    assert_eq!(fixture.end(&first).await.state, "committed");
    let fetched = fixture.requests.lock().unwrap().len();

    // The same size, so that only the content tells.
    let mut damaged = content(LAST);
    damaged[7] ^= 1;
    fs::write(fixture.blob(LAST), damaged).unwrap();
    let repair = fixture.download(GTE, "two").await;
    assert_ne!(repair, first);
    assert_eq!(fixture.end(&repair).await.state, "committed");
    assert_eq!(fs::read(fixture.blob(LAST)).unwrap(), content(LAST));
    assert_eq!(fixture.requests_for(LAST), [0, 0]);

    // Nothing is damaged now, so nothing is fetched.
    let checked = fixture.download(GTE, "three").await;
    assert_eq!(fixture.end(&checked).await.state, "committed");
    assert_eq!(fixture.requests.lock().unwrap().len(), fetched + 1);
    fixture.close().await;
}

/// A loaded lane still has its model, but once a repair has deleted the damaged
/// file and failed, the model is no longer installed.
#[tokio::test]
async fn a_warm_lane_refuses_after_a_failed_repair_took_its_install() {
    let fixture = Fixture::start("download-warm-lane", |path, _, earlier| {
        match (path, earlier) {
            (LAST, 1) => Serve::Refuse(403),
            _ => Serve::All,
        }
    })
    .await;
    let state = &fixture.state;
    let first = fixture.download(GTE, "one").await;
    assert_eq!(fixture.end(&first).await.state, "committed");

    let lane = "gte-modernbert-base-metal";
    let seed = crate::tests::catalog_fixture_config("gte-modernbert-base.owned-metal");
    let mut model = crate::tests::catalog_test_model(&fixture.root, &seed);
    Arc::get_mut(&mut model).unwrap().model_id = lane.into();
    // The job is committed a moment before its task registers the lane.
    sync_installed_catalog_slots(state).unwrap();
    set_model_slot_ready(&state.runtime, lane, model, 0.0);
    let (entry, backend) = resolved_catalog_lane(&state.runtime, lane).unwrap();
    let (check, key) = catalog_self_check_key(state, entry, backend).unwrap();
    let generation = catalog_check_generation(state, &check, &key).unwrap();
    assert!(catalog_complete_check(state, &check, generation, "passed", None).unwrap());
    let select = || select_catalog_lane(state, Some(lane), ModelTask::Embed, None, None);
    select().unwrap();

    fs::write(fixture.blob(LAST), b"damaged").unwrap();
    let repair = fixture.download(GTE, "two").await;
    assert_eq!(fixture.end(&repair).await.state, "failed");
    assert_eq!(select().unwrap_err().code, "model_not_installed");
    fixture.close().await;
}

#[tokio::test]
async fn a_model_larger_than_the_free_space_is_refused_before_anything_is_fetched() {
    let mut fixture = Fixture::start("download-no-space", |_, _, _| Serve::All).await;
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut fixture.state).unwrap().runtime).unwrap();
    for entry in &mut runtime.release_catalog.models {
        for file in &mut entry.files {
            file.size_bytes = 1 << 52;
        }
    }
    let job = fixture.download(GTE, "one").await;
    let failed = fixture.end(&job).await;
    let error = failed.error_json.unwrap();
    assert_eq!(error["code"], "download_failed", "{error}");
    assert_eq!(error["details"]["reason"], "storage_full", "{error}");
    crate::cause_baseline_tests::assert_causes(&error["details"], &["no_room_for_model"]);
    assert!(error["message"].as_str().unwrap().contains(" GB"));
    assert!(fixture.requests.lock().unwrap().is_empty());
    assert_eq!(fixture.on_disk().1, 0);
    fixture.close().await;
}

#[tokio::test]
async fn a_network_error_names_the_file_the_server_and_the_cause() {
    let mut fixture = Fixture::start("download-cause", |_, _, _| Serve::All).await;
    // A socket that never listens refuses connections, and keeps its port from the
    // servers of other tests.
    let closed = tokio::net::TcpSocket::new_v4().unwrap();
    closed.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = closed.local_addr().unwrap();
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut fixture.state).unwrap().runtime).unwrap();
    runtime.hf_endpoint = format!("http://{address}");
    let job = fixture.download(GTE, "one").await;
    let error = fixture.end(&job).await.error_json.unwrap();
    assert_eq!(error["details"]["reason"], "network", "{error}");
    crate::cause_baseline_tests::assert_causes(&error["details"], &["download_lost_connection"]);
    let file = error["details"]["file"].as_str().unwrap();
    let message = error["message"].as_str().unwrap();
    for part in [file, "127.0.0.1", "refused"] {
        assert!(message.contains(part), "{part} missing in: {message}");
    }
    assert_eq!(fixture.on_disk().1, 0, "no empty partial file");
    fixture.close().await;
}

#[tokio::test]
async fn download_reports_an_untrusted_server_certificate() {
    use rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer};
    let cert = CertificateDer::from(
        include_bytes!("../tests/fixtures/causes-tls/untrusted-cert.der").as_slice(),
    );
    let key = PrivatePkcs8KeyDer::from(
        include_bytes!("../tests/fixtures/causes-tls/fixture-key.der").as_slice(),
    );
    crate::tls::install_default_crypto_provider();
    let config = Arc::new(
        rustls::ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(vec![cert], key.into())
            .unwrap(),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut fixture = Fixture::start("untrusted-certificate", |_, _, _| Serve::All).await;
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut fixture.state).unwrap().runtime).unwrap();
    runtime.hf_endpoint = format!("https://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            let config = config.clone();
            tokio::task::spawn_blocking(move || {
                let mut stream = stream.into_std().unwrap();
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut server = rustls::ServerConnection::new(config).unwrap();
                // The client must end the handshake before it makes an HTTP request.
                server.complete_io(&mut stream).unwrap_err();
            })
            .await
            .unwrap();
        }
    });
    // Print the original error chain when investigating changes to the HTTP
    // client's TLS errors.
    if std::env::var_os("SYNAPSE_TRACE_TEST_TLS").is_some() {
        let client = crate::catalog::download_client::build().unwrap();
        let url = &fixture.state.runtime.hf_endpoint;
        let error = client.get(url).send().await.unwrap_err();
        eprintln!(
            "cortexkit-tls: {:?}; connect: {}",
            cortexkit_tls::fault(&error),
            error.is_connect()
        );
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&error);
        while let Some(error) = source {
            eprintln!("TLS source: {error:?}; display: {error}");
            if let Some(io) = error.downcast_ref::<std::io::Error>() {
                eprintln!("TLS I/O inner: {:?}", io.get_ref());
            }
            source = error.source();
        }
    }
    let job = fixture.download(GTE, "untrusted").await;
    fixture.end(&job).await;
    let status = response_result(
        model_status(fixture.state.clone(), json!({"job_id":job})).await,
        "model.status",
    );
    assert_eq!(status["state"], "failed");
    let error = &status["error"];
    assert_eq!(error["details"]["reason"], "network");
    let message = error["message"].as_str().unwrap();
    assert!(
        message.contains("UnknownIssuer") || message.contains("doesn't trust the certificate"),
        "{error}"
    );
    crate::cause_baseline_tests::assert_causes(
        &error["details"],
        &["download_certificate_refused"],
    );
    server.abort();
    assert!(server.await.unwrap_err().is_cancelled());
    fixture.close().await;
}

/// The hourly sweep deletes what nobody asked for in a week, and nothing that
/// another program put into the same folder.
#[tokio::test]
async fn the_sweep_deletes_the_files_of_a_failed_download_after_a_week() {
    let fixture = Fixture::start("download-sweep", |path, _, earlier| match (path, earlier) {
        (LAST, 0) => Serve::Cut(10),
        (LAST, _) => Serve::Refuse(404),
        _ => Serve::All,
    })
    .await;
    let job = fixture.download(GTE, "one").await;
    assert_eq!(fixture.end(&job).await.state, "failed");
    let foreign = fixture.root.join("cache/blobs").join("f".repeat(64));
    fs::write(&foreign, b"another program's file").unwrap();
    let before = fixture.on_disk();
    assert_eq!(before.1, 1);
    until("the job's task to end", || {
        Arc::strong_count(&fixture.state) == 1
    })
    .await;
    sweep_abandoned_downloads(&fixture.state);
    assert_eq!(fixture.on_disk(), before);

    let week = Duration::from_millis(store::ABANDONED_DOWNLOAD_TTL_MS);
    let old = SystemTime::now() - week - Duration::from_secs(1);
    let partial = fs::File::options()
        .write(true)
        .open(fixture.partial(LAST))
        .unwrap();
    partial.set_modified(old).unwrap();
    drop(partial);
    fixture
        .state
        .store
        .sqlite()
        .with_conn_fenced(|tx| {
            tx.execute(
                "UPDATE jobs SET terminal_at_ms = terminal_at_ms - ?1",
                [week.as_millis() as i64],
            )
        })
        .unwrap();
    sweep_abandoned_downloads(&fixture.state);
    assert_eq!(fixture.on_disk(), (1, 0));
    assert!(foreign.exists());
    fixture.close().await;
}
