//! The clock is paused in these tests: pauses and idle timeouts pass at once,
//! and their exact length can be read from it.

use super::*;
use std::sync::Mutex as StdMutex;
use tempfile::TempDir;
use tokio::time::Instant;

const FILE: &[u8] = b"0123456789abcdefghij";

/// What the server does with one request.
#[derive(Clone)]
enum Step {
    /// Sends the file from `start` (the status is 206) or whole (200), up to
    /// `end`, and then closes or stalls the connection.
    Send {
        start: Option<u64>,
        end: usize,
        stall: bool,
    },
    Status(u16, Option<u64>),
    NoConnection,
}

fn send(start: Option<u64>, end: usize) -> Step {
    Step::Send {
        start,
        end,
        stall: false,
    }
}

struct Script {
    steps: StdMutex<VecDeque<Step>>,
    /// The offset and the time of every request.
    requests: StdMutex<Vec<(u64, Instant)>>,
}

impl Script {
    fn new(steps: impl IntoIterator<Item = Step>) -> Self {
        Self {
            steps: StdMutex::new(steps.into_iter().collect()),
            requests: StdMutex::new(Vec::new()),
        }
    }

    fn offsets(&self) -> Vec<u64> {
        let requests = self.requests.lock().unwrap();
        requests.iter().map(|(offset, _)| *offset).collect()
    }

    /// Seconds between the requests.
    fn pauses(&self) -> Vec<u64> {
        let requests = self.requests.lock().unwrap();
        requests
            .windows(2)
            .map(|pair| (pair[1].1 - pair[0].1).as_secs())
            .collect()
    }
}

struct ScriptBody {
    chunks: VecDeque<Vec<u8>>,
    stall: bool,
}

impl Source for Script {
    type Body = ScriptBody;

    async fn open(&self, offset: u64) -> Result<Reply<ScriptBody>, FetchError> {
        self.requests.lock().unwrap().push((offset, Instant::now()));
        let step = self.steps.lock().unwrap().pop_front();
        let reply = |status, range_start, retry_after, body: &[u8], stall| {
            Ok(Reply {
                status,
                range_start,
                retry_after,
                body: ScriptBody {
                    chunks: body.chunks(3).map(<[u8]>::to_vec).collect(),
                    stall,
                },
            })
        };
        match step.expect("no further request was expected") {
            Step::Send { start, end, stall } => {
                let from = start.unwrap_or(0) as usize;
                let status = if start.is_some() { 206 } else { 200 };
                reply(status, start, None, &FILE[from..end], stall)
            }
            Step::Status(status, wait) => {
                reply(status, None, wait.map(Duration::from_secs), b"", false)
            }
            Step::NoConnection => Err(FetchError::Network("connection refused".into())),
        }
    }
}

impl Body for ScriptBody {
    async fn chunk(&mut self) -> Result<Option<Vec<u8>>, String> {
        match self.chunks.pop_front() {
            Some(chunk) => Ok(Some(chunk)),
            None if self.stall => std::future::pending().await,
            None => Ok(None),
        }
    }
}

/// Runs a fetch over a partial file that already has `existing`. Returns its
/// result with the content the partial file has afterwards.
async fn run(
    script: &Script,
    existing: &[u8],
) -> (TempDir, Result<String, FetchError>, Option<Vec<u8>>) {
    let root = tempfile::tempdir().unwrap();
    let cache = ModelCache::new(root.path());
    let digest = sha256_hex(FILE);
    let claim = cache.claim_partial(&digest).unwrap().unwrap();
    if !existing.is_empty() {
        fs::write(claim.path(), existing).unwrap();
    }
    let size = FILE.len() as u64;
    let partial = PartialFile::open(claim).unwrap().resume(size).unwrap();
    let reported = StdMutex::new(Vec::new());
    let result = fetch(script, partial, size, Timing::default(), |len| {
        reported.lock().unwrap().push(len);
    })
    .await
    .map(|partial| partial.finish().unwrap().1);
    assert!(reported.lock().unwrap().is_sorted(), "{reported:?}");
    assert!(
        cache.claim_partial(&digest).unwrap().is_some(),
        "the claim must be free again"
    );
    let content = fs::read(cache.partial_path(&digest)).ok();
    (root, result, content)
}

#[tokio::test(start_paused = true)]
async fn a_dropped_connection_continues_where_the_file_ends() {
    // An earlier download left 4 bytes. The first connection brings 6 more and
    // then sends nothing, the second breaks off, the third finishes.
    let script = Script::new([
        Step::Send {
            start: Some(4),
            end: 10,
            stall: true,
        },
        send(Some(10), 13),
        send(Some(13), 20),
    ]);
    let (_root, result, content) = run(&script, &FILE[..4]).await;
    assert_eq!(result.unwrap(), sha256_hex(FILE));
    assert_eq!(content.unwrap(), FILE);
    assert_eq!(script.offsets(), [4, 10, 13]);
    // The first pause follows 60 seconds without data.
    assert_eq!(script.pauses(), [62, 2]);
}

#[tokio::test(start_paused = true)]
async fn a_finished_partial_file_needs_no_request() {
    let script = Script::new([]);
    let (_root, result, _) = run(&script, FILE).await;
    assert_eq!(result.unwrap(), sha256_hex(FILE));
}

#[tokio::test(start_paused = true)]
async fn a_server_that_cannot_continue_makes_the_file_start_over() {
    let whole = || send(None, 20);
    for steps in [
        // The whole file instead of the part.
        vec![whole()],
        // Another part than requested, once too early and once too late.
        vec![send(Some(2), 20), whole()],
        vec![send(Some(9), 20), whole()],
        // The server says that it has no such part.
        vec![Step::Status(416, None), whole()],
    ] {
        let requests = steps.len();
        let script = Script::new(steps);
        let (_root, result, _) = run(&script, b"wrong").await;
        assert_eq!(result.unwrap(), sha256_hex(FILE));
        assert_eq!(script.offsets(), [5, 0][..requests]);
    }
}

#[tokio::test(start_paused = true)]
async fn it_waits_longer_and_longer_and_gives_up_after_ten_tries_without_a_byte() {
    let script = Script::new([
        Step::NoConnection,
        Step::Status(503, None),
        Step::Status(408, None),
        // One new byte, and the count starts again.
        send(None, 1),
        Step::Status(500, None),
        Step::Status(429, None),
        Step::NoConnection,
        Step::NoConnection,
        Step::NoConnection,
        Step::NoConnection,
        Step::NoConnection,
        Step::NoConnection,
        Step::NoConnection,
        Step::Status(502, None),
    ]);
    let (_root, result, content) = run(&script, b"").await;
    assert!(matches!(result, Err(FetchError::Status(502))), "{result:?}");
    assert_eq!(content.unwrap(), b"0", "the byte that arrived stays");
    assert_eq!(
        script.pauses(),
        [2, 4, 8, 2, 2, 4, 8, 16, 30, 30, 30, 30, 30]
    );
}

#[tokio::test(start_paused = true)]
async fn it_waits_as_long_as_the_server_asks_but_at_most_five_minutes() {
    let script = Script::new([
        Step::Status(429, Some(90)),
        Step::Status(503, Some(100_000)),
        Step::Status(503, Some(1)),
        send(None, 20),
    ]);
    let (_root, result, _) = run(&script, b"").await;
    result.unwrap();
    assert_eq!(script.pauses(), [90, 300, 8]);
}

#[tokio::test(start_paused = true)]
async fn a_refusal_ends_the_download_at_once_and_leaves_no_empty_file() {
    let script = Script::new([Step::Status(404, None)]);
    let (_root, result, content) = run(&script, b"").await;
    assert!(matches!(result, Err(FetchError::Status(404))), "{result:?}");
    assert_eq!(content, None);
}

#[test]
fn content_ranges_are_read_strictly() {
    assert_eq!(content_range_start("bytes 7-19/20"), Some(7));
    assert_eq!(content_range_start("bytes 0-19/*"), Some(0));
    for other in ["bytes */20", "7-19/20", "bytes", "bytes x-19/20"] {
        assert_eq!(content_range_start(other), None, "{other}");
    }
}

#[test]
fn an_untrusted_certificate_is_explained_in_plain_words() {
    let tls = |error| std::io::Error::new(std::io::ErrorKind::InvalidData, error);
    let unknown = rustls::Error::InvalidCertificate(rustls::CertificateError::UnknownIssuer);
    let message = innermost(&tls(unknown));
    assert!(
        message.contains("doesn't trust the certificate"),
        "{message}"
    );
    // Any other fault of a certificate has nothing to do with this computer's list.
    let expired = rustls::Error::InvalidCertificate(rustls::CertificateError::Expired);
    let message = innermost(&tls(expired));
    assert!(!message.contains("doesn't trust"), "{message}");
}
