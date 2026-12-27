//! Brings one file into its partial download over any number of connections.
//!
//! The partial file is the only state: a connection that ends early, a closed
//! laptop or a restart of the engine costs nothing but the bytes that were
//! still on their way.

use super::*;
use std::{error::Error, future::Future, io::Seek};
use synapse_core::PartialDownload;

/// Tries in a row that brought no new byte before a download gives up.
const FRUITLESS_TRIES: u32 = 10;
/// The longest wait a server can ask for with `Retry-After`.
const RETRY_AFTER_LIMIT: Duration = Duration::from_secs(5 * 60);

/// How long a download waits. Only tests use other values than the default.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Timing {
    /// A connection on which no byte arrives for this long has failed.
    pub(crate) idle: Duration,
    /// The first pause before another try. It doubles with every try that
    /// brings nothing, up to 15 times this value.
    pub(crate) first_pause: Duration,
    /// How often a download looks whether it was cancelled, or whether the
    /// download it waits for has let go of their common file.
    pub(crate) look: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            idle: Duration::from_secs(60),
            first_pause: Duration::from_secs(2),
            look: Duration::from_secs(1),
        }
    }
}

impl Timing {
    /// The production timing, or in a test build the one a test asked for with
    /// `SYNAPSE_TEST_DOWNLOAD_IDLE_MS`, so that it needn't wait for minutes.
    pub(crate) fn from_env() -> Self {
        #[cfg(feature = "test-support")]
        if let Some(idle) = env::var("SYNAPSE_TEST_DOWNLOAD_IDLE_MS")
            .ok()
            .and_then(|value| value.parse().ok())
        {
            return Self {
                idle: Duration::from_millis(idle),
                first_pause: Duration::from_millis(2),
                look: Duration::from_millis(20),
            };
        }
        Self::default()
    }

    fn pause(self, fruitless: u32, retry_after: Option<Duration>) -> Duration {
        let doubled = 1u32 << fruitless.saturating_sub(1).min(4);
        (self.first_pause * doubled.min(15)).max(retry_after.unwrap_or_default())
    }
}

/// Where the bytes of one file come from.
pub(crate) trait Source: Sync {
    type Body: Body;
    /// Asks for the file from `offset` on. The error names the cause.
    fn open(
        &self,
        offset: u64,
    ) -> impl Future<Output = Result<Reply<Self::Body>, FetchError>> + Send;
}

pub(crate) trait Body: Send {
    fn chunk(&mut self) -> impl Future<Output = Result<Option<Vec<u8>>, String>> + Send;
}

pub(crate) struct Reply<B> {
    pub(crate) status: u16,
    /// The first byte a partial reply contains, from its `Content-Range`.
    pub(crate) range_start: Option<u64>,
    pub(crate) retry_after: Option<Duration>,
    pub(crate) body: B,
}

pub(crate) struct HttpSource<'a> {
    pub(crate) client: &'a reqwest::Client,
    pub(crate) url: &'a str,
}

impl Source for HttpSource<'_> {
    type Body = reqwest::Response;

    async fn open(&self, offset: u64) -> Result<Reply<Self::Body>, FetchError> {
        use reqwest::header::{CONTENT_RANGE, RANGE, RETRY_AFTER};
        let mut request = self.client.get(self.url);
        if offset > 0 {
            request = request.header(RANGE, format!("bytes={offset}-"));
        }
        let response = request.send().await.map_err(|error| {
            let root = root_error(&error);
            let message = innermost(root);
            match cortexkit_tls::fault(&error) {
                cortexkit_tls::Fault::Untrusted if has_unknown_issuer(&error) => {
                    FetchError::Certificate(message)
                }
                cortexkit_tls::Fault::Other if error.is_connect() || error.is_timeout() => {
                    FetchError::Network(message)
                }
                _ => FetchError::OtherTransport(message),
            }
        })?;
        let header = |name| {
            response
                .headers()
                .get(name)
                .and_then(|value| value.to_str().ok())
        };
        Ok(Reply {
            status: response.status().as_u16(),
            range_start: header(CONTENT_RANGE).and_then(content_range_start),
            // The form with a date is rare; without it the normal pause applies.
            retry_after: header(RETRY_AFTER)
                .and_then(|value| value.trim().parse().ok())
                .map(Duration::from_secs),
            body: response,
        })
    }
}

impl Body for reqwest::Response {
    async fn chunk(&mut self) -> Result<Option<Vec<u8>>, String> {
        reqwest::Response::chunk(self)
            .await
            .map(|chunk| chunk.map(Into::into))
            .map_err(|error| innermost(&error))
    }
}

/// The first byte of `bytes <first>-<last>/<size>`.
fn content_range_start(value: &str) -> Option<u64> {
    value
        .trim()
        .strip_prefix("bytes")?
        .trim_start()
        .split_once('-')?
        .0
        .parse()
        .ok()
}

/// The last error in a chain. The outer ones only say that a request failed;
/// the innermost says why: a name that can't be resolved, a refused
/// connection, a certificate that isn't trusted.
pub(crate) fn innermost(error: &(dyn Error + 'static)) -> String {
    let error = root_error(error);
    if is_unknown_issuer(error) {
        return "this computer doesn't trust the certificate that the connection came with. \
                If a company network or an antivirus program inspects connections here, its \
                certificate must be on this computer's list of trusted certificates"
            .into();
    }
    error.to_string()
}

fn root_error<'a>(mut error: &'a (dyn Error + 'static)) -> &'a (dyn Error + 'static) {
    while let Some(source) = error.source() {
        error = source;
    }
    error
}

/// A TLS error reaches us inside an I/O error, which isn't a step in the chain.
fn is_unknown_issuer(error: &(dyn Error + 'static)) -> bool {
    error
        .downcast_ref::<std::io::Error>()
        .and_then(std::io::Error::get_ref)
        .and_then(|inner| inner.downcast_ref::<rustls::Error>())
        == Some(&rustls::Error::InvalidCertificate(
            rustls::CertificateError::UnknownIssuer,
        ))
}

/// Only an unknown issuer calls for adding a trusted certificate. Other
/// certificate failures have different remedies, even if TLS calls them untrusted.
fn has_unknown_issuer(mut error: &(dyn Error + 'static)) -> bool {
    loop {
        if error.downcast_ref::<rustls::Error>()
            == Some(&rustls::Error::InvalidCertificate(
                rustls::CertificateError::UnknownIssuer,
            ))
        {
            return true;
        }
        // An I/O error's `source` skips the error it wraps. Reqwest can
        // nest two I/O errors around the Rustls certificate error.
        let next = match error.downcast_ref::<std::io::Error>() {
            Some(io) => io.get_ref().map(|inner| inner as &(dyn Error + 'static)),
            None => error.source(),
        };
        let Some(source) = next else {
            return false;
        };
        error = source;
    }
}

/// The partial file, open for writing at its end, with the hash of its content.
pub(crate) struct PartialFile {
    file: fs::File,
    hasher: Sha256,
    len: u64,
    claim: PartialDownload,
}

impl PartialFile {
    /// Opens the claimed partial file or creates it. Its content isn't read
    /// yet, so nothing may be appended before [`Self::resume`].
    pub(crate) fn open(claim: PartialDownload) -> std::io::Result<Self> {
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(claim.path())?;
        // Partial files nobody has asked for in a week are deleted by age.
        let _ = file.set_modified(SystemTime::now());
        Ok(Self {
            file,
            hasher: Sha256::new(),
            len: 0,
            claim,
        })
    }

    /// Hashes what an earlier download left, and starts over if that is more
    /// than the whole file has.
    pub(crate) fn resume(mut self, size: u64) -> std::io::Result<Self> {
        let mut buffer = vec![0_u8; 1 << 20];
        loop {
            let read = self.file.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            self.hasher.update(&buffer[..read]);
            self.len += read as u64;
        }
        if self.len > size {
            self.restart()?;
        }
        Ok(self)
    }

    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    fn restart(&mut self) -> std::io::Result<()> {
        self.file.set_len(0)?;
        self.file.rewind()?;
        self.hasher = Sha256::new();
        self.len = 0;
        Ok(())
    }

    fn append(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.file.write_all(bytes)?;
        self.hasher.update(bytes);
        self.len += bytes.len() as u64;
        Ok(())
    }

    /// Writes everything to the disk and closes the file. Returns the claim,
    /// which still protects the path, and the SHA-256 of the content.
    pub(crate) fn finish(self) -> std::io::Result<(PartialDownload, String)> {
        self.file.sync_all()?;
        Ok((self.claim, hex::encode(self.hasher.finalize())))
    }

    /// Deletes the file before another download can claim it.
    fn discard(self) {
        let Self { file, claim, .. } = self;
        drop(file);
        discard_partial(claim);
    }

    /// Leaves the bytes for the next download, but no empty file.
    fn leave(self) {
        if self.len == 0 {
            self.discard();
        }
    }
}

pub(crate) fn discard_partial(claim: PartialDownload) {
    if let Err(error) = fs::remove_file(claim.path()) {
        if error.kind() != std::io::ErrorKind::NotFound {
            tracing::warn!(path = %claim.path().display(), %error,
                "could not delete a partial download");
        }
    }
}

#[derive(Debug)]
pub(crate) enum FetchError {
    /// The server refused, or kept answering with this status.
    Status(u16),
    /// No connection, or none that brought the rest of the file.
    Network(String),
    /// The peer's certificate was not signed by a trusted authority.
    Certificate(String),
    /// The client couldn't get a reply, but the error does not prove a lost connection.
    OtherTransport(String),
    /// The connection worked, but the reply did not contain the requested range.
    UnexpectedReply(String),
    /// The server sent more than the file may have, `received` bytes so far.
    TooLong { received: u64 },
    /// The partial file could not be read or written.
    Disk(std::io::Error),
}

/// What ended one connection before the file was complete.
enum Interruption {
    Retry(FetchError, Option<Duration>),
    /// The server can't continue where the partial file ends.
    StartOver,
    Final(FetchError),
}

/// Appends to `partial` until it has `size` bytes. `progress` gets the most
/// bytes the file has had so far, also when a server makes it start over.
pub(crate) async fn fetch<S: Source>(
    source: &S,
    mut partial: PartialFile,
    size: u64,
    timing: Timing,
    progress: impl Fn(u64) + Send + Sync,
) -> Result<PartialFile, FetchError> {
    let mut most = partial.len();
    let mut fruitless = 0;
    progress(most);
    while partial.len() < size {
        let before = most;
        let interruption;
        (partial, interruption) = read_once(source, partial, size, timing, &mut |len| {
            if len > most {
                most = len;
                progress(most);
            }
        })
        .await?;
        let Some(interruption) = interruption else {
            break;
        };
        fruitless = if most > before { 0 } else { fruitless + 1 };
        match interruption {
            Interruption::StartOver => {
                partial = on_disk(partial, PartialFile::restart).await?;
                if fruitless >= FRUITLESS_TRIES {
                    partial.leave();
                    return Err(FetchError::UnexpectedReply(
                        "the server does not send the requested part of the file".into(),
                    ));
                }
            }
            Interruption::Retry(error, retry_after) => {
                if fruitless >= FRUITLESS_TRIES {
                    partial.leave();
                    return Err(error);
                }
                tokio::time::sleep(timing.pause(fruitless, retry_after)).await;
            }
            Interruption::Final(error @ FetchError::TooLong { .. }) => {
                partial.discard();
                return Err(error);
            }
            Interruption::Final(error) => {
                partial.leave();
                return Err(error);
            }
        }
    }
    Ok(partial)
}

/// Reads one reply to its end, or to the first thing that goes wrong. Only an
/// error of the disk is an `Err`: the partial file is closed then.
async fn read_once<S: Source>(
    source: &S,
    mut partial: PartialFile,
    size: u64,
    timing: Timing,
    received: &mut (impl FnMut(u64) + Send),
) -> Result<(PartialFile, Option<Interruption>), FetchError> {
    let idle = || format!("no data arrived for {} seconds", timing.idle.as_secs());
    let offset = partial.len();
    let retry = |cause| Interruption::Retry(FetchError::Network(cause), None);
    let mut reply = match tokio::time::timeout(timing.idle, source.open(offset)).await {
        Ok(Ok(reply)) => reply,
        Ok(Err(error)) => return Ok((partial, Some(Interruption::Retry(error, None)))),
        Err(_) => return Ok((partial, Some(retry(idle())))),
    };
    match reply.status {
        206 if reply.range_start == Some(offset) => {}
        206 | 416 if offset > 0 => return Ok((partial, Some(Interruption::StartOver))),
        206 => {
            let cause = "the server sent another part of the file than requested";
            return Ok((
                partial,
                Some(Interruption::Retry(
                    FetchError::UnexpectedReply(cause.into()),
                    None,
                )),
            ));
        }
        // The whole file, whatever part was requested.
        200 => partial = on_disk(partial, PartialFile::restart).await?,
        status @ (408 | 429 | 500..=599) => {
            let wait = reply.retry_after.map(|wait| wait.min(RETRY_AFTER_LIMIT));
            let interruption = Interruption::Retry(FetchError::Status(status), wait);
            return Ok((partial, Some(interruption)));
        }
        status => {
            let interruption = Interruption::Final(FetchError::Status(status));
            return Ok((partial, Some(interruption)));
        }
    }
    while partial.len() < size {
        let chunk = match tokio::time::timeout(timing.idle, reply.body.chunk()).await {
            Ok(Ok(Some(chunk))) => chunk,
            Ok(Ok(None)) => {
                let cause = format!(
                    "the connection closed after {} of {size} bytes",
                    partial.len()
                );
                return Ok((partial, Some(retry(cause))));
            }
            Ok(Err(cause)) => return Ok((partial, Some(retry(cause)))),
            Err(_) => return Ok((partial, Some(retry(idle())))),
        };
        // Refuse an oversized body before the chunk that passes the pinned size
        // is written, so a wrong or endless reply can't fill the disk.
        let total = partial.len().saturating_add(chunk.len() as u64);
        if total > size {
            let error = FetchError::TooLong { received: total };
            return Ok((partial, Some(Interruption::Final(error))));
        }
        partial = on_disk(partial, move |partial| partial.append(&chunk)).await?;
        received(partial.len());
    }
    Ok((partial, None))
}

/// Runs a file operation off the async threads. The partial file moves along,
/// so its claim outlives the operation even if the download is dropped here.
async fn on_disk(
    mut partial: PartialFile,
    work: impl FnOnce(&mut PartialFile) -> std::io::Result<()> + Send + 'static,
) -> Result<PartialFile, FetchError> {
    tokio::task::spawn_blocking(move || match work(&mut partial) {
        Ok(()) => Ok(partial),
        Err(error) => {
            partial.leave();
            Err(FetchError::Disk(error))
        }
    })
    .await
    .unwrap_or_else(|error| Err(FetchError::Disk(std::io::Error::other(error))))
}

#[cfg(test)]
#[path = "catalog_fetch_tests.rs"]
mod tests;
