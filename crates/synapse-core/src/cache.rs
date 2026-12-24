use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use cortexkit_lease::{FileLeaseStore, LeaseHandle, LeaseKey, LeaseStore};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

mod partial;
pub use partial::PartialDownload;

use crate::{SanitizedTokenizer, TokenizationError, TokenizerConfig};

const CACHE_MODULE_ID: &str = "models-cache";
const CACHE_LEASE_BACKEND: &str = "file";
const TMP_DIR: &str = "tmp";
const INGEST_TEMP_PREFIX: &str = "ingest-";
/// Start of the names of the packages the engine converts in the cache root
/// before it hands them over with [`ModelCache::ingest_owned`].
pub const CONVERSION_TEMP_PREFIX: &str = "catalog-convert-";
const TMP_CLEANUP_MIN_AGE: Duration = Duration::from_secs(24 * 60 * 60);
const BLOBS_DIR: &str = "blobs";
const META_DIR: &str = "meta";

#[derive(Debug, Error)]
pub enum ModelCacheError {
    #[error("cache io while {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("cache json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("cache lease: {0}")]
    Lease(#[from] cortexkit_lease::LeaseError),
    #[error("cache download {url}: {message}")]
    Download { url: String, message: String },
    #[error("artifact_invalid: {0}")]
    ArtifactInvalid(String),
    #[error("cache source must be file://, http://, or https://, got {0}")]
    InvalidSource(String),
    #[error("cache digest {0} is not present")]
    NotFound(String),
    #[error("tokenizer sanitization: {0}")]
    Tokenizer(#[from] TokenizationError),
}

impl ModelCacheError {
    /// Whether the drive holding the cache ran out of space.
    #[must_use]
    pub fn is_storage_full(&self) -> bool {
        matches!(self, Self::Io { source, .. } if crate::is_storage_full(source))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheValidationState {
    Valid,
    Invalid,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheTombstone {
    pub marked_ms: u64,
    pub marked_by: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCacheMeta {
    pub digest: String,
    pub source_url: String,
    pub format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sanitized_tokenizer_digest: Option<String>,
    pub validation_state: CacheValidationState,
    #[serde(default)]
    pub pins: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tombstone: Option<CacheTombstone>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelCacheIngest {
    pub source_url: String,
    pub expected_digest: Option<String>,
    pub format: String,
    pub tokenizer_path: Option<PathBuf>,
    pub pin_module_id: Option<String>,
}

/// A finished file that the caller owns and hands over to the cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedCacheFile<'a> {
    pub path: &'a Path,
    /// SHA-256 of the file. The caller has computed it from the bytes it wrote,
    /// so the cache does not read a model of several gigabytes once more.
    pub digest: &'a str,
    /// Where the bytes came from, kept in the cache metadata.
    pub source_url: String,
    pub format: String,
}

/// Deletes a temporary file when it goes out of scope. After the file has been
/// renamed there is nothing left at its path, so the deletion does nothing.
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state")]
pub enum CacheGcOutcome {
    Deleted {
        digest: String,
    },
    Marked {
        digest: String,
        delete_after_ms: u64,
    },
    Kept {
        digest: String,
        reason: String,
    },
}

#[derive(Debug)]
pub struct ModelCacheReadGuard {
    blob_path: PathBuf,
    _lease: Box<dyn LeaseHandle>,
}

impl ModelCacheReadGuard {
    #[must_use]
    pub fn blob_path(&self) -> &Path {
        &self.blob_path
    }
}

pub struct ModelCache {
    root: PathBuf,
    leases: FileLeaseStore,
}

impl ModelCache {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let leases = FileLeaseStore::new(root.join("leases"));
        Self { root, leases }
    }

    pub fn default_root() -> Result<PathBuf, ModelCacheError> {
        crate::resolve_data_root_from_process(crate::DataRoot::ModelCache)
            .map_err(|error| ModelCacheError::InvalidSource(error.to_string()))
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    #[must_use]
    pub fn blob_path(&self, digest: &str) -> PathBuf {
        self.root.join(BLOBS_DIR).join(digest_file_name(digest))
    }

    #[must_use]
    pub fn meta_path(&self, digest: &str) -> PathBuf {
        self.root
            .join(META_DIR)
            .join(format!("{}.json", digest_file_name(digest)))
    }

    pub fn acquire_read(&self, digest: &str) -> Result<ModelCacheReadGuard, ModelCacheError> {
        self.ensure_layout()?;
        let normalized = normalize_digest(digest)?;
        let lease = self.leases.acquire_shared(&lease_key(&normalized))?;
        Ok(ModelCacheReadGuard {
            blob_path: self.blob_path(&normalized),
            _lease: lease,
        })
    }

    pub fn ingest(&self, request: ModelCacheIngest) -> Result<ModelCacheMeta, ModelCacheError> {
        self.ingest_with_duplicate_cleanup_hook(request, |_| {})
    }

    fn ingest_with_duplicate_cleanup_hook<F>(
        &self,
        request: ModelCacheIngest,
        before_duplicate_cleanup: F,
    ) -> Result<ModelCacheMeta, ModelCacheError>
    where
        F: FnOnce(&Path),
    {
        self.ensure_layout()?;
        self.cleanup_tmp()?;
        let (temp, output) = self.create_ingest_temp()?;
        let actual_hex = self.write_source_to_temp(&request.source_url, &temp.0, output)?;
        let actual_digest = format!("sha256:{actual_hex}");
        if let Some(expected) = request.expected_digest.as_deref() {
            let expected = normalize_digest(expected)?;
            if expected != actual_digest {
                return Err(ModelCacheError::ArtifactInvalid(format!(
                    "digest mismatch for {}: expected {expected}, got {actual_digest}",
                    request.source_url
                )));
            }
        }

        let sanitized_tokenizer_digest = request
            .tokenizer_path
            .as_deref()
            .map(|path| {
                SanitizedTokenizer::from_file(
                    path,
                    TokenizerConfig {
                        max_tokens: usize::MAX,
                    },
                )
                .map(|tokenizer| format!("sha256:{}", tokenizer.sanitized_sha256()))
            })
            .transpose()?;

        self.publish_blob(&temp.0, &actual_digest, before_duplicate_cleanup)?;
        self.record_blob(
            actual_digest,
            request.source_url,
            request.format,
            sanitized_tokenizer_digest,
            request.pin_module_id,
        )
    }

    /// Takes over a finished file by moving it into place, so that a model
    /// needs its size on the disk only once. A file on another drive is copied
    /// and then deleted. After an error the file is still at its old path.
    pub fn ingest_owned(
        &self,
        file: OwnedCacheFile<'_>,
    ) -> Result<ModelCacheMeta, ModelCacheError> {
        self.ensure_layout()?;
        let digest = normalize_digest(file.digest)?;
        match self.publish_blob(file.path, &digest, |_| {}) {
            Err(ModelCacheError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::CrossesDevices =>
            {
                let (temp, output) = self.create_ingest_temp()?;
                let mut input = open_source(file.path)?;
                let copied = fill_temp(&mut input, output, &temp.0)?;
                if format!("sha256:{copied}") != digest {
                    return Err(ModelCacheError::ArtifactInvalid(format!(
                        "digest mismatch for {}: expected {digest}, got sha256:{copied}",
                        file.path.display()
                    )));
                }
                self.publish_blob(&temp.0, &digest, |_| {})?;
                remove_file_if_absent(file.path, "remove ingested source")?;
            }
            published => published?,
        }
        self.record_blob(digest, file.source_url, file.format, None, None)
    }

    /// Moves verified bytes to the blob path. An existing blob with the right
    /// content stays, because an engine may have it open. One with other
    /// content, or one that can't be read, is damaged and is replaced: nothing
    /// else would ever repair a file that only its name vouches for.
    fn publish_blob(
        &self,
        verified: &Path,
        digest: &str,
        before_duplicate_cleanup: impl FnOnce(&Path),
    ) -> Result<(), ModelCacheError> {
        let blob_path = self.blob_path(digest);
        if hash_file(&blob_path).is_ok_and(|actual| format!("sha256:{actual}") == digest) {
            before_duplicate_cleanup(verified);
            return remove_file_if_absent(verified, "remove duplicate temp blob");
        }
        fs::rename(verified, &blob_path).map_err(|source| ModelCacheError::Io {
            action: "publish blob",
            path: blob_path.display().to_string(),
            source,
        })?;
        sync_parent(&blob_path);
        Ok(())
    }

    fn record_blob(
        &self,
        actual_digest: String,
        source_url: String,
        format: String,
        sanitized_tokenizer_digest: Option<String>,
        pin_module_id: Option<String>,
    ) -> Result<ModelCacheMeta, ModelCacheError> {
        let mut meta = match self.read_meta(&actual_digest) {
            Ok(mut existing) => {
                existing.source_url = source_url;
                existing.format = format;
                existing.sanitized_tokenizer_digest = sanitized_tokenizer_digest;
                existing.validation_state = CacheValidationState::Valid;
                existing.tombstone = None;
                existing
            }
            Err(ModelCacheError::NotFound(_)) => ModelCacheMeta {
                digest: actual_digest.clone(),
                source_url,
                format,
                sanitized_tokenizer_digest,
                validation_state: CacheValidationState::Valid,
                pins: Vec::new(),
                tombstone: None,
            },
            Err(error) => return Err(error),
        };
        if let Some(module_id) = pin_module_id {
            add_pin(&mut meta.pins, module_id);
        }
        self.write_meta(&meta)?;
        Ok(meta)
    }

    pub fn pin(&self, digest: &str, module_id: &str) -> Result<ModelCacheMeta, ModelCacheError> {
        self.ensure_layout()?;
        let normalized = normalize_digest(digest)?;
        let _lease = self.leases.acquire(&lease_key(&normalized))?;
        let mut meta = self.read_meta(&normalized)?;
        add_pin(&mut meta.pins, module_id.to_string());
        meta.tombstone = None;
        self.write_meta(&meta)?;
        Ok(meta)
    }

    pub fn read_meta(&self, digest: &str) -> Result<ModelCacheMeta, ModelCacheError> {
        let normalized = normalize_digest(digest)?;
        let path = self.meta_path(&normalized);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(ModelCacheError::NotFound(normalized));
            }
            Err(source) => {
                return Err(ModelCacheError::Io {
                    action: "read cache metadata",
                    path: path.display().to_string(),
                    source,
                });
            }
        };
        serde_json::from_slice(&bytes).map_err(ModelCacheError::Json)
    }

    pub fn gc_digest(
        &self,
        digest: &str,
        module_id: &str,
        now_ms: u64,
        grace_ms: u64,
    ) -> Result<CacheGcOutcome, ModelCacheError> {
        self.ensure_layout()?;
        let normalized = normalize_digest(digest)?;
        let lease = match self.leases.acquire(&lease_key(&normalized)) {
            Ok(lease) => lease,
            Err(cortexkit_lease::LeaseError::Held { .. }) => {
                return Ok(CacheGcOutcome::Kept {
                    digest: normalized,
                    reason: "shared_reader_or_gc_active".to_string(),
                });
            }
            Err(error) => return Err(error.into()),
        };
        let _lease = lease;

        let mut meta = match self.read_meta(&normalized) {
            Ok(meta) => meta,
            Err(ModelCacheError::NotFound(_)) => {
                return Ok(CacheGcOutcome::Kept {
                    digest: normalized,
                    reason: "missing_metadata".to_string(),
                });
            }
            Err(error) => return Err(error),
        };
        if !meta.pins.is_empty() {
            let reason = if meta.pins.iter().any(|pin| pin == module_id) {
                "pinned_by_requesting_module"
            } else {
                "pinned_by_foreign_module"
            };
            return Ok(CacheGcOutcome::Kept {
                digest: normalized,
                reason: reason.to_string(),
            });
        }

        let marked_ms = match &meta.tombstone {
            Some(tombstone) => tombstone.marked_ms,
            None => {
                meta.tombstone = Some(CacheTombstone {
                    marked_ms: now_ms,
                    marked_by: module_id.to_string(),
                });
                self.write_meta(&meta)?;
                return Ok(CacheGcOutcome::Marked {
                    digest: normalized,
                    delete_after_ms: now_ms.saturating_add(grace_ms),
                });
            }
        };
        let delete_after_ms = marked_ms.saturating_add(grace_ms);
        if now_ms < delete_after_ms {
            return Ok(CacheGcOutcome::Marked {
                digest: normalized,
                delete_after_ms,
            });
        }

        let blob_path = self.blob_path(&normalized);
        remove_file_if_absent(&blob_path, "delete cache blob")?;
        let meta_path = self.meta_path(&normalized);
        remove_file_if_absent(&meta_path, "delete cache metadata")?;
        sync_parent(&blob_path);
        sync_parent(&meta_path);
        Ok(CacheGcOutcome::Deleted { digest: normalized })
    }

    pub fn gc_all(
        &self,
        module_id: &str,
        now_ms: u64,
        grace_ms: u64,
    ) -> Result<Vec<CacheGcOutcome>, ModelCacheError> {
        self.ensure_layout()?;
        let meta_dir = self.root.join(META_DIR);
        let mut outcomes = Vec::new();
        for entry in fs::read_dir(&meta_dir).map_err(|source| ModelCacheError::Io {
            action: "list cache metadata",
            path: meta_dir.display().to_string(),
            source,
        })? {
            let entry = entry.map_err(|source| ModelCacheError::Io {
                action: "read cache metadata entry",
                path: meta_dir.display().to_string(),
                source,
            })?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
                continue;
            };
            outcomes.push(self.gc_digest(stem, module_id, now_ms, grace_ms)?);
        }
        Ok(outcomes)
    }

    /// Sum of on-disk blob sizes for artifacts with metadata present.
    pub fn total_blob_bytes(&self) -> Result<u64, ModelCacheError> {
        self.ensure_layout()?;
        let meta_dir = self.root.join(META_DIR);
        let mut total = 0_u64;
        for entry in fs::read_dir(&meta_dir).map_err(|source| ModelCacheError::Io {
            action: "list cache metadata",
            path: meta_dir.display().to_string(),
            source,
        })? {
            let entry = entry.map_err(|source| ModelCacheError::Io {
                action: "read cache metadata entry",
                path: meta_dir.display().to_string(),
                source,
            })?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            let stem = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or_default();
            if stem.is_empty() {
                continue;
            }
            let digest = normalize_digest(stem)?;
            let blob_path = self.blob_path(&digest);
            if !blob_path.exists() {
                continue;
            }
            let len = fs::metadata(&blob_path).map_err(|source| ModelCacheError::Io {
                action: "stat cache blob",
                path: blob_path.display().to_string(),
                source,
            })?;
            total = total.saturating_add(len.len());
        }
        Ok(total)
    }

    /// Two-phase GC until total blob bytes are at or below `target_max_bytes`, or no
    /// further deletions are possible in this pass.
    pub fn gc_to_watermark(
        &self,
        module_id: &str,
        now_ms: u64,
        grace_ms: u64,
        target_max_bytes: u64,
    ) -> Result<Vec<CacheGcOutcome>, ModelCacheError> {
        let mut outcomes = Vec::new();
        const MAX_PASSES: usize = 64;
        for _ in 0..MAX_PASSES {
            if self.total_blob_bytes()? <= target_max_bytes {
                break;
            }
            let pass = self.gc_all(module_id, now_ms, grace_ms)?;
            let progress = pass.iter().any(|outcome| {
                matches!(
                    outcome,
                    CacheGcOutcome::Marked { .. } | CacheGcOutcome::Deleted { .. }
                )
            });
            outcomes.extend(pass);
            if !progress {
                break;
            }
            if self.total_blob_bytes()? <= target_max_bytes {
                break;
            }
        }
        Ok(outcomes)
    }

    fn ensure_layout(&self) -> Result<(), ModelCacheError> {
        for dir in [
            self.root.join(BLOBS_DIR),
            self.root.join(META_DIR),
            self.root.join(TMP_DIR),
            self.root.join("leases"),
        ] {
            fs::create_dir_all(&dir).map_err(|source| ModelCacheError::Io {
                action: "create cache directory",
                path: dir.display().to_string(),
                source,
            })?;
        }
        Ok(())
    }

    fn cleanup_tmp(&self) -> Result<(), ModelCacheError> {
        self.cleanup_abandoned_ingest_temps(SystemTime::now())
    }

    /// Remove partial ingest files that were last written at least 24 hours
    /// before `now`. A process that crashed mid-download leaves a model-sized
    /// partial file here; this runs at the start of every ingest and from
    /// cache GC so the file does not wait for the next ingest.
    pub fn cleanup_abandoned_ingest_temps(&self, now: SystemTime) -> Result<(), ModelCacheError> {
        let tmp_dir = self.root.join(TMP_DIR);
        if !tmp_dir.exists() {
            return Ok(());
        }
        // The cache is machine-wide, so a concurrent ingest may own a fresh file here.
        // Only remove files old enough to be abandoned by a crashed process.
        for entry in fs::read_dir(&tmp_dir).map_err(|source| ModelCacheError::Io {
            action: "list temp cache directory",
            path: tmp_dir.display().to_string(),
            source,
        })? {
            let entry = entry.map_err(|source| ModelCacheError::Io {
                action: "read temp cache entry",
                path: tmp_dir.display().to_string(),
                source,
            })?;
            let path = entry.path();
            let metadata = match fs::metadata(&path) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(source) => {
                    return Err(ModelCacheError::Io {
                        action: "stat temp cache entry",
                        path: path.display().to_string(),
                        source,
                    });
                }
            };
            if !metadata.is_file() {
                continue;
            }
            let Ok(modified) = metadata.modified() else {
                continue;
            };
            let Ok(age) = now.duration_since(modified) else {
                continue;
            };
            if age < TMP_CLEANUP_MIN_AGE {
                continue;
            }
            remove_file_if_absent(&path, "remove stale temp cache file")?;
        }
        Ok(())
    }

    /// Deletes what a killed process left while it was filling the cache:
    /// copies under `tmp`, converted packages, and the download folders of
    /// earlier versions, which kept one folder per download job. Call it once
    /// at startup, before anything is written. Returns what could not be
    /// deleted, because a leftover is no reason to refuse to start.
    #[must_use]
    pub fn remove_interrupted_files(&self) -> Vec<(PathBuf, std::io::Error)> {
        let mut failed = Vec::new();
        for (folder, prefix) in [
            (self.root.join(TMP_DIR), INGEST_TEMP_PREFIX),
            (self.root.clone(), CONVERSION_TEMP_PREFIX),
        ] {
            let Ok(entries) = fs::read_dir(&folder) else {
                continue;
            };
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().starts_with(prefix)
                    && entry.file_type().is_ok_and(|kind| kind.is_file())
                {
                    if let Err(error) = fs::remove_file(entry.path()) {
                        failed.push((entry.path(), error));
                    }
                }
            }
        }
        let staging = self.root.join("catalog-staging");
        match fs::remove_dir_all(&staging) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                failed.push((staging, error));
            }
            _ => {}
        }
        failed
    }

    fn create_ingest_temp(&self) -> Result<(RemoveOnDrop, File), ModelCacheError> {
        let path = self.root.join(TMP_DIR).join(format!(
            "{INGEST_TEMP_PREFIX}{}-{}.tmp",
            std::process::id(),
            now_nanos()
        ));
        let output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|source| ModelCacheError::Io {
                action: "create temp cache blob",
                path: path.display().to_string(),
                source,
            })?;
        Ok((RemoveOnDrop(path), output))
    }

    fn write_source_to_temp(
        &self,
        source_url: &str,
        temp_path: &Path,
        output: File,
    ) -> Result<String, ModelCacheError> {
        if let Some(path) = source_url.strip_prefix("file://") {
            fill_temp(&mut open_source(Path::new(path))?, output, temp_path)
        } else if source_url.starts_with("http://") || source_url.starts_with("https://") {
            crate::tls::install_default_crypto_provider();
            let mut response = reqwest::blocking::Client::builder()
                .use_rustls_tls()
                .build()
                .and_then(|client| client.get(source_url).send())
                .map_err(|error| ModelCacheError::Download {
                    url: source_url.to_string(),
                    message: error.to_string(),
                })?
                .error_for_status()
                .map_err(|error| ModelCacheError::Download {
                    url: source_url.to_string(),
                    message: error.to_string(),
                })?;
            fill_temp(&mut response, output, temp_path)
        } else if !source_url.contains("://") {
            fill_temp(&mut open_source(Path::new(source_url))?, output, temp_path)
        } else {
            Err(ModelCacheError::InvalidSource(source_url.to_string()))
        }
    }

    fn write_meta(&self, meta: &ModelCacheMeta) -> Result<(), ModelCacheError> {
        let path = self.meta_path(&meta.digest);
        let temp_path = self.root.join(TMP_DIR).join(format!(
            "meta-{}-{}.tmp",
            digest_file_name(&meta.digest),
            now_nanos()
        ));
        let bytes = serde_json::to_vec_pretty(meta)?;
        let _temp;
        {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp_path)
                .map_err(|source| ModelCacheError::Io {
                    action: "create temp cache metadata",
                    path: temp_path.display().to_string(),
                    source,
                })?;
            _temp = RemoveOnDrop(temp_path.clone());
            file.write_all(&bytes)
                .map_err(|source| ModelCacheError::Io {
                    action: "write temp cache metadata",
                    path: temp_path.display().to_string(),
                    source,
                })?;
            file.sync_all().map_err(|source| ModelCacheError::Io {
                action: "fsync temp cache metadata",
                path: temp_path.display().to_string(),
                source,
            })?;
        }
        fs::rename(&temp_path, &path).map_err(|source| ModelCacheError::Io {
            action: "publish cache metadata",
            path: path.display().to_string(),
            source,
        })?;
        sync_parent(&path);
        Ok(())
    }
}

fn add_pin(pins: &mut Vec<String>, module_id: String) {
    if !pins.iter().any(|pin| pin == &module_id) {
        pins.push(module_id);
        pins.sort();
    }
}

fn open_source(path: &Path) -> Result<File, ModelCacheError> {
    File::open(path).map_err(|source| ModelCacheError::Io {
        action: "open source artifact",
        path: path.display().to_string(),
        source,
    })
}

/// Copies `input` into the new file `output` at `temp_path` and closes it,
/// returning the SHA-256 of the copied bytes.
fn fill_temp(
    input: &mut impl Read,
    mut output: File,
    temp_path: &Path,
) -> Result<String, ModelCacheError> {
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = input
            .read(&mut buffer)
            .map_err(|source| ModelCacheError::Io {
                action: "read source artifact",
                path: temp_path.display().to_string(),
                source,
            })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        output
            .write_all(&buffer[..read])
            .map_err(|source| ModelCacheError::Io {
                action: "write temp cache blob",
                path: temp_path.display().to_string(),
                source,
            })?;
    }
    output.sync_all().map_err(|source| ModelCacheError::Io {
        action: "fsync temp cache blob",
        path: temp_path.display().to_string(),
        source,
    })?;
    sync_parent(temp_path);
    Ok(hex::encode(hasher.finalize()))
}

fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut input = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            return Ok(hex::encode(hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
    }
}

fn normalize_digest(value: &str) -> Result<String, ModelCacheError> {
    let raw = value.strip_prefix("sha256:").unwrap_or(value).trim();
    if raw.len() != 64 || !raw.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(ModelCacheError::ArtifactInvalid(format!(
            "sha256 digest must be 64 hex characters, got '{value}'"
        )));
    }
    Ok(format!("sha256:{}", raw.to_ascii_lowercase()))
}

fn digest_file_name(digest: &str) -> String {
    digest.strip_prefix("sha256:").unwrap_or(digest).to_string()
}

fn lease_key(digest: &str) -> LeaseKey {
    LeaseKey::new(
        CACHE_MODULE_ID,
        CACHE_LEASE_BACKEND,
        normalize_for_lease(digest),
    )
}

fn normalize_for_lease(digest: &str) -> String {
    digest.strip_prefix("sha256:").unwrap_or(digest).to_string()
}

fn remove_file_if_absent(path: &Path, action: &'static str) -> Result<(), ModelCacheError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(ModelCacheError::Io {
            action,
            path: path.display().to_string(),
            source,
        }),
    }
}

fn sync_parent(path: &Path) {
    if let Some(parent) = path.parent() {
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
}

fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::fs::FileTimes;

    use super::*;

    #[test]
    fn ingest_rejects_digest_mismatch_without_publishing_blob() {
        let root = temp_root("digest-mismatch");
        let cache = ModelCache::new(&root);
        let source = root.join("source.bin");
        fs::create_dir_all(&root).unwrap();
        fs::write(&source, b"artifact-a").unwrap();

        let error = cache
            .ingest(ModelCacheIngest {
                source_url: format!("file://{}", source.display()),
                expected_digest: Some(format!("sha256:{}", "0".repeat(64))),
                format: "bin".to_string(),
                tokenizer_path: None,
                pin_module_id: None,
            })
            .expect_err("mismatched digest should reject");
        assert!(matches!(error, ModelCacheError::ArtifactInvalid(_)));
        assert!(fs::read_dir(root.join(BLOBS_DIR)).unwrap().next().is_none());
    }

    #[test]
    fn ingest_rejects_invalid_tokenizer_without_publishing_blob() {
        let root = temp_root("invalid-tokenizer");
        let cache = ModelCache::new(&root);
        let source = root.join("source.bin");
        let tokenizer = root.join("tokenizer.json");
        fs::create_dir_all(&root).unwrap();
        fs::write(&source, b"artifact-b").unwrap();
        fs::write(&tokenizer, b"not tokenizer json").unwrap();

        let error = cache
            .ingest(ModelCacheIngest {
                source_url: format!("file://{}", source.display()),
                expected_digest: None,
                format: "bin".to_string(),
                tokenizer_path: Some(tokenizer),
                pin_module_id: None,
            })
            .expect_err("invalid tokenizer should reject");

        assert!(matches!(error, ModelCacheError::Tokenizer(_)));
        assert!(fs::read_dir(root.join(BLOBS_DIR)).unwrap().next().is_none());
    }

    #[test]
    fn ingest_cleans_stale_temp_and_preserves_fresh_foreign_temp() {
        let root = temp_root("crash-safe-ingest");
        let tmp = root.join(TMP_DIR);
        fs::create_dir_all(&tmp).unwrap();
        let stale = tmp.join("left-behind.tmp");
        fs::write(&stale, b"partial").unwrap();
        let stale_modified = SystemTime::now()
            .checked_sub(TMP_CLEANUP_MIN_AGE + Duration::from_secs(1))
            .expect("current time should be after stale time");
        File::options()
            .write(true)
            .open(&stale)
            .unwrap()
            .set_times(FileTimes::new().set_modified(stale_modified))
            .unwrap();
        let fresh_foreign = tmp.join("ingest-foreign-123-456.tmp");
        fs::write(&fresh_foreign, b"active").unwrap();
        let source = root.join("source.bin");
        fs::write(&source, b"artifact-b").unwrap();

        let cache = ModelCache::new(&root);
        let meta = cache
            .ingest(ModelCacheIngest {
                source_url: format!("file://{}", source.display()),
                expected_digest: None,
                format: "bin".to_string(),
                tokenizer_path: None,
                pin_module_id: None,
            })
            .expect("ingest should publish final blob");

        assert!(!stale.exists(), "old orphaned temp files should be removed");
        assert!(
            fresh_foreign.exists(),
            "fresh foreign temp files must not be removed during ingest"
        );
        assert!(cache.blob_path(&meta.digest).exists());
        assert!(cache.meta_path(&meta.digest).exists());
    }

    #[test]
    fn ingest_duplicate_cleanup_tolerates_pre_removed_temp() {
        let (cache, first) = ingest_fixture("duplicate-cleanup-race", b"artifact-e", None);

        let second = cache
            .ingest_with_duplicate_cleanup_hook(
                ModelCacheIngest {
                    source_url: format!("file://{}/source.bin", cache.root().display()),
                    expected_digest: None,
                    format: "bin".to_string(),
                    tokenizer_path: None,
                    pin_module_id: None,
                },
                |temp_path| {
                    assert!(temp_path.exists());
                    fs::remove_file(temp_path).expect("test should remove loser temp first");
                },
            )
            .expect("pre-removed duplicate temp should be treated as cleaned up");

        assert_eq!(second.digest, first.digest);
        assert!(cache.blob_path(&second.digest).exists());
    }

    #[test]
    fn pin_protects_blob_from_gc() {
        let (cache, meta) = ingest_fixture("pin-protect", b"artifact-c", Some("synapse"));

        let outcome = cache
            .gc_digest(&meta.digest, "synapse", 10, 0)
            .expect("gc should inspect pinned metadata");

        assert_eq!(
            outcome,
            CacheGcOutcome::Kept {
                digest: meta.digest.clone(),
                reason: "pinned_by_requesting_module".to_string(),
            }
        );
        assert!(cache.blob_path(&meta.digest).exists());
    }

    #[test]
    fn digest_lease_blocks_pin_metadata_mutation() {
        let (cache, meta) = ingest_fixture("reader-pin", b"artifact-d", None);
        let _read_guard = cache
            .acquire_read(&meta.digest)
            .expect("reader should acquire shared lease");

        assert!(matches!(
            cache.pin(&meta.digest, "synapse"),
            Err(ModelCacheError::Lease(
                cortexkit_lease::LeaseError::Held { .. }
            ))
        ));
        assert!(cache
            .read_meta(&meta.digest)
            .expect("metadata should remain readable")
            .pins
            .is_empty());
    }

    #[test]
    fn shared_reader_blocks_gc_delete_until_released() {
        let (cache, meta) = ingest_fixture("reader-gc", b"artifact-d", None);
        let read_guard = cache
            .acquire_read(&meta.digest)
            .expect("reader should acquire shared lease");

        let kept = cache
            .gc_digest(&meta.digest, "synapse", 10, 0)
            .expect("gc should observe held shared lease");
        assert_eq!(
            kept,
            CacheGcOutcome::Kept {
                digest: meta.digest.clone(),
                reason: "shared_reader_or_gc_active".to_string(),
            }
        );
        assert!(read_guard.blob_path().exists());
        drop(read_guard);

        assert!(matches!(
            cache.gc_digest(&meta.digest, "synapse", 20, 5).unwrap(),
            CacheGcOutcome::Marked { .. }
        ));
        assert!(cache.blob_path(&meta.digest).exists());
        assert_eq!(
            cache.gc_digest(&meta.digest, "synapse", 25, 5).unwrap(),
            CacheGcOutcome::Deleted {
                digest: meta.digest.clone()
            }
        );
        assert!(!cache.blob_path(&meta.digest).exists());
    }

    #[test]
    fn gc_to_watermark_runs_mark_and_delete_passes() {
        let root = temp_root("watermark-gc");
        fs::create_dir_all(&root).unwrap();
        let cache = ModelCache::new(&root);
        let source = root.join("blob.bin");
        fs::write(&source, b"0123456789").unwrap();
        let meta = cache
            .ingest(ModelCacheIngest {
                source_url: format!("file://{}", source.display()),
                expected_digest: None,
                format: "bin".to_string(),
                tokenizer_path: None,
                pin_module_id: None,
            })
            .expect("ingest");
        assert_eq!(cache.total_blob_bytes().unwrap(), 10);
        let outcomes = cache
            .gc_to_watermark("synapse", 50, 0, 0)
            .expect("watermark gc");
        assert!(outcomes
            .iter()
            .any(|o| matches!(o, CacheGcOutcome::Deleted { .. })));
        assert!(!cache.blob_path(&meta.digest).exists());
    }

    fn sha256(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    fn file_names(folder: &Path) -> Vec<String> {
        let mut names = fs::read_dir(folder)
            .map(|entries| {
                entries
                    .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        names.sort();
        names
    }

    #[test]
    fn an_owned_file_is_moved_and_not_copied() {
        let root = temp_root("owned-move");
        fs::create_dir_all(&root).unwrap();
        let source = root.join("catalog-convert-1.safetensors");
        fs::write(&source, b"converted").unwrap();
        #[cfg(unix)]
        let inode = std::os::unix::fs::MetadataExt::ino(&fs::metadata(&source).unwrap());
        let cache = ModelCache::new(&root);
        let digest = sha256(b"converted");
        let meta = cache
            .ingest_owned(OwnedCacheFile {
                path: &source,
                digest: &digest,
                source_url: "https://example.test/model".into(),
                format: "safetensors".into(),
            })
            .unwrap();
        assert_eq!(meta.digest, format!("sha256:{digest}"));
        assert!(!source.exists());
        assert_eq!(fs::read(cache.blob_path(&digest)).unwrap(), b"converted");
        #[cfg(unix)]
        assert_eq!(
            std::os::unix::fs::MetadataExt::ino(&fs::metadata(cache.blob_path(&digest)).unwrap()),
            inode,
            "the blob must be the same file, not a second copy"
        );
        assert!(file_names(&root.join(TMP_DIR)).is_empty());
        fs::remove_dir_all(root).unwrap();
    }

    /// `/dev/shm` is a drive of its own on Linux, so a rename from there fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_owned_file_on_another_drive_is_copied_and_deleted() {
        use std::os::unix::fs::MetadataExt;
        let root = temp_root("owned-other-drive");
        fs::create_dir_all(&root).unwrap();
        let source =
            Path::new("/dev/shm").join(format!("synapse-{}-{}", std::process::id(), now_nanos()));
        fs::write(&source, b"elsewhere").unwrap();
        assert_ne!(
            fs::metadata(&source).unwrap().dev(),
            fs::metadata(&root).unwrap().dev(),
            "the test needs two drives"
        );
        let cache = ModelCache::new(&root);
        let digest = sha256(b"elsewhere");
        let file = |digest| OwnedCacheFile {
            path: &source,
            digest,
            source_url: String::new(),
            format: "bin".into(),
        };
        // The copy is checked, and a wrong one leaves nothing behind.
        let wrong = "0".repeat(64);
        cache.ingest_owned(file(&wrong)).unwrap_err();
        assert!(source.exists());
        assert!(file_names(&root.join(TMP_DIR)).is_empty());

        cache.ingest_owned(file(&digest)).unwrap();
        assert!(!source.exists());
        assert_eq!(fs::read(cache.blob_path(&digest)).unwrap(), b"elsewhere");
        assert!(file_names(&root.join(TMP_DIR)).is_empty());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn ingest_replaces_a_blob_whose_content_differs_from_its_name() {
        let (cache, meta) = ingest_fixture("replace-damaged", b"good bytes", Some("synapse"));
        let blob = cache.blob_path(&meta.digest);
        let root = cache.root().to_path_buf();
        let again = || ModelCacheIngest {
            source_url: format!("file://{}", root.join("source.bin").display()),
            expected_digest: Some(meta.digest.clone()),
            format: "bin".to_string(),
            tokenizer_path: None,
            pin_module_id: None,
        };
        fs::write(&blob, b"bad! bytes").unwrap();
        cache.ingest(again()).unwrap();
        assert_eq!(fs::read(&blob).unwrap(), b"good bytes");

        fs::write(&blob, b"bad! bytes").unwrap();
        let converted = root.join("converted");
        fs::write(&converted, b"good bytes").unwrap();
        let kept = cache
            .ingest_owned(OwnedCacheFile {
                path: &converted,
                digest: &meta.digest,
                source_url: String::new(),
                format: "bin".into(),
            })
            .unwrap();
        assert_eq!(fs::read(&blob).unwrap(), b"good bytes");
        assert_eq!(kept.pins, ["synapse"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_failed_copy_leaves_no_temporary_file() {
        let root = temp_root("failed-copy");
        fs::create_dir_all(&root).unwrap();
        let cache = ModelCache::new(&root);
        // The temporary file exists by the time the missing source, or the
        // folder that can't be read as a file, stops the copy.
        for source in [root.join("missing"), root.clone()] {
            let error = cache
                .ingest(ModelCacheIngest {
                    source_url: format!("file://{}", source.display()),
                    expected_digest: None,
                    format: "bin".to_string(),
                    tokenizer_path: None,
                    pin_module_id: None,
                })
                .unwrap_err();
            assert!(matches!(error, ModelCacheError::Io { .. }), "{error}");
            assert_eq!(file_names(&root.join(TMP_DIR)), Vec::<String>::new());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn startup_deletes_only_what_an_interrupted_process_left() {
        let (cache, meta) = ingest_fixture("startup-sweep", b"kept", None);
        let root = cache.root().to_path_buf();
        for path in [
            "tmp/ingest-7-8.tmp",
            "catalog-convert-7-8.safetensors",
            "catalog-staging/job_1/aaaa",
            "tmp/other.tmp",
            "catalog-partial/a.part",
        ] {
            let path = root.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"left").unwrap();
        }
        assert!(cache.remove_interrupted_files().is_empty());
        assert_eq!(file_names(&root.join("tmp")), ["other.tmp"]);
        assert_eq!(file_names(&root.join("catalog-partial")), ["a.part"]);
        assert!(!root.join("catalog-staging").exists());
        assert!(!root.join("catalog-convert-7-8.safetensors").exists());
        assert!(cache.blob_path(&meta.digest).exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn one_download_at_a_time_owns_a_partial_file_and_old_ones_go() {
        let root = temp_root("partial-claim");
        let cache = ModelCache::new(&root);
        let digests = ['a', 'b', 'c', 'd'].map(|seed| seed.to_string().repeat(64));
        let claims = digests
            .iter()
            .map(|digest| {
                let claim = cache.claim_partial(digest).unwrap().unwrap();
                fs::write(claim.path(), b"part").unwrap();
                claim
            })
            .collect::<Vec<_>>();
        assert!(cache.claim_partial(&digests[0]).unwrap().is_none());
        let mut claims = claims.into_iter();
        let still_claimed = claims.next();
        drop(claims);
        let recent = File::options()
            .write(true)
            .open(cache.partial_path(&digests[3]))
            .unwrap();
        let now = SystemTime::now();
        recent.set_modified(now + Duration::from_secs(60)).unwrap();
        drop(recent);
        let needed = [digests[1].clone()].into();
        cache
            .remove_partials_unused_since(now + Duration::from_secs(30), &needed)
            .unwrap();
        // a is claimed, b is needed, d was written after the cutoff.
        assert_eq!(
            digests
                .iter()
                .map(|digest| cache.partial_path(digest).exists())
                .collect::<Vec<_>>(),
            [true, true, false, true]
        );
        cache.remove_partial(&digests[1]).unwrap();
        cache.remove_partial(&digests[1]).unwrap();
        assert!(!cache.partial_path(&digests[1]).exists());
        drop(still_claimed);
        fs::remove_dir_all(root).unwrap();
    }

    fn ingest_fixture(
        label: &str,
        contents: &[u8],
        pin: Option<&str>,
    ) -> (ModelCache, ModelCacheMeta) {
        let root = temp_root(label);
        fs::create_dir_all(&root).unwrap();
        let source = root.join("source.bin");
        fs::write(&source, contents).unwrap();
        let cache = ModelCache::new(&root);
        let meta = cache
            .ingest(ModelCacheIngest {
                source_url: format!("file://{}", source.display()),
                expected_digest: None,
                format: "bin".to_string(),
                tokenizer_path: None,
                pin_module_id: pin.map(str::to_string),
            })
            .expect("fixture ingest");
        (cache, meta)
    }

    fn temp_root(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "synapse-cache-{label}-{}-{}",
            std::process::id(),
            now_nanos()
        ))
    }
}
