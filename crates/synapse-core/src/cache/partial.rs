//! Partly downloaded files. Each belongs to the file it will become, not to
//! the download that began it, so any later download of that file continues it.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

use cortexkit_lease::{LeaseError, LeaseHandle, LeaseKey, LeaseStore};

use super::{
    digest_file_name, normalize_digest, remove_file_if_absent, ModelCache, ModelCacheError,
    CACHE_LEASE_BACKEND, CACHE_MODULE_ID,
};

const PARTIAL_DIR: &str = "catalog-partial";
const PARTIAL_EXTENSION: &str = "part";

/// The right to write one file's partial download. While it exists, no other
/// download, in this process or another one that shares the cache, can get it.
#[derive(Debug)]
pub struct PartialDownload {
    path: PathBuf,
    _lease: Box<dyn LeaseHandle>,
}

impl PartialDownload {
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl ModelCache {
    #[must_use]
    pub fn partial_path(&self, digest: &str) -> PathBuf {
        self.root
            .join(PARTIAL_DIR)
            .join(format!("{}.{PARTIAL_EXTENSION}", digest_file_name(digest)))
    }

    /// Claims the partial download of one file, or returns `None` while another
    /// download has it. The partial file itself may not exist yet; its folder does.
    pub fn claim_partial(&self, digest: &str) -> Result<Option<PartialDownload>, ModelCacheError> {
        self.ensure_layout()?;
        let digest = normalize_digest(digest)?;
        let path = self.partial_path(&digest);
        let folder = self.root.join(PARTIAL_DIR);
        fs::create_dir_all(&folder).map_err(|source| ModelCacheError::Io {
            action: "create partial download folder",
            path: folder.display().to_string(),
            source,
        })?;
        let key = LeaseKey::new(
            CACHE_MODULE_ID,
            CACHE_LEASE_BACKEND,
            format!("partial-{}", digest_file_name(&digest)),
        );
        match self.leases.acquire(&key) {
            Ok(lease) => Ok(Some(PartialDownload {
                path,
                _lease: lease,
            })),
            Err(LeaseError::Held { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn remove_partial(&self, digest: &str) -> Result<(), ModelCacheError> {
        remove_file_if_absent(&self.partial_path(digest), "remove partial download")
    }

    /// Deletes the partial downloads last written before `cutoff`, except those
    /// of the files named in `needed` and those another download has claimed.
    pub fn remove_partials_unused_since(
        &self,
        cutoff: SystemTime,
        needed: &BTreeSet<String>,
    ) -> Result<(), ModelCacheError> {
        let folder = self.root.join(PARTIAL_DIR);
        let entries = match fs::read_dir(&folder) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(source) => {
                return Err(ModelCacheError::Io {
                    action: "list partial downloads",
                    path: folder.display().to_string(),
                    source,
                })
            }
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let old = entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .is_ok_and(|modified| modified < cutoff);
            let Some(digest) = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .filter(|stem| normalize_digest(stem).is_ok())
            else {
                continue;
            };
            if !old || needed.contains(digest) {
                continue;
            }
            if let Some(claim) = self.claim_partial(digest)? {
                remove_file_if_absent(claim.path(), "remove unused partial download")?;
            }
        }
        Ok(())
    }
}
