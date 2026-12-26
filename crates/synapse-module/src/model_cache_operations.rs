use super::*;

#[derive(Debug, Deserialize)]
struct CacheGcParams {
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    grace_ms: Option<u64>,
}

pub(crate) async fn cache_gc(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let params: CacheGcParams = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid cache.gc params: {error}"),
            )
        }
    };
    // Waits for a lock, then lists, reads and deletes files.
    tokio::task::spawn_blocking(move || collect_cache_garbage(&state, params))
        .await
        .unwrap_or_else(|error| channel_error("store_failure", format!("cache.gc: {error}")))
}

fn collect_cache_garbage(state: &ModuleState, params: CacheGcParams) -> HandlerOutcome {
    let now = now_ms();
    let grace_ms = params.grace_ms.unwrap_or(60_000);
    let _catalog_disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    let roots = match catalog_cache_roots(state) {
        Ok(r) => r,
        Err(e) => return result_outcome(error_payload(state, e)),
    };
    let _catalog_roots = match roots
        .iter()
        .map(|d| state.model_cache.acquire_read(d))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(r) => r,
        Err(e) => return result_outcome(error_payload(state, cache_error_to_wire(e))),
    };
    let result: Result<Vec<CacheGcOutcome>, ModelCacheError> = (|| {
        let sweep_started = SystemTime::now();
        // Partial downloads left by a crashed ingest; files younger than the
        // 24-hour floor may belong to an ingest still in progress and stay.
        state
            .model_cache
            .cleanup_abandoned_ingest_temps(sweep_started)?;
        if let Some(digest) = params.digest {
            Ok(vec![state.model_cache.gc_digest(
                &digest,
                &state.module_id,
                now,
                grace_ms,
            )?])
        } else {
            state.model_cache.gc_to_watermark(
                &state.module_id,
                now,
                grace_ms,
                state.runtime.cache_max_bytes,
            )
        }
    })();
    match result {
        Ok(outcomes) => {
            let removed_any = outcomes
                .iter()
                .any(|outcome| matches!(outcome, CacheGcOutcome::Deleted { .. }));
            if removed_any {
                if let Err(error) = state.store.reclaim_freelist_if_needed() {
                    tracing::warn!(
                        target: "maintenance",
                        error = %error,
                        "reclaim freelist failed after cache gc sweep"
                    );
                }
            }
            result_outcome(json!({
                "module_generation": state.module_generation,
                "outcomes": outcomes,
            }))
        }
        Err(error) => result_outcome(error_payload(state, cache_error_to_wire(error))),
    }
}

pub(crate) fn cache_error_to_wire(error: ModelCacheError) -> WireOperationError {
    // A held digest lease is the one transient member of this error set: a
    // caller that arrives while a reader or a sweep holds it is refused for
    // timing reasons alone and succeeds on a retry. Mapping it to artifact_invalid like the rest would tell a caller
    // its artifact is permanently broken and must not be retried, which is the
    // opposite of the truth and would strand a healthy blob.
    if matches!(error, ModelCacheError::Lease(_)) {
        return WireOperationError::from_stable(
            StableError::queue_full(Some(250)),
            error.to_string(),
        );
    }
    if error.is_storage_full() {
        return storage_full_error(
            None,
            "the disk is full, so the file could not be added to the model cache; free some \
             space and try again",
        );
    }
    WireOperationError::from_stable(StableError::artifact_invalid(), error.to_string())
}

fn catalog_directory_bytes(root: &Path) -> std::io::Result<u64> {
    let mut pending = vec![root.to_path_buf()];
    let mut bytes = 0u64;
    while let Some(path) = pending.pop() {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                bytes =
                    bytes.saturating_add(catalog_disk::bytes_freed_by_unlinking(&entry.path())?);
            }
        }
    }
    Ok(bytes)
}

/// Gives a downloaded file the name that an engine expects. A hard link costs no
/// disk space and is the downloaded file itself, so whatever checks the download
/// has checked it, too. Some file systems have no links; there it's a copy.
pub(crate) fn link_or_copy(download: &Path, name: &Path) -> std::io::Result<()> {
    if link_file(download, name).is_err() {
        fs::copy(download, name)?;
    }
    Ok(())
}

pub(crate) fn link_file(download: &Path, name: &Path) -> std::io::Result<()> {
    #[cfg(test)]
    if DISK_HAS_NO_LINKS.get() {
        return Err(std::io::ErrorKind::Unsupported.into());
    }
    fs::hard_link(download, name)
}

#[cfg(test)]
thread_local! {
    /// Makes this thread's links fail, as on an exFAT disk.
    pub(crate) static DISK_HAS_NO_LINKS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

pub(crate) fn remove_owned_package_directory(path: &Path) -> std::io::Result<u64> {
    let name = path.file_name().expect("package name").to_string_lossy();
    let orphan = path.with_file_name(format!(
        ".{name}.removing-{}-{}",
        std::process::id(),
        now_ms()
    ));
    fs::rename(path, &orphan)?;
    let bytes = catalog_directory_bytes(&orphan)?;
    fs::remove_dir_all(orphan)?;
    Ok(bytes)
}

/// The folder with the weights that Qwen3-ASR's loads convert from its download.
pub(crate) const QWEN_ASR_DERIVED: &str = "qwen3-asr-derived";

/// Deletes the converted Qwen3-ASR weights and returns their size.
pub(crate) fn remove_qwen_asr_derived(cache: &Path) -> std::io::Result<u64> {
    match remove_owned_package_directory(&cache.join(QWEN_ASR_DERIVED)) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
        removed => removed,
    }
}

/// Deletes what an earlier run left unfinished when it was stopped: half-built
/// packages, half-converted weights and half-deleted folders. Nothing else ever
/// looks for these names, and they can be as large as a model. Runs at startup,
/// before any load could own such a file. One that can't be deleted now is
/// logged and left for the next start.
pub(crate) fn sweep_unfinished_model_files(cache: &Path) {
    let removing = |name: &str| name.starts_with('.') && name.contains(".removing-");
    sweep_directory(&cache.join("owned-metal-models"), &|name, is_dir| {
        is_dir && (removing(name) || (name.starts_with('.') && name.ends_with(".tmp")))
    });
    sweep_directory(&cache.join("owned-metal-packages"), &|name, is_dir| {
        is_dir && removing(name)
    });
    sweep_directory(cache, &|name, is_dir| {
        is_dir && removing(name) && name.starts_with(&format!(".{QWEN_ASR_DERIVED}."))
    });
    let converted = cache
        .join(QWEN_ASR_DERIVED)
        .join(synapse_quant::q8artifact::CACHE_DIRECTORY);
    if let Ok(entries) = fs::read_dir(converted) {
        for entry in entries.flatten() {
            sweep_directory(&entry.path(), &|name, is_dir| {
                !is_dir && name.ends_with(".tmp")
            });
        }
    }
}

fn sweep_directory(directory: &Path, leftover: &dyn Fn(&str, bool) -> bool) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if !leftover(&entry.file_name().to_string_lossy(), kind.is_dir()) {
            continue;
        }
        let removed = if kind.is_dir() {
            fs::remove_dir_all(entry.path())
        } else {
            fs::remove_file(entry.path())
        };
        if let Err(error) = removed {
            tracing::warn!(target: "maintenance", path = %entry.path().display(), %error,
                "could not delete an unfinished model file");
        }
    }
}

pub(crate) fn reclaim_unrooted_owned_packages(
    tx: &rusqlite::Transaction<'_>,
    cache: &ModelCache,
) -> rusqlite::Result<u64> {
    use store::CatalogBlobCache;
    let io = |error: std::io::Error| rusqlite::Error::ToSqlConversionFailure(Box::new(error));
    let entries = match fs::read_dir(cache.root().join("owned-metal-models")) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(io(error)),
    };
    let mut freed = 0u64;
    for entry in entries {
        let entry = entry.map_err(io)?;
        if !entry.file_type().map_err(io)?.is_dir()
            || entry.file_name().to_string_lossy().starts_with('.')
        {
            continue;
        }
        let descriptor = match fs::read(entry.path().join("role-digests.json")) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(io(error)),
        };
        let Ok(digests) = serde_json::from_slice::<Vec<String>>(&descriptor) else {
            continue;
        };
        if digests.is_empty()
            || digests.iter().any(|digest| {
                digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
        {
            continue;
        }
        let mut rooted = false;
        for digest in &digests {
            if catalog_blob_referenced(tx, digest)?
                || CatalogCache(cache).is_pinned(digest).map_err(io)?
            {
                rooted = true;
                break;
            }
        }
        if rooted {
            continue;
        }
        // Compiled keys hash the assembled model's canonical path, not its blob
        // path. Reclaim them while that path still exists, then hide the package
        // before deleting it so interrupted removal cannot be mistaken for a cache hit.
        let compiled = synapse_engine_owned::remove_compiled_packages(
            &cache.root().join("owned-metal-packages"),
            &entry.path(),
        )
        .saturating_add(synapse_engine_owned::remove_compiled_packages(
            &cache.root().join("owned-metal-packages"),
            &entry.path().join("model.safetensors"),
        ));
        freed = freed
            .saturating_add(compiled)
            .saturating_add(remove_owned_package_directory(&entry.path()).map_err(io)?);
    }
    Ok(freed)
}

pub(crate) struct CatalogCache<'a>(pub(crate) &'a ModelCache);
impl store::CatalogBlobCache for CatalogCache<'_> {
    fn blob_size(&self, digest: &str) -> std::io::Result<Option<u64>> {
        match fs::metadata(self.0.blob_path(digest)) {
            Ok(m) => Ok(Some(m.len())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
    fn is_pinned(&self, digest: &str) -> std::io::Result<bool> {
        match self.0.read_meta(digest) {
            Ok(m) => Ok(!m.pins.is_empty()),
            Err(ModelCacheError::NotFound(_)) => Ok(false),
            Err(e) => Err(std::io::Error::other(e.to_string())),
        }
    }
    fn remove_pins(&self, digest: &str) -> std::io::Result<()> {
        match self.0.read_meta(digest) {
            Ok(mut m) => {
                m.pins.clear();
                fs::write(self.0.meta_path(digest), serde_json::to_vec(&m)?)
            }
            Err(ModelCacheError::NotFound(_)) => Ok(()),
            Err(e) => Err(std::io::Error::other(e.to_string())),
        }
    }
    fn delete_blob(&self, digest: &str) -> std::io::Result<u64> {
        let path = self.0.blob_path(digest);
        let bytes = match catalog_disk::bytes_freed_by_unlinking(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
            Err(error) => return Err(error),
        };
        // An engine that loads the blob itself keeps its compiled package in the
        // second folder, under a name made from the blob's path.
        let packages = synapse_engine_owned::remove_compiled_packages(self.0.root(), &path)
            .saturating_add(synapse_engine_owned::remove_compiled_packages(
                &self.0.root().join("owned-metal-packages"),
                &path,
            ));
        remove_catalog_file(&path)?;
        remove_catalog_file(&self.0.meta_path(digest))?;
        Ok(bytes.saturating_add(packages))
    }
}
fn remove_catalog_file(path: &Path) -> std::io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}
fn catalog_cache_roots(state: &ModuleState) -> Result<Vec<String>, WireOperationError> {
    let mut roots = state.store.sqlite().with_conn(|conn| {
        let mut query = conn.prepare("SELECT digest FROM catalog_install_members UNION SELECT digest FROM download_acquisitions")?;
        let roots = query.query_map([],|r| r.get::<_,String>(0))?.collect::<Result<Vec<_>,_>>()?;
        Ok(roots)
    })
    .map_err(catalog_store_error)?;
    // Install rows don't name the packages converted from the downloaded files.
    roots.extend(catalog_disk::digests_in_use(state)?);
    for model in state.store.catalog_models().map_err(catalog_store_error)? {
        for locator in std::iter::once(&model.model_locator)
            .chain(std::iter::once(&model.tokenizer_locator))
            .chain(model.config_locator.iter())
            .chain(model.extra_locators.iter())
        {
            if let ModelAssetLocator::CacheDigest { digest } = locator {
                roots.push(digest.clone());
            }
        }
    }
    roots.sort();
    roots.dedup();
    Ok(roots)
}
