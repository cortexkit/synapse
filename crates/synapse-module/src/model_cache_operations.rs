use super::*;

#[derive(Debug, Deserialize)]
struct CachePinParams {
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    source_url: Option<String>,
    #[serde(default)]
    expected_digest: Option<String>,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    tokenizer_path: Option<PathBuf>,
    #[serde(default)]
    module_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CacheGcParams {
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    grace_ms: Option<u64>,
}

pub(crate) async fn cache_pin(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let params: CachePinParams = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid cache.pin params: {error}"),
            )
        }
    };
    let module_id = params
        .module_id
        .as_deref()
        .unwrap_or(&state.module_id)
        .to_string();
    if params.source_url.is_none() && params.digest.is_none() {
        return channel_error(
            "invalid_request",
            "cache.pin requires either source_url or digest",
        );
    }
    // Ingest copies, hashes and may fetch over HTTP with a blocking client,
    // which panics on a Tokio runtime thread; run it on the blocking pool.
    let cache = Arc::clone(&state.model_cache);
    let result = tokio::task::spawn_blocking(move || -> Result<ModelCacheMeta, ModelCacheError> {
        if let Some(source_url) = params.source_url {
            cache.ingest(ModelCacheIngest {
                source_url,
                expected_digest: params.expected_digest.or(params.digest),
                format: params.format.unwrap_or_else(|| "unknown".to_string()),
                tokenizer_path: params.tokenizer_path,
                pin_module_id: Some(module_id),
            })
        } else {
            let digest = params.digest.expect("checked above");
            cache.pin(&digest, &module_id)
        }
    })
    .await;

    match result {
        Ok(Ok(meta)) => result_outcome(json!({
            "module_generation": state.module_generation,
            "cache_root": state.model_cache.root().to_string_lossy(),
            "artifact": meta,
        })),
        Ok(Err(error)) => result_outcome(error_payload(&state, cache_error_to_wire(error))),
        Err(error) => result_outcome(error_payload(
            &state,
            WireOperationError::from_stable(
                StableError::engine_crashed(Some(250)),
                format!("cache.pin blocking task failed: {error}"),
            ),
        )),
    }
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
    let now = now_ms();
    let grace_ms = params.grace_ms.unwrap_or(60_000);
    let _catalog_disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    let roots = match catalog_cache_roots(&state) {
        Ok(r) => r,
        Err(e) => return channel_error("store_failure", e.to_string()),
    };
    let _catalog_roots = match roots
        .iter()
        .map(|d| state.model_cache.acquire_read(d))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(r) => r,
        Err(e) => return result_outcome(error_payload(&state, cache_error_to_wire(e))),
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
        Err(error) => result_outcome(error_payload(&state, cache_error_to_wire(error))),
    }
}

pub(crate) fn cache_error_to_wire(error: ModelCacheError) -> WireOperationError {
    // A held digest lease is the one transient member of this error set: pin and
    // gc now serialize on the same lease, so a pin that arrives while a reader
    // or a sweep holds it is refused for timing reasons alone and succeeds on a
    // retry. Mapping it to artifact_invalid like the rest would tell a caller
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
                bytes = bytes.saturating_add(entry.metadata()?.len());
            }
        }
    }
    Ok(bytes)
}

fn remove_owned_package_directory(path: &Path) -> std::io::Result<u64> {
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

/// Deletes folders of removed models that an earlier removal left behind.
///
/// They only take disk space, so one that can't be deleted (on Windows a virus
/// scanner can hold a file open) waits for a later start and never stops this one.
pub(crate) fn sweep_owned_package_orphans(cache: &Path) {
    let skipped = |path: &Path, error: std::io::Error| {
        tracing::warn!(target: "maintenance", path = %path.display(), %error,
            "leftovers of removed models could not be deleted; a later start tries again");
    };
    for directory in ["owned-metal-models", "owned-metal-packages"] {
        let directory = cache.join(directory);
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                skipped(&directory, error);
                continue;
            }
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let orphan = name.starts_with('.') && name.contains(".removing-");
            if orphan && entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                if let Err(error) = fs::remove_dir_all(entry.path()) {
                    skipped(&entry.path(), error);
                }
            }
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
        let bytes = self.blob_size(digest)?.unwrap_or(0);
        let packages = synapse_engine_owned::remove_compiled_packages(self.0.root(), &path);
        remove_catalog_file(&path)?;
        remove_catalog_file(&self.0.meta_path(digest))?;
        Ok(bytes.saturating_add(packages))
    }
    fn delete_staging(&self, id: &str) -> std::io::Result<()> {
        let path = catalog_staging(self.0, id);
        match fs::remove_dir_all(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }
}
fn remove_catalog_file(path: &Path) -> std::io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}
pub(crate) fn catalog_staging(cache: &ModelCache, id: &str) -> PathBuf {
    cache.root().join("catalog-staging").join(id)
}

fn catalog_cache_roots(state: &ModuleState) -> Result<Vec<String>, SynapseStoreError> {
    let mut roots = state.store.sqlite().with_conn(|conn| {
        let mut query = conn.prepare("SELECT digest FROM catalog_install_members UNION SELECT digest FROM download_acquisitions")?;
        let roots = query.query_map([],|r| r.get::<_,String>(0))?.collect::<Result<Vec<_>,_>>()?;
        Ok(roots)
    })?;
    for model in state.store.catalog_models()? {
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
