//! What a load holds of the model folder instead of the `catalog_disk` lock.
//!
//! The lock order is documented on `RuntimeState::catalog_disk`.

use super::*;

/// Marks a lane whose files are being checked, converted or loaded. While it
/// lives, `models.remove` refuses the lane's model and `cache.gc` keeps its
/// files, so the load needs no lock over the folder.
pub(crate) struct CatalogLoadLease {
    runtime: Arc<RuntimeState>,
    lane: String,
}

impl Drop for CatalogLoadLease {
    fn drop(&mut self) {
        let mut loads = self.runtime.catalog_loads.lock().expect("catalog loads");
        if let Some(count) = loads.get_mut(&self.lane) {
            *count -= 1;
            if *count == 0 {
                loads.remove(&self.lane);
            }
        }
    }
}

/// Checks that the lane is installed and registers its load, both under
/// `catalog_disk`: a removal either came first and the load is refused here, or
/// it finds the load as a holder.
pub(crate) fn begin_catalog_load(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Result<(store::CatalogInstallRecord, CatalogLoadLease), WireOperationError> {
    let lane = backend.lane_id(&entry.id);
    let _disk = state
        .runtime
        .catalog_disk
        .lock()
        .expect("catalog disk lock");
    let install = current_catalog_install(state, entry, &backend.backend)?.ok_or_else(|| {
        catalog_wire_error(
            "model_not_installed",
            json!({"catalog_id":entry.id,"lane_id":lane,"download_op":"models.download","download_job_id":null}),
            format!(
                "{0} is not installed; run `ck synapse models download {0}`",
                entry.id
            ),
        )
    })?;
    *state
        .runtime
        .catalog_loads
        .lock()
        .expect("catalog loads")
        .entry(lane.clone())
        .or_default() += 1;
    let lease = CatalogLoadLease {
        runtime: state.runtime.clone(),
        lane,
    };
    Ok((install, lease))
}

/// The lock that lets one load at a time check and convert a model's files. The
/// lanes of a model share those files, so two of them must not write the same
/// converted file at once. Loads of different models don't wait for each other.
pub(crate) fn catalog_preparation_lock(runtime: &RuntimeState, catalog_id: &str) -> Arc<Mutex<()>> {
    runtime
        .catalog_preparations
        .lock()
        .expect("catalog preparations")
        .entry(catalog_id.into())
        .or_default()
        .clone()
}

/// Takes a preparation lock. A load that panicked leaves files that the next
/// load checks again, so its poison mark says nothing useful.
pub(crate) fn hold_preparation(lock: &Mutex<()>) -> std::sync::MutexGuard<'_, ()> {
    lock.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The digest of the package a lane converts its download into, for lanes that
/// convert. Qwen3-ASR keeps its converted files in a folder of its own instead.
fn converted_digest(
    backend: &catalog::CatalogBackend,
) -> Result<Option<String>, WireOperationError> {
    if backend.asr.is_some() {
        return Ok(None);
    }
    backend
        .profile
        .as_deref()
        .map(|profile| {
            CatalogProfile::load(profile)
                .map(|profile| {
                    profile
                        .artifact_digest()
                        .trim_start_matches("sha256:")
                        .to_owned()
                })
                .map_err(|error| artifact_invalid_error(error.to_string()))
        })
        .transpose()
}

/// The converted packages of every lane of a model, installed or not.
pub(crate) fn converted_digests(
    entry: &catalog::CatalogEntry,
) -> Result<BTreeSet<String>, WireOperationError> {
    entry
        .backends
        .iter()
        .filter_map(|backend| converted_digest(backend).transpose())
        .collect()
}

/// Everything the installed and the loading lanes read from the blob folder:
/// their downloaded files and the packages converted from them.
pub(crate) fn digests_in_use(state: &ModuleState) -> Result<BTreeSet<String>, WireOperationError> {
    let loading = state
        .runtime
        .catalog_loads
        .lock()
        .expect("catalog loads")
        .keys()
        .cloned()
        .collect::<BTreeSet<_>>();
    let mut digests = BTreeSet::new();
    for entry in &state.runtime.release_catalog.models {
        let manifest = entry.manifest_digest();
        let installed = state
            .store
            .catalog_installs(&entry.id)
            .map_err(catalog_store_error)?
            .into_iter()
            .filter(|install| install.manifest_digest == manifest)
            .map(|install| install.backend)
            .collect::<BTreeSet<_>>();
        for backend in &entry.backends {
            if !installed.contains(&backend.backend)
                && !loading.contains(&backend.lane_id(&entry.id))
            {
                continue;
            }
            digests.extend(
                entry
                    .backend_named_files(&backend.backend)
                    .map(|(_, file)| file.sha256.clone()),
            );
            digests.extend(converted_digest(backend)?);
        }
    }
    Ok(digests)
}

/// How many directory entries name the same file, or `None` where the file
/// system doesn't say.
#[cfg_attr(not(any(unix, windows)), allow(unused_variables))]
fn link_count(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(path).ok().map(|metadata| metadata.nlink())
    }
    #[cfg(windows)]
    {
        let file = fs::File::open(path).ok()?;
        synapse_native_probe::windows::link_count(&file)
            .ok()
            .map(u64::from)
    }
    #[cfg(not(any(unix, windows)))]
    None
}

/// The bytes that deleting this name frees: none while a hard link, such as the
/// one in an assembled Qwen3-ASR package, still names the same file.
pub(crate) fn bytes_freed_by_unlinking(path: &Path) -> std::io::Result<u64> {
    let bytes = fs::metadata(path)?.len();
    Ok(if link_count(path).unwrap_or(1) > 1 {
        0
    } else {
        bytes
    })
}
