use super::*;
use synapse_core::{PageFinish, LOAD_PROJECTOR_DIGEST, LOAD_PROJECTOR_PATH};
use worker_host::{PageOutput, WorkerEngine, WorkerHostError};

const FIXTURE: &[u8] = include_bytes!("self-check.png");

pub(in crate::page_read) fn declaration(entry: &catalog::CatalogEntry) -> &catalog::PageReading {
    entry.page.as_ref().expect("validated page reader")
}

pub(crate) struct Host {
    worker: WorkerEngine,
    model: LoadedModel,
    pub(crate) check_id: String,
}

pub(super) fn locate(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    file: &catalog::CatalogFile,
) -> Result<PathBuf, WireOperationError> {
    let path = locator_path(
        &ModelAssetLocator::CacheDigest {
            digest: file.sha256.clone(),
        },
        &state.model_cache,
    )?
    .path;
    if fs::metadata(&path).ok().map(|m| m.len()) != Some(file.size_bytes) {
        return Err(catalog_default::missing_install(
            state,
            entry,
            Some(backend),
        ));
    }
    Ok(path)
}

pub(super) fn new_worker(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    worker_lane: &str,
) -> Result<WorkerEngine, WireOperationError> {
    let binary =
        program().ok_or_else(|| catalog_backend_unavailable(state, entry, Some(backend)))?;
    let runtime_dir = env::var_os(worker_runtime_dir_env_var(LLAMA_ENGINE))
        .map(PathBuf::from)
        .unwrap_or_else(synapse_core::default_worker_runtime_dir);
    let mut host = media_jobs::worker_config(&state.runtime, worker_lane, binary, runtime_dir);
    host.worker_id = format!("synapse-llama-{worker_lane}");
    host.engine_identity = Some(page_engine_identity(&backend.backend));
    WorkerEngine::new(host).map_err(|error| worker_error(error, &backend.lane_id(&entry.id)))
}

pub(crate) fn self_check_key(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Result<(String, Value), WireOperationError> {
    let expected = declaration(entry).self_check_text.as_bytes();
    let mut key = json!({
        "catalog_id":entry.id,"manifest_digest":entry.manifest_digest(),"backend":backend.backend,
        "fingerprint":backend.fingerprint,"engine_identity":page_engine_identity(&backend.backend),
        "os_build":state.machine_profile.os_build,"fixture_revision":sha256_hex(&[FIXTURE, expected].concat()),
    });
    add_gpu_driver(state, &backend.backend, &entry.id, &mut key);
    Ok((self_check_key_id(&key).map_err(catalog_store_error)?, key))
}

/// The worker program that reads pages, if it is installed.
pub(crate) fn program() -> Option<PathBuf> {
    env::var_os(worker_binary_env_var(LLAMA_ENGINE))
        .map(PathBuf::from)
        .or_else(|| resolve_worker_binary_sibling(LLAMA_ENGINE))
}

impl Host {
    pub(crate) fn load(
        state: &ModuleState,
        entry: &catalog::CatalogEntry,
        backend: &catalog::CatalogBackend,
    ) -> Result<Self, WireOperationError> {
        let (check_id, key) = self_check_key(state, entry, backend)?;
        let check = catalog_readiness::stored_self_check(state, &check_id)?;
        if check["state"] == "failed" {
            return Err(catalog_self_check_failed(
                entry,
                backend,
                &check_id,
                &check["reason"],
            ));
        }
        let (_install, _load) = catalog_disk::begin_catalog_load(state, entry, backend)?;
        let lane = backend.lane_id(&entry.id);
        let (worker, model) = Self::load_worker(state, entry, backend, &lane)?;
        let generation = catalog_check_generation(state, &check_id, &key)?;
        let host = Self {
            worker,
            model,
            check_id,
        };
        let sample = host.worker.read_page_with_job(
            &host.model,
            declaration(entry).text_prompt.clone(),
            backend.max_tokens.expect("page ceiling").min(128) as u32,
            FIXTURE.to_vec(),
            None,
            None,
        );
        match sample {
            Ok(output)
                if output.finish == PageFinish::Complete
                    && output.text.trim() == declaration(entry).self_check_text =>
            {
                catalog_complete_check(state, &host.check_id, generation, "passed", None)?;
                Ok(host)
            }
            mismatch @ (Ok(_) | Err(WorkerHostError::WorkerErr { .. })) => {
                let reason = if mismatch.is_ok() {
                    "numerical_mismatch"
                } else {
                    "fixture_inference_failed"
                };
                catalog_complete_check(state, &host.check_id, generation, "failed", Some(reason))?;
                Err(catalog_self_check_failed(
                    entry,
                    backend,
                    &host.check_id,
                    &json!(reason),
                ))
            }
            Err(error) => {
                catalog_complete_check(state, &host.check_id, generation, "pending", None)?;
                Err(worker_error(error, &lane))
            }
        }
    }

    fn load_worker(
        state: &ModuleState,
        entry: &catalog::CatalogEntry,
        backend: &catalog::CatalogBackend,
        lane: &str,
    ) -> Result<(WorkerEngine, LoadedModel), WireOperationError> {
        #[cfg(all(test, unix))]
        if let Some(loader) = state.runtime.media.page_loader.lock().unwrap().clone() {
            return Ok(loader(state, lane));
        }
        let files = entry.backend_files(&backend.backend);
        let model_file = files["model"];
        let projector_file = files["projector"];
        let model = locate(state, entry, backend, model_file)?;
        let projector = locate(state, entry, backend, projector_file)?;
        let worker = new_worker(state, entry, backend, lane)?;
        let artifact = ValidatedArtifact {
            digest: model_file.sha256.clone(),
            format: "gguf".into(),
        };
        let mut config = RuntimeConfig {
            values: BTreeMap::from([
                ("artifact_path".into(), model.to_string_lossy().into_owned()),
                (
                    LOAD_PROJECTOR_PATH.into(),
                    projector.to_string_lossy().into_owned(),
                ),
                (LOAD_PROJECTOR_DIGEST.into(), projector_file.sha256.clone()),
                ("backend".into(), backend.backend.clone()),
                (
                    "microllm_max_tokens".into(),
                    backend.max_tokens.expect("page ceiling").to_string(),
                ),
            ]),
        };
        tell_checked_files(state, entry, backend, &mut config);
        let loaded = worker.load_page_model(&artifact, &config).map_err(|error| {
            if matches!(&error, WorkerHostError::WorkerErr { code, msg } if code == "unsupported" && msg.contains("backend_unavailable")) {
                return catalog_backend_unavailable(state, entry, Some(backend));
            }
            worker_error(error, lane)
        })?;
        Ok((worker, loaded))
    }

    pub(crate) fn read(
        &self,
        lane: &str,
        prompt: &str,
        max_tokens: u32,
        raw: Vec<u8>,
        job: Option<&str>,
        deadline: Option<Deadline>,
    ) -> Result<PageOutput, WireOperationError> {
        self.worker
            .read_page_with_job(&self.model, prompt.into(), max_tokens, raw, job, deadline)
            .map_err(|error| worker_error(error, lane))
    }

    pub(crate) fn unload(self) -> Result<(), WireOperationError> {
        // Confirm process exit before freeing the lane's installed files.
        self.worker
            .shutdown_for_pause()
            .map_err(|error| transient_model_load_error(error.to_string()))
    }
}
