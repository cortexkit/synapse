use super::*;

pub(crate) fn stored_owned_profile(
    spec: &StoredModelConfig,
) -> Result<Option<OwnedCatalogConfig>, WireOperationError> {
    if spec.engine == "owned-metal" {
        let family = spec
            .owned_family
            .as_deref()
            .ok_or_else(|| artifact_invalid_error("owned-metal catalog entry is missing family"))?;
        let dtype = spec
            .owned_dtype
            .as_deref()
            .ok_or_else(|| artifact_invalid_error("owned-metal catalog entry is missing dtype"))?;
        return Ok(Some(OwnedCatalogConfig {
            family: OwnedFamily::parse(family)
                .map_err(|error| artifact_invalid_error(error.to_string()))?,
            dtype: OwnedDType::parse(dtype)
                .map_err(|error| artifact_invalid_error(error.to_string()))?,
            projections: stored_projection_dtype(&spec.engine_identity),
            execution: spec
                .owned_execution
                .clone()
                .unwrap_or_else(|| "explicit".to_string()),
            attention_units: spec
                .owned_attention_units
                .unwrap_or(OWNED_DEFAULT_ATTENTION_UNITS),
            config_locator: spec.config_locator.clone(),
            extra_locators: spec.extra_locators.clone(),
            identity_override: None,
        }));
    }
    if spec.engine == CUDA_WORKER_ENGINE {
        // A persisted owned-cuda row carries the same owned_*/config/extra
        // fields as metal; rebuild through the CUDA builder so the engine
        // identity and floors are re-derived from the stored build flags
        // instead of a second hand-rolled profile.
        let mut profile = owned_cuda_catalog_config(
            spec.owned_family.as_deref(),
            spec.owned_dtype.as_deref(),
            spec.owned_execution.as_deref(),
            spec.owned_attention_units,
            OwnedCudaDeclaredIdentity {
                kernel_revision: spec
                    .engine_identity
                    .build_flags
                    .get("kernel_revision")
                    .map(String::as_str),
                ptx_virtual_arch: spec
                    .engine_identity
                    .build_flags
                    .get("ptx_virtual_arch")
                    .map(String::as_str),
                minimum_device_cc: spec
                    .engine_identity
                    .build_flags
                    .get("minimum_device_cc")
                    .and_then(|value| value.parse().ok()),
                minimum_cuda_driver_api: spec
                    .engine_identity
                    .build_flags
                    .get("minimum_cuda_driver_api")
                    .and_then(|value| value.parse().ok()),
            },
        )
        .map_err(|error| artifact_invalid_error(error.to_string()))?;
        profile.config_locator = spec.config_locator.clone();
        profile.extra_locators = spec.extra_locators.clone();
        return Ok(Some(profile));
    }
    Ok(None)
}

/// Reads the digest of a package's copy of a downloaded file. It is given the
/// copy's name in the package, the expected digest and the copy's path.
pub(crate) type CopyDigest =
    dyn Fn(&str, &str, &Path) -> Result<Option<String>, WireOperationError> + Send + Sync;

/// For a model without an install, which has nowhere to remember a digest.
pub(crate) fn hashed_copy(
    _name: &str,
    _expected: &str,
    path: &Path,
) -> Result<Option<String>, WireOperationError> {
    settled_file_digest(path, hash_model_file)
}

pub(crate) fn assemble_owned_model_package(
    spec: &StoredModelConfig,
    model_path: &Path,
    model_cache: &ModelCache,
    profile: &OwnedCatalogConfig,
    copy_digest: &CopyDigest,
) -> Result<PathBuf, WireOperationError> {
    if model_path.is_dir()
        || model_path
            .parent()
            .is_some_and(|parent| parent.join("config.json").is_file())
    {
        return Ok(model_path.to_path_buf());
    }
    if !profile.extra_locators.is_empty() {
        return Err(artifact_invalid_error(format!(
            "sharded {} packages are reserved but not supported in wave 1",
            spec.engine
        )));
    }
    let config_locator = profile.config_locator.as_ref().ok_or_else(|| {
        artifact_invalid_error(format!(
            "{} model package is missing files.config",
            spec.engine
        ))
    })?;
    let config = locator_path(config_locator, model_cache)?;
    let package_key = spec.artifact_digest.trim_start_matches("sha256:");
    // Both owned backends resolve the same `config.json` + `model.safetensors`
    // layout from this root, keyed by digest, so metal's existing populated
    // packages are reused rather than re-copied for a cuda row.
    let packages_root = model_cache.root().join("owned-metal-models");
    let package_root = packages_root.join(package_key);
    let files = [
        (model_path, "model.safetensors", &spec.model_locator),
        (config.path.as_path(), "config.json", config_locator),
    ];
    // Two lanes can share a package, and one must not replace it under the other.
    static ASSEMBLING: Mutex<()> = Mutex::new(());
    let _assembling = ASSEMBLING.lock().unwrap_or_else(|error| error.into_inner());
    // Before a load only the download is checked. A name that is the downloaded
    // file itself needs no second look.
    if files
        .iter()
        .all(|(download, name, _)| same_catalog_file(download, &package_root.join(name)))
    {
        record_owned_package_roles(&package_root, spec)?;
        return Ok(package_root);
    }
    // A copy could have been damaged since it was made, so it counts only with the
    // right digest.
    let copies_are_intact = || {
        files.iter().all(|(download, name, locator)| {
            let copy = package_root.join(name);
            let ModelAssetLocator::CacheDigest { digest } = locator else {
                return same_catalog_file(download, &copy);
            };
            let expected = digest.trim_start_matches("sha256:");
            same_catalog_file(download, &copy)
                || copy_digest(name, expected, &copy)
                    .is_ok_and(|digest| digest.as_deref() == Some(expected))
        })
    };
    fs::create_dir_all(&packages_root)
        .map_err(|error| io_to_load_error("create owned package root", &packages_root, &error))?;
    let temporary = packages_root.join(format!(".{package_key}.{}.tmp", std::process::id()));
    if temporary.exists() {
        fs::remove_dir_all(&temporary).map_err(|error| {
            io_to_load_error("remove stale owned package temp", &temporary, &error)
        })?;
    }
    fs::create_dir_all(&temporary)
        .map_err(|error| io_to_load_error("create owned package temp", &temporary, &error))?;
    let assembled = (|| {
        let mut copying = false;
        for (download, name, _) in files {
            let new = temporary.join(name);
            if link_file(download, &new).is_ok() {
                continue;
            }
            // The disk has no links. Copying a whole model at every load would
            // take long and need its size once more, so good copies stay.
            if !copying && copies_are_intact() {
                return record_owned_package_roles(&package_root, spec);
            }
            copying = true;
            fs::copy(download, &new)
                .map_err(|error| io_to_load_error("copy owned model file", download, &error))?;
        }
        record_owned_package_roles(&temporary, spec)?;
        if package_root.is_dir() {
            remove_owned_package_directory(&package_root).map_err(|error| {
                io_to_load_error("replace owned model package", &package_root, &error)
            })?;
        }
        fs::rename(&temporary, &package_root)
            .map_err(|error| io_to_load_error("publish owned model package", &package_root, &error))
    })();
    // Gone already after a successful rename. After any failure the partial copy
    // of a whole model must not keep its disk space.
    let _ = fs::remove_dir_all(&temporary);
    assembled?;
    Ok(package_root)
}

fn record_owned_package_roles(
    package: &Path,
    spec: &StoredModelConfig,
) -> Result<(), WireOperationError> {
    let mut digests = Vec::new();
    for locator in std::iter::once(&spec.model_locator)
        .chain(std::iter::once(&spec.tokenizer_locator))
        .chain(spec.config_locator.iter())
        .chain(spec.extra_locators.iter())
    {
        let ModelAssetLocator::CacheDigest { digest } = locator else {
            return Ok(());
        };
        digests.push(digest.trim_start_matches("sha256:").to_string());
    }
    digests.sort();
    digests.dedup();
    let path = package.join("role-digests.json");
    let temporary = package.join("role-digests.json.tmp");
    fs::write(
        &temporary,
        serde_json::to_vec(&digests).expect("role digests"),
    )
    .map_err(|error| io_to_load_error("write owned package roots", &temporary, &error))?;
    fs::rename(&temporary, &path)
        .map_err(|error| io_to_load_error("publish owned package roots", &path, &error))
}

#[derive(Clone)]
pub(crate) struct WorkerLoadContext {
    pub(crate) findings_changed: Option<Arc<Notify>>,
    pub(crate) lane_crashes: worker_host::LaneCrashes,
    /// See [`checked_files_setting`].
    pub(crate) checked_files: Option<String>,
    pub(crate) forward_lines_per_sec: u32,
}

impl WorkerLoadContext {
    pub(crate) fn new(forward_lines_per_sec: u32) -> Self {
        Self {
            findings_changed: None,
            lane_crashes: worker_host::LaneCrashes::default(),
            checked_files: None,
            forward_lines_per_sec,
        }
    }
}

// Catalog ownership comes from the release registry and stays outside the
// stored numerical profile, so quarantine policy cannot change fingerprints.
pub(crate) struct CatalogAwareModelSpec {
    pub(crate) stored: StoredModelConfig,
    pub(crate) catalog_lane: Option<String>,
    /// How to read the copies in the lane's package; `None` without an install.
    pub(crate) copy_digest: Option<Arc<CopyDigest>>,
    pub(crate) worker_load_context: WorkerLoadContext,
}

/// The settings a model's tokenizer is loaded with. For a catalog lane they are
/// those of [`catalog_tokenizer_config`].
pub(crate) fn loaded_tokenizer_config(
    spec: &StoredModelConfig,
    owned: Option<&OwnedCatalogConfig>,
) -> TokenizerConfig {
    TokenizerConfig {
        max_tokens: if release_profile(&spec.engine_identity).is_some()
            || spec.engine == cpu_host::ENGINE
        {
            usize::MAX
        } else {
            owned_tokenizer_max_tokens(spec.max_tokens, owned)
        },
    }
}

pub(crate) fn load_catalog_model_blocking(
    spec: CatalogAwareModelSpec,
    model_cache: Arc<ModelCache>,
    microllm_max_tokens: u32,
    ane_supervisor: Option<worker_host::ane_residency::AneResidencySupervisor>,
) -> Result<EmbeddingModel, WireOperationError> {
    let CatalogAwareModelSpec {
        stored: spec,
        catalog_lane,
        copy_digest,
        mut worker_load_context,
    } = spec;
    let task = parse_model_task(Some(&spec.task), &spec.engine, &spec.model_id)
        .map_err(|error| artifact_invalid_error(error.to_string()))?;
    if spec.engine == CUDA_WORKER_ENGINE {
        if cfg!(target_os = "macos") {
            return Err(artifact_invalid_error(format!(
                "owned-cuda model '{}' is not supported on macOS",
                spec.model_id
            )));
        }
        ensure_owned_cuda_floor(spec.worker_bin.as_deref())?;
    }
    let model_path = locator_path(&spec.model_locator, &model_cache)?;
    let tokenizer_path = locator_path(&spec.tokenizer_locator, &model_cache)?;
    let owned_profile = stored_owned_profile(&spec)?;
    // Keep every package member leased until the worker finishes loading it.
    let _extra_assets = spec
        .extra_locators
        .iter()
        .map(|locator| locator_path(locator, &model_cache))
        .collect::<Result<Vec<_>, _>>()?;
    let effective_model_path = if release_profile(&spec.engine_identity).is_some() {
        model_path.path.clone()
    } else if let Some(profile) = owned_profile.as_ref() {
        assemble_owned_model_package(
            &spec,
            &model_path.path,
            &model_cache,
            profile,
            copy_digest.as_deref().unwrap_or(&hashed_copy),
        )?
    } else {
        model_path.path.clone()
    };
    let tokenizer = shared_tokenizer(
        &tokenizer_path.path,
        loaded_tokenizer_config(&spec, owned_profile.as_ref()),
    )
    .map_err(|error| artifact_invalid_error(error.to_string()))?;
    if let Some(id) = release_profile(&spec.engine_identity) {
        CatalogProfile::load(id)
            .and_then(|catalog| catalog.validate_readout(&tokenizer))
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
    }
    let actual_tokenizer_digest = format!("sha256:{}", tokenizer.sanitized_sha256());
    if actual_tokenizer_digest != normalize_digest(&spec.tokenizer_sanitized_digest) {
        return Err(artifact_invalid_error(format!(
            "tokenizer digest mismatch for '{}': expected {}, got {}",
            spec.model_id, spec.tokenizer_sanitized_digest, actual_tokenizer_digest
        )));
    }
    let mut runtime_config = model_runtime_config(
        &spec,
        &effective_model_path,
        model_cache.root(),
        microllm_max_tokens,
    );
    if let Some(files) = worker_load_context.checked_files.take() {
        runtime_config.values.insert(
            synapse_core::checked_files::LOAD_CHECKED_FILES.into(),
            files,
        );
    }
    let artifact = ValidatedArtifact {
        digest: spec.artifact_digest.clone(),
        format: spec.artifact_format.clone(),
    };
    let (backend, loaded_model, owned_tokenizer_policy) = match spec.engine.as_str() {
        cpu_host::ENGINE if catalog_lane.is_some() && task == ModelTask::Embed => (
            EmbedBackend::Cpu(Arc::new(cpu_host::CpuHost::load(&effective_model_path)?)),
            LoadedModel {
                model_id: spec.model_id.clone(),
            },
            None,
        ),
        #[cfg(feature = "test-support")]
        test_deterministic::NAME => {
            let mut engine = test_deterministic::TestDeterministic;
            let loaded = EmbedEngine::load(&mut engine, &artifact, &runtime_config)
                .map_err(engine_error_to_wire)?;
            (
                EmbedBackend::TestDeterministic(Arc::new(engine)),
                loaded,
                None,
            )
        }
        "owned-cuda" => {
            if cfg!(target_os = "macos") {
                return Err(artifact_invalid_error(format!(
                    "owned-cuda model '{}' is not supported on macOS",
                    spec.model_id
                )));
            }
            let (backend, loaded) = load_worker_backend_blocking(
                &spec,
                &artifact,
                &runtime_config,
                worker_load_context,
                ane_supervisor,
                catalog_lane.as_deref(),
            )?;
            (backend, loaded, None)
        }
        "owned-metal" => {
            if !cfg!(target_os = "macos") {
                return Err(artifact_invalid_error(format!(
                    "owned-metal model '{}' is only supported on macOS",
                    spec.model_id
                )));
            }
            let profile = owned_profile.as_ref().ok_or_else(|| {
                artifact_invalid_error("owned-metal catalog entry is missing runtime profile")
            })?;
            let mut engine = OwnedMetalEmbedEngine::new(profile.family, profile.dtype);
            let loaded_model = if task == ModelTask::Rerank {
                let loaded =
                    synapse_core::RerankEngine::load(&mut engine, &artifact, &runtime_config)
                        .map_err(engine_error_to_wire)?;
                engine
                    .validate_rerank(&loaded)
                    .map_err(engine_error_to_wire)?;
                loaded
            } else {
                EmbedEngine::load(&mut engine, &artifact, &runtime_config)
                    .map_err(engine_error_to_wire)?
            };
            let policy = engine
                .tokenizer_policy(&loaded_model)
                .map_err(engine_error_to_wire)?;
            (
                EmbedBackend::Owned(Arc::new(Mutex::new(engine))),
                loaded_model,
                Some(policy),
            )
        }
        LLAMA_ENGINE | "owned-vulkan" | "ane-direct-worker" => {
            let (backend, loaded) = load_worker_backend_blocking(
                &spec,
                &artifact,
                &runtime_config,
                worker_load_context,
                ane_supervisor,
                catalog_lane.as_deref(),
            )?;
            (backend, loaded, None)
        }
        other => {
            return Err(artifact_invalid_error(format!(
                "unsupported engine '{other}' for model '{}'",
                spec.model_id
            )))
        }
    };
    let view = EngineView::of_loaded(&backend, &loaded_model);
    Ok(EmbeddingModel {
        model_id: spec.model_id.clone(),
        task,
        loaded_model,
        backend,
        tokenizer,
        fingerprint: spec.fingerprint.clone(),
        engine_identity: spec.engine_identity.clone(),
        owned_tokenizer_policy,
        view,
    })
}

// Only the macOS direct-ANE backend calls this, but the mapping itself is
// platform-independent, and its tests run everywhere.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn ane_residency_error_to_wire(
    error: worker_host::ane_residency::AneResidencyError,
) -> WireOperationError {
    use worker_host::ane_residency::AneResidencyError;
    if matches!(error, AneResidencyError::DeadlineExceeded) {
        return WireOperationError::from_stable(
            StableError::deadline_exceeded(),
            error.to_string(),
        )
        .because(causes::took_too_long());
    }
    if let AneResidencyError::SequenceTooLong { n_tokens, max } = &error {
        return WireOperationError::from_stable(
            StableError::sequence_too_long(*n_tokens, *max, None),
            error.to_string(),
        )
        .because(causes::text_too_long());
    }
    if let AneResidencyError::PermitUnavailable(message) = &error {
        return WireOperationError::from_stable(StableError::queue_full(Some(100)), message);
    }
    if let AneResidencyError::ShapeCompiling {
        shape,
        retry_after_ms,
    } = &error
    {
        // The retry delay has a minimum even with no prediction. A longer
        // value is the scheduler's predicted remaining compile time.
        let left = (*retry_after_ms
            > worker_host::ane_residency::ANE_SHAPE_COMPILING_RETRY_AFTER_MS)
            .then_some(*retry_after_ms);
        return WireOperationError {
            code: worker_host::ane_residency::ERR_ANE_SHAPE_COMPILING.to_owned(),
            class: ErrorClass::Transient,
            retry_after_ms: Some(*retry_after_ms),
            safe_to_retry_same_request: true,
            message: error.to_string(),
            details: Some(json!({ "shape": shape })),
        }
        .because(causes::model_getting_ready(None, left));
    }
    let engine_error = error.to_engine_error(EngineErrorStage::Inference);
    let safe_to_retry = engine_error.safe_to_retry_same_request;
    let mut wire = engine_error_to_wire(engine_error);
    wire.safe_to_retry_same_request = safe_to_retry;
    if let Some(code) = error.code() {
        wire.code = code.to_owned();
    }
    if error.code() == Some(worker_host::ane_residency::ERR_ANE_RESOURCES_EXHAUSTED)
        || error.code() == Some(worker_host::ane_residency::ERR_ANE_TEMP_SPACE_LOW)
    {
        wire.class = ErrorClass::Transient;
        wire.retry_after_ms = Some(worker_host::ane_residency::ANE_RESOURCES_RETRY_AFTER_MS);
        wire.safe_to_retry_same_request = true;
    } else if matches!(error, AneResidencyError::WorkerErr { .. }) {
        wire.class = ErrorClass::Permanent;
        wire.retry_after_ms = None;
    }
    if matches!(error, AneResidencyError::ResourcesExhausted { .. }) {
        wire.safe_to_retry_same_request = true;
    }
    wire
}

/// Maps a direct Neural Engine serving error to the wire. For
/// `shape_compiling` it also adds the lane id to `details` and names the lane
/// and the compiling shape in the message.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn ane_lane_error_to_wire(
    error: worker_host::ane_residency::AneResidencyError,
    lane: &str,
) -> WireOperationError {
    if let worker_host::ane_residency::AneResidencyError::Quarantined { retry_after_ms } = &error {
        let mut wire = WireOperationError::from_stable(
            StableError::engine_crashed(Some(*retry_after_ms)),
            error.to_string(),
        );
        wire.details = Some(json!({"lane_id": lane, "quarantined": true}));
        return wire.because(causes::model_resting(
            None,
            Some(now_ms().saturating_add(*retry_after_ms)),
        ));
    }
    if matches!(
        error,
        worker_host::ane_residency::AneResidencyError::SchedulerStopped
    ) {
        // The compile scheduler stopped: the lane stays closed until the
        // module restarts, so a retry only helps after that restart.
        let mut wire =
            WireOperationError::from_stable(StableError::engine_crashed(None), error.to_string());
        wire.details = Some(json!({"lane_id": lane, "scheduler_stopped": true}));
        return wire;
    }
    if let worker_host::ane_residency::AneResidencyError::WorkerClosed { worker_id } = &error {
        // The worker's old process may still own the Neural Engine, so it
        // stays closed until the module restarts; waiting cannot help.
        let mut wire =
            WireOperationError::from_stable(StableError::engine_crashed(None), error.to_string());
        wire.details =
            Some(json!({"lane_id": lane, "worker_id": worker_id, "worker_closed": true}));
        return wire;
    }
    let mut wire = ane_residency_error_to_wire(error);
    if wire.code == worker_host::ane_residency::ERR_ANE_SHAPE_COMPILING {
        if let Some(Value::Object(details)) = wire.details.as_mut() {
            details.insert("lane_id".into(), json!(lane));
            let shape = details.get("shape").cloned().unwrap_or(Value::Null);
            wire.message = format!("lane '{lane}' is compiling Neural Engine shape {shape}");
        }
    }
    wire
}

pub(crate) fn direct_ane_supervisor(
    runtime: &RuntimeState,
    engine: &str,
) -> Result<Option<worker_host::ane_residency::AneResidencySupervisor>, WireOperationError> {
    if engine != "ane-direct-worker" {
        return Ok(None);
    }
    if !cfg!(target_os = "macos") {
        return Err(artifact_invalid_error(
            "direct-ANE is only supported on macOS",
        ));
    }
    #[cfg(unix)]
    {
        let mut shared = runtime
            .ane_supervisor
            .lock()
            .map_err(|_| artifact_invalid_error("direct-ANE supervisor mutex poisoned"))?;
        if shared.is_none() {
            *shared =
                Some(acquire_runtime_ane_supervisor(runtime).map_err(ane_residency_error_to_wire)?);
        }
        if let Some(supervisor) = shared.as_ref() {
            supervisor
                .reacquire_lane()
                .map_err(ane_residency_error_to_wire)?;
        }
        Ok(shared.clone())
    }
    #[cfg(not(unix))]
    {
        let _ = runtime;
        Err(artifact_invalid_error(
            "direct-ANE is only supported on macOS",
        ))
    }
}

#[cfg(unix)]
pub(crate) fn runtime_ane_lock_path(
    runtime: &RuntimeState,
) -> Result<&Path, worker_host::ane_residency::AneResidencyError> {
    #[cfg(test)]
    {
        let root = runtime
            .ane_lane_test_root
            .as_ref()
            .expect("module tests must configure an ANE lock fixture root");
        let path = runtime
            .ane_lane_lock_path
            .as_ref()
            .expect("module tests must configure an ANE lock fixture path");
        assert!(
            path.starts_with(root)
                && !path
                    .components()
                    .any(|c| c == std::path::Component::ParentDir),
            "module test ANE lock must stay under its fixture root"
        );
        worker_host::ane_residency::assert_test_ane_lock_path(path);
    }
    runtime.ane_lane_lock_path.as_deref().ok_or_else(|| {
        worker_host::ane_residency::AneResidencyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "HOME is not set, so the ANE lane lock has no location",
        ))
    })
}

#[cfg(unix)]
pub(crate) fn acquire_runtime_ane_supervisor(
    runtime: &RuntimeState,
) -> Result<
    worker_host::ane_residency::AneResidencySupervisor,
    worker_host::ane_residency::AneResidencyError,
> {
    use worker_host::ane_residency::{AneDirectLaneLock, AneResidencySupervisor};
    let mut supervisor = AneResidencySupervisor::with_lane_lock(
        Default::default(),
        AneDirectLaneLock::acquire(runtime_ane_lock_path(runtime)?)?,
    );
    if runtime.certify_observation {
        supervisor.enable_observations();
    }
    Ok(supervisor)
}

pub(crate) fn load_worker_backend_blocking(
    spec: &StoredModelConfig,
    artifact: &ValidatedArtifact,
    runtime_config: &RuntimeConfig,
    worker_load_context: WorkerLoadContext,
    ane_supervisor: Option<worker_host::ane_residency::AneResidencySupervisor>,
    catalog_lane: Option<&str>,
) -> Result<(EmbedBackend, LoadedModel), WireOperationError> {
    use worker_host::{WorkerEngine, WorkerHostConfig};

    let macos_available = cfg!(target_os = "macos");
    if spec.engine == "ane-direct-worker" && !macos_available {
        return Err(artifact_invalid_error(format!(
            "{} model '{}' is only supported on macOS",
            spec.engine, spec.model_id
        )));
    }

    let worker_bin = spec
        .worker_bin
        .clone()
        .or_else(|| resolve_catalog_worker(&spec.engine))
        .ok_or_else(|| {
            artifact_invalid_error(format!(
                "{} model '{}' requires worker_bin, {}, or a sibling worker binary",
                spec.engine,
                spec.model_id,
                worker_binary_env_var(&spec.engine)
            ))
            .because(causes::engine_part_missing())
        })?;
    let mut config = WorkerHostConfig::new(worker_bin, media_jobs::worker_runtime_dir(spec));
    config.worker_id = format!("synapse-{}-{}", spec.engine, spec.model_id);
    config.model_id = Some(spec.model_id.clone());
    config.catalog_lane = catalog_lane.map(str::to_owned);
    config.findings_changed = worker_load_context.findings_changed;
    config.lane_crashes = worker_load_context.lane_crashes;
    config.worker_forward_lines_per_sec = worker_load_context.forward_lines_per_sec;
    config.engine_identity = Some(spec.engine_identity.clone());
    if let Some(id) = release_profile(&spec.engine_identity) {
        let profile =
            CatalogProfile::load(id).map_err(|error| artifact_invalid_error(error.to_string()))?;
        config.expected_hello_binding = Some(profile.expected_hello());
    }
    config.isolate_crash_key_by_worker_id = spec.engine == CUDA_WORKER_ENGINE;
    config.pooling =
        parse_pooling(&spec.pooling).map_err(|error| artifact_invalid_error(error.to_string()))?;
    config.normalize = spec.normalize;
    if spec.task == "generate" {
        config.request_timeout = Duration::from_secs(180);
    }
    #[cfg(unix)]
    if spec.engine == "ane-direct-worker" {
        let supervisor = ane_supervisor
            .ok_or_else(|| artifact_invalid_error("direct-ANE supervisor unavailable"))?;
        let engine = worker_host::ane_residency::DirectAneEngine::load(
            config,
            supervisor,
            artifact,
            runtime_config,
        )
        .map_err(|error| ane_lane_error_to_wire(error, &spec.model_id))?;
        let loaded = LoadedModel {
            model_id: engine.serving.metadata.model_ref.clone(),
        };
        return Ok((EmbedBackend::DirectAne(Arc::new(engine)), loaded));
    }
    #[cfg(not(unix))]
    let _ = ane_supervisor;
    let engine = WorkerEngine::new(config);
    let mut engine = engine.map_err(|error| {
        WireOperationError::from_stable(
            StableError::engine_crashed(Some(100)),
            format!(
                "create {} worker engine for '{}': {error}",
                spec.engine, spec.model_id
            ),
        )
    })?;
    let loaded_model = EmbedEngine::load(&mut engine, artifact, runtime_config)
        .map_err(|error| worker_error_to_wire(error, catalog_lane))?;
    Ok((
        EmbedBackend::Worker(Arc::new(Mutex::new(engine))),
        loaded_model,
    ))
}

pub(crate) fn unload_embedding_model_blocking(
    model: Arc<EmbeddingModel>,
) -> Result<(), WireOperationError> {
    let unloaded = unload_backend(&model);
    // The tokenizer goes with the model unless another lane shares it. Its
    // freed blocks are given back together with the engine's.
    drop(model);
    release_freed_memory();
    unloaded
}

fn unload_backend(model: &EmbeddingModel) -> Result<(), WireOperationError> {
    match &model.backend {
        EmbedBackend::Cpu(_) => Ok(()),
        #[cfg(feature = "test-support")]
        EmbedBackend::TestDeterministic(_) => Ok(()),
        EmbedBackend::Owned(engine) => {
            let mut engine = engine.lock().map_err(|_| {
                WireOperationError::from_stable(
                    StableError::engine_crashed(Some(100)),
                    "owned-metal engine mutex was poisoned during model unload",
                )
            })?;
            EmbedEngine::unload(&mut *engine, &model.loaded_model);
            Ok(())
        }
        #[cfg(unix)]
        EmbedBackend::DirectAne(engine) => engine.unload().map_err(ane_residency_error_to_wire),
        EmbedBackend::Worker(engine) => {
            let mut engine = engine.lock().map_err(|_| {
                WireOperationError::from_stable(
                    StableError::engine_crashed(Some(100)),
                    "worker engine mutex was poisoned during model unload",
                )
            })?;
            EmbedEngine::unload(&mut *engine, &model.loaded_model);
            Ok(())
        }
    }
}

pub(crate) fn model_runtime_config(
    spec: &StoredModelConfig,
    model_path: &Path,
    model_cache_root: &Path,
    microllm_max_tokens: u32,
) -> RuntimeConfig {
    let mut runtime_config = RuntimeConfig::default();
    if let Some(profile) = release_profile(&spec.engine_identity) {
        runtime_config
            .values
            .insert("profile".into(), profile.to_owned());
        runtime_config
            .values
            .insert("operation".into(), spec.task.clone());
    }
    runtime_config.values.insert(
        "model_path".to_string(),
        model_path.to_string_lossy().to_string(),
    );
    runtime_config.values.insert(
        "artifact_path".to_string(),
        model_path.to_string_lossy().to_string(),
    );
    runtime_config
        .values
        .insert("pooling".to_string(), spec.pooling.clone());
    runtime_config.values.insert(
        "normalize".to_string(),
        if spec.normalize { "true" } else { "false" }.to_string(),
    );
    runtime_config.values.insert(
        "microllm_max_tokens".to_string(),
        microllm_max_tokens.to_string(),
    );
    if spec.engine == LLAMA_ENGINE {
        let backend = spec
            .engine_identity
            .build_flags
            .get("backend")
            .cloned()
            .unwrap_or_else(|| {
                // Legacy catalog rows predate backend identity. The default worker
                // build selects Metal on macOS and CPU elsewhere, so this declaration
                // cannot mismatch the worker's default build on the same platform.
                default_llama_backend().to_string()
            });
        runtime_config.values.insert("backend".to_string(), backend);
    }
    if spec.engine == "owned-cuda" {
        runtime_config.values.insert(
            "backend".to_string(),
            spec.engine_identity
                .build_flags
                .get("backend")
                .cloned()
                .unwrap_or_else(|| "cuda-ptx".to_string()),
        );
        runtime_config.values.insert(
            "ptx_virtual_arch".to_string(),
            spec.engine_identity
                .build_flags
                .get("ptx_virtual_arch")
                .cloned()
                .unwrap_or_else(|| OWNED_CUDA_PTX_VIRTUAL_ARCH.to_string()),
        );
        runtime_config.values.insert(
            "minimum_device_cc".to_string(),
            spec.engine_identity
                .build_flags
                .get("minimum_device_cc")
                .cloned()
                .unwrap_or_else(|| OWNED_CUDA_MINIMUM_DEVICE_CC.to_string()),
        );
        runtime_config.values.insert(
            "minimum_cuda_driver_api".to_string(),
            spec.engine_identity
                .build_flags
                .get("minimum_cuda_driver_api")
                .cloned()
                .unwrap_or_else(|| OWNED_CUDA_IDENTITY_DRIVER_API.to_string()),
        );
    }
    if spec.engine == "owned-metal" {
        // Persisted precision flags keep a lane on the same graph after a reload.
        // Without an override, projections and fused attention use f32.
        for key in [
            PROJECTION_DTYPE_CONFIG_KEY,
            FUSED_ATTENTION_DTYPE_CONFIG_KEY,
        ] {
            if let Some(precision) = spec.engine_identity.build_flags.get(key) {
                runtime_config
                    .values
                    .insert(key.to_string(), precision.clone());
            }
        }
        runtime_config
            .values
            .insert("max_tokens".to_string(), spec.max_tokens.to_string());
        runtime_config.values.insert(
            "package_cache_root".to_string(),
            model_cache_root
                .join("owned-metal-packages")
                .to_string_lossy()
                .to_string(),
        );
        runtime_config.values.insert(
            "execution".to_string(),
            spec.owned_execution
                .clone()
                .unwrap_or_else(|| "explicit".to_string()),
        );
        runtime_config.values.insert(
            "attention_units".to_string(),
            spec.owned_attention_units
                .unwrap_or(OWNED_DEFAULT_ATTENTION_UNITS)
                .to_string(),
        );
    }
    runtime_config
}

// PREMISE this fallback depends on (not just the conclusion): a legacy catalog
// row without a declared backend was necessarily loaded by a default-build
// worker on this same platform, so "the platform default" and "what the
// artifact ran against" are the same value. That holds only while this mapping
// mirrors the llama worker's default build selection (metal on macOS, cpu
// elsewhere). If the worker's default build ever changes, this function must
// change with it in the same commit — otherwise legacy rows silently declare
// a backend their artifacts never ran under, and the worker-side equality
// check turns that drift into hard load refusals.
fn default_llama_backend() -> &'static str {
    if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cpu"
    }
}

/// Build a llama runtime configuration through the same catalog path used by
/// production preloads, without loading a model artifact.
#[doc(hidden)]
pub fn llama_backend_contract_runtime_config(
    model_path: &Path,
    tokenizer_path: &Path,
    declared_backend: Option<&str>,
) -> Result<RuntimeConfig, String> {
    let preload: PreloadModelConfig = serde_json::from_value(json!({
        "model_id": "backend-contract-llama",
        "engine": LLAMA_ENGINE,
        "task": "embed",
        "model_path": model_path,
        "tokenizer_path": tokenizer_path,
        "format": "gguf",
        "pooling": "mean",
        "normalize": true,
        "max_tokens": 512,
        "quant": "f16",
        "backend": declared_backend
    }))
    .map_err(|error| error.to_string())?;
    let spec =
        build_preload_catalog_model(0, preload, &InlineConfig::default(), &JobConfig::default())
            .map_err(|error| error.to_string())?;
    let spec = normalize_catalog_model(spec, &InlineConfig::default(), &JobConfig::default())
        .map_err(|error| error.to_string())?;
    Ok(model_runtime_config(
        &spec,
        model_path,
        Path::new("/tmp/synapse-backend-contract-cache"),
        DEFAULT_MICROLLM_MAX_TOKENS,
    ))
}

pub(crate) struct LocatedAsset {
    pub(crate) path: PathBuf,
    _guard: Option<synapse_core::ModelCacheReadGuard>,
}

pub(crate) fn locator_path(
    locator: &ModelAssetLocator,
    model_cache: &ModelCache,
) -> Result<LocatedAsset, WireOperationError> {
    match locator {
        ModelAssetLocator::LocalPath { path } => Ok(LocatedAsset {
            path: path.clone(),
            _guard: None,
        }),
        ModelAssetLocator::CacheDigest { digest } => {
            let guard = model_cache
                .acquire_read(digest)
                .map_err(model_cache_load_error)?;
            Ok(LocatedAsset {
                path: guard.blob_path().to_path_buf(),
                _guard: Some(guard),
            })
        }
    }
}

pub(crate) fn cuda_floor_override() -> Option<(u32, u32, u32)> {
    let driver_api = ["SYNAPSE_CUDA_DRIVER_API", "CUDA_DRIVER_API"]
        .into_iter()
        .find_map(|name| {
            env::var(name)
                .ok()
                .and_then(|value| value.parse::<u32>().ok())
        });
    let compute = ["SYNAPSE_CUDA_COMPUTE_CAPABILITY", "CUDA_COMPUTE_CAPABILITY"]
        .into_iter()
        .find_map(|name| {
            env::var(name)
                .ok()
                .and_then(|value| parse_compute_capability(&value))
        });
    let (driver_api, (major, minor)) = (driver_api?, compute?);
    Some((driver_api, major, minor))
}

pub(crate) fn owned_cuda_floor_decision(worker: Option<&Path>) -> CudaFloorDecision {
    let packaging_driver = env::var("SYNAPSE_CUDA_PACKAGING_DRIVER").ok();
    let Some((driver_api, major, minor)) = cuda_floor_override() else {
        // The environment is the override; when it is silent, ask the worker.
        // The module deliberately does not link the CUDA driver, so the probe
        // has to run in the worker process and report its numbers back.
        return match owned_cuda_probe_floor(worker) {
            Ok(reading) => evaluate_cuda_floor(
                reading.driver_api,
                reading.compute_major,
                reading.compute_minor,
                packaging_driver,
            ),
            Err(_) => CudaFloorDecision::Unsupported {
                reason: synapse_core::CudaUnsupportedReason::HardwareUnavailable,
                observed: None,
            },
        };
    };
    evaluate_cuda_floor(driver_api, major, minor, packaging_driver)
}

/// A hardware reading reported by `ck-synapse-worker-cuda --probe-floor`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OwnedCudaFloorReading {
    pub(crate) driver_api: u32,
    pub(crate) compute_major: u32,
    pub(crate) compute_minor: u32,
}

/// The worker program that a catalog model of `engine` starts. Only a startup
/// model can name a program of its own, and that one serves no other model, so
/// it says nothing about which backends the catalog can use.
pub(crate) fn resolve_catalog_worker(engine: &str) -> Option<PathBuf> {
    env::var_os(worker_binary_env_var(engine))
        .map(PathBuf::from)
        .or_else(|| resolve_worker_binary_sibling(engine))
}

/// Catalog detection and CUDA loading reuse the worker's cached hardware-floor
/// probe. Refusals are cached as well, so loading cannot repeatedly stall on a
/// missing driver or an unsupported device.
pub(crate) fn owned_cuda_probe_floor(
    worker: Option<&Path>,
) -> Result<OwnedCudaFloorReading, String> {
    let worker = worker
        .map(Path::to_path_buf)
        .or_else(|| resolve_catalog_worker(CUDA_WORKER_ENGINE))
        .ok_or_else(|| "worker_missing".to_string())?;
    let output = catalog_probe::cached_probe(&worker, catalog_probe::ProbeKind::Floor)
        .map_err(|error| format!("{}: {}", error.reason, error.detail))?;
    cuda_reading_from_output(output)
}

fn cuda_reading_from_output(
    output: catalog_probe::ProbeOutput,
) -> Result<OwnedCudaFloorReading, String> {
    let stderr = output.stderr.clone();
    if !output.status.success() && output.status.code() != Some(2) {
        return Err(format!(
            "CUDA floor probe exited {}; stderr: {stderr}",
            output.status
        ));
    }
    let parsed = catalog_probe::floor_result(output).map_err(|reason| {
        format!("invalid CUDA floor probe JSON or refusal: {reason}; stderr: {stderr}")
    })?;
    cuda_reading(&parsed).ok_or_else(|| "invalid CUDA floor probe hardware fields".to_string())
}

pub(crate) fn cuda_reading(parsed: &Value) -> Option<OwnedCudaFloorReading> {
    let observed = parsed.get("observed")?;
    Some(OwnedCudaFloorReading {
        driver_api: observed.get("driver_api")?.as_u64()?.try_into().ok()?,
        compute_major: observed
            .get("compute_capability")?
            .get("major")?
            .as_u64()?
            .try_into()
            .ok()?,
        compute_minor: observed
            .get("compute_capability")?
            .get("minor")?
            .as_u64()?
            .try_into()
            .ok()?,
    })
}

#[cfg(test)]
pub(crate) fn run_owned_cuda_probe(
    command: &mut std::process::Command,
    timeout: Duration,
) -> Result<OwnedCudaFloorReading, String> {
    let output = catalog_probe::run_probe(command, timeout)
        .map_err(|error| format!("{}: {}", error.reason, error.detail))?;
    cuda_reading_from_output(output)
}
fn parse_compute_capability(value: &str) -> Option<(u32, u32)> {
    let mut parts = value.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().ok()?;
    parts.next().is_none().then_some((major, minor))
}

fn owned_cuda_floor_observed(decision: &CudaFloorDecision, worker: Option<&Path>) -> Value {
    let error = match decision {
        CudaFloorDecision::Unsupported { observed: None, .. } => {
            owned_cuda_probe_floor(worker).err()
        }
        _ => None,
    };
    floor_observed_with_probe_error(decision, error.as_deref())
}

pub(crate) fn floor_observed_with_probe_error(
    decision: &CudaFloorDecision,
    error: Option<&str>,
) -> Value {
    match decision {
        CudaFloorDecision::Supported { observed }
        | CudaFloorDecision::Unsupported {
            observed: Some(observed),
            ..
        } => serde_json::to_value(observed).unwrap_or(Value::Null),
        CudaFloorDecision::Unsupported { observed: None, .. } => error
            .map(|stderr| json!({ "probe_stderr": stderr }))
            .unwrap_or(Value::Null),
    }
}

pub(crate) fn ensure_owned_cuda_floor(worker: Option<&Path>) -> Result<(), WireOperationError> {
    let decision = owned_cuda_floor_decision(worker);
    if decision.is_supported() {
        return Ok(());
    }
    let observed = owned_cuda_floor_observed(&decision, worker);
    Err(WireOperationError::from_stable(
        StableError::owned_cuda_unsupported(),
        format!(
            "owned-cuda floor refused before worker creation: decision={}, observed={}",
            decision.refusal_code().unwrap_or("owned_cuda_unsupported"),
            observed,
        ),
    ))
}

pub(crate) fn artifact_invalid_error(message: impl Into<String>) -> WireOperationError {
    WireOperationError::from_stable(StableError::artifact_invalid(), message)
}

pub(crate) fn transient_model_load_error(message: impl Into<String>) -> WireOperationError {
    WireOperationError::from_stable(StableError::model_loading(Some(1_000)), message)
}

pub(crate) fn model_cache_load_error(error: ModelCacheError) -> WireOperationError {
    match error {
        ModelCacheError::ArtifactInvalid(message) | ModelCacheError::InvalidSource(message) => {
            artifact_invalid_error(message)
        }
        ModelCacheError::NotFound(digest) => transient_model_load_error(format!(
            "cache artifact {digest} is missing; reacquire the model assets"
        )),
        ModelCacheError::Io {
            action,
            path,
            source,
        } => io_to_load_error(action, Path::new(&path), &source),
        ModelCacheError::Json(error) => transient_model_load_error(error.to_string()),
        ModelCacheError::Lease(error) => transient_model_load_error(error.to_string()),
    }
}

pub(crate) fn io_to_load_error(
    action: &str,
    path: &Path,
    source: &std::io::Error,
) -> WireOperationError {
    if synapse_core::is_storage_full(source) {
        return storage_full_error(
            None,
            format!(
                "the disk is full, so the model could not be prepared for use ({action} {}); \
                 free some space and try again",
                path.display()
            ),
        );
    }
    transient_model_load_error(format!("{action} {}: {source}", path.display()))
}
