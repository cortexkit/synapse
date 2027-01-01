use super::*;

/// Plain, compiled lane declarations and tasks for offline certification. The
/// validator never obtains catalog pins from a checkout or from record fields.
pub fn certification_catalog() -> synapse_certify::Result<synapse_certify::Catalog> {
    let compiled =
        catalog::compiled_catalog().map_err(|error| synapse_certify::Error(error.to_string()))?;
    Ok(synapse_certify::Catalog {
        lanes: compiled
            .models
            .iter()
            .flat_map(|model| {
                model
                    .backends
                    .iter()
                    .filter(|backend| backend.engine != cpu_host::ENGINE)
                    .map(|backend| synapse_certify::CatalogLane {
                        model: model.id.clone(),
                        backend: backend.backend.clone(),
                        engine: backend.engine.clone(),
                        fingerprint: backend.fingerprint.clone(),
                        variant_lane_id: backend
                            .variant
                            .as_ref()
                            .map(|_| backend.lane_id(&model.id)),
                        profile_id: backend.profile_id(&model.id),
                    })
            })
            .collect(),
        tasks: compiled
            .models
            .iter()
            .map(|model| (model.id.clone(), model.task.clone()))
            .collect(),
    })
}

/// The batch size that suits an engine, within the person's limits for direct
/// requests. A caller that follows this advice gets its vectors in the reply;
/// over those limits its batch would become a job.
pub(crate) fn recommended_batch_for_engine(
    engine: &str,
    inline: &InlineConfig,
) -> Option<RecommendedBatch> {
    match engine {
        // Every owned embed/rerank engine shares the module's batch planner,
        // which clamps a batch to these limits; clients size their calls from
        // this advice and refuse a lane that advertises none.
        "owned-metal"
        | cpu_host::ENGINE
        | CUDA_WORKER_ENGINE
        | "owned-vulkan"
        | synapse_core::ANE_DIRECT_WORKER_ENGINE => Some(RecommendedBatch {
            rows: MAX_ENGINE_BATCH_ITEMS.min(inline.max_items).max(1),
            token_budget: DEFAULT_ENGINE_BATCH_TOKEN_BUDGET
                .min(inline.max_tokens)
                .max(1),
        }),
        _ => None,
    }
}

/// The row of a model from the settings, or of an embedding or reranking lane.
fn text_model_row(state: &ModuleState, slot: ModelSlotSnapshot) -> Value {
    let ModelSlotSnapshot {
        spec,
        loaded,
        state: runtime_state,
        last_cold_load_ms,
        ..
    } = slot;
    let exec_info = loaded
        .as_ref()
        .map(|model| model.execution_info())
        .unwrap_or_default();
    let mut bucket_ladder = exec_info.buckets;
    if let Some(buckets) = bucket_ladder.as_mut() {
        buckets.sort_unstable();
        buckets.dedup();
    }

    let (max_tokens, max_tokens_source) = if release_profile(&spec.engine_identity).is_some() {
        (8192, "manifest")
    } else if let Some(&largest_bucket) = bucket_ladder.as_ref().and_then(|b| b.last()) {
        let source = if spec.engine == "owned-metal" {
            "runtime_bucket"
        } else {
            "worker_bucket"
        };
        (largest_bucket, source)
    } else if loaded.is_some() {
        (spec.max_tokens, "catalog")
    } else {
        (spec.max_tokens, "catalog_unloaded")
    };

    let has_inline_budget = matches!(spec.task.as_str(), "embed" | "rerank");
    let entry = ModelCatalogEntry {
        state: model_runtime_state_name(&runtime_state).to_string(),
        recommended_batch: recommended_batch_for_engine(&spec.engine, &state.runtime.inline),
        max_tokens: Some(max_tokens),
        max_tokens_source: Some(max_tokens_source.to_string()),
        bucket_ladder,
        dims: exec_info.dims,
        dtype: dtype_for_slot(&spec, exec_info.dtype),
        device_class: device_class_for_engine(&spec.engine),
        certified: has_inline_budget.then_some(false),
        warm_load_cost_hint_ms: last_cold_load_ms,
        model_id: spec.model_id,
        fingerprints: vec![spec.fingerprint],
    };
    let mut row = serde_json::to_value(entry).expect("catalog entry serializes");
    row["task"] = json!(spec.task);
    state
        .runtime
        .certified_lanes
        .project(&spec.engine, &mut row);
    if has_inline_budget {
        row["inline_budget"] = json!({
            "max_items": state.runtime.inline.max_items,
            "max_tokens": state.runtime.inline.max_tokens,
        });
    }
    row
}

/// The row of a speech lane, which counts audio time instead of tokens.
fn speech_model_row(state: &ModuleState, lane: &MediaLane<'_>) -> Value {
    let MediaLane {
        entry,
        backend,
        state: runtime_state,
    } = lane;
    let entry = ModelCatalogEntry {
        model_id: backend.lane_id(&entry.id),
        state: model_runtime_state_name(runtime_state).to_string(),
        fingerprints: vec![Fingerprint(backend.fingerprint.clone())],
        recommended_batch: None,
        max_tokens: None,
        max_tokens_source: None,
        bucket_ladder: None,
        dims: None,
        dtype: backend.dtype.clone(),
        device_class: device_class_for_engine(&backend.engine),
        certified: None,
        warm_load_cost_hint_ms: None,
    };
    let mut row = serde_json::to_value(entry).expect("catalog entry serializes");
    row["task"] = json!("transcribe");
    state
        .runtime
        .certified_lanes
        .project(&backend.engine, &mut row);
    row["max_duration_ms"] = json!(media_jobs::longest_recording_ms(
        backend,
        state.runtime.certify_observation
    )
    .expect("transcribe duration"));
    row
}

pub(crate) fn models_list_payload(state: &ModuleState) -> Value {
    models_list(state, false).unwrap_or_else(|error| error_payload(state, error))
}

pub(crate) fn models_list_with_params(state: &ModuleState, params: Value) -> HandlerOutcome {
    if params.get("include_preview").is_none() {
        return result_outcome(models_list_payload(state));
    }
    let Some(include_preview) = params["include_preview"].as_bool() else {
        return channel_error("invalid_request", "include_preview must be a boolean");
    };
    result_outcome(
        models_list(state, include_preview).unwrap_or_else(|error| error_payload(state, error)),
    )
}

fn models_list(state: &ModuleState, include_preview: bool) -> Result<Value, WireOperationError> {
    let installed = Installed::read(state)?;
    let mut models = Vec::new();
    for model in inventory(state, &installed, include_preview)? {
        let model_id = model.model_id();
        let preview = resolved_catalog_lane(&state.runtime, &model_id)
            .is_some_and(|(entry, _)| entry.preview);
        let (mut row, profile) = match model {
            InventoryModel::Text(slot) => {
                let profile = slot
                    .spec
                    .engine_identity
                    .build_flags
                    .get("profile")
                    .cloned();
                (text_model_row(state, *slot), profile)
            }
            InventoryModel::Speech(lane) => {
                (speech_model_row(state, &lane), lane.backend.profile.clone())
            }
            InventoryModel::Page(lane) => (page_read::model_row(&lane), None),
        };
        if preview {
            row["preview"] = json!(true);
        }
        if let Some((entry, backend)) = resolved_catalog_lane(&state.runtime, &model_id) {
            backend.project_variant(&mut row);
            entry.project_use(&mut row);
        }
        if let Some(profile) = profile {
            row["profile"] = json!(profile);
        }
        catalog_list_row(state, &mut row)?;
        lane_pause::project(&state.runtime, &mut row);
        models.push(row);
    }
    catalog_default::mark_list_defaults(state, &installed, &mut models, include_preview)?;
    models.sort_by(|left, right| left["model_id"].as_str().cmp(&right["model_id"].as_str()));
    let mut list = json!({
        "module_generation": state.module_generation,
        "table_epoch": FROZEN_TABLE_EPOCH,
        "models": models,
        "alias_rows": [],
    });
    if let Some(on_battery) = (state.runtime.battery.in_use)() {
        list["on_battery"] = json!(on_battery);
    }
    Ok(list)
}

// Compiled release entries require a complete install and their own numerical
// self-check. User-registered models' probe results and performance preferences
// cannot authorize a different backend for a compiled release entry.
pub(crate) fn default_hf_endpoint() -> String {
    "https://huggingface.co".into()
}
pub(crate) fn pinned_revision(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_hexdigit())
}
pub(crate) fn validate_hf_endpoint(endpoint: &str) -> Result<(), String> {
    let url = Url::parse(endpoint).map_err(|e| format!("hf_endpoint: {e}"))?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !matches!(url.path(), "" | "/")
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(
            "hf_endpoint must be an absolute HTTP(S) origin without path, query or userinfo".into(),
        );
    }
    Ok(())
}
pub(crate) fn validate_resolved_asset(
    source: &str,
    digest: Option<&str>,
    endpoint: &str,
) -> Result<(), String> {
    let Ok(url) = Url::parse(source) else {
        return Ok(());
    };
    if !matches!(url.scheme(), "http" | "https") {
        return Ok(());
    }
    if !digest.is_some_and(|d| {
        let d = d.strip_prefix("sha256:").unwrap_or(d);
        d.len() == 64 && d.bytes().all(|b| b.is_ascii_hexdigit())
    }) {
        return Err("every HTTP(S) asset requires a sha256 digest".into());
    }
    let configured = Url::parse(endpoint).map_err(|e| e.to_string())?;
    let same_origin = |other: &Url| {
        url.host_str() == other.host_str()
            && url.port_or_known_default() == other.port_or_known_default()
    };
    if url.host_str() == Some("huggingface.co") && url.port_or_known_default() == Some(443)
        || same_origin(&configured)
    {
        let segments = url
            .path_segments()
            .ok_or("invalid Hugging Face URL")?
            .collect::<Vec<_>>();
        if !segments
            .windows(2)
            .any(|pair| pair[0] == "resolve" && pinned_revision(pair[1]))
        {
            return Err("Hugging Face resolve URLs require a pinned 40-hex revision".into());
        }
    }
    Ok(())
}
pub(crate) fn runtime_release_catalog() -> Result<catalog::Catalog, ModuleError> {
    #[cfg(feature = "test-support")]
    if let Ok(path) = env::var("SYNAPSE_TEST_CATALOG") {
        let text = fs::read_to_string(path)
            .map_err(|e| ModuleError::Config(format!("test catalog: {e}")))?;
        return catalog::load_schema_valid(&text).map_err(|e| ModuleError::Config(e.to_string()));
    }
    catalog::runtime_catalog().map_err(|e| ModuleError::Config(e.to_string()))
}
#[derive(Debug)]
pub(crate) struct CatalogLaneRefusal {
    pub(crate) code: &'static str,
    pub(crate) details: String,
    pub(crate) fact: Option<BackendFact>,
}

impl CatalogLaneRefusal {
    pub(crate) fn proves_no_usable_gpu(&self) -> bool {
        matches!(
            self.code,
            "driver_missing" | "device_missing" | "software_device" | "device_unsupported"
        )
    }
}

/// If several backends fail, the first applicable fact is the most useful one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BackendFact {
    DriverRestart,
    DriverTooOld,
    PartMissing,
    DriverCheckFailed,
    SharedMemoryTooSmall,
    DeviceHeapTooSmall,
}

impl BackendFact {
    pub(crate) fn for_refusal(reason: &str, worker_code: Option<&str>) -> Option<Self> {
        match (reason, worker_code) {
            (_, Some("cuda_driver_mismatch")) => Some(Self::DriverRestart),
            (_, Some("cuda_driver_too_old")) => Some(Self::DriverTooOld),
            ("worker_missing" | "backend_not_built", _) | (_, Some("cuda_runtime_missing")) => {
                Some(Self::PartMissing)
            }
            (_, Some("cuda_probe_failed" | "vulkan_probe_failed")) => Some(Self::DriverCheckFailed),
            _ => None,
        }
    }

    pub(crate) fn cause(self, model: Option<causes::Model>) -> Option<cortexkit_causes::Cause> {
        Some(match self {
            Self::DriverRestart => causes::gpu_restart_needed(),
            Self::DriverTooOld => causes::gpu_driver_old(catalog_probe::OLDEST_NVIDIA_DRIVER),
            Self::PartMissing => causes::engine_part_missing(),
            Self::DriverCheckFailed => causes::gpu_check_failed(),
            Self::SharedMemoryTooSmall => causes::model_too_big(model?, causes::Memory::Computer),
            Self::DeviceHeapTooSmall => causes::model_too_big(model?, causes::Memory::Unspecified),
        })
    }
}

/// Why the GPU that a backend's probe described can't serve this profile.
pub(crate) fn profile_floor_reason(
    profile: &Value,
    observed: &Value,
) -> Option<CatalogLaneRefusal> {
    let required: &[&str] = match profile["lane"].as_str() {
        Some("owned-cuda") => &[
            "cuda_min_driver_api",
            "cuda_min_compute_major",
            "cuda_min_compute_minor",
        ],
        Some("owned-vulkan") => &[
            "vulkan_min_device_local_bytes",
            "vulkan_min_storage_buffer_range",
        ],
        _ => return None,
    };
    for field in required {
        if profile[*field].as_u64().is_none() {
            return Some(CatalogLaneRefusal {
                code: "probe_failed",
                fact: None,
                details: format!("missing manifest floor {field}"),
            });
        }
    }
    let mut readings = Vec::new();
    match profile["lane"].as_str()? {
        "owned-cuda" => {
            for (floor, reading, label) in [
                (
                    "cuda_min_driver_api",
                    &observed["driver_api"],
                    "CUDA driver API",
                ),
                (
                    "cuda_min_compute_major",
                    &observed["compute_capability"]["major"],
                    "CUDA compute major",
                ),
                (
                    "cuda_min_compute_minor",
                    &observed["compute_capability"]["minor"],
                    "CUDA compute minor",
                ),
            ] {
                if reading.as_u64().is_none() {
                    return Some(CatalogLaneRefusal {
                        code: "probe_failed",
                        fact: None,
                        details: format!("missing {label} reading for {floor}"),
                    });
                }
            }
            let major = profile["cuda_min_compute_major"].as_u64()?;
            let minor = profile["cuda_min_compute_minor"].as_u64()?;
            let actual_major = observed["compute_capability"]["major"].as_u64()?;
            let actual_minor = observed["compute_capability"]["minor"].as_u64()?;
            if (actual_major, actual_minor) < (major, minor) {
                return Some(CatalogLaneRefusal { code: "device_below_floor", fact: None, details: format!("CUDA compute capability {actual_major}.{actual_minor} below this lane's {major}.{minor} floor") });
            }
            readings.push((
                "CUDA driver API",
                profile["cuda_min_driver_api"].as_u64()?,
                observed["driver_api"].as_u64(),
            ));
        }
        "owned-vulkan" => {
            let heap = observed["device_local_heaps"].as_array().and_then(|heaps| {
                heaps
                    .iter()
                    .map(Value::as_u64)
                    .collect::<Option<Vec<_>>>()
                    .and_then(|h| h.into_iter().max())
            });
            readings.push((
                "device-local memory bytes",
                profile["vulkan_min_device_local_bytes"].as_u64()?,
                heap,
            ));
            readings.push((
                "storage buffer range bytes",
                profile["vulkan_min_storage_buffer_range"].as_u64()?,
                observed["max_storage_buffer_range"].as_u64(),
            ));
        }
        _ => return None,
    }
    for (label, floor, actual) in readings {
        let Some(actual) = actual else {
            return Some(CatalogLaneRefusal {
                code: "probe_failed",
                fact: None,
                details: format!("missing {label} reading for this lane's {floor} floor"),
            });
        };
        if actual < floor {
            return Some(CatalogLaneRefusal {
                code: "device_below_floor",
                fact: match label {
                    "CUDA driver API" if floor == 13000 => Some(BackendFact::DriverTooOld),
                    "device-local memory bytes" => Some(BackendFact::DeviceHeapTooSmall),
                    _ => None,
                },
                details: format!("{label} {actual} below this lane's {floor} floor"),
            });
        }
    }
    None
}

/// Why a model can't be served, if its entry in the worker's hardware check says
/// that it fits no GPU.
fn model_refusal(reading: &Value) -> Option<CatalogLaneRefusal> {
    let code = reading["code"].as_str()?;
    let required = &reading["required"];
    // Too little memory is reported with both numbers.
    let too_small = (code == "vulkan_insufficient_memory").then(|| {
        profile_floor_reason(
            &json!({
                "lane": "owned-vulkan",
                "vulkan_min_device_local_bytes": required["min_device_local_bytes"],
                "vulkan_min_storage_buffer_range": required["min_storage_buffer_range"],
            }),
            &reading["observed"],
        )
    });
    Some(too_small.flatten().unwrap_or_else(|| {
        let refusal = catalog_probe::refusal(code);
        CatalogLaneRefusal {
            code: refusal.reason,
            fact: BackendFact::for_refusal(refusal.reason, refusal.worker_code.as_deref()),
            details: refusal.details,
        }
    }))
}

pub(crate) fn catalog_lane_backend_reason(
    runtime: &RuntimeState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    platform: synapse_core::Platform,
) -> Option<CatalogLaneRefusal> {
    if let Some(refusal) = runtime.backends.refusal(&backend.backend, platform) {
        // The Windows Arm64 release has no CUDA program to install.
        let expected = !(cfg!(all(windows, target_arch = "aarch64")) && backend.backend == "cuda");
        return Some(CatalogLaneRefusal {
            code: refusal.reason,
            fact: BackendFact::for_refusal(refusal.reason, refusal.worker_code.as_deref())
                .filter(|fact| expected || *fact != BackendFact::PartMissing),
            details: refusal.details,
        });
    }
    if entry.task == "read_page" && runtime.backends.page_program_missing() {
        return Some(CatalogLaneRefusal {
            code: "worker_missing",
            fact: Some(BackendFact::PartMissing),
            details: "the program that reads pages isn't installed".into(),
        });
    }
    let reading = runtime.backends.model_reading(&backend.backend, &entry.id);
    if let Some(floor) = backend.min_physical_memory_bytes {
        let observed = reading
            .as_ref()
            .and_then(|r| r["observed"]["physical_memory_bytes"].as_u64());
        if let Some(actual) = observed.or_else(physical_memory_bytes) {
            if actual < floor {
                return Some(CatalogLaneRefusal {
                    code: "device_below_floor",
                    fact: Some(BackendFact::SharedMemoryTooSmall),
                    details: format!(
                        "physical memory bytes {actual} below this lane's {floor} floor"
                    ),
                });
            }
        } else if platform == synapse_core::Platform::MacOs {
            return Some(CatalogLaneRefusal {
                code: "probe_failed",
                fact: None,
                details: "missing physical memory reading".into(),
            });
        }
    }
    if let Some(refusal) = reading.as_ref().and_then(model_refusal) {
        return Some(refusal);
    }
    if backend.asr.is_some() || reading.as_ref().is_some_and(|r| r["required"].is_object()) {
        // Qwen3-ASR's workers enforce their own floor. Don't substitute a
        // different model's profile when the probe reports only a backend result.
        return None;
    }
    // The backend's probe accepts any GPU that can serve the smallest search
    // model, so each larger model is held to its own need here. The probe
    // applies the CUDA floor itself, because all search models share it.
    let has_own_floor = match backend.backend.as_str() {
        "vulkan" => entry.task == "transcribe" || reading.is_some(),
        "cuda" => entry.task == "transcribe",
        _ => false,
    };
    if !has_own_floor || entry.task == "read_page" {
        return None;
    }
    let profile = match CatalogProfile::load(backend.profile.as_deref().unwrap_or("")) {
        Ok(profile) => profile,
        Err(error) => {
            return Some(CatalogLaneRefusal {
                code: "probe_failed",
                fact: None,
                details: error.to_string(),
            })
        }
    };
    let observed = reading.map_or(Value::Null, |reading| reading["observed"].clone());
    profile_floor_reason(profile.profile(), &observed)
}

fn physical_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        static BYTES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        *BYTES.get_or_init(|| {
            let output =
                synapse_core::without_launch_nonce(std::process::Command::new("/usr/sbin/sysctl"))
                    .args(["-n", "hw.memsize"])
                    .output()
                    .ok()?;
            if !output.status.success() {
                return None;
            }
            std::str::from_utf8(&output.stdout)
                .ok()?
                .trim()
                .parse()
                .ok()
        })
    }
    #[cfg(not(target_os = "macos"))]
    None
}

pub(crate) fn default_speech_backend<'a>(
    runtime: &RuntimeState,
    entry: &'a catalog::CatalogEntry,
) -> Option<&'a catalog::CatalogBackend> {
    speech_backend_for(runtime, entry, synapse_core::Platform::current())
}

fn speech_backend_for<'a>(
    runtime: &RuntimeState,
    entry: &'a catalog::CatalogEntry,
    platform: synapse_core::Platform,
) -> Option<&'a catalog::CatalogBackend> {
    entry
        .backends
        .iter()
        .find(|backend| catalog_lane_backend_reason(runtime, entry, backend, platform).is_none())
}

#[cfg(test)]
pub(crate) fn catalog_backend_reason(
    runtime: &RuntimeState,
    backend: &str,
    platform: synapse_core::Platform,
) -> Option<&'static str> {
    runtime
        .backends
        .refusal(backend, platform)
        .map(|refusal| refusal.reason)
}
pub(crate) fn catalog_wire_error(
    code: &str,
    details: Value,
    message: impl Into<String>,
) -> WireOperationError {
    let stable_code: synapse_core::StableErrorCode =
        serde_json::from_value(json!(code)).expect("known stable code");
    let mut error = WireOperationError::from_stable(
        StableError::new(
            stable_code,
            if code == "download_failed" {
                ErrorClass::Transient
            } else {
                ErrorClass::Permanent
            },
            if code == "download_failed" {
                Some(1000)
            } else {
                None
            },
            code == "download_failed",
        ),
        message,
    );
    error.details = Some(details);
    error
}
pub(crate) fn catalog_store_error(error: impl std::fmt::Display) -> WireOperationError {
    WireOperationError {
        code: "store_failure".into(),
        class: ErrorClass::Transient,
        retry_after_ms: Some(250),
        safe_to_retry_same_request: true,
        message: error.to_string(),
        details: None,
    }
}
pub(crate) fn catalog_unknown(id: &str) -> WireOperationError {
    catalog_unknown_error(id).because(causes::model_unknown(id))
}

pub(crate) fn catalog_unknown_error(id: &str) -> WireOperationError {
    catalog_wire_error(
        "unknown_model",
        json!({"model_id":id}),
        format!("unknown model '{id}'"),
    )
}
pub(crate) fn catalog_request_digest(entry: &catalog::CatalogEntry) -> String {
    sha256_hex(
        catalog::jcs(&json!({"catalog_id":entry.id,"manifest_digest":entry.manifest_digest()}))
            .expect("integer manifest")
            .as_bytes(),
    )
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelsCatalogParams {
    query: Option<String>,
    task: Option<String>,
    runnable_here: Option<bool>,
    installed: Option<bool>,
    #[serde(default)]
    include_preview: bool,
}
/// Whether the backend is installed from the entry's current files.
pub(crate) fn catalog_installed(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &str,
) -> Result<bool, WireOperationError> {
    state
        .store
        .catalog_installed(&entry.id, &entry.manifest_digest(), backend)
        .map_err(catalog_store_error)
}

/// The install with its files, for whoever checks, loads or removes them.
pub(crate) fn current_catalog_install(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &str,
) -> Result<Option<store::CatalogInstallRecord>, WireOperationError> {
    Ok(state
        .store
        .catalog_installs(&entry.id)
        .map_err(catalog_store_error)?
        .into_iter()
        .find(|r| r.manifest_digest == entry.manifest_digest() && r.backend == backend))
}
pub(crate) fn catalog_entry_complete(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
) -> Result<bool, WireOperationError> {
    for backend in entry.backends.iter().filter(|b| {
        catalog_lane_backend_reason(&state.runtime, entry, b, synapse_core::Platform::current())
            .is_none()
    }) {
        if !catalog_install_complete(state, entry, &backend.backend)? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(crate) fn catalog_install_complete(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &str,
) -> Result<bool, WireOperationError> {
    use store::CatalogBlobCache;
    if !catalog_installed(state, entry, backend)? {
        return Ok(false);
    }
    for (_, file) in entry.backend_named_files(backend) {
        if CatalogCache(&state.model_cache)
            .blob_size(&file.sha256)
            .map_err(catalog_store_error)?
            != Some(file.size_bytes)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(crate) async fn models_catalog(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    models_catalog_for(&state, params, synapse_core::Platform::current())
}

fn models_catalog_for(
    state: &ModuleState,
    params: Value,
    platform: synapse_core::Platform,
) -> HandlerOutcome {
    let params: ModelsCatalogParams = match serde_json::from_value(params) {
        Ok(p) => p,
        Err(e) => return channel_error("invalid_request", e.to_string()),
    };
    let result = (|| {
        let installs = Installed::read(state)?;
        let mut rows = Vec::new();
        for entry in &state.runtime.release_catalog.models {
            if entry.preview && !params.include_preview {
                continue;
            }
            let query = params.query.as_deref().unwrap_or("").trim().to_lowercase();
            if ![&entry.id, &entry.name, &entry.description]
                .iter()
                .any(|s| s.to_lowercase().contains(&query))
                || params.task.as_deref().is_some_and(|t| t != entry.task)
            {
                continue;
            }
            let runnable = entry
                .backends
                .iter()
                .filter(|b| {
                    catalog_lane_backend_reason(&state.runtime, entry, b, platform).is_none()
                })
                .map(|b| b.backend.as_str())
                .collect::<Vec<_>>();
            if params
                .runnable_here
                .is_some_and(|r| r != !runnable.is_empty())
            {
                continue;
            }
            let one_of_them = entry.card_or_processor(|b| runnable.contains(&&*b.backend));
            // A model for the card or the processor is there once either is.
            let installed = if one_of_them.is_some() {
                runnable.iter().any(|b| installs.current(entry, b))
            } else {
                !runnable.is_empty() && runnable.iter().all(|b| installs.current(entry, b))
            };
            if params.installed.is_some_and(|wanted| wanted != installed) {
                continue;
            }
            let install_state = if installed {
                "installed"
            } else if installs.stale(entry) {
                "stale"
            } else {
                "not_installed"
            };
            let mut backends = Vec::new();
            let mut facts = Vec::new();
            let mut no_usable_gpu = !entry.backends.is_empty();
            let (default, speed_field) = match entry.task.as_str() {
                "transcribe" => (
                    speech_backend_for(&state.runtime, entry, platform),
                    "seconds_per_minute",
                ),
                "read_page" => (
                    entry.backends_in_preference_order().find(|backend| {
                        installs.current(entry, &backend.backend)
                            && catalog_lane_backend_reason(&state.runtime, entry, backend, platform)
                                .is_none()
                    }),
                    "seconds_per_table",
                ),
                _ => (None, ""),
            };
            let mut default_speed = None;
            for b in &entry.backends {
                let installed = installs.current(entry, &b.backend);
                let check = if installed {
                    catalog_self_check_projection(state, entry, b)?
                } else {
                    Value::Null
                };
                let refusal = catalog_lane_backend_reason(&state.runtime, entry, b, platform);
                no_usable_gpu &= refusal
                    .as_ref()
                    .is_some_and(CatalogLaneRefusal::proves_no_usable_gpu);
                let mut row = json!({"backend":b.backend,"lane_id":b.lane_id(&entry.id),"fingerprint":b.fingerprint,"runnable":refusal.is_none(),"reason":refusal.as_ref().map(|r| r.code),"installed":installed,"self_check":check});
                b.project_variant(&mut row);
                if refusal.is_none() {
                    state.runtime.certified_lanes.project(&b.engine, &mut row);
                }
                if let Some(refusal) = refusal {
                    if let Some(fact) = refusal.fact {
                        facts.push(fact);
                        if let Some(cause) = (runnable.is_empty()
                            || fact != BackendFact::DriverTooOld)
                            .then(|| fact.cause(Some(entry.into())))
                            .flatten()
                        {
                            row["causes"] = json!([cause]);
                        }
                    }
                    if !refusal.details.is_empty() {
                        row["reason_details"] = json!(refusal.details);
                    }
                }
                if let Some(duration) =
                    media_jobs::longest_recording_ms(b, state.runtime.certify_observation)
                {
                    row["max_duration_ms"] = json!(duration);
                }
                if installed {
                    let speed = match entry.task.as_str() {
                        "transcribe" => transcribe_self_check::seconds_per_minute(
                            state,
                            &catalog_transcribe_lane(entry, b)?,
                        )?,
                        "read_page" => page_read::seconds_per_table(state, entry, b)?,
                        _ => None,
                    };
                    if let Some(speed) = speed {
                        row[speed_field] = json!(speed);
                        if default.is_some_and(|backend| std::ptr::eq(backend, b)) {
                            default_speed = Some(speed);
                        }
                    }
                }
                backends.push(row);
            }
            let download_bytes = match one_of_them {
                Some(lane) => {
                    entry.download_bytes(&lane.map(|b| &*b.backend).into_iter().collect::<Vec<_>>())
                }
                None => entry.download_bytes(&runnable),
            };
            let mut row = json!({"id":entry.id,"task":entry.task,"name":entry.name,"publisher":entry.publisher,"description":entry.description,"default_for_task":catalog_default::catalog_default_mark(state, entry, platform),"upstream":entry.upstream,"manifest_digest":entry.manifest_digest(),"download_bytes":download_bytes,"install_state":install_state,"backends":backends});
            if entry.preview {
                row["preview"] = json!(true);
            }
            if let Some(page) = &entry.page {
                row["license"] = json!(page.license);
            }
            if runnable.is_empty() {
                if let Some(cause) = facts
                    .into_iter()
                    .min()
                    .and_then(|fact| fact.cause(Some(entry.into())))
                {
                    row["causes"] = json!([cause]);
                } else if no_usable_gpu {
                    row["causes"] = json!([causes::no_usable_gpu()]);
                }
            }
            entry.project_use(&mut row);
            if let Some(note) = &entry.note {
                row["note"] = json!(note);
            }
            if let Some(speed) = default_speed {
                row[speed_field] = json!(speed);
            }
            if let Some(job) = catalog_downloads::active_entry_download(state, entry, None)? {
                row["download_job_id"] = json!(job.job_id);
            }
            rows.push(row);
        }
        rows.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
        let mut catalog = json!({"catalog_revision":state.runtime.release_catalog.catalog_revision,"models":rows});
        if let Some(free) = free_space(state.model_cache.root()) {
            catalog["free_bytes"] = json!(free);
        }
        Ok::<_, WireOperationError>(catalog)
    })();
    match result {
        Ok(v) => result_outcome(v),
        Err(e) => result_outcome(error_payload(state, e)),
    }
}

#[cfg(test)]
#[path = "catalog_speech_tests.rs"]
mod speech_tests;

/// A pass under an older OS or driver won't make a lane ready for consumers
/// that gate on readiness, so startup rechecks it before they send work.
///
/// A model's default speech lane is checked and measured even if it never passed,
/// as it is after its download: an update that changes its fingerprint, or a
/// restart during that check, leaves it without either. Voice and Media sends
/// recordings only to a lane whose speed is known, so no request would start it.
/// Page lanes also need a timing before callers can estimate a read.
pub(crate) fn catalog_lanes_needing_revalidation(
    state: &ModuleState,
) -> Result<Vec<(catalog::CatalogEntry, catalog::CatalogBackend)>, WireOperationError> {
    let mut lanes = Vec::new();
    for entry in &state.runtime.release_catalog.models {
        for backend in &entry.backends {
            // Processor weights are loaded and checked on first use, not at startup.
            if backend.engine == cpu_host::ENGINE {
                continue;
            }
            if catalog_lane_backend_reason(
                &state.runtime,
                entry,
                backend,
                synapse_core::Platform::current(),
            )
            .is_some()
                || !catalog_installed(state, entry, &backend.backend)?
            {
                continue;
            }
            let check = catalog_self_check_projection(state, entry, backend)?;
            if entry.task == "read_page" {
                // A failed check stays failed, so this lane never gets a timing.
                if check["state"] != "failed"
                    && page_read::seconds_per_table(state, entry, backend)?.is_none()
                {
                    lanes.push((entry.clone(), backend.clone()));
                }
                continue;
            }
            if entry.task == "transcribe" && check["state"] == "passed" {
                let lane = catalog_transcribe_lane(entry, backend)?;
                if transcribe_self_check::seconds_per_minute(state, &lane)?.is_none() {
                    lanes.push((entry.clone(), backend.clone()));
                }
            }
            if check["state"] != "pending" {
                continue;
            }
            if entry.task == "transcribe"
                && default_speech_backend(&state.runtime, entry)
                    .is_some_and(|default| default.backend == backend.backend)
            {
                lanes.push((entry.clone(), backend.clone()));
                continue;
            }
            let passed_before: bool = state
                .store
                .sqlite()
                .with_conn(|conn| {
                    conn.query_row(
                        "SELECT EXISTS(SELECT 1 FROM catalog_self_checks \
                         WHERE catalog_id=?1 AND backend=?2 AND fingerprint=?3 \
                         AND state='passed')",
                        [&entry.id, &backend.backend, &backend.fingerprint],
                        |row| row.get(0),
                    )
                })
                .map_err(catalog_store_error)?;
            if passed_before {
                lanes.push((entry.clone(), backend.clone()));
            }
        }
    }
    Ok(lanes)
}

const FIRST_REPEAT: Duration = Duration::from_secs(10 * 60);
const LONGEST_REPEAT: Duration = Duration::from_secs(2 * 60 * 60);

/// Checks at the start, and later again, every lane that
/// `catalog_lanes_needing_revalidation` names.
pub(crate) fn start_catalog_revalidation(state: Arc<ModuleState>) {
    let later = Arc::downgrade(&state);
    // Detached: a module stop drops it with the runtime.
    tokio::spawn(async move {
        check_open_lanes(state).await;
        repeat_while_open(|| {
            let state = later.upgrade();
            async move { Some(check_open_lanes(state?).await) }
        })
        .await;
    });
}

/// Repeats a check until `check` answers `None`. It can fail for a reason that
/// passes, such as a game that holds the GPU's memory, and some callers don't use
/// a lane before its check. The pauses grow while lanes stay open, because each
/// attempt may load a model of several gigabytes. `Some(false)` means that no
/// lane was open.
pub(crate) async fn repeat_while_open<F>(mut check: impl FnMut() -> F)
where
    F: std::future::Future<Output = Option<bool>>,
{
    let mut pause = FIRST_REPEAT;
    loop {
        tokio::time::sleep(pause).await;
        let Some(open) = check().await else { return };
        pause = if open {
            (pause * 2).min(LONGEST_REPEAT)
        } else {
            FIRST_REPEAT
        };
    }
}

/// Loads and self-checks the open lanes one at a time, and tells whether there
/// were any. It goes through the same single-flight path a request takes, so a
/// request arriving meanwhile joins the check instead of starting a second one,
/// and lanes on Apple's Neural Engine still go through the supervisor that caps
/// how many compiled programs the chip holds and runs one compile at a time.
pub(crate) async fn check_open_lanes(state: Arc<ModuleState>) -> bool {
    let lanes = match catalog_lanes_needing_revalidation(&state) {
        Ok(lanes) => lanes,
        Err(error) => {
            tracing::warn!(target: "catalog", error = %error.message,
                "catalog revalidation skipped: could not list lanes");
            Vec::new()
        }
    };
    let open = !lanes.is_empty();
    for (entry, backend) in lanes {
        check_installed_lane(state.clone(), entry, backend).await;
    }
    let _ = tokio::task::spawn_blocking(move || diagnostics_findings::refresh(&state)).await;
    open
}

pub(crate) async fn check_installed_lane(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
) {
    let lane = backend.lane_id(&entry.id);
    match revalidate_catalog_lane(state, entry, backend).await {
        Ok(()) => tracing::info!(target: "catalog", model_id = %lane,
            "background catalog self-check passed"),
        Err(error) => tracing::warn!(target: "catalog", model_id = %lane,
            code = %error.code, error = %error.message,
            "background catalog self-check did not pass"),
    }
}

/// The media lane owner checks speech and page models; they have no embedding slot.
pub(crate) async fn revalidate_catalog_lane(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
) -> Result<(), WireOperationError> {
    if entry.task == "transcribe" {
        return media_jobs::revalidate(state, entry, backend).await;
    }
    if entry.task == "read_page" {
        return media_jobs::revalidate_page(state, entry, backend).await;
    }
    ensure_catalog_lane_ready(state, entry, backend, None)
        .await
        .map(|_| ())
}

pub(crate) fn startup_catalog_runtime(state: &ModuleState) -> Result<(), ModuleError> {
    sweep_unfinished_model_files(state.model_cache.root());
    for (path, error) in state.model_cache.remove_interrupted_files() {
        tracing::warn!(target: "maintenance", path = %path.display(), %error,
            "could not delete a file that an interrupted process left");
    }
    state.store.sqlite().with_conn_fenced(|tx| {
        tx.execute("UPDATE catalog_self_checks SET state='pending',checked_at_ms=NULL,reason=NULL WHERE state='running'",[])?;
        Ok(())
    }).map_err(|e| ModuleError::Config(e.to_string()))?;
    let error = json!({"code":"module_restarted","class":"transient","retry_after_ms":250,"safe_to_retry_same_request":true,"message":"the Local AI Engine restarted during the download; download the model again, and it continues where it stopped"});
    let failed = state.store.fail_interrupted_download_jobs_with(
        state.module_generation,
        |model| {
            let mut error = error.clone();
            if let Some(entry) = model.and_then(|id| state.runtime.release_catalog.entry(id)) {
                error["details"] = json!({"causes": [causes::download_interrupted(entry.into())]});
            }
            error
        },
        &CatalogCache(&state.model_cache),
        now_ms(),
    )?;
    state
        .runtime
        .admission_telemetry
        .record_jobs_inherited(failed.len() as u64);
    state
        .runtime
        .admission_telemetry
        .record_jobs_failed(failed.len() as u64);
    sync_installed_catalog_slots(state).map_err(|e| ModuleError::Config(e.message))
}
pub(crate) fn validate_catalog_lane_fingerprint(
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    fingerprint: &Fingerprint,
) -> Result<(), WireOperationError> {
    if fingerprint.0 != backend.fingerprint {
        return Err(catalog_wire_error(
            "artifact_invalid",
            json!({"model_id":backend.lane_id(&entry.id),"expected_fingerprint":backend.fingerprint,"actual_fingerprint":fingerprint}),
            "catalog fingerprint differs from verified artifact parameters",
        ));
    }
    Ok(())
}

pub(crate) fn catalog_transcribe_lane(
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Result<transcribe_self_check::Lane, WireOperationError> {
    let profile = backend.profile.as_deref().expect("transcribe profile");
    let engine_identity = if let Some(asr) = &backend.asr {
        json!({"engine":backend.engine,"asr_revision":asr.revision})
    } else {
        let config = CatalogProfile::load(profile)
            .and_then(|p| p.transcribe_config())
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        serde_json::to_value(config.identity).expect("identity")
    };
    Ok(transcribe_self_check::Lane {
        catalog_id: entry.id.clone(),
        backend: backend.backend.clone(),
        profile: profile.into(),
        fingerprint: backend.fingerprint.clone(),
        manifest_digest: entry.manifest_digest(),
        engine_identity,
    })
}

pub(crate) fn catalog_list_row(
    state: &ModuleState,
    row: &mut Value,
) -> Result<(), WireOperationError> {
    let id = row["model_id"].as_str().unwrap_or("").to_string();
    let check = if let Some((entry, backend)) = resolved_catalog_lane(&state.runtime, &id) {
        row["fingerprints"] = json!([backend.fingerprint]);
        Some(catalog_self_check_projection(state, entry, backend)?)
    } else if let Some(slot) = model_slot_snapshot(&state.runtime, &id)
        .filter(|slot| matches!(slot.spec.task.as_str(), "embed" | "rerank"))
    {
        row["self_check"] = json!({"state":"not_applicable","checked_at_ms":null,"reason":null});
        release_profile(&slot.spec.engine_identity)
            .map(|profile| preload_self_check_projection(state, &slot.spec, profile))
            .transpose()?
    } else {
        None
    };
    if let Some(check) = check {
        row["certified"] = json!(check["state"] == "passed");
        row["serving_admission"] = json!(if check["state"] == "failed" {
            "disabled"
        } else {
            "enabled"
        });
        if check["state"] == "failed" {
            row["serving_admission_reason"] = json!("self_check_failed");
        } else {
            row.as_object_mut()
                .expect("catalog row")
                .remove("serving_admission_reason");
        }
        row["self_check"] = check;
    }
    Ok(())
}
