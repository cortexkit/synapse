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

pub(crate) fn recommended_batch_for_engine(
    engine: &str,
    _max_tokens: usize,
) -> Option<RecommendedBatch> {
    match engine {
        // Every owned embed/rerank engine shares the module's batch planner,
        // which clamps a batch to these limits; clients size their calls from
        // this advice and refuse a lane that advertises none.
        "owned-metal"
        | CUDA_WORKER_ENGINE
        | "owned-vulkan"
        | synapse_core::ANE_DIRECT_WORKER_ENGINE => Some(RecommendedBatch {
            rows: MAX_ENGINE_BATCH_ITEMS,
            token_budget: DEFAULT_ENGINE_BATCH_TOKEN_BUDGET,
        }),
        _ => None,
    }
}

pub(crate) fn recommended_batch_for_model(
    spec: &StoredModelConfig,
    max_tokens: Option<usize>,
) -> Option<RecommendedBatch> {
    if spec.task == "transcribe" {
        None
    } else {
        recommended_batch_for_engine(&spec.engine, max_tokens.unwrap_or(spec.max_tokens))
    }
}

fn module_catalog_rows(state: &ModuleState) -> Vec<Value> {
    let slots = state
        .runtime
        .catalog
        .lock()
        .map(|catalog| {
            catalog
                .values()
                .map(|slot| {
                    (
                        slot.spec.clone(),
                        slot.loaded.clone(),
                        slot.state.clone(),
                        slot.last_cold_load_ms,
                    )
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    slots
        .into_iter()
        .filter(|(spec, _, _, _)| {
            resolved_catalog_lane(&state.runtime, &spec.model_id).is_none_or(|(e, b)| {
                current_catalog_install(state, e, &b.backend)
                    .ok()
                    .flatten()
                    .is_some()
            })
        })
        .map(|(spec, loaded, runtime_state, last_cold_load_ms)| {
            let exec_info = loaded
                .as_ref()
                .map(|model| model.execution_info())
                .unwrap_or_default();
            let is_loaded = loaded.is_some();

            let mut bucket_ladder = if is_loaded { exec_info.buckets } else { None };
            if let Some(buckets) = bucket_ladder.as_mut() {
                buckets.sort_unstable();
                buckets.dedup();
            }

            let (max_tokens, max_tokens_source) = if spec.task == "transcribe" {
                (None, None)
            } else if release_profile(&spec.engine_identity).is_some() {
                (Some(8192), Some("manifest".to_string()))
            } else if let Some(ref buckets) = bucket_ladder {
                if let Some(&largest_bucket) = buckets.last() {
                    let source = if spec.engine == "owned-metal" {
                        "runtime_bucket"
                    } else {
                        "worker_bucket"
                    };
                    (Some(largest_bucket), Some(source.to_string()))
                } else {
                    (Some(spec.max_tokens), Some("catalog".to_string()))
                }
            } else if is_loaded {
                (Some(spec.max_tokens), Some("catalog".to_string()))
            } else {
                (Some(spec.max_tokens), Some("catalog_unloaded".to_string()))
            };

            let dims = if is_loaded { exec_info.dims } else { None };
            let dtype = dtype_for_slot(&spec, exec_info.dtype);
            let device_class = device_class_for_engine(&spec.engine);

            let has_inline_budget = matches!(spec.task.as_str(), "embed" | "rerank");

            let warm_load_cost_hint_ms = last_cold_load_ms;

            let recommended_batch = recommended_batch_for_model(&spec, max_tokens);

            let entry = ModelCatalogEntry {
                model_id: spec.model_id,
                state: model_runtime_state_name(&runtime_state).to_string(),
                fingerprints: vec![spec.fingerprint],
                recommended_batch,
                max_tokens,
                max_tokens_source,
                bucket_ladder,
                dims,
                dtype,
                device_class,
                certified: has_inline_budget.then_some(false),
                warm_load_cost_hint_ms,
            };
            let mut row = serde_json::to_value(entry).expect("catalog entry serializes");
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
        })
        .collect()
}

pub(crate) fn models_list_payload(state: &ModuleState) -> Value {
    // The durable download can become committed before its executor refreshes
    // the in-memory registry. Project catalog rows from current install records.
    if let Err(error) = sync_installed_catalog_slots(state) {
        return error_payload(state, error);
    }
    let mut models = Vec::new();
    for mut row in module_catalog_rows(state) {
        if let Some((entry, backend)) =
            resolved_catalog_lane(&state.runtime, row["model_id"].as_str().unwrap_or(""))
        {
            let installed = match current_catalog_install(state, entry, &backend.backend) {
                Ok(install) => install.is_some(),
                Err(error) => return error_payload(state, error),
            };
            if catalog_lane_backend_reason(
                &state.runtime,
                entry,
                backend,
                synapse_core::Platform::current(),
            )
            .is_some()
                || !installed
            {
                continue;
            }
            backend.project_variant(&mut row);
        }
        if let Some(spec) =
            model_slot_snapshot(&state.runtime, row["model_id"].as_str().unwrap_or(""))
        {
            if let Some(profile) = spec.spec.engine_identity.build_flags.get("profile") {
                row["profile"] = json!(profile);
            }
        }
        if let Err(error) = catalog_list_row(state, &mut row) {
            return error_payload(state, error);
        }
        lane_pause::project(&state.runtime, &mut row);
        models.push(row);
    }
    if let Err(error) = catalog_default::mark_list_defaults(state, &mut models) {
        return error_payload(state, error);
    }
    models.sort_by(|left, right| left["model_id"].as_str().cmp(&right["model_id"].as_str()));
    json!({
        "module_generation": state.module_generation,
        "table_epoch": FROZEN_TABLE_EPOCH,
        "models": models,
        "alias_rows": [],
    })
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
    catalog::compiled_catalog()
        .cloned()
        .map_err(|e| ModuleError::Config(e.to_string()))
}
#[derive(Debug)]
pub(crate) struct CatalogLaneRefusal {
    pub(crate) code: &'static str,
    pub(crate) details: String,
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
                        details: format!("missing {label} reading for {floor}"),
                    });
                }
            }
            let major = profile["cuda_min_compute_major"].as_u64()?;
            let minor = profile["cuda_min_compute_minor"].as_u64()?;
            let actual_major = observed["compute_capability"]["major"].as_u64()?;
            let actual_minor = observed["compute_capability"]["minor"].as_u64()?;
            if (actual_major, actual_minor) < (major, minor) {
                return Some(CatalogLaneRefusal { code: "device_below_floor", details: format!("CUDA compute capability {actual_major}.{actual_minor} below this lane's {major}.{minor} floor") });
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
                details: format!("missing {label} reading for this lane's {floor} floor"),
            });
        };
        if actual < floor {
            return Some(CatalogLaneRefusal {
                code: "device_below_floor",
                details: format!("{label} {actual} below this lane's {floor} floor"),
            });
        }
    }
    None
}

pub(crate) fn catalog_lane_backend_reason(
    runtime: &RuntimeState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    platform: synapse_core::Platform,
) -> Option<CatalogLaneRefusal> {
    if let Some(refusal) = runtime.backends.refusal(&backend.backend, platform) {
        return Some(CatalogLaneRefusal {
            code: refusal.reason,
            details: refusal.details,
        });
    }
    if let Some(asr) = &backend.asr {
        let Some(companion) = runtime.release_catalog.entry(&asr.companion) else {
            return Some(CatalogLaneRefusal {
                code: "probe_failed",
                details: "missing Parakeet companion".into(),
            });
        };
        let Some(companion_backend) = companion.backend(&backend.backend) else {
            return Some(CatalogLaneRefusal {
                code: "probe_failed",
                details: "missing same-backend Parakeet companion".into(),
            });
        };
        return catalog_lane_backend_reason(runtime, companion, companion_backend, platform);
    }
    let observed = runtime.backends.observed(&backend.backend);
    // The backend's probe accepts any GPU that can serve the smallest search
    // model, so each larger model is held to its own need here. The probe
    // applies the CUDA floor itself, because all search models share it.
    let has_own_floor = match backend.backend.as_str() {
        "vulkan" => entry.task == "transcribe" || observed.is_some(),
        "cuda" => entry.task == "transcribe",
        _ => false,
    };
    if !has_own_floor {
        return None;
    }
    let profile = match CatalogProfile::load(backend.profile.as_deref().unwrap_or("")) {
        Ok(profile) => profile,
        Err(error) => {
            return Some(CatalogLaneRefusal {
                code: "probe_failed",
                details: error.to_string(),
            })
        }
    };
    profile_floor_reason(profile.profile(), &observed.unwrap_or(Value::Null))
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
}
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
        if let Some(asr) = &backend.asr {
            let companion = state
                .runtime
                .release_catalog
                .entry(&asr.companion)
                .ok_or_else(|| catalog_unknown(&asr.companion))?;
            if !catalog_install_complete(state, companion, &backend.backend)? {
                return Ok(false);
            }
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
    if current_catalog_install(state, entry, backend)?.is_none() {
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
    let params: ModelsCatalogParams = match serde_json::from_value(params) {
        Ok(p) => p,
        Err(e) => return channel_error("invalid_request", e.to_string()),
    };
    let result = (|| {
        let mut rows = Vec::new();
        for entry in &state.runtime.release_catalog.models {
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
                    catalog_lane_backend_reason(
                        &state.runtime,
                        entry,
                        b,
                        synapse_core::Platform::current(),
                    )
                    .is_none()
                })
                .map(|b| b.backend.as_str())
                .collect::<Vec<_>>();
            if params
                .runnable_here
                .is_some_and(|r| r != !runnable.is_empty())
            {
                continue;
            }
            let installs = state
                .store
                .catalog_installs(&entry.id)
                .map_err(catalog_store_error)?;
            let manifest = entry.manifest_digest();
            let installed = !runnable.is_empty()
                && runnable.iter().all(|b| {
                    installs
                        .iter()
                        .any(|i| i.manifest_digest == manifest && i.backend == *b)
                });
            if params.installed.is_some_and(|wanted| wanted != installed) {
                continue;
            }
            let install_state = if installed {
                "installed"
            } else if installs.iter().any(|i| i.manifest_digest != manifest) {
                "stale"
            } else {
                "not_installed"
            };
            let mut backends = Vec::new();
            for b in &entry.backends {
                let installed = installs
                    .iter()
                    .any(|i| i.manifest_digest == manifest && i.backend == b.backend);
                let check = if installed {
                    catalog_self_check_projection(&state, entry, b)?
                } else {
                    Value::Null
                };
                let refusal = catalog_lane_backend_reason(
                    &state.runtime,
                    entry,
                    b,
                    synapse_core::Platform::current(),
                );
                let mut row = json!({"backend":b.backend,"lane_id":b.lane_id(&entry.id),"fingerprint":b.fingerprint,"runnable":refusal.is_none(),"reason":refusal.as_ref().map(|r| r.code),"installed":installed,"self_check":check});
                b.project_variant(&mut row);
                if refusal.is_none() {
                    state.runtime.certified_lanes.project(&b.engine, &mut row);
                }
                if let Some(refusal) = refusal.filter(|r| !r.details.is_empty()) {
                    row["reason_details"] = json!(refusal.details);
                }
                if let Some(duration) = b.effective_max_duration_ms() {
                    row["max_duration_ms"] = json!(duration);
                }
                backends.push(row);
            }
            let download_bytes =
                crate::catalog_downloads::catalog_download_bytes(&state, entry, &runnable)?;
            let mut row = json!({"id":entry.id,"task":entry.task,"name":entry.name,"description":entry.description,"default_for_task":entry.default_for_task,"upstream":entry.upstream,"manifest_digest":manifest,"download_bytes":download_bytes,"install_state":install_state,"backends":backends});
            if let Some(job) = state
                .store
                .active_download_job(&catalog_request_digest(entry))
                .map_err(catalog_store_error)?
            {
                row["download_job_id"] = json!(job.job_id);
            }
            rows.push(row);
        }
        rows.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
        Ok::<_, WireOperationError>(
            json!({"catalog_revision":state.runtime.release_catalog.catalog_revision,"models":rows}),
        )
    })();
    match result {
        Ok(v) => result_outcome(v),
        Err(e) => result_outcome(error_payload(&state, e)),
    }
}

pub(crate) fn sync_installed_catalog_slots(state: &ModuleState) -> Result<(), WireOperationError> {
    for entry in &state.runtime.release_catalog.models {
        for backend in &entry.backends {
            if backend.asr.is_some() {
                // ASR owns a direct speech host, not a legacy Parakeet or embedding slot.
                continue;
            }
            if catalog_lane_backend_reason(
                &state.runtime,
                entry,
                backend,
                synapse_core::Platform::current(),
            )
            .is_some()
                || current_catalog_install(state, entry, &backend.backend)?.is_none()
            {
                continue;
            }
            let id = backend.lane_id(&entry.id);
            if model_slot_snapshot(&state.runtime, &id).is_some() {
                continue;
            }
            let mut spec = catalog_lane_spec(state, entry, backend, false)?;
            // Unloaded rows expose the fingerprint declared by the catalog backend.
            // Loading recomputes it from verified artifact and tokenizer bytes and
            // rejects a different value before invoking the engine.
            spec.fingerprint = Fingerprint(backend.fingerprint.clone());
            register_runtime_catalog_model(&state.runtime, spec)?;
        }
    }
    Ok(())
}
/// Installed catalog lanes that passed a self-check before, but have no result
/// under their current key. The key includes the OS build, so an OS update
/// leaves every lane in use here, and `models.list` reports it `certified:
/// false` until something loads it. A consumer that gates on that flag never
/// sends the request that would load it, so startup checks these lanes itself.
/// Lanes that never passed (fresh installs) are left to load on first use.
pub(crate) fn catalog_lanes_needing_revalidation(
    state: &ModuleState,
) -> Result<Vec<(catalog::CatalogEntry, catalog::CatalogBackend)>, WireOperationError> {
    let mut lanes = Vec::new();
    for entry in &state.runtime.release_catalog.models {
        for backend in &entry.backends {
            if catalog_lane_backend_reason(
                &state.runtime,
                entry,
                backend,
                synapse_core::Platform::current(),
            )
            .is_some()
                || current_catalog_install(state, entry, &backend.backend)?.is_none()
                || catalog_self_check_projection(state, entry, backend)?["state"] != "pending"
            {
                continue;
            }
            let passed_before: bool = state
                .store
                .sqlite()
                .with_conn(|conn| {
                    conn.query_row(
                        "SELECT EXISTS(SELECT 1 FROM catalog_self_checks \
                         WHERE catalog_id=?1 AND backend=?2 AND state='passed')",
                        [&entry.id, &backend.backend],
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

/// Loads and self-checks, one at a time, every lane
/// `catalog_lanes_needing_revalidation` names. It goes through the same
/// single-flight path a request takes, so a request arriving meanwhile joins
/// the check instead of starting a second one, and lanes on Apple's Neural
/// Engine still go through the supervisor that caps how many compiled programs
/// the chip holds and runs one compile at a time.
pub(crate) fn start_catalog_revalidation(state: Arc<ModuleState>) {
    // Detached: it ends once each named lane is checked, and a module stop
    // drops it with the runtime.
    tokio::spawn(async move {
        let lanes = match catalog_lanes_needing_revalidation(&state) {
            Ok(lanes) => lanes,
            Err(error) => {
                tracing::warn!(target: "catalog", error = %error.message,
                    "catalog revalidation skipped: could not list lanes");
                let _ = tokio::task::spawn_blocking(move || diagnostics_findings::refresh(&state))
                    .await;
                return;
            }
        };
        for (entry, backend) in lanes {
            let lane = backend.lane_id(&entry.id);
            tracing::info!(target: "catalog", model_id = %lane,
                "catalog self-check scheduled: no result for the current key");
            match revalidate_catalog_lane(state.clone(), entry, backend).await {
                Ok(()) => tracing::info!(target: "catalog", model_id = %lane,
                    "catalog self-check passed at startup"),
                Err(error) => tracing::warn!(target: "catalog", model_id = %lane,
                    code = %error.code, error = %error.message,
                    "catalog self-check at startup did not pass"),
            }
        }
        let _ = tokio::task::spawn_blocking(move || diagnostics_findings::refresh(&state)).await;
    });
}

/// Speech lanes have no embedding model slot: their self-check belongs to the
/// media lane owner that serves `media.submit`, not to the embedding loader.
pub(crate) async fn revalidate_catalog_lane(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
) -> Result<(), WireOperationError> {
    if backend.asr.is_some() {
        let id = backend.lane_id(&entry.id);
        let pause = lane_pause::admit(&state.runtime, &id)?;
        let serving = lane_serving_gate(&state.runtime, &id)
            .try_read_owned()
            .map_err(|_| transient_model_load_error("ASR lane is busy; revalidation skipped"))?;
        return tokio::task::spawn_blocking(move || {
            let _guards = (pause, serving);
            catalog::qwen_asr::ensure_host(&state, &entry, &backend).map(|_| ())
        })
        .await
        .map_err(|error| transient_model_load_error(format!("ASR revalidation: {error}")))?;
    }
    if entry.task == "transcribe" {
        return media_jobs::revalidate(state, entry, backend).await;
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
    let failed = state.store.fail_interrupted_download_jobs(
        state.module_generation,
        &error,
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
    if let Some((entry, backend)) = resolved_catalog_lane(&state.runtime, &id) {
        if entry.task == "transcribe" {
            let object = row.as_object_mut().expect("catalog row");
            for field in [
                "max_tokens",
                "max_tokens_source",
                "recommended_batch",
                "bucket_ladder",
                "dims",
                "pooling",
                "normalize",
                "attention_units",
            ] {
                object.remove(field);
            }
            row["max_duration_ms"] = json!(backend
                .effective_max_duration_ms()
                .expect("transcribe duration"));
        }
        let check = catalog_self_check_projection(state, entry, backend)?;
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
        row["fingerprints"] = json!([backend.fingerprint]);
    } else if model_slot_snapshot(&state.runtime, &id)
        .is_some_and(|s| matches!(s.spec.task.as_str(), "embed" | "rerank"))
    {
        row["self_check"] = json!({"state":"not_applicable","checked_at_ms":null,"reason":null});
    }
    Ok(())
}
