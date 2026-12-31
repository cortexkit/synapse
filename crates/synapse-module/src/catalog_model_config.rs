use super::*;

pub(crate) fn sync_and_load_catalog_models(
    store: &SynapseStore,
    config: &ModuleConfig,
    catalog: &catalog::Catalog,
    cache: &ModelCache,
) -> Result<Vec<StoredModelConfig>, ModuleError> {
    let now = now_ms();
    let mut current = BTreeSet::new();
    for (index, preload) in config.preload_models.clone().into_iter().enumerate() {
        let id = preload_model_id(index, &preload);
        if catalog.is_reserved_id(&id) {
            return Err(reserved_preload_id(&id));
        }
        let engine = canonical_engine_name(&preload.engine);
        let task = parse_model_task(preload.task.as_deref(), &engine, &id)?;
        if matches!(task, ModelTask::Embed | ModelTask::Rerank)
            && !store::OWNED_EMBED_RERANK_ENGINES.contains(&engine.as_str())
        {
            tracing::warn!(model_id=%id,%engine,"skipping preload_models entry with disallowed embed/rerank engine");
            continue;
        }
        // The settings were accepted, so what fails here is a file: on a drive
        // that isn't connected, deleted or damaged. The other models still work.
        let spec = match build_preload_catalog_model(index, preload, &config.inline, &config.jobs) {
            Ok(spec) => spec,
            Err(error) => {
                tracing::warn!(target: "config", model_id=%id, %error,
                    "startup model left out: its files can't be used; make them readable and restart the engine");
                continue;
            }
        };
        store.upsert_model(&spec, now)?;
        current.insert(id);
    }

    let mut normalized = Vec::new();
    let reconciled = store.reconcile_persisted_registrations(
        &|id| catalog.is_reserved_id(id),
        // An entry left out above must not come back from its old row either:
        // that row can name an executable the settings no longer do.
        &|id| current.contains(id),
        &CatalogCache(cache),
    )?;
    for id in &reconciled.unlisted {
        tracing::info!(target: "config", model_id=%id, "removed a startup model that the settings no longer provide");
    }
    for (id, engine) in &reconciled.deleted {
        tracing::warn!(model_id=%id,%engine,"deleted persisted registration with disallowed embed/rerank engine");
    }
    for id in &reconciled.skipped_reserved {
        tracing::warn!(model_id=%id,"skipping persisted catalog-reserved registration");
    }
    for model in reconciled.registrable {
        let refreshed = normalize_catalog_model(model.clone(), &config.inline, &config.jobs)?;
        if refreshed != model {
            store.upsert_model(&refreshed, now)?;
        }
        normalized.push(refreshed);
    }
    Ok(normalized)
}

/// Refuses startup models whose entries are wrong in themselves, whatever the
/// disk holds. Trouble with the files an entry names is not the settings'
/// fault, so it is found when the engine starts.
pub(crate) fn check_preload_entries(config: &ModuleConfig) -> Result<(), ModuleError> {
    let catalog = runtime_release_catalog();
    let mut ids = BTreeSet::new();
    for (index, preload) in config.preload_models.iter().enumerate() {
        let model_id = preload_model_id(index, preload);
        // The later one would replace the earlier one, or serve in its place
        // whenever the files of only one of them can be read.
        if !ids.insert(model_id.clone()) {
            return Err(ModuleError::Config(format!(
                "two startup models in preload_models have the model_id '{model_id}'; give each one its own"
            )));
        }
        if catalog
            .as_ref()
            .is_ok_and(|catalog| catalog.is_reserved_id(&model_id))
        {
            return Err(reserved_preload_id(&model_id));
        }
        check_preload_entry(index, preload, &config.inline, &config.jobs).map_err(|error| {
            let reason = match error {
                ModuleError::Config(reason) => reason,
                other => other.to_string(),
            };
            ModuleError::Config(format!("preload model_id '{model_id}': {reason}"))
        })?;
    }
    Ok(())
}

fn preload_model_id(index: usize, preload: &PreloadModelConfig) -> String {
    preload
        .model_id
        .clone()
        .unwrap_or_else(|| format!("{}-{index}", preload.engine))
}

fn reserved_preload_id(id: &str) -> ModuleError {
    ModuleError::Config(format!(
        "preload_models entry '{id}' uses a catalog-reserved id; use models.download"
    ))
}

fn check_preload_entry(
    index: usize,
    preload: &PreloadModelConfig,
    inline: &InlineConfig,
    jobs: &JobConfig,
) -> Result<(), ModuleError> {
    let entry = PreloadEntry::parse(index, preload)?;
    if matches!(entry.task, ModelTask::Embed | ModelTask::Rerank)
        && !store::OWNED_EMBED_RERANK_ENGINES.contains(&entry.engine_name.as_str())
    {
        // The start skips these with a warning, so they don't refuse settings.
        return Ok(());
    }
    let owned = match entry.catalog {
        Some(catalog) => {
            Some(catalog.owned_config(preload.execution.as_deref(), preload.attention_units)?)
        }
        None if entry.engine_name == CUDA_WORKER_ENGINE => Some(preload_cuda_config(preload)?),
        None => None,
    };
    let artifact_digest = match (&preload.artifact_digest, entry.catalog) {
        (Some(declared), _) => normalize_digest(declared),
        (None, Some(catalog)) => catalog.artifact_digest(),
        (None, None) => String::new(),
    };
    // The result is thrown away: only the checks matter, and none of them
    // depends on the digests that would come from the files.
    build_stored_model_config(
        entry.model_id,
        &entry.engine_name,
        entry.task,
        artifact_digest,
        String::new(),
        String::new(),
        ModelAssetLocator::LocalPath {
            path: preload.model_path.clone(),
        },
        ModelAssetLocator::LocalPath {
            path: preload.tokenizer_path.clone(),
        },
        String::new(),
        String::new(),
        entry.pooling,
        entry.normalize,
        entry.max_tokens,
        String::new(),
        false,
        None,
        None,
        Vec::new(),
        owned,
        inline,
        jobs,
    )
    .map(|_| ())
}

fn preload_cuda_config(preload: &PreloadModelConfig) -> Result<OwnedCatalogConfig, ModuleError> {
    owned_cuda_catalog_config(
        preload.family.as_deref(),
        preload.dtype.as_deref(),
        preload.execution.as_deref(),
        preload.attention_units,
        OwnedCudaDeclaredIdentity {
            kernel_revision: preload.kernel_revision.as_deref(),
            ptx_virtual_arch: preload.ptx_virtual_arch.as_deref(),
            minimum_device_cc: preload.minimum_device_cc,
            minimum_cuda_driver_api: preload.minimum_cuda_driver_api,
        },
    )
}

/// The parts of a startup model that its settings entry alone decides.
struct PreloadEntry {
    model_id: String,
    engine_name: String,
    task: ModelTask,
    pooling: WorkerPooling,
    normalize: bool,
    catalog: Option<&'static CatalogProfile>,
    max_tokens: usize,
}

impl PreloadEntry {
    fn parse(index: usize, preload: &PreloadModelConfig) -> Result<Self, ModuleError> {
        let model_id = preload_model_id(index, preload);
        let engine_name = canonical_engine_name(&preload.engine);
        let task = parse_model_task(preload.task.as_deref(), &engine_name, &model_id)?;
        let pooling = parse_pooling(preload.pooling.as_deref().unwrap_or("mean"))?;
        let normalize = preload.normalize.unwrap_or(true);
        let catalog = preload
            .profile
            .as_deref()
            .filter(|profile| !is_test_preload_profile(&engine_name, profile))
            .map(CatalogProfile::load)
            .transpose()?;
        if let Some(catalog) = catalog {
            catalog.validate(&engine_name, task, pooling, normalize, preload.max_tokens)?;
            if catalog.slug == "qwen3-reranker-0.6b" && preload.prompt_template.is_some() {
                return Err(ModuleError::Config(
                    "catalog Qwen3 rerank refuses prompt_template".into(),
                ));
            }
        }
        let max_tokens = catalog.map_or_else(|| preload.max_tokens.unwrap_or(512), |_| 8192);
        Ok(Self {
            model_id,
            engine_name,
            task,
            pooling,
            normalize,
            catalog,
            max_tokens,
        })
    }
}

pub(crate) fn build_preload_catalog_model(
    index: usize,
    preload: PreloadModelConfig,
    inline: &InlineConfig,
    jobs: &JobConfig,
) -> Result<StoredModelConfig, ModuleError> {
    let PreloadEntry {
        model_id,
        engine_name,
        task,
        pooling,
        normalize,
        catalog,
        max_tokens,
    } = PreloadEntry::parse(index, &preload)?;
    let artifact_format = preload
        .format
        .clone()
        .unwrap_or_else(|| default_artifact_format(&engine_name));
    let artifact_digest = match preload.artifact_digest.clone() {
        Some(digest) => normalize_digest(&digest),
        None => format!("sha256:{}", sha256_file(&preload.model_path)?),
    };
    let owned = if let Some(catalog) = &catalog {
        Some(catalog.owned_config(preload.execution.as_deref(), preload.attention_units)?)
    } else {
        (engine_name == "owned-metal" || engine_name == CUDA_WORKER_ENGINE)
            .then(|| {
                if engine_name == CUDA_WORKER_ENGINE {
                    preload_cuda_config(&preload)
                } else {
                    owned_catalog_config(
                        &preload.model_path,
                        preload.family.as_deref(),
                        preload.dtype.as_deref(),
                        preload.execution.as_deref(),
                        preload.attention_units,
                        None,
                        Vec::new(),
                    )
                }
            })
            .transpose()?
    };
    let tokenizer_max_tokens = if catalog.is_some() {
        usize::MAX
    } else {
        owned_tokenizer_max_tokens(max_tokens, owned.as_ref())
    };
    let tokenizer = shared_tokenizer(
        &preload.tokenizer_path,
        TokenizerConfig {
            max_tokens: tokenizer_max_tokens,
        },
    )?;
    if let Some(catalog) = &catalog {
        catalog.validate_readout(&tokenizer)?;
    }
    let quant = preload.quant.clone().unwrap_or_else(|| {
        owned
            .as_ref()
            .map(|profile| profile.dtype.as_str().to_string())
            .unwrap_or_else(|| default_quant(&engine_name))
    });
    let declared_llama_backend = (engine_name == LLAMA_ENGINE)
        .then(|| preload.backend.clone())
        .flatten();
    let mut spec = build_stored_model_config(
        model_id,
        &engine_name,
        task,
        artifact_digest,
        artifact_format,
        format!("sha256:{}", tokenizer.sanitized_sha256()),
        ModelAssetLocator::LocalPath {
            path: preload.model_path.clone(),
        },
        ModelAssetLocator::LocalPath {
            path: preload.tokenizer_path.clone(),
        },
        local_file_url(&preload.model_path),
        local_file_url(&preload.tokenizer_path),
        pooling,
        normalize,
        max_tokens,
        quant,
        false,
        preload.worker_bin.clone(),
        preload.worker_runtime_dir.clone(),
        Vec::new(),
        owned,
        inline,
        jobs,
    )?;
    #[cfg(feature = "test-support")]
    if preload
        .profile
        .as_deref()
        .is_some_and(|profile| test_deterministic::is_profile(&engine_name, profile))
    {
        spec.engine_identity
            .build_flags
            .insert("profile".into(), test_deterministic::PROFILE.into());
    }
    if let Some(backend) = declared_llama_backend {
        spec.engine_identity
            .build_flags
            .insert("backend".to_string(), backend);
    }
    Ok(spec)
}

pub(crate) fn normalize_catalog_model(
    model: StoredModelConfig,
    inline: &InlineConfig,
    jobs: &JobConfig,
) -> Result<StoredModelConfig, ModuleError> {
    #[cfg(feature = "test-support")]
    if model
        .engine_identity
        .build_flags
        .get("profile")
        .is_some_and(|profile| test_deterministic::is_profile(&model.engine, profile))
    {
        return Ok(model);
    }
    if model.engine_identity.build_flags.contains_key("profile") {
        let catalog = CatalogProfile::load(&model.engine_identity.build_flags["profile"])?;
        let task = parse_model_task(Some(&model.task), &model.engine, &model.model_id)?;
        let pooling = parse_pooling(&model.pooling)?;
        catalog.validate(
            &model.engine,
            task,
            pooling,
            model.normalize,
            Some(model.max_tokens),
        )?;
        let owned = catalog.owned_config(
            model.owned_execution.as_deref(),
            model.owned_attention_units,
        )?;
        return build_stored_model_config(
            model.model_id,
            &model.engine,
            task,
            model.artifact_digest,
            model.artifact_format,
            model.tokenizer_sanitized_digest,
            model.model_locator,
            model.tokenizer_locator,
            model.model_source_url,
            model.tokenizer_source_url,
            pooling,
            model.normalize,
            model.max_tokens,
            model.quant,
            model.pin,
            model.worker_bin,
            model.worker_runtime_dir,
            model.extra_locators,
            Some(owned),
            inline,
            jobs,
        );
    }
    let engine_name = canonical_engine_name(&model.engine);
    let task = parse_model_task(Some(&model.task), &engine_name, &model.model_id)?;
    let pooling = parse_pooling(&model.pooling)?;
    let owned = if engine_name == "owned-metal" {
        Some(OwnedCatalogConfig {
            family: OwnedFamily::parse(model.owned_family.as_deref().ok_or_else(|| {
                ModuleError::Config("owned-metal catalog entry is missing family".to_string())
            })?)
            .map_err(|error| ModuleError::Config(error.to_string()))?,
            dtype: OwnedDType::parse(model.owned_dtype.as_deref().ok_or_else(|| {
                ModuleError::Config("owned-metal catalog entry is missing dtype".to_string())
            })?)
            .map_err(|error| ModuleError::Config(error.to_string()))?,
            projections: stored_projection_dtype(&model.engine_identity),
            execution: model
                .owned_execution
                .clone()
                .unwrap_or_else(|| "explicit".to_string()),
            attention_units: model
                .owned_attention_units
                .unwrap_or(OWNED_DEFAULT_ATTENTION_UNITS),
            config_locator: model.config_locator.clone(),
            extra_locators: model.extra_locators.clone(),
            identity_override: None,
        })
    } else if engine_name == CUDA_WORKER_ENGINE {
        let mut profile = owned_cuda_catalog_config(
            model.owned_family.as_deref(),
            model.owned_dtype.as_deref(),
            model.owned_execution.as_deref(),
            model.owned_attention_units,
            OwnedCudaDeclaredIdentity {
                kernel_revision: model
                    .engine_identity
                    .build_flags
                    .get("kernel_revision")
                    .map(String::as_str),
                ptx_virtual_arch: model
                    .engine_identity
                    .build_flags
                    .get("ptx_virtual_arch")
                    .map(String::as_str),
                minimum_device_cc: model
                    .engine_identity
                    .build_flags
                    .get("minimum_device_cc")
                    .and_then(|value| value.parse().ok()),
                minimum_cuda_driver_api: model
                    .engine_identity
                    .build_flags
                    .get("minimum_cuda_driver_api")
                    .and_then(|value| value.parse().ok()),
            },
        )?;
        profile.config_locator = model.config_locator.clone();
        profile.extra_locators = model.extra_locators.clone();
        Some(profile)
    } else {
        None
    };
    let declared_llama_backend = (engine_name == LLAMA_ENGINE)
        .then(|| model.engine_identity.build_flags.get("backend").cloned())
        .flatten();
    let mut spec = build_stored_model_config(
        model.model_id,
        &engine_name,
        task,
        normalize_digest(&model.artifact_digest),
        model.artifact_format,
        normalize_digest(&model.tokenizer_sanitized_digest),
        model.model_locator,
        model.tokenizer_locator,
        model.model_source_url,
        model.tokenizer_source_url,
        pooling,
        model.normalize,
        model.max_tokens,
        model.quant,
        model.pin,
        model.worker_bin,
        model.worker_runtime_dir,
        model.extra_locators,
        owned,
        inline,
        jobs,
    )?;
    if let Some(backend) = declared_llama_backend {
        spec.engine_identity
            .build_flags
            .insert("backend".to_string(), backend);
    }
    Ok(spec)
}

pub(crate) struct CatalogProfile {
    pub(crate) id: String,
    pub(crate) slug: String,
    pub(crate) manifest: &'static Value,
    pub(crate) typed: &'static synapse_parity::manifest::Manifest,
}

fn is_test_preload_profile(_engine: &str, _profile: &str) -> bool {
    #[cfg(feature = "test-support")]
    return test_deterministic::is_profile(_engine, _profile);
    #[cfg(not(feature = "test-support"))]
    false
}

pub(crate) fn release_profile(identity: &EngineIdentity) -> Option<&str> {
    identity
        .build_flags
        .get("profile")
        .map(String::as_str)
        .filter(|profile| !is_test_preload_profile(&identity.engine, profile))
}

type ProfileCell = OnceLock<Result<CatalogProfile, String>>;
pub(crate) type CatalogManifest = synapse_parity::manifest::Manifest;

impl CatalogProfile {
    pub(crate) fn load(id: &str) -> Result<&'static Self, ModuleError> {
        static PROFILES: LazyLock<BTreeMap<&'static str, ProfileCell>> = LazyLock::new(|| {
            synapse_parity::manifest::compiled().map_or_else(
                |_| BTreeMap::new(),
                |manifest| {
                    let profiles = manifest.typed.profiles.keys();
                    profiles.map(|id| (id.as_str(), OnceLock::new())).collect()
                },
            )
        });
        let synapse_parity::manifest::Compiled {
            typed,
            json: manifest,
        } = synapse_parity::manifest::compiled()
            .map_err(|error| ModuleError::Config(error.to_string()))?;
        // Only manifest keys have cache slots; arbitrary request IDs cannot grow the cache.
        let cell = PROFILES.get(id).ok_or_else(|| {
            ModuleError::Config(format!("model_unsupported: unknown profile {id}"))
        })?;
        cell.get_or_init(|| {
            let slug = manifest["profiles"][id]["model"]
                .as_str()
                .ok_or_else(|| "profile missing model".to_string())?;
            Self::validate_template(typed, slug)?;
            Ok(Self {
                id: id.into(),
                slug: slug.into(),
                manifest,
                typed,
            })
        })
        .as_ref()
        .map_err(|e| ModuleError::Config(e.clone()))
    }

    pub(crate) fn validate_template(typed: &CatalogManifest, slug: &str) -> Result<(), String> {
        if slug == "qwen3-reranker-0.6b" {
            let model = typed.model(slug).map_err(|error| error.to_string())?;
            let template = model
                .grammar()
                .map_err(|error| error.to_string())?
                .template
                .as_ref()
                .ok_or_else(|| "qwen_template_mismatch: missing template".to_string())?;
            synapse_parity::oracle::check_template(
                template,
                include_str!("../../../bench/parity/oracles/qwen3-reranker-0.6b-README.md"),
            )
            .map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    pub(crate) fn validate_readout(
        &self,
        tokenizer: &SanitizedTokenizer,
    ) -> Result<(), ModuleError> {
        Self::validate_model_readout(&self.slug, self.model(), tokenizer)
    }

    pub(crate) fn validate_model_readout(
        slug: &str,
        model: &Value,
        tokenizer: &SanitizedTokenizer,
    ) -> Result<(), ModuleError> {
        if slug == "qwen3-reranker-0.6b" {
            for role in ["yes", "no"] {
                let token = &model["grammar"]["readout"][role];
                let ids = tokenizer
                    .tokenizer()
                    .encode(token["text"].as_str().expect("readout text"), false)
                    .map_err(|error| ModuleError::Config(error.to_string()))?;
                if ids.get_ids() != [token["id"].as_u64().expect("readout id") as u32] {
                    return Err(ModuleError::Config(
                        "qwen_readout_mismatch: yes/no must resolve to their pinned single ids"
                            .into(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn profile(&self) -> &Value {
        &self.manifest["profiles"][&self.id]
    }
    pub(crate) fn model(&self) -> &Value {
        &self.manifest["models"][&self.slug]
    }
    pub(crate) fn artifact_digest(&self) -> String {
        self.profile()["converted_package_digest"]
            .as_str()
            .unwrap_or_else(|| {
                self.model()["checkpoint_digest"]
                    .as_str()
                    .expect("manifest checkpoint digest")
            })
            .into()
    }
    pub(crate) fn validate(
        &self,
        engine: &str,
        task: ModelTask,
        pooling: WorkerPooling,
        normalize: bool,
        max_tokens: Option<usize>,
    ) -> Result<(), ModuleError> {
        let expected_pooling = match self.model()["grammar"]["pooling"].as_str() {
            Some("cls") => "cls",
            Some("masked_mean") => "mean",
            Some("last_non_pad") => "last",
            _ => return Err(ModuleError::Config("manifest pooling unsupported".into())),
        };
        if self.typed.profiles[&self.id].lane.engine() != engine
            || self.model()["operation"] != task.as_str()
            || pooling.as_str() != expected_pooling
            || normalize != (self.model()["output"]["normalization"] == "l2")
            || max_tokens.is_some_and(|limit| limit != 8192)
        {
            return Err(ModuleError::Config("catalog entry disagrees with manifest engine, task, pooling, normalize or max_tokens".into()));
        }
        Ok(())
    }

    pub(crate) fn owned_config(
        &self,
        execution: Option<&str>,
        attention_units: Option<usize>,
    ) -> Result<OwnedCatalogConfig, ModuleError> {
        if self.model()["operation"] == "transcribe" {
            return Err(ModuleError::Config(format!(
                "{}: transcribe lane has no embed owned config",
                self.slug
            )));
        }
        let family = if self.model()["architecture"]["family"] == "qwen3" {
            OwnedFamily::Qwen3
        } else {
            OwnedFamily::GteModernBert
        };
        let dtype = OwnedDType::parse(
            self.profile()["storage_dtype"]
                .as_str()
                .expect("manifest storage dtype"),
        )
        .map_err(|error| ModuleError::Config(error.to_string()))?;
        let lane = self.typed.profiles[&self.id].lane.engine();
        let projections = if lane == "owned-metal" {
            catalog_projection_dtype(family, dtype)
        } else {
            ProjectionDtype::F32
        };
        let mut identity = if lane == "owned-metal" {
            synapse_engine_owned::engine_identity_with_attention(
                family,
                dtype,
                projections,
                self.f16_attention(),
            )
        } else if lane == "owned-cuda" {
            owned_cuda_engine_identity(
                family.as_str(),
                dtype.as_str(),
                synapse_core::CUDA_KERNEL_REVISION,
            )
        } else {
            catalog_model_engine_identity(lane)?
        };
        // StoredModelConfig already persists engine build flags. Store the profile
        // there so reloads retain the token-composition rules and the package
        // identity sent to the worker when loading weights.
        identity
            .build_flags
            .insert("profile".into(), self.id.clone());
        identity.build_flags.insert(
            "compute_dtype".into(),
            self.profile()["compute_dtype"]
                .as_str()
                .expect("manifest compute dtype")
                .into(),
        );
        identity
            .build_flags
            .insert("storage_dtype".into(), dtype.as_str().into());
        // `execution` picks between owned-metal's in-process modes, and the
        // catalog declares `explicit` on every backend. The CUDA engine only
        // runs inside its supervised worker, and owned_cuda_catalog_config
        // refuses anything else when the lane loads, so a CUDA profile always
        // records `supervised`. Execution is not part of the numeric profile,
        // so this does not change the lane fingerprint.
        let execution = if lane == CUDA_WORKER_ENGINE {
            "supervised"
        } else {
            execution.unwrap_or("explicit")
        };
        Ok(OwnedCatalogConfig {
            family,
            dtype,
            projections,
            execution: execution.into(),
            // A catalog profile always serves up to 8192 tokens, and the engine
            // refuses to load a model whose attention budget can't cover
            // max_tokens squared. The generic default (sized for legacy lanes)
            // is far smaller, so a profile preload that doesn't set the budget
            // would fail to load at all; default it to what the profile needs.
            attention_units: attention_units.unwrap_or(8192 * 8192),
            config_locator: None,
            extra_locators: Vec::new(),
            identity_override: Some(identity),
        })
    }

    pub(crate) fn transcribe_config(&self) -> Result<TranscribeCatalogConfig, ModuleError> {
        if self.model()["operation"] != "transcribe" {
            return Err(ModuleError::Config(format!(
                "{}: embed/rerank lane has no transcribe config",
                self.slug
            )));
        }
        let profile = transcribe_host::TranscribeProfile::pinned(&self.id)
            .map_err(|error| ModuleError::Config(error.to_string()))?;
        let dtype = OwnedDType::parse(
            self.profile()["storage_dtype"]
                .as_str()
                .expect("storage dtype"),
        )
        .map_err(|error| ModuleError::Config(error.to_string()))?;
        let lane = profile.lane.as_str();
        let revision = profile.kernel_revision.as_str();
        let mut identity = match lane {
            "owned-metal" => EngineIdentity {
                engine: lane.into(),
                version: synapse_engine_owned::ENGINE_VERSION.into(),
                build_flags: BTreeMap::from([
                    ("backend".into(), "metal-mpsgraph".into()),
                    ("family".into(), "parakeet-tdt".into()),
                    ("dtype".into(), dtype.as_str().into()),
                    ("kernel_revision".into(), revision.into()),
                    ("risk_class".into(), "abort_safe".into()),
                ]),
            },
            "owned-cuda" => owned_cuda_engine_identity("parakeet-tdt", dtype.as_str(), revision),
            _ => worker_catalog_identity(
                lane,
                revision,
                &[("family", "parakeet-tdt"), ("kernel_revision", revision)],
            ),
        };
        identity.build_flags.extend([
            ("profile".into(), self.id.clone()),
            (
                "compute_dtype".into(),
                self.profile()["compute_dtype"]
                    .as_str()
                    .expect("compute dtype")
                    .into(),
            ),
            ("storage_dtype".into(), dtype.as_str().into()),
        ]);
        Ok(TranscribeCatalogConfig {
            family: "parakeet-tdt",
            dtype,
            max_encoder_frames: profile.max_encoder_frames,
            execution: if lane == "owned-metal" {
                "explicit"
            } else {
                "supervised"
            }
            .into(),
            identity,
        })
    }

    pub(crate) fn transcribe_numeric_profile(
        &self,
        config: &TranscribeCatalogConfig,
    ) -> NumericProfile {
        let mut numeric = serde_json::from_value(json!({
            "model_digest": self.artifact_digest(), "quant": config.dtype.as_str(),
            "engine": config.identity, "sanitized_tokenizer_digest": "",
            "pooling": {"custom": "none"}, "normalization": "none",
            "dtype": config.dtype.as_str(), "flash_attention": "disabled",
            "certified_shape": {"max_context_tokens": config.max_encoder_frames,
                "max_batch_tokens": config.max_encoder_frames, "max_micro_batch_tokens": config.max_encoder_frames,
                "max_sequences": 1}, "thread_policy": "balanced",
        })).expect("transcribe numeric profile");
        self.apply_numeric_profile(&mut numeric);
        numeric
    }

    pub(crate) fn apply_numeric_profile(&self, numeric: &mut NumericProfile) {
        if self.model()["operation"] == "transcribe" {
            let config = self
                .transcribe_config()
                .expect("validated transcribe profile");
            numeric.model_digest = self.model()["checkpoint_digest"]
                .as_str()
                .expect("checkpoint digest")
                .into();
            numeric.operation = Some("transcribe".into());
            numeric.input_grammar = None;
            numeric.prompt_template = None;
            numeric.kernel_revision = Some(config.identity.build_flags["kernel_revision"].clone());
            numeric.speech_frontend = Some(synapse_speech::SPEECH_FRONTEND_REVISION.into());
            numeric.decode_rule = Some(synapse_speech::DECODE_RULE_REVISION.into());
            numeric.sanitized_tokenizer_digest = self.model()["tokenizer_digest"]
                .as_str()
                .expect("tokenizer digest")
                .into();
            numeric.pooling = PoolingStrategy::Custom("none".into());
            numeric.normalization = NormalizationMode::None;
            let frames = config.max_encoder_frames as u32;
            numeric.certified_shape = CertifiedShapeEnvelope {
                max_context_tokens: frames,
                max_batch_tokens: frames,
                max_micro_batch_tokens: frames,
                max_sequences: 1,
            };
            numeric.rotation = self.profile()["rotation"].as_str().map(str::to_string);
            numeric.converted_package_digest = self.profile()["converted_package_digest"]
                .as_str()
                .map(str::to_string);
            numeric.manifest_profile_digest =
                Some(sha256_hex(&synapse_parity::canonical::canonical_bytes(
                    &self.typed.profile_entry(&self.id).expect("profile entry"),
                )));
            return;
        }
        let input_grammar = format!(
            "synapse-input-grammar-v1:{}",
            self.typed
                .grammar_digest(&self.slug)
                .expect("manifest grammar")
        );
        let rotation = self.profile()["rotation"].as_str();
        let entry = self
            .typed
            .profile_entry(&self.id)
            .expect("manifest profile entry");
        numeric.model_digest = self.model()["checkpoint_digest"]
            .as_str()
            .expect("checkpoint digest")
            .into();
        numeric.operation = Some(
            self.model()["operation"]
                .as_str()
                .expect("operation")
                .into(),
        );
        numeric.input_grammar = Some(input_grammar.clone());
        numeric.prompt_template =
            (self.slug == "gte-reranker-modernbert-base").then_some(input_grammar);
        numeric.rotation = rotation.map(str::to_string);
        numeric.converted_package_digest = self.profile()["converted_package_digest"]
            .as_str()
            .map(str::to_string);
        numeric.manifest_profile_digest = Some(sha256_hex(
            &synapse_parity::canonical::canonical_bytes(&entry),
        ));
        numeric.kernel_revision = Some(self.kernel_revision());
    }

    fn f16_attention(&self) -> bool {
        self.typed.profiles[&self.id].fused_attention_dtype
            == Some(synapse_parity::manifest::DType::F16)
    }

    /// The revision of the kernels that an embedding or reranking lane runs on.
    fn kernel_revision(&self) -> String {
        match self.typed.profiles[&self.id].lane.engine() {
            // Precision overrides distinguish the graph without renumbering old lanes.
            "owned-metal" => synapse_engine_owned::metal_kernel_revision_with_attention(
                catalog_projection_dtype(
                    if self.model()["architecture"]["family"] == "qwen3" {
                        OwnedFamily::Qwen3
                    } else {
                        OwnedFamily::GteModernBert
                    },
                    OwnedDType::parse(
                        self.profile()["storage_dtype"]
                            .as_str()
                            .expect("manifest storage dtype"),
                    )
                    .expect("manifest storage dtype"),
                ),
                self.f16_attention(),
            ),
            "owned-cuda" => synapse_core::CUDA_KERNEL_REVISION.into(),
            "owned-vulkan" => synapse_core::VULKAN_KERNEL_REVISION.into(),
            "ane-direct-worker" => synapse_core::ANE_DIRECT_KERNEL_REVISION.into(),
            _ => unreachable!("manifest lane"),
        }
    }

    /// What the worker of an embedding or reranking lane has to announce. The
    /// lane's fingerprint promises these kernels, so a worker built with others
    /// must not give results under it.
    pub(crate) fn expected_hello(&self) -> synapse_core::ExpectedHelloBinding {
        synapse_core::ExpectedHelloBinding {
            manifest_digest: self.typed.manifest_digest(),
            kernel_revision: self.kernel_revision(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TranscribeCatalogConfig {
    pub(crate) family: &'static str,
    pub(crate) dtype: OwnedDType,
    pub(crate) max_encoder_frames: usize,
    pub(crate) execution: String,
    pub(crate) identity: EngineIdentity,
}

#[derive(Clone, Debug)]
pub(crate) struct OwnedCatalogConfig {
    pub(crate) family: OwnedFamily,
    pub(crate) dtype: OwnedDType,
    /// ModernBERT weight-projection precision. Only catalog lanes opt in to f16
    /// (see `catalog_projection_dtype`); every other lane keeps f32 projections
    /// and an engine identity without a `projection_dtype` flag.
    pub(crate) projections: ProjectionDtype,
    pub(crate) execution: String,
    pub(crate) attention_units: usize,
    pub(crate) config_locator: Option<ModelAssetLocator>,
    pub(crate) extra_locators: Vec<ModelAssetLocator>,
    /// CUDA carries a backend-specific identity while reusing the catalog's
    /// family/dtype storage fields.
    pub(crate) identity_override: Option<EngineIdentity>,
}

/// Projection precision of a catalog Metal lane. Catalog lanes are new lanes, so
/// f16 gte-modernbert catalog lanes opt in to f16 weight projections. Existing
/// profile preloads never come through here and
/// keep the f32 projections their fingerprints were certified on.
pub(crate) fn catalog_projection_dtype(family: OwnedFamily, dtype: OwnedDType) -> ProjectionDtype {
    if family == OwnedFamily::GteModernBert && dtype == OwnedDType::F16 {
        ProjectionDtype::F16
    } else {
        ProjectionDtype::F32
    }
}

/// Projection precision a persisted lane was built with, read back from its
/// engine identity. A lane stored without the flag keeps f32 projections.
pub(crate) fn stored_projection_dtype(identity: &EngineIdentity) -> ProjectionDtype {
    match identity
        .build_flags
        .get(PROJECTION_DTYPE_CONFIG_KEY)
        .map(String::as_str)
    {
        Some("f16") => ProjectionDtype::F16,
        _ => ProjectionDtype::F32,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_stored_model_config(
    model_id: String,
    engine_name: &str,
    task: ModelTask,
    artifact_digest: String,
    artifact_format: String,
    tokenizer_sanitized_digest: String,
    model_locator: ModelAssetLocator,
    tokenizer_locator: ModelAssetLocator,
    model_source_url: String,
    tokenizer_source_url: String,
    pooling: WorkerPooling,
    normalize: bool,
    max_tokens: usize,
    quant: String,
    pin: bool,
    worker_bin: Option<PathBuf>,
    worker_runtime_dir: Option<PathBuf>,
    extra_locators: Vec<ModelAssetLocator>,
    owned: Option<OwnedCatalogConfig>,
    inline: &InlineConfig,
    jobs: &JobConfig,
) -> Result<StoredModelConfig, ModuleError> {
    #[cfg(feature = "test-support")]
    if engine_name == test_deterministic::NAME
        && !matches!(task, ModelTask::Embed | ModelTask::Rerank)
    {
        return Err(ModuleError::Config(
            "test-deterministic supports embedding and rerank only".into(),
        ));
    }
    if engine_name == "owned-metal" && !matches!(task, ModelTask::Embed | ModelTask::Rerank) {
        return Err(ModuleError::Config(
            "owned-metal supports embedding and rerank models only in wave 1".to_string(),
        ));
    }
    if matches!(
        engine_name,
        CUDA_WORKER_ENGINE | "owned-vulkan" | "ane-direct-worker"
    ) && !matches!(task, ModelTask::Embed | ModelTask::Rerank)
    {
        return Err(ModuleError::Config(
            "owned-cuda supports embedding and rerank models only".to_string(),
        ));
    }
    let engine_identity = owned
        .as_ref()
        .and_then(|profile| profile.identity_override.clone())
        .or_else(|| {
            owned.as_ref().map(|profile| {
                engine_identity_with_projections(profile.family, profile.dtype, profile.projections)
            })
        })
        .map_or_else(|| catalog_model_engine_identity(engine_name), Ok)?;
    let catalog = engine_identity
        .build_flags
        .get("profile")
        .map(|id| CatalogProfile::load(id))
        .transpose()?;
    if let Some(catalog) = &catalog {
        catalog.validate(engine_name, task, pooling, normalize, Some(max_tokens))?;
        let expected = catalog.artifact_digest();
        if normalize_digest(&artifact_digest) != normalize_digest(&expected) {
            return Err(ModuleError::Config(
                "package_digest_mismatch: catalog artifact digest disagrees with manifest".into(),
            ));
        }
    }
    let mut numeric_profile = NumericProfile {
        model_digest: artifact_digest.clone(),
        quant,
        engine: engine_identity.clone(),
        sanitized_tokenizer_digest: tokenizer_sanitized_digest.clone(),
        pooling: profile_pooling(pooling),
        normalization: if normalize {
            NormalizationMode::L2
        } else {
            NormalizationMode::None
        },
        dtype: match owned.as_ref().map(|profile| profile.dtype) {
            Some(OwnedDType::F16) => NumericDType::F16,
            Some(OwnedDType::F32) => NumericDType::F32,
            None => match engine_name {
                LLAMA_ENGINE => NumericDType::F16,
                _ => NumericDType::F32,
            },
        },
        flash_attention: FlashAttentionSetting::Disabled,
        certified_shape: CertifiedShapeEnvelope {
            max_context_tokens: max_tokens.min(u32::MAX as usize) as u32,
            max_batch_tokens: inline.max_tokens.min(u32::MAX as u64) as u32,
            max_micro_batch_tokens: jobs.bulk_quantum_tokens.min(u32::MAX as u64) as u32,
            max_sequences: inline.max_items.min(u32::MAX as usize) as u32,
        },
        prompt_template: match task {
            ModelTask::Embed => None,
            ModelTask::Rerank => Some("synapse-rerank-bos-query-sep-doc-eos-v1".to_string()),
            ModelTask::Generate => Some("synapse-microllm-greedy-v1".to_string()),
            ModelTask::ReadPage => None,
        },
        prefix_template: None,
        thread_policy: ThreadPolicyClass::Balanced,
        operation: None,
        input_grammar: None,
        kernel_revision: None,
        rotation: None,
        converted_package_digest: None,
        manifest_profile_digest: None,
        speech_frontend: None,
        decode_rule: None,
    };
    if let Some(catalog) = &catalog {
        catalog.apply_numeric_profile(&mut numeric_profile);
    }
    Ok(StoredModelConfig {
        model_id,
        engine: engine_name.to_string(),
        task: task.as_str().to_string(),
        artifact_digest,
        artifact_format,
        tokenizer_sanitized_digest,
        model_locator,
        tokenizer_locator,
        model_source_url,
        tokenizer_source_url,
        pooling: pooling.as_str().to_string(),
        normalize,
        max_tokens,
        quant: numeric_profile.quant.clone(),
        pin,
        owned_family: owned
            .as_ref()
            .map(|profile| profile.family.as_str().to_string()),
        owned_dtype: owned
            .as_ref()
            .map(|profile| profile.dtype.as_str().to_string()),
        owned_execution: owned.as_ref().map(|profile| profile.execution.clone()),
        owned_attention_units: owned.as_ref().map(|profile| profile.attention_units),
        config_locator: owned
            .as_ref()
            .and_then(|profile| profile.config_locator.clone()),
        extra_locators: if extra_locators.is_empty() {
            owned
                .as_ref()
                .map(|profile| profile.extra_locators.clone())
                .unwrap_or_default()
        } else {
            extra_locators
        },
        engine_identity,
        numeric_profile_id: numeric_profile.numeric_profile_id(),
        fingerprint: numeric_profile.fingerprint(),
        worker_bin,
        worker_runtime_dir,
    })
}

// Call only at new-registration boundaries, never while rebuilding stored
// configs: legacy declarations are part of persisted vector fingerprints.

pub(crate) fn owned_tokenizer_max_tokens(
    max_tokens: usize,
    owned: Option<&OwnedCatalogConfig>,
) -> usize {
    family_tokenizer_max_tokens(max_tokens, owned.map(|profile| profile.family))
}

/// Qwen3 inputs end with a token that the tokenizer doesn't add, so the text
/// gets one token less.
fn family_tokenizer_max_tokens(max_tokens: usize, family: Option<OwnedFamily>) -> usize {
    if family == Some(OwnedFamily::Qwen3) {
        max_tokens.saturating_sub(1).max(1)
    } else {
        max_tokens
    }
}

/// How an embedding or reranking lane of the catalog loads its tokenizer.
/// Tokenizing before the load, checking the files and the load itself use these
/// same settings, which lets them share one tokenizer (see `shared_tokenizer`).
///
/// A lane with a profile has no limit here: truncating could hide an oversized
/// input instead of producing the required refusal for an 8193-token sequence.
pub(crate) fn catalog_tokenizer_config(
    backend: &catalog::CatalogBackend,
) -> Result<TokenizerConfig, WireOperationError> {
    let max_tokens = if backend.profile.is_some() || backend.engine == cpu_host::ENGINE {
        usize::MAX
    } else {
        let family = OwnedFamily::parse(backend.family.as_deref().expect("validated family"))
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        family_tokenizer_max_tokens(
            backend.max_tokens.expect("validated max_tokens") as usize,
            Some(family),
        )
    };
    Ok(TokenizerConfig { max_tokens })
}

pub(crate) fn owned_catalog_config(
    model_path: &Path,
    family: Option<&str>,
    dtype: Option<&str>,
    execution: Option<&str>,
    attention_units: Option<usize>,
    config_locator: Option<ModelAssetLocator>,
    extra_locators: Vec<ModelAssetLocator>,
) -> Result<OwnedCatalogConfig, ModuleError> {
    let detected = synapse_engine_owned::detect_family(model_path)
        .map_err(|error| ModuleError::Config(error.to_string()))?;
    if let Some(family) = family {
        let declared =
            OwnedFamily::parse(family).map_err(|error| ModuleError::Config(error.to_string()))?;
        if declared != detected {
            return Err(ModuleError::Config(format!(
                "declared owned-metal family {} does not match detected family {}",
                declared.as_str(),
                detected.as_str()
            )));
        }
    }
    let dtype = dtype
        .map(OwnedDType::parse)
        .transpose()
        .map_err(|error| ModuleError::Config(error.to_string()))?
        .unwrap_or_else(|| detected.recommended_dtype());
    let execution = execution.unwrap_or("explicit").to_ascii_lowercase();
    if !matches!(execution.as_str(), "explicit" | "lazy") {
        return Err(ModuleError::Config(format!(
            "unsupported owned-metal execution mode '{execution}'"
        )));
    }
    let attention_units = attention_units.unwrap_or(OWNED_DEFAULT_ATTENTION_UNITS);
    Ok(OwnedCatalogConfig {
        family: detected,
        dtype,
        projections: ProjectionDtype::F32,
        execution,
        attention_units,
        config_locator,
        extra_locators,
        identity_override: None,
    })
}

/// Declared CUDA build/floor identity for an owned-cuda catalog entry. Grouped
/// because these four values travel together: they are the PTX build identity
/// and support floors that the entry may declare, and each declared value must
/// match the compiled-in constant exactly (declaring is optional; lying is not).
pub(crate) struct OwnedCudaDeclaredIdentity<'a> {
    pub(crate) kernel_revision: Option<&'a str>,
    pub(crate) ptx_virtual_arch: Option<&'a str>,
    pub(crate) minimum_device_cc: Option<f32>,
    pub(crate) minimum_cuda_driver_api: Option<u32>,
}

pub(crate) fn owned_cuda_catalog_config(
    family: Option<&str>,
    dtype: Option<&str>,
    execution: Option<&str>,
    attention_units: Option<usize>,
    declared: OwnedCudaDeclaredIdentity<'_>,
) -> Result<OwnedCatalogConfig, ModuleError> {
    let OwnedCudaDeclaredIdentity {
        kernel_revision,
        ptx_virtual_arch,
        minimum_device_cc,
        minimum_cuda_driver_api,
    } = declared;
    let family = family.ok_or_else(|| {
        ModuleError::Config("owned-cuda catalog entry is missing family".to_string())
    })?;
    let family =
        OwnedFamily::parse(family).map_err(|error| ModuleError::Config(error.to_string()))?;
    let dtype = dtype.ok_or_else(|| {
        ModuleError::Config("owned-cuda catalog entry is missing dtype".to_string())
    })?;
    let dtype = OwnedDType::parse(dtype).map_err(|error| ModuleError::Config(error.to_string()))?;
    let execution = execution.unwrap_or("supervised").to_ascii_lowercase();
    if execution != "supervised" {
        return Err(ModuleError::Config(
            "owned-cuda requires supervised worker execution".to_string(),
        ));
    }
    let kernel_revision = kernel_revision.unwrap_or("cuda-kernel-v1");
    if kernel_revision.trim().is_empty() {
        return Err(ModuleError::Config(
            "owned-cuda kernel_revision must not be empty".to_string(),
        ));
    }
    if let Some(ptx_virtual_arch) = ptx_virtual_arch {
        if ptx_virtual_arch != OWNED_CUDA_PTX_VIRTUAL_ARCH {
            return Err(ModuleError::Config(format!(
                "owned-cuda requires PTX virtual architecture {}, got {ptx_virtual_arch}",
                OWNED_CUDA_PTX_VIRTUAL_ARCH
            )));
        }
    }
    if let Some(minimum_device_cc) = minimum_device_cc {
        if (minimum_device_cc - OWNED_CUDA_MINIMUM_DEVICE_CC).abs() > f32::EPSILON {
            return Err(ModuleError::Config(format!(
                "owned-cuda requires minimum device compute capability {}, got {minimum_device_cc}",
                OWNED_CUDA_MINIMUM_DEVICE_CC
            )));
        }
    }
    if let Some(minimum_cuda_driver_api) = minimum_cuda_driver_api {
        if minimum_cuda_driver_api != OWNED_CUDA_IDENTITY_DRIVER_API {
            return Err(ModuleError::Config(format!(
                "owned-cuda requires minimum CUDA driver API {}, got {minimum_cuda_driver_api}",
                OWNED_CUDA_IDENTITY_DRIVER_API
            )));
        }
    }
    Ok(OwnedCatalogConfig {
        family,
        dtype,
        projections: ProjectionDtype::F32,
        execution,
        attention_units: attention_units.unwrap_or(OWNED_DEFAULT_ATTENTION_UNITS),
        config_locator: None,
        extra_locators: Vec::new(),
        identity_override: Some(owned_cuda_engine_identity(
            family.as_str(),
            dtype.as_str(),
            kernel_revision,
        )),
    })
}

pub(crate) fn canonical_engine_name(engine: &str) -> String {
    match engine.trim().to_ascii_lowercase().as_str() {
        "llama.cpp" | LLAMA_WORKER_ENGINE => "llama".to_string(),
        // Catalog entries select this engine explicitly. Future hardware probes can
        // populate the same catalog value without changing request dispatch.
        "owned" | "metal" | "owned_metal" => "owned-metal".to_string(),
        CUDA_WORKER_ENGINE | "owned_cuda" | "cuda" => CUDA_WORKER_ENGINE.to_string(),
        "owned-decode" | "owned_metal_decode" | "owned-metal-decode" => {
            "owned-metal-decode".to_string()
        }
        other => other.to_string(),
    }
}

pub(crate) fn default_artifact_format(engine_name: &str) -> String {
    match engine_name {
        #[cfg(feature = "test-support")]
        test_deterministic::NAME => test_deterministic::NAME.into(),
        LLAMA_ENGINE | cpu_host::ENGINE => "gguf".to_string(),
        // The accelerator engines load converted safetensors profile packages.
        "owned-metal" | "owned-cuda" | "owned-vulkan" | synapse_core::ANE_DIRECT_WORKER_ENGINE => {
            "safetensors-package".to_string()
        }
        _ => "onnx".to_string(),
    }
}

fn default_quant(engine_name: &str) -> String {
    match engine_name {
        LLAMA_ENGINE => "f16".to_string(),
        "owned-metal" | "owned-cuda" => "f16".to_string(),
        _ => "fp32".to_string(),
    }
}

pub(crate) fn catalog_model_engine_identity(
    engine_name: &str,
) -> Result<EngineIdentity, ModuleError> {
    match engine_name {
        #[cfg(feature = "test-support")]
        test_deterministic::NAME => Ok(EmbedEngine::identity(
            &test_deterministic::TestDeterministic,
        )),
        LLAMA_ENGINE => Ok(worker_catalog_identity(
            LLAMA_WORKER_ENGINE,
            "protocol-v1",
            &[("transport", worker_catalog_transport())],
        )),
        // These two lanes exist only as catalog lanes, whose fingerprints are pinned
        // in the release manifest and must be identical on every platform that
        // runs them (Vulkan runs on Linux and Windows). The IPC transport differs
        // by OS and does not affect the vectors, so it stays out of the identity.
        // The legacy llama arm above keeps it, because live fingerprints depend on it.
        //
        // The version strings in this function ("protocol-v1", "protocol-v2") are
        // frozen fingerprint inputs, not the worker wire protocol: the workers now
        // speak protocol 3, which HELLO reports separately. They also surface as
        // `provenance.engine.version`. Changing one rotates every pinned fingerprint
        // on that lane and invalidates stored vectors, so leave them as they are.
        "owned-vulkan" | "ane-direct-worker" => {
            Ok(worker_catalog_identity(engine_name, "protocol-v2", &[]))
        }
        "owned-cuda" => Ok(owned_cuda_engine_identity(
            "unknown",
            "f16",
            "cuda-kernel-v1",
        )),
        cpu_host::ENGINE => Ok(cpu_host::identity()),
        other => Err(ModuleError::Config(format!(
            "unsupported engine '{other}' for catalog model"
        ))),
    }
}

fn worker_catalog_transport() -> &'static str {
    if cfg!(windows) {
        "named-pipe-worker"
    } else {
        "unix-socket-worker"
    }
}

pub(crate) fn page_engine_identity(backend: &str) -> EngineIdentity {
    worker_catalog_identity(
        LLAMA_WORKER_ENGINE,
        synapse_core::worker_engine_names::LLAMA_WORKER_VERSION,
        &[("backend", backend), ("compiled_backend", backend)],
    )
}

fn worker_catalog_identity(engine: &str, version: &str, flags: &[(&str, &str)]) -> EngineIdentity {
    let mut build_flags = BTreeMap::new();
    build_flags.insert("risk_class".to_string(), "abort_capable".to_string());
    for (key, value) in flags {
        build_flags.insert((*key).to_string(), (*value).to_string());
    }
    EngineIdentity {
        engine: engine.to_string(),
        version: version.to_string(),
        build_flags,
    }
}

pub(crate) fn local_file_url(path: &Path) -> String {
    format!("file://{}", path.to_string_lossy())
}

pub(crate) fn parse_model_task(
    configured: Option<&str>,
    engine_name: &str,
    model_id: &str,
) -> Result<ModelTask, ModuleError> {
    let inferred;
    let value = match configured.map(str::trim).filter(|value| !value.is_empty()) {
        Some(value) => value,
        None => {
            let lower_model_id = model_id.to_ascii_lowercase();
            inferred = if engine_name == LLAMA_ENGINE || engine_name == "llama.cpp" {
                if lower_model_id.contains("rerank") {
                    "rerank"
                } else if lower_model_id.contains("generate")
                    || lower_model_id.contains("microllm")
                    || lower_model_id.contains("qwen")
                {
                    "generate"
                } else {
                    "embed"
                }
            } else {
                "embed"
            };
            inferred
        }
    };
    match value.to_ascii_lowercase().as_str() {
        "embed" | "embedding" | "embeddings" => Ok(ModelTask::Embed),
        "rerank" | "reranker" | "rerank.score" => Ok(ModelTask::Rerank),
        "generate" | "generation" | "microllm" | "microllm.oneshot" => Ok(ModelTask::Generate),
        other => Err(ModuleError::Config(format!(
            "unsupported model task '{other}' for model '{model_id}'"
        ))),
    }
}

pub(crate) fn parse_pooling(value: &str) -> Result<WorkerPooling, ModuleError> {
    WorkerPooling::parse(value).ok_or_else(|| {
        ModuleError::Config(format!(
            "unsupported pooling '{value}'; expected mean, cls, or last"
        ))
    })
}

pub(crate) fn profile_pooling(pooling: WorkerPooling) -> PoolingStrategy {
    match pooling {
        WorkerPooling::Mean => PoolingStrategy::Mean,
        WorkerPooling::Cls => PoolingStrategy::Cls,
        WorkerPooling::Last => PoolingStrategy::LastToken,
    }
}

pub(crate) fn catalog_lane_spec(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    verify: bool,
) -> Result<StoredModelConfig, WireOperationError> {
    if let Some(profile) = backend.profile.as_deref() {
        return catalog_profile_lane_spec(state, entry, backend, profile, verify);
    }
    let files = entry.backend_files(&backend.backend);
    let tokenizer = files["tokenizer"];
    let tokenizer_path = state.model_cache.blob_path(&tokenizer.sha256);
    let sanitized_digest = if verify {
        format!(
            "sha256:{}",
            shared_tokenizer(&tokenizer_path, catalog_tokenizer_config(backend)?)
                .map_err(|e| artifact_invalid_error(e.to_string()))?
                .sanitized_sha256()
        )
    } else {
        format!("sha256:{}", "0".repeat(64))
    };
    if backend.engine == cpu_host::ENGINE {
        return cpu_host::lane_spec(state, entry, backend, sanitized_digest);
    }
    catalog_native_lane_spec(state, entry, backend, sanitized_digest)
}

pub(crate) fn catalog_native_lane_spec(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    sanitized_digest: String,
) -> Result<StoredModelConfig, WireOperationError> {
    let files = entry.backend_files(&backend.backend);
    let model = files["model"];
    let tokenizer = files["tokenizer"];
    let max_tokens = backend.max_tokens.expect("validated max_tokens") as usize;
    let tokenizer_path = state.model_cache.blob_path(&tokenizer.sha256);
    let family = OwnedFamily::parse(backend.family.as_deref().expect("validated family"))
        .map_err(|e| artifact_invalid_error(e.to_string()))?;
    let dtype = OwnedDType::parse(backend.dtype.as_deref().expect("validated dtype"))
        .map_err(|e| artifact_invalid_error(e.to_string()))?;
    let mut identity =
        engine_identity_with_projections(family, dtype, catalog_projection_dtype(family, dtype));
    if entry.task == "rerank"
        && RerankReadout::select(true, &identity) == RerankReadout::CatalogLogits
    {
        // The native catalog lane now serves sigmoid scores instead of logits.
        // Bind that numeric change to its fingerprint without changing the raw
        // engine head or any legacy preload identity.
        identity
            .build_flags
            .insert("rerank_readout".into(), "sigmoid_classifier_logit".into());
    }
    let owned = OwnedCatalogConfig {
        family,
        dtype,
        projections: catalog_projection_dtype(family, dtype),
        execution: backend.execution.clone().expect("validated execution"),
        attention_units: backend.attention_units.expect("validated attention units") as usize,
        config_locator: files.get("config").map(|f| ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", f.sha256),
        }),
        extra_locators: Vec::new(),
        identity_override: Some(identity),
    };
    let roles = files
        .iter()
        .map(|(role, file)| (role.to_string(), format!("sha256:{}", file.sha256)))
        .collect::<Vec<_>>();
    let digest = format!(
        "sha256:{}",
        sha256_hex(&serde_json::to_vec(&roles).expect("role digests"))
    );
    // Test catalogs can exercise backend selection without non-Metal hardware.
    // Each declared backend still has its own files and invocation mutex.
    build_stored_model_config(
        backend.lane_id(&entry.id),
        "owned-metal",
        parse_model_task(Some(&entry.task), "owned-metal", &entry.id)
            .map_err(|e| artifact_invalid_error(e.to_string()))?,
        digest,
        "safetensors-package".into(),
        sanitized_digest,
        ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", model.sha256),
        },
        ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", tokenizer.sha256),
        },
        local_file_url(&state.model_cache.blob_path(&model.sha256)),
        local_file_url(&tokenizer_path),
        parse_pooling(backend.pooling.as_deref().unwrap_or("cls"))
            .map_err(|e| artifact_invalid_error(e.to_string()))?,
        backend.normalize.unwrap_or(false),
        max_tokens,
        backend.dtype.clone().expect("validated dtype"),
        false,
        None,
        None,
        Vec::new(),
        Some(owned),
        &InlineConfig::default(),
        &JobConfig::default(),
    )
    .map_err(|e| artifact_invalid_error(e.to_string()))
}

/// Whether the converted package is in the model cache with the right content. It
/// is read again only if the file has changed since it was last found right, or
/// after a failed load. The worker checks the bytes that it loads by itself.
fn converted_package_is_verified(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    digest: &str,
) -> Result<bool, WireOperationError> {
    let path = state.model_cache.blob_path(digest);
    let expected = digest.trim_start_matches("sha256:");
    // A package that can't be read is no better than a wrong one. Unlike a
    // download it can be made again here, so its read error mustn't end the load.
    let read = |path: &Path| Ok::<_, std::io::Error>(hash_model_file(path).unwrap_or_default());
    // The digest is also the package's name.
    let found = package_file_digest(
        state,
        entry,
        &backend.backend,
        expected,
        expected,
        &path,
        read,
    )?;
    Ok(found.as_deref() == Some(expected))
}

pub(crate) fn catalog_profile_lane_spec(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    profile_id: &str,
    verify: bool,
) -> Result<StoredModelConfig, WireOperationError> {
    let profile = CatalogProfile::load(profile_id)
        .map_err(|error| artifact_invalid_error(error.to_string()))?;
    let files = entry.backend_files(&backend.backend);
    let source = state.model_cache.blob_path(&files["model"].sha256);
    let tokenizer_path = state.model_cache.blob_path(&files["tokenizer"].sha256);
    let digest = profile.artifact_digest();
    let package_path = state.model_cache.blob_path(&digest);
    if verify && !converted_package_is_verified(state, entry, backend, &digest)? {
        // Downloads contain original Hugging Face model weights whose SHA-256
        // checksums are recorded in bench/parity/models.json. Convert them with
        // the same function used by hardware certification and verify the
        // converted package's checksum before caching it. The normal model cache
        // lets reloads and garbage collection manage those same bytes.
        publish_converted_package(&state.model_cache, &digest, &source, |output| {
            use synapse_parity::convert::{convert_profile_file, ConvertError};
            convert_profile_file(profile.typed, profile_id, &source, output)
                .map(|package| package.sha256)
                .map_err(|error| match error {
                    ConvertError::Write(error) => {
                        conversion_write_error_for_model(&error, entry.into())
                    }
                    ConvertError::Checkpoint(error) => artifact_invalid_error(error.to_string()),
                })
        })?;
    }
    if entry.task == "transcribe" {
        let config = profile
            .transcribe_config()
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        if verify
            && settled_file_digest(&tokenizer_path, hash_model_file)?.as_deref()
                != Some(files["tokenizer"].sha256.as_str())
        {
            return Err(artifact_invalid_error(
                "transcribe tokenizer digest mismatch",
            ));
        }
        let numeric = profile.transcribe_numeric_profile(&config);
        validate_catalog_lane_fingerprint(entry, backend, &numeric.fingerprint())?;
        return Ok(StoredModelConfig {
            model_id: backend.lane_id(&entry.id),
            engine: backend.engine.clone(),
            task: "transcribe".into(),
            artifact_digest: digest.clone(),
            artifact_format: default_artifact_format(&backend.engine),
            tokenizer_sanitized_digest: numeric.sanitized_tokenizer_digest.clone(),
            model_locator: ModelAssetLocator::CacheDigest { digest },
            tokenizer_locator: ModelAssetLocator::CacheDigest {
                digest: format!("sha256:{}", files["tokenizer"].sha256),
            },
            model_source_url: local_file_url(&package_path),
            tokenizer_source_url: local_file_url(&tokenizer_path),
            pooling: "none".into(),
            normalize: false,
            // Speech admission uses the profile's duration and frame limits, not
            // StoredModelConfig's required token limit. Zero is unused for transcribe.
            max_tokens: 0,
            quant: config.dtype.as_str().into(),
            pin: false,
            owned_family: Some(config.family.into()),
            owned_dtype: Some(config.dtype.as_str().into()),
            owned_execution: Some(config.execution),
            owned_attention_units: None,
            config_locator: files.get("config").map(|f| ModelAssetLocator::CacheDigest {
                digest: format!("sha256:{}", f.sha256),
            }),
            extra_locators: Vec::new(),
            engine_identity: config.identity,
            numeric_profile_id: numeric.numeric_profile_id(),
            fingerprint: numeric.fingerprint(),
            worker_bin: None,
            worker_runtime_dir: None,
        });
    }
    let sanitized_digest = if verify {
        let tokenizer = shared_tokenizer(&tokenizer_path, catalog_tokenizer_config(backend)?)
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        profile
            .validate_readout(&tokenizer)
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        format!("sha256:{}", tokenizer.sanitized_sha256())
    } else {
        format!("sha256:{}", "0".repeat(64))
    };
    let pooling = match profile.model()["grammar"]["pooling"].as_str() {
        Some("cls") => WorkerPooling::Cls,
        Some("masked_mean") => WorkerPooling::Mean,
        _ => WorkerPooling::Last,
    };
    let owned = profile
        .owned_config(
            backend.execution.as_deref(),
            backend.attention_units.map(|units| units as usize),
        )
        .map_err(|error| artifact_invalid_error(error.to_string()))?;
    build_stored_model_config(
        backend.lane_id(&entry.id),
        &backend.engine,
        parse_model_task(Some(&entry.task), &backend.engine, &entry.id)
            .map_err(|error| artifact_invalid_error(error.to_string()))?,
        digest.clone(),
        // The worker receives the converted profile package, not the original
        // checkpoint, so it must be labelled the way every owned engine expects.
        default_artifact_format(&backend.engine),
        sanitized_digest,
        ModelAssetLocator::CacheDigest { digest },
        ModelAssetLocator::CacheDigest {
            digest: format!("sha256:{}", files["tokenizer"].sha256),
        },
        local_file_url(&package_path),
        local_file_url(&tokenizer_path),
        pooling,
        profile.model()["output"]["normalization"] == "l2",
        8192,
        owned.dtype.as_str().into(),
        false,
        None,
        None,
        Vec::new(),
        Some(owned),
        &InlineConfig::default(),
        &JobConfig::default(),
    )
    .map_err(|error| artifact_invalid_error(error.to_string()))
}
