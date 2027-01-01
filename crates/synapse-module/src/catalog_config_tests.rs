#![cfg(test)]

use super::*;

/// Every owned engine's worker loads a converted safetensors profile
/// package. A missing arm falls through to the legacy "onnx" default,
/// which the direct-ANE worker refuses outright and which would make a
/// downloaded package fail the ONNX header check.
#[test]
fn owned_engines_default_to_the_safetensors_package_format() {
    for engine in [
        "owned-metal",
        "owned-cuda",
        "owned-vulkan",
        synapse_core::ANE_DIRECT_WORKER_ENGINE,
    ] {
        assert_eq!(
            default_artifact_format(engine),
            "safetensors-package",
            "{engine}"
        );
    }
}

#[test]
fn catalog_identity_names_match_worker_hello_constants() {
    let expected = [
        ("llama", LLAMA_WORKER_ENGINE),
        ("owned-cuda", CUDA_WORKER_ENGINE),
    ];
    for (engine_name, expected_engine) in expected {
        let identity = catalog_model_engine_identity(engine_name).expect("catalog identity");
        assert_eq!(
            identity.engine, expected_engine,
            "catalog engine {engine_name}"
        );
    }
}

#[test]
fn owned_rerank_catalog_acceptance_uses_a_distinct_processing_identity() {
    let owned = || OwnedCatalogConfig {
        family: OwnedFamily::GteModernBert,
        dtype: OwnedDType::F32,
        projections: ProjectionDtype::F32,
        execution: "explicit".to_string(),
        attention_units: OWNED_DEFAULT_ATTENTION_UNITS,
        config_locator: None,
        extra_locators: Vec::new(),
        identity_override: None,
    };
    let make_spec = |model_id: &str, task: ModelTask| {
        build_stored_model_config(
            model_id.to_string(),
            "owned-metal",
            task,
            "sha256:model".to_string(),
            "safetensors-package".to_string(),
            "sha256:tokenizer".to_string(),
            ModelAssetLocator::LocalPath {
                path: PathBuf::from("/tmp/model"),
            },
            ModelAssetLocator::LocalPath {
                path: PathBuf::from("/tmp/tokenizer"),
            },
            "file:///tmp/model".to_string(),
            "file:///tmp/tokenizer".to_string(),
            WorkerPooling::Mean,
            true,
            8192,
            "f32".to_string(),
            false,
            None,
            None,
            Vec::new(),
            Some(owned()),
            &InlineConfig::default(),
            &JobConfig::default(),
        )
    };

    let rerank = make_spec("gte-reranker", ModelTask::Rerank)
        .expect("owned ModernBERT rerank should be accepted");
    assert_eq!(rerank.task, "rerank");
    assert_eq!(
        rerank.numeric_profile_id,
        NumericProfile {
            model_digest: "sha256:model".to_string(),
            quant: "f32".to_string(),
            engine: rerank.engine_identity.clone(),
            sanitized_tokenizer_digest: "sha256:tokenizer".to_string(),
            pooling: PoolingStrategy::Mean,
            normalization: NormalizationMode::L2,
            dtype: NumericDType::F32,
            flash_attention: FlashAttentionSetting::Disabled,
            certified_shape: CertifiedShapeEnvelope {
                max_context_tokens: 8192,
                max_batch_tokens: InlineConfig::default().max_tokens as u32,
                max_micro_batch_tokens: JobConfig::default().bulk_quantum_tokens as u32,
                max_sequences: InlineConfig::default().max_items as u32,
            },
            prompt_template: Some("synapse-rerank-bos-query-sep-doc-eos-v1".to_string()),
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
        }
        .numeric_profile_id()
    );
    let embed = make_spec("gte-embed", ModelTask::Embed)
        .expect("owned ModernBERT embedding should remain accepted");
    assert_ne!(rerank.fingerprint, embed.fingerprint);
}

#[test]
fn owned_metal_still_rejects_generation_tasks_at_catalog_validation() {
    let error = build_stored_model_config(
        "owned-generation".to_string(),
        "owned-metal",
        ModelTask::Generate,
        "sha256:model".to_string(),
        "safetensors-package".to_string(),
        "sha256:tokenizer".to_string(),
        ModelAssetLocator::LocalPath {
            path: PathBuf::from("/tmp/model"),
        },
        ModelAssetLocator::LocalPath {
            path: PathBuf::from("/tmp/tokenizer"),
        },
        "file:///tmp/model".to_string(),
        "file:///tmp/tokenizer".to_string(),
        WorkerPooling::Mean,
        true,
        512,
        "f32".to_string(),
        false,
        None,
        None,
        Vec::new(),
        None,
        &InlineConfig::default(),
        &JobConfig::default(),
    )
    .expect_err("owned-metal generation must remain outside the embed/rerank lane");
    assert!(error
        .to_string()
        .contains("embedding and rerank models only"));
}

fn is_transcribe_profile(manifest: &Value, profile: &Value) -> bool {
    let model = profile["model"].as_str().unwrap();
    manifest["models"][model]["operation"] == "transcribe"
}

#[test]
fn certification_catalog_derives_only_compiled_lanes_and_keeps_their_pins() {
    let compiled = catalog::compiled_catalog().unwrap();
    let declared = certification_catalog().unwrap();
    let cells = synapse_certify::derive_cells(&declared.lanes);
    assert_eq!(cells.len(), 61);
    assert!(!declared.tasks.values().any(|task| task == "read_page"));
    for cell in &cells {
        let entry = compiled.entry(&cell.model).unwrap();
        let selector = cell.variant_lane_id.as_ref().map_or_else(
            || synapse_certify::row_backend(&cell.row_id).unwrap(),
            |id| {
                id.strip_prefix(&cell.model)
                    .unwrap()
                    .strip_prefix('-')
                    .unwrap()
            },
        );
        let backend = entry.backend(selector).unwrap();
        assert_eq!(cell.engine, backend.engine);
        assert_eq!(cell.fingerprint, backend.fingerprint);
    }
    assert!(!cells.iter().any(|cell| {
        (cell.row_id == "metal-m5" && cell.model == "qwen3-reranker-0.6b")
            || (cell.row_id == "ane-m5" && cell.model == "gte-reranker-modernbert-base")
    }));
}

fn catalog_rerank_numeric_result(reference: [f64; 2], scores: [f64; 2]) -> (bool, f64, f64) {
    let (dir, _) = test_storage_descriptor("catalog-rerank-tolerance");
    let mut spec = catalog_fixture_config("gte-reranker-modernbert-base.owned-metal");
    spec.model_id = "gte-reranker-modernbert-base-metal".into();
    let mut model = catalog_test_model(&dir, &spec);
    // The tokenizer fixture is profile-backed, but the native Metal engine
    // whose logits this test replays is loaded without a profile flag.
    Arc::get_mut(&mut model)
        .unwrap()
        .engine_identity
        .build_flags
        .remove("profile");
    Arc::get_mut(&mut model).unwrap().backend = EmbedBackend::Owned(Arc::new(Mutex::new(
        OwnedMetalEmbedEngine::new(OwnedFamily::GteModernBert, OwnedDType::F32),
    )));
    let mut entry = catalog::compiled_catalog()
        .unwrap()
        .entry("gte-reranker-modernbert-base")
        .unwrap()
        .clone();
    let backend = entry.backend("metal").unwrap().clone();
    assert!(backend.profile.is_none());
    let profile = CatalogProfile::load("gte-reranker-modernbert-base.owned-metal").unwrap();
    assert_eq!(
        profile.typed.profiles[&profile.id].rerank_tolerance_class,
        synapse_parity::manifest::ToleranceClass::Fp32
    );
    let check = entry.self_check.as_mut().unwrap();
    check.inputs = vec![
        catalog::SelfCheckInput::Rerank(catalog::RerankSelfCheckInput {
            query: "query".into(),
            candidates: vec!["first".into(), "second".into()],
        });
        4
    ];
    check.reference.scores = Some(vec![reference.to_vec(); 4]);
    let result = numerical_catalog_check(
        &model,
        &entry,
        &backend,
        |_| panic!("rerank must not call embedding inference"),
        |pairs| {
            assert_eq!(pairs.len(), 2);
            Ok(synapse_core::RerankScores {
                scores: scores.iter().map(|p| (p / (1.0 - p)).ln() as f32).collect(),
            })
        },
    )
    .unwrap();
    drop(model);
    fs::remove_dir_all(dir).unwrap();
    result
}

#[test]
fn catalog_rerank_fp32_score_bound_is_005() {
    let (passed, error, tolerance) = catalog_rerank_numeric_result([0.504, 0.5], [0.5, 0.5]);
    assert!(passed);
    assert!((error - 0.004).abs() < 1e-7);
    assert_eq!(tolerance, 0.005);
    let (passed, error, tolerance) = catalog_rerank_numeric_result([0.506, 0.5], [0.5, 0.5]);
    assert!(
        !passed,
        "an fp16 bound would incorrectly admit a 0.006 score error"
    );
    assert!((error - 0.006).abs() < 1e-7);
    assert_eq!(tolerance, 0.005);
}

#[test]
fn catalog_rerank_fp32_order_gap_is_005() {
    let (passed, error, tolerance) = catalog_rerank_numeric_result([0.502, 0.498], [0.499, 0.501]);
    assert!(passed, "a reversed pair below the class gap is tolerated");
    assert!(error < 0.005);
    assert_eq!(tolerance, 0.005);
    let (passed, error, tolerance) = catalog_rerank_numeric_result([0.503, 0.497], [0.499, 0.501]);
    assert!(
        !passed,
        "a reversed pair above the class gap must refuse even within the score bound"
    );
    assert!(error < 0.005);
    assert_eq!(tolerance, 0.005);
}

#[test]
fn profile_preload_attention_budget_covers_the_8192_token_ceiling() {
    let catalog = CatalogProfile::load("gte-modernbert-base.owned-metal").unwrap();
    assert_eq!(
        catalog.owned_config(None, None).unwrap().attention_units,
        8192 * 8192
    );
    assert_eq!(
        catalog
            .owned_config(None, Some(1234))
            .unwrap()
            .attention_units,
        1234,
        "an explicit budget is kept"
    );
}

#[test]
fn catalog_only_worker_identities_are_platform_independent() {
    // Catalog fingerprints are pinned once per release and must match on
    // every OS that runs the lane; the worker transport differs by OS.
    for engine in ["owned-vulkan", "ane-direct-worker"] {
        let identity = catalog_model_engine_identity(engine).unwrap();
        assert!(
            !identity.build_flags.contains_key("transport"),
            "{engine}: {:?}",
            identity.build_flags
        );
    }
}

#[test]
fn catalog_profiles_bind_identity_and_worker_package() {
    let manifest: Value =
        serde_json::from_slice(include_bytes!("../../../bench/parity/models.json")).unwrap();
    // Token-model (embed and rerank) profiles only; transcription
    // profiles have no token grammar and no preload lane.
    for (id, profile) in manifest["profiles"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, profile)| !is_transcribe_profile(&manifest, profile))
    {
        let spec = catalog_fixture_config(id);
        let catalog = CatalogProfile::load(id).unwrap();
        let mut numeric: NumericProfile = serde_json::from_value(json!({
            "model_digest": "unused", "quant": spec.quant, "engine": spec.engine_identity,
            "sanitized_tokenizer_digest": spec.tokenizer_sanitized_digest,
            "pooling": profile_pooling(parse_pooling(&spec.pooling).unwrap()),
            "normalization": if spec.normalize { "l2" } else { "none" },
            "dtype": profile["storage_dtype"], "flash_attention": "disabled",
            "certified_shape": {"max_context_tokens":8192,"max_batch_tokens":8192,"max_micro_batch_tokens":8192,"max_sequences":64},
            "thread_policy":"balanced"
        })).unwrap();
        catalog.apply_numeric_profile(&mut numeric);
        assert_eq!(numeric.model_digest, catalog.model()["checkpoint_digest"]);
        assert_eq!(
            numeric.manifest_profile_digest.as_deref(),
            manifest["digests"]["profiles"][id].as_str()
        );
        assert_eq!(
            numeric.input_grammar,
            Some(format!(
                "synapse-input-grammar-v1:{}",
                manifest["digests"]["grammar"][&catalog.slug]
                    .as_str()
                    .unwrap()
            ))
        );
        assert!(numeric.operation.is_some());
        assert!(numeric.kernel_revision.is_some());
        assert_eq!(
            numeric.prompt_template.is_some(),
            catalog.slug == "gte-reranker-modernbert-base"
        );
        assert_eq!(spec.artifact_digest, catalog.artifact_digest());
        let config = model_runtime_config(
            &spec,
            Path::new("package.safetensors"),
            Path::new("cache"),
            64,
        );
        assert_eq!(config.values["profile"], *id);
        assert_eq!(config.values["operation"], spec.task);
        let is_worker = catalog.typed.profiles[id].lane.is_worker();
        assert_eq!(numeric.converted_package_digest.is_some(), is_worker);
        if is_worker {
            let mut wrong_package = spec.clone();
            wrong_package.artifact_digest = catalog.model()["checkpoint_digest"]
                .as_str()
                .unwrap()
                .into();
            assert!(normalize_catalog_model(
                wrong_package,
                &InlineConfig::default(),
                &JobConfig::default()
            )
            .unwrap_err()
            .to_string()
            .contains("package_digest_mismatch"));
        }
        let original = numeric.fingerprint();
        numeric.model_digest.push('0');
        assert_ne!(original, numeric.fingerprint());
        assert_eq!(
            spec.fingerprint,
            normalize_catalog_model(
                spec.clone(),
                &InlineConfig::default(),
                &JobConfig::default()
            )
            .unwrap()
            .fingerprint
        );
        // The catalog's own tests pin the fingerprints of these.
        let is_multilingual =
            |slug: &str| synapse_parity::manifest::MULTILINGUAL_MODEL_SLUGS.contains(&slug);
        if is_multilingual(&catalog.slug) {
            continue;
        }
        let expected = [
            "c0f400f352d41b549b864b9cbe59bc7c401e820c48c0585b98d1bc7d7c6eecd0",
            "27166bbf06d295c10dad348a8df8bf6774e209791bef402fc4847b24f96b1b39",
            // gte-modernbert-base.owned-metal: catalog profile lanes for f16
            // ModernBERT opt in to f16 weight projections (projection_dtype = f16,
            // kernel revision owned-metal-graph-5-bucket-2). Without the opt-in
            // this profile's fingerprint is
            // 3a0b02613e9f7cd7b502de500e28613df43025b59df2cd4b0ec604de42e5a2e2.
            "7f51a5b7679f7168f7e6b344eb79f81e88664e0600950002e336b208c46da1d1",
            "c86eceac46723880b0790de173899b8cd7a9cb2c560e1025ca4c1851c9a85195",
            "a006367b6adb645e44c82c9a56e973f3423fb4f9be2461ff80a38df68aa9c543",
            "510721ab2b99d667e5461764ac3c129e0244b4f1b32370a269608aa8e56bba20",
            "bdab90b6bb1d81696d679d3c267c95f90de418fa501a3824f42e0c3c217fe166",
            "d082e0a1df5d44b9ecf653bd6f875a18ba94afb600db50b95713f074a4e8f099",
            "0e4c9fbfe7a14b4e2e23336b720ae6ec446806fb0e86251b980caea6ed2bde39",
            "29a1a109f29d1496b8924788a3f190a8df8dd8989054ef1b89459eb4300ce195",
            "df0b8ccadc3696d8e08cca52fda0236fc6a33a59134187c52517291ea94ac902",
            "896eb823c1ee5d9c31b42a12163684ab6b707968a619a7c0196775cc394f4148",
            "6553a78dce363808f967655b534db0c1536d837de3dcfba3a30e142a3cb847e9",
            "07f113383a8a0def9648161d12290d2326b67b4bdebbade0b64ee63e769b4382",
            "6e583acd1cacaf47a1c02873c52441f3b62417ed086fc88346d4d08a8389fbc0",
            "2c00ee65e9ae43600c62332a0d96f799b790c03339cf43ad286eaaca0f8fd6bd",
            "16ca0b783714705ca01235bfa7fe3a08da2615abc87cf081a1f0c7041edc2d5a",
            "47c91eb36c28f78cfe5c75a8143d28894794f5b2dc9ef7bc0d9eaa5721f9d768",
        ];
        let index = manifest["profiles"]
            .as_object()
            .unwrap()
            .iter()
            .filter(|(_, profile)| !is_transcribe_profile(&manifest, profile))
            .filter(|(key, _)| {
                !is_multilingual(key.split_once(".owned").map_or(key, |parts| parts.0))
            })
            .position(|(key, _)| key == id)
            .unwrap();
        assert_eq!(spec.fingerprint.0, expected[index], "{id}");
    }
}

#[test]
fn only_catalog_f16_modernbert_lanes_opt_in_and_the_engine_is_told() {
    assert_eq!(
        catalog_projection_dtype(OwnedFamily::GteModernBert, OwnedDType::F16),
        ProjectionDtype::F16
    );
    for (family, dtype) in [
        (OwnedFamily::GteModernBert, OwnedDType::F32),
        (OwnedFamily::Qwen3, OwnedDType::F16),
    ] {
        assert_eq!(
            catalog_projection_dtype(family, dtype),
            ProjectionDtype::F32
        );
    }
    let spec = |projections| {
        build_stored_model_config(
            "gte-lane".into(),
            "owned-metal",
            ModelTask::Embed,
            "sha256:model".into(),
            "safetensors".into(),
            "sha256:tokenizer".into(),
            ModelAssetLocator::LocalPath {
                path: "unused".into(),
            },
            ModelAssetLocator::LocalPath {
                path: "unused".into(),
            },
            String::new(),
            String::new(),
            WorkerPooling::Cls,
            true,
            8192,
            "f16".into(),
            false,
            None,
            None,
            Vec::new(),
            Some(OwnedCatalogConfig {
                family: OwnedFamily::GteModernBert,
                dtype: OwnedDType::F16,
                projections,
                execution: "explicit".into(),
                attention_units: OWNED_DEFAULT_ATTENTION_UNITS,
                config_locator: None,
                extra_locators: Vec::new(),
                identity_override: None,
            }),
            &InlineConfig::default(),
            &JobConfig::default(),
        )
        .unwrap()
    };
    let runtime = |spec: &StoredModelConfig| {
        model_runtime_config(spec, Path::new("model"), Path::new("cache"), 0)
    };
    let opted_in = spec(ProjectionDtype::F16);
    assert_eq!(
        opted_in.engine_identity.build_flags[PROJECTION_DTYPE_CONFIG_KEY],
        "f16"
    );
    assert_eq!(opted_in.engine_identity.build_flags["graph_revision"], "5");
    assert_eq!(
        runtime(&opted_in).values[PROJECTION_DTYPE_CONFIG_KEY],
        "f16"
    );
    assert_eq!(
        stored_projection_dtype(&opted_in.engine_identity),
        ProjectionDtype::F16
    );
    let default = spec(ProjectionDtype::F32);
    assert!(!default
        .engine_identity
        .build_flags
        .contains_key(PROJECTION_DTYPE_CONFIG_KEY));
    assert!(!runtime(&default)
        .values
        .contains_key(PROJECTION_DTYPE_CONFIG_KEY));
    assert_ne!(opted_in.fingerprint, default.fingerprint);
}

#[test]
fn preload_profile_key_builds_every_catalog_lane_without_config_json() {
    let (dir, _) = test_storage_descriptor("catalog-preload");
    let manifest: Value =
        serde_json::from_slice(include_bytes!("../../../bench/parity/models.json")).unwrap();
    for (id, _) in manifest["profiles"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, profile)| !is_transcribe_profile(&manifest, profile))
    {
        let fixture = catalog_fixture_config(id);
        let model = catalog_test_model(&dir, &fixture);
        let preload: PreloadModelConfig = serde_json::from_value(json!({
            "model_id":id,"profile":id,"engine":fixture.engine,"task":fixture.task,
            "pooling":fixture.pooling,"normalize":fixture.normalize,"artifact_digest":fixture.artifact_digest,
            "model_path":dir.join("converted-package.safetensors"),"tokenizer_path":dir.join("catalog-tokenizer.json")
        })).unwrap();
        let stored = build_preload_catalog_model(
            0,
            preload,
            &InlineConfig::default(),
            &JobConfig::default(),
        )
        .unwrap();
        assert_eq!(stored.max_tokens, 8192);
        assert_eq!(stored.engine_identity.build_flags["profile"], *id);
        assert_eq!(stored.artifact_digest, fixture.artifact_digest);
        assert_eq!(model.tokenizer.max_tokens(), usize::MAX);
        let restored = normalize_catalog_model(
            stored.clone(),
            &InlineConfig::default(),
            &JobConfig::default(),
        )
        .unwrap();
        assert_eq!(restored.fingerprint, stored.fingerprint, "{id}");
        assert_eq!(restored.engine_identity, stored.engine_identity, "{id}");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn catalog_config_rejects_manifest_disagreements() {
    let catalog = CatalogProfile::load("qwen3-reranker-0.6b.owned-metal").unwrap();
    assert!(catalog
        .validate(
            "owned-metal",
            ModelTask::Rerank,
            WorkerPooling::Last,
            false,
            None
        )
        .is_ok());
    for (engine, task, pooling, normalize, max) in [
        (
            "owned-cuda",
            ModelTask::Rerank,
            WorkerPooling::Last,
            false,
            None,
        ),
        (
            "owned-metal",
            ModelTask::Embed,
            WorkerPooling::Last,
            false,
            None,
        ),
        (
            "owned-metal",
            ModelTask::Rerank,
            WorkerPooling::Mean,
            false,
            None,
        ),
        (
            "owned-metal",
            ModelTask::Rerank,
            WorkerPooling::Last,
            true,
            None,
        ),
        (
            "owned-metal",
            ModelTask::Rerank,
            WorkerPooling::Last,
            false,
            Some(8191),
        ),
    ] {
        assert!(catalog
            .validate(engine, task, pooling, normalize, max)
            .is_err());
    }
    let preload = serde_json::from_value(json!({"profile": catalog.id, "engine":"owned-metal", "task":"rerank", "pooling":"last", "normalize":false, "prompt_template":"wrong", "model_path":"unused", "tokenizer_path":"unused"})).unwrap();
    assert!(build_preload_catalog_model(
        0,
        preload,
        &InlineConfig::default(),
        &JobConfig::default()
    )
    .unwrap_err()
    .to_string()
    .contains("prompt_template"));
}
