#![cfg(test)]

use super::*;
#[cfg(unix)]
use crate::certify_observations::snapshot as certify_worker_snapshot;

#[test]
fn huggingface_resolve_url_uses_repo_segments_and_pinned_revision() {
    let url = huggingface_resolve_url(
        "https://huggingface.co",
        "Qdrant/all-MiniLM-L6-v2-onnx",
        "0123456789012345678901234567890123456789",
        "onnx/model.onnx",
    )
    .expect("hf url should resolve");
    assert_eq!(
        url,
        "https://huggingface.co/Qdrant/all-MiniLM-L6-v2-onnx/resolve/0123456789012345678901234567890123456789/onnx/model.onnx"
    );
}

#[test]
fn recommended_batch_policy_uses_engine_constants_and_omits_unknown_advice() {
    let limits = InlineConfig::default();
    let owned = recommended_batch_for_engine("owned-metal", &limits).unwrap();
    assert_eq!(owned.rows, MAX_ENGINE_BATCH_ITEMS);
    assert_eq!(owned.token_budget, DEFAULT_ENGINE_BATCH_TOKEN_BUDGET);

    let cuda = recommended_batch_for_engine(CUDA_WORKER_ENGINE, &limits)
        .expect("CUDA clients need usable batch advice");
    let wire = serde_json::to_value(cuda).expect("serialize CUDA batch advice");
    assert_eq!(wire["rows"], MAX_ENGINE_BATCH_ITEMS);
    assert_eq!(wire["token_budget"], DEFAULT_ENGINE_BATCH_TOKEN_BUDGET);

    for engine in ["owned-vulkan", synapse_core::ANE_DIRECT_WORKER_ENGINE] {
        let advice = recommended_batch_for_engine(engine, &limits)
            .unwrap_or_else(|| panic!("{engine} clients need usable batch advice"));
        assert_eq!(advice.rows, MAX_ENGINE_BATCH_ITEMS, "{engine}");
        assert_eq!(
            advice.token_budget, DEFAULT_ENGINE_BATCH_TOKEN_BUDGET,
            "{engine}"
        );
    }

    assert!(recommended_batch_for_engine(LLAMA_ENGINE, &limits).is_none());

    // A caller that follows the advice stays below the person's own limits.
    let lowered = InlineConfig {
        max_items: 4,
        max_tokens: 1_000,
        ..InlineConfig::default()
    };
    let advice = recommended_batch_for_engine("owned-metal", &lowered).unwrap();
    assert_eq!((advice.rows, advice.token_budget), (4, 1_000));
}

#[cfg(unix)]
pub(crate) fn catalog_boundary_worker(
    request: &synapse_core::WorkerRequest,
    raw: Option<&[u8]>,
) -> (synapse_core::WorkerResponse, Option<Vec<u8>>) {
    use synapse_core::{WorkerRequest, WorkerResponse};
    match request {
        WorkerRequest::EmbedBatch { req_id, items, .. } => {
            let ids = synapse_core::decode_i32_frame(raw.unwrap()).unwrap();
            assert_eq!(
                ids.len(),
                items.iter().map(|item| item.n_tokens).sum::<usize>()
            );
            (
                WorkerResponse::Vectors {
                    req_id: req_id.clone(),
                    dims: 1,
                    n: items.len(),
                },
                Some(synapse_core::encode_f32_frame(&vec![1.0; items.len()])),
            )
        }
        WorkerRequest::Rerank {
            req_id, candidates, ..
        } => (
            WorkerResponse::Scores {
                req_id: req_id.clone(),
            },
            Some(synapse_core::encode_f32_frame(&vec![0.5; candidates.len()])),
        ),
        WorkerRequest::RerankSequences {
            req_id, sequences, ..
        } => (
            WorkerResponse::Scores {
                req_id: req_id.clone(),
            },
            Some(synapse_core::encode_f32_frame(&vec![0.5; sequences.len()])),
        ),
        other => (WorkerResponse::unsupported_request(other), None),
    }
}

#[cfg(unix)]
pub(crate) fn installed_catalog_boundary_state(
    id: &str,
    name: &str,
) -> (PathBuf, Arc<ModuleState>) {
    use store::{CatalogInstallMember, CatalogInstallRecord, DownloadJobRequest};
    let (root, mut state) =
        catalog_runtime_tests::isolated_catalog_state("installed-catalog-boundary", true);
    state.runtime.backends.set_runnable([name]);
    let seed = {
        let entry = state.runtime.release_catalog.entry(id).unwrap();
        let backend = entry.backend(name).unwrap();
        catalog_fixture_config(
            backend
                .profile
                .as_deref()
                .unwrap_or(&format!("{id}.owned-metal")),
        )
    };
    let mut model = catalog_test_model(&root, &seed);
    let tokenizer_path = root.join("catalog-tokenizer.json");
    if id.starts_with("gte-") {
        let mut tokenizer: Value =
            serde_json::from_slice(&fs::read(&tokenizer_path).unwrap()).unwrap();
        tokenizer["post_processor"] =
            json!({"type":"BertProcessing", "sep":["unused-2",2], "cls":["unused-3",3]});
        fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    }
    // Use genuine catalog IDs and lane metadata, but bind the test catalog
    // to the synthetic tokenizer's real checksum for cold-path validation.
    let bytes = fs::read(&tokenizer_path).unwrap();
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    for file in &mut runtime
        .release_catalog
        .models
        .iter_mut()
        .find(|entry| entry.id == id)
        .unwrap()
        .files
    {
        if file.role == "tokenizer" {
            file.sha256 = sha256_hex(&bytes);
            file.size_bytes = bytes.len() as u64;
        }
    }
    let entry = state.runtime.release_catalog.entry(id).unwrap();
    let backend = entry.backend(name).unwrap();
    let mut spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
    // A verified lane has the fingerprint that the catalog declares. This one
    // can't be verified, because its tokenizer is a small stand-in.
    spec.fingerprint = Fingerprint(backend.fingerprint.clone());
    let inner = Arc::get_mut(&mut model).unwrap();
    inner.model_id = spec.model_id.clone();
    inner.engine_identity = spec.engine_identity.clone();
    inner.fingerprint = spec.fingerprint.clone();
    let owned = stored_owned_profile(&spec).unwrap();
    inner.tokenizer = shared_tokenizer(
        &tokenizer_path,
        TokenizerConfig {
            max_tokens: if backend.profile.is_some() {
                usize::MAX
            } else {
                owned_tokenizer_max_tokens(spec.max_tokens, owned.as_ref())
            },
        },
    )
    .unwrap();
    if id == "qwen3-embedding-0.6b" && backend.profile.is_none() {
        inner.owned_tokenizer_policy = Some(OwnedTokenizerPolicy {
            add_special_tokens: true,
            pad_token_id: 0,
            terminal_token_id: Some(151643),
        });
    }
    let EmbedBackend::Worker(engine) = &inner.backend else {
        unreachable!()
    };
    engine
        .lock()
        .unwrap()
        .attach_mock_worker_for_test(catalog_boundary_worker);
    let job = state
        .store
        .admit_download_job(&DownloadJobRequest {
            request_key: "fixture",
            request_digest: "fixture",
            module_generation: 1,
            params_json: &json!({}),
            now_ms: 1,
            result_retention_ttl_ms: 60000,
            entry_complete: false,
            committed_reuse_ms: None,
        })
        .unwrap();
    state
        .store
        .commit_download_job(
            &job.record().job_id,
            &[CatalogInstallRecord {
                catalog_id: id.into(),
                manifest_digest: entry.manifest_digest(),
                backend: name.into(),
                members: entry
                    .backend_files(name)
                    .values()
                    .map(|file| CatalogInstallMember {
                        path: file.path.clone(),
                        digest: file.sha256.clone(),
                    })
                    .collect(),
            }],
            2,
        )
        .unwrap();
    let blob = state
        .model_cache
        .blob_path(&entry.backend_files(name)["tokenizer"].sha256);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::copy(&tokenizer_path, blob).unwrap();
    let (check_id, key) = catalog_self_check_key(&state, entry, backend).unwrap();
    let generation = catalog_check_generation(&state, &check_id, &key).unwrap();
    assert!(catalog_complete_check(&state, &check_id, generation, "passed", None).unwrap());
    state.runtime.catalog.lock().unwrap().insert(
        spec.model_id.clone(),
        ModelSlot {
            spec,
            loaded: Some(model),
            state: ModelRuntimeState::Ready,
            notify: Arc::new(Notify::new()),
            last_cold_load_ms: None,
        },
    );
    (root, state)
}

#[cfg(unix)]
fn boundary_text(count: usize) -> String {
    std::iter::repeat_n("a", count)
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(unix)]
fn boundary_call(state: &Arc<ModuleState>, method: &str, params: Value) -> Value {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    response_result(
        runtime.block_on(dispatch_request(
            state.clone(),
            MethodEnvelope {
                method: method.into(),
                params,
            },
        )),
        method,
    )
}

#[cfg(unix)]
fn boundary_snapshot(runtime: &RuntimeState) -> Value {
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(certify_worker_snapshot(runtime))
}

#[cfg(unix)]
fn assert_catalog_boundary_refusal(
    state: &Arc<ModuleState>,
    method: &str,
    params: Value,
    item: &str,
) {
    let before = boundary_snapshot(&state.runtime);
    let result = boundary_call(state, method, params);
    assert_eq!(
        result["error"]["code"], "sequence_too_long",
        "catalog pre-admission ceiling: {result}"
    );
    crate::cause_baseline_tests::assert_causes(&result["error"]["details"], &["text_too_long"]);
    assert_eq!(result["error"]["class"], "permanent");
    assert_eq!(result["error"]["safe_to_retry_same_request"], false);
    assert!(result["error"].get("retry_after_ms").is_none());
    let mut details = result["error"]["details"].clone();
    crate::cause_baseline_tests::strip_causes(&mut details);
    assert_eq!(
        details,
        json!({"tokens":8193,"max_tokens":8192,"item_id":item})
    );
    assert!(result.get("job_id").is_none());
    assert!(result.get("truncation_disclosures").is_none());
    assert_eq!(boundary_snapshot(&state.runtime), before);
}

#[cfg(unix)]
fn assert_catalog_cold_boundary_refusal(
    state: &Arc<ModuleState>,
    lane: &str,
    method: &str,
    params: Value,
    item: &str,
) {
    let model = state
        .runtime
        .catalog
        .lock()
        .unwrap()
        .get_mut(lane)
        .unwrap()
        .loaded
        .take()
        .unwrap();
    let EmbedBackend::Worker(engine) = &model.backend else {
        unreachable!()
    };
    let before = engine.lock().unwrap().request_count().unwrap();
    assert_catalog_boundary_refusal(state, method, params, item);
    assert_eq!(engine.lock().unwrap().request_count().unwrap(), before);
    assert!(state.runtime.catalog.lock().unwrap()[lane].loaded.is_none());
    state
        .runtime
        .catalog
        .lock()
        .unwrap()
        .get_mut(lane)
        .unwrap()
        .loaded = Some(model);
}

#[cfg(unix)]
#[test]
fn installed_catalog_embed_boundary_precedes_admission() {
    for id in ["gte-modernbert-base", "qwen3-embedding-0.6b"] {
        for name in ["metal", "ane", "cuda", "vulkan"] {
            if cfg!(target_os = "macos") && matches!(name, "cuda" | "vulkan") {
                continue;
            }
            let (root, state) = installed_catalog_boundary_state(id, name);
            let lane = catalog::lane_id(id, name);
            let overhead = if id.starts_with("gte-") { 2 } else { 1 };
            assert_catalog_boundary_refusal(
                &state,
                "embed.query",
                json!({"model":lane,"id":"query-8193","text":boundary_text(8193-overhead)}),
                "query-8193",
            );
            let before = boundary_snapshot(&state.runtime);
            let result = boundary_call(
                &state,
                "embed.query",
                json!({"model":lane,"text":boundary_text(8192-overhead)}),
            );
            assert_eq!(
                result["vectors"][0]["vector"],
                json!([1.0]),
                "{id}/{name}: {result}"
            );
            assert_eq!(result["real_token_counts"], json!([8192]));
            assert_eq!(result["truncation_disclosures"][0]["truncated"], false);
            assert_ne!(boundary_snapshot(&state.runtime), before);
            assert_catalog_cold_boundary_refusal(
                &state,
                &lane,
                "embed.query",
                json!({"model":lane,"text":boundary_text(8193-overhead),"deadline_ms":0}),
                "query",
            );
            drop(state);
            fs::remove_dir_all(root).unwrap();
        }
    }
}

#[cfg(unix)]
#[test]
fn installed_catalog_batch_boundary_precedes_job_diversion() {
    for id in ["gte-modernbert-base", "qwen3-embedding-0.6b"] {
        for name in ["metal", "ane", "cuda", "vulkan"] {
            if cfg!(target_os = "macos") && matches!(name, "cuda" | "vulkan") {
                continue;
            }
            let (root, state) = installed_catalog_boundary_state(id, name);
            let lane = catalog::lane_id(id, name);
            let overhead = if id.starts_with("gte-") { 2 } else { 1 };
            let item = json!({"id":"row-8193","text":boundary_text(8193-overhead)});
            assert_catalog_boundary_refusal(
                &state,
                "embed.batch",
                json!({"model":lane,"items":[item.clone()]}),
                "row-8193",
            );
            // Distinct ids: a repeated id is refused before the sequence check.
            let mut items = (0..state.runtime.inline.max_items)
                .map(|row| json!({"id":format!("short-{row}"),"text":"a"}))
                .collect::<Vec<_>>();
            items.push(item);
            assert_catalog_boundary_refusal(
                &state,
                "embed.batch",
                json!({"model":lane,"items":items}),
                "row-8193",
            );
            let before = boundary_snapshot(&state.runtime);
            let result = boundary_call(
                &state,
                "embed.batch",
                json!({"model":lane,"items":[{"id":"row-8192","text":boundary_text(8192-overhead)}]}),
            );
            assert_eq!(
                result["vectors"][0]["vector"],
                json!([1.0]),
                "{id}/{name}: {result}"
            );
            assert_eq!(result["real_token_counts"], json!([8192]));
            assert_eq!(result["truncation_disclosures"][0]["truncated"], false);
            assert_ne!(boundary_snapshot(&state.runtime), before);
            assert_catalog_cold_boundary_refusal(
                &state,
                &lane,
                "embed.batch",
                json!({"model":lane,"items":[{"id":"cold-row","text":boundary_text(8193-overhead)}]}),
                "cold-row",
            );
            drop(state);
            fs::remove_dir_all(root).unwrap();
        }
    }
}

#[cfg(unix)]
#[test]
fn installed_catalog_rerank_boundary_precedes_inline_budget() {
    for (id, names) in [
        (
            "gte-reranker-modernbert-base",
            &["metal", "cuda", "vulkan"][..],
        ),
        ("qwen3-reranker-0.6b", &["ane", "cuda", "vulkan"][..]),
    ] {
        for name in names {
            if cfg!(target_os = "macos") && matches!(*name, "cuda" | "vulkan") {
                continue;
            }
            let (root, state) = installed_catalog_boundary_state(id, name);
            let lane = catalog::lane_id(id, name);
            let overhead = if id.starts_with("gte-") {
                5
            } else {
                let model = state.runtime.catalog.lock().unwrap()[&lane]
                    .loaded
                    .clone()
                    .unwrap();
                owned_rerank_pairs(&model, "a a", &[String::new()])
                    .unwrap()
                    .unwrap()[0]
                    .len()
            };
            assert_catalog_boundary_refusal(
                &state,
                "rerank.score",
                json!({"model":lane,"query":"a a","candidates":[boundary_text(8193-overhead)]}),
                "0",
            );
            let before = boundary_snapshot(&state.runtime);
            let result = boundary_call(
                &state,
                "rerank.score",
                json!({"model":lane,"query":"a a","candidates":[boundary_text(8192-overhead)]}),
            );
            // The mock supplies 0.5 before the module's readout. Native
            // Metal treats it as a logit, so sigmoid(0.5) is 0.62245935;
            // profile backends treat it as a probability and pass it through.
            let expected = if id == "gte-reranker-modernbert-base" && *name == "metal" {
                json!([0.622459352016449])
            } else {
                json!([0.5])
            };
            assert_eq!(result["scores"], expected, "{id}/{name}: {result}");
            assert_ne!(boundary_snapshot(&state.runtime), before);
            assert_catalog_cold_boundary_refusal(
                &state,
                &lane,
                "rerank.score",
                json!({"model":lane,"query":"a a","candidates":["a",boundary_text(8193-overhead)]}),
                "1",
            );
            drop(state);
            fs::remove_dir_all(root).unwrap();
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn catalog_embed_ceiling_precedes_job_diversion_and_worker_call() {
    let (dir, descriptor) = test_storage_descriptor("catalog-embed-ceiling");
    let state = catalog_test_state(&dir, &descriptor, "gte-modernbert-base.owned-vulkan");
    let before = certify_worker_snapshot(&state.runtime).await;
    assert_eq!(before["available"], true);
    assert_eq!(before["worker_requests"].as_object().unwrap().len(), 1);
    assert_eq!(
        before["worker_requests"]
            .as_object()
            .unwrap()
            .values()
            .next()
            .unwrap(),
        0
    );
    let text = std::iter::repeat_n("a", 8193).collect::<Vec<_>>().join(" ");
    let result = response_result(
        embed_batch(
            state.clone(),
            json!({"model":"catalog-sequence-test", "items":[{"id":"row-8193", "text":text}]}),
        )
        .await,
        "embed.batch",
    );
    assert_eq!(result["error"]["code"], "sequence_too_long", "{result}");
    assert_eq!(result["error"]["class"], "permanent");
    crate::cause_baseline_tests::assert_error_sample(
        "search-text-too-long",
        "embed.batch",
        &result["error"],
    );
    let mut details = result["error"]["details"].clone();
    crate::cause_baseline_tests::assert_causes(&details, &["text_too_long"]);
    crate::cause_baseline_tests::strip_causes(&mut details);
    assert_eq!(
        details,
        json!({"tokens":8193,"max_tokens":8192,"item_id":"row-8193"})
    );
    assert!(result.get("job_id").is_none());
    assert!(result.get("truncation_disclosures").is_none());
    assert_eq!(certify_worker_snapshot(&state.runtime).await, before);
    assert!(!dir.join("worker-called").exists());
    let text = std::iter::repeat_n("a", 8192).collect::<Vec<_>>().join(" ");
    let result = response_result(
        embed_batch(
            state.clone(),
            json!({"model":"catalog-sequence-test", "texts":[text]}),
        )
        .await,
        "embed.batch",
    );
    assert_ne!(result["error"]["code"], "sequence_too_long", "{result}");
    assert_ne!(result["error"]["code"], "queue_full", "{result}");
    assert!(
        result["error"]["message"]
            .as_str()
            .unwrap()
            .contains("worker load requires runtime_config"),
        "8192-token input must reach the worker host: {result}"
    );
    let listed = models_list_payload(&state);
    let row = listed["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["model_id"] == "catalog-sequence-test")
        .unwrap();
    assert_eq!(row["max_tokens"], 8192);
    assert_eq!(row["profile"], "gte-modernbert-base.owned-vulkan");
    drop(state);
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn catalog_qwen_rerank_ceiling_precedes_both_token_budget_estimates() {
    let (dir, descriptor) = test_storage_descriptor("catalog-rerank-ceiling");
    let state = catalog_test_state(&dir, &descriptor, "qwen3-reranker-0.6b.owned-vulkan");
    let model = state.runtime.catalog.lock().unwrap()["catalog-sequence-test"]
        .loaded
        .clone()
        .unwrap();
    let overhead = owned_rerank_pairs(&model, "", &[String::new()])
        .unwrap()
        .unwrap()[0]
        .len();
    assert!(overhead > 3);
    for count in [8193 - overhead, 8193] {
        let doc = std::iter::repeat_n("a", count)
            .collect::<Vec<_>>()
            .join(" ");
        let result = response_result(
            rerank_score(
                state.clone(),
                json!({"model":"catalog-sequence-test", "query":"", "candidates":[doc]}),
            )
            .await,
            "rerank.score",
        );
        assert_eq!(result["error"]["code"], "sequence_too_long", "{result}");
        assert!(result.get("job_id").is_none());
        assert!(!dir.join("worker-called").exists());
    }
    let doc = std::iter::repeat_n("a", 8192 - overhead)
        .collect::<Vec<_>>()
        .join(" ");
    let pairs = owned_rerank_pairs(&model, "", std::slice::from_ref(&doc))
        .unwrap()
        .unwrap();
    assert_eq!(pairs[0].len(), 8192);
    assert_eq!(
        pairs[0].last(),
        Some(&0),
        "template tail, not EOS or readout ids"
    );
    let result = response_result(
        rerank_score(
            state.clone(),
            json!({"model":"catalog-sequence-test", "query":"", "candidates":[doc]}),
        )
        .await,
        "rerank.score",
    );
    assert_ne!(result["error"]["code"], "sequence_too_long", "{result}");
    assert!(
        result["error"]["message"]
            .as_str()
            .unwrap()
            .contains("worker load requires runtime_config"),
        "8192-token composed input must reach worker host: {result}"
    );
    drop(model);
    drop(state);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn catalog_fingerprint_constraints_reject_substitution_and_newer_epochs() {
    let (dir, _) = test_storage_descriptor("catalog-fingerprint-constraints");
    let spec = catalog_fixture_config("gte-modernbert-base.owned-cuda");
    let model = catalog_test_model(&dir, &spec);
    assert_eq!(
        check_fingerprint_constraints(&model, Some("metal-fingerprint"), None, Some(2))
            .unwrap_err()
            .code,
        "substitution_rejected"
    );
    assert_eq!(
        check_fingerprint_constraints(&model, None, None, Some(3))
            .unwrap_err()
            .code,
        "migration_required"
    );
    check_fingerprint_constraints(&model, Some(&spec.fingerprint.0), None, Some(2)).unwrap();
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn catalog_embed_composes_one_eos_and_bypasses_legacy_terminal_policy() {
    let (dir, _) = test_storage_descriptor("catalog-eos");
    let spec = catalog_fixture_config("qwen3-embedding-0.6b.owned-metal");
    let mut model = catalog_test_model(&dir, &spec);
    Arc::get_mut(&mut model).unwrap().owned_tokenizer_policy =
        Some(synapse_engine_owned::TokenizerPolicy {
            add_special_tokens: true,
            pad_token_id: 0,
            terminal_token_id: Some(999),
        });
    let mut tokenized = model.tokenizer.tokenize_batch(["a"]).unwrap();
    compose_catalog_embed(&model, &mut tokenized).unwrap();
    let eos = CatalogProfile::load(&spec.engine_identity.build_flags["profile"])
        .unwrap()
        .model()["grammar"]["terminal_tokens"][0]["id"]
        .as_u64()
        .unwrap() as u32;
    assert_eq!(tokenized.batch.items, vec![vec![1, eos]]);
    compose_catalog_embed(&model, &mut tokenized).unwrap();
    apply_owned_tokenizer_policy(&model, &mut tokenized);
    assert_eq!(tokenized.batch.items, vec![vec![1, eos]]);
    assert!(!tokenized.disclosures[0].truncated);
    Arc::get_mut(&mut model)
        .unwrap()
        .engine_identity
        .build_flags
        .remove("profile");
    apply_owned_tokenizer_policy(&model, &mut tokenized);
    assert_eq!(tokenized.batch.items[0].last(), Some(&999));
    drop(model);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn catalog_qwen_validates_readout_and_template() {
    let (dir, _) = test_storage_descriptor("catalog-qwen-validation");
    let spec = catalog_fixture_config("qwen3-reranker-0.6b.owned-metal");
    let model = catalog_test_model(&dir, &spec);
    let catalog = CatalogProfile::load("qwen3-reranker-0.6b.owned-metal").unwrap();
    catalog.validate_readout(&model.tokenizer).unwrap();
    let mut manifest_model = catalog.model().clone();
    let readout = &mut manifest_model["grammar"]["readout"];
    let yes = readout["yes"]["id"].clone();
    let no = readout["no"]["id"].clone();
    readout["yes"]["id"] = no;
    readout["no"]["id"] = yes;
    assert!(CatalogProfile::validate_model_readout(
        &catalog.slug,
        &manifest_model,
        &model.tokenizer
    )
    .unwrap_err()
    .to_string()
    .contains("qwen_readout_mismatch"));
    let mut typed = catalog.typed.clone();
    typed
        .models
        .get_mut(&catalog.slug)
        .unwrap()
        .grammar
        .as_mut()
        .unwrap()
        .template
        .as_mut()
        .unwrap()
        .prefix
        .push('x');
    assert!(CatalogProfile::validate_template(&typed, &catalog.slug)
        .unwrap_err()
        .contains("qwen_template_mismatch"));
    drop(model);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn models_list_rows_carry_all_contract_fields_matching_enforced_sources() {
    use crate::worker_host::{WorkerEngine, WorkerHostConfig};

    let (storage_dir, descriptor) = test_storage_descriptor("models-list-enforced");
    let store = Arc::new(SynapseStore::open(&descriptor).expect("open test store"));
    let profile = test_machine_profile("test-os");
    store
        .activate_profile(&profile, 1, 1000)
        .expect("activate profile");
    let state = test_module_state(store, profile);

    let mut metal_spec = catalog_fixture_config("gte-modernbert-base.owned-metal");
    metal_spec.model_id = "test-metal-lane".to_string();
    metal_spec.engine = "owned-metal".to_string();
    metal_spec.task = "embed".to_string();
    metal_spec.max_tokens = 512;
    metal_spec.owned_dtype = Some("f16".to_string());
    metal_spec.fingerprint = Fingerprint(
        "metal-fingerprint-0000000000000000000000000000000000000000000000000000000000000000"
            .to_string(),
    );

    let mut metal_engine = OwnedMetalEmbedEngine::new(OwnedFamily::GteModernBert, OwnedDType::F16);
    let metal_loaded = metal_engine.insert_test_model(
        "owned-metal:test:0".to_string(),
        384,
        vec![128, 256, 384, 512],
    );
    let metal_backend = EmbedBackend::Owned(Arc::new(Mutex::new(metal_engine)));
    let metal_view = EngineView::of_loaded(&metal_backend, &metal_loaded);
    let metal_model = Arc::new(EmbeddingModel {
        model_id: metal_spec.model_id.clone(),
        task: ModelTask::Embed,
        loaded_model: metal_loaded,
        backend: metal_backend,
        tokenizer: make_test_tokenizer(&storage_dir, 512),
        fingerprint: metal_spec.fingerprint.clone(),
        engine_identity: metal_spec.engine_identity.clone(),
        owned_tokenizer_policy: None,
        view: metal_view,
    });

    let mut ane_spec = catalog_fixture_config("qwen3-embedding-0.6b.owned-cuda");
    ane_spec.model_id = "test-ane-lane".to_string();
    ane_spec.engine = CUDA_WORKER_ENGINE.to_string();
    ane_spec.task = "embed".to_string();
    // A stale stored budget must not override the manifest's ceiling.
    ane_spec.max_tokens = 4096;
    ane_spec.fingerprint = Fingerprint(
        "ane-fingerprint-0000000000000000000000000000000000000000000000000000000000000000"
            .to_string(),
    );

    let worker_config = WorkerHostConfig::new(
        PathBuf::from("/bin/false"),
        storage_dir.join("test-ane-worker"),
    );
    let worker_engine = WorkerEngine::new(worker_config).expect("create worker engine");
    let ane_loaded = worker_engine.insert_loaded_model_for_test(
        "ane-host-model-0".to_string(),
        384,
        32,
        Some(vec![128, 256, 8192]),
    );
    let ane_backend = EmbedBackend::Worker(Arc::new(Mutex::new(worker_engine)));
    let ane_view = EngineView::of_loaded(&ane_backend, &ane_loaded);
    let ane_model = Arc::new(EmbeddingModel {
        model_id: ane_spec.model_id.clone(),
        task: ModelTask::Embed,
        loaded_model: ane_loaded,
        backend: ane_backend,
        tokenizer: make_test_tokenizer(&storage_dir, 512),
        fingerprint: ane_spec.fingerprint.clone(),
        engine_identity: ane_spec.engine_identity.clone(),
        owned_tokenizer_policy: None,
        view: ane_view,
    });

    let mut unloaded_spec = catalog_fixture_config("qwen3-embedding-0.6b.owned-cuda");
    unloaded_spec.model_id = "test-unloaded-lane".to_string();
    unloaded_spec.engine = CUDA_WORKER_ENGINE.to_string();
    unloaded_spec.task = "embed".to_string();
    unloaded_spec.max_tokens = 256;

    {
        let mut catalog = state.runtime.catalog.lock().expect("catalog locks");
        catalog.clear();
        catalog.insert(
            metal_spec.model_id.clone(),
            ModelSlot {
                spec: metal_spec.clone(),
                loaded: Some(metal_model),
                state: ModelRuntimeState::Ready,
                notify: Arc::new(Notify::new()),
                last_cold_load_ms: Some(18.5),
            },
        );
        catalog.insert(
            ane_spec.model_id.clone(),
            ModelSlot {
                spec: ane_spec.clone(),
                loaded: Some(ane_model),
                state: ModelRuntimeState::Ready,
                notify: Arc::new(Notify::new()),
                last_cold_load_ms: Some(32.0),
            },
        );
        catalog.insert(
            unloaded_spec.model_id.clone(),
            ModelSlot {
                spec: unloaded_spec.clone(),
                loaded: None,
                state: ModelRuntimeState::Unloaded,
                notify: Arc::new(Notify::new()),
                last_cold_load_ms: None,
            },
        );
    }

    let payload = models_list_payload(&state);
    let models = payload["models"]
        .as_array()
        .expect("models array in payload");

    assert_eq!(models.len(), 3);
    for row in models {
        assert!(
            row["max_tokens"].as_u64().unwrap_or(0) > 0,
            "every models.list row must carry positive max_tokens: {row:?}"
        );
        assert!(
            row.get("max_tokens_source").is_some(),
            "every row must disclose max_tokens_source: {row:?}"
        );
        assert!(
            row.get("device_class").is_some(),
            "every row must identify device_class: {row:?}"
        );
        assert!(
            row.get("fingerprints").is_some(),
            "every row must carry fingerprints: {row:?}"
        );
        assert!(
            row.get("state").is_some(),
            "every row must carry state: {row:?}"
        );
        assert!(
            row.get("certified").is_some(),
            "every row must carry certified flag: {row:?}"
        );
    }

    let metal_row = models
        .iter()
        .find(|r| r["model_id"] == "test-metal-lane")
        .expect("metal row exists");
    assert_eq!(metal_row["dtype"], "f16");
    assert_eq!(metal_row["device_class"], "metal");
    assert_eq!(metal_row["certified"], false);
    assert_eq!(metal_row["warm_load_cost_hint_ms"], 18.5);
    assert_eq!(metal_row["recommended_batch"]["rows"], 8);
    assert_eq!(metal_row["max_tokens"], 8192);
    assert_eq!(metal_row["max_tokens_source"], "manifest");
    // Metal only reports live buckets and dimensions on macOS.
    if cfg!(target_os = "macos") {
        assert_eq!(metal_row["bucket_ladder"], json!([128, 256, 384, 512]));
        assert_eq!(metal_row["dims"], 384);
    } else {
        assert!(metal_row.get("bucket_ladder").is_none());
    }

    let ane_row = models
        .iter()
        .find(|r| r["model_id"] == "test-ane-lane")
        .expect("ane row exists");
    assert_eq!(ane_row["max_tokens"], 8192);
    assert_eq!(ane_row["max_tokens_source"], "manifest");
    assert_eq!(ane_row["bucket_ladder"], json!([128, 256, 8192]));
    assert_eq!(ane_row["max_tokens"], ane_row["bucket_ladder"][2]);
    assert_eq!(ane_row["dims"], 384);
    assert_eq!(ane_row["dtype"], "f16");
    assert_eq!(ane_row["device_class"], "cuda");
    assert_eq!(
        ane_row["certified"], false,
        "uncertified worker lane cannot advertise certified=true"
    );
    assert_eq!(ane_row["warm_load_cost_hint_ms"], 32.0);
    assert_eq!(ane_row["recommended_batch"]["rows"], 8);
    assert_eq!(
        ane_row["recommended_batch"]["token_budget"],
        DEFAULT_ENGINE_BATCH_TOKEN_BUDGET
    );

    let unloaded_row = models
        .iter()
        .find(|r| r["model_id"] == "test-unloaded-lane")
        .expect("unloaded row exists");
    assert_eq!(unloaded_row["max_tokens"], 8192);
    assert_eq!(unloaded_row["max_tokens_source"], "manifest");
    assert!(
        unloaded_row.get("bucket_ladder").is_none(),
        "unloaded lane must omit unknown bucket ladder"
    );
    assert!(
        unloaded_row.get("dims").is_none(),
        "unloaded lane must omit unknown dims"
    );
    assert_eq!(unloaded_row["device_class"], "cuda");
    assert_eq!(unloaded_row["certified"], false);
}

#[test]
fn models_list_every_row_carries_max_tokens_and_matches_enforced_source() {
    let (_storage_dir, descriptor) = test_storage_descriptor("models-list-source-match");
    let store = Arc::new(SynapseStore::open(&descriptor).expect("open test store"));
    let profile = test_machine_profile("test-os");
    store
        .activate_profile(&profile, 1, 1000)
        .expect("activate profile");
    let state = test_module_state(store, profile);

    let payload = models_list_payload(&state);
    let models = payload["models"]
        .as_array()
        .expect("models array in payload");

    assert!(
        !models.is_empty(),
        "models.list must contain at least one model"
    );
    for row in models {
        let max_tokens = row["max_tokens"].as_u64();
        assert!(
            max_tokens.is_some_and(|val| val > 0),
            "row {} missing positive max_tokens: {row:?}",
            row["model_id"]
        );
        if row["model_id"] == "stuck-model" {
            assert_eq!(
                max_tokens,
                Some(128),
                "stuck-model max_tokens must match catalog value (128)"
            );
        }
    }
}

/// An engine is locked for the whole of a request, so neither of these calls
/// may ask it anything while one runs.
#[cfg(unix)]
#[tokio::test]
async fn a_busy_engine_delays_neither_models_list_nor_findings() {
    let (root, descriptor) = test_storage_descriptor("busy-engine");
    let state = catalog_test_state(&root, &descriptor, "gte-modernbert-base.owned-cuda");
    let model = state.runtime.loaded_models()[0].clone();
    let EmbedBackend::Worker(engine) = &model.backend else {
        panic!("the fixture serves from a worker")
    };
    engine
        .lock()
        .unwrap()
        .quarantine_transcribe_for_test(&model.loaded_model);
    diagnostics_findings::refresh(&state);

    let request = engine.lock().unwrap();
    let (sent, received) = std::sync::mpsc::channel();
    let caller = state.clone();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for method in ["models.list", "diagnostics.findings"] {
            let reply = runtime.block_on(dispatch_request(
                caller.clone(),
                MethodEnvelope {
                    method: method.into(),
                    params: Value::Null,
                },
            ));
            let _ = sent.send(response_result(reply, method));
        }
    });
    let answer = |method: &str| {
        received
            .recv_timeout(Duration::from_secs(10))
            .unwrap_or_else(|_| panic!("{method} must not wait for a busy engine"))
    };
    let list = answer("models.list");
    let row = list["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["model_id"] == "catalog-sequence-test")
        .unwrap();
    assert_eq!(row["dims"], 1);
    let findings = answer("diagnostics.findings");
    assert_eq!(findings["findings"][0]["check"], "worker_quarantined");
    assert_eq!(
        findings["findings"][0]["samples"],
        json!([{"lane_id":"catalog-sequence-test","cached":false}]),
        "a busy engine's last known state is still reported"
    );
    drop(request);
    drop(model);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

/// Texts are private, so a job made from many of them must not leave them in
/// the store.
#[cfg(unix)]
#[test]
fn catalog_batch_job_stores_counts_and_sizes_but_no_texts() {
    let (root, state) = installed_catalog_boundary_state("gte-modernbert-base", "cuda");
    let lane = catalog::lane_id("gte-modernbert-base", "cuda");
    let count = state.runtime.inline.max_items + 1;
    let items = (0..count)
        .map(|row| json!({"id":format!("row-{row}"),"text":"a a"}))
        .collect::<Vec<_>>();
    let response = boundary_call(
        &state,
        "embed.batch",
        json!({"model":lane,"items":items,"request_key":"many-texts"}),
    );
    let id = response["job_id"].as_str().expect("a job");
    let record = state.store.get_job(id).unwrap().unwrap();
    assert_eq!(
        record.params_json,
        Some(json!({"model":lane,"items":count,"request_bytes":count * (3 + 128)}))
    );
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// Runs an `embed.batch` whose reply names a job to that job's end and returns
/// its record.
#[cfg(unix)]
async fn finished_job(state: &Arc<ModuleState>, reply: HandlerOutcome) -> JobRecord {
    let reply = response_result(reply, "embed.batch");
    let id = reply["job_id"]
        .as_str()
        .unwrap_or_else(|| panic!("{reply}"));
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let record = state.store.get_job(id).unwrap().unwrap();
            if record.terminal_at_ms.is_some() {
                break record;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the job must end")
}

/// Changes the limits for direct requests once no job uses the state any more.
#[cfg(unix)]
async fn set_inline_limits(state: &mut Arc<ModuleState>, max_items: usize, max_tokens: u64) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let runtime = Arc::get_mut(state).and_then(|state| Arc::get_mut(&mut state.runtime));
            if let Some(runtime) = runtime {
                runtime.inline.max_items = max_items;
                runtime.inline.max_tokens = max_tokens;
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the job's task must end");
}

/// A removal of a model has to know the jobs that still need it, whichever limit
/// made the batch a job.
#[cfg(unix)]
#[tokio::test]
async fn a_batch_job_uses_its_model_until_it_ends_whichever_limit_it_exceeds() {
    let (root, mut state) = installed_catalog_boundary_state("gte-modernbert-base", "metal");
    let lane = catalog::lane_id("gte-modernbert-base", "metal");
    let (entry, backend) = resolved_catalog_lane(&state.runtime, &lane).unwrap();
    let items = [EmbedBatchItem {
        id: "x".into(),
        text: "a a".into(),
    }];
    let digest = compute_request_digest(
        "embed.batch",
        &lane,
        &backend.fingerprint,
        &EmbedConstraints::default(),
        &items,
    );
    let model = entry.id.clone();
    for (key, max_items, max_tokens) in [("rows", 0, 8192), ("tokens", 64, 1)] {
        set_inline_limits(&mut state, max_items, max_tokens).await;
        // The job waits for its turn as long as the test holds its place.
        let place = state.runtime.embed_digest_writers.acquire(&digest).await;
        let batch = json!({"model":lane,"request_key":key,"items":[{"id":"x","text":"a a"}]});
        let reply = embed_batch(state.clone(), batch).await;
        let users = state.runtime.catalog_jobs.lock().unwrap().clone();
        drop(place);
        let job = finished_job(&state, reply).await;
        assert_eq!(
            users,
            BTreeMap::from([(job.job_id, model.clone())]),
            "{key}"
        );
    }
    set_inline_limits(&mut state, 64, 8192).await;
    assert!(state.runtime.catalog_jobs.lock().unwrap().is_empty());
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// A batch can become a job for its number of rows, before its model is loaded,
/// or for its number of tokens. Both are the same job, so a caller's key finds
/// it and another key's job takes over its pages.
#[cfg(unix)]
#[tokio::test]
async fn a_batch_is_the_same_job_whichever_limit_it_exceeds() {
    let (root, mut state) = installed_catalog_boundary_state("gte-modernbert-base", "metal");
    let lane = catalog::lane_id("gte-modernbert-base", "metal");
    let batch = |key: &str| {
        json!({"model":lane,"request_key":key,
            "items":[{"id":"x","text":"a"},{"id":"y","text":"a a"}]})
    };
    set_inline_limits(&mut state, 1, 8192).await;
    let reply = embed_batch(state.clone(), batch("first")).await;
    let by_rows = finished_job(&state, reply).await;
    assert_eq!(by_rows.state, JOB_STATE_DONE, "{by_rows:?}");
    let reply = embed_batch(state.clone(), batch("second")).await;
    let other_key = finished_job(&state, reply).await;

    set_inline_limits(&mut state, 64, 1).await;
    let reply = embed_batch(state.clone(), batch("first")).await;
    let same_key = finished_job(&state, reply).await;
    let reply = embed_batch(state.clone(), batch("third")).await;
    let by_tokens = finished_job(&state, reply).await;

    assert_eq!(same_key.job_id, by_rows.job_id);
    for job in [&other_key, &by_tokens] {
        assert_ne!(job.job_id, by_rows.job_id);
        assert_eq!(job.state, JOB_STATE_DONE, "{job:?}");
        assert_eq!(job.request_digest, by_rows.request_digest);
    }
    let embedded = state
        .runtime
        .activity_telemetry
        .completed_tokens
        .load(Ordering::Relaxed);
    assert_eq!(embedded, 3 + 4, "the first job's work was done again");
    drop(state);
    let _ = fs::remove_dir_all(root);
}

/// The request has already tokenized its texts to check their length. The job
/// embeds those tokens instead of making them a second time.
#[cfg(unix)]
#[tokio::test]
async fn a_catalog_job_embeds_the_tokens_its_request_was_checked_with() {
    let (root, state) = installed_catalog_boundary_state("gte-modernbert-base", "metal");
    let entry = state
        .runtime
        .release_catalog
        .entry("gte-modernbert-base")
        .unwrap()
        .clone();
    let backend = entry.backend("metal").unwrap().clone();
    // The text itself has three tokens.
    let batch = CatalogEmbedBatch {
        items: Arc::new(vec![EmbedBatchItem {
            id: "x".into(),
            text: "a".into(),
        }]),
        sequences: Some(crate::request_tokenization::CatalogSequences {
            _tokenizer: make_test_tokenizer(&root, 8192),
            ids: vec![vec![3, 1, 1, 1, 2]],
            rerank_request: None,
        }),
        constraints: EmbedConstraints::default(),
    };
    let key = Some("tokens".to_owned());
    let reply = submit_catalog_embed_job(state.clone(), entry, backend, key, batch).await;
    let job = finished_job(&state, reply).await;
    let page = embed_result(state.clone(), json!({"job_id":job.job_id})).await;
    let page = response_result(page, "embed.result");
    assert_eq!(page["real_token_counts"], json!([5]), "{page}");
    drop(state);
    let _ = fs::remove_dir_all(root);
}
