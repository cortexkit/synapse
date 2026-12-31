use super::*;
#[cfg(unix)]
use crate::tests::catalog_request_tests::installed_catalog_boundary_state;
use std::hint::black_box;

const MODERNBERT_RERANK: &str = "gte-reranker-modernbert-base.owned-metal";
const QWEN_RERANK: &str = "qwen3-reranker-0.6b.owned-metal";

fn pinned_tokenizer(profile: &CatalogProfile, max_tokens: usize) -> Arc<SanitizedTokenizer> {
    let digest = profile.model()["files"]["tokenizer.json"].as_str().unwrap();
    let assets = PathBuf::from(
        env::var_os("SYNAPSE_TOKEN_IDENTITY_ASSETS")
            .expect("fetch checksum-pinned assets with scripts/fetch-token-identity-assets.py"),
    );
    let path = assets.join(digest);
    assert_eq!(sha256_file(&path).unwrap(), digest);
    Arc::new(SanitizedTokenizer::from_file(path, TokenizerConfig { max_tokens }).unwrap())
}

fn mixed_texts() -> Vec<String> {
    vec![
        String::new(),
        "fox".into(),
        "  Café 東京 🦊\n[SEP] [CLS]\n".into(),
        " A vector database stores embeddings for similarity search.\n".repeat(55),
    ]
}

// Reproduce the old per-body Qwen encode and the existing paired ModernBERT
// encode. Never use the new batch helper to compute expected IDs.
fn reference_pairs(
    tokenizer: &SanitizedTokenizer,
    model: &Value,
    query: &str,
    candidates: &[&str],
) -> Vec<Vec<u32>> {
    let tokenizer = tokenizer.tokenizer();
    if model["grammar"]["kind"] == "template" {
        let template = &model["grammar"]["template"];
        let encode = |text: &str| tokenizer.encode(text, false).unwrap().get_ids().to_vec();
        let prefix = encode(template["prefix"].as_str().unwrap());
        let suffix = encode(template["suffix"].as_str().unwrap());
        candidates
            .iter()
            .map(|candidate| {
                let (head, tail) = template["body_format"]
                    .as_str()
                    .unwrap()
                    .split_once("{query}")
                    .unwrap();
                let (middle, end) = tail.split_once("{doc}").unwrap();
                let head = head.replace("{instruction}", template["instruction"].as_str().unwrap());
                let body = format!("{head}{query}{middle}{candidate}{end}");
                [prefix.as_slice(), &encode(&body), suffix.as_slice()].concat()
            })
            .collect()
    } else {
        let inputs = candidates
            .iter()
            .map(|candidate| (query, *candidate))
            .collect::<Vec<_>>();
        tokenizer
            .encode_batch(inputs, true)
            .unwrap()
            .into_iter()
            .map(|encoding| encoding.get_ids().to_vec())
            .collect()
    }
}

fn uncached_profile(id: &str) -> (CatalogManifest, Value) {
    let bytes = include_bytes!("../../../../bench/parity/models.json");
    let typed = CatalogManifest::from_slice(bytes).unwrap();
    let manifest = serde_json::to_value(&typed).unwrap();
    let slug = manifest["profiles"][id]["model"].as_str().unwrap();
    let identity = (id.to_owned(), slug.to_owned());
    CatalogProfile::validate_template(&typed, &identity.1).unwrap();
    black_box(identity);
    (typed, manifest)
}

fn time_us(iterations: u32, mut work: impl FnMut()) -> f64 {
    work();
    let started = Instant::now();
    for _ in 0..iterations {
        work();
    }
    started.elapsed().as_secs_f64() * 1_000_000.0 / f64::from(iterations)
}

#[test]
#[ignore = "host-only timing with checksum-pinned tokenizer files in SYNAPSE_TOKEN_IDENTITY_ASSETS"]
fn catalog_rerank_host_timing() {
    let mixed = mixed_texts();
    let candidates: Vec<_> = (0..20).map(|i| mixed[i % mixed.len()].clone()).collect();
    let query = "What is a vector database?";
    for id in [MODERNBERT_RERANK, QWEN_RERANK] {
        let profile = CatalogProfile::load(id).unwrap();
        let tokenizer = pinned_tokenizer(profile, usize::MAX);
        let params: RerankScoreParams =
            serde_json::from_value(json!({"query":query,"candidates":candidates})).unwrap();
        let candidates = text_refs(&params.candidates);
        let load_before = time_us(300, || {
            black_box(uncached_profile(black_box(id)));
        });
        let load_after = time_us(100_000, || {
            black_box(CatalogProfile::load(black_box(id)).unwrap());
        });
        println!("{id} warm profile load: {load_before:.3} -> {load_after:.3} us/call");

        // Warm tokenizer already loaded; measure the host work from profile lookup
        // through pair encoding, the context ceiling check, and reply tokenization.
        let rerank_before = time_us(100, || {
            let (_typed, manifest) = uncached_profile(black_box(id));
            let slug = manifest["profiles"][id]["model"].as_str().unwrap();
            let pairs = reference_pairs(&tokenizer, &manifest["models"][slug], query, &candidates);
            catalog_sequence_ceiling(0, &pairs).unwrap();
            black_box(pairs);
            black_box(tokenize_rerank_reply(&tokenizer, &params).unwrap());
        });
        let rerank_after = time_us(100, || {
            let profile = CatalogProfile::load(black_box(id)).unwrap();
            let prepared = tokenize_rerank_pairs(
                &tokenizer,
                Some(profile),
                query,
                &candidates,
                id == MODERNBERT_RERANK,
                true,
            )
            .unwrap();
            black_box(prepared.ids);
            if let Some(request) = prepared.rerank_request {
                black_box(reused_rerank_disclosures(&tokenizer, &request).unwrap());
                black_box(request);
            } else {
                black_box(tokenize_rerank_reply(&tokenizer, &params).unwrap());
            }
        });
        println!("{id} 20-candidate host preflight and reply tokens: {rerank_before:.3} -> {rerank_after:.3} us/request");
    }
}

/// Long inputs are tokenized a few at a time. Their order, their number and the
/// input that a refusal names don't depend on the groups.
#[test]
#[cfg(unix)]
fn a_refusal_names_the_input_and_not_its_place_in_a_group() {
    const MAX: usize = ENCODE_GROUP_BYTES;
    assert_eq!(
        encode_groups([3, 4, MAX, 5, MAX - 5].into_iter()),
        [0..2, 2..3, 3..5]
    );
    // One unknown word, so it's long and still a single token.
    let word = "x".repeat(MAX / 2 + 1);
    let too_long = "a ".repeat(8193);
    for (id, query) in [
        ("qwen3-embedding-0.6b", None),
        ("gte-reranker-modernbert-base", Some("a")),
    ] {
        let (root, state) = installed_catalog_boundary_state(id, "metal");
        let lane = format!("{id}-metal");
        let tokens = |texts: &[&str]| {
            preflight_catalog_sequences(&state, Some(&lane), None, None, query, texts)
        };
        let accepted = tokens(&[&word, &word, "a"]).ok().unwrap();
        assert_eq!(accepted.ids.len(), 3, "{id}");
        assert_eq!(accepted.ids[0], accepted.ids[1], "{id}");
        assert_ne!(accepted.ids[1], accepted.ids[2], "{id}");
        let error = tokens(&[&word, &word, "a", &too_long]).err().unwrap();
        assert_eq!(error.code, "sequence_too_long", "{id}");
        assert_eq!(error.details.unwrap()["item_id"], "3", "{id}");
        drop(accepted);
        drop(state);
        let _ = fs::remove_dir_all(root);
    }
}

#[test]
fn catalog_profile_load_reuses_validated_entries() {
    let modernbert = CatalogProfile::load(MODERNBERT_RERANK).unwrap();
    let qwen = CatalogProfile::load(QWEN_RERANK).unwrap();
    assert!(std::ptr::eq(
        qwen,
        CatalogProfile::load(QWEN_RERANK).unwrap()
    ));
    assert!(std::ptr::eq(modernbert.typed, qwen.typed));
    assert!(std::ptr::eq(modernbert.manifest, qwen.manifest));
    // The catalog's own checks and the speech host read this same copy.
    let compiled = synapse_parity::manifest::compiled().unwrap();
    assert!(std::ptr::eq(qwen.typed, &compiled.typed));
    assert!(std::ptr::eq(qwen.manifest, &compiled.json));
    assert!(
        matches!(CatalogProfile::load("does-not-exist"), Err(ModuleError::Config(message))
        if message == "model_unsupported: unknown profile does-not-exist")
    );
}

#[test]
#[ignore = "requires checksum-pinned tokenizer files in SYNAPSE_TOKEN_IDENTITY_ASSETS"]
fn catalog_batch_matches_per_text_ids_counts_and_disclosures() {
    let texts = mixed_texts();
    let texts = text_refs(&texts);
    for id in [
        "gte-modernbert-base.owned-metal",
        "qwen3-embedding-0.6b.owned-metal",
        MODERNBERT_RERANK,
        QWEN_RERANK,
    ] {
        let profile = CatalogProfile::load(id).unwrap();
        // Include truncation, and compare text hashes/decoded text as well as IDs.
        let tokenizer = pinned_tokenizer(profile, 32);
        assert_eq!(
            tokenizer.tokenize_batch_parallel(&texts).unwrap(),
            tokenizer.tokenize_batch(texts.iter().copied()).unwrap(),
            "{id}"
        );
        for special in [false, true] {
            let expected: Vec<_> = texts
                .iter()
                .map(|text| {
                    tokenizer
                        .tokenizer()
                        .encode(*text, special)
                        .unwrap()
                        .get_ids()
                        .to_vec()
                })
                .collect();
            assert_eq!(
                encode_catalog_batch(&tokenizer, &texts, special).unwrap(),
                expected,
                "{id}"
            );
        }
    }
    for id in [MODERNBERT_RERANK, QWEN_RERANK] {
        let profile = CatalogProfile::load(id).unwrap();
        let tokenizer = pinned_tokenizer(profile, usize::MAX);
        for query in &texts {
            let expected = tokenizer
                .tokenize_batch_without_special_tokens(
                    std::iter::once(*query).chain(texts.iter().copied()),
                )
                .unwrap();
            let modernbert = id == MODERNBERT_RERANK;
            let prepared =
                tokenize_rerank_pairs(&tokenizer, Some(profile), query, &texts, modernbert, true)
                    .unwrap();
            assert_eq!(
                prepared.ids,
                reference_pairs(&tokenizer, profile.model(), query, &texts),
                "{id}"
            );
            let (request, counts, disclosures) = if modernbert {
                let request = prepared.rerank_request.unwrap();
                let (counts, disclosures) =
                    reused_rerank_disclosures(&tokenizer, &request).unwrap();
                assert!(
                    reused_rerank_disclosures(&pinned_tokenizer(profile, 1), &request).is_none()
                );
                (request, counts, disclosures)
            } else {
                assert!(prepared.rerank_request.is_none());
                let params =
                    serde_json::from_value(json!({"query":query,"candidates":texts})).unwrap();
                tokenize_rerank_reply(&tokenizer, &params).unwrap()
            };
            assert_eq!(request.query, expected.batch.items[0]);
            assert_eq!(request.candidates, expected.batch.items[1..]);
            assert_eq!(counts, expected.real_token_counts);
            assert_eq!(disclosures, expected.disclosures);
        }
    }
}

#[test]
#[ignore = "requires checksum-pinned tokenizer files in SYNAPSE_TOKEN_IDENTITY_ASSETS"]
fn multilingual_catalog_boundary_matches_upstream_token_ids_and_fingerprints() {
    let (root, state) =
        crate::catalog_runtime_tests::isolated_catalog_state("multilingual-token-ids", true);
    let assets = PathBuf::from(env::var_os("SYNAPSE_TOKEN_IDENTITY_ASSETS").expect(
        "fetch pinned assets with scripts/fetch-token-identity-assets.py --catalog crates/synapse-module/src/catalog/models-preview.json",
    ));
    let mint = env::var("SYNAPSE_MINT_MULTILINGUAL_PINS").as_deref() == Ok("1");
    for (model, task) in [
        ("bekko-embedding-a25m", ModelTask::Embed),
        ("mmbert-reranker-base", ModelTask::Rerank),
    ] {
        let entry = state.runtime.release_catalog.entry(model).unwrap();
        let metal = entry.backend("metal").unwrap();
        let asset = entry.backend_files("metal")["tokenizer"];
        let tokenizer_path = state.model_cache.blob_path(&asset.sha256);
        fs::create_dir_all(tokenizer_path.parent().unwrap()).unwrap();
        fs::copy(assets.join(&asset.sha256), &tokenizer_path).unwrap();
        crate::catalog_lane_tests::install_record(&state, entry, "metal");

        let metal_profile = metal.profile.as_deref().unwrap();
        let refs = synapse_certify::self_check::load(metal_profile).unwrap();
        // The ids were captured by the upstream Transformers tokenizer, not
        // by the module whose catalog preparation is under test.
        for case in refs
            .cases
            .iter()
            .filter(|case| case["id"].as_str().unwrap().starts_with("language-"))
        {
            let (query, text) = if task == ModelTask::Embed {
                (None, case["text"].as_str().unwrap())
            } else {
                (case["query"].as_str(), case["document"].as_str().unwrap())
            };
            let actual =
                preflight_catalog_sequences(&state, Some(model), None, None, query, &[text])
                    .unwrap();
            let expected: Vec<u32> = serde_json::from_value(case["input_ids"].clone()).unwrap();
            assert_eq!(actual.ids, [expected], "{model}: {}", case["id"]);
        }

        let tokenizer = pinned_tokenizer(CatalogProfile::load(metal_profile).unwrap(), usize::MAX);
        for backend in &entry.backends {
            let profile_id = backend.profile.as_deref().unwrap();
            let mut spec =
                catalog_profile_lane_spec(&state, entry, backend, profile_id, false).unwrap();
            spec.tokenizer_sanitized_digest = format!("sha256:{}", tokenizer.sanitized_sha256());
            let spec =
                normalize_catalog_model(spec, &InlineConfig::default(), &JobConfig::default())
                    .unwrap();
            if mint {
                println!("{} {}", spec.model_id, spec.fingerprint.0);
            } else {
                assert_eq!(spec.fingerprint.0, backend.fingerprint, "{profile_id}");
            }
        }
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
