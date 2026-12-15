//! Regression tests for embed and rerank request validation, admission order
//! and profile self-check retries.

use super::*;

/// Results and checkpoints are keyed by item id, so a batch whose explicit
/// id collides with the id synthesized for a bare string must be refused
/// before it can be admitted.
#[test]
fn embed_batch_refuses_an_explicit_id_that_collides_with_a_positional_id() {
    let items: Vec<EmbedBatchItemParam> =
        serde_json::from_value(json!([{"id": "1", "text": "first"}, "second"])).unwrap();
    let error = batch_items(items, Vec::new()).unwrap_err();
    assert!(error.contains("'1'"), "{error}");
}

/// An over-count catalog rerank refuses on its fixed candidate limit before
/// composing and tokenizing any pair, so an over-long candidate in it is
/// never measured.
#[cfg(unix)]
#[tokio::test]
async fn catalog_rerank_candidate_limit_refuses_before_composing_pairs() {
    use super::tests::{response_result, test_storage_descriptor};
    let (dir, descriptor) = test_storage_descriptor("catalog-rerank-count-first");
    let state =
        super::tests::catalog_test_state(&dir, &descriptor, "qwen3-reranker-0.6b.owned-vulkan");
    let too_long = std::iter::repeat_n("a", 8193).collect::<Vec<_>>().join(" ");
    let mut candidates = vec![too_long];
    candidates.resize(state.runtime.inline.max_items + 1, "short".to_string());
    let result = response_result(
        rerank_score(
            state.clone(),
            json!({"model": "catalog-sequence-test", "query": "", "candidates": candidates}),
        )
        .await,
        "rerank.score",
    );
    let status = response_result(admission_status(state.clone()).await, "admission.status");
    drop(state);
    fs::remove_dir_all(dir).unwrap();
    let error = &result["error"];
    assert_eq!(error["code"], "request_too_large", "{result}");
    assert_eq!(error["class"], "permanent");
    assert_eq!(error["safe_to_retry_same_request"], false);
    assert!(error.get("retry_after_ms").is_none());
    assert_eq!(
        error["details"],
        json!({"candidates": 65, "max_candidates": 64, "max_tokens": 8192})
    );
    assert_eq!(status["refusals"]["request_too_large"]["count"], 1);
}

#[cfg(unix)]
#[tokio::test]
async fn rerank_total_token_limit_returns_permanent_refusal_with_details() {
    use super::tests::{catalog_test_state, response_result, test_storage_descriptor};
    let (dir, descriptor) = test_storage_descriptor("rerank-total-tokens");
    let mut state = catalog_test_state(&dir, &descriptor, "qwen3-reranker-0.6b.owned-vulkan");
    let inner = Arc::get_mut(&mut state).unwrap();
    let runtime = Arc::get_mut(&mut inner.runtime).unwrap();
    runtime.inline.max_tokens = 13;
    let model_id = "catalog-sequence-test";
    {
        let mut catalog = runtime.catalog.lock().unwrap();
        let slot = catalog.get_mut(model_id).unwrap();
        // Keep the loaded tokenizer but test a lane without a catalog profile so
        // the total includes the query and three extra tokens for each candidate.
        slot.spec.engine_identity.build_flags.remove("profile");
        let model = Arc::get_mut(slot.loaded.as_mut().unwrap()).unwrap();
        model.engine_identity.build_flags.remove("profile");
    }

    let result = response_result(
        rerank_score(
            state.clone(),
            json!({"model": model_id, "query": "a a", "candidates": ["a", "a a a"]}),
        )
        .await,
        "rerank.score",
    );
    let status = response_result(admission_status(state.clone()).await, "admission.status");
    drop(state);
    fs::remove_dir_all(dir).unwrap();

    let error = &result["error"];
    assert_eq!(error["code"], "request_too_large", "{result}");
    assert_eq!(error["class"], "permanent");
    assert_eq!(error["safe_to_retry_same_request"], false);
    assert!(error.get("retry_after_ms").is_none());
    assert_eq!(
        error["details"],
        json!({"tokens": 14, "max_tokens": 13, "candidates": 2, "max_candidates": 64})
    );
    assert_eq!(status["refusals"]["request_too_large"]["count"], 1);
}

#[cfg(unix)]
#[test]
fn models_list_publishes_configured_inline_budget_on_embed_and_rerank_rows() {
    use super::tests::{catalog_test_state, test_storage_descriptor};
    let (dir, descriptor) = test_storage_descriptor("models-list-inline-budget");
    let mut state = catalog_test_state(&dir, &descriptor, "qwen3-reranker-0.6b.owned-vulkan");
    let inner = Arc::get_mut(&mut state).unwrap();
    let runtime = Arc::get_mut(&mut inner.runtime).unwrap();
    runtime.inline.max_items = 7;
    runtime.inline.max_tokens = 1234;

    let payload = models_list_payload(&state);
    drop(state);
    fs::remove_dir_all(dir).unwrap();

    let models = payload["models"].as_array().expect("models list rows");
    for model_id in ["stuck-model", "catalog-sequence-test"] {
        let row = models
            .iter()
            .find(|row| row["model_id"] == model_id)
            .unwrap_or_else(|| panic!("missing row for {model_id}"));
        assert_eq!(
            row["inline_budget"],
            json!({"max_items": 7, "max_tokens": 1234}),
            "{model_id}"
        );
    }
}

/// A worker error while the profile self-check runs its reference inputs
/// compares no output. The check must stay pending, so the next attempt runs
/// it again and passes once the worker answers, instead of finding a persisted
/// failure that disables the lane for its whole self-check key.
#[cfg(unix)]
#[tokio::test]
async fn a_worker_error_during_the_profile_self_check_leaves_it_retryable() {
    use super::tests::ane_readiness_tests::{
        finish_ane_lane_fixture, packing_lane_fixture, PACKING_TEST_LANE,
    };
    let (fixture, peer) = packing_lane_fixture(ModuleConfig::default(), false).await;
    let state = fixture.state.clone();
    *state.runtime.profile_check_passes_for_test.lock().unwrap() = true;
    peer.lock().unwrap().fail_next_inference = true;
    let first = run_lane_check(&state, PACKING_TEST_LANE).await;
    let second = run_lane_check(&state, PACKING_TEST_LANE).await;
    let passed = profile_check_passed(&state, PACKING_TEST_LANE).map(|model| model.is_some());
    drop(state);
    finish_ane_lane_fixture(fixture).await;
    let error = match first {
        Err(error) => error,
        Ok(_) => panic!("the injected worker error must fail the first check"),
    };
    // The worker's own error comes back unchanged, not a self-check failure.
    assert_eq!(error.code, "injected", "{error:?}");
    assert!(second.is_ok(), "{:?}", second.err());
    assert!(matches!(passed, Ok(true)), "{passed:?}");
}

/// Windows cold loads reuse persisted file verification only when a file has
/// a stamp, and the stamp must change when the file's bytes do.
#[cfg(windows)]
#[test]
fn catalog_file_stamp_identifies_and_tracks_files_on_windows() {
    use std::io::Write;
    let (dir, _) = super::tests::test_storage_descriptor("windows-file-stamp");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("member.bin");
    fs::write(&path, b"weights").unwrap();
    let before = catalog_file_stamp(&path);
    std::thread::sleep(Duration::from_millis(50));
    fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b" changed")
        .unwrap();
    let after = catalog_file_stamp(&path);
    let _ = fs::remove_dir_all(&dir);
    let before = before.expect("an NTFS file must have a stamp");
    assert_ne!(Some(before), after);
}
