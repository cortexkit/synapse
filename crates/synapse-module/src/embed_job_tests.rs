//! What embedding jobs keep, share and refuse, on the deterministic test engine.

use super::{embed_result_samples_tests::*, JOB_TEXT_BYTES};
use crate::*;

fn embedded_tokens(state: &ModuleState) -> u64 {
    let telemetry = &state.runtime.activity_telemetry;
    telemetry.completed_tokens.load(Ordering::Relaxed)
}

/// The last engine call of a job fails. What the calls before it returned stays
/// readable, and the next attempt doesn't compute it again.
#[tokio::test]
async fn a_failed_engine_call_loses_nothing_that_was_finished_before_it() {
    let faulty = format!(",\"faulty\":{}", test_deterministic::FAULTY_TOKEN);
    let (dir, state, _) = fixture_with_vocabulary(60_000, &faulty);
    load_model(&state).await;
    let before = embedded_tokens(&state);
    let items = [
        ("a", "faulty hello world"),
        ("b", "hello"),
        ("c", "hello world"),
    ];
    for attempt in 0..2 {
        let params = batch_params(&items, Some("fails-at-the-end"));
        let reply = response_json(embed_batch(state.clone(), params).await);
        let id = job_id(&reply).to_owned();
        let record = finished(&state, &id).await;
        assert_eq!(record["state"], JOB_STATE_FAILED_TRANSIENT, "{record}");
        assert_eq!(record["page_count"], 2, "attempt {attempt}: {record}");
        for (page, item) in [(0, "b"), (1, "c")] {
            let reply = poll(&state, &id, page).await;
            assert_eq!(reply["result"]["vectors"][0]["id"], item);
        }
        assert_eq!(embedded_tokens(&state) - before, 1 + 2, "attempt {attempt}");
    }
    close_fixture(dir, state).await;
}

/// When the model behind a name changes, a key that was used before is refused,
/// and a new key gets results of the new model instead of the kept ones.
#[tokio::test]
async fn a_new_key_gets_the_results_of_the_model_that_serves_now() {
    let (dir, state, config) = fixture(60_000);
    let submit = async |key: &str| {
        response_json(embed_batch(state.clone(), batch_params(&ITEMS, Some(key))).await)
    };
    let submit_job = async |key: &str| {
        let reply = submit(key).await;
        job_id(&reply).to_owned()
    };
    let old_job = submit_job("old-key").await;
    assert_eq!(finished(&state, &old_job).await["state"], JOB_STATE_DONE);
    let old = poll(&state, &old_job, 0).await["result"]["fingerprint"].clone();

    let new = json!(replace_model(&dir, &state, &config));
    assert_ne!(new, old);
    let refused = submit("old-key").await;
    assert_eq!(refused["result"]["error"]["code"], "idempotency_conflict");
    let new_job = submit_job("new-key").await;
    assert_eq!(finished(&state, &new_job).await["state"], JOB_STATE_DONE);
    for page in 0..3 {
        for (job, fingerprint) in [(&old_job, &old), (&new_job, &new)] {
            let reply = poll(&state, job, page).await;
            assert_eq!(&reply["result"]["fingerprint"], fingerprint, "{reply}");
        }
    }
    close_fixture(dir, state).await;
}

/// Jobs hold their texts until they end. Once they hold as much as they may, a
/// new job is refused before it is stored, but a caller still finds its own.
#[tokio::test]
async fn waiting_jobs_hold_a_bounded_amount_of_text() {
    let (dir, state, _) = fixture(60_000);
    let digest = batch_digest(&load_model(&state).await);
    let writer = state.runtime.embed_digest_writers.acquire(&digest).await;
    let submit = async |key: &str| {
        response_json(embed_batch(state.clone(), batch_params(&ITEMS, Some(key))).await)
    };
    let submit_job = async |key: &str| {
        let reply = submit(key).await;
        job_id(&reply).to_owned()
    };
    let waiting = submit_job("waiting").await;
    let texts = &state.runtime.embed_job_texts;
    let items = ITEMS.map(|(id, text)| EmbedBatchItem {
        id: id.into(),
        text: text.into(),
    });
    let held = embed_job::held_bytes(&items);
    assert!(texts.reserve(JOB_TEXT_BYTES - held + 1).is_none());
    let rest = texts.reserve(JOB_TEXT_BYTES - held).unwrap();

    let refused = submit("one-too-many").await;
    let error = &refused["result"]["error"];
    assert_eq!(error["code"], "queue_full", "{refused}");
    crate::cause_baseline_tests::assert_causes(&error["details"], &["busy"]);
    crate::cause_baseline_tests::assert_error_sample("search-queue-full", "embed.batch", error);
    assert!(error["details"]["causes"][0].get("started").is_none());
    assert_eq!(error["class"], "transient");
    assert!(error["retry_after_ms"].as_u64().unwrap() >= 1_000);
    let minted = || state.runtime.admission_telemetry.snapshot().jobs_minted;
    assert_eq!(minted(), 1);
    assert_eq!(submit_job("waiting").await, waiting);

    drop(rest);
    let admitted = submit_job("one-too-many").await;
    assert_eq!(minted(), 2);
    drop(writer);
    for id in [&waiting, &admitted] {
        assert_eq!(finished(&state, id).await["state"], JOB_STATE_DONE);
    }
    wait_for_detached_jobs(&state).await;
    assert!(texts.reserve(JOB_TEXT_BYTES).is_some());
    close_fixture(dir, state).await;
}

/// A job whose time runs out while it waits for its turn is one failed job, and
/// not one that stays open.
#[tokio::test]
async fn a_job_that_expires_before_its_turn_is_counted_as_failed_once() {
    let (dir, state, _) = fixture(60_000);
    let digest = batch_digest(&load_model(&state).await);
    let writer = state.runtime.embed_digest_writers.acquire(&digest).await;
    let params = batch_params(&ITEMS, Some("expires"));
    let reply = response_json(embed_batch(state.clone(), params).await);
    let record = state.store.get_job(job_id(&reply)).unwrap().unwrap();
    let expired_at = record.execution_expires_ms.unwrap();
    state.store.purge_expired_jobs(expired_at).unwrap();
    drop(writer);
    wait_for_detached_jobs(&state).await;
    let counted = state.runtime.admission_telemetry.snapshot();
    assert_eq!(counted.jobs_minted, 1);
    assert_eq!(counted.jobs_failed, 1);
    assert_eq!(counted.jobs_open, 0);
    close_fixture(dir, state).await;
}
