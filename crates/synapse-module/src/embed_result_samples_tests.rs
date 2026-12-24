use crate::*;
use std::collections::BTreeMap;
use subc_protocol::ErrorBody;

const REGENERATE: &str = "SYNAPSE_REGENERATE_EMBED_RESULT_SAMPLES";
const MODEL: &str = "test-minilm";
const ITEMS: [(&str, &str); 3] = [("a", "hello world"), ("b", "hello"), ("c", "world again")];
const PAGED_JOB: &str = "job-paged-sample";
const DEADLINE_JOB: &str = "job-deadline-sample";
const PERMANENT_JOB: &str = "job-permanent-sample";
const UNKNOWN_JOB: &str = "job-never-issued";

struct Reply {
    body: String,
    decoded: Value,
}

impl std::ops::Deref for Reply {
    type Target = Value;

    fn deref(&self) -> &Self::Target {
        &self.decoded
    }
}

impl std::fmt::Display for Reply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.body)
    }
}

impl Reply {
    fn with_job_id(self, actual: &str, placeholder: &str) -> Self {
        if self.decoded["result"].get("job_id").is_none() {
            return self;
        }
        assert_eq!(job_id(&self), actual);
        // Splice only the ID token. Re-encoding the whole reply could change
        // other wire bytes, including the spelling of floating-point values.
        let field = |id: &str| format!("\"job_id\":{}", serde_json::to_string(id).unwrap());
        let original = field(actual);
        let (prefix, suffix) = self.body.split_once(&original).unwrap();
        assert!(!suffix.contains(&original));
        Self::from_body(format!("{prefix}{}{suffix}", field(placeholder)))
    }

    fn from_body(body: String) -> Self {
        let decoded = serde_json::from_str(&body).unwrap();
        Self { body, decoded }
    }
}

fn response_json(outcome: HandlerOutcome) -> Reply {
    let body = match outcome {
        HandlerOutcome::Response(bytes) => String::from_utf8(bytes).unwrap(),
        HandlerOutcome::Error { code, message } => serde_json::to_string(&ErrorBody {
            code,
            message,
            detail: None,
        })
        .unwrap(),
        _ => panic!("expected a JSON response or a channel error"),
    };
    Reply::from_body(body)
}

fn fixture_spec(dir: &Path, filename: &str, config: &ModuleConfig) -> StoredModelConfig {
    let path = dir.join(filename);
    std::fs::write(&path, filename).unwrap();
    let preload = serde_json::from_value(json!({
        "model_id": MODEL,
        "engine": test_deterministic::NAME,
        "task": "embed",
        "profile": test_deterministic::PROFILE,
        "model_path": path,
        "tokenizer_path": dir.join("tokenizer.json"),
        "max_tokens": 16,
    }))
    .unwrap();
    build_preload_catalog_model(0, preload, &config.inline, &config.jobs).unwrap()
}

fn fixture(retention_ms: u64) -> (PathBuf, Arc<ModuleState>, ModuleConfig) {
    let (dir, descriptor) = tests::test_storage_descriptor("embed-result-samples");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = tests::test_machine_profile("embed-result-samples");
    store.observe_profile(&profile, 10, 1).unwrap();
    let mut state = tests::test_module_state(store, profile);
    let config = ModuleConfig {
        inline: InlineConfig {
            max_items: 1,
            deadline_ms: 10_000,
            ..InlineConfig::default()
        },
        jobs: JobConfig {
            execution_ttl_ms: 60_000,
            result_retention_ttl_ms: retention_ms,
            result_page_bytes: 2048,
            ..JobConfig::default()
        },
        ..ModuleConfig::default()
    };
    std::fs::write(
        dir.join("tokenizer.json"),
        br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1,"world":2,"again":3},"unk_token":"[UNK]"}}"#,
    )
    .unwrap();
    let spec = fixture_spec(&dir, "model.safetensors", &config);
    let inner = Arc::get_mut(&mut state).unwrap();
    inner.model_cache = Arc::new(ModelCache::new(dir.join("cache")));
    inner.runtime = Arc::new(RuntimeState::from_catalog(config.clone(), vec![spec]).unwrap());
    (dir, state, config)
}

fn batch_params(items: &[(&str, &str)], request_key: Option<&str>) -> Value {
    let items: Vec<_> = items
        .iter()
        .map(|(id, text)| json!({ "id": id, "text": text }))
        .collect();
    let mut params = json!({ "model": MODEL, "items": items });
    if let Some(key) = request_key {
        params["request_key"] = json!(key);
    }
    params
}

fn batch_digest() -> String {
    compute_request_digest(
        "embed.batch",
        MODEL,
        &json!({
            "target_fingerprint": null, "required_fingerprint": null,
            "required_epoch": null, "allow_equivalent": false, "accept_declared": false,
        }),
        &ITEMS.map(|(id, text)| (id.into(), sha256_hex(text.as_bytes()))),
    )
}

fn job_id(reply: &Value) -> &str {
    reply["result"]["job_id"]
        .as_str()
        .unwrap_or_else(|| panic!("expected a durable job ID: {reply}"))
}

async fn poll(state: &Arc<ModuleState>, id: &str, page: u32) -> Reply {
    response_json(embed_result(state.clone(), json!({ "job_id": id, "page": page })).await)
}

fn record_poll(
    samples: &mut Samples,
    name: &'static str,
    id: &str,
    placeholder: &str,
    page: u32,
    reply: Reply,
) {
    samples.record(
        name,
        "embed.result",
        json!({ "job_id": placeholder, "page": page }),
        reply.with_job_id(id, placeholder),
    );
}

async fn capture_paged_job(samples: &mut Samples) {
    let (dir, state, config) = fixture(60_000);
    let params = batch_params(&ITEMS[..1], None);
    let reply = response_json(embed_batch(state.clone(), params.clone()).await);
    assert_eq!(reply["result"]["vectors"][0]["id"], "a", "{reply}");
    assert!(reply["result"].get("job_id").is_none(), "{reply}");
    samples.record("batch-inline", "embed.batch", params, reply);
    let model = model_slot_snapshot(&state.runtime, MODEL)
        .and_then(|slot| slot.loaded)
        .unwrap();

    // Keep the detached task out of the claim transaction while the test
    // controls when each genuine result page becomes visible to the reader.
    let digest = batch_digest();
    let writer = state.runtime.embed_digest_writers.acquire(&digest).await;
    let params = batch_params(&ITEMS, Some("paged-sample"));
    let reply = response_json(embed_batch(state.clone(), params.clone()).await);
    let id = job_id(&reply).to_owned();
    assert_eq!(reply["result"]["state"], JOB_STATE_QUEUED);
    samples.record(
        "batch-job",
        "embed.batch",
        params,
        reply.with_job_id(&id, PAGED_JOB),
    );

    let reply = poll(&state, &id, 0).await;
    assert_eq!(reply["result"]["state"], JOB_STATE_QUEUED);
    assert_eq!(reply["result"]["pages_available"], 0);
    record_poll(samples, "queued", &id, PAGED_JOB, 0, reply);

    let JobAttemptClaim::Claimed(record) = state
        .store
        .claim_job_attempt(&id, state.module_generation, now_ms())
        .unwrap()
    else {
        panic!("the page fixture's job must be claimable");
    };
    assert_eq!(record.request_digest, digest);
    let reply = poll(&state, &id, 0).await;
    assert_eq!(reply["result"]["state"], JOB_STATE_RUNNING);
    assert_eq!(reply["result"]["pages_available"], 0);
    record_poll(samples, "running", &id, PAGED_JOB, 0, reply);

    // Admit a second writer before any checkpoint has been published. Its
    // real execution attempt will see pages from a different model fingerprint.
    let new_spec = fixture_spec(&dir, "replacement.safetensors", &config);
    let replacement = load_catalog_model_blocking(
        CatalogAwareModelSpec {
            stored: new_spec,
            catalog_lane: None,
            worker_load_context: WorkerLoadContext::new(0),
        },
        state.model_cache.clone(),
        state.runtime.microllm_max_tokens,
        None,
    )
    .unwrap();
    assert_ne!(replacement.fingerprint, model.fingerprint);
    set_model_slot_ready(&state.runtime, MODEL, Arc::new(replacement), 0.0);
    let reply = response_json(
        embed_batch(
            state.clone(),
            batch_params(&ITEMS, Some("permanent-sample")),
        )
        .await,
    );
    let permanent_id = job_id(&reply).to_owned();
    assert_eq!(reply["result"]["state"], JOB_STATE_QUEUED);

    let texts = ITEMS.map(|(_, text)| text);
    let tokenized = model.tokenizer.tokenize_batch(texts.to_vec()).unwrap();
    let vectors = execute_embedding_quanta(
        &state.runtime,
        &model,
        tokenized.batch.clone(),
        tokenized
            .real_token_counts
            .iter()
            .map(|&n| u64::from(n))
            .sum(),
        request_bytes_for_texts(texts),
        embed_job::execution_deadline(&record),
        Some(&id),
    )
    .await
    .unwrap();
    let ids = ITEMS.map(|(id, _)| id.to_string()).to_vec();
    let (summary, pages) =
        embed_result_pages(&state, &model, ids, vectors, tokenized, &id, 0).unwrap();
    assert_eq!(pages.len(), 3);
    for page in pages {
        state
            .store
            .commit_job_page(&id, page.page_no, &page.bytes, &page.item_ids, now_ms())
            .unwrap();
        if page.page_no == 0 {
            let reply = poll(&state, &id, 0).await;
            assert_eq!(reply["result"]["state"], JOB_STATE_RUNNING);
            assert_eq!(reply["result"]["pages_available"], 1);
            assert_eq!(reply["result"]["page"], 0);
            record_poll(samples, "running-page-0", &id, PAGED_JOB, 0, reply);
        }
    }
    assert!(state.store.finish_job(&id, &summary, now_ms()).unwrap());
    drop(writer);

    for (page, name) in [(0, "done-page-0"), (1, "done-page-1"), (2, "done-page-2")] {
        let reply = poll(&state, &id, page).await;
        assert_eq!(reply["result"]["state"], JOB_STATE_DONE);
        assert_eq!(reply["result"]["page_count"], 3);
        assert_eq!(reply["result"]["page"], page);
        record_poll(samples, name, &id, PAGED_JOB, page, reply);
    }

    let reply = poll(&state, &id, 3).await;
    assert_eq!(reply["code"], "invalid_request");
    record_poll(samples, "page-out-of-range", &id, PAGED_JOB, 3, reply);

    let mut params = json!({
        "job_id": id,
        "cursor": null,
        "model": "not-the-model",
        "request_key": "not-the-request-key",
        "required_fingerprint": "not-the-fingerprint",
        "required_epoch": 999,
        "allow_equivalent": true,
    });
    let reply = response_json(embed_result(state.clone(), params.clone()).await);
    assert_eq!(reply.body, poll(&state, &id, 0).await.body);
    params["job_id"] = json!(PAGED_JOB);
    samples.record(
        "ignored-params",
        "embed.result",
        params,
        reply.with_job_id(&id, PAGED_JOB),
    );

    let reply = poll(&state, UNKNOWN_JOB, 0).await;
    assert_eq!(reply["code"], "invalid_request");
    record_poll(samples, "unknown-job", UNKNOWN_JOB, UNKNOWN_JOB, 0, reply);

    // Committed pages take precedence even on failed jobs. Ask for the first
    // unavailable page to see the error on the second writer's job status.
    let reply = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let reply = poll(&state, &permanent_id, 3).await;
            match reply["result"]["state"].as_str() {
                Some(JOB_STATE_QUEUED | JOB_STATE_RUNNING) => {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                _ => break reply,
            }
        }
    })
    .await
    .expect("retained-page conflict must finish the second job");
    assert_eq!(reply["result"]["state"], JOB_STATE_FAILED_PERMANENT);
    assert_eq!(reply["result"]["error"]["code"], "idempotency_conflict");
    record_poll(
        samples,
        "failed-permanent",
        &permanent_id,
        PERMANENT_JOB,
        3,
        reply,
    );
    close_fixture(dir, state).await;
}

async fn capture_expiry(samples: &mut Samples) {
    let (dir, state, _) = fixture(1);
    let digest = batch_digest();
    let writer = state.runtime.embed_digest_writers.acquire(&digest).await;
    let reply = response_json(
        embed_batch(state.clone(), batch_params(&ITEMS, Some("deadline-sample"))).await,
    );
    let id = job_id(&reply);
    let record = state.store.get_job(id).unwrap().unwrap();
    assert_eq!(record.state, JOB_STATE_QUEUED);
    let expired_at = record.execution_expires_ms.unwrap();

    // Advance the store clock explicitly rather than racing the executor or
    // sleeping until two independent TTLs have elapsed on the wall clock.
    assert_eq!(state.store.purge_expired_jobs(expired_at).unwrap(), 0);
    let reply = poll(&state, id, 0).await;
    assert_eq!(reply["result"]["state"], JOB_STATE_FAILED_TRANSIENT);
    assert_eq!(reply["result"]["error"]["code"], "deadline_exceeded");
    record_poll(
        samples,
        "failed-transient-deadline",
        id,
        DEADLINE_JOB,
        0,
        reply,
    );

    // Let the blocked worker observe the terminal record before it is purged.
    drop(writer);
    wait_for_detached_jobs(&state).await;
    assert_eq!(state.store.purge_expired_jobs(expired_at + 1).unwrap(), 1);
    let reply = poll(&state, id, 0).await;
    assert_eq!(reply["code"], "invalid_request");
    record_poll(samples, "expired-job", id, DEADLINE_JOB, 0, reply);
    close_fixture(dir, state).await;
}

async fn wait_for_detached_jobs(state: &Arc<ModuleState>) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while Arc::strong_count(state) > 1 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("detached embedding tasks must finish");
}

async fn close_fixture(dir: PathBuf, state: Arc<ModuleState>) {
    wait_for_detached_jobs(&state).await;
    drop(state);
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn embed_result_samples_v1_are_current() {
    let mut samples = Samples::default();
    capture_paged_job(&mut samples).await;
    capture_expiry(&mut samples).await;
    samples.verify();
}

async fn finished(state: &Arc<ModuleState>, id: &str) -> Value {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let record = state.store.get_job(id).unwrap().unwrap();
            if !matches!(record.state.as_str(), JOB_STATE_QUEUED | JOB_STATE_RUNNING) {
                break serde_json::to_value(record).unwrap();
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the job must end")
}

/// A second job for the same content skips every item the first one finished,
/// but its own caller still gets all vectors.
#[tokio::test]
async fn a_job_that_skips_finished_items_still_returns_their_vectors() {
    let (dir, state, _) = fixture(60_000);
    let mut answers = Vec::new();
    for key in ["first-key", "second-key"] {
        let reply =
            response_json(embed_batch(state.clone(), batch_params(&ITEMS, Some(key))).await);
        let id = job_id(&reply).to_owned();
        assert_eq!(finished(&state, &id).await["state"], JOB_STATE_DONE);
        let mut vectors = Vec::new();
        for page in 0..3 {
            let reply = poll(&state, &id, page).await;
            assert_eq!(reply["result"]["page_count"], 3);
            vectors.extend(reply["result"]["vectors"].as_array().unwrap().clone());
        }
        answers.push((id, vectors));
    }
    assert_ne!(answers[0].0, answers[1].0);
    let ids = answers[1].1.iter().map(|v| v["id"].as_str().unwrap());
    assert_eq!(ids.collect::<Vec<_>>(), ["a", "b", "c"]);
    assert_eq!(answers[0].1, answers[1].1);
    close_fixture(dir, state).await;
}

/// A full disk refuses the start of a job and then its failure too. The job
/// must still end, or its request key would attach to it for a whole day.
#[tokio::test]
async fn a_failure_the_store_refuses_is_written_later() {
    let (dir, state, _) = fixture(60_000);
    let sql = |sql: &str| {
        let store = state.store.sqlite();
        store.with_conn(|c| c.execute_batch(sql)).unwrap();
    };
    sql("CREATE TRIGGER disk_full BEFORE UPDATE ON jobs \
         BEGIN SELECT RAISE(ABORT,'database or disk is full'); END;");
    let reply =
        response_json(embed_batch(state.clone(), batch_params(&ITEMS, Some("full-disk"))).await);
    let id = job_id(&reply).to_owned();
    wait_for_detached_jobs(&state).await;
    embed_job::retry_unwritten_failures(&state);
    let record = state.store.get_job(&id).unwrap().unwrap();
    assert_eq!(record.state, JOB_STATE_QUEUED);

    sql("DROP TRIGGER disk_full;");
    embed_job::retry_unwritten_failures(&state);
    let record = finished(&state, &id).await;
    assert_eq!(record["state"], JOB_STATE_FAILED_TRANSIENT);
    assert!(record["error_json"]["code"].is_string());
    close_fixture(dir, state).await;
}

#[derive(Default)]
struct Samples(BTreeMap<&'static str, Vec<u8>>);

impl Samples {
    fn record(&mut self, name: &'static str, method: &str, params: Value, response: Reply) {
        let name_json = serde_json::to_string(name).unwrap();
        let request = json!({ "method": method, "params": params });
        let bytes = format!(
            "{{\n  \"name\": {name_json},\n  \"request\": {request},\n  \"response\": {response}\n}}\n"
        )
        .into_bytes();
        assert!(
            self.0.insert(name, bytes).is_none(),
            "duplicate sample {name}"
        );
    }

    fn verify(self) {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/samples/embed-result-v1");
        let regenerate = std::env::var(REGENERATE).as_deref() == Ok("1");
        if regenerate {
            std::fs::create_dir_all(&dir).unwrap();
        }
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|ext| ext == "json") {
                assert!(
                    path.file_stem()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| self.0.contains_key(name)),
                    "unexpected sample {}; remove it before regenerating",
                    path.display()
                );
            }
        }
        let mut sums = String::new();
        for (name, bytes) in self.0 {
            let file = format!("{name}.json");
            sums.push_str(&format!("{}  {file}\n", sha256_hex(&bytes)));
            check_sample_file(dir.join(file), &bytes, regenerate);
        }
        check_sample_file(dir.join("SHA256SUMS"), sums.as_bytes(), regenerate);
    }
}

fn check_sample_file(path: PathBuf, bytes: &[u8], regenerate: bool) {
    if regenerate {
        std::fs::write(path, bytes).unwrap();
    } else {
        let current = std::fs::read(&path).ok();
        assert!(
            current.as_deref() == Some(bytes),
            "{} is missing or stale; rerun with {REGENERATE}=1",
            path.display()
        );
    }
}
