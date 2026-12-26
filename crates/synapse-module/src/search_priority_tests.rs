//! What a search can rely on while bulk work queues for the same lane or for
//! the engine-wide execution permits.

use super::*;
use std::{any::Any, future::Future, pin::Pin, task::Poll};
use tests::{response_result, test_machine_profile, test_module_state, test_storage_descriptor};

type Held = Box<dyn Any>;
type Waiter<'a> = Pin<Box<dyn Future<Output = Result<Held, WireOperationError>> + 'a>>;

#[derive(Clone, Copy, Debug)]
enum Place {
    Lane,
    Permits,
}

async fn poll_once<F: Future + ?Sized>(mut future: Pin<&mut F>) -> Option<F::Output> {
    std::future::poll_fn(|context| {
        Poll::Ready(match future.as_mut().poll(context) {
            Poll::Ready(output) => Some(output),
            Poll::Pending => None,
        })
    })
    .await
}

/// Callers of one lock. Nothing runs by itself: a caller queues when it joins,
/// and the lock changes hands only in `finish_oldest`.
struct Callers<'a> {
    runtime: &'a RuntimeState,
    place: Place,
    waiting: Vec<(String, Waiter<'a>)>,
    running: VecDeque<Held>,
    started: Vec<String>,
    failed: Vec<(String, String)>,
}

impl<'a> Callers<'a> {
    /// Bulk calls hold everything there is to hold; the callers named in
    /// `names` queue behind them in that order.
    async fn behind_running_bulk(
        runtime: &'a RuntimeState,
        place: Place,
        names: &[&str],
    ) -> Callers<'a> {
        let mut callers = Callers {
            runtime,
            place,
            waiting: Vec::new(),
            running: VecDeque::new(),
            started: Vec::new(),
            failed: Vec::new(),
        };
        let capacity = match place {
            Place::Lane => 1,
            Place::Permits => runtime.execution.available_permits(),
        };
        for _ in 0..capacity {
            callers.join("running bulk", None).await;
        }
        assert_eq!(callers.running.len(), capacity);
        callers.started.clear();
        for name in names {
            callers.join(name, None).await;
        }
        assert!(callers.started.is_empty());
        callers
    }

    async fn join(&mut self, name: &str, deadline: Option<tokio::time::Instant>) {
        let (runtime, place) = (self.runtime, self.place);
        let class = if name.contains("bulk") {
            QueueClass::Bulk
        } else {
            QueueClass::Interactive
        };
        let acquire = async move {
            Ok(match place {
                Place::Lane => {
                    Box::new(acquire_lane_execution(runtime, "lane", class, deadline).await?)
                        as Held
                }
                Place::Permits => {
                    Box::new(acquire_execution_permit(runtime, class, deadline).await?)
                }
            })
        };
        self.waiting.push((name.to_string(), Box::pin(acquire)));
        self.settle().await;
    }

    /// Polls every caller until none of them gets any further.
    async fn settle(&mut self) {
        let mut progress = true;
        while progress {
            progress = false;
            for (name, mut waiter) in std::mem::take(&mut self.waiting) {
                match poll_once(waiter.as_mut()).await {
                    Some(Ok(held)) => {
                        self.running.push_back(held);
                        self.started.push(name);
                        progress = true;
                    }
                    Some(Err(error)) => {
                        self.failed.push((name, error.code));
                        progress = true;
                    }
                    None => self.waiting.push((name, waiter)),
                }
            }
            // A task that polls many locks without yielding is told "pending"
            // by Tokio at some point, whatever the lock's state.
            tokio::task::yield_now().await;
        }
    }

    async fn finish_oldest(&mut self) {
        drop(self.running.pop_front().expect("a running call"));
        self.settle().await;
    }
}

fn runtime() -> RuntimeState {
    RuntimeState::from_catalog(ModuleConfig::default(), Vec::new()).unwrap()
}

#[tokio::test(start_paused = true)]
async fn a_search_starts_after_at_most_two_bulk_calls() {
    for place in [Place::Lane, Place::Permits] {
        let runtime = runtime();
        let mut callers = Callers::behind_running_bulk(
            &runtime,
            place,
            &["bulk 1", "bulk 2", "bulk 3", "bulk 4", "search"],
        )
        .await;
        callers.finish_oldest().await;
        callers.finish_oldest().await;
        assert_eq!(callers.started, ["bulk 1", "search"], "{place:?}");
    }
}

/// With a search always waiting, searches and bulk calls take turns: neither
/// waits for all of the other.
#[tokio::test(start_paused = true)]
async fn bulk_calls_get_their_turn_under_a_steady_stream_of_searches() {
    for place in [Place::Lane, Place::Permits] {
        let runtime = runtime();
        let mut callers = Callers::behind_running_bulk(
            &runtime,
            place,
            &["bulk 1", "bulk 2", "bulk 3", "search"],
        )
        .await;
        for _ in 0..6 {
            callers.finish_oldest().await;
            if callers.waiting.iter().all(|(name, _)| name != "search") {
                callers.join("search", None).await;
            }
        }
        assert_eq!(
            callers.started,
            ["bulk 1", "search", "bulk 2", "search", "bulk 3", "search"],
            "{place:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn bulk_waiters_that_go_away_block_nobody() {
    for place in [Place::Lane, Place::Permits] {
        let runtime = runtime();
        let mut callers =
            Callers::behind_running_bulk(&runtime, place, &["bulk at the lock"]).await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        callers.join("expiring bulk", Some(deadline)).await;
        callers.join("cancelled bulk", None).await;
        callers.join("patient bulk", None).await;
        callers.join("search", None).await;

        // One is cancelled in the turnstile's queue and one while it holds the
        // turnstile. That passes the turnstile to the third, which then expires.
        for gone in ["cancelled bulk", "bulk at the lock"] {
            callers.waiting.retain(|(name, _)| name != gone);
        }
        callers.settle().await;
        assert!(callers.failed.is_empty(), "{place:?}");
        tokio::time::advance(Duration::from_secs(1)).await;
        callers.settle().await;
        assert_eq!(
            callers.failed,
            [("expiring bulk".into(), "deadline_exceeded".into())],
            "{place:?}"
        );

        callers.finish_oldest().await;
        callers.finish_oldest().await;
        assert_eq!(callers.started, ["search", "patient bulk"], "{place:?}");
        let waiters = runtime.execution_stats.lock().unwrap().waiters;
        assert_eq!(waiters, 0, "{place:?}");
    }
}

/// A state with the models `<name>-embed` and `<name>-rerank` on the test engine.
/// They know the word "hello", and "faulty", whose result is not a number.
fn deterministic_state(name: &str) -> (PathBuf, Arc<ModuleState>) {
    let (dir, descriptor) = test_storage_descriptor(name);
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile(name);
    store.observe_profile(&profile, 10, 1).unwrap();
    let mut state = test_module_state(store, profile);
    let config = ModuleConfig::default();
    std::fs::write(
        dir.join("tokenizer.json"),
        br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1,"faulty":40000},"unk_token":"[UNK]"}}"#,
    )
    .unwrap();
    let specs = ["embed", "rerank"]
        .into_iter()
        .enumerate()
        .map(|(index, task)| {
            let path = dir.join(format!("{task}.safetensors"));
            std::fs::write(&path, task).unwrap();
            let preload = serde_json::from_value(json!({
                "model_id": format!("{name}-{task}"),
                "engine": test_deterministic::NAME,
                "task": task,
                "profile": test_deterministic::PROFILE,
                "model_path": path,
                "tokenizer_path": dir.join("tokenizer.json"),
                "max_tokens": 16,
            }))
            .unwrap();
            build_preload_catalog_model(index, preload, &config.inline, &config.jobs).unwrap()
        })
        .collect();
    let inner = Arc::get_mut(&mut state).unwrap();
    inner.model_cache = Arc::new(ModelCache::new(dir.join("cache")));
    inner.runtime = Arc::new(RuntimeState::from_catalog(config, specs).unwrap());
    (dir, state)
}

#[tokio::test]
async fn a_result_that_is_not_a_number_is_an_error_and_not_a_vector_or_score() {
    let (dir, state) = deterministic_state("not-a-number");
    let query = json!({"model": "not-a-number-embed", "text": "faulty"});
    let reply = response_result(embed_query(state.clone(), query).await, "embed.query");
    assert_eq!(reply["error"]["code"], "engine_crashed", "{reply}");
    let batch = json!({"model": "not-a-number-embed", "texts": ["hello", "faulty"]});
    let reply = response_result(embed_batch(state.clone(), batch).await, "embed.batch");
    assert_eq!(reply["error"]["code"], "engine_crashed", "{reply}");
    let rerank = json!({"model": "not-a-number-rerank", "query": "hello", "candidates": ["hello", "faulty"]});
    let reply = response_result(rerank_score(state.clone(), rerank).await, "rerank.score");
    assert_eq!(reply["error"]["code"], "engine_crashed", "{reply}");
    drop(state);
    let _ = std::fs::remove_dir_all(dir);
}

/// Which requests count as a search. The execution turnstile is held for the
/// whole test, so a bulk request runs into its deadline and a search passes.
#[tokio::test(start_paused = true)]
async fn queries_and_short_reranks_pass_the_turnstile_and_batches_queue_at_it() {
    let (dir, state) = deterministic_state("search-priority");
    let turnstile = state.runtime.execution_turnstile.clone();
    let mut held = Box::pin(turnstile.wait(QueueClass::Bulk, std::future::pending::<()>()));
    assert!(poll_once(held.as_mut()).await.is_none());

    let query = json!({"model": "search-priority-embed", "text": "hello"});
    let reply = response_result(embed_query(state.clone(), query).await, "embed.query");
    assert!(reply["vectors"].is_array(), "{reply}");
    let batch = json!({"model": "search-priority-embed", "texts": ["hello"]});
    let reply = response_result(embed_batch(state.clone(), batch).await, "embed.batch");
    assert_eq!(reply["error"]["code"], "deadline_exceeded", "{reply}");
    for (candidates, search) in [(20, true), (21, false)] {
        let params = json!({
            "model": "search-priority-rerank",
            "query": "hello",
            "candidates": vec!["hello"; candidates],
        });
        let reply = response_result(rerank_score(state.clone(), params).await, "rerank.score");
        if search {
            assert_eq!(reply["scores"].as_array().unwrap().len(), candidates);
        } else {
            assert_eq!(reply["error"]["code"], "deadline_exceeded", "{reply}");
        }
    }
    drop(held);
    drop(state);
    let _ = std::fs::remove_dir_all(dir);
}

/// Two generations on one startup model occupy one of the two permits, so
/// another model still gets the other one.
#[tokio::test]
async fn a_second_generation_on_a_model_waits_without_an_execution_permit() {
    use worker_host::{WorkerEngine, WorkerHostConfig};

    let (dir, mut state) = deterministic_state("generation-turn");
    let model_path = dir.join("writer.gguf");
    std::fs::write(&model_path, "weights").unwrap();
    let preload = serde_json::from_value(json!({
        "model_id": "writer", "engine": LLAMA_ENGINE, "task": "generate",
        "model_path": model_path, "tokenizer_path": dir.join("tokenizer.json"),
    }))
    .unwrap();
    let config = ModuleConfig::default();
    let spec = build_preload_catalog_model(0, preload, &config.inline, &config.jobs).unwrap();
    let worker = WorkerEngine::new(WorkerHostConfig::new(
        dir.join("no-such-worker"),
        dir.join("worker"),
    ))
    .unwrap();
    let loaded_model = worker.insert_loaded_model_for_test("writer".into(), 1, 8192, None);
    let worker = Arc::new(Mutex::new(worker));
    let backend = EmbedBackend::Worker(Arc::clone(&worker));
    let model = Arc::new(EmbeddingModel {
        model_id: spec.model_id.clone(),
        task: ModelTask::Generate,
        view: EngineView::of_loaded(&backend, &loaded_model),
        loaded_model,
        backend,
        tokenizer: shared_tokenizer(
            &dir.join("tokenizer.json"),
            TokenizerConfig { max_tokens: 8192 },
        )
        .unwrap(),
        fingerprint: spec.fingerprint.clone(),
        engine_identity: spec.engine_identity.clone(),
        owned_tokenizer_policy: None,
    });
    let inner = Arc::get_mut(&mut state).unwrap();
    inner.runtime = Arc::new(RuntimeState::from_catalog(config, vec![spec]).unwrap());
    {
        let mut catalog = inner.runtime.catalog.lock().unwrap();
        let slot = catalog.get_mut("writer").unwrap();
        slot.loaded = Some(model);
        slot.state = ModelRuntimeState::Ready;
    }

    // The worker is busy until the test drops `finish`.
    let (finish, finished) = std::sync::mpsc::channel::<()>();
    let (busy, is_busy) = tokio::sync::oneshot::channel();
    let work = std::thread::spawn(move || {
        let _worker = worker.lock().unwrap();
        busy.send(()).unwrap();
        let _ = finished.recv();
    });
    is_busy.await.unwrap();
    let generation = |deadline_ms: u64| {
        microllm_oneshot(
            state.clone(),
            json!({"model": "writer", "prompt": "hello", "max_tokens": 1, "deadline_ms": deadline_ms}),
        )
    };
    assert_eq!(state.runtime.execution.available_permits(), 2);
    let first = tokio::spawn(generation(30_000));
    while state.runtime.execution.available_permits() == 2 {
        assert!(
            !first.is_finished(),
            "the first generation must reach the worker"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let second = response_result(generation(300).await, "microllm.oneshot");
    assert_eq!(second["error"]["code"], "deadline_exceeded", "{second}");
    assert_eq!(state.runtime.execution.available_permits(), 1);

    drop(finish);
    work.join().unwrap();
    first.await.unwrap();
    drop(state);
    let _ = std::fs::remove_dir_all(dir);
}
