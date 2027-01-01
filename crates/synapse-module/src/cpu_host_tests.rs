use super::*;
use crate::{catalog_lane_tests::install_record, catalog_runtime_tests::isolated_catalog_state};

const MODEL: &str = "bekko-embedding-a25m";
const LANE: &str = "bekko-embedding-a25m-cpu";

async fn call(state: &Arc<ModuleState>, method: &str, params: Value) -> Value {
    let response = dispatch_request(
        state.clone(),
        MethodEnvelope {
            method: method.into(),
            params,
        },
    )
    .await;
    let HandlerOutcome::Response(bytes) = response else {
        panic!("no response for {method}")
    };
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn cpu_query_completes_while_a_bulk_text_is_still_in_its_first_layer() {
    let (root, mut state) = isolated_catalog_state("cpu-query-bypasses-bulk", false);
    Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime)
        .unwrap()
        .execution = Arc::new(Semaphore::new(1));
    let entered = Arc::new(tokio::sync::Notify::new());
    let bulk_entered = entered.clone();
    let (release, wait) = mpsc::channel::<()>();
    let wait = Mutex::new(wait);
    let engine = host(move |ids, _| {
        if ids.len() > 1 {
            bulk_entered.notify_one();
            wait.lock().unwrap().recv_timeout(Duration::from_secs(5))?;
        }
        Ok(Some(vec![1.0]))
    })
    .unwrap();
    let model = test_model(engine);
    let bulk = {
        let state = state.clone();
        let model = model.clone();
        tokio::spawn(async move {
            execute_embedding(
                &state.runtime,
                &model,
                TokenBatch {
                    items: vec![vec![0; 8192]],
                },
                QueueClass::Bulk,
                None,
                None,
            )
            .await
        })
    };
    tokio::time::timeout(Duration::from_secs(3), entered.notified())
        .await
        .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    let query = execute_embedding(
        &state.runtime,
        &model,
        TokenBatch {
            items: vec![vec![0]],
        },
        QueueClass::Interactive,
        Some(deadline),
        None,
    )
    .await;
    let bulk_was_running = !bulk.is_finished();
    release.send(()).unwrap();
    assert_eq!(query.unwrap(), vec![vec![1.0]]);
    assert!(bulk_was_running);
    assert!(bulk.await.unwrap().is_ok());
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

fn host(
    calculate: impl Fn(&[u32], &mut dyn FnMut() -> bool) -> anyhow::Result<Option<Vec<f32>>>
        + Send
        + Sync
        + 'static,
) -> Result<CpuHost, WireOperationError> {
    let calculate: Arc<Calculate> = Arc::new(calculate);
    CpuHost::start(1, move || Ok(calculate.clone()))
}

fn test_model(engine: CpuHost) -> Arc<EmbeddingModel> {
    let tokenizer = SanitizedTokenizer::from_bytes(Path::new("test-tokenizer"),
        br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
        TokenizerConfig { max_tokens: 8192 }).unwrap();
    let backend = EmbedBackend::Cpu(Arc::new(engine));
    let loaded_model = LoadedModel {
        model_id: LANE.into(),
    };
    let view = EngineView::of_loaded(&backend, &loaded_model);
    Arc::new(EmbeddingModel {
        model_id: LANE.into(),
        task: ModelTask::Embed,
        loaded_model,
        backend,
        tokenizer: Arc::new(tokenizer),
        fingerprint: Fingerprint(String::new()),
        engine_identity: identity(),
        owned_tokenizer_policy: None,
        view,
    })
}

#[tokio::test]
async fn idle_weights_leave_memory_after_ten_minutes_and_come_back_with_a_question() {
    let (root, state) = isolated_catalog_state("cpu-idle-weights", false);
    let entry = state.runtime.release_catalog.entry(MODEL).unwrap();
    let spec = catalog_lane_spec(&state, entry, entry.backend("cpu").unwrap(), false).unwrap();
    let loads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = loads.clone();
    let engine = CpuHost::start(1, move || {
        counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Arc::new(|_: &[u32], _: &mut dyn FnMut() -> bool| {
            Ok(Some(vec![1.0]))
        }))
    })
    .unwrap();
    let model = test_model(engine);
    state.runtime.catalog.lock().unwrap().insert(
        LANE.into(),
        ModelSlot {
            spec,
            state: ModelRuntimeState::Ready,
            loaded: Some(model.clone()),
            notify: Arc::new(Notify::new()),
            last_cold_load_ms: None,
        },
    );
    let EmbedBackend::Cpu(engine) = &model.backend else {
        unreachable!()
    };
    let ask = || async {
        let batch = TokenBatch {
            items: vec![vec![1]],
        };
        let vectors = engine.embed(batch, QueueClass::Interactive, None, ()).await;
        assert_eq!(vectors.unwrap(), [[1.0]]);
        loads.load(std::sync::atomic::Ordering::SeqCst)
    };
    assert_eq!(ask().await, 1);
    let last = *engine.last_used.lock().unwrap();
    release_idle(&state.runtime, last + IDLE_LIMIT - Duration::from_secs(1));
    assert_eq!(ask().await, 1);
    let last = *engine.last_used.lock().unwrap();
    release_idle(&state.runtime, last + IDLE_LIMIT);
    assert!(engine.weights.held.lock().unwrap().is_none());
    assert_eq!(ask().await, 2);
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn dropping_a_processor_request_stops_it_at_the_next_layer() {
    let entered = Arc::new(tokio::sync::Notify::new());
    let reached = entered.clone();
    let (proceed, waiting) = mpsc::channel::<()>();
    let waiting = Mutex::new(waiting);
    let (observed, observed_result) = oneshot::channel();
    let observed = Mutex::new(Some(observed));
    let engine = Arc::new(
        host(move |_, go_on| {
            reached.notify_one();
            waiting
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))?;
            let continue_calculation = go_on();
            observed
                .lock()
                .unwrap()
                .take()
                .unwrap()
                .send(continue_calculation)
                .unwrap();
            Ok(continue_calculation.then(|| vec![1.0]))
        })
        .unwrap(),
    );
    let active = engine.clone();
    let pending = tokio::spawn(async move {
        active
            .embed(
                TokenBatch {
                    items: vec![vec![0]],
                },
                QueueClass::Bulk,
                None,
                (),
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(3), entered.notified())
        .await
        .unwrap();
    pending.abort();
    // Let the test future own a reference to the host until the engine thread
    // has observed the cancellation, just as a resident lane would.
    assert!(pending.await.unwrap_err().is_cancelled());
    proceed.send(()).unwrap();
    assert!(!observed_result.await.unwrap());
}

#[tokio::test]
async fn cpu_deadline_expires_at_the_next_layer() {
    let (release, wait) = mpsc::channel::<()>();
    let wait = Mutex::new(wait);
    let (observed, next_layer) = oneshot::channel();
    let observed = Mutex::new(Some(observed));
    let engine = host(move |_, go_on| {
        // A single layer is allowed to finish; only the next layer is skipped.
        wait.lock().unwrap().recv_timeout(Duration::from_secs(5))?;
        let keep_going = go_on();
        observed
            .lock()
            .unwrap()
            .take()
            .unwrap()
            .send(keep_going)
            .unwrap();
        Ok(keep_going.then(|| vec![1.0]))
    })
    .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    let response = engine
        .embed(
            TokenBatch {
                items: vec![vec![0]],
            },
            QueueClass::Interactive,
            Some(deadline),
            (),
        )
        .await;
    assert_eq!(response.unwrap_err().code, "deadline_exceeded");
    release.send(()).unwrap();
    assert!(!tokio::time::timeout(Duration::from_secs(3), next_layer)
        .await
        .unwrap()
        .unwrap());
}

#[tokio::test]
async fn work_that_can_wait_rests_only_on_battery_and_on_the_processor() {
    let (root, mut state) = isolated_catalog_state("cpu-on-battery", false);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.battery.in_use = || Some(true);
    runtime.backends.add_runnable("metal");
    let entry = state.runtime.release_catalog.entry(MODEL).unwrap();
    install_record(&state, entry, "cpu");
    install_record(&state, entry, "metal");
    let ask = |lane: &str, can_wait: bool| {
        let params = json!({"model": lane, "texts": ["an old chat"], "can_wait": can_wait});
        let state = state.clone();
        async move { call(&state, "embed.batch", params).await["result"]["error"].clone() }
    };
    let refused = ask(LANE, true).await;
    assert_eq!(refused["code"], "on_battery");
    assert_eq!(refused["class"], "transient");
    assert_eq!(refused["retry_after_ms"], 900_000);
    assert_eq!(refused["safe_to_retry_same_request"], true);
    // The model's files are missing here, so what isn't refused fails later.
    for (lane, can_wait) in [(LANE, false), ("bekko-embedding-a25m-metal", true)] {
        let code = ask(lane, can_wait).await["code"].clone();
        assert!(code.is_string() && code != "on_battery", "{lane}: {code}");
    }
    state.runtime.battery.set_pause(false);
    assert_ne!(ask(LANE, true).await["code"], "on_battery");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn cpu_default_is_installed_fallback() {
    let (_root, state) = isolated_catalog_state("cpu-default", false);
    let entry = state.runtime.release_catalog.entry(MODEL).unwrap();
    let choose = || catalog_default::chosen_lane(&state, None, ModelTask::Embed, None, None);
    assert_eq!(choose().unwrap_err().code, "model_not_installed");
    let catalog = call(
        &state,
        "models.catalog",
        json!({"task":"embed","runnable_here":true}),
    )
    .await;
    let rows = catalog["result"]["models"].as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["id"], MODEL);
    assert_eq!(rows[0]["default_for_task"], true);
    assert_eq!(rows[0]["download_bytes"], 171_363_826);
    assert_eq!(rows[0]["backends"].as_array().unwrap().len(), 4);
    assert_eq!(rows[0]["languages"].as_array().unwrap().len(), 50);

    install_record(&state, entry, "cpu");
    assert_eq!(choose().unwrap().as_deref(), Some(LANE));
    let list = call(&state, "models.list", json!({})).await;
    let row = &list["result"]["models"][0];
    assert_eq!(row["device_class"], "cpu");
    assert_eq!(row["task"], "embed");
    assert_eq!(row["default_for_task"], "embed");

    state.runtime.backends.add_runnable("metal");
    install_record(&state, entry, "metal");
    assert_eq!(choose().unwrap().as_deref(), Some(LANE));
    let other = state
        .runtime
        .release_catalog
        .entry("qwen3-embedding-0.6b")
        .unwrap();
    install_record(&state, other, "metal");
    assert_eq!(
        choose().unwrap().as_deref(),
        Some("qwen3-embedding-0.6b-metal")
    );
    let installed = call(&state, "models.list", json!({})).await;
    let rows = installed["result"]["models"].as_array().unwrap();
    let cpu = rows.iter().find(|row| row["model_id"] == LANE).unwrap();
    assert!(cpu.get("default_for_task").is_none());
    let card = rows
        .iter()
        .find(|row| row["model_id"] == "bekko-embedding-a25m-metal")
        .unwrap();
    assert!(card.get("default_for_task").is_none());
}

#[test]
fn cpu_download_pins_an_independent_backend_and_numeric_identity() {
    let (_root, state) = isolated_catalog_state("cpu-download-selection", false);
    let entry = state.runtime.release_catalog.entry(MODEL).unwrap();
    let backend = entry.backend("cpu").unwrap();
    let spec = catalog_lane_spec(&state, entry, backend, false).unwrap();
    assert_eq!(spec.fingerprint.0, backend.fingerprint);
    assert_eq!(
        spec.engine_identity.version,
        synapse_engine_cpu::ENGINE_VERSION
    );
    let selected = |backend| catalog_downloads::download_backends(&state, entry, backend);
    assert_eq!(selected(None).unwrap(), ["cpu"]);
    let cpu = admit_catalog_download(&state, MODEL, None).unwrap();
    let cpu_file = entry.backend_files("cpu")["model"];
    assert!(cpu_file
        .upstream
        .as_ref()
        .unwrap()
        .hf_repo
        .ends_with("-GGUF"));
    let mut other_source = entry.clone();
    other_source
        .files
        .iter_mut()
        .find(|f| f.path == cpu_file.path)
        .unwrap()
        .upstream
        .as_mut()
        .unwrap()
        .hf_repo
        .push_str("-other");
    assert_ne!(other_source.manifest_digest(), entry.manifest_digest());
    assert_eq!(
        cpu.record().params_json.as_ref().unwrap()["download_bytes"],
        171_363_826
    );
    state.runtime.backends.add_runnable("metal");
    assert_eq!(selected(None).unwrap(), ["metal"]);
    assert_eq!(selected(Some("cpu")).unwrap(), ["cpu"]);
    assert_eq!(selected(Some("ane")).unwrap_err().code, "invalid_request");
    let metal = admit_catalog_download(&state, MODEL, None).unwrap();
    assert_ne!(metal.record().job_id, cpu.record().job_id);
    let same_cpu =
        catalog_downloads::admit_catalog_download_for(&state, MODEL, Some("cpu"), None).unwrap();
    assert_eq!(cpu.record().job_id, same_cpu.record().job_id);
    assert_eq!(
        metal.record().params_json.as_ref().unwrap()["download_bytes"],
        527_308_946
    );
}

#[cfg(target_os = "linux")]
async fn cpu_wire_replies(state: &Arc<ModuleState>) -> [(Value, Value); 2] {
    let mut list = call(state, "models.list", json!({})).await;
    list["result"]["module_generation"] = json!(1);
    let query = json!({"task":"embed","runnable_here":true});
    let mut catalog = call(state, "models.catalog", query.clone()).await;
    catalog["result"]
        .as_object_mut()
        .unwrap()
        .remove("free_bytes");
    [
        (json!({"method":"models.catalog","params":query}), catalog),
        (json!({"method":"models.list","params":{}}), list),
    ]
}

#[cfg(target_os = "linux")]
fn backend_report() -> Value {
    let mut bytes = Vec::new();
    let args = ["--check-backend".into(), "--json".into()];
    assert_eq!(check_backend(&args, &mut bytes).unwrap(), 0);
    serde_json::from_slice(&bytes).unwrap()
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn cpu_no_graphics_card_wire_samples_are_current() {
    let samples = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/samples/no-graphics-card-v1");
    let sample = |file| -> Value {
        let bytes = fs::read(samples.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        serde_json::from_slice(&bytes).unwrap()
    };
    let (root, state) = isolated_catalog_state("cpu-wire-samples", false);
    install_record(
        &state,
        state.runtime.release_catalog.entry(MODEL).unwrap(),
        "cpu",
    );
    for (name, (request, response)) in ["models-catalog.json", "models-list.json"]
        .into_iter()
        .zip(cpu_wire_replies(&state).await)
    {
        assert_eq!(
            json!({"request": request, "response": response}),
            sample(name),
            "{name}"
        );
    }
    let statuses = backend_check::backend_statuses(
        &BTreeSet::new(),
        &BTreeMap::from([("cuda".into(), "driver_missing".into())]),
        synapse_core::Platform::Linux,
        "linux-x64",
    );
    let mut bytes = Vec::new();
    assert_eq!(
        backend_check::write_backend_report(&statuses, true, &mut bytes).unwrap(),
        0
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap(),
        sample("check-backend.json")
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "downloads the pinned model and measures real inference"]
async fn cpu_real_model_samples_and_throughput() {
    tls::install_default_crypto_provider();
    let (root, mut state) = isolated_catalog_state("cpu-actual-model", false);
    Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime)
        .unwrap()
        .jobs
        .result_page_bytes = 16 * 1024;
    if let Some(assets) = env::var_os("SYNAPSE_CPU_MEASURE_ASSETS") {
        let assets = PathBuf::from(assets);
        let entry = state.runtime.release_catalog.entry(MODEL).unwrap();
        let files = entry.backend_files("cpu");
        for (role, source) in [
            ("model", "real-q8.gguf"),
            ("tokenizer", "real-tokenizer.json"),
        ] {
            let path = state.model_cache.blob_path(&files[role].sha256);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let source = assets.join(source);
            fs::copy(&source, path).unwrap_or_else(|error| panic!("{}: {error}", source.display()));
        }
        // The normal download operation still verifies both cached files and
        // installs them; no fixture bypasses artifact checks or readiness.
    }
    let report = backend_report();
    assert!(report["backends"]
        .as_array()
        .unwrap()
        .iter()
        .all(|row| { row["runnable"] == (row["backend"] == "cpu") }));
    let download = call(&state, "models.download", json!({"catalog_id":MODEL})).await;
    let job_id = download["result"]["job_id"]
        .as_str()
        .unwrap_or_else(|| panic!("{download}"));
    let until = Instant::now() + Duration::from_secs(240);
    loop {
        let job = state.store.get_job(job_id).unwrap().unwrap();
        if !store::is_download_non_terminal(&job.state) {
            assert_eq!(job.state, "committed", "{job:?}");
            break;
        }
        assert!(Instant::now() < until, "model download timed out: {job:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let path = PathBuf::from(
        env::var_os("SYNAPSE_CPU_MEASURE_DIR").expect("set the sample output folder"),
    );
    fs::create_dir_all(&path).unwrap();
    let write = |name, value: &Value| {
        fs::write(
            path.join(name),
            format!("{}\n", serde_json::to_string_pretty(value).unwrap()),
        )
        .unwrap();
    };
    write("check-backend.json", &report);
    let [(catalog_req, catalog), (list_req, list)] = cpu_wire_replies(&state).await;
    write(
        "models-catalog.json",
        &json!({"request":catalog_req,"response":catalog}),
    );
    write(
        "models-list.json",
        &json!({"request":list_req,"response":list}),
    );

    let question =
        json!({"text":"How can I find the notes from my last meeting?","deadline_ms":15000});
    let start = Instant::now();
    let cold = call(&state, "embed.query", question.clone()).await;
    let first_load_time = start.elapsed();
    assert_eq!(
        cold["result"]["vectors"][0]["vector"]
            .as_array()
            .map(Vec::len),
        Some(384),
        "{cold}"
    );
    let start = Instant::now();
    let warm = call(&state, "embed.query", question).await;
    let question_time = start.elapsed();
    assert_eq!(
        warm["result"]["vectors"][0]["vector"]
            .as_array()
            .map(Vec::len),
        Some(384),
        "{warm}"
    );
    let texts =
        vec!["The train arrives early and the city library opens late on Sunday. ".repeat(12); 8];
    let start = Instant::now();
    let batch = call(
        &state,
        "embed.batch",
        json!({"texts":texts,"deadline_ms":15000}),
    )
    .await;
    let elapsed = start.elapsed();
    let counts = batch["result"]["real_token_counts"]
        .as_array()
        .unwrap_or_else(|| panic!("{batch}"));
    let tokens = counts
        .iter()
        .map(|count| count.as_u64().unwrap())
        .sum::<u64>();
    println!("processor through module: first question with load and self-check in {first_load_time:.2?}; a warm question in {question_time:.2?}; {tokens} bulk tokens in {elapsed:.2?} ({:.0} tokens/s on one thread)", tokens as f64 / elapsed.as_secs_f64());

    let total = state.runtime.inline.max_items + 1;
    let items = (0..total)
        .map(|id| json!({"id":id.to_string(),"text":"The library opens on Sunday."}))
        .collect::<Vec<_>>();
    let accepted = call(
        &state,
        "embed.batch",
        json!({"items":items,"request_key":"cpu-paged","deadline_ms":15000}),
    )
    .await;
    let job_id = accepted["result"]["job_id"]
        .as_str()
        .unwrap_or_else(|| panic!("{accepted}"));
    let until = Instant::now() + Duration::from_secs(30);
    let done = loop {
        let payload = call(&state, "embed.result", json!({"job_id":job_id})).await;
        match payload["result"]["state"].as_str() {
            Some("done") => break payload,
            Some("queued" | "running") if Instant::now() < until => {
                tokio::time::sleep(Duration::from_millis(10)).await
            }
            _ => panic!("{payload}"),
        }
    };
    let pages = done["result"]["page_count"].as_u64().unwrap();
    assert!(
        pages > 1,
        "the large processor batch needs more than one result page"
    );
    let mut index = 0;
    for page in 0..pages {
        let result = call(&state, "embed.result", json!({"job_id":job_id,"page":page})).await;
        for row in result["result"]["vectors"].as_array().unwrap() {
            assert_eq!(row["id"], index.to_string());
            assert_eq!(row["vector"].as_array().unwrap().len(), 384);
            index += 1;
        }
    }
    assert_eq!(index, total);
    println!("processor job returned {total} vectors in {pages} pages");
    drop(state);
    fs::remove_dir_all(root).unwrap();
}
