// What a search can rely on at a direct-ANE worker: its turn at the worker
// stream, and the shape it used.

/// Polls `future` once, so that a test decides when each waiter queues.
async fn poll_once<F: Future>(mut future: Pin<&mut F>) -> Option<F::Output> {
    std::future::poll_fn(|context| {
        std::task::Poll::Ready(match future.as_mut().poll(context) {
            std::task::Poll::Ready(output) => Some(output),
            std::task::Poll::Pending => None,
        })
    })
    .await
}

#[tokio::test(start_paused = true)]
async fn a_search_waits_for_at_most_two_inference_exchanges_on_the_worker_stream() {
    let serving = serving_fixture(&SharedLedger::default()).await;
    let (request, raw) = embed_request(&serving, 1);
    let served = Mutex::new(Vec::new());
    let exchange = |name: &'static str, class: QueueClass| {
        let served = &served;
        Box::pin(serving.channel.exchange_inference_checked(
            &request,
            Some(&raw),
            class,
            None,
            Duration::from_secs(1),
            None,
            // The permit is asked for once the stream is held, so this records
            // who got the stream. Refusing it ends the exchange right there.
            async move {
                served.lock().unwrap().push(name);
                Err(AneResidencyError::PermitUnavailable("recorded".into()))
            },
        ))
    };
    let running = serving.channel.stream.lock().await;
    let mut waiting = vec![
        exchange("bulk 1", QueueClass::Bulk),
        exchange("bulk 2", QueueClass::Bulk),
        exchange("bulk 3", QueueClass::Bulk),
        exchange("bulk 4", QueueClass::Bulk),
        exchange("search", QueueClass::Interactive),
    ];
    for exchange in &mut waiting {
        assert!(poll_once(exchange.as_mut()).await.is_none());
    }
    drop(running);
    while !waiting.is_empty() {
        let mut pending = Vec::new();
        for mut exchange in waiting {
            if poll_once(exchange.as_mut()).await.is_none() {
                pending.push(exchange);
            }
        }
        waiting = pending;
    }
    assert_eq!(
        *served.lock().unwrap(),
        ["bulk 1", "search", "bulk 2", "bulk 3", "bulk 4"]
    );
}

#[tokio::test(start_paused = true)]
async fn a_batch_evicts_the_shape_a_search_used_only_when_nothing_else_can_go() {
    let ledger = SharedLedger::default();
    // The fixture's model has 22 layers, so two shapes fit.
    let serving =
        serving_fixture_for(&ledger, "serving", budget_supervisor(44, Duration::from_secs(5)))
            .await;
    let model = serving.metadata.model_ref.clone();
    let run = |tokens: usize, class: QueueClass| {
        let serving = serving.clone();
        async move {
            serving
                .infer_permitted(vec![vec![1; tokens]], false, class, None, (), None)
                .await
                .unwrap()
        }
    };
    run(200, QueueClass::Interactive).await;
    run(400, QueueClass::Bulk).await;
    assert_eq!(serving.supervisor.resident_shapes()[&model], [256, 512]);
    // 256 is the least recently used one, but a search used it.
    run(1000, QueueClass::Bulk).await;
    assert_eq!(serving.supervisor.resident_shapes()[&model], [256, 1024]);

    let worker: Arc<dyn AneShapeWorker> = serving.channel.clone();
    let in_use = serving.supervisor.lease(&worker, &model, 1024).await.unwrap();
    run(2000, QueueClass::Bulk).await;
    assert_eq!(serving.supervisor.resident_shapes()[&model], [1024, 2048]);
    drop(in_use);
}

#[tokio::test(start_paused = true)]
async fn a_searched_shape_is_preferred_for_ten_minutes_after_the_search_ends() {
    let worker: Arc<dyn AneShapeWorker> = mock_channel("worker", &SharedLedger::default()).await;
    let supervisor = budget_supervisor(8, Duration::from_secs(5));
    let search = supervisor
        .lease_for(&worker, "model", 256, QueueClass::Interactive, None)
        .await
        .unwrap();
    tokio::time::advance(SEARCHED_SHAPE_PREFERENCE * 2).await;
    drop(search);
    drop(supervisor.lease(&worker, "model", 512).await.unwrap());
    let victim = || {
        let state = supervisor.inner.lock();
        let (key, ..) = state.resource_victim(tokio::time::Instant::now()).unwrap();
        key.shape
    };
    assert_eq!(victim(), 512);
    tokio::time::advance(SEARCHED_SHAPE_PREFERENCE).await;
    assert_eq!(victim(), 256);
}
