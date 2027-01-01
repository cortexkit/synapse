use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use synapse_core::{PageFinish, WorkerRequest, WorkerResponse};

fn mock_worker(
    state: &ModuleState,
    answer: impl Fn(&WorkerRequest, Option<&[u8]>) -> WorkerResponse + Send + Sync + 'static,
) -> Arc<AtomicUsize> {
    let loads = Arc::new(AtomicUsize::new(0));
    let count = loads.clone();
    let answer = Arc::new(answer);
    *state.runtime.media.page_loader.lock().unwrap() = Some(Arc::new(move |state, lane| {
        count.fetch_add(1, Ordering::SeqCst);
        let mut config =
            media_jobs::worker_config(&state.runtime, lane, "unused".into(), "unused".into());
        config.crash_budget.max_crashes = 1;
        let worker = worker_host::WorkerEngine::new(config).unwrap();
        let model = worker.insert_loaded_model_for_test(lane.into(), 1, 0, None);
        let answer = answer.clone();
        worker.attach_mock_worker_for_test(move |request, raw| (answer(request, raw), None));
        (worker, model)
    }));
    loads
}

fn page_text(req_id: &str, text: &str) -> WorkerResponse {
    WorkerResponse::PageText {
        req_id: req_id.into(),
        text: text.into(),
        finish: PageFinish::Complete,
        width: 23,
        height: 45,
        n_gen: 4,
    }
}

fn text_request() -> Params {
    Params {
        image: Picture {
            mime: "image/png".into(),
            data: STANDARD.encode(b"\x89PNG\r\n\x1a\n picture"),
        },
        task: Task::Text,
        model: Some("paddleocr-vl-1.8".into()),
        deadline_ms: Some(60_000),
        max_queue_ms: None,
    }
}

#[tokio::test]
async fn page_read_worker_deadline_leaves_the_same_host_loaded() {
    let (root, state, backend) = installed_page("page-worker-deadline");
    let entry = state
        .runtime
        .release_catalog
        .entry("paddleocr-vl-1.8")
        .unwrap();
    let lane = entry.backend(backend).unwrap().lane_id(&entry.id);
    let expected = host::declaration(entry).self_check_text.clone();
    let calls = AtomicUsize::new(0);
    let loads = mock_worker(&state, move |request, _| {
        let WorkerRequest::ReadPage {
            req_id,
            stop_after_ms,
            ..
        } = request
        else {
            panic!("expected a page read, not {request:?}");
        };
        match calls.fetch_add(1, Ordering::SeqCst) {
            0 => {
                assert_eq!(*stop_after_ms, None);
                page_text(req_id, &expected)
            }
            1 => {
                assert!(
                    matches!(stop_after_ms, Some(1..=58_000)),
                    "{stop_after_ms:?}"
                );
                WorkerResponse::error(
                    Some(req_id.clone()),
                    ERR_DEADLINE_EXCEEDED,
                    "worker timeout",
                )
            }
            2 => page_text(req_id, "next page"),
            _ => panic!("unexpected extra page read"),
        }
    });
    let error = read(
        &state,
        text_request(),
        Deadline::now() - Duration::from_secs(2),
    )
    .await
    .unwrap_err();
    assert_eq!(error.code, expired().code);
    assert_eq!(error.message, expired().message);
    assert!(!state.runtime.lane_crashes(&lane).resting());
    let next = read(&state, text_request(), Deadline::now()).await.unwrap();
    assert_eq!(next["text"], "next page");
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    drop(state);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn page_read_startup_measures_only_missing_speed_and_releases_the_host() {
    let (root, state, backend) = installed_page("page-startup-speed");
    let entry = state
        .runtime
        .release_catalog
        .entry("paddleocr-vl-1.8")
        .unwrap();
    let backend = entry.backend(backend).unwrap();
    let lane = backend.lane_id(&entry.id);
    let expected = host::declaration(entry).self_check_text.clone();
    let table_prompt = host::declaration(entry).table_prompt.clone();
    let ceiling = backend.max_tokens.unwrap() as u32;
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    let loads = mock_worker(&state, move |request, raw| {
        let WorkerRequest::ReadPage {
            req_id,
            stop_after_ms,
            prompt,
            max_tokens,
            ..
        } = request
        else {
            panic!("expected a page read, not {request:?}");
        };
        assert_eq!(*stop_after_ms, None);
        match seen.fetch_add(1, Ordering::SeqCst) {
            0 => page_text(req_id, &expected),
            1 | 2 => {
                assert_eq!(prompt, &table_prompt);
                assert_eq!(*max_tokens, ceiling);
                assert_eq!(raw, Some(include_bytes!("../speed-table.png").as_slice()));
                page_text(req_id, "any table output")
            }
            _ => panic!("speed should not be measured again"),
        }
    });
    assert_eq!(seconds_per_table(&state, entry, backend).unwrap(), None);
    assert!(catalog_runtime::check_open_lanes(state.clone()).await);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let speed = seconds_per_table(&state, entry, backend).unwrap().unwrap();
    assert!(speed >= 0.1);
    assert!(matches!(
        media_jobs::lane_state(&state.runtime, &lane),
        ModelRuntimeState::Unloaded
    ));

    assert!(!catalog_runtime::check_open_lanes(state.clone()).await);
    assert_eq!(
        seconds_per_table(&state, entry, backend).unwrap(),
        Some(speed)
    );
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    drop(state);
    std::fs::remove_dir_all(root).unwrap();
}
