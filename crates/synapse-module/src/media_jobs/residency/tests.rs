use super::super::{admit_submission, asr, lane_cache, maintain, select, tests::*, Admission};
use super::*;
use crate::{catalog_transcribe_lane, transcribe_host, transcribe_self_check};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use tokio::sync::oneshot;
use tokio::time::advance;

type Cache = Arc<tokio::sync::Mutex<super::super::Lane>>;

async fn sweep_once(state: &Arc<ModuleState>) {
    let state = state.clone();
    tokio::task::spawn_blocking(move || maintain(&state))
        .await
        .unwrap();
}

fn profile(backend: &catalog::CatalogBackend) -> transcribe_host::TranscribeProfile {
    transcribe_host::TranscribeProfile::pinned(backend.profile.as_deref().unwrap()).unwrap()
}

async fn preload(
    state: &ModuleState,
    model: &str,
    on_unload: impl FnMut() + Send + 'static,
) -> Cache {
    let (entry, backend) = select(state, model).unwrap();
    let id = backend.lane_id(&entry.id);
    let cache = lane_cache(&state.runtime, &id);
    cache.lock().await.host = Some(
        transcribe_host::TranscribeHost::in_process_for_test(
            profile(&backend),
            asr::tests::heard_speech,
        )
        .with_unload_hook_for_test(on_unload),
    );
    finished(state, id);
    cache
}

async fn status(state: &Arc<ModuleState>, id: Value) -> Value {
    call(state, "alice", "media.status", json!({"job_id":id}))
        .await
        .unwrap()["status"]
        .clone()
}

#[tokio::test(start_paused = true)]
async fn speech_idle_release_reloads_and_reuses_persisted_check() {
    let (root, state) = fixture("speech-idle-reload", true);
    let (entry, backend) = select(&state, MODEL).unwrap();
    let lane = catalog_transcribe_lane(&entry, &backend).unwrap();
    let lane_id = backend.lane_id(&entry.id);
    let cache = lane_cache(&state.runtime, &lane_id);
    let loads = Arc::new(AtomicUsize::new(0));
    let inferences = Arc::new(AtomicUsize::new(0));
    let unloads = Arc::new(AtomicUsize::new(0));
    let (prime, primed) = oneshot::channel();
    let (infer, inferred) = oneshot::channel();
    let infer = Arc::new(Mutex::new(vec![infer, prime]));
    *state.runtime.media.runner.lock().unwrap() = None;
    *state.runtime.media.loader.lock().unwrap() = Some(Arc::new({
        let (loads, unloads, inferences) = (loads.clone(), unloads.clone(), inferences.clone());
        let profile = profile(&backend);
        move |_| {
            let (unloads, inferences, infer) = (unloads.clone(), inferences.clone(), infer.clone());
            loads.fetch_add(1, Ordering::SeqCst);
            Ok(transcribe_host::TranscribeHost::in_process_for_test(
                profile.clone(),
                move |request| {
                    // Track the short recordings submitted by the test, not
                    // pieces of a background speed probe.
                    if request.valid_mel_frames <= 300 {
                        inferences.fetch_add(1, Ordering::SeqCst);
                        if let Some(infer) = infer.lock().unwrap().pop() {
                            let _ = infer.send(());
                        }
                    }
                    Ok(synapse_core::TranscribeOutput {
                        valid_encoder_frames: request.valid_mel_frames.div_ceil(8),
                        triples: Vec::new(),
                        observation: None,
                    })
                },
            )
            .with_unload_hook_for_test(move || {
                unloads.fetch_add(1, Ordering::SeqCst);
            }))
        }
    }));
    // Record a first-load pass under the actual catalog lane key without
    // running fixture audio through a device. Reload must not run those cases.
    tokio::task::spawn_blocking({
        let (state, lane) = (state.clone(), lane.clone());
        move || {
            transcribe_self_check::ensure_direct(
                &state,
                &lane,
                || Ok(()),
                || Ok(()),
                |_| {},
                |_, _, _| Ok((Duration::from_millis(37), None)),
            )
            .unwrap();
        }
    })
    .await
    .unwrap();
    super::super::revalidate(state.clone(), entry, backend)
        .await
        .unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert_eq!(inferences.load(Ordering::SeqCst), 0);
    assert!(
        cache.try_lock().unwrap().host.is_none(),
        "background-only loads must unload"
    );
    assert_eq!(unloads.load(Ordering::SeqCst), 1);

    let first = call(&state, "alice", "media.submit", request("prime"))
        .await
        .unwrap()["job_id"]
        .clone();
    primed.await.unwrap();
    drop(cache.lock().await);
    assert_eq!(status(&state, first).await, "done");
    let id = lane_id.as_str();
    let state_name =
        || crate::model_runtime_state_name(&super::super::lane_state(&state.runtime, id));
    assert_eq!(state_name(), "ready");

    advance(SPEECH_IDLE_LIMIT - Duration::from_secs(1)).await;
    sweep_once(&state).await;
    assert!(cache.try_lock().unwrap().host.is_some());
    advance(Duration::from_secs(1)).await;
    sweep_once(&state).await;
    assert!(
        cache.try_lock().unwrap().host.is_none(),
        "idle host should be evicted"
    );
    assert_eq!(state_name(), "unloaded");
    assert_eq!(unloads.load(Ordering::SeqCst), 2);

    let id = call(&state, "alice", "media.submit", request("reload"))
        .await
        .unwrap()["job_id"]
        .clone();
    inferred.await.unwrap();
    drop(cache.lock().await);
    assert_eq!(status(&state, id).await, "done");
    assert_eq!(loads.load(Ordering::SeqCst), 3);
    assert_eq!(
        inferences.load(Ordering::SeqCst),
        2,
        "only the requested audio"
    );
    assert_eq!(
        transcribe_self_check::wall_ms(&state, &lane).unwrap(),
        Some(37)
    );
    cleanup(root, state).await;
}

#[tokio::test(start_paused = true)]
async fn speech_idle_skips_admission_between_install_check_and_queue_and_then_queued() {
    let (root, state) = fixture("speech-idle-admission", true);
    let cache = preload(&state, MODEL, || {}).await;
    advance(SPEECH_IDLE_LIMIT).await;
    let (entered, reached) = oneshot::channel();
    let entered = Mutex::new(Some(entered));
    let (resume, paused) = mpsc::channel();
    let paused = Mutex::new(paused);
    *state.runtime.media.admission_probe.lock().unwrap() = Some(Arc::new(move || {
        entered.lock().unwrap().take().unwrap().send(()).unwrap();
        paused.lock().unwrap().recv().unwrap();
    }));
    // Pause before a job row exists, then leave the admitted job undispatched
    // so the owner mutex is available even though the recorded job is queued.
    let admission = tokio::task::spawn_blocking({
        let state = state.clone();
        move || admit_submission(&state, "alice", request("pending"))
    });
    reached.await.unwrap();
    sweep_once(&state).await;
    assert!(
        cache.try_lock().unwrap().host.is_some(),
        "submit is admitting"
    );
    resume.send(()).unwrap();
    let Admission::Job { id, guard, .. } = admission.await.unwrap().unwrap() else {
        panic!("expected a newly admitted job");
    };
    assert_eq!(status(&state, json!(id)).await, "queued");
    sweep_once(&state).await;
    assert!(cache.try_lock().unwrap().host.is_some(), "job is queued");

    call(&state, "alice", "media.cancel", json!({"job_id":id}))
        .await
        .unwrap();
    drop(guard);
    sweep_once(&state).await;
    assert!(cache.try_lock().unwrap().host.is_none());
    cleanup(root, state).await;
}

#[tokio::test(start_paused = true)]
async fn speech_idle_skips_running_job_and_counts_from_completion() {
    let (root, state) = fixture("speech-idle-running", true);
    let cache = preload(&state, MODEL, || {}).await;
    let (entered, reached) = oneshot::channel();
    let entered = Mutex::new(Some(entered));
    let (resume, paused) = mpsc::channel();
    let paused = Mutex::new(paused);
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        entered.lock().unwrap().take().unwrap().send(()).unwrap();
        paused.lock().unwrap().recv().unwrap();
        Ok(json!({"text":"hello","words":[],"no_speech":false}))
    }));

    let id = call(&state, "alice", "media.submit", request("running"))
        .await
        .unwrap()["job_id"]
        .clone();
    reached.await.unwrap();
    assert_eq!(status(&state, id.clone()).await, "running");
    advance(SPEECH_IDLE_LIMIT).await;
    sweep_once(&state).await;
    resume.send(()).unwrap();
    assert!(
        cache.lock().await.host.is_some(),
        "busy host was not retired"
    );
    assert_eq!(status(&state, id).await, "done");
    sweep_once(&state).await;
    assert!(
        cache.try_lock().unwrap().host.is_some(),
        "job just finished"
    );
    advance(SPEECH_IDLE_LIMIT).await;
    sweep_once(&state).await;
    assert!(cache.try_lock().unwrap().host.is_none());
    cleanup(root, state).await;
}

#[tokio::test(start_paused = true)]
async fn speech_idle_counts_the_time_a_computer_slept() {
    let (root, state) = fixture("speech-idle-sleep", true);
    // Only the wall clock goes on during sleep.
    let start = crate::now_ms();
    let clock = |now| *state.runtime.media.clock.lock().unwrap() = Some(now);
    clock(start);
    let cache = preload(&state, MODEL, || {}).await;
    let (entry, backend) = select(&state, MODEL).unwrap();
    let gate = lane_serving_gate(&state.runtime, &backend.lane_id(&entry.id));
    let in_use = gate.try_read_owned().unwrap();

    clock(start + 8 * 3_600_000);
    sweep_once(&state).await;
    assert!(cache.try_lock().unwrap().host.is_some(), "lane is in use");
    drop(in_use);
    sweep_once(&state).await;
    assert!(cache.try_lock().unwrap().host.is_none());
    cleanup(root, state).await;
}

#[tokio::test(start_paused = true)]
async fn speech_idle_fences_new_admission_during_retirement() {
    let (root, state) = fixture("speech-idle-retiring", true);
    let (entered, reached) = oneshot::channel();
    let mut entered = Some(entered);
    let (resume, paused) = mpsc::channel();
    let cache = preload(&state, MODEL, move || {
        entered.take().unwrap().send(()).unwrap();
        paused.recv().unwrap();
    })
    .await;
    advance(SPEECH_IDLE_LIMIT).await;
    let mut retirement = tokio::task::spawn_blocking({
        let state = state.clone();
        move || maintain(&state)
    });
    tokio::select! {
        entered = reached => entered.unwrap(),
        _ = &mut retirement => panic!("idle host did not begin shutdown"),
    }
    let attempted = call(
        &state,
        "alice",
        "media.submit",
        request("during-retirement"),
    )
    .await;
    resume.send(()).unwrap();
    retirement.await.unwrap();
    assert_eq!(attempted.unwrap_err().0["code"], "model_loading");
    assert!(cache.try_lock().unwrap().host.is_none());
    cleanup(root, state).await;
}

#[tokio::test(start_paused = true)]
async fn speech_idle_releases_parakeet_during_qwen_jobs_without_word_times() {
    let (root, state) = asr::tests::asr_fixture("speech-idle-companion", true);
    let model = catalog::qwen_asr::MODEL;
    let (_, backend) = select(&state, model).unwrap();
    let companion = companion_lane(&state.runtime, &backend).unwrap();
    let cache = preload(&state, &companion, || {}).await;
    let primary = lane_cache(&state.runtime, &backend.lane_id(model));
    let queued = primary.lock().await;
    let (entered, reached) = oneshot::channel();
    let entered = Mutex::new(Some(entered));
    let (resume, paused) = mpsc::channel();
    let paused = Mutex::new(paused);
    *state.runtime.media.asr_engine.lock().unwrap() = Some(Arc::new(move |_, _| {
        entered.lock().unwrap().take().unwrap().send(()).unwrap();
        paused.lock().unwrap().recv().unwrap();
        let mut ids = synapse_speech::qwen::Tokenizer::pinned()
            .encode("the and")
            .unwrap();
        ids.push(151645);
        Ok(ids)
    }));

    advance(SPEECH_IDLE_LIMIT).await;
    let mut params = request("qwen");
    params["model"] = json!(model);
    params["input"]["language"] = json!("en");
    let id = call(&state, "alice", "media.submit", params).await.unwrap()["job_id"].clone();
    sweep_once(&state).await;
    assert!(
        cache.try_lock().unwrap().host.is_none(),
        "queued Qwen work does not keep Parakeet loaded"
    );
    drop(queued);

    reached.await.unwrap();
    assert_eq!(status(&state, id.clone()).await, "running");
    sweep_once(&state).await;
    assert!(
        cache
            .try_lock()
            .expect("Parakeet lane stays available")
            .host
            .is_none(),
        "Qwen decodes without loading Parakeet"
    );
    resume.send(()).unwrap();
    drop(primary.lock().await);
    assert_eq!(status(&state, id).await, "done");

    assert!(cache.try_lock().unwrap().host.is_none());
    cleanup(root, state).await;
}
