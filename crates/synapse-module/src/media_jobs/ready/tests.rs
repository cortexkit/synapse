use super::super::{asr, maintain, tests::*};
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::time::advance;

struct Loads {
    state: Arc<ModuleState>,
    count: Arc<AtomicUsize>,
    fail: Arc<std::sync::atomic::AtomicBool>,
    lane: String,
}

impl Loads {
    /// Loads of `MODEL` build an engine in memory, or fail. Its self-check has
    /// passed before, so a load runs no recording.
    async fn count(state: &Arc<ModuleState>) -> Self {
        let (entry, backend) = select(state, MODEL).unwrap();
        let check = catalog_transcribe_lane(&entry, &backend).unwrap();
        let (count, fail) = (Arc::<AtomicUsize>::default(), Arc::default());
        *state.runtime.media.loader.lock().unwrap() = Some(Arc::new({
            let profile = backend.profile.as_deref().unwrap();
            let profile = transcribe_host::TranscribeProfile::pinned(profile).unwrap();
            let (count, fail): (_, Arc<std::sync::atomic::AtomicBool>) =
                (count.clone(), Arc::clone(&fail));
            move |_| {
                count.fetch_add(1, Ordering::SeqCst);
                if fail.load(Ordering::SeqCst) {
                    return Err(transcribe_host::TranscribeHostError::Profile("full".into()));
                }
                Ok(transcribe_host::TranscribeHost::in_process_for_test(
                    profile.clone(),
                    asr::tests::heard_speech,
                ))
            }
        }));
        tokio::task::spawn_blocking({
            let state = state.clone();
            move || {
                transcribe_self_check::ensure_direct(
                    &state,
                    &check,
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
        Self {
            state: state.clone(),
            count,
            fail,
            lane: backend.lane_id(&entry.id),
        }
    }

    async fn loaded(&self) -> bool {
        lane_cache(&self.state.runtime, &self.lane)
            .lock()
            .await
            .loaded()
    }

    /// Waits for the load with this number. It runs in the background, so
    /// nothing else tells its end.
    async fn wait_for(&self, number: usize, loaded: bool) {
        let started = std::time::Instant::now();
        while self.count.load(Ordering::SeqCst) < number || self.loaded().await != loaded {
            assert!(started.elapsed() < Duration::from_secs(60), "load {number}");
            tokio::task::yield_now().await;
        }
        assert_eq!(self.count.load(Ordering::SeqCst), number);
        // The load holds the lane for a moment after the model is there, and upkeep
        // passes over a lane that is in use.
        drop(
            lane_serving_gate(&self.state.runtime, &self.lane)
                .write_owned()
                .await,
        );
    }

    async fn upkeep(&self) {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || maintain(&state))
            .await
            .unwrap();
        // A load that this began has at least started.
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        let _ = self.loaded().await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_hint_loads_the_model_once_and_for_fifteen_minutes() {
    let (root, state) = fixture("speech-hint", true);
    let loads = Loads::count(&state).await;
    for params in [
        json!({"kind":"transcribe"}),
        json!({"kind":"transcribe","model":MODEL}),
    ] {
        let answer = call(&state, "alice", "media.prepare", params).await;
        assert_eq!(answer.unwrap(), json!({}));
    }
    loads.wait_for(1, true).await;

    advance(Duration::from_secs(15 * 60 - 1)).await;
    loads.upkeep().await;
    assert!(loads.loaded().await, "the recording may still run");
    advance(Duration::from_secs(1)).await;
    loads.upkeep().await;
    assert!(!loads.loaded().await);
    assert_eq!(loads.count.load(Ordering::SeqCst), 1);
    drop(loads);
    cleanup(root, state).await;
}

#[tokio::test]
async fn a_hint_for_something_that_is_not_here_is_no_error() {
    let (root, state) = fixture("speech-hint-nothing", true);
    let loads = Loads::count(&state).await;
    for params in [
        json!({"kind":"synthesize"}),
        json!({"kind":"transcribe","model":"no-such-model"}),
        json!({"kind":"transcribe","model":"qwen3-asr-1.7b"}),
    ] {
        let answer = call(&state, "alice", "media.prepare", params).await;
        assert_eq!(answer.unwrap(), json!({}));
    }
    for (params, field) in [
        (json!({}), "kind"),
        (json!({"kind":"transcribe","model":1}), "model"),
        (json!({"kind":"transcribe","names":[]}), "names"),
    ] {
        let error = call(&state, "alice", "media.prepare", params).await;
        assert_eq!(error.unwrap_err().0["detail"]["field"], field);
    }
    loads.upkeep().await;
    assert_eq!(loads.count.load(Ordering::SeqCst), 0);
    drop(loads);
    cleanup(root, state).await;
}

#[tokio::test(start_paused = true)]
async fn the_kept_model_stays_and_comes_back_until_it_is_switched_off() {
    let (root, state) = fixture("speech-kept", true);
    let loads = Loads::count(&state).await;
    set_keep_loaded(&state, true);
    loads.wait_for(1, true).await;
    advance(Duration::from_secs(24 * 3600)).await;
    loads.upkeep().await;
    assert!(loads.loaded().await);

    unload(&state.runtime, None, false, ()).await.unwrap();
    assert!(!loads.loaded().await);
    loads.upkeep().await;
    loads.wait_for(2, true).await;

    set_keep_loaded(&state, false);
    advance(Duration::from_secs(10 * 60)).await;
    loads.upkeep().await;
    assert!(!loads.loaded().await);
    drop(loads);
    cleanup(root, state).await;
}

#[tokio::test(start_paused = true)]
async fn a_kept_model_that_cannot_load_is_tried_again_after_ten_minutes() {
    let (root, state) = fixture("speech-kept-retry", true);
    let loads = Loads::count(&state).await;
    loads.fail.store(true, Ordering::SeqCst);
    set_keep_loaded(&state, true);
    let failed = || {
        state
            .runtime
            .media
            .ready
            .keep_failed
            .lock()
            .unwrap()
            .is_some()
    };
    let started = std::time::Instant::now();
    while !failed() {
        assert!(started.elapsed() < Duration::from_secs(60));
        tokio::task::yield_now().await;
    }
    loads.fail.store(false, Ordering::SeqCst);
    advance(Duration::from_secs(10 * 60 - 1)).await;
    loads.upkeep().await;
    assert_eq!(loads.count.load(Ordering::SeqCst), 1);
    advance(Duration::from_secs(1)).await;
    loads.upkeep().await;
    loads.wait_for(2, true).await;
    drop(loads);
    cleanup(root, state).await;
}

#[tokio::test]
async fn qwen_is_the_voice_model_where_both_are_installed() {
    let (root, state) = fixture("speech-voice-model", true);
    let entry = state
        .runtime
        .release_catalog
        .entry("qwen3-asr-1.7b")
        .unwrap();
    let chosen = |state: &ModuleState| voice_model(state).map(|(entry, _)| entry.id);
    assert_eq!(chosen(&state).as_deref(), Some(MODEL));
    for backend in &entry.backends {
        state
            .store
            .sqlite()
            .with_conn_fenced(|t| {
                t.execute(
                    "INSERT INTO catalog_installs VALUES(?1,?2,?3)",
                    params![entry.id, entry.manifest_digest(), backend.backend],
                )?;
                Ok(())
            })
            .unwrap();
    }
    assert_eq!(chosen(&state).as_deref(), Some("qwen3-asr-1.7b"));
    cleanup(root, state).await;
}
