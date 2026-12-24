//! The storage limit for recordings, and files that can't be deleted.
use super::*;

async fn begin(state: &Arc<ModuleState>, bytes: u64) -> Answer<Value> {
    call(
        state,
        "alice",
        "media.upload_begin",
        json!({"mime":"audio/wav","bytes":bytes,"sha256":"0".repeat(64)}),
    )
    .await
}

fn set_clock(state: &ModuleState, now: u64) {
    *state.runtime.media.clock.lock().unwrap() = Some(now);
}

/// Submits a recording and returns its job and object id once it is done. The
/// store then counts the recording as a quarter of the limit.
async fn finished_quarter(state: &Arc<ModuleState>, name: &str) -> (String, String) {
    let job = call(state, "alice", "media.submit", request(name))
        .await
        .unwrap();
    let id = job["job_id"].as_str().unwrap().to_owned();
    assert_eq!(done(state, &id).await["status"], "done");
    let object = state
        .store
        .sqlite()
        .with_conn_fenced(|t| {
            t.execute(
                "UPDATE media_objects SET bytes=?2 WHERE id=(SELECT object_id FROM media_jobs WHERE id=?1)",
                params![id, UPLOAD_MAX as i64],
            )?;
            t.query_row("SELECT object_id FROM media_jobs WHERE id=?1", [&id], |r| {
                r.get(0)
            })
        })
        .unwrap();
    (id, object)
}

#[tokio::test]
async fn media_full_storage_gives_up_recordings_of_finished_jobs_oldest_first() {
    let (root, state) = fixture("media-storage-pressure", true);
    let start = now_ms();
    let mut jobs = Vec::new();
    for n in 0..3 {
        set_clock(&state, start + n);
        jobs.push(finished_quarter(&state, &format!("job-{n}")).await);
    }
    let folder = persistence::directory(&state).unwrap();
    let recordings = |jobs: &[(String, String)]| -> Vec<bool> {
        jobs.iter()
            .map(|(_, object)| folder.join(object).is_file())
            .collect()
    };
    // The three results and recordings leave too little for a maximum upload.
    begin(&state, UPLOAD_MAX).await.unwrap();
    assert_eq!(recordings(&jobs), [false, true, true]);

    let (id, object) = &jobs[0];
    let result = call(&state, "alice", "media.result", json!({"job_id":id}))
        .await
        .unwrap();
    assert_eq!(result["text"], "hello", "the result outlives its recording");
    let replay = call(&state, "alice", "media.submit", request("job-0"))
        .await
        .unwrap();
    assert_eq!(replay["job_id"], *id, "a replay needs no audio");
    let read = json!({"object_id":object,"offset":0,"length":1});
    let error = call(&state, "alice", "media.read", read).await.unwrap_err();
    assert_eq!(error.0["code"], "upload_gone");
    assert_eq!(error.0["detail"]["class"], "permanent");
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_silent_upload_expires_after_ten_minutes_and_a_refusal_names_that_time() {
    let (root, state) = fixture("media-upload-idle", true);
    let start = now_ms();
    set_clock(&state, start);
    let first = begin(&state, UPLOAD_MAX).await.unwrap()["upload_id"].clone();
    set_clock(&state, start + 60_000);
    for _ in 0..3 {
        begin(&state, UPLOAD_MAX).await.unwrap();
    }
    let full = begin(&state, UPLOAD_MAX).await.unwrap_err();
    assert_eq!(full.0["code"], "queue_full");
    let wait = full.0["detail"]["retry_after_ms"].as_u64().unwrap();
    assert_eq!(wait, UPLOAD_IDLE_MS - 60_000);

    set_clock(&state, start + 60_000 + wait);
    begin(&state, UPLOAD_MAX)
        .await
        .expect("room after the wait");
    let status = call(
        &state,
        "alice",
        "media.upload_status",
        json!({"upload_id":first}),
    );
    assert_eq!(status.await.unwrap()["state"], "gone");
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_leftover_file_that_cannot_be_deleted_does_not_stop_the_start() {
    let (root, state) = fixture("media-stuck-leftover", true);
    // A folder can't be removed like a file. It stands in for a recording that
    // a virus scanner holds open on Windows.
    let stuck = persistence::directory(&state)
        .unwrap()
        .join("0123456789abcdef0123456789abcdef");
    fs::create_dir(&stuck).unwrap();
    startup(&state).expect("the engine must start");
    assert!(stuck.exists());
    maintain(&state);

    // Once it can be deleted, the next maintenance does it.
    fs::remove_dir(&stuck).unwrap();
    fs::write(&stuck, b"recording").unwrap();
    maintain(&state);
    assert!(!stuck.exists());
    cleanup(root, state).await;
}

/// The real thing on Windows: a file that another program holds open.
#[cfg(windows)]
#[tokio::test]
async fn media_recording_held_open_does_not_stop_the_start() {
    use std::os::windows::fs::OpenOptionsExt;
    let (root, state) = fixture("media-held-leftover", true);
    let held = persistence::directory(&state)
        .unwrap()
        .join("0123456789abcdef0123456789abcdef");
    fs::write(&held, b"recording").unwrap();
    let scanner = fs::OpenOptions::new()
        .read(true)
        .share_mode(1) // FILE_SHARE_READ, without FILE_SHARE_DELETE
        .open(&held)
        .unwrap();
    startup(&state).expect("the engine must start");
    assert!(held.exists());
    drop(scanner);
    maintain(&state);
    assert!(!held.exists());
    cleanup(root, state).await;
}

#[tokio::test]
async fn maintenance_reclaims_store_space_once_a_day() {
    let (root, state) = fixture("store-daily-reclaim", true);
    let start = now_ms();
    // The flag a migration sets makes the reclaim run without megabytes of
    // empty pages.
    let ask = || {
        let store = state.store.sqlite();
        store
            .with_conn(|c| c.execute("UPDATE module_meta SET vacuum_pending=1", []))
            .unwrap();
    };
    let reclaimed = || -> bool {
        let store = state.store.sqlite();
        store
            .with_conn(|c| {
                c.query_row("SELECT vacuum_pending=0 FROM module_meta", [], |r| r.get(0))
            })
            .unwrap()
    };
    for (after_ms, expected) in [(0, true), (23 * 3_600_000, false), (24 * 3_600_000, true)] {
        ask();
        set_clock(&state, start + after_ms);
        maintain(&state);
        assert_eq!(reclaimed(), expected, "{after_ms} ms after the start");
    }
    cleanup(root, state).await;
}
