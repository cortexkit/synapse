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
    let mut again = request("again");
    again["input"]["audio"]["object_id"] = json!(object);
    let audio = again["input"]["audio"].as_object_mut().unwrap();
    audio.remove("data");
    for (method, params) in [("media.read", read), ("media.submit", again)] {
        let error = call(&state, "alice", method, params).await.unwrap_err();
        assert_eq!(error.0["code"], "unknown_object", "{method}");
        assert_eq!(error.0["detail"]["class"], "permanent", "{method}");
        let message = error.0["message"].as_str().unwrap();
        assert!(message.contains("Upload it again"), "{method}: {message}");
    }
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_recording_that_cannot_be_recorded_costs_nobody_another_one() {
    let (root, state) = fixture("media-pressure-refused", true);
    let start = now_ms();
    let mut kept = Vec::new();
    for n in 0..4 {
        set_clock(&state, start + n);
        kept.push(finished_quarter(&state, &format!("job-{n}")).await.1);
    }
    let folder = persistence::directory(&state).unwrap();
    let files = || -> Vec<bool> {
        let kept = kept.iter().map(|object| folder.join(object).is_file());
        kept.collect()
    };
    let sql = |sql: &str| {
        let store = state.store.sqlite();
        store.with_conn(|c| c.execute_batch(sql)).unwrap();
    };
    sql("CREATE TRIGGER disk_full BEFORE INSERT ON media_objects \
         BEGIN SELECT RAISE(ABORT,'database or disk is full'); END;");
    let upload = begin(&state, UPLOAD_MAX).await.unwrap_err();
    assert_eq!(upload.0["code"], "store_failure");
    let submit = call(&state, "bob", "media.submit", request("inline")).await;
    assert_eq!(submit.unwrap_err().0["code"], "store_failure");
    assert_eq!(files(), [true; 4]);
    for object in &kept {
        let read = json!({"object_id":object,"offset":0,"length":1});
        call(&state, "alice", "media.read", read).await.unwrap();
    }
    sql("DROP TRIGGER disk_full;");

    // The four results take some bytes, too.
    begin(&state, UPLOAD_MAX - 4096).await.unwrap();
    assert_eq!(files(), [false, true, true, true]);
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_recording_that_cannot_be_deleted_yet_costs_no_second_one() {
    let (root, state) = fixture("media-pressure-stuck", true);
    let start = now_ms();
    set_clock(&state, start);
    let mut uploads = Vec::new();
    for _ in 0..4 {
        uploads.push(begin(&state, UPLOAD_MAX).await.unwrap()["upload_id"].clone());
    }
    // A folder can't be removed like a file. It stands in for a recording that
    // a virus scanner holds open on Windows.
    let folder = persistence::directory(&state).unwrap();
    let stuck = folder.join(uploads[0].as_str().unwrap());
    fs::remove_file(&stuck).unwrap();
    fs::create_dir(&stuck).unwrap();
    set_clock(&state, start + UPLOAD_IDLE_MS);
    begin(&state, UPLOAD_MAX).await.unwrap();
    let mut states = Vec::new();
    for upload in &uploads {
        states.push(upload_state(&state, upload).await);
    }
    assert_eq!(states, ["gone", "open", "open", "open"]);
    assert!(stuck.exists());

    // Maintenance deletes it as soon as that works.
    fs::remove_dir(&stuck).unwrap();
    fs::write(&stuck, b"recording").unwrap();
    maintain(&state);
    assert!(!stuck.exists());
    cleanup(root, state).await;
}

async fn upload_state(state: &Arc<ModuleState>, upload: &Value) -> Value {
    let params = json!({"upload_id":upload});
    let status = call(state, "alice", "media.upload_status", params).await;
    status.unwrap()["state"].clone()
}

#[tokio::test]
async fn media_silent_upload_is_given_up_after_ten_minutes_only_for_space() {
    let (root, state) = fixture("media-upload-idle", true);
    let start = now_ms();
    let mut uploads = Vec::new();
    for minute in [0, 1, 1, 1] {
        set_clock(&state, start + minute * 60_000);
        uploads.push(begin(&state, UPLOAD_MAX).await.unwrap()["upload_id"].clone());
    }
    let full = begin(&state, UPLOAD_MAX).await.unwrap_err();
    assert_eq!(full.0["code"], "queue_full");
    let wait = full.0["detail"]["retry_after_ms"].as_u64().unwrap();
    assert_eq!(wait, UPLOAD_IDLE_MS - 60_000);

    // By now all four are silent for ten minutes. One is enough.
    set_clock(&state, start + 60_000 + UPLOAD_IDLE_MS);
    assert_eq!(upload_state(&state, &uploads[0]).await, "open");
    begin(&state, UPLOAD_MAX)
        .await
        .expect("room after the wait");
    let mut states = Vec::new();
    for upload in &uploads {
        states.push(upload_state(&state, upload).await);
    }
    assert_eq!(states, ["gone", "open", "open", "open"]);
    for (method, params) in [
        ("media.upload_commit", json!({"upload_id":uploads[0]})),
        (
            "media.upload_append",
            json!({"upload_id":uploads[0],"offset":0,"data":"AA=="}),
        ),
    ] {
        let error = call(&state, "alice", method, params).await.unwrap_err();
        assert_eq!(error.0["code"], "upload_gone", "{method}");
    }

    // Without pressure an upload keeps its hour.
    set_clock(&state, start + 60_000 + RETENTION_MS - 1);
    assert_eq!(upload_state(&state, &uploads[1]).await, "open");
    set_clock(&state, start + 60_000 + RETENTION_MS);
    assert_eq!(upload_state(&state, &uploads[1]).await, "gone");
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_silent_upload_is_not_given_up_when_that_makes_too_little_room() {
    let (root, state) = fixture("media-upload-in-vain", true);
    let start = now_ms();
    set_clock(&state, start);
    let small = begin(&state, 1).await.unwrap()["upload_id"].clone();
    set_clock(&state, start + UPLOAD_IDLE_MS);
    for bytes in [UPLOAD_MAX, UPLOAD_MAX, UPLOAD_MAX, UPLOAD_MAX - 1] {
        begin(&state, bytes).await.unwrap();
    }
    let full = begin(&state, UPLOAD_MAX).await.unwrap_err();
    assert_eq!(full.0["detail"]["retry_after_ms"], UPLOAD_IDLE_MS);
    assert_eq!(upload_state(&state, &small).await, "open");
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

#[tokio::test]
async fn media_unusable_inline_audio_costs_nobody_a_recording() {
    let (root, state) = fixture("media-unusable-full", true);
    let start = now_ms();
    set_clock(&state, start);
    let mut uploads = Vec::new();
    for _ in 0..4 {
        uploads.push(begin(&state, UPLOAD_MAX).await.unwrap()["upload_id"].clone());
    }
    let part = json!({"upload_id":uploads[0],"offset":0,"data":"AAAA"});
    call(&state, "alice", "media.upload_append", part)
        .await
        .unwrap();
    // From now on a new recording may take the place of a silent upload.
    set_clock(&state, start + UPLOAD_IDLE_MS);
    let mut cut_off = audio();
    cut_off.truncate(cut_off.len() - 2);
    let mut unusable = request("unusable");
    unusable["input"]["audio"] = media(&cut_off);
    let refused = call(&state, "bob", "media.submit", unusable).await;
    assert_eq!(refused.unwrap_err().0["code"], "invalid_params");
    for upload in &uploads {
        assert_eq!(upload_state(&state, upload).await, "open");
    }
    let first = json!({"upload_id":uploads[0]});
    let status = call(&state, "alice", "media.upload_status", first).await;
    assert_eq!(status.unwrap()["received"], 3);

    let job = call(&state, "alice", "media.submit", request("usable"))
        .await
        .unwrap();
    assert_eq!(
        done(&state, job["job_id"].as_str().unwrap()).await["status"],
        "done"
    );
    let mut open = 0;
    for upload in &uploads {
        open += u32::from(upload_state(&state, upload).await == "open");
    }
    assert_eq!(
        open, 3,
        "the usable recording takes the place of one upload"
    );
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_upload_whose_last_append_was_refused_cannot_be_committed() {
    let (root, state) = fixture("media-append-refused", true);
    let bytes = audio();
    let mut facts = media(&bytes);
    let data = facts.as_object_mut().unwrap().remove("data").unwrap();
    let id = call(&state, "alice", "media.upload_begin", facts)
        .await
        .unwrap()["upload_id"]
        .clone();
    let append = json!({"upload_id":id,"offset":0,"data":data});
    let commit = json!({"upload_id":id});
    let sql = |sql: &str| {
        let store = state.store.sqlite();
        store.with_conn(|c| c.execute_batch(sql)).unwrap();
    };
    // The bytes reach the file, but the store refuses to count them.
    sql(
        "CREATE TRIGGER disk_full BEFORE UPDATE OF received ON media_objects \
         BEGIN SELECT RAISE(ABORT,'database or disk is full'); END;",
    );
    let refused = call(&state, "alice", "media.upload_append", append.clone()).await;
    assert_eq!(refused.unwrap_err().0["code"], "store_failure");
    sql("DROP TRIGGER disk_full;");
    let early = call(&state, "alice", "media.upload_commit", commit.clone()).await;
    assert_eq!(early.unwrap_err().0["code"], "upload_size_mismatch");
    call(&state, "alice", "media.upload_append", append)
        .await
        .unwrap();
    let committed = call(&state, "alice", "media.upload_commit", commit)
        .await
        .unwrap();
    assert_eq!(committed["state"], "committed");
    cleanup(root, state).await;
}

/// Puts a named pipe in place of an upload's file. Opening it waits for the
/// other end, as a slow disk would, for as long as the test wants.
#[cfg(unix)]
fn slow_file(state: &ModuleState, upload: &Value) -> PathBuf {
    let path = persistence::directory(state)
        .unwrap()
        .join(upload.as_str().unwrap());
    fs::remove_file(&path).unwrap();
    let mut make = synapse_core::without_launch_nonce(std::process::Command::new("mkfifo"));
    let made = make.arg(&path).status();
    assert!(made.unwrap().success());
    path
}

#[cfg(unix)]
#[tokio::test]
async fn media_upload_file_work_holds_up_no_other_call() {
    let (root, state) = fixture("media-upload-slow-disk", true);
    let start = now_ms();
    set_clock(&state, start);
    let bytes = audio();
    let mut facts = media(&bytes);
    let data = facts.as_object_mut().unwrap().remove("data").unwrap();
    for case in ["append", "commit", "gone"] {
        let id = call(&state, "alice", "media.upload_begin", facts.clone())
            .await
            .unwrap()["upload_id"]
            .clone();
        let append = json!({"upload_id":id,"offset":0,"data":data});
        let (method, params) = if case == "append" {
            ("media.upload_append", append)
        } else {
            call(&state, "alice", "media.upload_append", append)
                .await
                .unwrap();
            ("media.upload_commit", json!({"upload_id":id}))
        };
        let path = slow_file(&state, &id);
        let working = tokio::spawn({
            let state = state.clone();
            async move { call(&state, "alice", method, params).await }
        });
        // Time for the call to reach the file.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let other = tokio::time::timeout(
            Duration::from_secs(5),
            call(&state, "bob", "media.status", json!({"job_id":"none"})),
        )
        .await;
        assert!(!working.is_finished(), "{case}");
        let mut end = fs::OpenOptions::new();
        if case == "append" {
            end.read(true);
        } else {
            end.write(true);
        }
        let mut end = end.open(path).unwrap();
        assert!(other.is_ok(), "{case}: media.status waited for the file");
        match case {
            // A pipe can't be cut to a length, so nothing was written.
            "append" => {
                let failed = working.await.unwrap().unwrap_err();
                assert_eq!(failed.0["code"], "store_failure");
                let status = json!({"upload_id":id});
                let status = call(&state, "alice", "media.upload_status", status).await;
                assert_eq!(status.unwrap()["received"], 0);
            }
            "commit" => {
                end.write_all(&bytes).unwrap();
                drop(end);
                assert_eq!(working.await.unwrap().unwrap()["state"], "committed");
            }
            _ => {
                // The upload's hour ends while its file is still being read.
                set_clock(&state, start + RETENTION_MS);
                maintain(&state);
                end.write_all(&bytes).unwrap();
                drop(end);
                let gone = working.await.unwrap().unwrap_err();
                assert_eq!(gone.0["code"], "upload_gone");
            }
        }
    }
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_recording_that_cannot_be_read_is_unknown_only_if_its_file_is_missing() {
    let (root, state) = fixture("media-unreadable", true);
    let mut submit = duration_request(&state, "unreadable", 1_000).await;
    submit["model"] = json!(MODEL);
    let object = submit["input"]["audio"]["object_id"].as_str().unwrap();
    let read = json!({"object_id":object,"offset":0,"length":100});
    let file = persistence::directory(&state).unwrap().join(object);
    let requests = [("media.read", &read), ("media.submit", &submit)];

    // A folder in its place can't be read on any system, but is there.
    fs::remove_file(&file).unwrap();
    fs::create_dir(&file).unwrap();
    for (method, params) in requests {
        let held = call(&state, "alice", method, params.clone()).await;
        let held = held.unwrap_err().0;
        assert_eq!(held["code"], "store_failure", "{method}");
        assert_eq!(held["detail"]["class"], "transient", "{method}");
        assert_eq!(held["detail"]["retry_after_ms"], 1000, "{method}");
    }
    fs::remove_dir(&file).unwrap();
    fs::write(&file, b"short").unwrap();
    for (method, params) in requests {
        let short = call(&state, "alice", method, params.clone()).await;
        assert_eq!(short.unwrap_err().0["code"], "store_failure", "{method}");
    }
    fs::remove_file(&file).unwrap();
    for (method, params) in requests {
        let missing = call(&state, "alice", method, params.clone()).await;
        assert_eq!(missing.unwrap_err().0["code"], "unknown_object", "{method}");
    }
    cleanup(root, state).await;
}

#[tokio::test(start_paused = true)]
async fn media_job_tries_again_to_read_a_recording_that_is_held_for_a_moment() {
    let (root, state) = fixture("media-job-unreadable", true);
    let mut submit = duration_request(&state, "held", 1_000).await;
    submit["model"] = json!(MODEL);
    let object = submit["input"]["audio"]["object_id"].as_str().unwrap();
    let file = persistence::directory(&state).unwrap().join(object);
    let lane = catalog::lane_id(MODEL, &first(&state));
    let busy = lane_cache(&state.runtime, &lane).lock_owned().await;
    let job = call(&state, "alice", "media.submit", submit).await.unwrap();
    // A folder in its place can't be read on any system, but is there.
    fs::remove_file(&file).unwrap();
    fs::create_dir(&file).unwrap();
    let released = tokio::time::Instant::now();
    drop(busy);
    let status = done(&state, job["job_id"].as_str().unwrap()).await;
    assert_eq!(status["failure"]["code"], "store_failure", "{status}");
    assert_eq!(status["failure"]["class"], "transient");
    assert_eq!(status["failure"]["retry_after_ms"], 1000);
    assert!(released.elapsed() >= Duration::from_secs(3), "{released:?}");
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_upload_of_an_abandoned_rerun_is_deleted_by_the_sweep() {
    let (root, state) = fixture("media-rerun-abandoned", true);
    let params = duration_request(&state, "unused", 1_000).await;
    let object = params["input"]["audio"]["object_id"].as_str().unwrap();
    let file = persistence::directory(&state).unwrap().join(object);
    let claim = persistence::claim_rerun(&state, object).unwrap();
    maintain(&state);
    assert!(file.is_file(), "the rerun still needs it");
    let status = json!({"upload_id":object});
    let status = call(&state, "alice", "media.upload_status", status).await;
    assert_eq!(status.unwrap()["state"], "gone");

    drop(claim);
    maintain(&state);
    assert!(!file.exists());
    let charged: i64 = state
        .store
        .sqlite()
        .with_conn(|c| {
            c.query_row(
                "SELECT count(*) FROM media_objects WHERE state!='gone'",
                [],
                |r| r.get(0),
            )
        })
        .unwrap();
    assert_eq!(charged, 0);
    cleanup(root, state).await;
}
