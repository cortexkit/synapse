//! Jobs whose outcome the store or the disk refuses at first.
use super::*;

/// Refuses every change of a speech job's state, as a full disk does.
fn refuse_job_updates(state: &ModuleState, refuse: bool) {
    let sql = if refuse {
        "CREATE TRIGGER disk_full BEFORE UPDATE ON media_jobs \
         BEGIN SELECT RAISE(ABORT,'database or disk is full'); END;"
    } else {
        "DROP TRIGGER disk_full;"
    };
    state
        .store
        .sqlite()
        .with_conn(|c| c.execute_batch(sql))
        .unwrap();
}

async fn until_unwritten(state: &ModuleState) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while state.runtime.media.unwritten.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the refused outcome must be kept");
}

#[tokio::test]
async fn media_outcome_the_store_refuses_is_written_by_the_next_maintenance() {
    let (root, state) = fixture("media-unwritten", true);
    // The disk fills up while the recording is transcribed.
    let task_state = Arc::downgrade(&state);
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        refuse_job_updates(&task_state.upgrade().unwrap(), true);
        Ok(json!({"text":"kept","words":[],"no_speech":false}))
    }));
    let id = call(&state, "alice", "media.submit", request("late"))
        .await
        .unwrap()["job_id"]
        .clone();
    until_unwritten(&state).await;
    let status = json!({"job_id":id});
    let read = call(&state, "alice", "media.status", status.clone()).await;
    assert_eq!(read.unwrap()["status"], "running");
    maintain(&state);
    assert_eq!(state.runtime.media.unwritten.lock().unwrap().len(), 1);

    refuse_job_updates(&state, false);
    maintain(&state);
    assert!(state.runtime.media.unwritten.lock().unwrap().is_empty());
    let result = call(&state, "alice", "media.result", status).await.unwrap();
    assert_eq!(result["text"], "kept");
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_job_the_store_refuses_to_start_ends_as_failed() {
    let (root, state) = fixture("media-unstarted", true);
    refuse_job_updates(&state, true);
    let id = call(&state, "alice", "media.submit", request("unstarted"))
        .await
        .unwrap()["job_id"]
        .clone();
    until_unwritten(&state).await;
    refuse_job_updates(&state, false);
    maintain(&state);
    let status = call(&state, "alice", "media.status", json!({"job_id":id}))
        .await
        .unwrap();
    assert_eq!(status["status"], "failed");
    assert_eq!(status["failure"]["code"], "store_failure");
    assert_eq!(status["failure"]["class"], "transient");
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_job_whose_result_file_cannot_be_written_ends_as_failed() {
    let (root, state) = fixture("media-result-unwritable", true);
    let folder = persistence::directory(&state).unwrap();
    // A file in place of the folder refuses the result on every system.
    let task_folder = folder.clone();
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        fs::remove_dir_all(&task_folder).unwrap();
        fs::write(&task_folder, b"").unwrap();
        Ok(json!({"text":"lost","words":[],"no_speech":false}))
    }));
    let id = call(&state, "alice", "media.submit", request("unwritable"))
        .await
        .unwrap()["job_id"]
        .clone();
    let status = done(&state, id.as_str().unwrap()).await;
    assert_eq!(status["status"], "failed");
    assert_eq!(status["failure"]["code"], "store_failure");
    assert_eq!(status["failure"]["class"], "transient");
    let message = status["failure"]["message"].as_str().unwrap();
    assert!(message.contains("disk is full"), "{message}");
    cleanup(root, state).await;
}
