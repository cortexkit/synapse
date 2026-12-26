//! Where a finished job's result lives, and how it goes away again.
use super::*;

const SPOKEN: &str = "nobody but me may read this sentence";

fn speak(state: &ModuleState, text: String) {
    *state.runtime.media.runner.lock().unwrap() = Some(Arc::new(move |_, _| {
        Ok(json!({"text":text,"words":[],"no_speech":false}))
    }));
}

async fn finished_job(state: &Arc<ModuleState>, name: &str) -> String {
    let job = call(state, "alice", "media.submit", request(name))
        .await
        .unwrap();
    let id = job["job_id"].as_str().unwrap().to_owned();
    assert_eq!(done(state, &id).await["status"], "done");
    id
}

fn result_files(state: &ModuleState) -> Vec<PathBuf> {
    fs::read_dir(persistence::directory(state).unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let name = path.file_name().unwrap().to_string_lossy();
            name.starts_with("result-") && name.ends_with(".json")
        })
        .collect()
}

fn store_holds(root: &Path, text: &str) -> bool {
    fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("store.db")
                && path.is_file()
        })
        .any(|path| {
            let bytes = fs::read(path).unwrap_or_default();
            bytes.windows(text.len()).any(|w| w == text.as_bytes())
        })
}

#[tokio::test]
async fn media_transcripts_stay_out_of_the_store_and_expire_with_their_job() {
    let (root, state) = fixture("media-result-private", true);
    let start = now_ms();
    *state.runtime.media.clock.lock().unwrap() = Some(start);
    speak(&state, SPOKEN.into());
    let small = finished_job(&state, "small").await;
    let long = format!("{SPOKEN} {}", "x".repeat(cortexkit_role_media::MESSAGE_MAX));
    speak(&state, long);
    let large = finished_job(&state, "large").await;

    let answer = |id: String| {
        let state = state.clone();
        async move { call(&state, "alice", "media.result", json!({"job_id":id})).await }
    };
    assert_eq!(answer(small.clone()).await.unwrap()["text"], SPOKEN);
    let object = answer(large.clone()).await.unwrap()["output_object"].clone();
    let files = result_files(&state);
    assert_eq!(files.len(), 2);
    assert!(files
        .iter()
        .all(|file| String::from_utf8_lossy(&fs::read(file).unwrap()).contains(SPOKEN)));
    #[cfg(unix)]
    for file in &files {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(file).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    let database: String = state
        .store
        .sqlite()
        .with_conn(|c| c.query_row("PRAGMA database_list", [], |r| r.get(2)))
        .unwrap();
    let folder = Path::new(&database).parent().unwrap();
    assert!(folder.join("store.db").is_file());
    assert!(
        !store_holds(folder, SPOKEN),
        "a backup of the store would contain the transcript"
    );

    // Reading the result keeps it, its job and the recording for another hour.
    let later = start + RETENTION_MS - 1;
    *state.runtime.media.clock.lock().unwrap() = Some(later);
    call(
        &state,
        "alice",
        "media.read",
        json!({"object_id":object["object_id"],"offset":0,"length":10}),
    )
    .await
    .unwrap();
    persistence::sweep(&state, start + RETENTION_MS + 1).unwrap();
    assert_eq!(result_files(&state).len(), 1);
    assert!(answer(large.clone()).await.is_ok());
    *state.runtime.media.clock.lock().unwrap() = Some(later + RETENTION_MS + 1);
    for id in [small, large] {
        assert_eq!(answer(id).await.unwrap_err().0["code"], "unknown_job");
    }
    // The calls above only say so; maintenance deletes the files.
    maintain(&state);
    assert!(result_files(&state).is_empty());
    assert_eq!(
        fs::read_dir(persistence::directory(&state).unwrap())
            .unwrap()
            .count(),
        0
    );
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_missing_or_damaged_result_file_is_a_permanent_failure() {
    let (root, state) = fixture("media-result-damaged", true);
    speak(&state, SPOKEN.into());
    for name in ["damaged", "missing"] {
        let id = finished_job(&state, name).await;
        let file = result_files(&state).pop().unwrap();
        if name == "missing" {
            fs::remove_file(&file).unwrap();
        } else {
            // Still a valid answer, so only the hash can tell.
            let changed = fs::read_to_string(&file)
                .unwrap()
                .replace("nobody", "anyone");
            fs::write(&file, changed).unwrap();
        }
        let error = call(&state, "alice", "media.result", json!({"job_id":id}))
            .await
            .unwrap_err();
        assert_eq!(error.0["code"], "store_failure", "{name}");
        assert_eq!(error.0["detail"], json!({"class":"permanent"}), "{name}");
        let message = error.0["message"].as_str().unwrap();
        assert!(message.contains("missing or damaged"), "{message}");
        let _ = fs::remove_file(file);
    }
    cleanup(root, state).await;
}

#[tokio::test]
async fn media_startup_deletes_result_files_that_no_job_refers_to() {
    let (root, state) = fixture("media-result-orphan", true);
    speak(&state, SPOKEN.into());
    let id = finished_job(&state, "kept").await;
    let folder = persistence::directory(&state).unwrap();
    for name in ["result-orphan.json", "result-unfinished.json.tmp"] {
        fs::write(folder.join(name), SPOKEN).unwrap();
    }
    startup(&state).unwrap();
    // The recording and the result of the finished job.
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 2);
    let result = call(&state, "alice", "media.result", json!({"job_id":id}))
        .await
        .unwrap();
    assert_eq!(result["text"], SPOKEN);
    cleanup(root, state).await;
}
