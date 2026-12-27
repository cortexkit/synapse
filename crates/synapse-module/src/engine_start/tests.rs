use super::*;
use crate::detection_tests::ack;
#[cfg(not(target_os = "macos"))]
use crate::detection_tests::isolated_test;

/// The daemon drops a health summary that breaks any of these rules.
fn assert_plain_sentence(sentence: &str) {
    assert!(sentence.chars().count() <= 200, "too long: {sentence}");
    assert!(
        !sentence.contains(['{', '[']) && !sentence.chars().any(char::is_control),
        "{sentence}"
    );
    if sentence.contains('`') {
        assert!(sentence.ends_with("`ck upgrade`."), "{sentence}");
    }
}

fn managed_startup() -> Startup {
    let startup = Startup::default();
    let mut ack = ack(None);
    ack.subc_capabilities.push(CONFIG_GATE_CAPABILITY.into());
    assert!(startup.ack.set(ack).is_ok());
    startup
}

#[test]
fn a_failed_start_gives_its_reason_in_one_plain_sentence() {
    const FULL: &str =
        "The Local AI Engine can't start because the disk is full. It tries again by itself.";
    // 28 is the code of a full disk on macOS and Linux, 112 on Windows. Spelled
    // out, because other systems word the same code differently.
    for error in [
        ModuleError::Store(SynapseStoreError::Store(
            cortexkit_store::StoreError::StorageFull("no room".into()),
        )),
        ModuleError::Store(SynapseStoreError::Store(
            cortexkit_store::StoreError::Backend("database or disk is full".into()),
        )),
        ModuleError::StartStep {
            reason: "its folder for recordings can't be used",
            error: "No space left on device (os error 28)".into(),
        },
        ModuleError::Config(
            "singleton lease io: There is not enough space on the disk. (os error 112)".into(),
        ),
    ] {
        let (sentence, retries, cause) = describe(&error, None);
        assert_eq!((sentence, retries), (FULL.into(), true), "{error}");
        crate::cause_baseline_tests::assert_causes(&json!({"causes":[cause]}), &["disk_full"]);
    }
    assert_plain_sentence(FULL);

    let (sentence, curable, cause) = describe(
        &ModuleError::Store(SynapseStoreError::SchemaAheadOfBinary {
            recorded: 99,
            chain_max: 1,
        }),
        None,
    );
    assert_plain_sentence(&sentence);
    assert!(sentence.ends_with("Run `ck upgrade`."), "{sentence}");
    assert!(!curable, "waiting can't make this program newer");
    crate::cause_baseline_tests::assert_causes(
        &json!({"causes":[cause]}),
        &["data_from_newer_version"],
    );

    let mut others = BTreeSet::new();
    let errors = [
        ModuleError::Engine("panicked at {\"a\":[1]}\n`x`".into()),
        ModuleError::SingletonHeld("held".into()),
        ModuleError::Store(SynapseStoreError::Decode("{bad}".into())),
        ModuleError::Store(SynapseStoreError::Store(
            cortexkit_store::StoreError::Lease(cortexkit_lease::LeaseError::Held {
                key: LeaseKey::new("synapse", "sqlite", "default"),
            }),
        )),
        ModuleError::StartStep {
            reason: "the operating system didn't say in time what kind of computer this is",
            error: "machine identity probe `sw_vers` timed out".into(),
        },
    ];
    for (error, code) in errors.into_iter().zip([
        "could_not_start",
        "data_in_use",
        "data_unusable",
        "data_in_use",
        "could_not_start",
    ]) {
        let (sentence, curable, cause) = describe(&error, None);
        assert_plain_sentence(&sentence);
        assert!(curable, "{error}");
        crate::cause_baseline_tests::assert_causes(&json!({"causes":[cause]}), &[code]);
        others.insert(sentence);
    }
    assert_eq!(others.len(), 5, "each cause has its own words: {others:?}");
}

#[test]
fn start_reports_the_folder_that_cannot_be_used() {
    let errors = [
        (
            ModuleError::Cache(ModelCacheError::Io {
                action: "open cache",
                path: "test-model-folder".into(),
                source: std::io::ErrorKind::PermissionDenied.into(),
            }),
            "models_folder_unusable",
        ),
        (
            ModuleError::StartStep {
                reason: RECORDINGS_FOLDER_REASON,
                error: "permission denied".into(),
            },
            "recordings_folder_unusable",
        ),
    ];
    for (error, code) in errors {
        let startup = managed_startup();
        startup.failed(&error, None).unwrap();
        let refusal = startup.refusal();
        crate::cause_baseline_tests::assert_causes(refusal.detail.as_ref().unwrap(), &[code]);
    }
}

#[test]
fn unreplaced_damage_has_its_own_start_sentences() {
    for (error, reason) in [
        (
            SynapseStoreError::ReplaceDamaged("file is in use".into()),
            "its database is damaged and can't be replaced",
        ),
        (
            SynapseStoreError::Store(cortexkit_store::StoreError::Damaged(
                "malformed [page]".into(),
            )),
            "its database is damaged",
        ),
    ] {
        let (sentence, retries, cause) = describe(&ModuleError::Store(error), None);
        assert_eq!(sentence, format!("The Local AI Engine can't start because {reason}. It tries again by itself; its log has the details."));
        assert_plain_sentence(&sentence);
        assert!(retries);
        crate::cause_baseline_tests::assert_causes(&json!({"causes":[cause]}), &["data_unusable"]);
    }
}

#[tokio::test(start_paused = true)]
async fn refusals_follow_the_attempts_and_a_newer_store_is_never_retried() {
    let detail = |startup: &Startup| match startup.refusal().request() {
        HandlerOutcome::ErrorWithDetail {
            code,
            message,
            detail,
        } => (code, message, detail),
        HandlerOutcome::Error { code, message } => (code, message, Value::Null),
        other => panic!("expected a refusal, got {other:?}"),
    };
    let startup = managed_startup();
    assert_eq!(detail(&startup).0, WARMING);
    assert_eq!(startup.health().report().status, HealthStatus::Ok);

    let full = ModuleError::Config("write (os error 28)".into());
    assert!(startup.failed(&full, None).is_some());
    let (code, message, refusal) = detail(&startup);
    assert_eq!(code, START_FAILED);
    crate::cause_baseline_tests::assert_causes(&refusal, &["disk_full"]);
    let (health, causes) = startup.health().into_parts();
    let causes = json!({"causes": causes.unwrap()});
    crate::cause_baseline_tests::assert_causes(&causes, &["disk_full"]);
    assert_eq!(health.status, HealthStatus::Failing);
    assert_eq!(health.summary.as_deref(), Some(message.as_str()));
    crate::cause_baseline_tests::assert_sample(
        "start-disk-full",
        "embed.query",
        json!({"text":"hello"}),
        json!({"code":code,"message":message,"detail":refusal}),
    );
    crate::cause_baseline_tests::assert_reply(
        "start-disk-full",
        json!({"code":code,"message":message,"detail":refusal,"health":health}),
    );

    // Close to the next attempt and during it the caller may simply ask again,
    // while health keeps the reason until an attempt succeeds.
    tokio::time::advance(Duration::from_secs(28)).await;
    assert_eq!(detail(&startup).0, WARMING);
    startup.trying_again();
    assert_eq!(detail(&startup).0, WARMING);
    assert_eq!(
        startup.health().report().summary.as_deref(),
        Some(message.as_str())
    );

    let closed = cortexkit_store::StoreError::Backend("unable to open database file".into());
    let closed = ModuleError::Store(SynapseStoreError::Store(closed));
    assert!(startup.failed(&closed, None).is_some());
    crate::cause_baseline_tests::assert_causes(
        &detail(&startup).2,
        &["data_unusable", "database_unavailable"],
    );

    let newer = ModuleError::Store(SynapseStoreError::SchemaAheadOfBinary {
        recorded: 99,
        chain_max: 1,
    });
    assert!(startup.failed(&newer, None).is_none());
    let permanent = detail(&startup).2;
    assert_eq!(permanent["class"], "permanent");
    assert!(permanent.get("retry_after_ms").is_none());
    crate::cause_baseline_tests::assert_causes(&permanent, &["data_from_newer_version"]);
    startup.ready();
    assert_eq!(startup.health().report().status, HealthStatus::Ok);
}

#[cfg(not(target_os = "macos"))]
#[test]
fn a_failed_start_accepts_the_settings_and_cures_itself() {
    isolated_test("engine_start::tests::self_curing_start_fixture", &[]);
}

#[cfg(not(target_os = "macos"))]
#[tokio::test(start_paused = true)]
#[ignore = "executed in an isolated process with its own model cache"]
async fn self_curing_start_fixture() {
    use subc_client_rs::config::ConfigStatus;

    let root = tempfile::tempdir().unwrap();
    env::set_var("CORTEXKIT_MODEL_CACHE", root.path().join("cache"));
    let data = root.path().join("data");
    fs::create_dir_all(&data).unwrap();
    // A file where the folder for recordings belongs fails one of the last
    // steps, after the store was opened, migrated and written.
    let obstacle = data.join("media-audio");
    fs::write(&obstacle, "in the way").unwrap();

    let descriptor = StorageDescriptor {
        module_id: "synapse-test".into(),
        storage_namespace: "default".into(),
        isolation: Isolation::Module,
        backend: StorageBackend::Sqlite {
            path: data.join("store.db").to_string_lossy().into(),
        },
    };
    let mut ack = ack(Some(serde_json::to_value(descriptor).unwrap()));
    ack.subc_capabilities.push(CONFIG_GATE_CAPABILITY.into());
    let handler = SynapseHandler::new("synapse-test".into());
    handler.on_hello_ack(&ack).await;
    let view = ConfigView::new(
        0,
        settings::schema().defaults(),
        BTreeMap::new(),
        vec![],
        ConfigStatus::Unstamped,
    );
    handler.config_apply(view.clone()).await.unwrap();

    while handler.health_answer().await.report().status == HealthStatus::Ok {
        assert!(
            handler.state().is_none(),
            "the obstacle must fail the start"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let summary = handler
        .health_answer()
        .await
        .report()
        .summary
        .clone()
        .unwrap();
    assert!(
        summary.contains("its folder for recordings can't be used"),
        "{summary}"
    );
    // Settings delivered again are still right, and don't start a second loop.
    handler.config_apply(view).await.unwrap();
    // More than one attempt can fail before the cause is gone.
    tokio::time::sleep(RETRY_EVERY + Duration::from_secs(1)).await;
    let failed = handler.inner.initialize_count.load(Ordering::SeqCst);
    assert!(failed >= 2, "{failed}");
    assert!(handler.state().is_none());

    fs::remove_file(&obstacle).unwrap();
    // This is what the event publisher waits for.
    handler.inner.startup.settled().await.unwrap();
    let state = handler.state().expect("the engine started");
    let attempts = handler.inner.initialize_count.load(Ordering::SeqCst);
    assert_eq!(state.module_generation, attempts as u64);
    let health = handler.health_answer().await.into_parts().0;
    assert_eq!(health.status, HealthStatus::Ok);
    assert!(health.metrics.is_some());
    tokio::time::sleep(RETRY_EVERY * 3).await;
    assert_eq!(
        handler.inner.initialize_count.load(Ordering::SeqCst),
        attempts,
        "a started engine must not start again"
    );
}
