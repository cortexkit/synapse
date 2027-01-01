use super::*;

#[cfg(unix)]
mod mock;

fn installed_page(label: &str) -> (PathBuf, Arc<ModuleState>, &'static str) {
    let (root, state) = crate::catalog_runtime_tests::isolated_catalog_state(label, false);
    let backend = if synapse_core::Platform::current() == synapse_core::Platform::MacOs {
        "metal"
    } else {
        "vulkan"
    };
    state.runtime.backends.set_runnable([backend]);
    let entry = state
        .runtime
        .release_catalog
        .entry("paddleocr-vl-1.8")
        .unwrap();
    crate::catalog_lane_tests::install_record(&state, entry, backend);
    (root, state, backend)
}

#[test]
fn page_read_dialects_preserve_text_and_table_spans() {
    let table = |s: &str| dialect::project(Task::Table, s).0;
    assert_eq!(table("<fcel>Zählbar bis<lcel><nl><fcel>Pos.<fcel>Betrag<nl><fcel>1<fcel>888,00 €<nl>"),
        "<table><tr><td colspan=\"2\">Zählbar bis</td></tr><tr><td>Pos.</td><td>Betrag</td></tr><tr><td>1</td><td>888,00 €</td></tr></table>");
    assert_eq!(table("<fcel><3 & 4<lcel><ecel><nl><ucel><xcel><fcel>last"),
        "<table><tr><td colspan=\"2\" rowspan=\"2\">&lt;3 &amp; 4</td><td></td></tr><tr><td>last</td></tr></table>");
    assert_eq!(table("<fcel>left<lcel><nl><fcel>still here<ucel><nl><xcel>stray"),
        "<table><tr><td>left</td><td></td></tr><tr><td>still here</td><td></td></tr><tr><td>stray</td></tr></table>");
    for wrapper in ["$x+1$", "$$x+1$$", r"\(x+1\)", r"\[x+1\]"] {
        assert_eq!(
            dialect::project(Task::Formula, wrapper),
            ("x+1".into(), false)
        );
    }
    assert_eq!(
        dialect::project(Task::Text, "\nKasım 2025\n\n1.365,00\n"),
        ("Kasım 2025\n\n1.365,00".into(), false)
    );
    assert_eq!(dialect::project(Task::Text, "  \n"), (String::new(), true));
}

#[test]
fn page_read_request_refusals() {
    let decode = |mime: &str, data: String| {
        Picture {
            mime: mime.into(),
            data,
        }
        .decode()
        .unwrap_err()
    };
    assert_eq!(
        decode("image/gif", String::new()).details.unwrap()["reason"],
        "image_type"
    );
    assert_eq!(
        decode("image/png", "@!".into()).details.unwrap()["reason"],
        "image_unreadable"
    );
    assert_eq!(
        decode("image/jpeg", STANDARD.encode(b"\x89PNG\r\n\x1a\n"))
            .details
            .unwrap()["reason"],
        "image_type"
    );
    let error = decode(
        "image/png",
        STANDARD.encode(vec![0; PAGE_MAX_IMAGE_BYTES + 1]),
    );
    assert_eq!(error.code, "request_too_large");
    assert_eq!(
        error.details.unwrap(),
        json!({"max_bytes": PAGE_MAX_IMAGE_BYTES, "bytes": PAGE_MAX_IMAGE_BYTES + 1})
    );
    let pixels = worker_error(
        worker_host::WorkerHostError::WorkerErr {
            code: ERR_PAGE_IMAGE_PIXELS.into(),
            msg: "50005000".into(),
        },
        "paddleocr-vl-1.8-metal",
    );
    assert_eq!(pixels.code, "request_too_large");
    assert_eq!(
        pixels.details.unwrap(),
        json!({"max_pixels": PAGE_MAX_IMAGE_PIXELS, "pixels": 50_005_000})
    );
    assert!(serde_json::from_value::<Params>(
        json!({"image":{"mime":"image/png","data":""},"unrecognized":true})
    )
    .is_ok());
    assert!(serde_json::from_value::<Params>(
        json!({"image":{"mime":"image/png","data":""},"task":"translate"})
    )
    .is_err());
}

#[tokio::test]
async fn page_read_preview_filter_hides_even_installed_models() {
    use crate::tests::response_result;
    let (root, mut state, backend) = installed_page("page-preview");
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    let mut preview = runtime
        .release_catalog
        .entry("paddleocr-vl-1.8")
        .unwrap()
        .clone();
    preview.preview = true;
    let id = preview.backend(backend).unwrap().lane_id(&preview.id);
    runtime.release_catalog.models = vec![preview];
    for include_preview in [false, true] {
        let catalog = response_result(
            models_catalog(
                state.clone(),
                json!({"task":"read_page", "include_preview":include_preview}),
            )
            .await,
            "models.catalog",
        );
        let rows = catalog["models"].as_array().unwrap();
        assert_eq!(rows.len(), usize::from(include_preview));
        if include_preview {
            assert!(rows.iter().all(|row| row["preview"] == true));
        }
        let list = response_result(
            models_list_with_params(&state, json!({"include_preview":include_preview})),
            "models.list",
        );
        let lane = list["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["model_id"] == id);
        assert_eq!(lane.is_some(), include_preview);
        if let Some(lane) = lane {
            assert_eq!(lane["default_for_task"], "read_page");
        }
    }
    drop(state);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn page_read_keeps_existing_install_and_self_check_keys() {
    let (root, state) =
        crate::catalog_runtime_tests::isolated_catalog_state("page-identity", false);
    let entry = state
        .runtime
        .release_catalog
        .entry("paddleocr-vl-1.8")
        .unwrap();
    // Pin the installed manifest and the existing self-check IDs for a fixed
    // OS build with no reported GPU driver.
    assert_eq!(
        entry.manifest_digest(),
        "b6d972d9974d76cce738ad9646b6180f6e07a498f7fcdc51d82055bb2c9b2b48"
    );
    for (backend, expected) in [
        (
            "metal",
            "3ec2083fb165e22b19b951616065fabff985678689118eaf81d37f049b6b4838",
        ),
        (
            "vulkan",
            "d1c9b500b529023b88b469bff7a40a892b246cb116dcb2c20ea274e49f63f0e5",
        ),
    ] {
        let (id, _) = self_check_key(&state, entry, entry.backend(backend).unwrap()).unwrap();
        assert_eq!(id, expected, "{backend}");
    }
    drop(state);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn page_read_without_its_program_is_not_runnable_and_says_why() {
    use crate::tests::response_result;
    let (root, state, backend) = installed_page("page-no-program");
    state.runtime.backends.set_page_program_missing();
    let reply = models_catalog(state.clone(), json!({})).await;
    let catalog = response_result(reply, "models.catalog");
    let model = |id: &str| {
        let rows = catalog["models"].as_array().unwrap();
        let row = rows.iter().find(|row| row["id"] == id).unwrap();
        let backends = row["backends"].as_array().unwrap();
        let lane = backends.iter().find(|row| row["backend"] == backend);
        (row.clone(), lane.unwrap().clone())
    };
    let (row, lane) = model("paddleocr-vl-1.8");
    assert_eq!(lane["runnable"], false);
    assert_eq!(lane["reason"], "worker_missing");
    assert_eq!(row["causes"][0]["code"], "engine_part_missing");
    let (_, lane) = model("gte-modernbert-base");
    assert_ne!(lane["reason"], "worker_missing");
    drop(state);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn page_read_catalog_speed_is_published_once_after_a_pass() {
    use crate::tests::response_result;
    let (root, state, backend) = installed_page("page-catalog-speed");
    let entry = state
        .runtime
        .release_catalog
        .entry("paddleocr-vl-1.8")
        .unwrap();
    let backend = entry.backend(backend).unwrap();
    let (id, key) = self_check_key(&state, entry, backend).unwrap();
    let generation = catalog_check_generation(&state, &id, &key).unwrap();
    let model_changes = || {
        state
            .store
            .sqlite()
            .with_conn(|conn| {
                conn.query_row(
                    "SELECT count(*) FROM event_outbox WHERE subject=?1",
                    [store::MODELS_CHANGED_SUBJECT],
                    |row| row.get::<_, i64>(0),
                )
            })
            .unwrap()
    };
    let mut before_write = model_changes();
    for passed in [false, true] {
        if passed {
            assert!(catalog_complete_check(&state, &id, generation, "passed", None).unwrap());
            assert_eq!(seconds_per_table(&state, entry, backend).unwrap(), None);
            before_write = model_changes();
        }
        speed::record_speed(&state, &id, generation, Duration::ZERO).unwrap();
        speed::record_speed(&state, &id, generation, Duration::from_secs(8)).unwrap();
        assert_eq!(model_changes(), before_write + i64::from(passed));

        let catalog = response_result(
            models_catalog(state.clone(), json!({"task":"read_page"})).await,
            "models.catalog",
        );
        let model = &catalog["models"][0];
        assert_eq!(model["default_for_task"], true);
        assert!(model.get("preview").is_none());
        let lane = model["backends"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["backend"] == backend.backend)
            .unwrap();
        for row in [model, lane] {
            assert_eq!(
                row.get("seconds_per_table"),
                passed.then(|| json!(0.1)).as_ref()
            );
        }
    }
    let list = response_result(models_list_with_params(&state, json!({})), "models.list");
    let lane = list["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["model_id"] == backend.lane_id(&entry.id))
        .unwrap();
    assert_eq!(lane["default_for_task"], "read_page");
    assert!(lane.get("seconds_per_table").is_none());
    drop(state);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn page_read_a_failed_check_is_not_repeated_in_the_background() {
    let (root, state, backend) = installed_page("page-failed-check");
    let entry = state
        .runtime
        .release_catalog
        .entry("paddleocr-vl-1.8")
        .unwrap();
    let backend = entry.backend(backend).unwrap();
    let open = || {
        catalog_runtime::catalog_lanes_needing_revalidation(&state)
            .unwrap()
            .len()
    };
    assert_eq!(open(), 1);
    let (id, key) = self_check_key(&state, entry, backend).unwrap();
    let generation = catalog_check_generation(&state, &id, &key).unwrap();
    let reason = Some("numerical_mismatch");
    assert!(catalog_complete_check(&state, &id, generation, "failed", reason).unwrap());
    assert_eq!(open(), 0);
    drop(state);
    std::fs::remove_dir_all(root).unwrap();
}
