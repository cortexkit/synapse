use super::*;

#[test]
fn page_read_dialects_preserve_text_and_table_spans() {
    let table = |s: &str| dialect::project(Task::Table, true, s).0;
    assert_eq!(table("<fcel>Zählbar bis<lcel><nl><fcel>Pos.<fcel>Betrag<nl><fcel>1<fcel>888,00 €<nl>"),
        "<table><tr><td colspan=\"2\">Zählbar bis</td></tr><tr><td>Pos.</td><td>Betrag</td></tr><tr><td>1</td><td>888,00 €</td></tr></table>");
    assert_eq!(table("<fcel><3 & 4<lcel><ecel><nl><ucel><xcel><fcel>last"),
        "<table><tr><td colspan=\"2\" rowspan=\"2\">&lt;3 &amp; 4</td><td></td></tr><tr><td>last</td></tr></table>");
    assert_eq!(table("<fcel>left<lcel><nl><fcel>still here<ucel><nl><xcel>stray"),
        "<table><tr><td>left</td><td></td></tr><tr><td>still here</td><td></td></tr><tr><td>stray</td></tr></table>");
    let html = "<table><tr><td colspan=\"2\">13.7</td></tr></table>";
    assert_eq!(
        dialect::project(Task::Table, false, html),
        (html.into(), false)
    );
    for wrapper in ["$x+1$", "$$x+1$$", r"\(x+1\)", r"\[x+1\]"] {
        assert_eq!(
            dialect::project(Task::Formula, false, wrapper),
            ("x+1".into(), false)
        );
    }
    assert_eq!(
        dialect::project(Task::Text, false, "\nKasım 2025\n\n1.365,00\n"),
        ("Kasım 2025\n\n1.365,00".into(), false)
    );
    for text in ["  \n", " [Non-Text]\n"] {
        assert_eq!(
            dialect::project(Task::Text, true, text),
            (String::new(), true)
        );
    }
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
    use crate::{
        catalog_lane_tests::install_record, catalog_runtime_tests::isolated_catalog_state,
        tests::response_result,
    };
    let (root, state) = isolated_catalog_state("page-preview", false);
    let platform = synapse_core::Platform::current();
    let backend = if platform == synapse_core::Platform::MacOs {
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
    install_record(&state, entry, backend);
    let id = entry.backend(backend).unwrap().lane_id(&entry.id);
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
        assert_eq!(rows.len(), if include_preview { 2 } else { 0 });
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
