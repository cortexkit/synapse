use super::*;
use subc_client_rs::config::{ConfigLayer, ConfigLayerSnapshot, ConfigStatus};

const LIVE_CONFIG: &str = r#"{"microllm_max_tokens": 512, "preload_models": []}"#;

fn request(contents: Option<&str>, base: Option<ConfigView>) -> ConfigReviewRequest {
    ConfigReviewRequest::new(
        base.as_ref().map_or(0, |view| view.generation),
        vec![ConfigLayerSnapshot::file(
            DEFAULT_MODULE_ID,
            ConfigLayer::User,
            "/config/cortexkit/synapse.jsonc",
            contents.map(|s| s.as_bytes().to_vec()),
        )],
        base,
    )
}

fn effective(request: &ConfigReviewRequest) -> ConfigView {
    let layers = review_layers(request).unwrap();
    let tuple = schema()
        .review_tuple(&layers, &ValidationContext::new(DEFAULT_MODULE_ID, None))
        .unwrap();
    ConfigView::new(
        0,
        tuple.effective,
        tuple.sources,
        vec![],
        ConfigStatus::Unstamped,
    )
}

#[test]
fn settings_schema_is_valid_and_matches_manifest() {
    let declared = declaration(DEFAULT_MODULE_ID);
    let checked = Schema::new(declared.schema).expect("valid daemon settings schema");
    let manifest = manifest(DEFAULT_MODULE_ID);
    let schema = manifest.provides.iter().find_map(|role| match role {
        ProviderRole::ManagementSurface { config_schema, .. } => Some(config_schema),
        _ => None,
    });
    assert_eq!(schema, Some(checked.normalized()));
    assert!(checked.normalized()["properties"].get("knob").is_none());
    // The model load timeout was the only setting here, and nothing read it.
    assert!(checked.normalized()["properties"].get("worker").is_none());
    assert!(declared.project_dirs.is_empty());
    assert!(Path::new(&declared.user_file).ends_with(Path::new("cortexkit").join("synapse.jsonc")));
}

#[test]
fn platform_only_settings_carry_their_marks() {
    let properties = &schema().normalized()["properties"];
    assert_eq!(properties["ane_direct"]["x-ck-platforms"], json!(["macos"]));
    assert_eq!(
        properties["pause_on_battery"]["x-ck-platforms"],
        json!(["linux", "windows"])
    );
    assert_eq!(
        properties["certify_observation"]["x-ck-hidden"],
        json!(true)
    );
}

#[test]
fn settings_documentation_covers_schema() {
    let page = include_str!("../../../../docs/module/synapse.md");
    let coverage = subc_config::settings_coverage(schema().normalized(), page)
        .expect("settings coverage requires an object schema");
    assert!(coverage.section_found, "missing ## Settings section");
    assert!(
        coverage.missing.is_empty() && coverage.unknown.is_empty() && coverage.duplicate.is_empty(),
        "settings headings: missing {:?}, unknown {:?}, duplicate {:?}",
        coverage.missing,
        coverage.unknown,
        coverage.duplicate,
    );
}

#[test]
fn every_declared_setting_has_a_title() {
    // The desktop labels each field with its title and shows the raw key
    // when one is missing, so walk every property, nested and array items too.
    fn walk(path: &str, schema: &Value, missing: &mut Vec<String>) {
        if schema["title"].as_str().is_none_or(str::is_empty) {
            missing.push(path.to_string());
        }
        if let Some(properties) = schema["properties"].as_object() {
            for (key, child) in properties {
                walk(&format!("{path}/{key}"), child, missing);
            }
        }
        if schema["items"].is_object() {
            walk(&format!("{path}[]"), &schema["items"], missing);
        }
    }
    let mut missing = Vec::new();
    walk("", schema().normalized(), &mut missing);
    assert!(missing.is_empty(), "settings without a title: {missing:?}");
    assert_eq!(schema().normalized()["title"], "Local AI Engine");
}

#[test]
fn every_setting_says_whether_its_change_asks_for_confirmation() {
    let undecided = schema().settings_without_classification();
    assert!(undecided.is_empty(), "undecided: {undecided:?}");
    // These name an address, or programs to run. Certification observations
    // disclose what the engine hears.
    let mut guarded = vec![];
    for (name, setting) in schema().normalized()["properties"].as_object().unwrap() {
        if setting["x-ck-guards"] == true {
            guarded.push(name.as_str());
        }
    }
    guarded.sort_unstable();
    assert_eq!(
        guarded,
        ["certify_observation", "hf_endpoint", "preload_models"]
    );
}

#[test]
fn settings_review_accepts_live_file_and_decodes_to_legacy_config() {
    // The live file sets exactly the default values. The daemon still needs
    // rows for both keys because their sources change from default to user.
    let base = effective(&request(None, None));
    let request = request(Some(LIVE_CONFIG), Some(base));
    let view = effective(&request);
    let reply = review(DEFAULT_MODULE_ID, request);
    assert!(reply.refusals.is_empty(), "{:?}", reply.refusals);
    assert_eq!(
        reply
            .fields
            .iter()
            .map(|row| row.path.as_str())
            .collect::<Vec<_>>(),
        ["/microllm_max_tokens", "/preload_models"]
    );
    assert!(reply
        .fields
        .iter()
        .all(|row| row.old_source == Layer::Default
            && row.new_source == Layer::User
            && row.apply == ApplyKind::ModuleRestart));
    assert_eq!(
        decode_config(view.effective, "managed settings").unwrap(),
        parse_module_config_json(LIVE_CONFIG, "legacy settings").unwrap(),
    );
}

#[test]
fn settings_without_user_file_review_to_startup_defaults() {
    for missing in [Some("{}"), None] {
        let request = request(missing, None);
        let view = effective(&request);
        let reply = review(DEFAULT_MODULE_ID, request);
        assert!(reply.refusals.is_empty(), "{:?}", reply.refusals);
        assert_eq!(reply.fields.len(), view.sources.len());
        assert!(reply
            .fields
            .iter()
            .all(|row| row.new_source == Layer::Default));
        assert_eq!(
            decode_config(view.effective, "managed settings").unwrap(),
            ModuleConfig::default()
        );
    }
}

#[test]
fn settings_review_names_each_retired_key() {
    let retired = [
        ("alias_admin_enabled", "alias_admin_enabled was removed (found 'alias_admin_enabled'); aliases are no longer supported"),
        ("grammar_enabled", "grammar_enabled was removed; owned decode serving was retired"),
        ("sidecar_spec", "sidecar_spec was removed; owned decode serving was retired"),
        ("decode_chain_k", "decode_chain_k was removed; owned decode serving was retired"),
        ("remote_providers", "remote_providers were removed; modules should call providers directly"),
    ];
    for (key, reason) in retired {
        let input = format!(r#"{{"{key}":false}}"#);
        let reply = review(DEFAULT_MODULE_ID, request(Some(&input), None));
        assert!(reply.fields.is_empty());
        assert_eq!(reply.refusals.len(), 1);
        assert_eq!(reply.refusals[0].paths, [format!("/{key}")]);
        assert_eq!(reply.refusals[0].reasons, [reason]);
    }
}

#[test]
fn retired_knob_is_refused_by_file_loader_and_managed_review() {
    let input = r#"{"knob":"balanced"}"#;
    let reason =
        "knob was removed; embed and rerank requests without a model use the catalog default";
    let (root, _) = crate::tests::test_storage_descriptor("retired-knob-config");
    let path = root.join("synapse.jsonc");
    fs::create_dir_all(&root).unwrap();
    fs::write(&path, input).unwrap();
    let error = load_config_file(&path).expect_err("the former default must also be refused");
    fs::remove_dir_all(root).unwrap();
    assert_eq!(error.to_string(), format!("config: {reason}"));

    let reply = review(DEFAULT_MODULE_ID, request(Some(input), None));
    assert!(reply.fields.is_empty());
    assert_eq!(reply.refusals.len(), 1);
    assert_eq!(reply.refusals[0].code, "value_invalid");
    assert_eq!(reply.refusals[0].paths, ["/knob"]);
    assert_eq!(reply.refusals[0].reasons, [reason]);
}

#[test]
fn settings_review_names_bad_type() {
    let request = request(Some(r#"{"inline":{"deadline_ms":"fast"}}"#), None);
    let reply = review(DEFAULT_MODULE_ID, request);
    assert!(reply.fields.is_empty());
    assert_eq!(reply.refusals.len(), 1);
    assert_eq!(reply.refusals[0].code, "value_invalid");
    assert_eq!(reply.refusals[0].paths, ["/inline/deadline_ms"]);
    assert!(reply.refusals[0].reasons[0].contains("deadline_ms"));
}

#[test]
fn a_request_cannot_be_allowed_more_items_than_a_worker_takes() {
    for (items, accepted) in [(256, true), (257, false)] {
        let input = json!({"inline": {"max_items": items}}).to_string();
        let reply = review(DEFAULT_MODULE_ID, request(Some(&input), None));
        assert_eq!(reply.refusals.is_empty(), accepted, "{items}");
        if !accepted {
            assert_eq!(reply.refusals[0].code, "value_invalid");
            assert_eq!(reply.refusals[0].paths, ["/inline/max_items"]);
        }
        // Daemons without managed settings read the file directly.
        assert_eq!(parse_module_config_json(&input, "test").is_ok(), accepted);
    }
}

#[test]
fn settings_preload_defaults_are_not_inserted_and_task_aliases_are_refused() {
    let mut user = json!({"preload_models":[{
        "engine":"llama", "model_id":"llama-generate",
        "model_path":"model", "tokenizer_path":"tokenizer"
    }]});
    let good = request(Some(&user.to_string()), None);
    let view = effective(&good);
    assert_eq!(view.effective["preload_models"], user["preload_models"]);
    let reply = review(DEFAULT_MODULE_ID, good);
    assert!(reply.refusals.is_empty(), "{:?}", reply.refusals);

    for alias in ["kind", "capability"] {
        user["preload_models"][0][alias] = json!("generate");
        let refuse = review(DEFAULT_MODULE_ID, request(Some(&user.to_string()), None));
        assert_eq!(
            refuse.refusals[0].paths,
            [format!("/preload_models/0/{alias}")]
        );
        user["preload_models"][0]
            .as_object_mut()
            .unwrap()
            .remove(alias);
    }
}

#[test]
fn only_a_live_setting_changes_without_a_restart() {
    let old = json!({"microllm_max_tokens": 64, "speech": {"keep_loaded": false}});
    let new = json!({"microllm_max_tokens": 64, "speech": {"keep_loaded": true}});
    assert!(restart_required(&old, &new).is_empty());
    let on_battery = json!({"microllm_max_tokens": 64, "pause_on_battery": false});
    assert!(restart_required(&old, &on_battery).is_empty());
    let both = json!({"microllm_max_tokens": 65, "speech": {"keep_loaded": true}});
    assert_eq!(
        restart_required(&old, &both),
        ["/microllm_max_tokens: setting requires a Synapse restart"]
    );
}
