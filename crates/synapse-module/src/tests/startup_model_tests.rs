#![cfg(test)]

use super::*;

fn generation_preload(dir: &Path, id: &str, model: &str) -> Value {
    json!({
        "engine": "llama", "task": "generate", "model_id": id,
        "model_path": dir.join(model), "tokenizer_path": dir.join("tokenizer.json"),
        "worker_bin": dir.join(format!("{id}-worker")),
    })
}

fn config(preloads: Value) -> Result<ModuleConfig, ModuleError> {
    parse_module_config_json(&json!({"preload_models": preloads}).to_string(), "test")
}

#[test]
fn startup_loads_exactly_the_listed_models_whose_files_can_be_used() {
    let (root, descriptor) = test_storage_descriptor("startup-models");
    let store = SynapseStore::open(&descriptor).unwrap();
    make_test_tokenizer(&root, 512);
    fs::write(root.join("model.gguf"), "weights").unwrap();
    fs::write(root.join("drive.gguf"), "weights on another drive").unwrap();
    let catalog = runtime_release_catalog().unwrap();
    let cache = ModelCache::new(root.join("cache"));
    let start = |config: &ModuleConfig| {
        sync_and_load_catalog_models(&store, config, &catalog, &cache)
            .unwrap()
            .into_iter()
            .map(|model| model.model_id)
            .collect::<Vec<_>>()
    };
    let kept = generation_preload(&root, "kept", "model.gguf");
    let removed = generation_preload(&root, "removed", "model.gguf");
    let unplugged = generation_preload(&root, "unplugged", "drive.gguf");

    let before = config(json!([kept, removed, unplugged])).unwrap();
    assert_eq!(start(&before), ["kept", "removed", "unplugged"]);

    // One entry is taken back, and another one's drive isn't connected.
    fs::remove_file(root.join("drive.gguf")).unwrap();
    let after = config(json!([unplugged, kept])).expect("a missing file is not a wrong setting");
    assert_eq!(start(&after), ["kept"]);
    let rows = store.catalog_models().unwrap();
    assert_eq!(
        rows.iter().map(|row| &row.worker_bin).collect::<Vec<_>>(),
        [&Some(root.join("kept-worker"))],
        "no program of another entry may stay registered"
    );

    fs::write(root.join("drive.gguf"), "weights on another drive").unwrap();
    assert_eq!(start(&after), ["kept", "unplugged"]);
    drop(store);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_startup_model_with_a_wrong_entry_is_refused_whatever_the_disk_holds() {
    let entry = |changes: Value| {
        let mut entry = generation_preload(Path::new("missing"), "writer", "model.gguf");
        for (key, value) in changes.as_object().unwrap() {
            entry[key] = value.clone();
        }
        config(json!([entry]))
    };
    entry(json!({})).unwrap();
    for (changes, reason) in [
        (json!({"pooling": "sideways"}), "unsupported pooling"),
        (json!({"engine": "onnx"}), "unsupported engine"),
        (json!({"task": "paint"}), "unsupported model task"),
        (json!({"profile": "nobody.owned-metal"}), "unknown profile"),
        (
            json!({"engine": "owned-metal"}),
            "supports embedding and rerank models only",
        ),
        (
            json!({"model_id": "gte-modernbert-base"}),
            "catalog-reserved id",
        ),
        (
            json!({"task": "embed", "engine": "owned-metal", "pooling": "mean",
                "profile": "gte-modernbert-base.owned-metal"}),
            "disagrees with manifest",
        ),
        (
            json!({"task": "embed", "engine": "owned-metal", "pooling": "cls",
                "profile": "gte-modernbert-base.owned-metal", "artifact_digest": "sha256:0"}),
            "package_digest_mismatch",
        ),
    ] {
        let error = entry(changes.clone()).unwrap_err().to_string();
        assert!(error.contains(reason), "{changes}: {error}");
    }
}

#[test]
fn two_startup_models_with_one_id_are_refused_before_any_file_is_read() {
    let entry = |id| generation_preload(Path::new("missing"), id, "model.gguf");
    let mut unnamed = entry("");
    unnamed.as_object_mut().unwrap().remove("model_id");
    for (first, second, id) in [
        (entry("writer"), entry("writer"), "'writer'"),
        // Without a name of its own an entry is called after its engine and place.
        (unnamed, entry("llama-0"), "'llama-0'"),
    ] {
        let error = config(json!([first, second])).unwrap_err().to_string();
        assert!(error.contains(id), "{error}");
    }
}
