//! Pins what clients read from errors and health without the optional facts used for localization.

use serde_json::{json, Value};
use std::{fs, path::PathBuf};

pub(crate) fn assert_causes(container: &Value, expected: &[&str]) {
    let causes: Vec<cortexkit_causes::Cause> = serde_json::from_value(container["causes"].clone())
        .unwrap_or_else(|error| panic!("expected a causes list: {error}: {container}"));
    assert_eq!(
        causes
            .iter()
            .map(|cause| cause.code.as_str())
            .collect::<Vec<_>>(),
        expected
    );
    assert!((1..=cortexkit_causes::MAX_CAUSES).contains(&causes.len()));
    let list = cortexkit_causes::CauseList::parse(crate::causes_json()).unwrap();
    // A shared library's cause names the library, which has a list of its own.
    for cause in causes.iter().filter(|cause| cause.module.is_none()) {
        list.allows(cause).unwrap();
    }
}

pub(crate) fn assert_reply(name: &str, mut observed: Value) {
    strip_causes(&mut observed);
    let bytes =
        serde_json::to_string_pretty(&json!({"name": name, "response": observed})).unwrap() + "\n";
    let file = format!("{name}.json");
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/samples/cause-baseline-v1")
        .join(file);
    assert_eq!(fs::read_to_string(path).unwrap(), bytes, "{name}");
}

pub(crate) fn assert_sample(name: &str, method: &str, params: Value, response: Value) {
    let bytes = serde_json::to_string_pretty(&json!({"name": name, "request": {"method": method, "params": params}, "response": response})).unwrap() + "\n";
    let file = format!("{name}.json");
    if let Some(output) = std::env::var_os("SYNAPSE_REGENERATE_CAUSE_SAMPLES") {
        let output = PathBuf::from(output);
        fs::create_dir_all(&output).unwrap();
        fs::write(output.join(file), bytes).unwrap();
    } else {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/samples/causes-v1")
            .join(file);
        assert_eq!(fs::read_to_string(path).unwrap(), bytes, "{name}");
    }
}

/// Records an error that programs decide by when they search with an engine.
/// Times differ in each run, so the sample has a fixed one in their place.
pub(crate) fn assert_error_sample(name: &str, method: &str, error: impl serde::Serialize) {
    let mut error = json!(error);
    let details = &mut error["details"];
    if details.get("paused_until_ms").is_some() {
        details["paused_until_ms"] = json!(1_700_000_000_000_u64);
        error["retry_after_ms"] = json!(60_000);
    }
    if let Some(until) = error.pointer_mut("/details/causes/0/values/until") {
        *until = json!(1_700_000_000_000_u64);
    }
    assert_sample(
        name,
        method,
        json!("<any>"),
        json!({"result": {"error": error, "module_generation": 1}}),
    );
}

/// If the cause was the only member, the old reply did not need a detail object.
pub(crate) fn strip_causes(value: &mut Value) {
    match value {
        Value::Array(values) => values.iter_mut().for_each(strip_causes),
        Value::Object(object) => {
            object.remove("causes");
            object.retain(|key, child| {
                let cause_container =
                    matches!(key.as_str(), "detail" | "details") && child.get("causes").is_some();
                strip_causes(child);
                !cause_container || child.as_object().is_none_or(|fields| !fields.is_empty())
            });
        }
        _ => {}
    }
}
