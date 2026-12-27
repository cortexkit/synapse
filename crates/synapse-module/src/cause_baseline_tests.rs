//! Pins what clients read from errors and health without the optional facts used for localization.

use serde_json::{json, Value};
use std::{fs, path::PathBuf};

pub(crate) fn assert_reply(name: &str, observed: Value) {
    let bytes =
        serde_json::to_string_pretty(&json!({"name": name, "response": observed})).unwrap() + "\n";
    let file = format!("{name}.json");
    if let Some(folder) = std::env::var_os("SYNAPSE_CAPTURE_CAUSE_BASELINE") {
        let folder = PathBuf::from(folder);
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join(file), bytes).unwrap();
        return;
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/samples/cause-baseline-v1")
        .join(file);
    assert_eq!(fs::read_to_string(path).unwrap(), bytes, "{name}");
}
