use serde_json::Value;
use std::process::Command;

#[test]
fn causes_cli_prints_the_published_bytes_without_starting_the_engine() {
    let scratch = tempfile::tempdir().unwrap();
    let binary =
        synapse_core::dev_binary::ckdev_binary(env!("CARGO_BIN_EXE_ck-synapse"), scratch.path())
            .expect("publish the module under a development name");
    let data = scratch.path().join("data");
    let run = scratch.path().join("run");
    let config = scratch.path().join("config");
    let output = Command::new(binary)
        .arg("--causes")
        .env("XDG_DATA_HOME", &data)
        .env("XDG_RUNTIME_DIR", &run)
        .env("XDG_CONFIG_HOME", &config)
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    assert!(!data.exists() && !run.exists() && !config.exists());
    assert_eq!(output.stdout, include_bytes!("../causes.json"));
    let list = cortexkit_causes::CauseList::parse(&output.stdout).unwrap();
    assert_eq!(list.causes.len(), 35);
}

#[test]
fn manifest_cli_reports_provenance_from_the_compiled_tree() {
    let scratch = std::env::temp_dir().join(format!("synapse-manifest-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).expect("create isolated probe directory");
    let binary = synapse_core::dev_binary::ckdev_binary(env!("CARGO_BIN_EXE_ck-synapse"), &scratch)
        .expect("publish the module under a development name");
    let output = Command::new(binary)
        .arg("--manifest")
        .env("XDG_DATA_HOME", scratch.join("data"))
        .env("XDG_RUNTIME_DIR", scratch.join("run"))
        .env("XDG_CONFIG_HOME", scratch.join("config"))
        .output()
        .expect("run the module manifest probe");
    assert!(
        output.status.success(),
        "--manifest must exit before module startup: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let manifest: Value = serde_json::from_slice(&output.stdout).expect("manifest is JSON");
    assert_eq!(manifest["module_id"], "synapse");
    assert_eq!(manifest["display_name"], "Local AI Engine");
    assert_eq!(manifest["module_name"], "Synapse");
    assert_eq!(manifest["icon"], "cpu");
    assert_eq!(manifest["hosts_third_party_code"], false);
    let provenance = manifest["provenance"]
        .as_object()
        .expect("SDK module manifest includes provenance");
    match (
        option_env!("SYNAPSE_BUILD_REV"),
        option_env!("SYNAPSE_BUILD_TREE"),
    ) {
        (Some(revision), Some("clean")) => {
            let output = Command::new("git")
                .args(["rev-parse", "HEAD"])
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .output()
                .expect("read the clean source revision");
            assert!(output.status.success(), "git rev-parse HEAD must succeed");
            let head = String::from_utf8(output.stdout).expect("git revision is UTF-8");
            assert_eq!(provenance["build_git_sha"], head.trim());
            assert_eq!(provenance["build_git_sha"], revision);
            assert!(provenance.get("build_git_sha_absence_reason").is_none());
        }
        (Some(_), Some("dirty")) => {
            assert!(provenance.get("build_git_sha").is_none());
            assert_eq!(provenance["build_git_sha_absence_reason"], "declined_dirty");
        }
        _ => {
            assert!(provenance.get("build_git_sha").is_none());
            assert_eq!(provenance["build_git_sha_absence_reason"], "no_git_dir");
        }
    }
}

#[test]
fn a_reader_that_stops_early_is_no_crash() {
    let scratch = std::env::temp_dir().join(format!("synapse-reader-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).expect("create isolated probe directory");
    let binary = synapse_core::dev_binary::ckdev_binary(env!("CARGO_BIN_EXE_ck-synapse"), &scratch)
        .expect("publish the module under a development name");
    let (reader, writer) = std::io::pipe().expect("open a pipe");
    drop(reader);
    let output = Command::new(binary)
        .arg("--manifest")
        .stdout(writer)
        .output()
        .expect("run the module manifest probe");
    let _ = std::fs::remove_dir_all(&scratch);
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success() && said.is_empty(), "{said}");
}
