use std::process::{Command, Output};

use super::common;

fn invoke(args: &[&str]) -> Output {
    let home = common::unique_temp_dir("cli");
    std::fs::create_dir_all(&home).expect("create isolated home");
    let binary = synapse_core::dev_binary::ckdev_binary(env!("CARGO_BIN_EXE_ck-synapse"), &home)
        .expect("prepare ck-synapse");
    let output = Command::new(binary)
        .args(args)
        .env("HOME", &home)
        .env("XDG_DATA_HOME", home.join("data"))
        .env("XDG_RUNTIME_DIR", home.join("run"))
        .env("LOCALAPPDATA", home.join("data"))
        .env("XDG_CONFIG_HOME", home.join("config"))
        .output()
        .expect("run ck-synapse");
    assert!(std::fs::read_dir(&home).unwrap().next().is_none());
    output
}

#[test]
fn domain_probe_prints_only_the_discovery_headline() {
    let output = invoke(&["--ck-domain"]);
    assert!(output.status.success());
    assert_eq!(
        output.stdout,
        b"Local AI Engine: models, Neural Engine pause and status\n"
    );
    assert!(output.stderr.is_empty());
}

#[test]
fn help_leads_with_commands_while_errors_keep_the_serve_line() {
    for args in [["--help"], ["-h"], ["help"]] {
        let output = invoke(&args);
        assert!(output.status.success(), "{args:?}");
        assert!(output.stderr.is_empty(), "{args:?}");
        let text = std::str::from_utf8(&output.stdout).unwrap();
        for verb in ["models", "lanes", "admission", "embed", "job"] {
            assert!(text.contains(verb), "missing {verb}: {text}");
        }
        assert!(
            !text.contains("ck-synapse --subc <connection-file>"),
            "help must not lead with the server launch line: {text}"
        );
    }
    for args in [&[][..], &["unknown-command"][..]] {
        let output = invoke(args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        let text = std::str::from_utf8(&output.stderr).unwrap();
        assert!(
            text.contains("ck-synapse --subc <connection-file>"),
            "launch errors keep the serving line: {text}"
        );
        for verb in ["models", "lanes", "admission", "embed", "job"] {
            assert!(text.contains(verb), "missing {verb}: {text}");
        }
    }
}

#[test]
fn cli_verb_prevents_a_later_version_flag_from_taking_over() {
    let output = invoke(&["models", "list", "--version"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unexpected argument '--version'"));
    assert!(stderr.contains("ck synapse models list"));
}

#[test]
fn a_mode_beside_other_arguments_is_refused_instead_of_answered() {
    for (args, code) in [
        (&["--version", "--check-backend"][..], 3),
        (&["--check-backend", "--json", "--manifest"][..], 3),
        (&["--manifest", "--version"][..], 2),
        (&["--json", "models", "list", "--version"][..], 2),
        (&["--check-backnd", "--version"][..], 2),
    ] {
        let output = invoke(args);
        assert_eq!(output.status.code(), Some(code), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        assert!(!output.stderr.is_empty(), "{args:?}");
    }
}
