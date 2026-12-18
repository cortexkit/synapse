#![forbid(unsafe_code)]

use std::{
    ffi::{OsStr, OsString},
    path::PathBuf,
    process::ExitCode,
};

use clap::{CommandFactory, FromArgMatches};
use synapse_opctl::Cli;

const RESTORE_USAGE: &str = "usage: ck-synapse restore-import <scratch-db> [--into <store-dir>]";
const SERVE_USAGE: &str = "usage: ck-synapse --subc <connection-file> | --version | --manifest | --check-backend [--json] | doctor ... | certify ... | restore-import ...";
const CK_DOMAIN: &str = "Local AI Engine: models, Neural Engine pause and status";

fn main() -> ExitCode {
    // Every Synapse thread protects itself on Windows, doctor included. This
    // only changes the thread's own attributes: no output, store or log.
    synapse_core::thread_guard::protect_current_thread_or_abort();
    let arguments = std::env::args_os().skip(1).collect::<Vec<_>>();
    if let [verb, args @ ..] = arguments.as_slice() {
        if verb == "doctor" {
            return synapse_module::run_doctor(args);
        }
    }
    run(arguments);
    ExitCode::SUCCESS
}

fn run(arguments: Vec<OsString>) {
    if matches!(arguments.as_slice(), [flag] if flag == "--ck-domain") {
        println!("{CK_DOMAIN}");
        return;
    }

    synapse_core::tls::install_default_crypto_provider();
    if arguments.first().is_some_and(|first| is_cli_verb(first)) {
        run_cli(arguments);
        return;
    }

    // Standalone probes do not start the runtime or parse supervised arguments.
    if arguments.iter().any(|argument| argument == "--version") {
        println!(concat!(
            env!("CARGO_BIN_NAME"),
            " ",
            env!("CARGO_PKG_VERSION")
        ));
        return;
    }

    if arguments.iter().any(|argument| argument == "--manifest") {
        println!("{}", synapse_module::manifest_json());
        return;
    }

    if arguments
        .iter()
        .any(|argument| argument == "--check-backend")
    {
        match synapse_module::check_backend(&arguments, &mut std::io::stdout().lock()) {
            Ok(0) => return,
            Ok(code) => std::process::exit(code),
            Err(error) => {
                eprintln!("backend check failed: {error:#}");
                std::process::exit(3);
            }
        }
    }

    // Let the standalone checks claim their flags first: --json also works
    // before --check-backend.
    if arguments.first().is_some_and(|first| is_cli_option(first)) {
        run_cli(arguments);
    } else {
        run_module_command(arguments);
    }
}

fn is_cli_verb(first: &OsStr) -> bool {
    first.to_str().is_some_and(|first| match first {
        "help" | "--help" | "-h" => true,
        _ if first.starts_with('-') => false,
        _ => Cli::command().find_subcommand(first).is_some(),
    })
}

fn is_cli_option(first: &OsStr) -> bool {
    first == "--json"
        || first == "--connection"
        || first.as_encoded_bytes().starts_with(b"--connection=")
}

fn cli_command() -> clap::Command {
    Cli::command().no_binary_name(true)
}

fn serve_usage_command() -> clap::Command {
    Cli::command().before_help(SERVE_USAGE).no_binary_name(true)
}

fn run_cli(arguments: Vec<OsString>) {
    let matches = cli_command().get_matches_from(arguments);
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    let runtime =
        synapse_core::thread_guard::protected_multi_thread_runtime().unwrap_or_else(|error| {
            eprintln!("error: build Tokio runtime: {error}");
            std::process::exit(1);
        });
    if let Err(error) = runtime.block_on(synapse_opctl::run(cli)) {
        eprintln!("error: {error:#}");
        std::process::exit(1);
    }
}

fn run_module_command(arguments: Vec<OsString>) {
    let runtime = synapse_core::thread_guard::protected_multi_thread_runtime()
        .expect("failed building the Tokio runtime");
    runtime.block_on(run_module_command_async(arguments));
}

async fn run_module_command_async(arguments: Vec<OsString>) {
    match synapse_certify::command::parse(&arguments) {
        Ok(Some(command)) => {
            let source = synapse_certify::command::source_stamp(
                option_env!("SYNAPSE_BUILD_REV"),
                option_env!("SYNAPSE_BUILD_TREE"),
            );
            match tokio::task::spawn_blocking(move || {
                let catalog = synapse_module::certification_catalog()?;
                synapse_certify::command::dispatch(command, source, &catalog)
            })
            .await
            .expect("certification command task panicked")
            {
                Ok(report) => match report.as_str() {
                    Some(source) => println!("{source}"),
                    None => println!("{report}"),
                },
                Err(error) => {
                    eprintln!("{error}");
                    std::process::exit(1);
                }
            }
            return;
        }
        Ok(None) => {}
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(2);
        }
    }

    match parse_restore_import(&arguments) {
        Ok(Some((capture, store_directory))) => {
            match synapse_module::restore_import(&capture, store_directory.as_deref()) {
                Ok(report) => println!(
                    "{}",
                    serde_json::to_string(&report).expect("restore report is serializable")
                ),
                Err(error) => {
                    eprintln!("restore import failed: {error}");
                    std::process::exit(1);
                }
            }
        }
        Ok(None) => {
            // Serving starts logging, writes the backup catalog and takes the
            // machine-wide singleton lock, so it runs only for the exact launch
            // the daemon makes. Other invocations are refused before any of
            // those side effects.
            if !is_serve_launch(&arguments) {
                eprint!("{}", serve_usage_command().render_help());
                std::process::exit(2);
            }
            if let Err(error) = synapse_module::run_from_env().await {
                if matches!(error, synapse_module::ModuleError::SingletonHeld(_)) {
                    std::process::exit(1);
                }
                panic!("synapse module failed: {error}");
            }
        }
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(2);
        }
    }
}

/// The daemon starts the module as `ck-synapse --subc <connection-file>`, and
/// nothing else serves.
fn is_serve_launch(arguments: &[OsString]) -> bool {
    matches!(arguments, [flag, path] if flag == "--subc" && !path.to_string_lossy().starts_with('-'))
}

fn parse_restore_import(
    arguments: &[OsString],
) -> Result<Option<(PathBuf, Option<PathBuf>)>, String> {
    let Some(command) = arguments.first() else {
        return Ok(None);
    };
    if command != "restore-import" {
        return Ok(None);
    }
    let Some(capture) = arguments.get(1) else {
        return Err(RESTORE_USAGE.to_string());
    };
    if capture.to_string_lossy().starts_with('-') {
        return Err(RESTORE_USAGE.to_string());
    }

    let mut store_directory = None;
    let mut index = 2;
    while index < arguments.len() {
        if arguments[index] != "--into" || store_directory.is_some() {
            return Err(RESTORE_USAGE.to_string());
        }
        let Some(directory) = arguments.get(index + 1) else {
            return Err(RESTORE_USAGE.to_string());
        };
        if directory.to_string_lossy().starts_with('-') {
            return Err(RESTORE_USAGE.to_string());
        }
        store_directory = Some(PathBuf::from(directory));
        index += 2;
    }

    Ok(Some((PathBuf::from(capture), store_directory)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certification_verbs_are_recognized_before_module_startup() {
        for arguments in [
            vec!["certify".into(), "source".into()],
            vec![
                "certify".into(),
                "validate".into(),
                "--assets".into(),
                "assets".into(),
                "checkout".into(),
            ],
        ] {
            assert!(synapse_certify::command::parse(&arguments)
                .unwrap()
                .is_some());
            assert_eq!(parse_restore_import(&arguments).unwrap(), None);
        }
        assert!(synapse_certify::command::parse(&["certify".into()]).is_err());
    }

    #[test]
    fn only_the_daemon_launch_shape_starts_the_module() {
        assert!(is_serve_launch(&["--subc".into(), "/run/conn.json".into()]));
        for arguments in [
            vec![],
            vec!["--ck-domain".into()],
            vec!["--help".into()],
            vec!["--subc".into()],
            vec!["--subc".into(), "--ck-domain".into()],
            vec![
                "--subc".into(),
                "/run/conn.json".into(),
                "--ck-domain".into(),
            ],
        ] {
            assert!(!is_serve_launch(&arguments), "{arguments:?}");
        }
    }

    #[test]
    fn restore_import_accepts_canonical_and_explicit_target_shapes() {
        assert_eq!(
            parse_restore_import(&["restore-import".into(), "/tmp/capture.db".into()]).unwrap(),
            Some((PathBuf::from("/tmp/capture.db"), None))
        );
        assert_eq!(
            parse_restore_import(&[
                "restore-import".into(),
                "/tmp/capture.db".into(),
                "--into".into(),
                "/tmp/target".into(),
            ])
            .unwrap(),
            Some((
                PathBuf::from("/tmp/capture.db"),
                Some(PathBuf::from("/tmp/target"))
            ))
        );
    }

    #[test]
    fn restore_import_rejects_incomplete_or_extra_arguments() {
        for arguments in [
            vec!["restore-import".into()],
            vec![
                "restore-import".into(),
                "/tmp/capture.db".into(),
                "--into".into(),
            ],
            vec![
                "restore-import".into(),
                "/tmp/capture.db".into(),
                "extra".into(),
            ],
        ] {
            assert_eq!(
                parse_restore_import(&arguments),
                Err(RESTORE_USAGE.to_string())
            );
        }
    }
}
