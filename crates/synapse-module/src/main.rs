#![forbid(unsafe_code)]

use std::{
    ffi::{OsStr, OsString},
    io::Write,
    process::ExitCode,
};

use clap::{CommandFactory, FromArgMatches};
use synapse_opctl::{print_line, Cli};

const SERVE_USAGE: &str = "usage: ck-synapse --subc <connection-file> | --version | --manifest | --causes | --check-backend [--json] | doctor ... | certify ...";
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
    if matches!(arguments.as_slice(), [flag] if flag == "--causes") {
        if let Err(error) = std::io::stdout()
            .lock()
            .write_all(synapse_module::causes_json())
        {
            eprintln!("could not write causes: {error}");
            std::process::exit(1);
        }
        return;
    }

    synapse_module::tls::install_default_crypto_provider();
    if arguments.first().is_some_and(|first| is_cli_verb(first)) {
        run_cli(arguments);
        return;
    }

    // Standalone probes do not start the runtime or parse supervised arguments.
    // The backend check comes first and refuses other arguments itself, with
    // exit code 3: a 2 from it would mean that no backend can run here.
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

    // Answering these beside other arguments would leave the rest undone and
    // still report success.
    if let Some(mode) = arguments.iter().find(|argument| {
        *argument == "--version" || *argument == "--manifest" || *argument == "--causes"
    }) {
        if arguments.len() > 1 {
            eprintln!(
                "error: {} can't be combined with other arguments; run it by itself",
                mode.to_string_lossy()
            );
            std::process::exit(2);
        }
        if mode == "--version" {
            println!(concat!(
                env!("CARGO_BIN_NAME"),
                " ",
                env!("CARGO_PKG_VERSION")
            ));
        } else {
            print_line(synapse_module::manifest_json());
        }
        return;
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
                    Some(source) => print_line(source),
                    None => print_line(report),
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

/// The daemon starts the module as `ck-synapse --subc <connection-file>`, and
/// nothing else serves.
fn is_serve_launch(arguments: &[OsString]) -> bool {
    matches!(arguments, [flag, path] if flag == "--subc" && !path.to_string_lossy().starts_with('-'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certification_verbs_are_recognized_before_module_startup() {
        for arguments in [
            vec!["certify".into(), "source".into()],
            vec!["certify".into(), "validate".into(), "checkout".into()],
        ] {
            assert!(synapse_certify::command::parse(&arguments)
                .unwrap()
                .is_some());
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
}
