//! Standalone, read-only doctor/v1 checks; never starts the module.

mod backend;
mod engine;
mod models;
mod store;
#[cfg(test)]
mod tests;

use std::{
    ffi::OsString,
    path::Path,
    process::ExitCode,
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};

use cortexkit_doctor::{
    module::{self, CheckError, FixOutcome, FixRefusal, PreflightError},
    Evidence, EvidenceValue, Finding, FindingId, Fix, Mode, PathCategory, Severity,
};

const MANIFEST: &str = include_str!("../../doctor-manifest.json");

pub fn run(args: &[OsString]) -> ExitCode {
    module::run(
        args,
        check,
        |_| Err(PreflightError::Failed),
        |_| FixOutcome::refused(FixRefusal::PlanChanged),
        MANIFEST,
    )
}

fn check(mode: Mode) -> Result<Vec<Finding>, CheckError> {
    let start = Instant::now();
    let probe_deadline = start + Duration::from_secs(6);
    let backend_deadline = start + Duration::from_secs(7);
    let disk_deadline = start
        + match mode {
            Mode::Quick => Duration::from_secs(8),
            Mode::Full => Duration::from_secs(29 * 60),
        };
    let exe = std::env::current_exe().map_err(|_| CheckError)?;
    let directory = exe.parent().ok_or(CheckError)?.to_path_buf();
    let backend_dir = directory.clone();
    let backend = start_check(move || backend::check_backend(&backend_dir, probe_deadline))?;
    let disk = start_check(move || {
        let mut findings =
            backend::check_workers(&directory, synapse_core::nvidia_driver_installed());
        // The runner may pass a Windows verbatim path (`\\?\C:\...`). Joining
        // forward-slash store paths onto one names no file, so use the plain
        // drive-letter form when one exists.
        if let Some(home) = std::env::var_os("XDG_DATA_HOME")
            .map(|home| dunce::simplified(Path::new(&home)).to_path_buf())
        {
            if home.is_absolute() {
                let engine = engine::EngineFolders::from_process(&home).ok_or(CheckError)?;
                findings.extend(store::check(&home, &engine, mode)?);
            }
        }
        Ok::<_, CheckError>(findings)
    })?;

    // Native GPU queries and filesystem calls can block even when a worker
    // process has its own deadline. Never join these read-only tasks on timeout.
    let gpu = backend
        .recv_timeout(backend_deadline.saturating_duration_since(Instant::now()))
        .unwrap_or_else(|_| vec![backend::probe_timed_out()]);
    let mut findings = disk
        .recv_timeout(disk_deadline.saturating_duration_since(Instant::now()))
        .map_err(|_| CheckError)??;
    findings.extend(gpu);
    Ok(findings)
}

fn start_check<T: Send + 'static>(
    check: impl FnOnce() -> T + Send + 'static,
) -> Result<Receiver<T>, CheckError> {
    let (send, receive) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .spawn(move || {
            synapse_core::thread_guard::protect_current_thread_or_abort();
            let _ = send.send(check());
        })
        .map_err(|_| CheckError)?;
    Ok(receive)
}

fn finding(
    id: &str,
    severity: Severity,
    summary: impl Into<String>,
    evidence: Vec<Evidence>,
) -> Finding {
    Finding::new(
        FindingId::new(id).expect("valid built-in finding id"),
        severity,
        summary,
        evidence,
        Fix::none(false),
    )
    .expect("valid built-in finding")
}

fn code(name: &str, value: &str) -> Evidence {
    Evidence::new(name, EvidenceValue::Code(value.into())).expect("valid built-in code")
}

fn data_path(name: &str, path: &Path) -> Option<Evidence> {
    Evidence::new(
        name,
        EvidenceValue::Path {
            category: PathCategory::Data,
            path: path.to_string_lossy().into_owned(),
        },
    )
    .ok()
}
