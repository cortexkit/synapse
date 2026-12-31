//! Backend detection shared by the standalone check and the serving catalog.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::OsString,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{bail, Context};
use serde::Serialize;
use serde_json::Value;
use synapse_core::{
    nvidia_driver_installed, worker_binary_file_name, Platform, CUDA_WORKER_ENGINE,
};

use super::{
    backend_availability::BackendLook,
    catalog_probe::{self, BackendRefusal, ProbeKind, ProbeResult},
    cuda_floor_override, cuda_reading, evaluate_cuda_floor, lane_certification,
    resolve_catalog_worker,
};

const HELP: &str = "Usage: ck-synapse --check-backend [--json]

Check for usable Synapse backends without starting the module or loading models.
Print usable backend names, or refusal reasons if none is usable.
Use --json to report all backend rows as JSON. Runnable backends not tested on
reference hardware for this platform include experimental: true.

Exit codes:
  0  At least one backend is runnable.
  1  No backend is runnable and a probe failed; support is uncertain.
  2  No backend is runnable; all refusals are definite.
  3  The check could not run.";

#[derive(Serialize)]
pub(super) struct BackendStatus {
    pub(super) backend: &'static str,
    pub(super) runnable: bool,
    pub(super) reason: Option<&'static str>,
    #[serde(skip)]
    pub(super) worker_code: Option<String>,
    #[serde(rename = "reason_details", skip_serializing_if = "String::is_empty")]
    pub(super) details: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) experimental: bool,
}

/// Run the standalone support check for the `ck-synapse` command line.
pub fn check_backend(arguments: &[OsString], output: &mut impl Write) -> anyhow::Result<i32> {
    let mut json = false;
    let mut help = false;
    for argument in arguments {
        if argument == "--json" {
            json = true;
        } else if argument == "--help" || argument == "-h" {
            help = true;
        } else if argument != "--check-backend" {
            bail!("unexpected argument {argument:?}\n{HELP}");
        }
    }
    if help {
        writeln!(output, "{HELP}")?;
        output.flush()?;
        return Ok(0);
    }

    let exe = env::current_exe().context("locating ck-synapse")?;
    let directory = exe.parent().context("ck-synapse has no parent directory")?;
    write_backend_report(&sibling_backend_statuses(directory, None), json, output)
}

pub(super) fn sibling_backend_statuses(
    directory: &Path,
    deadline: Option<Instant>,
) -> [BackendStatus; 5] {
    let (runnable, refusals) =
        detect_backends(|engine| sibling_worker(directory, engine), deadline);
    backend_statuses(
        &runnable,
        &refusals,
        Platform::current(),
        lane_certification::current_os_arch(),
    )
}

pub(super) fn backend_statuses(
    runnable: &BTreeSet<String>,
    refusals: &BTreeMap<String, BackendRefusal>,
    platform: Platform,
    os_arch: &str,
) -> [BackendStatus; 5] {
    [
        ("metal", "owned-metal"),
        ("ane", "ane-direct-worker"),
        ("cuda", CUDA_WORKER_ENGINE),
        ("vulkan", "owned-vulkan"),
        ("cpu", crate::cpu_host::ENGINE),
    ]
    .map(|(backend, engine)| {
        let refusal = backend_reason(runnable, refusals, backend, platform);
        let runnable = refusal.is_none();
        BackendStatus {
            backend,
            runnable,
            reason: refusal.as_ref().map(|refusal| refusal.reason),
            worker_code: refusal
                .as_ref()
                .and_then(|refusal| refusal.worker_code.clone()),
            details: refusal.map_or_else(String::new, |refusal| refusal.details),
            experimental: runnable
                && backend != "cpu"
                && !lane_certification::is_certified(engine, os_arch),
        }
    })
}

pub(super) fn write_backend_report(
    backends: &[BackendStatus],
    json: bool,
    output: &mut impl Write,
) -> anyhow::Result<i32> {
    let usable = backends.iter().any(|row| row.runnable);
    let exit_code = if usable {
        0
    } else if backends
        .iter()
        .any(|row| row.reason == Some("probe_failed"))
    {
        1
    } else {
        2
    };

    if json {
        writeln!(
            output,
            "{}",
            serde_json::json!({"usable": usable, "backends": backends})
        )?;
    } else if usable {
        let runnable = backends.iter().filter(|row| row.runnable);
        for row in runnable.clone() {
            writeln!(output, "{}", row.backend)?;
        }
        let mut accelerated = runnable.filter(|row| row.backend != "cpu").peekable();
        if accelerated.peek().is_some() && accelerated.all(|row| row.experimental) {
            writeln!(output, "experimental: not tested on this hardware")?;
        }
    } else {
        for row in backends {
            if let Some(reason) = row.reason {
                writeln!(output, "backend_unavailable: {}: {reason}", row.backend)?;
            }
        }
    }
    output.flush()?;
    Ok(exit_code)
}

type BackendDetection = (BTreeSet<String>, BTreeMap<String, BackendRefusal>);

/// Which backends the worker programs that catalog models start can run on.
pub(super) fn detected_catalog_backends() -> BackendDetection {
    #[cfg(feature = "test-support")]
    if let Ok(value) = env::var("SYNAPSE_TEST_RUNNABLE_BACKENDS") {
        return (
            value
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect(),
            BTreeMap::new(),
        );
    }
    detect_backends(resolve_catalog_worker, None)
}

/// Check one worker's backend again, past the cached probe results. Loading a
/// model reads those. So while the backend is `usable`, a look that fails leaves
/// them alone, just as the backend stays usable then.
pub(super) fn look(backend: &str, engine: &str, usable: bool) -> BackendLook {
    let worker = resolve_catalog_worker(engine)
        .ok_or_else(|| absent_worker(backend, nvidia_driver_installed()))?;
    let probes = RefCell::new(Vec::new());
    let found = detect_worker_backend_with(backend, &worker, |kind| {
        let result = catalog_probe::probe_now(&worker, kind);
        probes.borrow_mut().push((kind, result.clone()));
        result
    });
    if found.is_ok() || !usable {
        catalog_probe::keep_probes(&worker, probes.into_inner());
    }
    found?;
    Ok(floor_answer(&worker))
}

/// The worker's last hardware check, if that passed.
fn floor_answer(worker: &Path) -> Option<Value> {
    let output = catalog_probe::cached_probe(worker, ProbeKind::Floor).ok()?;
    catalog_probe::floor_result(output).ok()
}

pub(super) fn catalog_floor_answers(runnable: &BTreeSet<String>) -> BTreeMap<String, Value> {
    let mut answers = BTreeMap::new();
    for (backend, engine) in [("cuda", CUDA_WORKER_ENGINE), ("vulkan", "owned-vulkan")] {
        if !runnable.contains(backend) {
            continue;
        }
        let answer = resolve_catalog_worker(engine).and_then(|worker| floor_answer(&worker));
        if let Some(answer) = answer {
            answers.insert(backend.into(), answer);
        }
    }
    answers
}

fn detect_backends(
    worker: impl Fn(&str) -> Option<PathBuf>,
    deadline: Option<Instant>,
) -> BackendDetection {
    #[cfg(target_os = "macos")]
    {
        let _ = deadline;
        let mut backends = BTreeSet::new();
        if metal::Device::system_default().is_some() {
            backends.insert("metal".into());
        }
        if direct_ane_catalog_available(true, worker("ane-direct-worker").as_deref()) {
            backends.insert("ane".into());
        }
        (backends, BTreeMap::new())
    }
    #[cfg(not(target_os = "macos"))]
    {
        detect_gpu_backends_until(
            worker(synapse_core::CUDA_WORKER_ENGINE),
            worker("owned-vulkan"),
            deadline,
        )
    }
}

/// Resolve an unconfigured worker beside the module executable. Release
/// archives unpack the module and its workers into the same directory.
pub(super) fn resolve_worker_binary_sibling(engine: &str) -> Option<PathBuf> {
    let exe = env::current_exe().ok()?;
    sibling_worker(exe.parent()?, engine)
}

fn sibling_worker(directory: &Path, engine: &str) -> Option<PathBuf> {
    let candidate = directory.join(sibling_worker_name(engine)?);
    candidate.is_file().then_some(candidate)
}

pub(super) fn sibling_worker_name(engine: &str) -> Option<String> {
    let name = worker_binary_file_name(engine)?;
    Some(if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.into()
    })
}

#[cfg(test)]
pub(super) fn detect_gpu_backends(
    cuda: Option<PathBuf>,
    vulkan: Option<PathBuf>,
) -> BackendDetection {
    detect_gpu_backends_until(cuda, vulkan, None)
}

#[cfg(any(not(target_os = "macos"), test))]
fn detect_gpu_backends_until(
    cuda: Option<PathBuf>,
    vulkan: Option<PathBuf>,
    deadline: Option<Instant>,
) -> BackendDetection {
    let outcomes = std::thread::scope(|scope| {
        let cuda = scope.spawn(|| {
            synapse_core::thread_guard::protect_current_thread_or_abort();
            detect_worker_backend_until("cuda", cuda.as_deref(), deadline)
        });
        let vulkan = scope.spawn(|| {
            synapse_core::thread_guard::protect_current_thread_or_abort();
            detect_worker_backend_until("vulkan", vulkan.as_deref(), deadline)
        });
        [
            ("cuda", cuda.join().expect("CUDA detection thread")),
            ("vulkan", vulkan.join().expect("Vulkan detection thread")),
        ]
    });
    let mut runnable = BTreeSet::new();
    let mut refusals = BTreeMap::new();
    for (backend, outcome) in outcomes {
        match outcome {
            Ok(()) => {
                runnable.insert(backend.to_string());
            }
            Err(refusal) => {
                refusals.insert(backend.to_string(), refusal);
            }
        }
    }
    (runnable, refusals)
}

#[cfg(test)]
pub(super) fn detect_worker_backend(
    backend: &str,
    worker: Option<&Path>,
) -> Result<(), &'static str> {
    detect_worker_backend_until(backend, worker, None).map_err(|refusal| refusal.reason)
}

#[cfg(any(not(target_os = "macos"), test))]
fn detect_worker_backend_until(
    backend: &str,
    worker: Option<&Path>,
    deadline: Option<Instant>,
) -> Result<(), BackendRefusal> {
    let worker = worker.ok_or_else(|| absent_worker(backend, nvidia_driver_installed()))?;
    detect_worker_backend_with(backend, worker, |kind| {
        #[cfg(not(target_os = "macos"))]
        if let Some(deadline) = deadline {
            return catalog_probe::probe_until(worker, kind, deadline);
        }
        let _ = deadline;
        catalog_probe::cached_probe(worker, kind)
    })
}

/// Why a backend can't run without its worker. `ck setup` installs the CUDA
/// worker only beside NVIDIA's driver, so without that the driver is what's missing.
pub(super) fn absent_worker(backend: &str, nvidia_driver: bool) -> &'static str {
    if backend == "cuda" && !nvidia_driver {
        "driver_missing"
    } else {
        "worker_missing"
    }
}

fn detect_worker_backend_with(
    backend: &str,
    worker: &Path,
    probe: impl Fn(ProbeKind) -> ProbeResult,
) -> Result<(), BackendRefusal> {
    use catalog_probe::{floor_result, version_result};
    let probe = |kind| {
        probe(kind).map_err(|error| {
            tracing::debug!(target: "catalog", worker = %worker.display(),
                detail = %error.detail, "worker probe failed");
            BackendRefusal::from(error.reason)
        })
    };
    version_result(probe(ProbeKind::Version)?, backend)?;
    if backend != "cuda" {
        floor_result(probe(ProbeKind::Floor)?)?;
        return Ok(());
    }
    let (driver, major, minor) = if let Some(reading) = cuda_floor_override() {
        reading
    } else {
        let reading =
            cuda_reading(&floor_result(probe(ProbeKind::Floor)?)?).ok_or("probe_failed")?;
        (
            reading.driver_api,
            reading.compute_major,
            reading.compute_minor,
        )
    };
    let packaging_driver = env::var("SYNAPSE_CUDA_PACKAGING_DRIVER").ok();
    if !evaluate_cuda_floor(driver, major, minor, packaging_driver).is_supported() {
        return Err("device_below_floor".into());
    }
    Ok(())
}

// The release catalog uses the direct ANE worker, not the worker that accesses
// the Neural Engine through Core ML. Its availability check requires macOS and
// the direct worker binary.
#[cfg(any(target_os = "macos", test))]
pub(super) fn direct_ane_catalog_available(macos: bool, worker: Option<&Path>) -> bool {
    macos && worker.is_some_and(Path::is_file)
}

pub(super) fn backend_reason(
    runnable: &BTreeSet<String>,
    refusals: &BTreeMap<String, BackendRefusal>,
    backend: &str,
    platform: Platform,
) -> Option<BackendRefusal> {
    if backend == "cpu" {
        return (!cfg!(any(target_arch = "x86_64", target_arch = "aarch64")))
            .then(|| "not_supported_on_platform".into());
    }
    let macos = platform == Platform::MacOs;
    let reason = if macos && matches!(backend, "cuda" | "vulkan") {
        "not_supported_on_platform"
    } else if runnable.contains(backend) {
        return None;
    } else if !macos && matches!(backend, "metal" | "ane") {
        "not_supported_on_platform"
    } else if let Some(refusal) = refusals.get(backend) {
        return Some(refusal.clone());
    } else if backend == "metal" {
        "device_missing"
    } else {
        "worker_missing"
    };
    Some(reason.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_check_reports_experimental_only_when_all_runnable_accelerators_are_experimental() {
        let runnable = BTreeSet::from(["vulkan".into()]);
        let reasons = BTreeMap::from([("cuda".into(), "probe_failed".into())]);
        for (os_arch, expected, experimental) in [
            (
                "windows-arm64",
                "vulkan\ncpu\nexperimental: not tested on this hardware\n",
                true,
            ),
            ("windows-x64", "vulkan\ncpu\n", false),
        ] {
            let statuses = backend_statuses(&runnable, &reasons, Platform::Windows, os_arch);
            let mut plain = Vec::new();
            assert_eq!(
                write_backend_report(&statuses, false, &mut plain).unwrap(),
                0
            );
            assert_eq!(String::from_utf8(plain).unwrap(), expected);

            let mut json = Vec::new();
            assert_eq!(write_backend_report(&statuses, true, &mut json).unwrap(), 0);
            let report: Value = serde_json::from_slice(&json).unwrap();
            assert_eq!(report["usable"], true);
            let rows = report["backends"].as_array().unwrap();
            assert_eq!(rows.len(), 5);
            for row in rows {
                let expected =
                    (experimental && row["backend"] == "vulkan").then_some(Value::Bool(true));
                assert_eq!(
                    row.get("experimental").cloned(),
                    expected,
                    "{os_arch}: {row}"
                );
            }
        }

        let mixed = backend_statuses(
            &BTreeSet::from(["metal".into(), "vulkan".into()]),
            &BTreeMap::new(),
            Platform::Windows,
            "windows-x64",
        );
        let mut plain = Vec::new();
        assert_eq!(write_backend_report(&mixed, false, &mut plain).unwrap(), 0);
        assert_eq!(String::from_utf8(plain).unwrap(), "metal\nvulkan\ncpu\n");

        let unavailable = backend_statuses(
            &BTreeSet::new(),
            &reasons,
            Platform::Windows,
            "windows-arm64",
        );
        let mut plain = Vec::new();
        assert_eq!(
            write_backend_report(&unavailable, false, &mut plain).unwrap(),
            0
        );
        assert_eq!(String::from_utf8(plain).unwrap(), "cpu\n");
    }
}
