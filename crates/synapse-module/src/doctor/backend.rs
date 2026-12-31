use std::{path::Path, time::Instant};

use cortexkit_doctor::{Finding, Severity};
use synapse_core::worker_engine_names::{
    ANE_DIRECT_WORKER_ENGINE, CUDA_WORKER_ENGINE, LLAMA_ENGINE, VULKAN_WORKER_ENGINE,
};

use super::{code, finding};
use crate::backend_check::{sibling_backend_statuses, sibling_worker_name, BackendStatus};
use crate::{catalog_runtime::BackendFact, causes};

const MISSING_WORKER_SUMMARY: &str =
    "The Local AI Engine's {worker} program is missing. Run `ck setup synapse` to put back its current release.";
const MISSING_CUDA_WORKER_SUMMARY: &str =
    "This computer has NVIDIA's driver, but the Local AI Engine's program for NVIDIA graphics cards isn't installed. Run `ck setup synapse` to add it.";

fn shipped_workers() -> impl Iterator<Item = (&'static str, &'static str)> {
    // These are the archive-root programs in the release build matrix. The
    // Windows Arm64 archive has never included a CUDA worker.
    [
        Some(("llama", LLAMA_ENGINE)),
        cfg!(target_os = "macos").then_some(("ane-direct", ANE_DIRECT_WORKER_ENGINE)),
        cfg!(any(
            target_os = "linux",
            all(windows, target_arch = "x86_64")
        ))
        .then_some(("cuda", CUDA_WORKER_ENGINE)),
        cfg!(any(target_os = "linux", windows)).then_some(("vulkan", VULKAN_WORKER_ENGINE)),
    ]
    .into_iter()
    .flatten()
}

pub(super) fn check_workers(directory: &Path, nvidia_driver: bool) -> Vec<Finding> {
    shipped_workers()
        // `ck setup` leaves the CUDA worker out where NVIDIA's driver isn't.
        .filter(|(id, _)| *id != "cuda" || nvidia_driver)
        .filter_map(|(id, engine)| {
            let name = sibling_worker_name(engine).expect("shipped engine has a binary name");
            (!directory.join(&name).is_file()).then(|| {
                // Vulkan serves meanwhile, and the driver may be newer than the installation.
                let (severity, summary) = if id == "cuda" {
                    (Severity::Warning, MISSING_CUDA_WORKER_SUMMARY.into())
                } else {
                    let summary = MISSING_WORKER_SUMMARY.replace("{worker}", &name);
                    (Severity::Error, summary)
                };
                finding(
                    &format!("workers.missing.{id}"),
                    severity,
                    summary,
                    vec![code("worker", &name)],
                )
                .with_causes(vec![causes::engine_part_missing()])
                .expect("valid built-in cause")
            })
        })
        .collect()
}

pub(super) fn check_backend(directory: &Path, deadline: Instant) -> Vec<Finding> {
    backend_findings(&sibling_backend_statuses(directory, Some(deadline)))
}

pub(super) fn backend_findings(rows: &[BackendStatus]) -> Vec<Finding> {
    let mut findings = Vec::new();
    // A missing runtime matters only when nothing else can serve: an NVIDIA
    // computer without cuBLAS can still run models through Vulkan.
    let cards = || rows.iter().filter(|row| row.backend != "cpu");
    let any_runnable = cards().any(|row| row.runnable);
    for row in rows {
        let add_cause = |finding: Finding| {
            let cause = row
                .reason
                .and_then(|reason| BackendFact::for_refusal(reason, row.worker_code.as_deref()))
                .filter(|fact| !any_runnable || *fact != BackendFact::DriverTooOld)
                .and_then(|fact| fact.cause(None));
            match cause {
                Some(cause) => finding
                    .with_causes(vec![cause])
                    .expect("valid built-in cause"),
                None => finding,
            }
        };
        let evidence = |reason| vec![code("backend", row.backend), code("reason", reason)];
        match row.reason {
            Some("runtime_missing") if !any_runnable => {
                let summary = match row.backend {
                    "cuda" => "The Local AI Engine can't use an NVIDIA graphics card because NVIDIA's cuBLAS 13 libraries are missing. Run `ck setup synapse` to put them back.",
                    "vulkan" => "The Local AI Engine can't use the graphics card through Vulkan because the Vulkan loader is missing. Install the graphics driver's Vulkan support to run models on it.",
                    _ => "The Local AI Engine can't use this computer's graphics card because a runtime library is missing.",
                };
                findings.push(add_cause(finding(
                    &format!("backend.runtime_missing.{}", row.backend),
                    Severity::Warning,
                    summary,
                    evidence("runtime_missing"),
                )));
            }
            Some("probe_failed") => {
                findings.push(add_cause(probe_failed(Some(row.backend), &row.details)))
            }
            // An older driver has a sentence that says what helps, an older GPU hasn't.
            Some("device_below_floor") if !row.details.is_empty() => {
                findings.push(add_cause(finding(
                    &format!("backend.driver_too_old.{}", row.backend),
                    if any_runnable {
                        Severity::Info
                    } else {
                        Severity::Warning
                    },
                    &row.details,
                    evidence("device_below_floor"),
                )))
            }
            _ => {}
        }
    }
    let no_gpu = cards().all(|row| {
        !row.runnable
            && (matches!(
                row.reason,
                Some(
                    "not_supported_on_platform"
                        | "device_missing"
                        | "driver_missing"
                        | "software_device"
                        | "device_unsupported"
                        | "device_below_floor"
                )
            ) || (cfg!(all(windows, target_arch = "aarch64"))
                && row.backend == "cuda"
                && row.reason == Some("worker_missing")))
    });
    if no_gpu && findings.is_empty() {
        let finding = finding(
            "backend.no_supported_gpu",
            Severity::Info,
            "This computer has no graphics card that the Local AI Engine can use. Search by meaning uses the processor. Better ordering of results, speech and page reading need a graphics card.",
            cards()
                .filter_map(|row| Some(code(row.backend, row.reason?)))
                .collect(),
        );
        findings.push(if rows.is_empty() {
            finding
        } else {
            finding
                .with_causes(vec![causes::no_usable_gpu()])
                .expect("valid built-in cause")
        });
    }
    findings
}

fn probe_failed(backend: Option<&str>, details: &str) -> Finding {
    let (id, summary, evidence) = match backend {
        Some(backend) => (
            format!("backend.probe_failed.{backend}"),
            if details.is_empty() {
                format!(
                    "The Local AI Engine couldn't finish checking the graphics card through {}. Run `ck doctor` again.",
                    backend_label(backend)
                )
            } else {
                details.into()
            },
            vec![code("backend", backend), code("reason", "probe_failed")],
        ),
        None => (
            "backend.probe_failed".into(),
            "The Local AI Engine couldn't finish checking the graphics card in time. Run `ck doctor` again."
                .into(),
            vec![code("reason", "probe_failed")],
        ),
    };
    finding(&id, Severity::Warning, summary, evidence)
}

fn backend_label(backend: &str) -> &str {
    match backend {
        "cuda" => "CUDA",
        "vulkan" => "Vulkan",
        "metal" => "Metal",
        other => other,
    }
}

pub(super) fn probe_timed_out() -> Finding {
    probe_failed(None, "")
}
