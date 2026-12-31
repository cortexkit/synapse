// Compiled only for tests. The launch-nonce source scan skips files marked this
// way, so these tests can hand run_probe a bare command and prove it strips the
// nonce itself.
#![cfg(test)]

use super::*;
use backend_check::{absent_worker, detect_gpu_backends, detect_worker_backend};
use catalog_probe::{cached_probe, forget_cached_probes, run_probe, ProbeKind};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicUsize;

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// Names the directory that holds the probe stub's per-test configuration and
/// log (see `bin/probe_stub.rs`).
const STUB_STATE_ENV: &str = "SYNAPSE_PROBE_STUB_STATE";

/// macOS runs a security assessment the first time any executable runs from a
/// new path (a new file or a new name for one), so every test shares a fixed
/// set of stub executables published once per build. Two is the fewest that
/// works: the probe cache keys on the canonical worker path, so a call that
/// probes a CUDA and a Vulkan worker concurrently needs two distinct paths.
const STUB_SLOTS: usize = 2;

/// Which shared stub executables this process's live `Stub`s are using.
static SLOTS_IN_USE: Mutex<[bool; STUB_SLOTS]> = Mutex::new([false; STUB_SLOTS]);

struct Stub {
    /// Scratch directory owned by this stub alone.
    root: PathBuf,
    /// The shared executable; tests running in other processes may run it too.
    worker: PathBuf,
    /// The stub's state directory: the value of `STUB_STATE_ENV` it runs with.
    state: PathBuf,
    slot: usize,
}

fn stub_binary() -> PathBuf {
    if let Some(path) = env::var_os("SYNAPSE_PROBE_STUB_BINARY") {
        return path.into();
    }
    crate::test_binaries::built_binary("synapse-probe-stub")
}

/// The shared stub executable for `slot`. Each slot gets its own source file
/// name beside the built stub. `ckdev_binary` publishes each name once per
/// build, at a path derived from the file's content hash, so every later test
/// process runs that same file. macOS Gatekeeper assesses each new executable
/// file the first time it runs (one assessment per path and file), so reusing
/// one file per slot keeps the cost to one assessment per slot per build
/// instead of one per test.
fn slot_executable(slot: usize) -> PathBuf {
    static SLOTS: OnceLock<Vec<PathBuf>> = OnceLock::new();
    SLOTS.get_or_init(|| {
        let built = stub_binary();
        let bytes =
            fs::read(&built).expect("build synapse-probe-stub before running the --lib tests");
        let dir = built.parent().unwrap().join("probe-stub-slots");
        fs::create_dir_all(&dir).unwrap();
        (0..STUB_SLOTS)
            .map(|slot| {
                let source = dir.join(format!(
                    "synapse-probe-stub-{slot}{}",
                    env::consts::EXE_SUFFIX
                ));
                // These source files are only hashed and copied, never run.
                // When one differs from the current build (a stale copy from a
                // previous build), write a full temporary copy and rename it
                // into place, so a test process starting at the same moment
                // never hashes a half-written file.
                if fs::read(&source).ok().as_deref() != Some(&bytes[..]) {
                    let temporary = dir.join(format!(".{}-{slot}.tmp", std::process::id()));
                    fs::write(&temporary, &bytes).unwrap();
                    fs::rename(&temporary, &source).unwrap();
                }
                let worker = synapse_core::dev_binary::ckdev_binary(&source, &dir).unwrap();
                // Run a newly published copy once here, so macOS Gatekeeper's
                // first-launch assessment (which can take longer than a short
                // probe deadline under load) happens before any test times a
                // probe.
                let warmed = Command::new(&worker).arg("--warm").status().unwrap();
                assert!(warmed.success(), "probe stub warm-up failed: {warmed}");
                worker
            })
            .collect()
    })[slot]
        .clone()
}

impl Stub {
    /// A stub with `config` as its behaviour and an empty log. It takes a free
    /// shared executable and clears the module's in-process probe cache
    /// (`catalog_probe`, keyed by worker path) for it, so its first probe of
    /// each kind really launches the stub. A test holding every slot must drop
    /// a stub before making another.
    fn new(config: Value) -> Self {
        let slot = {
            let mut in_use = SLOTS_IN_USE
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let slot = in_use
                .iter()
                .position(|used| !used)
                .expect("every shared probe stub is in use; drop a Stub before making another");
            in_use[slot] = true;
            slot
        };
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        // In a test re-run as its own child process (`isolated_test`), the
        // parent sets STUB_STATE_ENV, and every probe the child launches,
        // including the module's own, inherits that state directory. In the
        // shared test process each stub owns its state directory instead, and
        // only commands built by `Stub::command` are pointed at it.
        let (root, state) = match env::var_os(STUB_STATE_ENV) {
            Some(state) => {
                let state = PathBuf::from(state);
                (state.join(format!("stub-{n}")), state)
            }
            None => {
                let root =
                    env::temp_dir().join(format!("synapse-detection-{}-{n}", std::process::id()));
                (root.clone(), root)
            }
        };
        fs::create_dir_all(&root).unwrap();
        let stub = Self {
            root,
            worker: slot_executable(slot),
            state,
            slot,
        };
        let _ = fs::remove_file(stub.file("log"));
        stub.configure(config);
        forget_cached_probes(&stub.worker);
        stub
    }

    /// The stub's file with this extension in its state directory: `json` for
    /// its configured behaviour, `log` for the calls it recorded.
    fn file(&self, extension: &str) -> PathBuf {
        self.state
            .join(self.worker.file_name().unwrap())
            .with_extension(extension)
    }

    /// Replace the behaviour without forgetting cached probes, so a test can
    /// prove that a later probe was answered from the cache.
    fn configure(&self, config: Value) {
        fs::write(self.file("json"), config.to_string()).unwrap();
    }

    /// A command that runs this stub with its state directory.
    fn command(&self) -> Command {
        let mut command = Command::new(&self.worker);
        command.env(STUB_STATE_ENV, &self.state);
        command
    }

    fn logs(&self) -> Vec<Value> {
        let text = fs::read_to_string(self.file("log")).unwrap_or_default();
        let rows: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        for row in &rows {
            assert_eq!(row["nonce"], false, "launch nonce leaked: {row}");
            assert_eq!(row["nonce_fd"], false, "launch nonce FD leaked: {row}");
            assert!(!row["args"]
                .as_array()
                .unwrap()
                .iter()
                .any(|arg| arg == "--model"));
        }
        rows
    }

    fn counts(&self) -> (usize, usize) {
        let rows = self.logs();
        (
            rows.iter()
                .filter(|row| row["args"] == json!(["--version"]))
                .count(),
            rows.iter()
                .filter(|row| row["args"] == json!(["--probe-floor"]))
                .count(),
        )
    }

    fn assert_reaped(&self, pid: u32) {
        let mut child = synapse_core::without_launch_nonce(self.command())
            .arg("--assert-reaped")
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(child.stdin.take().unwrap(), "{pid}").unwrap();
        assert!(
            child.wait().unwrap().success(),
            "probe was not killed and reaped"
        );
    }
}

impl Drop for Stub {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.file("json"));
        let _ = fs::remove_file(self.file("log"));
        let _ = fs::remove_dir_all(&self.root);
        SLOTS_IN_USE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())[self.slot] = false;
    }
}

fn cuda_ok() -> Value {
    json!({"status":"ok", "code":"ok", "required":{"driver_api":13000,"compute_capability":{"major":7,"minor":5}},
        "observed":{"driver_api":13030,"compute_capability":{"major":8,"minor":9}}})
}

fn version(backend: &str) -> Value {
    json!({"stdout":format!("ckdev-worker 0.1 features={backend} manifest_digest=fixture\n")})
}

fn refusing(backend: &str, code: &str) -> Value {
    json!({"version":version(backend), "floor":{"exit":2,"envelope":{"status":"refused","code":code,"required":{},"observed":null}}})
}

/// Run one ignored fixture in a child test process with a launch nonce in its
/// environment and its own stub state directory. The child is the shared
/// content-addressed copy of this test binary, so every isolated test reuses
/// one executable path per build.
pub(crate) fn isolated_test(name: &str, extra_env: &[(&str, &str)]) {
    let executable = std::env::current_exe().unwrap();
    let state = env::temp_dir().join(format!(
        "synapse-isolated-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&state).unwrap();
    let executable = synapse_core::dev_binary::ckdev_binary(executable, &state).unwrap();
    let mut command = synapse_core::without_launch_nonce(Command::new(executable));
    command
        .args(["--exact", name, "--ignored", "--nocapture"])
        .env("SYNAPSE_PROBE_STUB_BINARY", stub_binary())
        .env(STUB_STATE_ENV, &state)
        .env(subc_os::launch_nonce::LAUNCH_NONCE_ENV, "probe-test-nonce")
        .env(subc_os::launch_nonce::LAUNCH_NONCE_FD_ENV, "123");
    for key in [
        "SYNAPSE_TEST_RUNNABLE_BACKENDS",
        "SYNAPSE_TEST_CATALOG",
        "SYNAPSE_CUDA_DRIVER_API",
        "CUDA_DRIVER_API",
        "SYNAPSE_CUDA_COMPUTE_CAPABILITY",
        "CUDA_COMPUTE_CAPABILITY",
        "SYNAPSE_CUDA_PACKAGING_DRIVER",
    ] {
        command.env_remove(key);
    }
    for (key, value) in extra_env {
        command.env(key, value);
    }
    let output = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("running 1 test"),
        "isolated fixture did not run: {stdout}"
    );
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed"),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let _ = fs::remove_dir_all(state);
}

#[test]
fn nested_envelopes_reason_table_cache_and_overlap() {
    isolated_test("detection_tests::detection_contract_fixture", &[]);
}

#[test]
#[ignore = "executed in a nonce-bearing isolated process by nested_envelopes_reason_table_cache_and_overlap"]
fn detection_contract_fixture() {
    assert!(cuda_floor_override().is_none());
    let cuda = Stub::new(json!({"version":version("cuda"),"floor":{"envelope":cuda_ok()}}));
    let vulkan = Stub::new(
        json!({"version":version("vulkan"),"floor":{"envelope":{"status":"ok","code":null,"required":{},"observed":{"vendor":4318,"api_major":1,"api_minor":3}}}}),
    );
    let (runnable, reasons) =
        detect_gpu_backends(Some(cuda.worker.clone()), Some(vulkan.worker.clone()));
    assert_eq!(runnable, BTreeSet::from(["cuda".into(), "vulkan".into()]));
    assert!(
        reasons.is_empty(),
        "successful backends have no reason token"
    );
    assert!(owned_cuda_floor_decision(Some(&cuda.worker)).is_supported());
    ensure_owned_cuda_floor(Some(&cuda.worker)).unwrap();
    assert_eq!(cuda.counts(), (1, 1));
    assert_eq!(vulkan.counts(), (1, 1));
    // Free both shared stub executables: the checks below create more stubs,
    // and a process can hold only `STUB_SLOTS` stubs at once.
    drop((cuda, vulkan));
    for (backend, code, reason) in [
        ("cuda", "cuda_no_driver", "driver_missing"),
        (
            "cuda",
            "cuda_runtime_missing:libcublas.so.13",
            "runtime_missing",
        ),
        ("cuda", "cuda_driver_too_old", "device_below_floor"),
        (
            "cuda",
            "cuda_compute_capability_too_low",
            "device_below_floor",
        ),
        ("vulkan", "vulkan_no_device", "driver_missing"),
        ("vulkan", "vulkan_software_device", "software_device"),
        ("vulkan", "vulkan_unsupported_vendor", "device_unsupported"),
        ("vulkan", "vulkan_api_too_old", "device_below_floor"),
        (
            "vulkan",
            "vulkan_missing_feature:shaderFloat16",
            "device_below_floor",
        ),
        ("vulkan", "vulkan_insufficient_memory", "device_below_floor"),
        ("vulkan", "model_unsupported", "probe_failed"),
        ("vulkan", "manifest_mismatch", "probe_failed"),
        ("cuda", "unknown_code", "probe_failed"),
        ("cuda", "cuda_driver_mismatch", "probe_failed"),
        (
            "cuda",
            "cuda_probe_failed:CUDA_ERROR_UNKNOWN",
            "probe_failed",
        ),
        (
            "vulkan",
            "vulkan_probe_failed:ERROR_UNKNOWN",
            "probe_failed",
        ),
    ] {
        let stub = Stub::new(refusing(backend, code));
        assert_eq!(
            detect_worker_backend(backend, Some(&stub.worker)),
            Err(reason),
            "{code}"
        );
        stub.configure(json!({"version":version(backend),"floor":{"envelope":cuda_ok()}}));
        assert_eq!(
            detect_worker_backend(backend, Some(&stub.worker)),
            Err(reason),
            "cached {code}"
        );
        assert_eq!(stub.counts(), (1, 1));
    }
    for (backend, disabled) in [("cuda", "none"), ("vulkan", "none (vulkan disabled)")] {
        let stub = Stub::new(json!({"version":version(disabled),"floor":{"envelope":cuda_ok()}}));
        assert_eq!(
            detect_worker_backend(backend, Some(&stub.worker)),
            Err("backend_not_built")
        );
        assert_eq!(stub.counts(), (1, 0));
    }
    for behavior in [
        json!({"stdout":"malformed"}),
        json!({"exit":2,"envelope":{"status":"refused","code":"cuda_no_driver"}}),
        json!({"exit":7}),
        json!({"stdout":"x".repeat(catalog_probe::STDOUT_LIMIT as usize + 1)}),
        json!({"envelope":{"status":"ok","code":null,"required":{},"observed":{"driver_api":13030,"compute_capability":{}}}}),
    ] {
        let stub = Stub::new(json!({"version":version("cuda"),"floor":behavior}));
        assert_eq!(
            detect_worker_backend("cuda", Some(&stub.worker)),
            Err("probe_failed")
        );
        assert_eq!(stub.counts(), (1, 1));
    }
    for version_behavior in [json!({"exit":9}), json!({"stdout":"malformed"})] {
        let stub = Stub::new(json!({"version":version_behavior,"floor":{"envelope":cuda_ok()}}));
        assert_eq!(
            detect_worker_backend("cuda", Some(&stub.worker)),
            Err("probe_failed")
        );
        stub.configure(json!({"version":version("cuda"),"floor":{"envelope":cuda_ok()}}));
        assert_eq!(
            detect_worker_backend("cuda", Some(&stub.worker)),
            Err("probe_failed")
        );
        assert_eq!(stub.counts(), (1, 0));
    }
    assert_eq!(detect_worker_backend("vulkan", None), Err("worker_missing"));
    assert_eq!(absent_worker("vulkan", false), "worker_missing");
    assert_eq!(absent_worker("cuda", true), "worker_missing");
    assert_eq!(absent_worker("cuda", false), "driver_missing");
    let cuda = Stub::new(json!({"version":version("cuda"),"floor":{"envelope":cuda_ok()}}));
    let missing = cuda.root.join("ckdev-absent");
    assert_eq!(
        detect_worker_backend("cuda", Some(&missing)),
        Err("worker_missing")
    );
    let inaccessible = cuda.root.join("ckdev-directory");
    fs::create_dir(&inaccessible).unwrap();
    assert_eq!(
        detect_worker_backend("cuda", Some(&inaccessible)),
        Err("probe_failed")
    );
    drop(cuda);
    overlap_is_observed();
}

fn wait_until(mut predicate: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !predicate() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    predicate()
}

fn overlap_is_observed() {
    let cuda = Stub::new(Value::Null);
    let vulkan = Stub::new(Value::Null);
    for (stub, backend) in [(&cuda, "cuda"), (&vulkan, "vulkan")] {
        stub.configure(json!({"version":version(backend),"floor":{"ready":stub.root.join("ready"),"release":stub.root.join("release"),"envelope":cuda_ok()}}));
    }
    let paths = (cuda.worker.clone(), vulkan.worker.clone());
    let task = std::thread::spawn(move || detect_gpu_backends(Some(paths.0), Some(paths.1)));
    let overlapped =
        wait_until(|| cuda.root.join("ready").exists() && vulkan.root.join("ready").exists());
    for stub in [&cuda, &vulkan] {
        fs::write(stub.root.join("release"), "release").unwrap();
    }
    let (runnable, reasons) = task.join().unwrap();
    assert!(
        overlapped,
        "both floor children must be in flight before either is released"
    );
    assert_eq!(runnable.len(), 2);
    assert!(reasons.is_empty());
    assert_eq!(cuda.counts(), (1, 1));
    assert_eq!(vulkan.counts(), (1, 1));
}

#[test]
fn each_probe_kind_is_deadlined_killed_reaped_and_stdout_capped() {
    for kind in ["--version", "--probe-floor"] {
        let stub = Stub::new(json!({"version":{"sleep":true},"floor":{"sleep":true}}));
        let mut command = stub.command();
        command
            .arg(kind)
            .env(subc_os::launch_nonce::LAUNCH_NONCE_ENV, "nonce")
            .env(subc_os::launch_nonce::LAUNCH_NONCE_FD_ENV, "123");
        // The deadline must outlast process start-up even on a loaded host:
        // the kill-and-reap check below means nothing if the child never ran.
        let started = Instant::now();
        assert_eq!(
            run_probe(&mut command, Duration::from_secs(1))
                .unwrap_err()
                .reason,
            "probe_failed"
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        let logs = stub.logs();
        assert_eq!(
            logs.len(),
            1,
            "the probe child must start before its deadline expires"
        );
        stub.assert_reaped(logs[0]["pid"].as_u64().unwrap() as u32);
        let text = "x".repeat(catalog_probe::STDOUT_LIMIT as usize + 1);
        let big = Stub::new(json!({"version":{"stdout":text},"floor":{"stdout":text}}));
        assert_eq!(
            run_probe(big.command().arg(kind), Duration::from_secs(2))
                .unwrap_err()
                .reason,
            "probe_failed"
        );
        assert_eq!(big.logs().len(), 1);
    }
}

#[test]
fn complete_cuda_override_keeps_worker_and_version_admission() {
    isolated_test(
        "detection_tests::complete_cuda_override_fixture",
        &[
            ("SYNAPSE_CUDA_DRIVER_API", "13030"),
            ("SYNAPSE_CUDA_COMPUTE_CAPABILITY", "8.9"),
        ],
    );
}

#[test]
#[ignore = "executed with complete CUDA overrides in an isolated process"]
fn complete_cuda_override_fixture() {
    assert!(cuda_floor_override().is_some());
    assert!(detect_worker_backend("cuda", None).is_err());
    let absent = Stub::new(Value::Null);
    // The stub executable is shared, so name a missing file instead of deleting it.
    let missing = absent.root.join(absent.worker.file_name().unwrap());
    assert_eq!(
        detect_worker_backend("cuda", Some(&missing)),
        Err("worker_missing")
    );
    assert_eq!(absent.counts(), (0, 0));
    for (version_behavior, expected) in [
        (version("none"), Err("backend_not_built")),
        (json!({"exit":7}), Err("probe_failed")),
        (version("cuda"), Ok(())),
    ] {
        let stub = Stub::new(
            json!({"version":version_behavior,"floor":{"exit":2,"envelope":{"status":"refused","code":"cuda_no_driver"}}}),
        );
        assert_eq!(detect_worker_backend("cuda", Some(&stub.worker)), expected);
        assert_eq!(stub.counts(), (1, 0));
        if expected.is_ok() {
            ensure_owned_cuda_floor(Some(&stub.worker)).unwrap();
            assert_eq!(stub.counts(), (1, 0));
        }
    }
    ensure_owned_cuda_floor(None).unwrap();
    assert_eq!(absent.counts(), (0, 0));
}

#[test]
fn parity_manifest_pins_equal_cuda_floors() {
    let manifest: Value =
        serde_json::from_str(include_str!("../../../bench/parity/models.json")).unwrap();
    let profiles = manifest["profiles"].as_object().unwrap();
    let floor = |profile: &Value| {
        [
            "cuda_min_driver_api",
            "cuda_min_compute_major",
            "cuda_min_compute_minor",
        ]
        .map(|key| profile[key].as_u64().expect("CUDA floor field"))
    };
    let baseline = floor(&profiles["gte-modernbert-base.owned-cuda"]);
    let cuda: Vec<_> = profiles
        .iter()
        .filter(|(id, _)| id.ends_with(".owned-cuda"))
        .collect();
    // One CUDA profile per model: six token models and Parakeet.
    assert_eq!(cuda.len(), 7);
    assert_eq!(baseline, [13000, 7, 5]);
    for (id, profile) in cuda {
        assert_eq!(floor(profile), baseline, "{id}");
    }
}

#[test]
fn canonical_worker_and_argv_kind_are_distinct_cache_keys() {
    isolated_test("detection_tests::canonical_cache_key_fixture", &[]);
}

#[test]
#[ignore = "executed in an isolated process whose probes inherit the stub state directory"]
fn canonical_cache_key_fixture() {
    let stub = Stub::new(json!({"version":version("cuda"),"floor":{"envelope":cuda_ok()}}));
    let noncanonical = stub
        .worker
        .parent()
        .unwrap()
        .join(".")
        .join(stub.worker.file_name().unwrap());
    cached_probe(&stub.worker, ProbeKind::Version).unwrap();
    cached_probe(&noncanonical, ProbeKind::Version).unwrap();
    cached_probe(&noncanonical, ProbeKind::Floor).unwrap();
    assert_eq!(stub.counts(), (1, 1));
}

#[test]
fn management_reads_recorded_reasons_without_probing() {
    isolated_test("detection_tests::management_fixture", &[]);
}

#[tokio::test]
#[ignore = "executed in an isolated process with real probe stubs"]
async fn management_fixture() {
    use crate::tests::{
        response_result, test_machine_profile, test_module_state, test_storage_descriptor,
    };
    let cuda = Stub::new(refusing("cuda", "cuda_runtime_missing:libcublas.so.13"));
    let vulkan = Stub::new(refusing("vulkan", "vulkan_missing_feature:shaderFloat16"));
    env::set_var(worker_binary_env_var(CUDA_WORKER_ENGINE), &cuda.worker);
    env::set_var(worker_binary_env_var("owned-vulkan"), &vulkan.worker);
    let (root, descriptor) = test_storage_descriptor("detection-management");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("detection-os");
    store.observe_profile(&profile, 10, 1).unwrap();
    let mut state = test_module_state(store, profile);
    let state_mut = Arc::get_mut(&mut state).unwrap();
    let runtime = Arc::get_mut(&mut state_mut.runtime).unwrap();
    let (runnable, reasons) =
        detect_gpu_backends(Some(cuda.worker.clone()), Some(vulkan.worker.clone()));
    runtime
        .backends
        .set_runnable(runnable.iter().map(String::as_str));
    runtime.backends.set_refusals(reasons);
    // This fixture has no runnable GPU. Add any missing CUDA/Vulkan metadata so
    // catalog-list and download-refusal responses can expose the recorded reasons.
    // Cloned fingerprints and profiles are irrelevant here: download admission
    // refuses before installation or loading, and no serving lane is created.
    for entry in &mut runtime.release_catalog.models {
        for backend in ["cuda", "vulkan"] {
            if !entry.backends.iter().any(|row| row.backend == backend) {
                let mut row = entry.backends[0].clone();
                row.backend = backend.into();
                entry.backends.push(row);
            }
        }
    }
    for platform in [
        synapse_core::Platform::Linux,
        synapse_core::Platform::Windows,
    ] {
        assert_eq!(
            catalog_backend_reason(runtime, "cuda", platform),
            Some("runtime_missing")
        );
        assert_eq!(
            catalog_backend_reason(runtime, "vulkan", platform),
            Some("device_below_floor")
        );
        assert_eq!(
            catalog_backend_reason(runtime, "metal", platform),
            Some("not_supported_on_platform")
        );
        assert_eq!(
            catalog_backend_reason(runtime, "ane", platform),
            Some("not_supported_on_platform")
        );
    }
    for backend in ["cuda", "vulkan"] {
        assert_eq!(
            catalog_backend_reason(runtime, backend, synapse_core::Platform::MacOs),
            Some("not_supported_on_platform")
        );
        runtime.backends.add_runnable(backend);
        assert_eq!(
            catalog_backend_reason(runtime, backend, synapse_core::Platform::Linux),
            None
        );
        assert_eq!(
            catalog_backend_reason(runtime, backend, synapse_core::Platform::MacOs),
            Some("not_supported_on_platform")
        );
    }
    runtime.backends.set_runnable([]);
    let before = (cuda.counts(), vulkan.counts());
    let rows = response_result(
        models_catalog(state.clone(), json!({})).await,
        "models.catalog",
    );
    assert_eq!(rows["models"].as_array().unwrap().len(), 8);
    for row in rows["models"].as_array().unwrap() {
        if row["id"] == "bekko-embedding-a25m" {
            let lanes = row["backends"].as_array().unwrap();
            let cpu = lanes.iter().find(|lane| lane["backend"] == "cpu").unwrap();
            assert_eq!(cpu["runnable"], true);
            continue;
        }
        let download = response_result(
            models_download(state.clone(), json!({"catalog_id":row["id"]})).await,
            "models.download",
        );
        assert_eq!(download["error"]["code"], "backend_unavailable");
        for backend in ["cuda", "vulkan"] {
            let expected = if cfg!(target_os = "macos") {
                "not_supported_on_platform"
            } else if backend == "cuda" {
                "runtime_missing"
            } else {
                "device_below_floor"
            };
            let reported = row["backends"]
                .as_array()
                .unwrap()
                .iter()
                .find(|b| b["backend"] == backend)
                .unwrap();
            assert_eq!(reported["reason"], expected);
            let error_row = download["error"]["details"]["backends"]
                .as_array()
                .unwrap()
                .iter()
                .find(|b| b["backend"] == backend)
                .unwrap();
            assert_eq!(error_row["reason"], expected);
        }
        let lane_id = format!("{}-cuda", row["id"].as_str().unwrap());
        let refused = response_result(
            models_download(state.clone(), json!({"catalog_id":lane_id})).await,
            "models.download",
        );
        assert_eq!(refused["error"]["code"], "invalid_request");
    }
    assert_eq!((cuda.counts(), vulkan.counts()), before);
    assert_eq!(before, ((1, 1), (1, 1)));
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[cfg(not(target_os = "macos"))]
#[test]
fn a_startup_models_own_worker_program_does_not_decide_what_the_catalog_can_use() {
    isolated_test("detection_tests::startup_worker_program_fixture", &[]);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "executed in an isolated process with real probe stubs"]
fn startup_worker_program_fixture() {
    let works = json!({"version":version("cuda"),"floor":{"envelope":cuda_ok()}});
    let refuses = refusing("cuda", "cuda_no_driver");
    let catalog = Stub::new(works.clone());
    let startup = Stub::new(refuses.clone());
    env::set_var(worker_binary_env_var(CUDA_WORKER_ENGINE), &catalog.worker);
    let runtime = || {
        let config = serde_json::from_value(json!({"preload_models": [{
            "engine": CUDA_WORKER_ENGINE, "task": "embed", "model_id": "own-worker",
            "model_path": "model", "tokenizer_path": "tokenizer.json",
            "worker_bin": startup.worker,
        }]}))
        .unwrap();
        RuntimeState::from_catalog(config, Vec::new()).unwrap()
    };
    assert!(runtime().backends.is_runnable("cuda"));

    catalog.configure(refuses);
    startup.configure(works);
    forget_cached_probes(&catalog.worker);
    let backends = runtime().backends;
    assert!(!backends.is_runnable("cuda"));
    let refusal = backends.refusal("cuda", synapse_core::Platform::Linux);
    assert_eq!(refusal.unwrap().reason, "driver_missing");
    assert_eq!(startup.counts(), (0, 0), "the catalog never starts it");
}

#[cfg(not(target_os = "macos"))]
#[test]
fn a_driver_that_appears_while_the_engine_runs_makes_its_backend_usable() {
    isolated_test("detection_tests::late_driver_fixture", &[]);
}

#[cfg(not(target_os = "macos"))]
#[tokio::test]
#[ignore = "executed in an isolated process with real probe stubs"]
async fn late_driver_fixture() {
    use crate::tests::{test_machine_profile, test_module_state, test_storage_descriptor};
    let cuda = Stub::new(refusing("cuda", "cuda_driver_mismatch"));
    let vulkan = Stub::new(refusing("vulkan", "vulkan_no_device"));
    env::set_var(worker_binary_env_var(CUDA_WORKER_ENGINE), &cuda.worker);
    env::set_var(worker_binary_env_var("owned-vulkan"), &vulkan.worker);
    let (root, descriptor) = test_storage_descriptor("detection-late-driver");
    let store = Arc::new(SynapseStore::open(&descriptor).unwrap());
    let profile = test_machine_profile("detection-os");
    store.observe_profile(&profile, 10, 1).unwrap();
    let mut state = test_module_state(store, profile);
    let runtime = Arc::get_mut(&mut Arc::get_mut(&mut state).unwrap().runtime).unwrap();
    runtime.backends = backend_availability::BackendAvailability::detect();
    let checked = Instant::now();
    let refusal = |backend| {
        state
            .runtime
            .backends
            .refusal(backend, synapse_core::Platform::current())
    };
    let first = refusal("cuda").unwrap();
    assert_eq!(first.reason, "probe_failed");
    assert!(first.details.contains("restart the computer"), "{first}");

    let mut fixed = cuda_ok();
    fixed["observed"]["device_name"] = json!("Test GPU");
    fixed["observed"]["driver_version"] = json!("580.88");
    cuda.configure(json!({"version":version("cuda"),"floor":{"envelope":fixed}}));
    // Too early: the last result still answers and no worker is started.
    backend_availability::look_again_at(&state, checked);
    assert_eq!(refusal("cuda"), Some(first));
    assert_eq!(cuda.counts(), (1, 1));
    backend_availability::look_again_at(&state, checked + Duration::from_secs(61));
    let deadline = Instant::now() + Duration::from_secs(30);
    while refusal("cuda").is_some() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(refusal("cuda"), None);
    assert_eq!(cuda.counts(), (2, 2));
    assert_eq!(
        state
            .runtime
            .backends
            .gpu_driver("cuda", "gte-modernbert-base"),
        Some(json!({"device_name": "Test GPU", "driver_version": "580.88"}))
    );
    // Loading a CUDA model reads the new result too.
    ensure_owned_cuda_floor(Some(&cuda.worker)).unwrap();
    // A later look for a new driver that fails takes nothing away from a GPU in
    // use, so models must still load on it.
    cuda.configure(refusing("cuda", "cuda_probe_failed"));
    assert!(backend_check::look("cuda", CUDA_WORKER_ENGINE, true).is_err());
    ensure_owned_cuda_floor(Some(&cuda.worker)).unwrap();
    // Vulkan gave a clear refusal, so it wasn't asked again after a minute.
    assert_eq!(vulkan.counts(), (1, 1));
    // The new result also starts background checks of installed models. Windows
    // can't delete the store while they hold it open.
    while Arc::strong_count(&state) > 1 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

pub(crate) fn ack(storage: Option<Value>) -> ModuleHelloAckBody {
    ModuleHelloAckBody {
        negotiated_ver: PROTOCOL_VERSION,
        subc_ops: vec![],
        subc_capabilities: vec![],
        storage,
        machine_id: None,
        resume_token: None,
    }
}

#[tokio::test]
async fn a_failed_start_without_managed_settings_ends_with_its_error() {
    let handler = SynapseHandler::new("synapse-test".into());
    handler
        .on_hello_ack(&ack(Some(json!({"malformed":"storage"}))))
        .await;
    handler.begin_start(None, || Ok(ModuleConfig::default()));
    let error = handler.inner.startup.settled().await.unwrap_err();
    assert!(error.starts_with("json:"), "{error}");
    assert_eq!(handler.inner.initialize_count.load(Ordering::SeqCst), 1);
    assert!(handler.state().is_none());
}

#[cfg(not(target_os = "macos"))]
#[test]
fn joined_config_callbacks_initialize_once_off_executor() {
    isolated_test("detection_tests::joined_boot_fixture", &[]);
}

#[cfg(not(target_os = "macos"))]
#[test]
fn managed_settings_boot_uses_daemon_defaults_and_refuses_restart_changes() {
    isolated_test(
        "detection_tests::joined_boot_fixture",
        &[("SYNAPSE_TEST_MANAGED_SETTINGS", "1")],
    );
}

#[cfg(not(target_os = "macos"))]
#[tokio::test(flavor = "current_thread")]
#[ignore = "executed with isolated configuration and probe workers"]
async fn joined_boot_fixture() {
    use subc_client_rs::config::{ConfigStatus, CONFIG_GATE_CAPABILITY};

    let managed = env::var_os("SYNAPSE_TEST_MANAGED_SETTINGS").is_some();
    let cuda = Stub::new(Value::Null);
    let vulkan =
        Stub::new(json!({"version":version("none (vulkan disabled)"),"floor":{"sleep":true}}));
    cuda.configure(json!({"version":version("cuda"),"floor":{"ready":cuda.root.join("ready"),"release":cuda.root.join("release"),"envelope":cuda_ok()}}));
    let config = cuda.root.join("synapse.jsonc");
    fs::write(&config, r#"{"cache_max_bytes": 12345}"#).unwrap();
    env::set_var("SYNAPSE_CONFIG_PATH", config);
    env::set_var("CORTEXKIT_MODEL_CACHE", cuda.root.join("cache"));
    env::set_var(worker_binary_env_var(CUDA_WORKER_ENGINE), &cuda.worker);
    env::set_var(worker_binary_env_var("owned-vulkan"), &vulkan.worker);
    let descriptor = StorageDescriptor {
        module_id: "synapse-test".into(),
        storage_namespace: "default".into(),
        isolation: Isolation::Module,
        backend: StorageBackend::Sqlite {
            path: cuda.root.join("store.db").to_string_lossy().into(),
        },
    };
    let mut ack = ack(Some(serde_json::to_value(descriptor).unwrap()));
    if managed {
        ack.subc_capabilities.push(CONFIG_GATE_CAPABILITY.into());
    }
    let handler = SynapseHandler::new("synapse-test".into());
    handler.on_hello_ack(&ack).await;
    assert!(handler.state().is_none());
    let defaults = ConfigView::new(
        0,
        settings::schema().defaults(),
        BTreeMap::new(),
        vec![],
        ConfigStatus::Unstamped,
    );
    let apply = || async {
        if managed {
            handler.config_apply(defaults.clone()).await.unwrap();
        } else {
            handler.config_files().await;
        }
    };
    let waiting = async {
        // This loop polling while boot is still pending is the proof that boot
        // runs off the executor. The bound only turns a blocked executor into a
        // failure instead of a hang (a blocking boot would never be released),
        // so it must outlast a slow boot (store open, migrations, catalog sync)
        // on a loaded CI runner.
        let deadline = Instant::now() + Duration::from_secs(60);
        while !cuda.root.join("ready").exists() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let in_flight = cuda.root.join("ready").exists();
        let count = handler.inner.initialize_count.load(Ordering::SeqCst);
        let had_state = handler.state().is_some();
        fs::write(cuda.root.join("release"), "release").unwrap();
        assert!(
            in_flight,
            "initialize did not reach floor probe while executor remained responsive"
        );
        assert_eq!(count, 1);
        assert!(!had_state);
    };
    let ((), (), ()) = tokio::join!(apply(), apply(), waiting);
    // Settings are accepted before the engine has started with them.
    handler.inner.startup.settled().await.unwrap();
    let state = handler.state().expect("settings boot completes");
    let expected_cache_bytes = if managed {
        DEFAULT_CACHE_MAX_BYTES
    } else {
        12345
    };
    assert_eq!(state.runtime.cache_max_bytes, expected_cache_bytes);
    assert_eq!(handler.inner.initialize_count.load(Ordering::SeqCst), 1);
    apply().await;
    if managed {
        let mut pending = defaults.clone();
        pending.status = ConfigStatus::Pending;
        pending.effective["cache_max_bytes"] = json!(12345);
        let nack = handler.config_apply(pending).await.unwrap_err();
        assert!(nack[0].starts_with("/cache_max_bytes:"));
        assert_eq!(
            handler.state().unwrap().runtime.cache_max_bytes,
            expected_cache_bytes
        );
    }
    assert_eq!(handler.inner.initialize_count.load(Ordering::SeqCst), 1);
    assert_eq!(cuda.counts(), (1, 1));
    assert_eq!(vulkan.counts(), (1, 0));
}
