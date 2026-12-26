#!/usr/bin/env python3
"""Exercise CI's actual shell steps without compiling or loading model fixtures."""

import base64
import json
import os
import re
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text())
PORTABLE = yaml.safe_load((ROOT / ".github/workflows/portable.yml").read_text())
SETUP = yaml.safe_load((ROOT / ".github/actions/ci-rust/action.yml").read_text())
GUARDS = WORKFLOW["jobs"]["test"]["steps"]
STEPS = GUARDS + [s for job in PORTABLE["jobs"].values() for s in job["steps"]]
E2E_STEPS = WORKFLOW["jobs"]["e2e"]["steps"]


def step(name):
    return next(s for s in STEPS + E2E_STEPS if s.get("name") == name)


class E2eOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        cargo = self.root / "cargo"
        cargo.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "with Path('calls.jsonl').open('a') as f:\n"
            "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "selection = sys.argv[sys.argv.index('-E') + 1]\n"
            "if selection != 'not binary(skeleton_e2e)':\n"
            "    sys.exit(int(os.getenv('FAKE_STATUS', '0')))\n"
        )
        cargo.chmod(0o755)
        self.env = dict(os.environ)
        self.env.update(
            PATH=f"{self.root}{os.pathsep}{os.environ['PATH']}",
            SYNAPSE_TEST_CRATES="-p synapse-module -p synapse-worker-llama",
        )
        self.env.pop("FAKE_STATUS", None)

    def run_step(self, name, platform="linux", partition="1/1"):
        script = (step(name)["run"].replace("${{ matrix.name }}", platform)
                  .replace("${{ inputs.platform }}", platform)
                  .replace("${{ matrix.partition }}", partition))
        return subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", script],
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
        )

    def test_push_partitions_once_and_nightly_runs_only_the_e2e_binary(self):
        for platform in ("linux", "windows"):
            with self.subTest(platform=platform):
                (self.root / "calls.jsonl").unlink(missing_ok=True)
                partitions = json.loads(WORKFLOW["jobs"][f"{platform}-checks"]["with"]["partitions"])
                for partition in partitions:
                    run = self.run_step("nextest", platform, partition)
                    self.assertEqual(run.returncode, 0, run.stderr)
                e2e = self.run_step("skeleton e2e", platform)
                self.assertEqual(e2e.returncode, 0, e2e.stderr)
                calls = [json.loads(line) for line in (self.root / "calls.jsonl").read_text().splitlines()]
                self.assertEqual(len(calls), len(partitions) + 1)
                self.assertEqual([call[call.index("-E") + 1] for call in calls],
                                 ["not binary(skeleton_e2e)"] * len(partitions) + ["binary(skeleton_e2e)"])
                self.assertEqual([call[call.index("--partition") + 1] for call in calls[:-1]],
                                 [f"count:{partition}" for partition in partitions])
                for call in calls[:-1]:
                    self.assertEqual(call[call.index("--retries") + 1], "0")
                # Push tests use a cheaper release-derived Cargo profile; nightly
                # whole-process fixtures still exercise the actual release build.
                for call in calls[:-1]:
                    self.assertNotIn("--release", call)
                    self.assertEqual("--cargo-profile" in call, platform == "windows")
                    if platform == "windows":
                        self.assertEqual(call[call.index("--cargo-profile") + 1], "ci-test")
                self.assertEqual("--release" in calls[-1], platform == "windows")
                self.assertIn("--no-capture", calls[-1], "whole-process fixtures must remain serial")
                # The e2e targets require the e2e feature; only the nightly lane builds them.
                self.assertIn("e2e", calls[-1][calls[-1].index("--features") + 1].split(","))
                for call in calls[:-1]:
                    self.assertEqual(call[call.index("--features") + 1], "synapse-module/test-support")
                for call in calls:
                    self.assertIn("--locked", call)

    def test_nextest_failure_fails_the_e2e_step(self):
        self.env["FAKE_STATUS"] = "42"
        run = self.run_step("skeleton e2e")
        self.assertEqual(run.returncode, 42, run.stderr)

    def test_parity_cache_precedes_tests_and_covers_its_target(self):
        cache = step("Restore parity Rust cache")
        self.assertLess(STEPS.index(cache), STEPS.index(step("Parity manifest and evaluator tests")))
        self.assertEqual(cache["with"]["workspaces"], "synapse/bench/parity -> target")
        root_cache = next(s for s in SETUP["runs"]["steps"] if s.get("uses") == "Swatinem/rust-cache@v2"
                          and s["with"].get("workspaces") == "synapse")
        self.assertNotEqual(cache["with"]["prefix-key"], root_cache["with"]["prefix-key"])


class ReleaseTargetsTests(unittest.TestCase):
    def test_linux_arm_sdk_provides_spirv_headers_cmake_package(self):
        candidate = yaml.safe_load((ROOT / ".github/workflows/release-candidate.yml").read_text())
        build = candidate["jobs"]["build"]
        setup = next(s for s in build["steps"] if s.get("name") == "Install verified Linux Vulkan SDK and Rocky 8 loader")
        arm = next(row for row in build["strategy"]["matrix"]["include"] if row["os_arch"] == "linux-arm64")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sdk = root / "vulkan" / arm["vulkan_sdk_dir"]
            sdk_root = sdk.parent
            config = Path("share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake")
            header = Path("include/spirv/unified1/spirv.h")
            for path in (config, header):
                source = sdk_root / "x86_64" / path
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text(f"fixture for {path.name}\n")

            # Stand in for downloading, verifying and compiling the SDK; run
            # the real step to check the layout CMake will receive.
            helper = sdk_root / "vulkansdk"
            helper.write_text('#!/bin/bash\ncd "$(dirname "$0")"\n'
                              'mkdir -p aarch64/{bin,include,lib}\n'
                              'touch aarch64/bin/glslc && chmod +x aarch64/bin/glslc\n')
            helper.chmod(0o755)
            stubs = """
curl() { :; }
python3() { :; }
7z() { :; }
cpio() { mkdir -p usr/lib64 && touch usr/lib64/libvulkan.so.1; }
"""
            env = dict(os.environ, RUNNER_TEMP=temp, GITHUB_ENV=str(root / "env"),
                       RUST_TARGET=arm["rust_target"], VULKAN_LINUX_SDK_DIR=arm["vulkan_sdk_dir"],
                       VULKAN_LINUX_URL="unused", VULKAN_LINUX_SHA256="unused",
                       VULKAN_LOADER_URL="unused", VULKAN_LOADER_SHA256="unused")
            run = subprocess.run(["bash", "-c", stubs + setup["run"]], cwd=root, env=env,
                                 text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn(f"VULKAN_SDK={sdk}", (root / "env").read_text().splitlines())
            for path in (header, config):
                self.assertTrue((sdk / path).is_file(), f"SDK is missing {path}")
                self.assertEqual((sdk / path).read_bytes(), (sdk_root / "x86_64" / path).read_bytes())

    def test_release_build_selects_only_shipped_rust_binaries(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/release-candidate.yml").read_text())
        job = workflow["jobs"]["build"]
        build = next(s for s in job["steps"] if s.get("name") == "Build release assets with Cargo")
        build_cuda = next(s for s in job["steps"] if s.get("name") == "Build the Linux CUDA worker on glibc 2.28")
        inventory = json.loads((ROOT / "bench/parity/release-assets.json").read_text())["assets"]
        llama = "ck-synapse-worker-llama"
        rows = job["strategy"]["matrix"]["include"]
        runners = {"linux-x64": "ubuntu-24.04", "linux-arm64": "ubuntu-24.04-arm",
                   "windows-x64": "windows-2025", "windows-arm64": "windows-11-arm",
                   "darwin-arm64": "macos-15"}
        self.assertCountEqual([row["os_arch"] for row in rows], runners)
        for matrix in rows:
            platform = matrix["os_arch"]
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                cargo = root / "cargo"
                cargo.write_text("#!/usr/bin/env python3\nimport json, os, sys\n"
                                 "from pathlib import Path\n"
                                 "with Path('calls.jsonl').open('a') as output:\n"
                                 "    output.write(json.dumps([sys.argv[1:], os.getenv('CMAKE_GENERATOR'), "
                                 "os.getenv('CARGO_BUILD_BUILD_DIR'), "
                                 "os.getenv('CC_aarch64_pc_windows_msvc'), "
                                 "os.getenv('CXXFLAGS_aarch64_pc_windows_msvc')]) + '\\n')\n")
                cargo.chmod(0o755)
                script = build["run"]
                for key in ("packages", "features", "binaries", "llama_features"):
                    script = script.replace("${{ matrix." + key + " }}", matrix.get(key, ""))
                self.assertEqual(matrix["runner"], runners[platform])
                runner_os = {"linux": "Linux", "windows": "Windows", "darwin": "macOS"}[platform.split("-")[0]]
                env = dict(os.environ, PATH=f"{root}{os.pathsep}{os.environ['PATH']}", RUNNER_OS=runner_os,
                           RUST_TARGET=matrix.get("rust_target", ""))
                if runner_os == "Windows":
                    cygpath = root / "cygpath"
                    cygpath.write_text("#!/bin/bash\n[[ $1 == -u || $1 == -m ]] || exit 1\nprintf '%s\\n' \"$2\"\n")
                    cygpath.chmod(0o755)
                    env["MSVC_LINKER"] = str(root / "MSVC bin" / "link.exe")
                    llvm = root / "MSVC llvm"
                    llvm.mkdir()
                    (llvm / "clang-cl.exe").write_text("")
                    env["LIBCLANG_PATH"] = str(llvm)
                for name in ("CMAKE_GENERATOR", "CARGO_BUILD_BUILD_DIR", "CC_aarch64_pc_windows_msvc",
                             "CXXFLAGS_aarch64_pc_windows_msvc"):
                    env.pop(name, None)
                result = subprocess.run(["bash", "-e", "-o", "pipefail", "-c", script],
                                        cwd=root, env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
                self.assertEqual(len(calls), 2, "llama must build separately from the owned GPU workers")
                owned, llama_call = calls
                owned_args, llama_args = owned[0], llama_call[0]
                selected = [args[i + 1] for args in (owned_args, llama_args)
                            for i, arg in enumerate(args) if arg == "--bin"]
                if runner_os == "Linux":
                    self.assertNotIn("ck-synapse-worker-cuda", selected)
                    self.assertEqual(build_cuda["if"], "runner.os == 'Linux'")
                    self.assertRegex(matrix["cuda_build_image"], r"-rockylinux8@sha256:[a-f0-9]{64}$")
                    cuda_script = "scripts/build-linux-cuda-release.sh"
                    self.assertIn(f'"$CUDA_BUILD_IMAGE" {cuda_script}', build_cuda["run"])
                    cuda_builds = [shlex.split(line) for line in (ROOT / cuda_script).read_text()
                                   .replace("\\\n", "").splitlines() if line.startswith("cargo build ")]
                    self.assertEqual(cuda_builds, [["cargo", "build", "--release", "--locked", "--target", "$RUST_TARGET",
                                                    "-p", "synapse-worker-cuda", "--features", "cuda", "--bin",
                                                    "ck-synapse-worker-cuda"]])
                    selected.append(cuda_builds[0][-1])
                self.assertIn("ck-synapse", selected)
                self.assertCountEqual(selected, matrix["binaries"].split())
                self.assertCountEqual(selected, [entry["binary"].removesuffix(".exe") for entry in inventory
                                                 if entry["asset"].endswith(f"-{platform}.zip")])
                self.assertTrue(all(name.startswith("ck-") for name in selected))
                self.assertTrue(set(selected).isdisjoint({"inline_embed_throughput", "subc_call",
                                                          "synapse-worker-timeout-mock"}))
                build_args = ["build", "--release", "--locked"]
                if runner_os == "Linux":
                    build_args = ["zigbuild", "--release", "--locked", "--target", f"{matrix['rust_target']}.2.28"]
                    target_arch = "aarch64" if platform == "linux-arm64" else "x86_64"
                    self.assertEqual(matrix["rust_target"], f"{target_arch}-unknown-linux-gnu")
                elif platform == "windows-arm64":
                    build_args += ["--target", "aarch64-pc-windows-msvc"]
                    self.assertNotIn("ck-synapse-worker-cuda", selected)
                elif platform == "windows-x64":
                    # An explicit target keeps +crt-static off the host build tools.
                    build_args += ["--target", "x86_64-pc-windows-msvc"]
                for args in (owned_args, llama_args):
                    self.assertEqual(args[:len(build_args)], build_args)
                self.assertNotIn("synapse-worker-llama", owned_args)
                expected = build_args + ["-p", "synapse-worker-llama"]
                if runner_os != "macOS":
                    expected += ["--no-default-features", "--features", "vulkan"]
                    owned_features = ["synapse-worker-vulkan/vulkan"]
                    if platform == "windows-x64":
                        owned_features.insert(0, "synapse-worker-cuda/cuda")
                    self.assertEqual([owned_args[i + 1] for i, arg in enumerate(owned_args) if arg == "--features"],
                                     owned_features)
                self.assertEqual(llama_args, expected + ["--bin", llama])
                self.assertEqual(owned[1:], [None, None, None, None])
                # ggml refuses MSVC's cl.exe on Arm, so only Windows Arm's llama build uses clang-cl.
                clang_cl = str(root / "MSVC llvm" / "clang-cl.exe") if platform == "windows-arm64" else None
                eh = "-EHsc" if platform == "windows-arm64" else None
                self.assertEqual(llama_call[1:], ["Ninja", "D:/t", clang_cl, eh] if runner_os == "Windows"
                                 else [None, None, None, None])

    def test_linux_and_arm_smokes_use_packaged_assets_on_native_runners(self):
        candidate = yaml.safe_load((ROOT / ".github/workflows/release-candidate.yml").read_text())
        release = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
        steps = candidate["jobs"]["build"]["steps"]
        names = {s["name"]: i for i, s in enumerate(steps) if "name" in s}
        package = names["Package root-level binaries and shasum-format sidecars"]
        smoke = names["Smoke-test packaged Linux and Arm binaries outside the asset directory"]
        upload = names["Upload assets to candidate draft"]
        self.assertLess(package, smoke)
        self.assertLess(smoke, upload)
        self.assertEqual(steps[smoke]["if"], "runner.os == 'Linux' || matrix.os_arch == 'windows-arm64'")
        self.assertIn('extract --os-arch "$OS_ARCH" --downloads dist', steps[smoke]["run"])
        self.assertIn('stage-linux-cuda-runtime.py "$staging"', steps[package]["run"])
        self.assertIn('smoke.py "$RUNNER_TEMP/extracted/$OS_ARCH" "$SOURCE_COMMIT"', steps[smoke]["run"])
        tag_smoke = release["jobs"]["smoke"]
        matrix = {row["arch"]: row["os"] for row in tag_smoke["strategy"]["matrix"]["include"]}
        self.assertEqual(matrix["linux-arm64"], "ubuntu-24.04-arm")
        self.assertEqual(matrix["windows-arm64"], "windows-11-arm")
        self.assertEqual(release["jobs"]["promote"]["needs"], ["validate", "smoke"])

    def test_release_checks_per_program_notices_before_upload(self):
        candidate = yaml.safe_load((ROOT / ".github/workflows/release-candidate.yml").read_text())
        job = candidate["jobs"]["build"]
        steps = job["steps"]
        action = "cortexkit/commons/.github/actions/third-party-notices@"
        indices = [i for i, step in enumerate(steps) if step.get("uses", "").startswith(action)]
        pins = {steps[i]["uses"].removeprefix(action) for i in indices}
        self.assertEqual(len(pins), 1)
        self.assertRegex(next(iter(pins)), r"^[a-f0-9]{40}$")
        packages = {
            "ck-synapse": ("synapse-module", "", "runner.os != 'macOS'", "", ""),
            "ck-synapse-worker-llama": ("synapse-worker-llama", "", "", "${{ matrix.llama_features && 'vulkan' || '' }}",
                                       "${{ matrix.llama_features != '' }}"),
            "ck-synapse-worker-cuda": ("synapse-worker-cuda", "runner.os == 'Linux' || matrix.os_arch == 'windows-x64'",
                                      "runner.os == 'Linux' || matrix.os_arch == 'windows-x64'", "cuda", ""),
            "ck-synapse-worker-vulkan": ("synapse-worker-vulkan", "runner.os != 'macOS'", "runner.os != 'macOS'", "vulkan", ""),
            "ck-synapse-worker-ane-direct": ("synapse-worker-ane-direct", "runner.os == 'macOS'", "runner.os == 'macOS'", "", ""),
        }
        self.assertCountEqual([steps[i]["with"]["program-name"] for i in indices], list(packages) * 2)
        names = {step.get("name"): i for i, step in enumerate(steps)}
        windows_cuda = names["Package Windows CUDA with runtime manifests and licenses"]
        package = names["Package root-level binaries and shasum-format sidecars"]
        upload = names["Upload assets to candidate draft"]
        self.assertIn('cp "release-notices/$bin/THIRD-PARTY-NOTICES.md" "$staging/"', steps[package]["run"])
        self.assertIn("-Notices release-notices/ck-synapse-worker-cuda/THIRD-PARTY-NOTICES.md", steps[windows_cuda]["run"])
        self.assertLess(names["Require ZIP notices for the platform inventory"], upload)
        for program, (crate, gen_condition, check_condition, features, no_defaults) in packages.items():
            with self.subTest(program=program):
                generate, check = [i for i in indices if steps[i]["with"]["program-name"] == program]
                self.assertLess(generate, windows_cuda)
                self.assertLess(package, check)
                self.assertLess(check, upload)
                gen_options = steps[generate]["with"].copy()
                check_options = steps[check]["with"].copy()
                self.assertEqual(gen_options.pop("output"), f"release-notices/{program}/THIRD-PARTY-NOTICES.md")
                self.assertEqual(check_options.pop("archive"), f"dist/{program}-${{{{ matrix.os_arch }}}}.zip")
                self.assertEqual(check_options.pop("mode"), "check")
                self.assertEqual(gen_options, check_options)
                self.assertEqual(gen_options["manifest-paths"], f"crates/{crate}/Cargo.toml")
                self.assertEqual(gen_options.get("features", ""), features)
                self.assertEqual(gen_options.get("no-default-features", ""), no_defaults)
                component_files = {"ck-synapse-worker-ane-direct": "ane.json", "ck-synapse-worker-cuda": "cuda.json",
                                   "ck-synapse-worker-llama": "llama.json", "ck-synapse-worker-vulkan": "vulkan.json"}
                self.assertEqual(gen_options.get("components", "components.json"), component_files.get(program, "components.json"))
                target = {"ck-synapse-worker-ane-direct": "aarch64-apple-darwin",
                          "ck-synapse-worker-cuda": "${{ matrix.rust_target }}"}
                self.assertEqual(gen_options["target"], target.get(program, "${{ env.ZIG_NOTICE_TARGET }}"))
                self.assertEqual(gen_options.get("linker", ""),
                                 "" if program in target else "${{ runner.os == 'Linux' && 'zig' || '' }}")
                self.assertEqual(steps[generate].get("if", ""), gen_condition)
                self.assertEqual(steps[check].get("if", ""), check_condition)
                self.assertEqual(steps[generate].get("env"), steps[check].get("env"))

    def test_reconversion_downloads_only_the_files_it_names(self):
        candidate = yaml.safe_load((ROOT / ".github/workflows/release-candidate.yml").read_text())
        steps = candidate["jobs"]["reconvert"]["steps"]
        download = next(s for s in steps if s.get("name", "").startswith("Download "))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            venv = root / "reconvert-venv/bin"
            venv.mkdir(parents=True)
            (venv / "pip").write_text("#!/bin/sh\n")
            (venv / "python").write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n")
            for tool in venv.iterdir():
                tool.chmod(0o755)
            (root / "huggingface_hub.py").write_text(
                "import json\n"
                "def record(**request):\n"
                "    with open('requests.jsonl', 'a') as out:\n"
                "        out.write(json.dumps(request) + '\\n')\n"
                "hf_hub_download = snapshot_download = record\n"
            )
            # A step that read the whole model list from here would ask for other files.
            parity = root / "bench/parity"
            parity.mkdir(parents=True)
            (parity / "models.json").write_bytes((ROOT / "bench/parity/models.json").read_bytes())
            stubs = """
python3() { :; }
cargo() {
  [[ "$*" == *"--bin parity-manifest -- reconvert --inputs" ]] || return 1
  printf 'owner/one rev-1 model.safetensors\nowner/two rev-2 model.safetensors\n'
}
"""
            env = dict(os.environ, RUNNER_TEMP=temp, GITHUB_ENV=str(root / "env"), PYTHONPATH=temp)
            run = subprocess.run(["bash", "-c", stubs + download["run"]], cwd=root, env=env,
                                 text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            cache = str(root / "reconvert-hub")
            self.assertEqual([json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()],
                             [{"repo_id": repo, "revision": revision, "filename": "model.safetensors", "cache_dir": cache}
                              for repo, revision in (("owner/one", "rev-1"), ("owner/two", "rev-2"))])

    def test_draft_is_complete_only_after_the_last_job(self):
        candidate = yaml.safe_load((ROOT / ".github/workflows/release-candidate.yml").read_text())
        jobs = candidate["jobs"]
        inventory = json.loads((ROOT / "bench/parity/release-assets.json").read_text())
        expected = {entry["asset"] + suffix for entry in inventory["assets"]
                    for suffix in ("", inventory["sidecar_suffix"])}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft, artifact = root / "draft", root / "release-manifest"
            for directory in (root / "dist", draft, artifact):
                directory.mkdir()
            for name in expected:
                (root / "dist" / name).write_text(f"built {name}")
            stubs = """
gh() {
  [[ "$1 $2 $3" == "release upload candidate-commit" ]] || return 1
  shift 3
  local file
  for file in "$@"; do
    [[ $file == --clobber ]] || cp "$file" "$RUNNER_TEMP/draft/"
  done
}
"""
            env = dict(os.environ, RUNNER_TEMP=temp, SOURCE_COMMIT="commit")

            def run_uploads(job):
                for step in jobs[job]["steps"]:
                    if step.get("uses", "").startswith("actions/upload-artifact@"):
                        for path in root.glob(step["with"]["path"]):
                            shutil.copy(path, artifact)
                    if "gh release upload" in step.get("run", ""):
                        run = subprocess.run(["bash", "-e", "-c", stubs + step["run"]], cwd=root, env=env,
                                             text=True, capture_output=True)
                        self.assertEqual(run.returncode, 0, run.stderr)
                return {path.name for path in draft.iterdir()}

            self.assertEqual(expected - run_uploads("build"),
                             {"release-manifest.json", "release-manifest.json.sha256"})
            self.assertCountEqual(jobs["inventory"]["needs"], ["build", "reconvert"])
            self.assertEqual(run_uploads("inventory"), expected)
            for name in expected:
                self.assertEqual((draft / name).read_text(), f"built {name}")

    def test_windows_probes_use_system_loader_setup_not_sdk_setup(self):
        candidate = yaml.safe_load((ROOT / ".github/workflows/release-candidate.yml").read_text())
        release = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
        runtime = "./scripts/install-release-windows-vulkan-runtime.ps1"
        for job, probe, arch in (
            (candidate["jobs"]["build"], "Hosted protocol integration tests", "OS_ARCH"),
            (release["jobs"]["smoke"], "Assert exact version and no-GPU refusal contracts", "ARCH"),
        ):
            with self.subTest(probe=probe):
                steps = job["steps"]
                setup = next(s for s in steps if s.get("run") == f"{runtime} -OsArch $env:{arch}")
                self.assertEqual(setup["if"], "runner.os == 'Windows'")
                self.assertEqual(setup["shell"], "pwsh")
                self.assertLess(steps.index(setup), next(i for i, s in enumerate(steps) if s.get("name") == probe))

    def test_macos_app_workflow_signs_workers_packs_app_and_cleans_up(self):
        candidate = yaml.safe_load((ROOT / ".github/workflows/release-candidate.yml").read_text())
        steps = candidate["jobs"]["build"]["steps"]
        app_action = "cortexkit/commons/.github/actions/macos-module-app@"
        app_indices = [i for i, s in enumerate(steps) if s.get("uses", "").startswith(app_action)]
        self.assertEqual(len(app_indices), 2, "expected one build and one check use of macos-module-app")
        pins = {steps[i]["uses"][len(app_action):] for i in app_indices}
        self.assertEqual(len(pins), 1)
        pin = next(iter(pins))
        self.assertRegex(pin, r"^[0-9a-f]{40}$")
        for i in app_indices:
            self.assertEqual(steps[i].get("if"), "runner.os == 'macOS'")

        build_apps = [steps[i] for i in app_indices if steps[i]["with"].get("mode", "build") != "check"]
        check_apps = [s for s in (steps[i] for i in app_indices) if s["with"].get("mode") == "check"]
        self.assertEqual(len(build_apps), 1)
        self.assertEqual(len(check_apps), 1)
        build_app, check_app = build_apps[0], check_apps[0]

        by_name = {s.get("name"): s for s in steps if "name" in s}
        import_step = by_name["Import the macOS signing certificate"]
        sign_workers = by_name["Sign the macOS workers with the Developer ID"]
        package = by_name["Package root-level binaries and shasum-format sidecars"]
        notarize_workers = next(s for s in steps if "macos-sign-notarize.sh notarize" in s.get("run", ""))
        version_step = by_name["Read the module version"]
        put_dist = by_name["Put the macOS engine ZIP and checksum into dist"]
        check_zip = by_name["Check the finished macOS engine app ZIP"]
        cleanup = by_name["Remove the macOS signing keychain and key"]
        inventory = by_name["Require ZIP notices for the platform inventory"]

        self.assertIs(check_zip, check_app)
        for step in (import_step, sign_workers, notarize_workers, version_step, put_dist):
            self.assertEqual(step.get("if"), "runner.os == 'macOS'", step["name"])
        self.assertIn("always()", cleanup["if"])
        self.assertIn("runner.os == 'macOS'", cleanup["if"])

        # Ordered chain: import -> sign workers -> app -> check -> removal (immediately after check).
        order = [steps.index(s) for s in (import_step, sign_workers, build_app, check_app, cleanup)]
        self.assertEqual(order, sorted(set(order)), "app signing chain out of order")
        self.assertLess(steps.index(sign_workers), steps.index(package))
        self.assertLess(steps.index(package), steps.index(build_app))
        self.assertLess(steps.index(build_app), steps.index(put_dist))
        self.assertLess(steps.index(put_dist), steps.index(check_app))
        self.assertEqual(steps.index(cleanup), steps.index(check_app) + 1,
                         "removal must run right after the last step needing keychain and key")
        self.assertLess(steps.index(notarize_workers), steps.index(cleanup))
        self.assertLess(steps.index(put_dist), steps.index(inventory))

        self.assertEqual(import_step["env"], {
            "DEVELOPER_ID_APPLICATION_CERTIFICATE_BASE64": "${{ secrets.DEVELOPER_ID_APPLICATION_CERTIFICATE_BASE64 }}",
            "DEVELOPER_ID_APPLICATION_CERTIFICATE_PASSWORD": "${{ secrets.DEVELOPER_ID_APPLICATION_CERTIFICATE_PASSWORD }}",
            "APP_STORE_CONNECT_API_KEY": "${{ secrets.APP_STORE_CONNECT_API_KEY }}",
        })
        self.assertNotIn("secrets.", str(sign_workers.get("env", {})))
        self.assertNotIn("secrets.", sign_workers["run"])
        sign_args = shlex.split(sign_workers["run"])
        self.assertEqual(sign_args[1:3], ["sign", "$RELEASE_DIR"])
        self.assertEqual(sign_args[3:], ["ck-synapse-worker-llama", "ck-synapse-worker-ane-direct"])
        self.assertIn("ck-synapse-worker-llama-darwin-arm64.zip", notarize_workers["run"])
        self.assertIn("ck-synapse-worker-ane-direct-darwin-arm64.zip", notarize_workers["run"])
        self.assertNotIn("ck-synapse-darwin-arm64.zip", notarize_workers["run"])
        self.assertNotIn("DEVELOPER_ID_APPLICATION_CERTIFICATE", str(notarize_workers.get("env", {})))

        opts = build_app["with"]
        self.assertEqual(opts["module-id"], "synapse")
        self.assertEqual(opts["program"], "${{ env.RELEASE_DIR }}/ck-synapse")
        self.assertEqual(opts["version"], "${{ steps.module_version.outputs.version }}")
        self.assertEqual(opts["notices"], "release-notices/ck-synapse/THIRD-PARTY-NOTICES.md")
        self.assertEqual(opts["api-key-path"], "${{ runner.temp }}/app-store-connect.p8")
        self.assertEqual(opts["api-key-id"], "${{ secrets.APP_STORE_CONNECT_API_KEY_ID }}")
        self.assertEqual(opts["api-issuer-id"], "${{ secrets.APP_STORE_CONNECT_API_ISSUER_ID }}")
        self.assertEqual(opts.get("asset-name", "ck-synapse"), "ck-synapse")
        self.assertNotIn("secrets.", str(build_app.get("env", {})))

        check_opts = check_app["with"]
        self.assertEqual(check_opts["module-id"], "synapse")
        self.assertEqual(check_opts["archive"], "dist/ck-synapse-darwin-arm64.zip")
        self.assertEqual(check_opts["version"], opts["version"])
        self.assertEqual(check_opts["notices"], opts["notices"])
        self.assertEqual(check_opts["team-id"], "5R5846NBPW")
        self.assertNotIn("secrets.", str(check_opts))
        self.assertNotIn("secrets.", str(cleanup.get("env", {})))
        self.assertNotIn("secrets.", cleanup["run"])

        # The version step reads the crate version, not a hardcoded string.
        with tempfile.TemporaryDirectory() as temp:
            github_output = Path(temp) / "out"
            github_output.touch()
            run = subprocess.run(["bash", "-e", "-o", "pipefail", "-c", version_step["run"]],
                                 cwd=ROOT, env=dict(os.environ, GITHUB_OUTPUT=str(github_output)),
                                 text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            cargo_text = (ROOT / "crates/synapse-module/Cargo.toml").read_text()
            expected_version = re.search(r'^version = "([^"]+)"$', cargo_text, re.M).group(1)
            self.assertEqual(github_output.read_text().strip(), f"version={expected_version}")

        # Package step packs bare workers on macOS, leaves ck-synapse to the app step,
        # and packs ck-synapse as before on Linux. Then put_dist places the app ZIP in dist.
        seven_z = """#!/usr/bin/env python3
import sys, zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[3], 'w') as archive:
    for path in Path('.').iterdir():
        if path.is_file():
            archive.write(path, path.name)
"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = root / "tools"
            tools.mkdir()
            (tools / "7z").write_text(seven_z)
            (tools / "7z").chmod(0o755)
            (root / "scripts").mkdir()
            (root / "scripts" / "stage-linux-cuda-runtime.py").write_text("")
            release_dir = root / "target" / "release"
            release_dir.mkdir(parents=True)
            all_bins = sorted({b for row in candidate["jobs"]["build"]["strategy"]["matrix"]["include"]
                               for b in row["binaries"].split()})
            for binary in all_bins:
                (release_dir / binary).write_text(f"binary {binary}")
                notices = root / "release-notices" / binary / "THIRD-PARTY-NOTICES.md"
                notices.parent.mkdir(parents=True)
                notices.write_text(f"notices {binary}")

            env = dict(os.environ, PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
                       RELEASE_DIR="target/release", PYTHON="python3", CUBLAS_DIR="/tmp/cublas/lib")

            def run_bash(script, extra_env):
                return subprocess.run(["bash", "-e", "-o", "pipefail", "-c", script], cwd=root,
                                      env=dict(env, **extra_env), text=True, capture_output=True)

            mac_bins = "ck-synapse ck-synapse-worker-llama ck-synapse-worker-ane-direct"
            result = run_bash(package["run"], {"OS_ARCH": "darwin-arm64", "BINARIES": mac_bins})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((root / "dist/ck-synapse-darwin-arm64.zip").exists())
            self.assertFalse((root / "dist/ck-synapse-darwin-arm64.zip.sha256").exists())
            for worker in ("ck-synapse-worker-llama", "ck-synapse-worker-ane-direct"):
                self.assertTrue((root / f"dist/{worker}-darwin-arm64.zip").is_file())
                self.assertTrue((root / f"dist/{worker}-darwin-arm64.zip.sha256").is_file())

            linux_bins = "ck-synapse ck-synapse-worker-llama ck-synapse-worker-cuda ck-synapse-worker-vulkan"
            result = run_bash(package["run"], {"OS_ARCH": "linux-x64", "BINARIES": linux_bins})
            self.assertEqual(result.returncode, 0, result.stderr)
            for binary in linux_bins.split():
                self.assertTrue((root / f"dist/{binary}-linux-x64.zip").is_file(), binary)
                self.assertTrue((root / f"dist/{binary}-linux-x64.zip.sha256").is_file(), binary)

            (root / "macos-app" / "Local AI Engine.app").mkdir(parents=True)
            (root / "macos-app" / "ck-synapse-darwin-arm64.zip").write_bytes(b"app zip")
            (root / "macos-app" / "ck-synapse-darwin-arm64.zip.sha256").write_text("digest  ck-synapse-darwin-arm64.zip\n")
            result = run_bash(put_dist["run"], {})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "dist/ck-synapse-darwin-arm64.zip").read_bytes(), b"app zip")
            self.assertTrue((root / "dist/ck-synapse-darwin-arm64.zip.sha256").is_file())
            self.assertFalse((root / "macos-app").exists())
            self.assertFalse((root / "dist/Local AI Engine.app").exists())

    def test_macos_sign_notarize_script_keychain_lifecycle_and_secret_hygiene(self):
        script = ROOT / "scripts/macos-sign-notarize.sh"
        syntax = subprocess.run(["bash", "-n", str(script)], text=True, capture_output=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        security_stub = '''#!/usr/bin/env python3
import os, sys
from pathlib import Path

state = Path(os.environ["SECURITY_FAKE_DIR"])
state.mkdir(parents=True, exist_ok=True)
search_file = state / "search-list"
if not search_file.exists():
    search_file.write_text("/Users/build/Library/Keychains/login.keychain-db\\n/Library/Keychains/System.keychain\\n")
args = sys.argv[1:]

def read_search():
    return [line for line in search_file.read_text().splitlines() if line]

def write_search(items):
    search_file.write_text("".join(f"{item}\\n" for item in items))

if args[0] == "list-keychains":
    if "-s" in args:
        write_search(args[args.index("-s") + 1:])
    else:
        for item in read_search():
            print(f'    "{item}"')
elif args[0] == "create-keychain":
    path = args[-1]
    Path(path).write_text("keychain")
elif args[0] == "set-keychain-settings":
    if len(args) != 2 or not Path(args[1]).exists():
        sys.exit(6)
    Path(args[1] + ".stays-open").write_text("yes")
elif args[0] == "unlock-keychain":
    if not Path(args[-1]).exists():
        sys.exit(3)
elif args[0] == "import":
    if os.environ.get("FAKE_FAIL_IMPORT") == "1":
        print("simulated import failure", file=sys.stderr)
        sys.exit(42)
    keychain = args[args.index("-k") + 1]
    if not Path(args[1]).exists() or not Path(keychain).exists():
        sys.exit(4)
    Path(keychain + ".imported").write_text("yes")
elif args[0] == "set-key-partition-list":
    pass
elif args[0] == "find-identity":
    keychain = args[-1]
    if Path(keychain + ".imported").exists():
        print('  1) AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA "Developer ID Application: Example Org (TEAM123456)"')
elif args[0] == "delete-keychain":
    path = args[-1]
    if os.path.lexists(path):
        os.unlink(path)
    if os.path.lexists(path + ".imported"):
        os.unlink(path + ".imported")
    write_search([item for item in read_search() if item != path])
else:
    sys.exit(f"unexpected security args: {args}")
'''
        codesign_stub = '''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with Path(os.environ["CODESIGN_LOG"]).open("a") as log:
    log.write(json.dumps(args) + "\\n")
if "--verify" in args:
    sys.exit(0)
if "-d" in args and "--verbose=4" in args:
    name = Path(args[-1]).name
    print(f"Identifier={name}")
    print("Authority=Developer ID Application: Example Org (TEAM123456)")
    print("Timestamp=Jan 1, 2026 at 00:00:00")
    print("CodeDirectory v=20500 size=100 flags=0x10000(runtime) hashes=1+2 location=embedded")
    sys.exit(0)
if "-d" in args and "--entitlements" in args:
    sys.exit(0)
if "--keychain" not in args or "--sign" not in args:
    sys.exit(5)
sys.exit(0)
'''
        openssl_stub = "#!/usr/bin/env python3\nprint('b' * 64)\n"
        base64_stub = (
            "#!/usr/bin/env python3\n"
            "import base64, sys\n"
            "assert sys.argv[1:] == ['-D'], sys.argv\n"
            "sys.stdout.buffer.write(base64.b64decode(sys.stdin.buffer.read()))\n"
        )

        cert_b64 = base64.b64encode(b"CERT-SECRET-BYTES").decode()
        cert_password = "p12-password-super-secret"
        api_key = "-----BEGIN PRIVATE KEY-----\napi-key-super-secret\n-----END PRIVATE KEY-----"
        secrets_text = [cert_b64, cert_password, api_key, "b" * 64]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            for name, content in (("security", security_stub), ("codesign", codesign_stub),
                                  ("openssl", openssl_stub), ("base64", base64_stub)):
                path = bin_dir / name
                path.write_text(content)
                path.chmod(0o755)
            fake_security = root / "fake-security"
            codesign_log = root / "codesign.jsonl"
            base_env = {k: v for k, v in os.environ.items()
                        if k not in ("DEVELOPER_ID_APPLICATION_CERTIFICATE_BASE64",
                                     "DEVELOPER_ID_APPLICATION_CERTIFICATE_PASSWORD",
                                     "APP_STORE_CONNECT_API_KEY", "APP_STORE_CONNECT_API_KEY_ID",
                                     "APP_STORE_CONNECT_API_ISSUER_ID", "FAKE_FAIL_IMPORT")}
            base_env.update(PATH=f"{bin_dir}{os.pathsep}{base_env['PATH']}",
                            SECURITY_FAKE_DIR=str(fake_security), CODESIGN_LOG=str(codesign_log))

            def run_script(*args, env=None):
                run = subprocess.run(["bash", str(script), *args], env=env or base_env,
                                     text=True, capture_output=True)
                combined = run.stdout + run.stderr
                for secret in secrets_text:
                    self.assertNotIn(secret, combined)
                return run

            runner_temp = root / "runner-temp"
            runner_temp.mkdir()
            env = dict(base_env, RUNNER_TEMP=str(runner_temp),
                       DEVELOPER_ID_APPLICATION_CERTIFICATE_BASE64=cert_b64,
                       DEVELOPER_ID_APPLICATION_CERTIFICATE_PASSWORD=cert_password,
                       APP_STORE_CONNECT_API_KEY=api_key)
            original_search = ["/Users/build/Library/Keychains/login.keychain-db",
                               "/Library/Keychains/System.keychain"]
            search_file = fake_security / "search-list"
            keychain = runner_temp / "synapse-signing.keychain-db"
            key_file = runner_temp / "app-store-connect.p8"

            result = run_script("import", env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(keychain.exists())
            self.assertTrue(keychain.is_relative_to(runner_temp))
            self.assertTrue(Path(f"{keychain}.stays-open").exists(), "the keychain must not lock itself")
            self.assertEqual(key_file.read_text(), api_key)
            self.assertEqual(key_file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(search_file.read_text().splitlines(), [str(keychain)] + original_search)
            self.assertFalse((fake_security / "certificate.p12").exists())

            # sign needs no certificate secrets and uses the imported keychain only.
            programs_dir = root / "release"
            programs_dir.mkdir()
            workers = ["ck-synapse-worker-llama", "ck-synapse-worker-ane-direct"]
            for worker in workers + ["ck-synapse"]:
                (programs_dir / worker).write_bytes(b"mach-o")
            sign_env = dict(base_env, RUNNER_TEMP=str(runner_temp))
            result = run_script("sign", str(programs_dir), *workers, env=sign_env)
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = [json.loads(line) for line in codesign_log.read_text().splitlines()]
            signed = [call for call in calls if "--force" in call]
            self.assertEqual(len(signed), 2)
            for call, worker in zip(signed, workers):
                self.assertEqual(call[call.index("--keychain") + 1], str(keychain))
                self.assertEqual(call[-1], str(programs_dir / worker))

            result = run_script("cleanup", env=dict(base_env, RUNNER_TEMP=str(runner_temp)))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(os.path.lexists(keychain))
            self.assertFalse(key_file.exists())
            self.assertFalse((runner_temp / "synapse-signing-state").exists())
            self.assertEqual(search_file.read_text().splitlines(), original_search)
            # cleanup under `if: always()` also runs when import already cleaned up.
            result = run_script("cleanup", env=dict(base_env, RUNNER_TEMP=str(runner_temp)))
            self.assertEqual(result.returncode, 0, result.stderr)

            # An import failure exits nonzero (Bash 3.2 EXIT trap must not mask it) and cleans up.
            fail_temp = root / "runner-temp-fail"
            fail_temp.mkdir()
            fail_env = dict(env, RUNNER_TEMP=str(fail_temp), FAKE_FAIL_IMPORT="1")
            result = run_script("import", env=fail_env)
            self.assertNotEqual(result.returncode, 0, "failed import must not exit 0")
            self.assertFalse(os.path.lexists(fail_temp / "synapse-signing.keychain-db"))
            self.assertFalse((fail_temp / "app-store-connect.p8").exists())
            self.assertFalse((fail_temp / "synapse-signing-state").exists())
            self.assertEqual(search_file.read_text().splitlines(), original_search)


if __name__ == "__main__":
    unittest.main(verbosity=2)
