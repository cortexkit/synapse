#!/usr/bin/env python3
"""Exercise CI's actual shell steps without compiling or loading model fixtures."""

import json
import os
from pathlib import Path
import shlex
import subprocess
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
            "ck-synapse": ("synapse-module", "", "", ""),
            "ck-synapse-worker-llama": ("synapse-worker-llama", "", "${{ matrix.llama_features && 'vulkan' || '' }}",
                                       "${{ matrix.llama_features != '' }}"),
            "ck-synapse-worker-cuda": ("synapse-worker-cuda", "runner.os == 'Linux' || matrix.os_arch == 'windows-x64'", "cuda", ""),
            "ck-synapse-worker-vulkan": ("synapse-worker-vulkan", "runner.os != 'macOS'", "vulkan", ""),
            "ck-synapse-worker-ane-direct": ("synapse-worker-ane-direct", "runner.os == 'macOS'", "", ""),
        }
        self.assertCountEqual([steps[i]["with"]["program-name"] for i in indices], list(packages) * 2)
        names = {step.get("name"): i for i, step in enumerate(steps)}
        windows_cuda = names["Package Windows CUDA with runtime manifests and licenses"]
        package = names["Package root-level binaries and shasum-format sidecars"]
        upload = names["Upload assets to candidate draft"]
        self.assertIn('cp "release-notices/$bin/THIRD-PARTY-NOTICES.md" "$staging/"', steps[package]["run"])
        self.assertIn("-Notices release-notices/ck-synapse-worker-cuda/THIRD-PARTY-NOTICES.md", steps[windows_cuda]["run"])
        self.assertLess(names["Require ZIP notices for the platform inventory"], upload)
        for program, (crate, condition, features, no_defaults) in packages.items():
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
                self.assertEqual(steps[generate].get("if", ""), condition)
                self.assertEqual(steps[check].get("if", ""), condition)
                self.assertEqual(steps[generate].get("env"), steps[check].get("env"))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
