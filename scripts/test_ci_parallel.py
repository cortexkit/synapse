"""Contracts for the parallel CI lanes."""

import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import tomllib
import unittest

import yaml


ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text())
PORTABLE = yaml.safe_load((ROOT / ".github/workflows/portable.yml").read_text())
SETUP = yaml.safe_load((ROOT / ".github/actions/ci-rust/action.yml").read_text())


class ParallelCiTests(unittest.TestCase):
    def test_windows_defender_tuning_precedes_cache_restore(self):
        steps = SETUP["runs"]["steps"]
        defender = next(s for s in steps if s.get("name") == "Configure Windows Defender for hosted CI builds")
        self.assertEqual(defender["if"], "runner.os == 'Windows'")
        self.assertEqual(defender["shell"], "pwsh")
        self.assertNotIn("continue-on-error", defender)
        self.assertLess(steps.index(defender), next(i for i, s in enumerate(steps) if s.get("uses") == "Swatinem/rust-cache@v2"))
        for path in ("$env:GITHUB_WORKSPACE", "$env:TEMP", "$env:RUNNER_TEMP", "$env:USERPROFILE\\.cargo"):
            self.assertIn(path, defender["run"])
        self.assertIn("Add-MpPreference -ExclusionPath $paths", defender["run"])
        self.assertIn("Set-MpPreference -DisableRealtimeMonitoring $true", defender["run"])
        self.assertIn("Get-MpComputerStatus", defender["run"])

    def test_aggregates_refuse_failed_skipped_and_cancelled_children(self):
        for platform in ("linux", "windows"):
            gate = WORKFLOW["jobs"][platform]
            self.assertEqual(gate["name"], platform)
            self.assertEqual(gate["if"], "${{ always() }}")
            expected_needs = [f"{platform}-checks"] + (["test", "macos-checks"] if platform == "linux" else [])
            self.assertEqual(gate["needs"], expected_needs)
            script = gate["steps"][0]["run"]
            statuses = ("success", "failure", "cancelled", "skipped")
            for native, guards, macos in itertools.product(statuses, repeat=3):
                with self.subTest(platform=platform, native=native, guards=guards, macos=macos):
                    result = subprocess.run(
                        ["bash", "-e", "-c", script],
                        env=dict(os.environ, NATIVE_RESULT=native, GUARDS_RESULT=guards, MACOS_RESULT=macos),
                        capture_output=True,
                    )
                    expected = native == "success" and (platform == "windows" or guards == macos == "success")
                    self.assertEqual(result.returncode == 0, expected)

    def test_native_lanes_start_independently_and_shards_cover_the_suite(self):
        jobs = PORTABLE["jobs"]
        self.assertEqual(set(jobs), {"clippy", "nextest", "llama"})
        for job in jobs.values():
            self.assertNotIn("needs", job)
            self.assertNotIn("if", job)
            self.assertNotIn("continue-on-error", job)
        for platform, count in (("linux", 4), ("windows", 1)):
            caller = WORKFLOW["jobs"][f"{platform}-checks"]
            self.assertEqual(caller["uses"], "./.github/workflows/portable.yml")
            self.assertEqual(caller["with"]["platform"], platform)
            self.assertEqual(json.loads(caller["with"]["partitions"]),
                             [f"{i}/{count}" for i in range(1, count + 1)])
        self.assertEqual(jobs["nextest"]["strategy"], {
            "fail-fast": False, "matrix": {"partition": "${{ fromJSON(inputs.partitions) }}"},
        })

    def test_cache_lanes_are_isolated_and_only_one_shard_writes(self):
        cache = next(s["with"] for s in SETUP["runs"]["steps"] if s.get("uses") == "Swatinem/rust-cache@v2")
        self.assertEqual(cache["shared-key"], "ci-${{ inputs.lane }}")
        self.assertTrue(cache["cache-workspace-crates"])
        self.assertEqual(cache["save-if"], "${{ inputs.save-cache == 'true' }}")
        lanes = []
        for name, job in PORTABLE["jobs"].items():
            setup = next(s["with"] for s in job["steps"] if s.get("uses") == "./synapse/.github/actions/ci-rust")
            lanes.append(setup["lane"])
            if name == "nextest":
                self.assertEqual(setup["lane"],
                                 "${{ inputs.platform == 'windows' && 'nextest-ci-test-v1' || 'nextest' }}")
                self.assertEqual(setup["save-cache"], "${{ startsWith(matrix.partition, '1/') }}")
            else:
                self.assertNotIn("save-cache", setup)
        self.assertEqual(len(set(lanes)), len(lanes))

    def test_cmake_version_partitions_cache_restore_prefix(self):
        steps = SETUP["runs"]["steps"]
        cache = next(s for s in steps if s.get("uses") == "Swatinem/rust-cache@v2")
        probe = next((s for s in steps if s.get("id") == "cmake"), None)
        if probe is None:
            self.fail("cached native builds must detect CMake before restoring")
        self.assertLess(steps.index(probe), steps.index(cache))
        self.assertNotIn("if", probe)
        self.assertIn("${{ steps.cmake.outputs.version }}", cache["with"]["prefix-key"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cmake = root / "cmake"
            output = root / "output"
            cmake.write_text("#!/bin/bash\n[[ $1 == --version ]] || exit 2\nprintf '%s\\r\\nMore output\\r\\n' \"$VERSION_LINE\"\n")
            cmake.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}{os.pathsep}{os.environ['PATH']}", GITHUB_OUTPUT=str(output))
            for line, expected in (("cmake version 4.4.0", "4.4.0"),
                                   ("cmake version 4.5.1", "4.5.1"),
                                   ("invalid version output", None)):
                with self.subTest(line=line):
                    output.unlink(missing_ok=True)
                    result = subprocess.run(["bash", "-c", probe["run"]],
                                            env=dict(env, VERSION_LINE=line), capture_output=True)
                    if expected is None:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertFalse(output.exists())
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(output.read_text(), f"version={expected}\n")

    def test_windows_profile_keeps_release_semantics_and_optimized_dependencies(self):
        manifest = tomllib.loads((ROOT / "Cargo.toml").read_text())
        profile = manifest["profile"]["ci-test"]
        self.assertEqual(profile["inherits"], "release")
        self.assertEqual(profile["opt-level"], 1)
        self.assertEqual(profile["codegen-units"], 256)
        self.assertIs(profile["debug-assertions"], False)
        self.assertIs(profile["overflow-checks"], False)
        self.assertEqual(profile["package"], {"*": {"opt-level": 3, "codegen-units": 16}})

    def test_nextest_profile_changes_only_windows_build_not_test_selection(self):
        job = PORTABLE["jobs"]["nextest"]
        step = next(s for s in job["steps"] if s.get("name") == "nextest")
        packages = ["synapse-build-stamp", "synapse-core", "synapse-speech",
                    "synapse-native-probe", "synapse-module",
                    "synapse-quant", "synapse-store", "synapse-worker-host", "synapse-certify",
                    "synapse-certify-runner", "synapse-worker-llama",
                    "synapse-opctl", "synapse-engine-cuda",
                    "synapse-worker-cuda", "synapse-worker-vulkan"]
        expected_crates = list(itertools.chain.from_iterable(("-p", p) for p in packages))
        self.assertEqual(PORTABLE["env"]["SYNAPSE_TEST_CRATES"].split(), expected_crates)
        clippy_packages = [p for p in packages if p != "synapse-opctl"]
        self.assertEqual(PORTABLE["env"]["SYNAPSE_CRATES"].split(),
                         list(itertools.chain.from_iterable(("-p", p) for p in clippy_packages)))
        for platform, partition in (("linux", "2/4"), ("windows", "1/1")):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                cargo = root / "cargo"
                cargo.write_text("#!/usr/bin/env python3\nimport json, sys\n"
                                 "from pathlib import Path\n"
                                 "Path('args.json').write_text(json.dumps(sys.argv[1:]))\n")
                cargo.chmod(0o755)
                script = (step["run"].replace("${{ inputs.platform }}", platform)
                          .replace("${{ matrix.partition }}", partition))
                result = subprocess.run(
                    ["bash", "-e", "-o", "pipefail", "-c", script], cwd=root,
                    env=dict(os.environ, PATH=f"{root}{os.pathsep}{os.environ['PATH']}",
                             SYNAPSE_TEST_CRATES=PORTABLE["env"]["SYNAPSE_TEST_CRATES"]),
                    text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                build = ["--cargo-profile", "ci-test", "--timings", "--cargo-verbose"] if platform == "windows" else []
                self.assertEqual(json.loads((root / "args.json").read_text()),
                                 ["nextest", "run", "--locked"] + expected_crates +
                                 ["--features", "synapse-module/test-support"] + build +
                                 ["--retries", "0", "--partition", f"count:{partition}",
                                  "-E", "not binary(skeleton_e2e)"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
