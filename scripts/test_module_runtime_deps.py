"""Test the dependency guard with synthetic inputs and the actual Cargo trees."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts/check-module-runtime-deps.py"
SPEC = importlib.util.spec_from_file_location("module_runtime_deps", CHECK)
GUARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUARD)


class ModuleRuntimeDependencyTests(unittest.TestCase):
    def test_normal_trees_exclude_forbidden_packages(self):
        result = subprocess.run([sys.executable, str(CHECK)], cwd=ROOT,
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for root in (GUARD.MODULE, *GUARD.WORKERS):
            self.assertRegex(result.stdout, rf"Inspected [1-9][0-9]* normal-edge packages for {root}\b")

    def test_each_forbidden_package_is_refused(self):
        for package in ("subc-daemon", "subc-presence"):
            with self.subTest(package=package):
                with self.assertRaisesRegex(ValueError, "forbidden packages"):
                    GUARD.inspect_packages(f"synapse-module v0.1.0\n{package} v0.1.0\n")

        for worker in GUARD.WORKERS:
            for package in ("reqwest", "hyper", "rustls", "ureq"):
                with self.subTest(worker=worker, package=package):
                    with self.assertRaisesRegex(ValueError, f"{worker} depends on forbidden packages: {package}"):
                        GUARD.inspect_packages(f"{worker} v0.1.0\n{package} v0.1.0\n",
                                               worker, GUARD.WORKER_FORBIDDEN)

    def test_module_occurrence_in_worker_subtree_is_not_skipped(self):
        tree = "0|synapse-module v0.1.0\n1|reqwest v0.12.28\n\n"
        for worker in GUARD.WORKERS:
            tree += f"0|{worker} v0.1.0\n1|serde v1.0.0\n\n"
        GUARD.inspect_workers(tree)
        tree += "1|synapse-module v0.1.0\n2|reqwest v0.12.28\n"
        with self.assertRaisesRegex(ValueError, "synapse-worker-ane-direct depends on forbidden packages: reqwest"):
            GUARD.inspect_workers(tree)

    def test_empty_or_wrong_root_tree_is_refused(self):
        for tree in ("", "synapse-module v0.1.0\n", "serde v1.0.0\nsha2 v0.10.0\n"):
            with self.subTest(tree=tree):
                with self.assertRaisesRegex(ValueError, "empty or incomplete"):
                    GUARD.inspect_packages(tree)

    def test_complete_normal_tree_is_counted(self):
        self.assertEqual(GUARD.inspect_packages("synapse-module v0.1.0\nserde v1.0.0\n\nserde v1.0.0 (*)\n"),
                         {"synapse-module", "serde"})


if __name__ == "__main__":
    unittest.main()
