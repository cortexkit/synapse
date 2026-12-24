#!/usr/bin/env python3
"""Release-candidate guards, shared by hosted builds and fixture self-tests."""

import argparse
from contextlib import contextmanager
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile

NOTICES = "THIRD-PARTY-NOTICES.md"


class Refused(ValueError):
    """An input cannot be used to build or certify a release candidate."""


def _development_binary_base(tmpdir, canonical_tmpdir):
    """Choose a stable Unix temp root without macOS's transient folder tree."""
    if tmpdir is None:
        return Path("/tmp")
    written = Path(tmpdir)

    def is_macos_transient_directory(path):
        parts = path.parts
        return parts[:3] == ("/", "var", "folders") or parts[:4] == (
            "/", "private", "var", "folders"
        )

    if (
        not written.is_absolute()
        or canonical_tmpdir is None
        or is_macos_transient_directory(written)
        or is_macos_transient_directory(Path(canonical_tmpdir))
    ):
        return Path("/tmp")
    return written


def _development_binary_tmp_root():
    tmpdir = os.environ.get("TMPDIR")
    try:
        canonical_tmpdir = Path(tmpdir).resolve(strict=True) if tmpdir is not None else None
    except OSError:
        canonical_tmpdir = None
    return _development_binary_base(tmpdir, canonical_tmpdir)


def _ensure_private_directory(directory):
    try:
        os.mkdir(directory, 0o700)
    except FileExistsError:
        metadata = directory.lstat()
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or metadata.st_mode & 0o022
        ):
            raise Refused(f"development executable directory is not private: {directory}")
        os.chmod(directory, 0o700)


def _content_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def ckdev_binary(worker):
    """Yield a temporary `ckdev-` link to an extracted binary for a smoke run.

    A `ck-` executable name is reserved for installed binaries, so smoke runs
    of extracted release assets execute a `ckdev-` hard link (or a copy when
    the scratch dir is on another volume) instead. Unix aliases stay under the
    same safe temp root used by development test binaries.
    """
    if os.name == "nt":
        scratch_context = tempfile.TemporaryDirectory()
    else:
        root = _development_binary_tmp_root()
        exec_root = root / "synapse-exec"
        _ensure_private_directory(exec_root)
        digest_dir = exec_root / _content_digest(worker)[:16]
        _ensure_private_directory(digest_dir)
        scratch_context = tempfile.TemporaryDirectory(dir=digest_dir)

    with scratch_context as scratch:
        name = worker.name[3:] if worker.name.startswith("ck-") else worker.name
        alias = Path(scratch) / ("ckdev-" + name)
        try:
            os.link(worker, alias)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            shutil.copy2(worker, alias)
        yield alias


def require_source(source, head):
    if not re.fullmatch(r"[0-9a-f]{40}", source) or head != source:
        raise Refused(f"source commit mismatch: requested {source}, HEAD {head}")


def require_readme(text):
    if "libcublasLt.so.12" in text:
        raise Refused("README contains the obsolete CUDA 12 soname")


def require_digest(archive, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise Refused("archive digest must be a committed lowercase SHA-256")
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise Refused(f"digest mismatch: {archive}")


def extract_verified(archive, expected, extractor):
    # Never give an extractor unverified vendor bytes.
    require_digest(archive, expected)
    extractor()


def extract_archive(archive, destination, strip_components):
    destination.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        if strip_components:
            raise Refused("strip-components is only supported for tar archives")
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(destination)
    else:
        subprocess.run(
            ["tar", "-xJf", str(archive), "-C", str(destination),
             f"--strip-components={strip_components}"],
            check=True,
        )


def require_inventory(inventory, candidate):
    if not candidate["isDraft"]:
        raise Refused("candidate must remain a draft")
    names = {asset["name"] for asset in candidate["assets"]}
    expected = {entry["asset"] for entry in inventory["assets"]}
    # The tag gate (crates/synapse-release-checks/check.py extract) verifies every
    # inventory entry against its sidecar, metadata included, so the draft must
    # carry one for each entry or the tag refuses a candidate that passed here.
    expected |= {name + inventory["sidecar_suffix"] for name in expected}
    if not expected <= names:
        raise Refused(f"missing candidate assets: {sorted(expected - names)}")
    print(f"checked {len(expected)} candidate assets and sidecars")


# Panic messages carry source paths. The build keeps Cargo's sources outside
# every home folder, so that a shipped program names no user of a computer.
HOME_FOLDER = re.compile(rb"/(?:Users|home)/runner[\w-]*/|\\Users\\runner[\w~-]*\\", re.IGNORECASE)


def require_package_inventory(inventory, platform, downloads):
    gate_path = Path(__file__).resolve().parents[1] / "crates/synapse-release-checks/check.py"
    spec = importlib.util.spec_from_file_location("release_checks", gate_path)
    if spec is None or spec.loader is None:
        raise Refused(f"cannot load release checks: {gate_path}")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    expected = {entry["asset"] for entry in inventory["assets"]
                if entry["os_arch"] == platform and entry["asset"].endswith(".zip")}
    actual = {path.name for path in downloads.glob("*.zip")}
    if not expected or actual != expected:
        raise Refused(f"{platform}: expected ZIPs {sorted(expected)}, found {sorted(actual)}")
    for name in sorted(expected):
        with zipfile.ZipFile(downloads / name) as archive:
            macos_engine = platform.startswith("darwin-") and name == f"ck-synapse-{platform}.zip"
            if macos_engine:
                gate.require_macos_engine_app(archive, name)
            else:
                gate.require_notices(archive, name)
            for member in archive.namelist():
                is_program = member.startswith("ck-") or (macos_engine and member == gate.MACOS_ENGINE_BINARY)
                if is_program and (path := HOME_FOLDER.search(archive.read(member))):
                    raise Refused(f"{name}: {member} names a home folder of the build machine: "
                                  f"{path.group().decode()}")
    print(f"checked notices in {len(expected)} {platform} ZIPs")


def require_spirv(output, pinned):
    actual = re.search(r"shader_set=([0-9a-f]{64})(?:\s|$)", output)
    if not actual or actual.group(1) != pinned.strip():
        raise Refused("SPIR-V set digest differs from the pinned one")


def require_probe_refusal(result, code):
    """Require a run of one of the CUDA worker's checks that refused with exactly this code."""
    try:
        actual = json.loads(result.stdout)["code"]
    except (ValueError, KeyError, TypeError):
        actual = None
    if result.returncode != 2 or actual != code:
        raise Refused(f"expected refusal {code}, got exit {result.returncode}: "
                      f"{result.stdout}{result.stderr}")


def require_cuda_startup(worker, cublas):
    """Start the CUDA worker without GPU software, then add cuBLAS piece by piece."""
    clean = {name: value for name, value in os.environ.items() if name != "LD_LIBRARY_PATH"}

    def run(argument, libraries=None):
        env = clean if libraries is None else {**clean, "LD_LIBRARY_PATH": str(libraries)}
        result = subprocess.run([str(worker), argument], env=env,
                                capture_output=True, text=True, timeout=60)
        print(result.stdout + result.stderr)
        return result

    version = run("--version")
    if version.returncode != 0:
        raise Refused(f"--version failed without GPU libraries: exit {version.returncode}")
    require_probe_refusal(run("--probe-floor"), "cuda_no_driver")
    with tempfile.TemporaryDirectory() as directory:
        libraries = Path(directory)
        for name in ("libcublasLt.so.13", "libcublas.so.13"):
            require_probe_refusal(run("--probe-libraries", libraries), f"cuda_runtime_missing:{name}")
            (libraries / name).symlink_to((cublas / name).resolve(strict=True))
        # Both libraries loaded and every function name resolved.
        loaded = run("--probe-libraries", libraries)
        if loaded.returncode != 0 or json.loads(loaded.stdout) != {"status": "ok"}:
            raise Refused(f"cuBLAS didn't load: exit {loaded.returncode}: {loaded.stdout}{loaded.stderr}")


class GuardSelfTests(unittest.TestCase):
    """Each clean control passes; planted violations must reach their refusal arm."""

    def assert_refused(self, message, function, *args):
        with self.assertRaisesRegex(Refused, message):
            function(*args)

    def test_development_image_alias_preserves_binary_and_exe_suffix(self):
        with tempfile.TemporaryDirectory() as scratch:
            built = Path(scratch) / "ck-synapse-worker-vulkan.exe"
            built.write_bytes(b"built image")
            with ckdev_binary(built) as alias:
                self.assertEqual(alias.name, "ckdev-synapse-worker-vulkan.exe")
                self.assertEqual(alias.read_bytes(), b"built image")
                self.assertTrue(os.path.samefile(built, alias))
                if os.name != "nt":
                    self.assertIn(_development_binary_tmp_root() / "synapse-exec", alias.parents)
            self.assertFalse(alias.exists())
            self.assertEqual(built.read_bytes(), b"built image")

    @unittest.skipIf(os.name == "nt", "Unix temp-directory rules do not apply on Windows")
    def test_development_binary_temp_root_selection(self):
        ordinary = Path("/tmp/synapse-check")
        self.assertEqual(_development_binary_base(None, None), Path("/tmp"))
        self.assertEqual(_development_binary_base("relative", Path("/tmp/relative")), Path("/tmp"))
        self.assertEqual(
            _development_binary_base("/var/folders/aa", Path("/private/var/folders/aa")),
            Path("/tmp"),
        )
        self.assertEqual(
            _development_binary_base("/private/var/folders/aa", Path("/private/var/folders/aa")),
            Path("/tmp"),
        )
        self.assertEqual(_development_binary_base(ordinary, ordinary), ordinary)
        self.assertEqual(
            _development_binary_base("/tmp/temp-link", Path("/private/var/folders/aa")),
            Path("/tmp"),
        )

    def test_source_commit_equality(self):
        source = "a" * 40
        require_source(source, source)
        self.assert_refused("source commit mismatch", require_source, source, "b" * 40)
        for invalid in ("main", "A" * 40, "a" * 39):
            self.assert_refused("source commit mismatch", require_source, invalid, invalid)

    def test_obsolete_readme_soname(self):
        require_readme("libcudart.so.13 libcublas.so.13 libcublasLt.so.13")
        self.assert_refused("obsolete CUDA 12", require_readme, "requires libcublasLt.so.12")

    def test_digest_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "vendor.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr(zipfile.ZipInfo("runtime.so"), b"verified fixture")
            # ZipInfo fixes the timestamp, making this fixture's bytes reproducible.
            expected = "7394e90a058c3010ab8271e3856855d3748cde0c6601bcdd58a71fdf0960aa92"
            destination = root / "extracted"
            extract_verified(archive, expected, lambda: extract_archive(archive, destination, 0))
            self.assertEqual((destination / "runtime.so").read_bytes(), b"verified fixture")
            (destination / "runtime.so").unlink()
            archive.write_bytes(b"corrupt vendor bytes")
            extracted = []
            self.assert_refused("digest mismatch", extract_verified, archive, expected,
                                lambda: extracted.append(True))
            self.assertEqual(extracted, [], "extractor saw corrupt bytes")
            self.assertFalse((destination / "runtime.so").exists())
            self.assert_refused("lowercase SHA-256", require_digest, archive, "vendor-published-hash")

    def test_inventory_completeness(self):
        inventory = {"assets": [{"asset": "worker.zip"}, {"asset": "release-manifest.json"}],
                     "sidecar_suffix": ".sha256"}
        assets = [{"name": name} for name in ("worker.zip", "worker.zip.sha256", "release-manifest.json",
                                              "release-manifest.json.sha256")]
        require_inventory(inventory, {"isDraft": True, "assets": assets})
        for index in range(len(assets)):
            self.assert_refused("missing candidate assets", require_inventory, inventory,
                                {"isDraft": True, "assets": assets[:index] + assets[index + 1:]})
        self.assert_refused("remain a draft", require_inventory, inventory,
                            {"isDraft": False, "assets": assets})

    def test_package_inventory_requires_notices_in_each_zip(self):
        platform = "linux-x64"
        names = ["ck-synapse-linux-x64.zip", "ck-synapse-worker-vulkan-linux-x64.zip"]
        inventory = {"assets": [{"asset": name, "os_arch": platform} for name in names]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in names:
                with zipfile.ZipFile(root / name, "w") as archive:
                    archive.writestr(NOTICES, b"Fixture notices")
            require_package_inventory(inventory, platform, root)
            for path in (b"/home/runner/.cargo/a.rs", b"C:\\Users\\RUNNER~1\\CARGO~1\\a.c"):
                with zipfile.ZipFile(root / names[0], "w") as archive:
                    archive.writestr(NOTICES, b"Fixture notices")
                    archive.writestr("ck-synapse", b"\0" + path + b"\0")
                self.assert_refused("home folder", require_package_inventory, inventory, platform, root)
            with zipfile.ZipFile(root / names[0], "w") as archive:
                archive.writestr(NOTICES, b"Fixture notices")
                archive.writestr("ck-synapse", b"/opt/cargo/registry/a.rs")
            with zipfile.ZipFile(root / names[-1], "w") as archive:
                archive.writestr("ck-synapse-worker-vulkan", b"worker")
            with self.assertRaisesRegex(ValueError, r"worker-vulkan.*: expected one root THIRD-PARTY-NOTICES\.md"):
                require_package_inventory(inventory, platform, root)

    def test_macos_package_inventory_reads_notices_and_program_inside_the_app(self):
        platform = "darwin-arm64"
        app_name = "ck-synapse-darwin-arm64.zip"
        worker_name = "ck-synapse-worker-llama-darwin-arm64.zip"
        names = [app_name, worker_name]
        inventory = {"assets": [{"asset": name, "os_arch": platform} for name in names]}
        binary = "Local AI Engine.app/Contents/MacOS/ck-synapse"
        notices = "Local AI Engine.app/Contents/Resources/THIRD-PARTY-NOTICES.md"

        def write_app(zip_path, program_data=b"engine program", notice_path=notices):
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr(binary, program_data)
                if notice_path is not None:
                    archive.writestr(notice_path, b"App notices")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_app(root / app_name)
            with zipfile.ZipFile(root / worker_name, "w") as archive:
                archive.writestr("ck-synapse-worker-llama", b"worker")
                archive.writestr(NOTICES, b"Worker notices")
            require_package_inventory(inventory, platform, root)

            write_app(root / app_name, program_data=b"/Users/runner/.cargo/a.rs")
            self.assert_refused("home folder", require_package_inventory, inventory, platform, root)

            # The old bare-program layout is refused by package-inventory too.
            with zipfile.ZipFile(root / app_name, "w") as archive:
                archive.writestr("ck-synapse", b"engine program")
                archive.writestr(NOTICES, b"App notices")
            with self.assertRaisesRegex(ValueError, r"Local AI Engine\.app"):
                require_package_inventory(inventory, platform, root)

            write_app(root / app_name, notice_path=None)
            with self.assertRaisesRegex(ValueError, r"THIRD-PARTY-NOTICES\.md"):
                require_package_inventory(inventory, platform, root)

    def test_spirv_digest_matches_the_pin(self):
        digest = "a" * 64
        require_spirv(f"worker shader_set={digest}\n", digest + "\n")
        self.assert_refused("SPIR-V", require_spirv, "shader_set=" + "b" * 64, digest)
        self.assert_refused("SPIR-V", require_spirv, "missing digest", digest)

    def test_probe_refusal_needs_exit_two_and_exact_code(self):
        def result(code, stdout, stderr=""):
            return subprocess.CompletedProcess(["worker"], code, stdout, stderr)
        expected = "cuda_runtime_missing:libcublasLt.so.13"
        refused = json.dumps({"status": "refused", "code": expected})
        require_probe_refusal(result(2, refused), expected)
        loader_failure = "error while loading shared libraries: libcublasLt.so.13"
        for wrong in (result(127, "", loader_failure), result(0, refused), result(2, "null"),
                      result(2, json.dumps({"code": "cuda_no_driver"}))):
            self.assert_refused("expected refusal", require_probe_refusal, wrong, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    commands = parser.add_subparsers(dest="command")
    source = commands.add_parser("source")
    source.add_argument("--commit", required=True)
    source.add_argument("--readme", type=Path, default=Path("README.md"))
    for command in ("digest", "extract"):
        archive = commands.add_parser(command)
        archive.add_argument("--archive", type=Path, required=True)
        archive.add_argument("--sha256", required=True)
        if command == "extract":
            archive.add_argument("--destination", type=Path, required=True)
            archive.add_argument("--strip-components", type=int, default=0)
    inventory = commands.add_parser("inventory")
    inventory.add_argument("--inventory", type=Path, default=Path("bench/parity/release-assets.json"))
    inventory.add_argument("--candidate", type=Path, required=True)
    packages = commands.add_parser("package-inventory")
    packages.add_argument("--inventory", type=Path, default=Path("bench/parity/release-assets.json"))
    packages.add_argument("--os-arch", required=True)
    packages.add_argument("--downloads", type=Path, required=True)
    spirv = commands.add_parser("spirv")
    spirv.add_argument("--worker", type=Path, required=True)
    spirv.add_argument("--pin", type=Path, default=Path("crates/synapse-worker-vulkan/tests/fixtures/shader-set.txt"))
    startup = commands.add_parser("cuda-startup")
    startup.add_argument("--worker", type=Path, required=True)
    startup.add_argument("--cublas", type=Path, required=True, help="directory of the real cuBLAS libraries")
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(GuardSelfTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    try:
        if args.command == "source":
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            require_source(args.commit, head)
            require_readme(args.readme.read_text(encoding="utf-8"))
        elif args.command == "digest":
            require_digest(args.archive, args.sha256)
        elif args.command == "extract":
            extract_verified(args.archive, args.sha256,
                             lambda: extract_archive(args.archive, args.destination, args.strip_components))
        elif args.command == "inventory":
            require_inventory(json.loads(args.inventory.read_text(encoding="utf-8")), json.loads(args.candidate.read_text(encoding="utf-8")))
        elif args.command == "package-inventory":
            require_package_inventory(json.loads(args.inventory.read_text(encoding="utf-8")), args.os_arch, args.downloads)
        elif args.command == "spirv":
            with ckdev_binary(args.worker) as alias:
                output = subprocess.check_output([str(alias), "--version"], text=True)
            print(output)
            require_spirv(output, args.pin.read_text(encoding="utf-8"))
        elif args.command == "cuda-startup":
            with ckdev_binary(args.worker) as alias:
                require_cuda_startup(alias, args.cublas)
        else:
            parser.error("a command or --self-test is required")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"release-candidate refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
