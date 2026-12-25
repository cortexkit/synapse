import hashlib
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import check_windows_imports as gate


def pe_image(direct="KERNEL32.dll", delay=None, *, legacy_delay=False):
    """Construct one section containing two zero-terminated descriptor tables."""
    image = bytearray(0x400)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, 0x80)
    image[0x80:0x84] = b"PE\0\0"
    optional_size = 224 if legacy_delay else 240
    struct.pack_into("<HHIIIHH", image, 0x84, 0x14C if legacy_delay else 0x8664,
                     1, 0, 0, 0, optional_size, 0)
    optional = 0x98
    struct.pack_into("<H", image, optional, 0x10B if legacy_delay else 0x20B)
    if legacy_delay:
        struct.pack_into("<I", image, optional + 28, 0x400000)
    else:
        struct.pack_into("<Q", image, optional + 24, 0x140000000)
    struct.pack_into("<I", image, optional + 60, 0x200)
    directory = optional + (96 if legacy_delay else 112)
    struct.pack_into("<I", image, directory - 4, 16)
    struct.pack_into("<IIII", image, optional + optional_size + 8, 0x200, 0x1000, 0x200, 0x200)
    if direct:
        struct.pack_into("<II", image, directory + 8, 0x1000, 40)
        struct.pack_into("<IIIII", image, 0x200, 0, 0, 0, 0x1100, 0)
        image[0x300:0x300 + len(direct)] = direct.encode("ascii")
    if delay:
        struct.pack_into("<II", image, directory + 13 * 8, 0x1040, 64)
        struct.pack_into("<II", image, 0x240, 0 if legacy_delay else 1,
                         0x401140 if legacy_delay else 0x1140)
        image[0x340:0x340 + len(delay)] = delay.encode("ascii")
    return bytes(image)


class WindowsImportsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_gate(self, *paths):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = gate.main(paths)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_refuses_delay_loaded_vc_runtime(self):
        path = self.root / "probe.exe"
        path.write_bytes(pe_image(delay="VCRUNTIME140_1.dll"))
        status, output, error = self.run_gate(path)
        self.assertEqual(status, 1, "delay-loaded VCRUNTIME140_1.dll was accepted")
        self.assertIn("imports: KERNEL32.dll\n", output)
        self.assertIn("delay imports: VCRUNTIME140_1.dll\n", output)
        self.assertIn("non-inbox VC runtime imports: VCRUNTIME140_1.dll", error)

    def test_programs_may_import_only_system_dlls_and_delay_gpu_dlls(self):
        path = self.root / "worker.exe"
        for module in ("vulkan-1.dll", "cublasLt64_13.dll"):
            with self.subTest(module=module):
                path.write_bytes(pe_image(delay=module))
                self.assertEqual(self.run_gate(path)[0], 0)
                path.write_bytes(pe_image(direct=module))
                status, _, error = self.run_gate(path)
                self.assertEqual(status, 1)
                self.assertIn(f"{module} must be a delay import", error)
        path.write_bytes(pe_image(direct="dxcore.dll"))
        status, _, error = self.run_gate(path)
        self.assertEqual(status, 1)
        self.assertIn("dxcore.dll is not on the list of system DLLs", error)
        path.write_bytes(pe_image(delay="nvblas64_13.dll"))
        status, _, error = self.run_gate(path)
        self.assertEqual(status, 1)
        self.assertIn("delay import nvblas64_13.dll", error)

    def test_our_programs_carry_the_name_that_windows_shows(self):
        path = self.root / "ck-synapse-worker-cuda.exe"
        path.write_bytes(pe_image())
        status, _, error = self.run_gate(path)
        self.assertEqual(status, 1)
        self.assertIn("Windows would show None, not 'Local AI Engine (NVIDIA)'", error)
        for shown, expected in (("Local AI Engine", 1), ("Local AI Engine (NVIDIA)", 0)):
            with self.subTest(shown=shown):
                path.write_bytes(pe_image() + f"FileDescription\0\0{shown}\0".encode("utf-16-le"))
                self.assertEqual(self.run_gate(path)[0], expected)

    def test_archive_refuses_dlls_we_do_not_ship(self):
        path = self.root / "release.zip"
        for name, expected in (("cublas64_13.dll", 0), ("nvblas64_13.dll", 1)):
            with self.subTest(name=name):
                with ZipFile(path, "w") as archive:
                    archive.writestr("program.exe", pe_image())
                    archive.writestr(name, pe_image())
                status, _, error = self.run_gate(path)
                self.assertEqual(status, expected, error)
        self.assertIn("nvblas64_13.dll: not a DLL we ship", error)

    def test_reads_legacy_pe32_delay_descriptor(self):
        image = pe_image(delay="MSVCP140.dll", legacy_delay=True)
        self.assertEqual(gate.imported_modules(image), (["KERNEL32.dll"], ["MSVCP140.dll"]))

    def test_accepts_inbox_system_and_retail_ucrt_imports(self):
        for module in ("api-ms-win-crt-runtime-l1-1-0.dll", "ucRtbase.dll", "NTDLL.dll",
                       "msvcp_win.dll", "msvcrt.dll"):
            with self.subTest(module=module):
                self.assertFalse(gate.is_non_inbox_runtime(module))

    def test_runtime_families_are_case_insensitive(self):
        for module in ("vcruntime140.dll", "MSVCP140_ATOMIC_WAIT.DLL", "msvcr120d.dll",
                       "ConCRT140.dll", "VCOMP140.dll", "vccorlib140.dll", "ucrtbased.dll"):
            with self.subTest(module=module):
                self.assertTrue(gate.is_non_inbox_runtime(module))

    def test_checks_every_pe_in_archive_including_helpers(self):
        path = self.root / "release.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("program.exe", pe_image())
            archive.writestr("tools/helper.EXE", pe_image(direct="concrt140.dll"))
            archive.writestr("tools/helper.DLL", pe_image(direct="msvcp140.dll"))
            archive.writestr("licenses/NOTICE", "not a PE file")
            archive.writestr("THIRD-PARTY-NOTICES.md", "not a PE file either")
        status, output, error = self.run_gate(path)
        self.assertEqual(status, 1)
        self.assertIn("release.zip!program.exe: imports: KERNEL32.dll", output)
        self.assertIn("tools/helper.EXE: non-inbox VC runtime imports: concrt140.dll", error)
        self.assertIn("tools/helper.DLL: non-inbox VC runtime imports: msvcp140.dll", error)
        self.assertNotIn("THIRD-PARTY-NOTICES.md", output + error)

    def test_pin_requires_both_exact_name_and_hash(self):
        pinned = pe_image(direct="msvcp140.dll")
        original = self.root / "cublas64_13.dll"
        renamed = self.root / "renamed.dll"
        original.write_bytes(pinned)
        renamed.write_bytes(pinned)
        with patch.dict(gate.NVIDIA_RUNTIME, {original.name: hashlib.sha256(pinned).hexdigest()}):
            status, output, _ = self.run_gate(original)
            self.assertEqual(status, 0)
            self.assertIn("imports: msvcp140.dll", output)
            self.assertEqual(self.run_gate(renamed)[0], 1)
            original.write_bytes(pinned + b"modified")
            self.assertEqual(self.run_gate(original)[0], 1)

    def test_rejects_malformed_image_or_archive_without_exe(self):
        invalid = self.root / "invalid.exe"
        invalid.write_bytes(b"not a PE file")
        status, _, error = self.run_gate(invalid)
        self.assertEqual(status, 1)
        self.assertIn("missing DOS signature", error)
        missing = self.root / "missing.zip"
        with ZipFile(missing, "w") as archive:
            archive.writestr("only.dll", pe_image())
        status, _, error = self.run_gate(missing)
        self.assertEqual(status, 1)
        self.assertIn("release ZIP contains no executable", error)
