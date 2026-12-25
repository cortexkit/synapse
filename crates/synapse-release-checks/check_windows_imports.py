#!/usr/bin/env python3
"""Check that release programs start on every supported Windows computer.

Programs may import only DLLs that Windows includes. ZIPs may carry only the
NVIDIA DLLs the CUDA worker loads. Each of our programs carries the name that
Windows shows for it, as each crate's build.rs sets it.
"""

import hashlib
import mmap
from pathlib import Path, PureWindowsPath
import re
import shutil
import struct
import sys
import tempfile
from zipfile import BadZipFile, ZipFile


VC_RUNTIME = re.compile(r"(?:vcruntime|msvcp|msvcr[0-9]|concrt|vcomp|vccorlib).*\.dll")
INBOX_VC_NAMES = {"msvcrt.dll", "msvcp_win.dll"}

# The system DLLs our programs import today, all present on every supported
# Windows. Check that a new name is too before adding it.
WINDOWS_DLLS = {
    "advapi32.dll",
    "api-ms-win-core-synch-l1-2-0.dll",
    "bcrypt.dll",
    "bcryptprimitives.dll",
    "crypt32.dll",
    "kernel32.dll",
    "ntdll.dll",
    "userenv.dll",
    "ws2_32.dll",
}

# Many computers lack these. As delay imports they load only when a model or a
# probe needs them.
GPU_DLLS = {"cublas64_13.dll", "cublaslt64_13.dll", "cudart64_13.dll", "vulkan-1.dll"}

# The DLLs that the CUDA package ships. Only these exact files may depend on runtimes that Windows does not include.
# Review the imports before updating the hashes for a new CUDA release.
NVIDIA_RUNTIME = {
    "cudart64_13.dll": "cac649f5d659f89713ebc5d426573ca7cf873d57af7e40767b068fe3606120db",
    "cublas64_13.dll": "537d278122e2621d7202653cf873a9b8b872fac37122cb9d36246ded33c53e03",
    "cublasLt64_13.dll": "b37233a1e3516a41d27dcea49595fd1cbaff979b65c80da69935cb59d0d23f5b",
}


# What the Task Manager and the firewall's question show in place of the file name.
PROGRAM_NAMES = {
    "ck-synapse.exe": "Local AI Engine",
    "ck-synapse-worker-cuda.exe": "Local AI Engine (NVIDIA)",
    "ck-synapse-worker-llama.exe": "Local AI Engine (text generation)",
    "ck-synapse-worker-vulkan.exe": "Local AI Engine (Vulkan)",
}


def shown_name(data):
    """The FileDescription in a program's version information, or None. The
    information holds it as UTF-16: the key, a zero, padding, the value, a zero."""
    key = "FileDescription\0".encode("utf-16-le")
    start = data.find(key)
    if start < 0:
        return None
    value = data[start + len(key):start + len(key) + 512].decode("utf-16-le", "replace")
    return value.lstrip("\0").split("\0")[0]


class PEImage:
    def __init__(self, data):
        self.data = data
        if data[:2] != b"MZ":
            raise ValueError("missing DOS signature")
        pe, = struct.unpack_from("<I", data, 0x3C)
        if data[pe : pe + 4] != b"PE\0\0":
            raise ValueError("missing PE signature")
        _, nsections, _, _, _, optional_size, _ = struct.unpack_from("<HHIIIHH", data, pe + 4)
        optional = pe + 24
        sections = optional + optional_size
        if sections + 40 * nsections > len(data):
            raise ValueError("truncated PE headers")
        magic, = struct.unpack_from("<H", data, optional)
        if magic == 0x10B:  # PE32
            directory_offset, base_offset, base_format = 96, 28, "<I"
        elif magic == 0x20B:  # PE32+
            directory_offset, base_offset, base_format = 112, 24, "<Q"
        else:
            raise ValueError(f"unknown PE optional header magic {magic:#x}")
        if optional_size < directory_offset:
            raise ValueError("truncated PE optional header")
        self.image_base, = struct.unpack_from(base_format, data, optional + base_offset)
        self.header_size, = struct.unpack_from("<I", data, optional + 60)
        self.directory = optional + directory_offset
        self.ndirectories, = struct.unpack_from("<I", data, self.directory - 4)
        if self.directory + 8 * self.ndirectories > sections:
            raise ValueError("truncated PE data directories")
        self.sections = [(0, self.header_size, 0)]
        for offset in range(sections, sections + 40 * nsections, 40):
            rva, size, raw = struct.unpack_from("<III", data, offset + 12)
            if size:
                self.sections.append((rva, size, raw))

    def file_span(self, rva):
        for start, size, raw in self.sections:
            if start <= rva < start + size:
                return raw + rva - start, min(raw + size, len(self.data))
        raise ValueError(f"RVA {rva:#x} is not backed by PE file data")

    def imported_name(self, rva):
        if not rva:
            raise ValueError("missing import name RVA")
        start, end = self.file_span(rva)
        end = self.data.find(b"\0", start, end)
        if end <= start:
            raise ValueError(f"invalid import name at RVA {rva:#x}")
        return self.data[start:end].decode("ascii")

    def imports(self, index, fields, name_field, *, delay=False):
        if index >= self.ndirectories:
            return []
        rva, size = struct.unpack_from("<II", self.data, self.directory + 8 * index)
        if not rva and not size:
            return []
        descriptor = struct.Struct(f"<{fields}I")
        if not rva or size < descriptor.size:
            raise ValueError(f"invalid PE import directory {index}")
        start, end = self.file_span(rva)
        if start + size > end:
            raise ValueError(f"truncated PE import directory {index}")
        names = []
        for offset in range(start, start + size - descriptor.size + 1, descriptor.size):
            entry = descriptor.unpack_from(self.data, offset)
            if not any(entry):
                return names
            name_rva = entry[name_field]
            if delay and not (entry[0] & 1):
                # Legacy delay descriptors store virtual addresses, not offsets from the image base.
                name_rva -= self.image_base
            names.append(self.imported_name(name_rva))
        raise ValueError(f"unterminated PE import directory {index}")


def imported_modules(data):
    image = PEImage(data)
    return image.imports(1, 5, 3), image.imports(13, 8, 1, delay=True)


def is_non_inbox_runtime(module):
    name = PureWindowsPath(module).name.lower()
    return name == "ucrtbased.dll" or (
        name not in INBOX_VC_NAMES and VC_RUNTIME.fullmatch(name) is not None
    )


def import_problems(direct, delay):
    """Why a program with these imports may not start on every computer."""
    problems = []
    for module in direct:
        if module.lower() in GPU_DLLS:
            problems.append(f"{module} must be a delay import")
        elif module.lower() not in WINDOWS_DLLS:
            problems.append(f"{module} is not on the list of system DLLs")
    problems += [f"delay import {module} is not on the list of system or GPU DLLs"
                 for module in delay if module.lower() not in WINDOWS_DLLS | GPU_DLLS]
    return problems


def check_image(stream, location, name):
    with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        direct, delay = imported_modules(data)
        print(f"{location}: imports: {', '.join(direct) or '(none)'}")
        print(f"{location}: delay imports: {', '.join(delay) or '(none)'}")
        expected = NVIDIA_RUNTIME.get(name)
        pinned_nvidia = expected is not None and hashlib.sha256(data).hexdigest() == expected
        if name in PROGRAM_NAMES:
            shown = shown_name(data)
            print(f"{location}: shown as {shown}")
            if shown != PROGRAM_NAMES[name]:
                raise ValueError(f"Windows would show {shown!r}, not {PROGRAM_NAMES[name]!r}")
    forbidden = [module for module in direct + delay if is_non_inbox_runtime(module)]
    if pinned_nvidia:
        print(f"{location}: pinned NVIDIA redistributable")
    if forbidden:
        detail = f"{location}: non-inbox VC runtime imports: {', '.join(forbidden)}"
        if pinned_nvidia:
            print(f"{detail} (pinned NVIDIA redistributable)")
        else:
            raise ValueError(f"non-inbox VC runtime imports: {', '.join(forbidden)}")
    if PureWindowsPath(name).suffix.lower() == ".exe":
        problems = import_problems(direct, delay)
        if problems:
            raise ValueError("; ".join(problems))


def check_or_report(stream, location, name):
    try:
        check_image(stream, location, name)
    except (OSError, ValueError, struct.error) as error:
        print(f"{location}: {error}", file=sys.stderr)
        return False
    return True


def check_path(path):
    if path.suffix.lower() != ".zip":
        with path.open("rb") as stream:
            return check_or_report(stream, path, path.name)
    passed = True
    found_exe = False
    with ZipFile(path) as archive:
        for member in archive.infolist():
            name = PureWindowsPath(member.filename).name
            suffix = PureWindowsPath(name).suffix.lower()
            if member.is_dir() or suffix not in {".exe", ".dll"}:
                continue
            found_exe |= suffix == ".exe"
            if suffix == ".dll" and name not in NVIDIA_RUNTIME:
                print(f"{path}!{member.filename}: not a DLL we ship", file=sys.stderr)
                passed = False
            # CUDA DLLs can be hundreds of MB. Map one member at a time rather
            # than allocating its entire decompressed contents on the heap.
            with archive.open(member) as source, tempfile.TemporaryFile() as stream:
                shutil.copyfileobj(source, stream)
                stream.flush()
                passed &= check_or_report(stream, f"{path}!{member.filename}", name)
    if not found_exe:
        raise ValueError("release ZIP contains no executable")
    return passed


def main(paths):
    if not paths:
        print("usage: check_windows_imports.py PE_OR_ZIP [PE_OR_ZIP ...]", file=sys.stderr)
        return 2
    passed = True
    for path in paths:
        try:
            passed &= check_path(Path(path))
        except (BadZipFile, OSError, ValueError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            passed = False
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
