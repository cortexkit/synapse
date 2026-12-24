"""Put NVIDIA's cuBLAS beside the Linux CUDA worker in a folder that becomes its ZIP.

Usage: stage-linux-cuda-runtime.py <folder with the worker> <unpacked libcublas component>

The Windows package has the same shape, see package-owned-cuda.ps1.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path


# Exactly the libraries the worker opens. NVIDIA's archive carries others.
LIBRARIES = ("libcublasLt.so.13", "libcublas.so.13")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def stage(folder, component):
    entries = []
    for name in LIBRARIES:
        source = (component / "lib" / name).resolve(strict=True)
        # A copy under the name that the worker opens: ZIPs keep no links.
        shutil.copyfile(source, folder / name)
        entries.append({"file": name, "sha256": digest(folder / name), "component": component.name,
                        "source": f"lib/{source.name}"})
    licenses = [path for path in component.iterdir() if path.name.startswith(("LICENSE", "EULA"))]
    if not licenses:
        raise SystemExit(f"no redistribution license in {component}")
    (folder / "licenses" / component.name).mkdir(parents=True)
    for path in licenses:
        shutil.copyfile(path, folder / "licenses" / component.name / path.name)
    (folder / "manifest.json").write_text(json.dumps({
        "schema": 1,
        "worker_sha256": digest(folder / "ck-synapse-worker-cuda"),
        "runtime_files": entries,
        "driver": "System-installed NVIDIA driver; not bundled",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
