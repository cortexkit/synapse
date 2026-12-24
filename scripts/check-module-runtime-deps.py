#!/usr/bin/env python3
"""Keep subc-daemon and subc-presence out of the module and HTTP/TLS out of workers."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = "synapse-module"
WORKERS = tuple(f"synapse-worker-{name}" for name in ("llama", "vulkan", "cuda", "ane-direct"))
MODULE_FORBIDDEN = {"subc-daemon", "subc-presence"}
WORKER_FORBIDDEN = {"reqwest", "hyper", "rustls", "ureq"}


def inspect_packages(tree, root=MODULE, forbidden=MODULE_FORBIDDEN):
    packages = set()
    for line in tree.splitlines():
        if not line.strip():
            continue
        match = re.match(r"^([a-zA-Z0-9_-]+) v\S+(?:\s|$)", line)
        if not match:
            raise ValueError(f"unrecognized cargo tree row: {line!r}")
        packages.add(match[1])
    if root not in packages or len(packages) < 2:
        raise ValueError(f"empty or incomplete {root} normal dependency tree")
    print(f"Inspected {len(packages)} normal-edge packages for {root}", flush=True)
    offending = packages & forbidden
    if offending:
        raise ValueError(f"{root} depends on forbidden packages: {', '.join(sorted(offending))}")
    return packages


def inspect_workers(tree):
    rows = {worker: [] for worker in WORKERS}
    root = None
    for line in tree.splitlines():
        if not line.strip():
            continue
        depth, separator, package = line.partition("|")
        if not separator or not depth.isascii() or not depth.isdecimal() or not package:
            raise ValueError(f"unrecognized cargo tree row: {line!r}")
        if depth == "0":
            root = package.split()[0]
        if root in rows:
            rows[root].append(package)
    for worker, packages in rows.items():
        inspect_packages("\n".join(packages), worker, WORKER_FORBIDDEN)


def main():
    tree = ["cargo", "tree", "--locked", "-e", "normal", "--target", "all"]
    module = [*tree, "-p", MODULE, "--prefix", "none", "--format", "{p}"]
    # Resolve features together, as a release build can. Keep each root's full
    # subtree so cargo doesn't hide a worker edge behind a module occurrence.
    workers = [*tree, "--all-features", "--no-dedupe", "--prefix", "depth", "--format", "|{p}"]
    for package in (MODULE, *WORKERS):
        workers.extend(("-p", package))
    for command, inspect in ((module, inspect_packages), (workers, inspect_workers)):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        if result.returncode:
            print(result.stderr, file=sys.stderr)
            return result.returncode
        try:
            inspect(result.stdout)
        except ValueError as error:
            print(f"module runtime dependency guard: {error}", file=sys.stderr)
            return 1
    print("module runtime dependency guard: passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
