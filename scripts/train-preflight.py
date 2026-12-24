#!/usr/bin/env python3
"""Repository preflight on a build server, before a train is pushed."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.lib.remote_gate import run


def remote_commands():
    return [
        ["cargo", "--version"],
        ["rustc", "--version"],
        ["cargo", "clippy", "--version"],
        ["cargo", "nextest", "--version"],
        ["bash", "scripts/check-train-preconditions.sh"],
        ["bash", "scripts/check-no-external-path-deps.sh"],
        ["python3", "scripts/check-module-runtime-deps.py"],
        ["cargo", "fmt", "--all", "--check"],
        ["env", "CC_x86_64_pc_windows_gnu=x86_64-w64-mingw32-gcc",
         "AR_x86_64_pc_windows_gnu=x86_64-w64-mingw32-ar",
         "CARGO_TARGET_DIR=target/train-windows-clippy",
         "cargo", "clippy", "--locked", "-p", "synapse-module", "--features", "test-support",
         "--all-targets", "--target", "x86_64-pc-windows-gnu", "--", "-D", "warnings"],
    ]


def main():
    # Code that only macOS compiles is checked by the macos-checks job of the
    # train's CI run, not on the computer that lands it.
    return run(remote_commands(), vcpus=4)


if __name__ == "__main__":
    raise SystemExit(main())
