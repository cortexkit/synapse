"""Run the Linux NVIDIA worker wire, watchdog and memory gate with sealed public inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[3]
PARITY = ROOT / "bench/parity"


def load(path):
    return json.loads(path.read_bytes())


def positive_bytes(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("limit must be positive bytes")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True, help="public bundle generated/teacher directory")
    parser.add_argument("--tensors", type=Path, required=True, help="parent of qwen3-asr-1.7b/<sha256>.f32le")
    parser.add_argument("--weights", type=Path, required=True, help="directory containing weights.q8_0 and its two sidecars")
    parser.add_argument("--resident-limit", type=positive_bytes, help="declared post-LOAD device bound in bytes")
    parser.add_argument("--peak-limit", type=positive_bytes, help="declared max-duration device peak in bytes")
    args = parser.parse_args()
    if not os.sys.platform.startswith("linux"):
        parser.error("this gate uses Linux /proc, Unix sockets and NVIDIA process accounting")

    profile = load(PARITY / "reference/qwen3-asr-quant-profile.json")
    teachers = {p.stem: load(p) for p in args.teacher.glob("*.json")}
    if not profile["engine_slices_allowed"] or teachers.keys() != profile["fixture_counts"].keys():
        raise ValueError("teacher directory does not exactly cover the sealed public corpus")
    raw = json.dumps(teachers, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if hashlib.sha256(raw).hexdigest() != profile["teacher_sha256"]:
        raise ValueError("teacher bundle differs from sealed Q8 profile")

    env = os.environ.copy()
    env.update(SYNAPSE_CUDA_ASR_TEACHERS=str(args.teacher.resolve()),
               SYNAPSE_CUDA_ASR_TENSORS=str(args.tensors.resolve()),
               SYNAPSE_CUDA_ASR_WEIGHTS=str(args.weights.resolve()),
               CARGO_TARGET_DIR=str(ROOT / "target"),
               SYNAPSE_CUDA_ASR_WORKER=str(ROOT / "target/release/ck-synapse-worker-cuda"))
    for key, limit in [("RESIDENT", args.resident_limit), ("PEAK", args.peak_limit)]:
        name = f"SYNAPSE_CUDA_ASR_{key}_LIMIT"
        env.pop(name, None)
        if limit is not None:
            env[name] = str(limit)
    for command in [["nvidia-smi"], ["git", "rev-parse", "HEAD"]]:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    flags = ["--locked", "--release", "-p", "synapse-worker-cuda", "--features", "cuda"]
    subprocess.run(["cargo", "build", *flags], cwd=ROOT, env=env, check=True)
    subprocess.run(["cargo", "test", *flags, "asr_worker_hardware", "--", "--ignored", "--nocapture"],
                   cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
