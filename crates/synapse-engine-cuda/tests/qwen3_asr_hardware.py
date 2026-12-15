"""Check the public teacher against the committed quantization profile and grade CUDA."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[3]
PARITY = ROOT / "bench/parity"
SMOKE = (
    "frontend-short", "frontend-sub-100-remainder", "frontend-over-30s",
    "earnings22-0002-global", "near-silence-00", "noise-00",
    "single-name-1188-133604-0028", "long-form-120-list", "long-form-300-list",
    "long-form-570-list",
)


def load(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True, help="public bundle generated/teacher directory")
    parser.add_argument("--tensors", type=Path, required=True, help="parent of qwen3-asr-1.7b/<sha256>.f32le")
    parser.add_argument("--weights", type=Path, required=True, help="directory containing weights.q8_0 and its two sidecars")
    parser.add_argument("--smoke", action="store_true", help="run only the named subset, not the every-fixture gate")
    args = parser.parse_args()
    profile = load(PARITY / "reference/qwen3-asr-quant-profile.json")
    if not profile["engine_slices_allowed"]:
        raise ValueError("quantization profile does not admit engines")
    ids = set(profile["fixture_counts"])
    if {p.stem for p in args.teacher.glob("*.json")} != ids:
        raise ValueError("teacher directory does not exactly cover the sealed public corpus")
    teacher = {i: load(args.teacher / f"{i}.json") for i in ids}
    raw = json.dumps(teacher, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if hashlib.sha256(raw).hexdigest() != profile["teacher_sha256"]:
        raise ValueError("teacher bundle differs from sealed Q8 profile")
    reference = PARITY / "fixtures/qwen3-asr-1.7b/traces"
    for i in SMOKE if args.smoke else sorted(ids):
        fp32_trace = (reference / f"{i}.json").read_bytes()
        if hashlib.sha256(fp32_trace).hexdigest() != teacher[i]["fp32_trace_sha256"]:
            raise ValueError(f"{i}: wrong fp32 trace")
        trace = json.loads(fp32_trace)
        for key in ("mel", "encoder"):
            tensor = args.tensors / trace[key]["cache_path"]
            if tensor.stat().st_size != trace[key]["bytes"]:
                raise ValueError(f"{i}: wrong {key} tensor length")
    env = os.environ.copy()
    env.pop("SYNAPSE_CUDA_ASR_SMOKE", None)
    if args.smoke:
        env["SYNAPSE_CUDA_ASR_SMOKE"] = ",".join(SMOKE)
    env.update(SYNAPSE_CUDA_ASR_TEACHERS=str(args.teacher.resolve()),
               SYNAPSE_CUDA_ASR_TENSORS=str(args.tensors.resolve()),
               SYNAPSE_CUDA_ASR_WEIGHTS=str(args.weights.resolve()))
    print(f"verified sealed public teacher: {len(teacher)} fixtures", flush=True)
    subprocess.run([
        "cargo", "test", "--locked", "--release", "-p", "synapse-engine-cuda", "--features", "cuda",
        "--test", "qwen3_asr_hardware", "--", "--ignored", "--nocapture", "--test-threads=1",
    ], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
