#!/usr/bin/env python3
"""Generate and check a resumable single-venue FP32 and Q8 public reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
from pathlib import Path
import platform
import time

from qwen3_asr_corpus import PROVISIONAL_SLOPE, SLUG, expand
from qwen3_asr_quant import QuantReference, verified_artifacts
from qwen3_asr_mask_fix import install
from qwen3_asr_reference import (VERSIONS, Reference, artifact, canonical, generation_stop_reason,
                                 model_pin, pcm, sha256)
from qwen3_asr_run_checks import check_case, check_termination, cpu_facts

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "fixtures" / SLUG
PROOF = "near-silence-00"
SOURCE_FILES = (
    "qwen3-asr-reference.json", "requirements-qwen3-asr.txt", "prepare_qwen3_asr_windows.py",
    "qwen3_asr_corpus.py", "qwen3_asr_mask_fix.py", "qwen3_asr_quant.py", "qwen3_asr_reference.py",
    "qwen3_asr_run_checks.py", "run_qwen3_asr_windows.py",
)


def load(path):
    return json.loads(path.read_bytes())


def trace_path(folder, case):
    return folder / (case["id"] + ".json")


def longest_first(cases):
    return sorted(cases, key=lambda row: (-row["sample_count"], row["id"]))


def lineage(result, q8):
    recorded = {"platform": platform.platform(), "python": platform.python_version(),
                "cpu": cpu_facts(), "model": model_pin(),
                "packages": {name: importlib.metadata.version(name) for name in VERSIONS},
                "corpus_sha256": sha256(result / "corpus.json"),
                "original_index_sha256": sha256(OLD / "reference.json"),
                "derived_lineage_sha256": sha256(q8 / "lineage.json"),
                "source_sha256": {name: sha256(HERE / name) for name in SOURCE_FILES}}
    path = result / "run.json"
    if path.exists() and load(path) != recorded:
        raise ValueError("reference inputs or venue changed; use a fresh result folder")
    if not path.exists():
        artifact(result, canonical(recorded), "run.json")
    return hashlib.sha256(canonical(recorded)).hexdigest()


def input_digest(audio):
    return hashlib.sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()


def verify_tensor(result, tensor):
    digest = tensor["sha256"]
    if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            or tensor["cache_path"] != f"{SLUG}/{digest}.f32le"):
        raise ValueError("invalid content-addressed tensor path")
    path = result / "external" / tensor["cache_path"]
    if path.stat().st_size != tensor["bytes"] or sha256(path) != digest:
        raise ValueError(f"tensor receipt differs: {path.name}")
    return path


def fp32_receipts(result, case, trace):
    check_case(trace, case)
    if case.get("refusal"):
        return
    check_termination(trace)
    for key in ("mel", "encoder"):
        verify_tensor(result, trace[key])


def compare_short(row, legacy):
    # Reuse the old metadata so this comparison tests all regenerated fields,
    # not whether the old and new campaign identifiers are different.
    original = load(legacy)
    rebuilt = dict(original)
    rebuilt.update(row)
    return canonical(rebuilt) == legacy.read_bytes()


def check_q8(row, baseline, baseline_path):
    if any(row[key] != baseline[key] for key in ("id", "span", "prompt_ids", "context_tokens", "cap")):
        raise ValueError(f"Q8 input differs from FP32 for {row['id']}")
    if (row["audio_sha256"] != baseline["model_input_audio_sha256"]
            or row["fp32_trace_sha256"] != sha256(baseline_path)
            or row["mode"] != "q8-cpu-teacher"):
        raise ValueError(f"Q8 lineage differs from FP32 for {row['id']}")
    if (row["stop_reason"] != generation_stop_reason(row["generated_ids"], row["cap"], (151643, 151645))
            or len(row["generated_ids"]) != len(row["top_two_margins"])
            or any(not math.isfinite(m) or m < 0 for m in row["top_two_margins"])):
        raise ValueError(f"invalid Q8 trace for {row['id']}")


def init_worker(teacher, model, artifacts):
    global REFERENCE
    REFERENCE = Reference(model) if teacher == "fp32" else QuantReference(model, artifacts)


def generate(teacher, result, cache, run_sha, case, baseline_path=None):
    start = time.monotonic()
    audio = pcm(case, cache)
    digest = input_digest(audio)
    if isinstance(REFERENCE, Reference):
        row = REFERENCE.run(case, audio, result, PROVISIONAL_SLOPE)
        row["model_input_audio_sha256"] = digest
        fp32_receipts(result, case, row)
        if baseline_path is not None:
            exact = compare_short(row, baseline_path)
            if not exact:
                # CPUs can round floating-point reductions differently. If the
                # original venue's bytes differ, compare both paths on this venue.
                REFERENCE.remove_audio_mask()
                try:
                    before = REFERENCE.run(case, audio, result, PROVISIONAL_SLOPE)
                    before["model_input_audio_sha256"] = digest
                finally:
                    REFERENCE.remove_audio_mask = install(REFERENCE.model.thinker.audio_tower)
                if canonical(before) != canonical(row):
                    raise ValueError("single-window trace changed with the audio mask")
            artifact(result, canonical({"id": case["id"], "historical_trace_sha256": sha256(baseline_path),
                                        "historical_bytes_match": exact, "run_sha256": run_sha,
                                        "regenerated_sha256": hashlib.sha256(canonical(row)).hexdigest()}),
                     "short-window-proof.json")
        else:
            row["run_provenance_sha256"] = run_sha
            row["corpus_sha256"] = sha256(result / "corpus.json")
            row["reference_rules_sha256"] = sha256(HERE / "qwen3-asr-reference.json")
    else:
        row = REFERENCE.run(case, audio)
        row["audio_sha256"] = digest
        row["fp32_trace_sha256"] = sha256(baseline_path)
        check_q8(row, load(baseline_path), baseline_path)
    if teacher == "q8" or baseline_path is None:
        artifact(result, canonical(row), f"{teacher}/{case['id']}.json")
    elapsed = time.monotonic() - start
    artifact(result, canonical({"seconds": elapsed}), f"timings/{teacher}/{case['id']}.json")
    print(f"{teacher} {case['id']}: {elapsed:.2f}s", flush=True)


def inspect_case(result, run_sha, case, baseline_path, copied, old_index):
    """The same receipt checks decide both resumability and completion."""
    fp32 = load(baseline_path)
    if not copied:
        fp32_receipts(result, case, fp32)
        if fp32["run_provenance_sha256"] != run_sha:
            raise ValueError(f"FP32 lineage differs for {case['id']}")
    elif sha256(baseline_path) != old_index[case["id"]]["sha256"]:
        raise ValueError(f"historical trace seal differs for {case['id']}")
    return fp32


def incomplete(result, run_sha, cases, copied):
    missing, work = [], {"fp32": [], "q8": []}
    old_index = load(OLD / "reference.json")["cases"] if copied or any(c.get("refusal") for c in cases) else {}
    for case in longest_first(cases):
        id = case["id"]
        historical = id in copied or bool(case.get("refusal"))
        baseline_path = trace_path(OLD / "traces" if historical else result / "fp32", case)
        try:
            fp32 = inspect_case(result, run_sha, case, baseline_path, historical, old_index)
        except (OSError, ValueError, KeyError) as error:
            missing.append(f"FP32 {id}: {error}")
            if not historical:
                work["fp32"].append((case, None))
            continue
        if case.get("refusal"):
            continue
        if id == PROOF:
            try:
                proof = load(result / "short-window-proof.json")
                if (proof["run_sha256"] != run_sha or proof["id"] != id
                        or proof["historical_trace_sha256"] != sha256(baseline_path)):
                    raise ValueError("single-window proof identity differs")
            except (OSError, ValueError, KeyError) as error:
                missing.append(f"single-window proof {id}: {error}")
                work["fp32"].append((case, baseline_path))
        try:
            check_q8(load(trace_path(result / "q8", case)), fp32, baseline_path)
        except (OSError, ValueError, KeyError) as error:
            missing.append(f"Q8 {id}: {error}")
            work["q8"].append((case, baseline_path))
    return missing, work


def run(work, processes):
    wall = time.monotonic()
    if processes < 1:
        raise ValueError("PROCESSES must be positive")
    result = work / "result"
    cache = work / "cache"
    artifacts = Path((work / "q8-artifacts.txt").read_text().strip())
    verified_artifacts(artifacts)
    run_sha = lineage(result, artifacts)
    corpus = expand(load(result / "corpus.json"))
    cases, copied = corpus["cases"], set(corpus["copied_trace_ids"])
    try:
        for teacher in ("fp32", "q8"):
            _, pending = incomplete(result, run_sha, cases, copied)
            items = pending[teacher]
            if not items:
                continue
            print(f"{teacher}: {len(items)} cases pending, longest first", flush=True)
            with ProcessPoolExecutor(max_workers=min(processes, len(items)),
                                     mp_context=multiprocessing.get_context("spawn"),
                                     initializer=init_worker,
                                     initargs=(teacher, cache / "model" / SLUG, artifacts)) as pool:
                jobs = [(case["id"], pool.submit(generate, teacher, result, cache, run_sha, case, baseline))
                        for case, baseline in items]
                for id, job in jobs:
                    try:
                        job.result()
                    except Exception as error:
                        print(f"{teacher} {id} failed: {error}", flush=True)
    finally:
        missing, _ = incomplete(result, run_sha, cases, copied)
        if missing:
            print("incomplete:\n" + "\n".join(missing), flush=True)
        else:
            duration = sum(load(path)["seconds"] for path in (result / "timings").glob("*/*.json"))
            receipt = {"status": "complete", "cases": len(cases), "run_sha256": run_sha,
                       "inference_process_seconds": duration}
            artifact(result, canonical(receipt), "complete.json")
            print(f"complete: {len(cases)} cases in {result}", flush=True)
        print(f"This invocation took {time.monotonic() - wall:.2f}s", flush=True)
    return not missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("processes", type=int)
    args = parser.parse_args()
    if not run(args.work.resolve(), args.processes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
