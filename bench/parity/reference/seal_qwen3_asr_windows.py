#!/usr/bin/env python3
"""Verify a completed CPU run result and stage the public certification seals."""

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys

from prepare_qwen3_asr_windows import NEW_FLEURS, old_cases
from qwen3_asr_corpus import PROVISIONAL_SLOPE, SLUG, calibration_trace, dump, expand, token_rate_report
from qwen3_asr_reference import VERSIONS, artifact, canonical, model_pin, sha256
from run_qwen3_asr_windows import (HERE, OLD, PROOF, SOURCE_FILES, check_q8, fp32_receipts,
                                   incomplete, load, trace_path)

PARITY = HERE.parent
ROOT = PARITY.parents[1]
KIT_REVISION = "fa6110616908c7c9f58da42bf9d776b0d9f78d17"
TAU = 0.1
sys.path.insert(0, str(PARITY / "certification"))
name_scoring = importlib.import_module("qwen_asr_inputs")


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def original(path):
    return subprocess.check_output(["git", "show", f"{KIT_REVISION}:{path.relative_to(ROOT)}"], cwd=ROOT)


def check_venue(result, venue, completion, original_index):
    venue_files = ["run_qwen3_asr_full.py" if name == "qwen3_asr_run_checks.py" else name
                   for name in SOURCE_FILES]
    expected_sources = {name: hashlib.sha256(original(HERE / name)).hexdigest() for name in venue_files}
    # The CPU run uses a literal-quote TSV parser and supports the audio tower's
    # effective SDPA implementation. Check the exact matching source files.
    for repaired in ("prepare_qwen3_asr_windows.py", "qwen3_asr_mask_fix.py"):
        expected_sources[repaired] = sha256(HERE / repaired)
    if (venue["source_sha256"] != expected_sources or venue["model"] != model_pin()
            or venue["corpus_sha256"] != sha256(result / "corpus.json")
            or venue["original_index_sha256"] != original_index
            or not venue["platform"].startswith("Linux-") or "x86_64" not in venue["platform"]
            or venue["packages"]["torch"] != VERSIONS["torch"] + "+cpu"
            or any(venue["packages"][name] != version for name, version in VERSIONS.items()
                   if name != "torch")):
        raise ValueError("venue inputs differ from the committed CPU generation kit")
    if (completion["status"] != "complete" or completion["cases"] != 185
            or completion["run_sha256"] != sha(venue)):
        raise ValueError("missing complete single-venue run receipt")


def check_population(document, original_document):
    corpus = expand(document)
    copied, rebuilt, refusal = old_cases(original_document)
    expected = {case["id"]: case for case in copied + rebuilt + [refusal]}
    cases = corpus["cases"]
    by_id = {row["id"]: row for row in cases}
    if (len(by_id) != 185 or len(cases) != len(by_id)
            or list(by_id) != sorted(by_id)
            or any(re.fullmatch(r"[a-z0-9][a-z0-9-]*", id) is None for id in by_id)
            or any(by_id.get(id) != case for id, case in expected.items())
            or document["copied_trace_ids"] != sorted(row["id"] for row in copied)):
        raise ValueError("corpus population differs from the deterministic selection")
    novel = [row for row in cases if row["id"] not in expected]
    expected_splits = {f"fleurs-{code}-test": 2 for code in NEW_FLEURS}
    if Counter(row["split"] for row in novel) != {**expected_splits, "fleurs-en-joined": 3}:
        raise ValueError("new language or joined recording inventory differs")
    for seconds in (120, 300, 600):
        row = by_id[f"fleurs-en-joined-{seconds}"]
        if row["sample_count"] != seconds * 16000 or row["terms"] or row["recipe"] != "concatenate":
            raise ValueError(f"invalid joined recording: {row['id']}")
    return cases


def quality(error_input, error_report, cases, fp32, q8):
    request = [{"id": row["id"], "split": row["split"], "listed": bool(row["terms"]),
                "truth": row["ground_truth"], "baseline": fp32[row["id"]]["text"],
                "actual": q8[row["id"]]["text"]} for row in cases]
    if error_input is not None:
        artifact(error_input.parent, canonical(request), error_input.name)
        print(f"Staged request for the Rust scorer: {error_input}")
        return None
    counts = load(error_report)
    if counts.pop("request_sha256") != sha(request):
        raise ValueError("Rust scoring receipt is for different trace texts")
    if (set(counts["error_rates"]) != {"librispeech", "fleurs", "long-and-joined", "earnings-listed", "earnings-unlisted"}
            or set(counts["errors_by_language"]) != set(NEW_FLEURS) | {"en", "de", "es", "fr", "it", "nl", "pl", "ru"}):
        raise ValueError("incomplete error-rate groups from the Rust scorer")
    scores = name_scoring.name_counts(cases, {k: v["text"] for k, v in fp32.items()},
                                      {k: v["text"] for k, v in q8.items()}, name_scoring.name_scorer())
    if set(scores) != {"earnings-listed", "earnings-unlisted"}:
        raise ValueError("incomplete paired name counts")
    return {**counts, "names": scores}


def seal(result, output, error_input=None, error_report=None):
    # Validate before writing any files. The staged reference can be inspected
    # before it replaces the previous release seals.
    if output.exists() and any(output.iterdir()):
        raise ValueError("staging output must be empty")
    document = load(result / "corpus.json")
    corpus_path = HERE / "qwen3-asr-corpus.json"
    old_index_path = OLD / "reference.json"
    original_index = hashlib.sha256(original(old_index_path)).hexdigest()
    venue, complete = (load(result / name) for name in ("run.json", "complete.json"))
    check_venue(result, venue, complete, original_index)
    if sha256(old_index_path) != original_index:
        raise ValueError("expected the original FP32 index when staging the replacement")
    cases = check_population(document, json.loads(original(corpus_path)))
    copied = set(document["copied_trace_ids"])
    run_sha = sha(venue)
    missing, _ = incomplete(result, run_sha, cases, copied)
    if missing:
        raise ValueError("incomplete result:\n" + "\n".join(missing))

    expected_fp32 = {row["id"] for row in cases if row["id"] not in copied and not row.get("refusal")}
    speech = [row for row in cases if not row.get("refusal")]
    if ({p.stem for p in (result / "fp32").glob("*.json")} != expected_fp32
            or {p.stem for p in (result / "q8").glob("*.json")} != {row["id"] for row in speech}):
        raise ValueError("unexpected teacher file inventory")

    fp32, q8, counts, raw = {}, {}, {}, {}
    policy_hashes = set()
    old_index = load(old_index_path)
    for row in cases:
        id = row["id"]
        historical = id in copied or row.get("refusal")
        baseline_path = trace_path(OLD / "traces" if historical else result / "fp32", row)
        raw[id] = baseline_path.read_bytes()
        if historical and hashlib.sha256(raw[id]).hexdigest() != old_index["cases"][id]["sha256"]:
            raise ValueError(f"historical trace changed: {id}")
        if row.get("refusal"):
            continue
        baseline = fp32[id] = json.loads(raw[id])
        policy_hashes.add(baseline["generation_policy_sha256"])
        if baseline["tokens_per_second"] != PROVISIONAL_SLOPE:
            raise ValueError(f"decode budget changed: {id}")
        if not historical:
            if (baseline["corpus_sha256"] != venue["corpus_sha256"]
                    or baseline["reference_rules_sha256"] != venue["source_sha256"]["qwen3-asr-reference.json"]):
                raise ValueError(f"FP32 generation rules differ: {id}")
            fp32_receipts(result, row, baseline)
        teacher = q8[id] = load(trace_path(result / "q8", row))
        check_q8(teacher, baseline, baseline_path)
        if teacher["stop_reason"] != "stop" and baseline["stop_reason"] != "cap":
            raise ValueError(f"Q8 teacher hit its decode cap independently of FP32: {id}")
        graded = sum(margin > TAU for margin in teacher["top_two_margins"])
        counts[id] = {"graded": graded, "exempt": len(teacher["generated_ids"]) - graded}

    if policy_hashes != {sha(old_index["generation_policy"])}:
        raise ValueError("effective greedy generation policy changed")
    rate = token_rate_report([calibration_trace(fp32[row["id"]], row) for row in speech])
    proof = load(result / "short-window-proof.json")
    if proof["id"] != PROOF or proof["historical_trace_sha256"] != old_index["cases"][PROOF]["sha256"]:
        raise ValueError("single-window proof differs from historical trace seal")

    old_profile = load(HERE / "qwen3-asr-quant-profile.json")
    numerical = ("accumulation", "bias_limit", "bias_limit_unit", "f16_boundaries", "graded_rule",
                 "rounding", "tau", "unrounded", "weights")
    profile = {key: old_profile[key] for key in numerical}
    if profile["tau"] != TAU:
        raise ValueError("reference must use the previously accepted 8-bit margin threshold")
    scores = quality(error_input, error_report, speech, fp32, q8)
    if scores is None:
        return
    profile.update(schema="qwen3-asr-quant-profile-v2", teacher_sha256=sha(q8),
                   status="sealed", engine_slices_allowed=True, fixture_counts=counts, quality=scores,
                   corpus_sha256=venue["corpus_sha256"])

    inventory = {id: artifact(output, payload, f"traces/{id}.json") for id, payload in raw.items()}
    artifact(output, (result / "corpus.json").read_bytes(), "qwen3-asr-corpus.json")
    dump(output / "qwen3-asr-quant-profile.json", profile)
    dump(output / "reference.json", {
        "schema": "synapse-qwen3-asr-fixtures-v1", "model": SLUG,
        "corpus_sha256": venue["corpus_sha256"], "provenance": {"kit_revision": KIT_REVISION, **venue},
        "generation_policy": old_index["generation_policy"], "token_rate": rate,
        "single_window_proof": proof, "historical_trace_ids": sorted(copied),
        "historical_refusal_id": "over-limit", "cases": inventory,
    })
    index = load(PARITY / "fixtures/index.json")
    key = f"{SLUG}.ref-v1.transformers-4.57.6.seed-0"
    index[key]["sha256"] = sha256(output / "reference.json")
    dump(output / "index.json", index)
    print(f"Staged {len(cases)} cases for review in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    scoring = parser.add_mutually_exclusive_group(required=True)
    scoring.add_argument("--error-input", type=Path, help="write the public text-only request for the Rust scorer")
    scoring.add_argument("--error-report", type=Path, help="use the matching report from qwen-asr-wer")
    args = parser.parse_args()
    seal(args.result, args.output, args.error_input, args.error_report)


if __name__ == "__main__":
    main()
