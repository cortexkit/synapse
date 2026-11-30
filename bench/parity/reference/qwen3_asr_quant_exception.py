#!/usr/bin/env python3
"""Collect and seal an unchanged frozen Q8 run with explicit, exact ruled exceptions."""

import argparse
import copy
import hashlib
import importlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

FROZEN_IDENTITY = "97420935b5059a2a371ae60e0ac8dde26da4fd33f80c517576ac9b0fead5b952"
SELECTOR = ("gate", "split", "arm", "tier")
HERE = Path(__file__).resolve().parent
SOURCE_PATH = "bench/parity/reference/qwen3_asr_quant_exception.py"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while raw := stream.read(1024 * 1024):
            digest.update(raw)
    return digest.hexdigest()


def load_frozen(root):
    """Use the frozen runner's own identity calculation, without modifying its files."""
    root = Path(root).resolve()
    reference = root / "bench/parity/reference"
    for name, module in tuple(sys.modules.items()):
        module_file = getattr(module, "__file__", None)
        if name.startswith("qwen3_asr_") and module_file:
            if Path(module_file).resolve() == Path(__file__).resolve():
                continue
            if not Path(module_file).resolve().is_relative_to(reference):
                raise ValueError("a non-frozen Qwen module was already imported: " + name)
    sys.path.insert(0, str(reference))
    runner = importlib.import_module("qwen3_asr_quant_run")
    runner_file = getattr(runner, "__file__", None)
    if not runner_file or not Path(runner_file).resolve().is_relative_to(reference):
        raise ValueError("runner did not load from the frozen directory")
    actual, _ = runner.identity()
    if actual != FROZEN_IDENTITY:
        raise ValueError(f"frozen kit identity mismatch: expected {FROZEN_IDENTITY}, got {actual}")
    runner.verify_kit()
    gate = importlib.import_module("qwen3_asr_quant_gate")
    return runner, gate


def tool_provenance(commit=None):
    source = Path(__file__).resolve()
    digest = sha256(source)
    root = None
    if shutil.which("git"):
        checkout = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"],
                                  capture_output=True, text=True, check=False)
        if checkout.returncode == 0:
            root = Path(checkout.stdout.strip())
    discovered = None
    if root is not None:
        discovered = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%H", "--", SOURCE_PATH],
                                    capture_output=True, text=True, check=False)
    candidate = commit or (discovered.stdout.strip() if discovered is not None else None)
    if not isinstance(candidate, str) or re.fullmatch("[0-9a-f]{40}", candidate) is None:
        raise ValueError("--tool-commit must name the full source commit when Git metadata is unavailable")
    blob = (subprocess.run(["git", "-C", str(root), "show", candidate + ":" + SOURCE_PATH],
                           capture_output=True, check=False) if root is not None else None)
    if blob is not None and blob.returncode == 0:
        if hashlib.sha256(blob.stdout).hexdigest() != digest:
            raise ValueError("tool source differs from the named commit")
        validation = "git-blob-match"
    else:
        if commit is None:
            raise ValueError("cannot verify tool source commit")
        validation = "operator-supplied-commit-reference"
    return {"source_commit": candidate, "source_path": SOURCE_PATH,
            "file_sha256": digest, "commit_validation": validation}


def selector(value):
    return tuple(value.get(key) for key in SELECTOR)


def load_exceptions(paths):
    result, seen = [], set()
    for path in paths:
        value = read_json(path)
        if (not isinstance(value, dict) or set(value) != {*SELECTOR, "ruling"}
                or not isinstance(value["gate"], str) or not value["gate"]
                or any(value[key] is not None and not isinstance(value[key], str) for key in ("split", "arm"))
                or (value["tier"] is not None and type(value["tier"]) is not int)
                or not isinstance(value["ruling"], str) or not value["ruling"].strip()):
            raise ValueError("exception must contain exactly gate, split, arm, tier and a nonempty ruling")
        key = selector(value)
        if key in seen:
            raise ValueError("duplicate exception selector")
        seen.add(key)
        result.append(value)
    return result


def accepted_failures(failures, exceptions):
    """Match one actual failure per named selector; extras and unused names refuse."""
    actual = [selector(failure) for failure in failures]
    named = [selector(exception) for exception in exceptions]
    if len(set(named)) != len(named) or sorted(map(repr, actual)) != sorted(map(repr, named)):
        raise ValueError("recomputed failures do not exactly match the named exceptions: "
                         + json.dumps({"failures": failures, "exceptions": exceptions}, sort_keys=True))
    rulings = {selector(exception): exception["ruling"] for exception in exceptions}
    return [{**copy.deepcopy(failure), "ruling": rulings[selector(failure)]} for failure in failures]


def adapted_seal(gate, invoke, exceptions, provenance):
    """Adapt acceptance only; the frozen sealer decides private and list-limit gates."""
    originals = {name: getattr(gate, name) for name in ("calibration", "quality")}
    reports = {}
    named = {selector(exception) for exception in exceptions}

    def wrapper(name):
        def evaluate(*args, **kwargs):
            report = originals[name](*args, **kwargs)
            reports[name] = copy.deepcopy(report)
            if report["failures"] and all(selector(failure) in named for failure in report["failures"]):
                report = {**report, "accepted": True}
            return report
        return evaluate

    try:
        for name in originals:
            setattr(gate, name, wrapper(name))
        result = invoke()
    finally:
        for name, original in originals.items():
            setattr(gate, name, original)
    failures = reports["calibration"]["failures"] + reports["quality"]["failures"]
    accepted = accepted_failures(failures, exceptions)
    if result["status"] != "sealed" or not result["engine_slices_allowed"]:
        raise ValueError("frozen seal refused a non-excepted requirement, including private aggregate or provisional N")
    # Keep the original failed reports visible: acceptance never rewrites the
    # measured WER delta, tolerance, coverage, or the 0.5-point rule.
    result["calibration"] = reports["calibration"]
    result["quality"] = reports["quality"]
    result.update(accepted_exceptions=accepted, frozen_kit_identity=FROZEN_IDENTITY,
                  exception_tool=provenance)
    return result


def collect(args, runner, exceptions, provenance):
    destination, state = args.output.resolve(), args.run.resolve()
    if destination.exists():
        raise ValueError("collection output must be new")
    with runner.state_lock(state):
        plan = read_json(state / "plan.json")
        cases = runner.corpus_cases()
        if plan["identity"] != FROZEN_IDENTITY or plan["entries"] != runner.plan_entries(cases):
            raise ValueError("run plan identity or frozen entries differ")
        if (state / "failure.json").exists() and read_json(state / "failure.json")["kind"] != "gate-failed":
            raise ValueError("run has an unresolved execution error")
        records = {}
        runner.scan_cases(state, plan, records)
        if len(records) != len(cases):
            raise ValueError("collection requires complete valid case archives")
        report = runner.public_checker(cases, args.wer_binary.resolve())(records)
        accepted = accepted_failures(report["failures"], exceptions)
        report = {**report, "accepted_exceptions": accepted, "engine_slices_allowed": False}
        manifest = {"schema": "qwen-quant-exception-bundle-v1", "frozen_kit_identity": FROZEN_IDENTITY,
                    "exception_tool": provenance, "accepted_exceptions": accepted, "files": {},
                    "engine_slices_allowed": False}
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".collect-", delete=False) as stream:
                temporary = Path(stream.name)
            with tarfile.open(temporary, "w:gz") as archive:
                def add(name, value):
                    raw = canonical(value)
                    manifest["files"][name] = hashlib.sha256(raw).hexdigest()
                    member = tarfile.TarInfo("generated/" + name)
                    member.size = len(raw)
                    archive.addfile(member, io.BytesIO(raw))
                for id, record in sorted(records.items()):
                    add("teacher/" + id + ".json", record["teacher"])
                    add("forced-profile/" + id + ".json", record["profile"])
                add("public-report.json", report)
                add("plan.json", plan)
                raw = canonical(manifest)
                member = tarfile.TarInfo("generated/bundle-manifest.json")
                member.size = len(raw)
                archive.addfile(member, io.BytesIO(raw))
            if temporary.stat().st_size > runner.MAX_BUNDLE:
                raise ValueError("collection exceeds frozen 3 GiB transport bound")
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return {"archive": str(destination), "sha256": sha256(destination), "bytes": destination.stat().st_size,
            "cases": len(records), "accepted_exceptions": accepted, "engine_slices_allowed": False}


def verify_bundle(generated, runner, exceptions):
    generated = Path(generated).resolve()
    manifest = read_json(generated / "bundle-manifest.json")
    if (manifest["schema"] != "qwen-quant-exception-bundle-v1"
            or manifest["frozen_kit_identity"] != FROZEN_IDENTITY):
        raise ValueError("bundle frozen identity mismatch")
    cases = runner.corpus_cases()
    expected = {f"{folder}/{case['id']}.json" for case in cases for folder in ("teacher", "forced-profile")}
    expected |= {"public-report.json", "plan.json"}
    if set(manifest["files"]) != expected:
        raise ValueError("bundle fixture coverage mismatch")
    actual = {str(path.relative_to(generated)) for path in generated.rglob("*") if path.is_file()}
    if actual != expected | {"bundle-manifest.json"}:
        raise ValueError("bundle has missing or unexpected files")
    for name, digest in manifest["files"].items():
        path = (generated / name).resolve()
        if not path.is_relative_to(generated) or sha256(path) != digest:
            raise ValueError("bundle file digest mismatch: " + name)
    report = read_json(generated / "public-report.json")
    accepted = accepted_failures(report["failures"], exceptions)
    if report["accepted_exceptions"] != accepted or manifest["accepted_exceptions"] != accepted:
        raise ValueError("bundle exception record differs from explicit rulings")
    plan = read_json(generated / "plan.json")
    if plan["identity"] != FROZEN_IDENTITY or plan["entries"] != runner.plan_entries(cases):
        raise ValueError("bundle plan differs from frozen entries")
    return {"verified_cases": len(cases), "accepted_exceptions": accepted, "engine_slices_allowed": False}


def seal(args, runner, gate, exceptions, provenance):
    if args.output.exists():
        raise ValueError("seal output must be new")
    verify_bundle(args.generated, runner, exceptions)
    cases = runner.corpus_cases()
    # Include the sealed refusal row exactly as the frozen sealer requires.
    all_cases = runner.expand(read_json(runner.CORPUS))["cases"]
    teachers = {case["id"]: read_json(args.generated / "teacher" / (case["id"] + ".json")) for case in cases}
    profiles = {case["id"]: read_json(args.generated / "forced-profile" / (case["id"] + ".json")) for case in cases}
    baseline = {case["id"]: read_json(runner.FP32 / (case["id"] + ".json")) for case in cases}
    result = adapted_seal(gate, lambda: gate.seal_profile(all_cases, teachers, profiles, baseline,
                          args.wer_binary.resolve(), read_json(args.private_aggregate)), exceptions, provenance)
    if not runner.atomic_json(args.output, result, exclusive=True):
        raise ValueError("seal output was concurrently created; refusing to overwrite it")
    return {"status": result["status"], "tau": result["tau"], "accepted_exceptions": result["accepted_exceptions"],
            "engine_slices_allowed": result["engine_slices_allowed"], "output": str(args.output)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-kit", type=Path, required=True, help="Unmodified extracted quant-gate-kit root")
    parser.add_argument("--tool-commit", help="Full source commit for a standalone copy without Git metadata")
    parser.add_argument("--accept-exception", type=Path, action="append", default=[],
                        help="JSON object with gate, split, arm, tier, ruling; repeat for multiple exceptions")
    sub = parser.add_subparsers(dest="action", required=True)
    collection = sub.add_parser("collect")
    collection.add_argument("--run", type=Path, required=True)
    collection.add_argument("--wer-binary", type=Path, required=True)
    collection.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify-bundle")
    verify.add_argument("--generated", type=Path, required=True)
    sealing = sub.add_parser("seal")
    sealing.add_argument("--generated", type=Path, required=True)
    sealing.add_argument("--private-aggregate", type=Path, required=True)
    sealing.add_argument("--wer-binary", type=Path, required=True)
    sealing.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    exceptions = load_exceptions(args.accept_exception)
    runner, gate = load_frozen(args.frozen_kit)
    provenance = tool_provenance(args.tool_commit)
    if args.action == "collect":
        result = collect(args, runner, exceptions, provenance)
    elif args.action == "verify-bundle":
        result = verify_bundle(args.generated, runner, exceptions)
    else:
        result = seal(args, runner, gate, exceptions, provenance)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
