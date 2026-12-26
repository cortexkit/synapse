"""Prepare pinned public WAV inputs and aggregate public name observations."""

import argparse
import os
import hashlib
import importlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
import sys

PARITY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARITY / "reference"))

corpus_reference = importlib.import_module("qwen3_asr_corpus")
audio_reference = importlib.import_module("qwen3_asr_reference")
SCORER_SHA256 = "d73eaa81fba20cc9492a3445a306c0b15bdfe69d322c93a9d7cf06a73aaba8f8"


def name_scorer():
    path = PARITY.parent / "lanes/stt-bias/score.py"
    if audio_reference.sha256(path) != SCORER_SHA256:
        raise ValueError("name scorer differs from the pinned score.py")
    spec = importlib.util.spec_from_file_location("certification_name_scorer", path)
    if spec is None or spec.loader is None:
        raise ValueError("name scorer could not be imported")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_bytes(audio_reference.canonical(value))


def cases():
    return corpus_reference.expand(load(PARITY / "reference/qwen3-asr-corpus.json"))["cases"]


def prepare(audio_cache, teacher, output):
    import numpy as np
    wave = importlib.import_module("generate_parakeet").wav_bytes

    receipts = []
    output.mkdir()
    done = {}
    corpus = cases()
    teacher_files = {p.stem: p for p in teacher.glob("*.json")}
    if set(teacher_files) != {r["id"] for r in corpus if not r.get("refusal")}:
        raise ValueError("teacher directory does not cover the sealed corpus")
    aggregate = hashlib.sha256(audio_reference.canonical({k: load(p) for k, p in teacher_files.items()})).hexdigest()
    dump(output / "teacher-sha256.json", aggregate)
    for row in corpus:
        trace = baseline(row)
        seal = trace["model_input_audio_sha256"]
        if seal not in done:
            samples = audio_reference.pcm(row, audio_cache)
            if hashlib.sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest() != seal:
                raise ValueError(f"audio sample digest mismatch: {row['id']}")
            # Use PCM16 only when decoding it makes exactly the same samples.
            scaled = samples * 32768
            exact = np.all((scaled >= -32768) & (scaled <= 32767) & (scaled == np.trunc(scaled)))
            raw = wave(samples, 16000, "PCM_16" if exact else "FLOAT")
            (output / (seal + ".wav")).write_bytes(raw)
            done[seal] = hashlib.sha256(raw).hexdigest()
        receipts.append({**row, "wav": seal + ".wav", "wav_sha256": done[seal]})
    dump(output / "cases.json", receipts)


def baseline(row):
    return load(PARITY / "fixtures/qwen3-asr-1.7b/traces" / (row["id"] + ".json"))


def name_counts(rows, fp32, served, scorer):
    by_list = defaultdict(list)
    for row in rows:
        if row["split"] == "earnings22-test-200":
            key = "earnings-listed" if row["terms"] else "earnings-unlisted"
            by_list[key].append(row)

    def totals(rows, texts):
        result = {"hits": 0, "occurrences": 0, "false": 0}
        for r in rows:
            score = scorer.score_clip({"reference": r["ground_truth"], "vocabulary": r["vocabulary"],
                                       "expected": []}, texts[r["id"]])
            result["hits"] += score["term_hits"]
            result["occurrences"] += score["term_occurrences"]
            result["false"] += score["false_insertions"]
        return result

    return {key: {"fp32": totals(group, fp32), "engine": totals(group, served)}
            for key, group in by_list.items()}


def score(output_file, texts_file):
    scorer = name_scorer()
    texts = load(texts_file)
    rows = [r for r in cases() if not r.get("refusal")]
    # A rehearsal (SYNAPSE_ASR_REHEARSAL_CASES) scores only the cases it ran;
    # the runner never writes a record from it.
    if os.environ.get("SYNAPSE_ASR_REHEARSAL_CASES"):
        rows = [r for r in rows if r["id"] in texts]
    if set(texts) != {r["id"] for r in rows}:
        raise ValueError("incomplete public observations")

    served_probes, direct_probes = 0, 0
    for r in rows:
        out = texts[r["id"]]
        if r["split"] in ("near-silence", "noise", "single-name"):
            # A single-name probe speaks its own noun, so only the other listed
            # names count, in both served and direct text.
            forbidden = [t for t in r["terms"] if t != r.get("noun")]
            served_probes += bool(scorer.spans(scorer.norm(out["served"]).split(), forbidden))
            direct_probes += bool(scorer.spans(scorer.norm(out["direct"]).split(), forbidden))
    served = {k: v["served"] for k, v in texts.items()}
    fp32 = {r["id"]: baseline(r)["text"] for r in rows if r["split"] == "earnings22-test-200"}
    dump(output_file, {
        "names": name_counts(rows, fp32, served, scorer),
        "listed_name_probes": served_probes, "forbidden_name_probes": direct_probes,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_subparsers(dest="mode", required=True)
    p_prepare = p.add_parser("prepare")
    p_prepare.add_argument("cache", type=Path)
    p_prepare.add_argument("teacher", type=Path)
    p_prepare.add_argument("output", type=Path)
    p_score = p.add_parser("score")
    p_score.add_argument("output", type=Path)
    p_score.add_argument("texts", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.cache, args.teacher, args.output)
    else:
        score(args.output, args.texts)
