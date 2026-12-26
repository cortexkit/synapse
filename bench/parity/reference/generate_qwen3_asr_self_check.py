#!/usr/bin/env python3
"""Rebuild the public WAVs and generate all built-in FP32 and Q8 receipts."""

import argparse
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform

from generate_parakeet import wav_bytes
from prepare_qwen3_asr_windows import stage_audio
from qwen3_asr_corpus import dump, expand
from qwen3_asr_quant import QuantReference
from qwen3_asr_reference import Reference, artifact, canonical, fetch_model, pcm, sha256

HERE = Path(__file__).resolve().parent
SUBSET = HERE.parent / "fixtures" / "qwen3-asr-1.7b" / "self-check.json"
HISTORICAL = SUBSET.with_suffix("")
CASES = {
    "hinted": "librispeech-test-clean-1188-133604-0030",
    "biased": "single-name-8555-292519-0002",
    "near-silence": "near-silence-00",
}


def rebuild_audio(document, cache, output):
    import soundfile as sf

    expanded = expand(document)
    stage_audio(document, cache)
    available = {case["id"]: case for case in expanded["cases"]}
    rows = {case["id"]: case for case in document["cases"]}
    receipt = {}
    for role, case_id in CASES.items():
        case = available[case_id]
        recording_id = rows[case_id]["recording"]
        recording = document["recordings"][recording_id]
        canonical = json.dumps(recording, sort_keys=True, ensure_ascii=False,
                               separators=(",", ":")).encode()
        if hashlib.sha256(canonical).hexdigest() != recording_id:
            raise ValueError(f"{case_id}: recording recipe changed")
        audio = pcm(case, cache)
        # PCM16 would turn the nonzero near-silence sample into digital silence.
        subtype = "FLOAT" if role == "near-silence" else "PCM_16"
        raw = wav_bytes(audio, 16000, subtype)
        round_trip, rate = sf.read(io.BytesIO(raw), dtype="float32")
        samples = audio.astype("<f4", copy=False).tobytes()
        if rate != 16000 or len(audio) != case["sample_count"] or round_trip.tobytes() != samples:
            raise ValueError(f"{case_id}: encoded WAV changed teacher input")
        path = output / f"{role}.wav"
        path.write_bytes(raw)
        receipt[role] = {
            "case_id": case_id,
            "recording": recording_id,
            "source_audio_sha256": case.get("audio_sha256"),
            "audio_sha256": hashlib.sha256(samples).hexdigest(),
            "wav_sha256": sha256(path),
        }
    return {role: available[case_id] for role, case_id in CASES.items()}, receipt


def self_check_cases(corpus_cases, audio):
    seals = {case["id"]: case for case in json.loads(SUBSET.read_bytes())["cases"]}
    cases = {}
    for role, corpus_case in corpus_cases.items():
        case_id = corpus_case["id"] + "-hint-en" if role == "hinted" else corpus_case["id"]
        seal = seals[case_id]
        if audio[role]["wav_sha256"] != seal["wav_sha256"]:
            raise ValueError(f"{case_id}: rebuilt WAV differs from its seal")
        # Reuse the public recording and reference text, not the corpus name list.
        cases[role] = {**corpus_case, "id": case_id, "terms": seal["terms"],
                       "language_hint": {None: None, "en": "English"}[seal["language_hint"]]}
    return cases


def replay(teacher_model, cases, audio, cache, raw, output):
    tau = json.loads((HERE / "qwen3-asr-quant-profile.json").read_bytes())["tau"]
    receipts = {}
    for role, case in cases.items():
        teacher = teacher_model.run(case, pcm(case, cache))
        fp32 = raw / "traces" / (case["id"] + ".json")
        teacher["audio_sha256"] = audio[role]["audio_sha256"]
        teacher["fp32_trace_sha256"] = sha256(fp32)
        if (teacher["stop_reason"] != "stop" or not min(teacher["top_two_margins"]) > tau
                or (role == "hinted" and (not teacher["text"]
                                          or teacher["language"] != case["language_hint"]))
                or (role == "biased" and (teacher["text"], teacher["language"]) != ("Venice.", "English"))):
            raise ValueError(f"{role} teacher does not qualify: {teacher}")
        (output / f"{role}.fp32.json").write_bytes(fp32.read_bytes())
        dump(output / f"{role}.teacher.json", teacher)
        receipts[role] = {"fp32_sha256": teacher["fp32_trace_sha256"],
                          "teacher_sha256": sha256(output / f"{role}.teacher.json")}
    return receipts


def regenerate_fp32(model, cases, audio, cache, output):
    reference = Reference(model)
    for role, case in cases.items():
        historic = (HISTORICAL / f"{role}.fp32.json").read_bytes()
        original = json.loads(historic)
        row = reference.run(case, pcm(case, cache), output, 25)
        # The original corpus and rules identify the built-in seal. Compare
        # numerical fields using that metadata, not the current release corpus.
        row.update(corpus_sha256=original["corpus_sha256"],
                   reference_rules_sha256=original["reference_rules_sha256"],
                   model_input_audio_sha256=audio[role]["audio_sha256"])
        if canonical(row) != historic:
            raise ValueError(f"{role} regenerated FP32 trace differs from its built-in seal")
        artifact(output, historic, f"traces/{case['id']}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--derive-bin", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    corpus = HERE / "qwen3-asr-self-check-inputs.json"
    corpus_cases, audio = rebuild_audio(json.loads(corpus.read_bytes()), args.cache, args.output)
    cases = self_check_cases(corpus_cases, audio)
    model = fetch_model(args.cache)
    raw = args.work / "fp32"
    regenerate_fp32(model, cases, audio, args.cache, raw)
    # Release the FP32 model and its hooks before loading the Q8 model.
    import gc
    gc.collect()

    import subprocess

    derived = args.work / "derived"
    subprocess.run([args.derive_bin, "qwen3-asr-1.7b", model, derived], check=True)
    artifacts, = derived.rglob("weights.q8_0")
    receipts = replay(QuantReference(model, artifacts.parent), cases, audio, args.cache, raw, args.output)
    dump(args.output / "generation.json", {
        "revision": args.revision,
        "python": platform.python_version(),
        "platform": platform.machine(),
        "attention": "sdpa",
        "packages": {name: version(name) for name in (
            "torch", "qwen-asr", "transformers", "accelerate", "numpy", "soundfile", "librosa", "pyarrow")},
        "audio": audio,
        "corpus_sha256": sha256(corpus),
        "fp32_generator_sha256": sha256(Path(__file__)),
        "q8_generator_sha256": sha256(HERE / "qwen3_asr_quant.py"),
        "self_check_generator_sha256": sha256(Path(__file__)),
        "receipts": receipts,
        "parity_manifest_sha256": sha256(HERE.parent / "models.json"),
    })


if __name__ == "__main__":
    main()
