#!/usr/bin/env python3
"""Rebuild the public WAVs and generate the additional language-hint receipt."""

import argparse
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
from types import SimpleNamespace

from generate_parakeet import wav_bytes
from generate_qwen3_asr import one
from qwen3_asr_corpus import dump, expand
from qwen3_asr_quant import QuantReference
from qwen3_asr_reference import fetch_model, pcm, sha256
from run_qwen3_asr_quant import prepare_audio

HERE = Path(__file__).resolve().parent
CASES = {
    "biased": "single-name-8555-292519-0002",
    "hinted": "librispeech-test-clean-1188-133604-0030",
    "near-silence": "near-silence-00",
}


def rebuild_audio(document, cache, output):
    import soundfile as sf

    expanded = expand(document)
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
        prepare_audio(case, expanded["sources"], cache)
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
    return available[CASES["hinted"]], receipt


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
    corpus = HERE / "qwen3-asr-corpus.json"
    case, audio = rebuild_audio(json.loads(corpus.read_bytes()), args.cache, args.output)
    case = {**case, "id": case["id"] + "-hint-en", "language_hint": "English"}
    model = fetch_model(args.cache)
    raw = args.work / "fp32"
    one(SimpleNamespace(cache=args.cache, corpus=corpus, output=raw, tokens_per_second=25,
                        weight_facts=False), case)

    # Release the FP32 model before constructing the teacher, which loads its
    # own FP32 model then replaces the weights with dequantized canonical Q8.
    import gc
    import subprocess

    gc.collect()
    derived = args.work / "derived"
    subprocess.run([args.derive_bin, "qwen3-asr-1.7b", model, derived], check=True)
    artifacts, = derived.rglob("weights.q8_0")
    teacher = QuantReference(model, artifacts.parent).run(case, pcm(case, args.cache))
    fp32 = raw / "traces" / (case["id"] + ".json")
    teacher["audio_sha256"] = audio["hinted"]["audio_sha256"]
    teacher["fp32_trace_sha256"] = sha256(fp32)
    tau = json.loads((HERE / "qwen3-asr-quant-profile.json").read_bytes())["tau"]
    if (teacher["stop_reason"] != "stop" or not teacher["text"]
            or teacher["language"] != case["language_hint"]
            or not min(teacher["top_two_margins"]) > tau):
        raise ValueError(f"language-hint teacher does not qualify: {teacher}")
    (args.output / "hinted.fp32.json").write_bytes(fp32.read_bytes())
    dump(args.output / "hinted.teacher.json", teacher)
    dump(args.output / "generation.json", {
        "revision": args.revision,
        "python": platform.python_version(),
        "platform": platform.machine(),
        "attention": "eager",
        "packages": {name: version(name) for name in (
            "torch", "qwen-asr", "transformers", "accelerate", "numpy", "soundfile", "librosa", "pyarrow")},
        "audio": audio,
        "corpus_sha256": sha256(corpus),
        "fp32_generator_sha256": sha256(HERE / "generate_qwen3_asr.py"),
        "q8_generator_sha256": sha256(HERE / "qwen3_asr_quant.py"),
        "hinted_teacher_sha256": sha256(args.output / "hinted.teacher.json"),
        "parity_manifest_sha256": sha256(HERE.parent / "models.json"),
    })


if __name__ == "__main__":
    main()
