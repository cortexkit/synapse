"""Checks for the CPU run environment and FP32 traces."""

import math
from pathlib import Path
import platform

from qwen3_asr_corpus import audio_tokens
from qwen3_asr_reference import generation_stop_reason


def cpu_facts():
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        raise ValueError("the full reference must run on one x86 Linux venue")
    blocks = Path("/proc/cpuinfo").read_text().strip().split("\n\n")
    processors = [dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
                  for block in blocks]
    processors = [{key.strip(): value.strip() for key, value in p.items()} for p in processors]
    models = sorted({p["model name"] for p in processors})
    flags = sorted({tuple(sorted(p["flags"].split())) for p in processors})
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return {"cpu_models": models, "cpu_flag_sets": [list(f) for f in flags],
            "logical_cpus": len(processors), "platform": platform.platform(),
            "physical_memory_bytes": int(memory["MemTotal"].split()[0]) * 1024}


def check_termination(row):
    reason = generation_stop_reason(row["generated_ids"], row["cap"], (151643, 151645))
    if row["stop_reason"] != reason or row["cap"] != row["max_new_tokens"]:
        raise ValueError("trace stop reason or cap differs: " + row["id"])
    if row["generation_max_length"] != len(row["prompt_ids"]) + row["max_new_tokens"]:
        raise ValueError("trace generation length budget differs: " + row["id"])
    if len(row["generated_ids"]) != len(row["top_two_margins"]) or any(
            not math.isfinite(m) or m < 0 for m in row["top_two_margins"]):
        raise ValueError("invalid top-two margins: " + row["id"])


def check_case(row, case):
    if any(row.get(key) != case[key] for key in ("id", "split", "sample_count", "ground_truth")):
        raise ValueError("trace case identity differs: " + case["id"])
    if row.get("tier") != case.get("tier"):
        raise ValueError("trace case tier differs: " + case["id"])
    if case.get("refusal"):
        if row.get("refusal") != case["refusal"] or any(key in row for key in ("generated_ids", "mel", "encoder")):
            raise ValueError("over-limit fixture was not refused")
        return
    if "refusal" in row:
        raise ValueError("unexpected reference refusal")
    frames = case["sample_count"] // 160
    count = audio_tokens(frames)
    span = row["span"]
    positions = [i for i, token in enumerate(row["prompt_ids"]) if token == 151676]
    if (row["valid_mel_frames"] != frames or row["mel_frames"] != frames or
            row["encoder_width"] != 2048 or span["len"] != count or
            positions != list(range(span["start"], span["start"] + count)) or
            row["mel"]["bytes"] != frames * 128 * 4 or row["encoder"]["bytes"] != count * 2048 * 4):
        raise ValueError("reference tensor/prompt shape differs: " + case["id"])
