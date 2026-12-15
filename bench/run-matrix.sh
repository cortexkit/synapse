#!/usr/bin/env bash
# Serial, idle-gated bench matrix. Safe to start on a busy machine: each lane
# waits (up to WAIT_MAX) for the idle gate before measuring, so results are
# never contaminated by other workloads.
set -euo pipefail
cd "$(dirname "$0")/.."

# Keep the existing corpus/power path unchanged; release uses a separate matrix.
if [ "${1:-}" = "release" ]; then
  shift
  exec python3 bench/harness/release_matrix.py "$@"
fi

BENCH=./target/release/synapse-bench
RESULTS=bench/results
# corpus-v2 is the fixture used for release benchmark results. When regenerating
# it, use a corpus with an independent license; corpus-v1 is line-chunked and
# suitable only for integration tests.
CORPUS=bench/data/corpus-v2.jsonl
PROMPTS=bench/data/microllm-prompts-v1.jsonl
WAIT_MAX=${WAIT_MAX:-14400}   # max seconds to wait for idle per lane (4h)
WAIT_STEP=60

wait_for_idle_and_run() {
  local name="$1"; shift
  local waited=0
  echo "=== lane: $name ==="
  until $BENCH power --out "$RESULTS/$name.measure.json" -- "$@"; do
    waited=$((waited + WAIT_STEP))
    if [ "$waited" -ge "$WAIT_MAX" ]; then
      echo "gave up waiting for idle for $name after ${WAIT_MAX}s" >&2
      return 1
    fi
    echo "machine busy; retrying $name in ${WAIT_STEP}s (waited ${waited}s)"
    sleep "$WAIT_STEP"
  done
}

find_snapshot() {
  local pattern="$1"
  local found
  # Expand the caller-supplied glob so a missing snapshot remains distinguishable.
  shopt -s nullglob
  # shellcheck disable=SC2086
  for found in $pattern; do
    printf '%s\n' "$found"
    shopt -u nullglob
    return 0
  done
  shopt -u nullglob
  return 1
}

SNAP_MLX_EMBED=$(find_snapshot "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/*")

SNAP_GGUF_EMBED=$(find_snapshot "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B-GGUF/snapshots/*")
SNAP_GGUF_LLM=$(find_snapshot "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-GGUF/snapshots/*")

# llama-server / Metal embedding (workload A)
wait_for_idle_and_run llama-metal-embed \
  ./target/release/lane-llama embed \
  --model "$SNAP_GGUF_EMBED/Qwen3-Embedding-0.6B-f16.gguf" \
  --tokenizer "$SNAP_MLX_EMBED/tokenizer.json" \
  --corpus "$CORPUS" \
  --out "$RESULTS/llama-metal-embed.json" \
  --vectors-out "$RESULTS/llama-metal-embed-vectors.jsonl" \
  --model-label "Qwen3-Embedding-0.6B@gguf-f16"

# llama-server / Metal micro-LLM one-shot (workload B)
wait_for_idle_and_run llama-metal-microllm \
  ./target/release/lane-llama microllm \
  --model "$SNAP_GGUF_LLM/Qwen3-0.6B-Q8_0.gguf" \
  --prompts "$PROMPTS" \
  --out "$RESULTS/llama-metal-microllm.json" \
  --model-label "Qwen3-0.6B@gguf-q8_0"

# LFM2.5-230M uses the same prompts to compare micro-LLM throughput.
SNAP_LFM=$(find_snapshot "$HOME/.cache/huggingface/hub/models--LiquidAI--LFM2.5-230M-GGUF/snapshots/*")
wait_for_idle_and_run llama-metal-microllm-lfm \
  ./target/release/lane-llama microllm \
  --model "$SNAP_LFM/LFM2.5-230M-Q8_0.gguf" \
  --prompts "$PROMPTS" \
  --out "$RESULTS/llama-metal-microllm-lfm.json" \
  --model-label "LFM2.5-230M@gguf-q8_0"

echo "matrix complete; results in $RESULTS/"
