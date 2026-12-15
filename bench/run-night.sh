#!/usr/bin/env bash
# Nightly llama.cpp benchmarks, sequential and idle-gated.
# Fresh results directory per run so no stale JSON mixes into the table.
#
# Usage:  nohup bash bench/run-night.sh > /tmp/night-run.log 2>&1 & disown
# Or via the harness power wrapper as usual — this script calls it per lane.
#
# Preconditions checked up front (fail fast, before waiting for idle):
# - all release binaries built
# - all model snapshots present
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1

BENCH=./target/release/synapse-bench
RESULTS=bench/results/night-$(date +%Y%m%d)
CORPUS=bench/data/corpus-v2.jsonl
PROMPTS=bench/data/microllm-prompts-v1.jsonl
LLAMA_BIN=${LLAMA_SERVER_BIN:-/opt/zerobrew/bin/llama-server}
WAIT_MAX=${WAIT_MAX:-43200}
WAIT_STEP=60
mkdir -p "$RESULTS"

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

# --- Preconditions -----------------------------------------------------------
fail=0
need() { [ -e "$1" ] || { echo "MISSING: $1" >&2; fail=1; }; }
need target/release/lane-llama
need target/release/synapse-bench
need "$CORPUS"
need "$PROMPTS"

SNAP_MLX_EMBED=$(find_snapshot "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/*" || true)
SNAP_GGUF_EMBED=$(find_snapshot "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B-GGUF/snapshots/*" || true)
SNAP_GGUF_LLM=$(find_snapshot "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-GGUF/snapshots/*" || true)
SNAP_MINILM=$(find_snapshot "$HOME/.cache/huggingface/hub/models--Qdrant--all-MiniLM-L6-v2-onnx/snapshots/*" || true)
SNAP_MINILM_GGUF=$(find_snapshot "$HOME/.cache/huggingface/hub/models--second-state--All-MiniLM-L6-v2-Embedding-GGUF/snapshots/*" || true)
SNAP_LFM=$(find_snapshot "$HOME/.cache/huggingface/hub/models--LiquidAI--LFM2.5-230M-GGUF/snapshots/*" || true)
SNAP_GTE_MODERNBERT=$(find_snapshot "$HOME/.cache/huggingface/hub/models--Alibaba-NLP--gte-modernbert-base/snapshots/*" || true)
SNAP_NOMIC_MODERNBERT=$(find_snapshot "$HOME/.cache/huggingface/hub/models--nomic-ai--modernbert-embed-base/snapshots/*" || true)
SNAP_GTE_GGUF=$(find_snapshot "$HOME/.cache/huggingface/hub/models--keisuke-miyako--gte-modernbert-base-gguf/snapshots/*" || true)
SNAP_NOMIC_GGUF=$(find_snapshot "$HOME/.cache/huggingface/hub/models--keisuke-miyako--modernbert-embed-base-gguf-q8_0/snapshots/*" || true)
SNAP_JINA=$(find_snapshot "$HOME/.cache/huggingface/hub/models--jinaai--jina-embeddings-v5-text-nano-retrieval/snapshots/*" || true)
SNAP_QWEN_QUANTS=$(find_snapshot "$HOME/.cache/huggingface/hub/models--mradermacher--Qwen3-Embedding-0.6B-GGUF/snapshots/*" || true)

for v in SNAP_MLX_EMBED SNAP_GGUF_EMBED SNAP_GGUF_LLM SNAP_MINILM SNAP_MINILM_GGUF SNAP_LFM SNAP_GTE_MODERNBERT SNAP_NOMIC_MODERNBERT SNAP_GTE_GGUF SNAP_NOMIC_GGUF SNAP_JINA SNAP_QWEN_QUANTS; do
  [ -n "${!v}" ] || { echo "MISSING snapshot: $v" >&2; fail=1; }
done

need "$SNAP_GGUF_EMBED/Qwen3-Embedding-0.6B-f16.gguf"
need "$SNAP_GGUF_EMBED/Qwen3-Embedding-0.6B-Q8_0.gguf"
need "$SNAP_GTE_MODERNBERT/tokenizer.json"
need "$SNAP_NOMIC_MODERNBERT/tokenizer.json"
need "$SNAP_GTE_GGUF/gte-modernbert-base-F16.gguf"
need "$SNAP_NOMIC_GGUF/modernbert-embed-base-Q8_0.gguf"
need "$SNAP_JINA/tokenizer.json"
need "$SNAP_JINA/v5-nano-retrieval-F16.gguf"
need "$SNAP_JINA/v5-nano-retrieval-Q8_0.gguf"
need "$SNAP_QWEN_QUANTS/Qwen3-Embedding-0.6B.Q4_K_M.gguf"
need "$SNAP_QWEN_QUANTS/Qwen3-Embedding-0.6B.Q6_K.gguf"
[ "$fail" -eq 0 ] || { echo "preconditions failed; fix before the night run" >&2; exit 1; }

# --- Runner ------------------------------------------------------------------
run() {
  local name="$1"; shift
  local waited=0
  echo "=== lane: $name ($(date +%H:%M:%S)) ==="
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

# --- Workload A: Qwen3-Embedding-0.6B (quality-upgrade model) ----------------
run llama-metal-embed \
  ./target/release/lane-llama embed --server-binary "$LLAMA_BIN" \
  --model "$SNAP_GGUF_EMBED/Qwen3-Embedding-0.6B-f16.gguf" \
  --tokenizer "$SNAP_MLX_EMBED/tokenizer.json" \
  --corpus "$CORPUS" --out "$RESULTS/llama-metal-embed.json" \
  --model-label "Qwen3-Embedding-0.6B@gguf-f16"

# --- Workload A comparison with the smaller all-MiniLM-L6-v2 model ----------
run llama-metal-minilm-embed \
  ./target/release/lane-llama embed --server-binary "$LLAMA_BIN" \
  --model "$SNAP_MINILM_GGUF/all-MiniLM-L6-v2-ggml-model-f16.gguf" \
  --tokenizer "$SNAP_MINILM/tokenizer.json" \
  --corpus "$CORPUS" --out "$RESULTS/llama-metal-minilm-embed.json" \
  --pooling mean \
  --model-label "all-MiniLM-L6-v2@gguf-f16-metal"

run llama-cpu-minilm-embed \
  ./target/release/lane-llama embed --server-binary "$LLAMA_BIN" \
  --model "$SNAP_MINILM_GGUF/all-MiniLM-L6-v2-ggml-model-f16.gguf" \
  --tokenizer "$SNAP_MINILM/tokenizer.json" \
  --corpus "$CORPUS" --out "$RESULTS/llama-cpu-minilm-embed.json" \
  --pooling mean --gpu-layers 0 \
  --model-label "all-MiniLM-L6-v2@gguf-f16-cpu"

# --- Model matrix: ModernBERT-class + Jina + Qwen3 quant lanes ---------------
run llama-metal-gte-modernbert-embed \
  ./target/release/lane-llama embed --server-binary "$LLAMA_BIN" \
  --model "$SNAP_GTE_GGUF/gte-modernbert-base-F16.gguf" \
  --tokenizer "$SNAP_GTE_MODERNBERT/tokenizer.json" \
  --corpus "$CORPUS" --out "$RESULTS/llama-metal-gte-modernbert-embed.json" \
  --pooling cls \
  --model-label "gte-modernbert-base@gguf-f16"

run llama-metal-nomic-modernbert-embed \
  ./target/release/lane-llama embed --server-binary "$LLAMA_BIN" \
  --model "$SNAP_NOMIC_GGUF/modernbert-embed-base-Q8_0.gguf" \
  --tokenizer "$SNAP_NOMIC_MODERNBERT/tokenizer.json" \
  --corpus "$CORPUS" --out "$RESULTS/llama-metal-nomic-modernbert-embed.json" \
  --pooling mean --prefix-document "search_document: " \
  --model-label "modernbert-embed-base@gguf-q8_0"

run llama-metal-jina-v5-nano-embed \
  ./target/release/lane-llama embed --server-binary "$LLAMA_BIN" \
  --model "$SNAP_JINA/v5-nano-retrieval-F16.gguf" \
  --tokenizer "$SNAP_JINA/tokenizer.json" \
  --corpus "$CORPUS" --out "$RESULTS/llama-metal-jina-v5-nano-embed.json" \
  --pooling last \
  --model-label "jina-embeddings-v5-text-nano-retrieval@gguf-f16"

run llama-metal-qwen-q4-k-m-embed \
  ./target/release/lane-llama embed --server-binary "$LLAMA_BIN" \
  --model "$SNAP_QWEN_QUANTS/Qwen3-Embedding-0.6B.Q4_K_M.gguf" \
  --tokenizer "$SNAP_MLX_EMBED/tokenizer.json" \
  --corpus "$CORPUS" --out "$RESULTS/llama-metal-qwen-q4-k-m-embed.json" \
  --min-parity 0.0 --pooling last \
  --model-label "Qwen3-Embedding-0.6B@gguf-q4_k_m"

run llama-metal-qwen-q6-k-embed \
  ./target/release/lane-llama embed --server-binary "$LLAMA_BIN" \
  --model "$SNAP_QWEN_QUANTS/Qwen3-Embedding-0.6B.Q6_K.gguf" \
  --tokenizer "$SNAP_MLX_EMBED/tokenizer.json" \
  --corpus "$CORPUS" --out "$RESULTS/llama-metal-qwen-q6-k-embed.json" \
  --min-parity 0.0 --pooling last \
  --model-label "Qwen3-Embedding-0.6B@gguf-q6_k"

run llama-metal-qwen-q8-0-embed \
  ./target/release/lane-llama embed --server-binary "$LLAMA_BIN" \
  --model "$SNAP_GGUF_EMBED/Qwen3-Embedding-0.6B-Q8_0.gguf" \
  --tokenizer "$SNAP_MLX_EMBED/tokenizer.json" \
  --corpus "$CORPUS" --out "$RESULTS/llama-metal-qwen-q8-0-embed.json" \
  --min-parity 0.0 --pooling last \
  --model-label "Qwen3-Embedding-0.6B@gguf-q8_0"

# --- Workload B: micro-LLM one-shots -----------------------------------------
run llama-metal-microllm \
  ./target/release/lane-llama microllm --server-binary "$LLAMA_BIN" \
  --model "$SNAP_GGUF_LLM/Qwen3-0.6B-Q8_0.gguf" \
  --prompts "$PROMPTS" --out "$RESULTS/llama-metal-microllm.json" \
  --model-label "Qwen3-0.6B@gguf-q8_0"

run llama-metal-microllm-lfm \
  ./target/release/lane-llama microllm --server-binary "$LLAMA_BIN" \
  --model "$SNAP_LFM/LFM2.5-230M-Q8_0.gguf" \
  --prompts "$PROMPTS" --out "$RESULTS/llama-metal-microllm-lfm.json" \
  --model-label "LFM2.5-230M@gguf-q8_0"

echo "night run complete ($(date +%H:%M:%S)); results in $RESULTS/"
