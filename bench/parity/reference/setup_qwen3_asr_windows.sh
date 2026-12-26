#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then echo "usage: $0 WORK_DIRECTORY" >&2; exit 2; fi
mkdir -p "$1"
work=$(cd "$1" && pwd)
cd "$(dirname "$0")/../../.."

ref=bench/parity/reference
original=1fccc1b67dffbb5a3c1060a39a0f39870c9fb5c9
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -x "$work/venv/bin/python" ]]; then python3 -m venv "$work/venv"; fi
python="$work/venv/bin/python"
"$python" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
"$python" -m pip install -r "$ref/requirements-qwen3-asr.txt"

git show "$original:$ref/qwen3-asr-corpus.json" > "$work/original-corpus.json"
mkdir -p "$work/result"
"$python" "$ref/prepare_qwen3_asr_windows.py" --original-corpus "$work/original-corpus.json" \
  --cache "$work/cache" --output "$work/result/corpus.json"
PYTHONPATH="$ref" "$python" - "$work/cache" <<'PY'
from pathlib import Path
import sys
from qwen3_asr_reference import deterministic_runtime, fetch_model

deterministic_runtime()
fetch_model(Path(sys.argv[1]))
PY

if [[ ! -f "$work/q8-artifacts.txt" ]]; then
  cargo build --locked --release --manifest-path bench/parity/Cargo.toml \
    --target-dir "$work/cargo-target" --no-default-features --features q8-derive --bin q8-derive
  derived=$(mktemp -d "$work/q8.XXXXXX")
  "$work/cargo-target/release/q8-derive" qwen3-asr-1.7b "$work/cache/model/qwen3-asr-1.7b" "$derived" \
    > "$work/result/derivation.json"
  files=("$derived"/owned-decode-q8/*/weights.q8_0)
  [[ ${#files[@]} == 1 && -f "${files[0]}" ]]
  dirname "${files[0]}" > "$work/q8-artifacts.txt"
fi
echo "Qwen3-ASR CPU reference inputs ready: $work"
