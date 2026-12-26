#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then echo "usage: $0 WORK_DIRECTORY PROCESSES" >&2; exit 2; fi
work=$(cd "$1" && pwd)
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
"$work/venv/bin/python" bench/parity/reference/run_qwen3_asr_windows.py "$work" "$2"
