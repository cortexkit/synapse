#!/usr/bin/env bash
set -euo pipefail

row=${1:?pass a row from bench/parity/machines.json}
case "$row" in
  metal-m5) host=Darwin ;;
  cuda-linux-nvidia|vulkan-linux-nvidia|vulkan-linux-amd) host=Linux ;;
  cuda-windows-nvidia|vulkan-windows-nvidia|vulkan-windows-amd) host=Windows ;;
  *) printf 'Not a Qwen3-ASR release row: %s\n' "$row" >&2; exit 2 ;;
esac
case "$(uname -s)" in
  MINGW*|MSYS*) actual=Windows ;;
  *) actual=$(uname -s) ;;
esac
if [[ "$host" != "$actual" ]]; then
  printf '%s needs native %s hardware; got %s\n' "$row" "$host" "$actual" >&2
  exit 2
fi
: "${SYNAPSE_CERTIFY_RUNNER:?absolute path to the clean candidate-source ckdev-synapse-certify binary}"
: "${SYNAPSE_CERTIFY_CHECKOUT:?clean candidate-source checkout root}"
: "${SYNAPSE_CERTIFY_ASSETS:?aggregate root containing extracted darwin-arm64/linux-x64/windows-x64 assets}"
: "${SYNAPSE_CERTIFY_MIRROR:?loopback mirror directory}"
: "${SYNAPSE_ASR_CHECKPOINT:?directory containing the pinned Qwen3-ASR checkpoint files}"
: "${SYNAPSE_ASR_PUBLIC_TEACHER:?q8 directory from the sealed windowed reference run}"
: "${SYNAPSE_ASR_TENSOR_MIRROR:?parent directory of the qwen3-asr-1.7b tensor mirror}"
: "${SYNAPSE_ASR_PUBLIC_AUDIO_CACHE:?sealed public cache root containing audio/}"

exec "$SYNAPSE_CERTIFY_RUNNER" run --row "$row" --model qwen3-asr-1.7b \
  --assets "$SYNAPSE_CERTIFY_ASSETS" --checkout "$SYNAPSE_CERTIFY_CHECKOUT" \
  --mirror "$SYNAPSE_CERTIFY_MIRROR"
