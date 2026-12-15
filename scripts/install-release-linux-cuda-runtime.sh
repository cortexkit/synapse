#!/usr/bin/env bash
# GitHub release runners need the CUDA user-space libraries but no driver stubs.
set -euo pipefail

case "$1" in
  linux-x64)
    platform=linux-x86_64
    pins='cuda_cudart 13.2.75 9502ab2c7824e5ef3b554d290b9f564c5026994f469b99c72451a53578f386b9
libcublas 13.4.0.1 eda8001ac6b9a6ad862d054aa9b502ff39684147f1e86d02cc0a58a5ce67f62e'
    ;;
  linux-arm64)
    platform=linux-sbsa
    pins='cuda_cudart 13.2.75 42caf374e4e7e90ebcbb1470c08a51417c5a941e8c04b745d8be0ade759119fb
libcublas 13.4.0.1 c4d7e9d8f976aa866c48c5e186db61bf617805dafe97f1c32277162e719d7e03'
    ;;
  *) echo "Unsupported CUDA runtime platform: $1" >&2; exit 1 ;;
esac

base=https://developer.download.nvidia.com/compute/cuda/redist
components="$RUNNER_TEMP/cuda-components"
mkdir -p "$components"
while read -r name version sha256; do
  archive="$name-$platform-$version-archive.tar.xz"
  curl --fail --location --retry 3 "$base/$name/$platform/$archive" -o "$components/$archive"
  python3 scripts/check-release-candidate.py extract --archive "$components/$archive" \
    --sha256 "$sha256" --destination "$components/$name" --strip-components 1
done <<< "$pins"
echo "LD_LIBRARY_PATH=$components/cuda_cudart/lib:$components/libcublas/lib" >> "$GITHUB_ENV"
