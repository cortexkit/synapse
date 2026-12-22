#!/usr/bin/env bash
# Install the pinned cuBLAS libraries that the release build tests the CUDA
# worker with. The worker carries the CUDA runtime itself.
set -euo pipefail

case "$1" in
  linux-x64)
    platform=linux-x86_64
    sha256=eda8001ac6b9a6ad862d054aa9b502ff39684147f1e86d02cc0a58a5ce67f62e
    ;;
  linux-arm64)
    platform=linux-sbsa
    sha256=c4d7e9d8f976aa866c48c5e186db61bf617805dafe97f1c32277162e719d7e03
    ;;
  *) echo "Unsupported CUDA runtime platform: $1" >&2; exit 1 ;;
esac

name=libcublas
archive="$name-$platform-13.4.0.1-archive.tar.xz"
components="$RUNNER_TEMP/cuda-components"
mkdir -p "$components"
curl --fail --location --retry 3 \
  "https://developer.download.nvidia.com/compute/cuda/redist/$name/$platform/$archive" -o "$components/$archive"
python3 scripts/check-release-candidate.py extract --archive "$components/$archive" \
  --sha256 "$sha256" --destination "$components/$name" --strip-components 1
# Not LD_LIBRARY_PATH: the programs must start without it.
echo "CUBLAS_DIR=$components/$name/lib" >> "$GITHUB_ENV"
