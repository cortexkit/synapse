#!/usr/bin/env bash
# Run inside the release workflow's pinned CUDA image, with /src and /out mounted.
set -euo pipefail

glibc=$(getconf GNU_LIBC_VERSION)
if [ "$glibc" != 'glibc 2.28' ]; then
  echo "Expected glibc 2.28 in the CUDA build image, found $glibc" >&2
  exit 1
fi

# The two packages come from different repositories, and a mirror can have one
# update of them hours before the other. --nobest then takes the newest versions
# that fit together instead of refusing.
dnf -y --nobest --disablerepo=cuda --disablerepo=ubi-8-appstream --enablerepo=powertools \
  install gcc-c++ libstdc++-static

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export CARGO_HOME="$scratch/cargo" RUSTUP_HOME="$scratch/rustup"
export CARGO_TARGET_DIR="$scratch/target"
bootstrap="https://static.rust-lang.org/rustup/archive/1.28.2/$RUST_TARGET/rustup-init"
(
  cd "$scratch"
  curl --fail --silent --show-error --location --retry 3 "$bootstrap" -o rustup-init
  curl --fail --silent --show-error --location --retry 3 "$bootstrap.sha256" -o rustup-init.sha256
  sha256sum --check rustup-init.sha256
  chmod +x rustup-init
  ./rustup-init -y --profile minimal --component clippy --default-toolchain "$CUDA_RUST_VERSION" --no-modify-path
)
export PATH="$CARGO_HOME/bin:$PATH"

export CUDA_HOME=/usr/local/cuda NVCC_CCBIN=/usr/bin/g++
# The image advertises NVIDIA driver stubs for development. The worker
# dynamically loads the installed driver; it must not link to a stub.
unset LIBRARY_PATH
archive=$("$NVCC_CCBIN" -print-file-name=libstdc++.a)
test -f "$archive"
export SYNAPSE_CUDA_STATIC_LIBSTDCXX="${archive%/*}"
getconf GNU_LIBC_VERSION
"$NVCC_CCBIN" --version
nvcc --version
cargo --version
cargo build --release --locked --target "$RUST_TARGET" -p synapse-worker-cuda \
  --features cuda --bin ck-synapse-worker-cuda
# No other job has nvcc, so nothing else checks the code behind the CUDA feature.
cargo clippy --release --locked --target "$RUST_TARGET" -p synapse-engine-cuda -p synapse-worker-cuda \
  --features synapse-worker-cuda/cuda --all-targets -- -D warnings
install -m 755 -o "$HOST_UID" -g "$HOST_GID" \
  "$CARGO_TARGET_DIR/$RUST_TARGET/release/ck-synapse-worker-cuda" /out/ck-synapse-worker-cuda
