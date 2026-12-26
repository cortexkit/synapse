#!/usr/bin/env bash
# Keep crates/synapse-module/doctor-manifest.json in step with the log calls.
#
#   scripts/log-manifest.sh                 fail when the committed list is out of date
#   scripts/log-manifest.sh --write         write the list again
#   scripts/log-manifest.sh --if-installed  check, but don't build the generator for it
#
# `ck doctor` puts a log line into a problem report only if its sentence is on this
# list, so a missing one is missing from every customer's report. The generator only
# reads the sources and takes about a second. If it isn't installed in this version,
# it is built into target/, which CI caches.
set -euo pipefail

VERSION=0.3.4
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mode="${1:-}"
case "$mode" in
  '' | --write | --if-installed) ;;
  *) echo "usage: scripts/log-manifest.sh [--write|--if-installed]" >&2; exit 2 ;;
esac

tool=cortexkit-log-manifest
if [ "$("$tool" --version 2>/dev/null)" != "$tool $VERSION" ]; then
  root="target/tools/$tool-$VERSION"
  if [ ! -x "$root/bin/$tool" ]; then
    if [ "$mode" = --if-installed ]; then
      echo "log sentences not checked: $tool $VERSION isn't installed; CI checks them" >&2
      exit 0
    fi
    cargo install "$tool" --version "=$VERSION" --locked --quiet --root "$root"
  fi
  tool="$root/bin/$tool"
fi

# Every crate whose log calls run inside ck-synapse.
arguments=(--out crates/synapse-module/doctor-manifest.json)
for crate in module worker-host store engine-owned; do
  arguments+=(--crate "crates/synapse-$crate")
done
[ "$mode" = --write ] || arguments+=(--check)

status=0
report="$("$tool" "${arguments[@]}" 2>&1)" || status=$?
[ -z "$report" ] || grep -v '^src/worker_host/worker_logs.rs:' <<< "$report" >&2 || true
if [ "$status" -ne 0 ]; then
  echo "refusing: the log calls and crates/synapse-module/doctor-manifest.json differ;" >&2
  echo "  run scripts/log-manifest.sh --write and commit the result" >&2
  exit "$status"
fi
# The generator only names a call that it can't read, and leaves its line out.
# That's right for the lines that worker_logs.rs passes on from worker programs:
# they can contain anything, so they must stay out of a report.
if [ -n "$(grep -v '^src/worker_host/worker_logs.rs:' <<< "$report")" ]; then
  echo "refusing: the generator can't read the log calls above; give each a fixed sentence" >&2
  echo "  and named fields, none of them called \`message\`" >&2
  exit 1
fi
