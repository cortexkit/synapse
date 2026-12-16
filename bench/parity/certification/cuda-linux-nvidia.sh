#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/run-cell.sh" cuda-linux-nvidia
