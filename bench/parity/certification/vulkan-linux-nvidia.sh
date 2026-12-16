#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/run-cell.sh" vulkan-linux-nvidia
