#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

find "${PROJECT_ROOT}/third_party/epymarl/results/models" \
  -mindepth 1 -maxdepth 3 -type d 2>/dev/null | sort
