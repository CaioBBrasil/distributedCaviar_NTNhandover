#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export DATASET_LIST="40 80"
export RUN_LABEL="40_80"
export QMIX_MICROBATCH_40="${QMIX_MICROBATCH_40:-16}"
export QMIX_MICROBATCH_80="${QMIX_MICROBATCH_80:-16}"

exec bash "${SCRIPT_DIR}/train_comparison_40_60_monitored.sh"
