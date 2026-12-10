#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 CHECKPOINT_DIR [DATASET] [TEST_EPISODES]" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EPYMARL_ROOT="${PROJECT_ROOT}/third_party/epymarl"
PYTHON_BIN="${PROJECT_ROOT}/.epymarl_env/bin/python"
CHECKPOINT_DIR="$(realpath "$1")"
DATASET="${2:-${PROJECT_ROOT}/Dataset/dataframe/resultsns3_20.pkl}"
TEST_EPISODES="${3:-100}"
USE_CUDA="${USE_CUDA:-False}"
EVALUATION_TRACE_PATH="${EVALUATION_TRACE_PATH:-}"

if [[ ! -d "${CHECKPOINT_DIR}" ]]; then
  echo "Checkpoint directory not found: ${CHECKPOINT_DIR}" >&2
  exit 1
fi
if [[ ! -f "${DATASET}" ]]; then
  echo "Dataset not found: ${DATASET}" >&2
  exit 1
fi
DATASET="$(realpath "${DATASET}")"

cd "${EPYMARL_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON_BIN}" src/main.py \
  --config=qmix_ilcho_paper \
  --env-config=ilcho_paper \
  with \
  env_args.dataframe_path="${DATASET}" \
  env_args.seed="${SEED:-0}" \
  env_args.evaluation_trace_path="${EVALUATION_TRACE_PATH}" \
  env_args.evaluation_trace_label="${EVALUATION_TRACE_LABEL:-qmix_epymarl}" \
  checkpoint_path="${CHECKPOINT_DIR}" \
  load_step=0 \
  evaluate=True \
  batch_size=1 \
  buffer_size=1 \
  test_greedy=True \
  test_nepisode="${TEST_EPISODES}" \
  seed="${SEED:-0}" \
  use_cuda="${USE_CUDA}"
