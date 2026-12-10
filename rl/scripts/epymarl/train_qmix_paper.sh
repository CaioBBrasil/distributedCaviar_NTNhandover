#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EPYMARL_ROOT="${PROJECT_ROOT}/third_party/epymarl"
PYTHON_BIN="${PROJECT_ROOT}/.epymarl_env/bin/python"
DATASET="${1:-${PROJECT_ROOT}/Dataset/dataframe/resultsns3_20.pkl}"
T_MAX="${T_MAX:-2976000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-100000}"
USE_CUDA="${USE_CUDA:-False}"
N_CANDIDATES="${N_CANDIDATES:-17}"
LEARNER_MICRO_BATCH_SIZE="${LEARNER_MICRO_BATCH_SIZE:-1}"
LOCAL_RESULTS_PATH="${LOCAL_RESULTS_PATH:-results}"
SEED="${SEED:-0}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
LOAD_STEP="${LOAD_STEP:-0}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Run scripts/epymarl/setup_epymarl.sh first." >&2
  exit 1
fi
if [[ ! -f "${DATASET}" ]]; then
  echo "Dataset not found: ${DATASET}" >&2
  exit 1
fi
DATASET="$(realpath "${DATASET}")"
DATASET_NAME="$(basename "${DATASET}" .pkl)"
RUN_NAME="${RUN_NAME:-qmix_ilcho_paper_${DATASET_NAME}}"

resume_args=()
if [[ -n "${CHECKPOINT_PATH}" ]]; then
  if [[ ! -d "${CHECKPOINT_PATH}" ]]; then
    echo "Checkpoint root not found: ${CHECKPOINT_PATH}" >&2
    exit 1
  fi
  resume_args=(
    "checkpoint_path=${CHECKPOINT_PATH}"
    "load_step=${LOAD_STEP}"
  )
fi

cd "${EPYMARL_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "${PYTHON_BIN}" src/main.py \
  --config=qmix_ilcho_paper \
  --env-config=ilcho_paper \
  with \
  env_args.dataframe_path="${DATASET}" \
  env_args.n_candidates="${N_CANDIDATES}" \
  env_args.map_name="ilcho_paper_${DATASET_NAME}_${N_CANDIDATES}candidates" \
  t_max="${T_MAX}" \
  save_model=True \
  save_model_interval="${SAVE_INTERVAL}" \
  learner_micro_batch_size="${LEARNER_MICRO_BATCH_SIZE}" \
  local_results_path="${LOCAL_RESULTS_PATH}" \
  seed="${SEED}" \
  use_cuda="${USE_CUDA}" \
  name="${RUN_NAME}" \
  "${resume_args[@]}"
