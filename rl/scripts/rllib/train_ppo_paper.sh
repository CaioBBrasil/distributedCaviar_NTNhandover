#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PROJECT_ROOT}/.rl_env/bin/python"
UE_COUNT="${1:-60}"
DATAFRAME="${PROJECT_ROOT}/Dataset/dataframe/resultsns3_${UE_COUNT}.pkl"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/results/rllib_ppo_paper/resultsns3_${UE_COUNT}}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python environment not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -f "${DATAFRAME}" ]]; then
  echo "Dataset not found: ${DATAFRAME}" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

resume_args=()
if [[ -n "${RESUME_FROM:-}" ]]; then
  resume_args=(--resume-from "${RESUME_FROM}")
fi

exec "${PYTHON_BIN}" -m scripts.rllib.train_ppo_multiagent \
  --case paper \
  --dataframe "${DATAFRAME}" \
  --output "${OUTPUT_ROOT}" \
  --seed "${SEED:-0}" \
  --stop-env-steps "${STOP_ENV_STEPS:-2976000}" \
  --num-env-runners "${NUM_ENV_RUNNERS:-0}" \
  --num-gpus "${NUM_GPUS:-1}" \
  --train-batch-size "${TRAIN_BATCH_SIZE:-4096}" \
  --minibatch-size "${MINIBATCH_SIZE:-256}" \
  --num-epochs "${NUM_EPOCHS:-5}" \
  --lr "${LR:-0.0001}" \
  --gamma "${GAMMA:-0.99}" \
  --entropy-coeff "${ENTROPY_COEFF:-0.0}" \
  --checkpoint-every "${CHECKPOINT_EVERY:-5}" \
  --n-candidates "${N_CANDIDATES:-17}" \
  --max-channels-per-sat "${MAX_CHANNELS_PER_SAT:-8}" \
  --candidate-order "${CANDIDATE_ORDER:-gnb_name}" \
  --distance-offset-m "${DISTANCE_OFFSET_M:-50000}" \
  --min-elevation-deg "${MIN_ELEVATION_DEG:-30}" \
  "${resume_args[@]}"
