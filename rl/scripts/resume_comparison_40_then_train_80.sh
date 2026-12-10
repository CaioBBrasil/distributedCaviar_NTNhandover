#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ORIGINAL_RUN="${ORIGINAL_RUN:-${PROJECT_ROOT}/results/comparison_40_80_runs/run_20261007_115727}"
CHECKPOINT="${RESUME_FROM:-${ORIGINAL_RUN}/resultsns3_40/rllib/proposed/seed_0/checkpoints/iteration_00455}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
RESUME_ROOT="${RESUME_ROOT:-${PROJECT_ROOT}/results/comparison_40_80_resumed/run_${RUN_ID}}"
STATUS_FILE="${RESUME_ROOT}/status.tsv"
SUMMARY_FILE="${RESUME_ROOT}/summary.csv"
RESUME_LOG="${RESUME_ROOT}/logs/resultsns3_40_ppo_proposed_resumed.log"

mkdir -p "${RESUME_ROOT}/logs"
printf '%s\n' "$$" > "${RESUME_ROOT}/launcher.pid"
printf 'timestamp\tphase\tdataset_ues\tmethod\tcheckpoint_or_output\n' > "${STATUS_FILE}"
printf 'dataset_ues,method,result,checkpoint_or_output,log\n' > "${SUMMARY_FILE}"

if [[ ! -d "${CHECKPOINT}" ]]; then
  echo "Checkpoint not found: ${CHECKPOINT}" >&2
  exit 1
fi

printf '%s\ttraining_resumed\t40\tppo_proposed\t%s\n' \
  "$(date --iso-8601=seconds)" "${CHECKPOINT}" >> "${STATUS_FILE}"

set +e
OUTPUT_ROOT="${ORIGINAL_RUN}/resultsns3_40/rllib" \
STOP_ENV_STEPS="${STOP_ENV_STEPS:-2976000}" NUM_GPUS="${NUM_GPUS:-1}" SEED="${SEED:-0}" \
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4096}" MINIBATCH_SIZE="${MINIBATCH_SIZE:-256}" \
NUM_EPOCHS="${NUM_EPOCHS:-5}" CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}" \
RESUME_FROM="${CHECKPOINT}" PYTHONUNBUFFERED=1 \
bash "${PROJECT_ROOT}/scripts/rllib/train_ppo_proposed.sh" 40 \
  2>&1 | tee -a "${RESUME_LOG}"
resume_result="${PIPESTATUS[0]}"
set -e

if [[ "${resume_result}" -ne 0 ]]; then
  printf '%s\tfailed\t40\tppo_proposed\t%s\n' \
    "$(date --iso-8601=seconds)" "${CHECKPOINT}" >> "${STATUS_FILE}"
  printf '40,ppo_proposed,failed,%s,%s\n' "${CHECKPOINT}" "${RESUME_LOG}" >> "${SUMMARY_FILE}"
  exit "${resume_result}"
fi

final_40="${ORIGINAL_RUN}/resultsns3_40/rllib/proposed/seed_0/checkpoints/final"
printf '%s\tcompleted_stage\t40\tppo_proposed\t%s\n' \
  "$(date --iso-8601=seconds)" "${final_40}" >> "${STATUS_FILE}"
printf '40,ppo_proposed,success,%s,%s\n' "${final_40}" "${RESUME_LOG}" >> "${SUMMARY_FILE}"

printf '%s\tstarting_dataset\t80\tall\t%s\n' \
  "$(date --iso-8601=seconds)" "${RESUME_ROOT}/results_80" >> "${STATUS_FILE}"

DATASET_LIST="80" RUN_LABEL="80" RUN_ROOT="${RESUME_ROOT}/results_80" \
  bash "${PROJECT_ROOT}/scripts/train_comparison_40_60_monitored.sh"

printf '%s\tcompleted_all\t-\t-\t%s\n' \
  "$(date --iso-8601=seconds)" "${RESUME_ROOT}" >> "${STATUS_FILE}"
