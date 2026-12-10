#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/comparison_80_runs/run_20261014_073941}"
DATASET_ROOT="${RUN_ROOT}/resultsns3_80"
CHECKPOINT="${RESUME_FROM:-${DATASET_ROOT}/rllib/paper/seed_0/checkpoints/iteration_00660}"
STATUS_FILE="${RUN_ROOT}/status.tsv"
SUMMARY_FILE="${RUN_ROOT}/summary.csv"
GPU_LOG="${RUN_ROOT}/gpu_usage.csv"
CONSOLE_LOG="${RUN_ROOT}/resume_console.log"
PAPER_LOG="${RUN_ROOT}/logs/resultsns3_80_ppo_paper.log"
PROPOSED_LOG="${RUN_ROOT}/logs/resultsns3_80_ppo_proposed.log"
STOP_STEPS="${STOP_ENV_STEPS:-2976000}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-60}"

if [[ ! -d "${CHECKPOINT}" ]]; then
  echo "Checkpoint not found: ${CHECKPOINT}" >&2
  exit 1
fi

mkdir -p "${RUN_ROOT}/logs"
started_at="$(date +%s)"
printf '%s\n' "$$" > "${RUN_ROOT}/resume_launcher.pid"

write_status() {
  local phase="$1" method="$2" stage_started="$3" output="$4"
  printf '%s\t%s\t80\t%s\t%s\t%s\t%s\n' \
    "$(date --iso-8601=seconds)" "${phase}" "${method}" \
    "$(( $(date +%s) - stage_started ))" \
    "$(( $(date +%s) - started_at ))" "${output}" >> "${STATUS_FILE}"
}

current_method="ppo_paper"
monitor_gpu() {
  while true; do
    local gpu_values
    gpu_values="$(nvidia-smi \
      --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null || printf '0,0,0,0,0')"
    printf '%s,%s,training_resumed,80,%s,%s\n' \
      "$(date --iso-8601=seconds)" "$(( $(date +%s) - started_at ))" \
      "${current_method}" "${gpu_values}" >> "${GPU_LOG}"
    sleep "${MONITOR_INTERVAL}"
  done
}

monitor_gpu &
monitor_pid="$!"
cleanup() {
  kill "${monitor_pid}" 2>/dev/null || true
  wait "${monitor_pid}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

paper_started="$(date +%s)"
write_status "training_resumed" "ppo_paper" "${paper_started}" "${DATASET_ROOT}/rllib/paper"
set +e
OUTPUT_ROOT="${DATASET_ROOT}/rllib" \
STOP_ENV_STEPS="${STOP_STEPS}" NUM_GPUS=1 SEED=0 \
TRAIN_BATCH_SIZE=4096 MINIBATCH_SIZE=256 NUM_EPOCHS=5 CHECKPOINT_EVERY=5 \
RESUME_FROM="${CHECKPOINT}" PYTHONUNBUFFERED=1 \
bash "${PROJECT_ROOT}/scripts/rllib/train_ppo_paper.sh" 80 \
  2>&1 | tee -a "${PAPER_LOG}"
paper_result="${PIPESTATUS[0]}"
set -e

if [[ "${paper_result}" -ne 0 ]]; then
  write_status "failed" "ppo_paper" "${paper_started}" "${DATASET_ROOT}/rllib/paper"
  printf '80,ppo_paper,failed,%s,%s,%s\n' \
    "$(( $(date +%s) - paper_started ))" "${DATASET_ROOT}/rllib/paper" "${PAPER_LOG}" >> "${SUMMARY_FILE}"
  exit "${paper_result}"
fi
write_status "completed_stage" "ppo_paper" "${paper_started}" "${DATASET_ROOT}/rllib/paper"
printf '80,ppo_paper,success,%s,%s,%s\n' \
  "$(( $(date +%s) - paper_started ))" "${DATASET_ROOT}/rllib/paper" "${PAPER_LOG}" >> "${SUMMARY_FILE}"

current_method="ppo_proposed"
proposed_started="$(date +%s)"
write_status "training" "ppo_proposed" "${proposed_started}" "${DATASET_ROOT}/rllib/proposed"
set +e
OUTPUT_ROOT="${DATASET_ROOT}/rllib" \
STOP_ENV_STEPS="${STOP_STEPS}" NUM_GPUS=1 SEED=0 \
TRAIN_BATCH_SIZE=4096 MINIBATCH_SIZE=256 NUM_EPOCHS=5 CHECKPOINT_EVERY=5 \
PYTHONUNBUFFERED=1 \
bash "${PROJECT_ROOT}/scripts/rllib/train_ppo_proposed.sh" 80 \
  2>&1 | tee -a "${PROPOSED_LOG}"
proposed_result="${PIPESTATUS[0]}"
set -e

if [[ "${proposed_result}" -ne 0 ]]; then
  write_status "failed" "ppo_proposed" "${proposed_started}" "${DATASET_ROOT}/rllib/proposed"
  printf '80,ppo_proposed,failed,%s,%s,%s\n' \
    "$(( $(date +%s) - proposed_started ))" "${DATASET_ROOT}/rllib/proposed" "${PROPOSED_LOG}" >> "${SUMMARY_FILE}"
  exit "${proposed_result}"
fi
write_status "completed_stage" "ppo_proposed" "${proposed_started}" "${DATASET_ROOT}/rllib/proposed"
printf '80,ppo_proposed,success,%s,%s,%s\n' \
  "$(( $(date +%s) - proposed_started ))" "${DATASET_ROOT}/rllib/proposed" "${PROPOSED_LOG}" >> "${SUMMARY_FILE}"
write_status "completed_all" "-" "${started_at}" "${RUN_ROOT}"

