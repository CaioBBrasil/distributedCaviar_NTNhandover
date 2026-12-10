#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/comparison_60_runs/run_20260908_111704}"
CHECKPOINT="${RESUME_FROM:-${RUN_ROOT}/rllib/proposed/seed_0/checkpoints/iteration_00325}"
STATUS_FILE="${RUN_ROOT}/status.tsv"
GPU_LOG="${RUN_ROOT}/gpu_usage.csv"
PPO_LOG="${RUN_ROOT}/logs/ppo_proposed.log"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-30}"

if [[ ! -d "${CHECKPOINT}" ]]; then
  echo "Checkpoint not found: ${CHECKPOINT}" >&2
  exit 1
fi

started_at="$(date +%s)"
printf '%s\tresuming\tppo_proposed\t0\t%s\n' \
  "$(date --iso-8601=seconds)" "${CHECKPOINT}" >> "${STATUS_FILE}"

monitor_gpu() {
  while true; do
    local gpu_values
    gpu_values="$(nvidia-smi \
      --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null || printf '0,0,0,0,0')"
    printf '%s,%s,resuming,ppo_proposed,%s\n' \
      "$(date --iso-8601=seconds)" "$(( $(date +%s) - started_at ))" \
      "${gpu_values}" >> "${GPU_LOG}"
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

set +e
OUTPUT_ROOT="${RUN_ROOT}/rllib" \
N_CANDIDATES=17 \
STOP_ENV_STEPS=2976000 \
NUM_GPUS=1 \
SEED=0 \
RESUME_FROM="${CHECKPOINT}" \
PYTHONUNBUFFERED=1 \
bash "${PROJECT_ROOT}/scripts/rllib/train_ppo_proposed.sh" 60 \
  2>&1 | tee -a "${PPO_LOG}"
ppo_result="${PIPESTATUS[0]}"
set -e

if [[ "${ppo_result}" -eq 0 ]]; then
  phase="completed"
else
  phase="failed"
fi
printf '%s\t%s\tppo_proposed\t%s\t%s\n' \
  "$(date --iso-8601=seconds)" "${phase}" \
  "$(( $(date +%s) - started_at ))" "${RUN_ROOT}/rllib" >> "${STATUS_FILE}"
exit "${ppo_result}"
