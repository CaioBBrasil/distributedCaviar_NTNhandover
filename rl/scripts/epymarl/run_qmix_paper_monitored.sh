#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-60}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
MONITOR_DIR="${PROJECT_ROOT}/training_logs/epymarl_paper_${RUN_ID}"
STATUS_FILE="${MONITOR_DIR}/status.tsv"
GPU_LOG="${MONITOR_DIR}/gpu_usage.csv"
TRAIN_LOG="${MONITOR_DIR}/training.log"
PID_FILE="${MONITOR_DIR}/launcher.pid"

mkdir -p "${MONITOR_DIR}"
printf '%s\n' "$$" > "${PID_FILE}"
printf 'timestamp,elapsed_seconds,status,dataset,dataset_elapsed_seconds,gpu_name,gpu_util_percent,memory_used_mib,memory_total_mib,power_watts,temperature_c\n' > "${GPU_LOG}"

started_at="$(date +%s)"

monitor_gpu() {
  while true; do
    now="$(date +%s)"
    elapsed="$((now - started_at))"
    phase="starting"
    dataset="-"
    dataset_elapsed="0"
    if [[ -s "${STATUS_FILE}" ]]; then
      IFS=$'\t' read -r _ phase dataset dataset_elapsed _ < "${STATUS_FILE}"
    fi

    gpu_values="$(nvidia-smi \
      --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null || printf 'unavailable,0,0,0,0,0')"
    printf '%s,%s,%s,%s,%s,%s\n' \
      "$(date --iso-8601=seconds)" "${elapsed}" "${phase}" \
      "${dataset}" "${dataset_elapsed}" "${gpu_values}" >> "${GPU_LOG}"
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

echo "Monitor directory: ${MONITOR_DIR}"
echo "GPU sampling interval: ${MONITOR_INTERVAL}s"
export TRAINING_STATUS_FILE="${STATUS_FILE}"

bash "${SCRIPT_DIR}/train_qmix_paper_all_datasets.sh" 2>&1 | tee "${TRAIN_LOG}"
