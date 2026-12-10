#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/rllib_ppo_proposed_runs/run_${RUN_ID}}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-30}"
GPU_LOG="${RUN_ROOT}/gpu_usage.csv"
STATUS_FILE="${RUN_ROOT}/status.tsv"
CONSOLE_LOG="${RUN_ROOT}/console.log"

mkdir -p "${RUN_ROOT}"
printf '%s\n' "$$" > "${RUN_ROOT}/launcher.pid"
printf 'timestamp,elapsed_seconds,phase,dataset_ues,gpu_util_percent,memory_used_mib,memory_total_mib,power_watts,temperature_c\n' > "${GPU_LOG}"
started_at="$(date +%s)"

monitor_gpu() {
  while true; do
    phase="starting"
    dataset="-"
    if [[ -s "${STATUS_FILE}" ]]; then
      status_line="$(tail -n 1 "${STATUS_FILE}")"
      phase="$(printf '%s\n' "${status_line}" | cut -f2)"
      dataset="$(printf '%s\n' "${status_line}" | cut -f3)"
    fi
    gpu_values="$(nvidia-smi \
      --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null || printf '0,0,0,0,0')"
    printf '%s,%s,%s,%s,%s\n' "$(date --iso-8601=seconds)" \
      "$(( $(date +%s) - started_at ))" "${phase}" "${dataset}" \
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

echo "RLlib proposed run: ${RUN_ROOT}"
echo "GPU sampling interval: ${MONITOR_INTERVAL}s"
export RUN_ROOT

bash "${SCRIPT_DIR}/train_ppo_proposed_all_datasets.sh" 2>&1 | tee "${CONSOLE_LOG}"
