#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/comparison_60_runs/run_${RUN_ID}}"
DATASET="${PROJECT_ROOT}/Dataset/dataframe/resultsns3_60.pkl"
STATUS_FILE="${RUN_ROOT}/status.tsv"
GPU_LOG="${RUN_ROOT}/gpu_usage.csv"
CONFIG_FILE="${RUN_ROOT}/run_config.txt"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-30}"
T_MAX="${T_MAX:-2976000}"
N_CANDIDATES="${N_CANDIDATES:-17}"

mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/epymarl" "${RUN_ROOT}/rllib"
printf '%s\n' "$$" > "${RUN_ROOT}/launcher.pid"
printf 'timestamp\tphase\tagent\telapsed_seconds\toutput\n' > "${STATUS_FILE}"
printf 'timestamp,elapsed_seconds,phase,agent,gpu_util_percent,memory_used_mib,memory_total_mib,power_watts,temperature_c\n' > "${GPU_LOG}"
printf '%s\n' \
  "dataset=${DATASET}" \
  "t_max=${T_MAX}" \
  "n_candidates=${N_CANDIDATES}" \
  "seed=${SEED:-0}" \
  "max_channels_per_sat=8" \
  "distance_offset_m=50000" \
  "paper_algorithm=QMIX" \
  "paper_framework=EPyMARL" \
  "paper_cuda=True" \
  "paper_batch_size=32" \
  "paper_micro_batch_size=16" \
  "proposed_algorithm=PPO" \
  "proposed_framework=RLlib" \
  "proposed_num_gpus=1" \
  "proposed_train_batch_size=4096" \
  "proposed_minibatch_size=256" > "${CONFIG_FILE}"

started_at="$(date +%s)"
phase="starting"
agent="-"

write_status() {
  phase="$1"
  agent="$2"
  local output="$3"
  printf '%s\t%s\t%s\t%s\t%s\n' \
    "$(date --iso-8601=seconds)" "${phase}" "${agent}" \
    "$(( $(date +%s) - started_at ))" "${output}" >> "${STATUS_FILE}"
}

monitor_gpu() {
  while true; do
    local gpu_values current_phase current_agent
    current_phase="${phase}"
    current_agent="${agent}"
    if [[ -s "${STATUS_FILE}" ]]; then
      current_phase="$(tail -n 1 "${STATUS_FILE}" | cut -f2)"
      current_agent="$(tail -n 1 "${STATUS_FILE}" | cut -f3)"
    fi
    gpu_values="$(nvidia-smi \
      --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null || printf '0,0,0,0,0')"
    printf '%s,%s,%s,%s,%s\n' \
      "$(date --iso-8601=seconds)" "$(( $(date +%s) - started_at ))" \
      "${current_phase}" "${current_agent}" "${gpu_values}" >> "${GPU_LOG}"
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

if [[ ! -f "${DATASET}" ]]; then
  write_status "failed" "setup" "${DATASET}"
  echo "Dataset not found: ${DATASET}" >&2
  exit 1
fi

write_status "training" "qmix_paper" "${RUN_ROOT}/epymarl"
set +e
USE_CUDA=True \
SEED="${SEED:-0}" \
N_CANDIDATES="${N_CANDIDATES}" \
T_MAX="${T_MAX}" \
SAVE_INTERVAL="${EPYMARL_SAVE_INTERVAL:-100000}" \
LEARNER_MICRO_BATCH_SIZE="${EPYMARL_MICRO_BATCH_SIZE:-16}" \
LOCAL_RESULTS_PATH="${RUN_ROOT}/epymarl" \
RUN_NAME="qmix_ilcho_paper_resultsns3_60" \
PYTHONUNBUFFERED=1 \
bash "${PROJECT_ROOT}/scripts/epymarl/train_qmix_paper.sh" "${DATASET}" \
  2>&1 | tee "${RUN_ROOT}/logs/qmix_paper.log"
qmix_result="${PIPESTATUS[0]}"
set -e
if [[ "${qmix_result}" -ne 0 ]]; then
  write_status "failed" "qmix_paper" "${RUN_ROOT}/epymarl"
  exit "${qmix_result}"
fi
write_status "completed" "qmix_paper" "${RUN_ROOT}/epymarl"

write_status "training" "ppo_proposed" "${RUN_ROOT}/rllib"
set +e
OUTPUT_ROOT="${RUN_ROOT}/rllib" \
N_CANDIDATES="${N_CANDIDATES}" \
STOP_ENV_STEPS="${T_MAX}" \
NUM_GPUS=1 \
SEED="${SEED:-0}" \
PYTHONUNBUFFERED=1 \
bash "${PROJECT_ROOT}/scripts/rllib/train_ppo_proposed.sh" 60 \
  2>&1 | tee "${RUN_ROOT}/logs/ppo_proposed.log"
ppo_result="${PIPESTATUS[0]}"
set -e
if [[ "${ppo_result}" -ne 0 ]]; then
  write_status "failed" "ppo_proposed" "${RUN_ROOT}/rllib"
  exit "${ppo_result}"
fi
write_status "completed" "ppo_proposed" "${RUN_ROOT}/rllib"
write_status "completed_all" "-" "${RUN_ROOT}"
