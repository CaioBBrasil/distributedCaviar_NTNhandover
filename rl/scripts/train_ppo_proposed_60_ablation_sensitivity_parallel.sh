#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-run_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/ppo_proposed_60_ablation_sensitivity/${RUN_ID}}"
LOG_DIR="${RUN_ROOT}/logs"
STATUS_FILE="${RUN_ROOT}/status.tsv"
SUMMARY_FILE="${RUN_ROOT}/summary.tsv"
CONFIG_FILE="${RUN_ROOT}/experiment_config.txt"
RESOURCE_LOG="${RUN_ROOT}/resources.csv"
# Ray creates deeply nested Unix-domain sockets whose complete path must stay
# below 108 bytes. Keep both the root and per-run directory names deliberately
# short; human-readable variant names remain in RUN_ROOT and the log files.
RAY_ROOT="$(mktemp -d /tmp/r60.XXXXXX)"

STOP_ENV_STEPS="${STOP_ENV_STEPS:-2976000}"
SEED="${SEED:-0}"
NUM_GPUS_PER_RUN="${NUM_GPUS_PER_RUN:-0.11}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-30}"

VARIANTS=(
  no_load_mask
  no_rescue_bonus
  no_gain_margin
  no_preparation_persistence
  beta_0_60
  beta_0_80
  min_gain_0_10
  min_gain_0_30
)

mkdir -p "${LOG_DIR}"
if [[ ! -f "${STATUS_FILE}" ]]; then
  printf 'timestamp\tvariant\tstatus\tpid\toutput\tlog\n' > "${STATUS_FILE}"
fi
if [[ ! -f "${SUMMARY_FILE}" ]]; then
  printf 'variant\tresult\texit_code\telapsed_seconds\toutput\tlog\n' > "${SUMMARY_FILE}"
fi

cat > "${CONFIG_FILE}" <<EOF
dataset_ues=60
seed=${SEED}
stop_env_steps=${STOP_ENV_STEPS}
parallel_runs=${#VARIANTS[@]}
num_gpus_per_run=${NUM_GPUS_PER_RUN}
checkpoint_every=${CHECKPOINT_EVERY}
train_batch_size=${TRAIN_BATCH_SIZE:-4096}
minibatch_size=${MINIBATCH_SIZE:-256}
num_epochs=${NUM_EPOCHS:-5}
ray_tmp_root=${RAY_ROOT}
baseline_beta=0.70
baseline_min_ho_gain=0.20
baseline_rescue_bonus=0.70
EOF

write_status() {
  local variant="$1"
  local status="$2"
  local pid="${3:--}"
  local output="${4:--}"
  local log="${5:--}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date --iso-8601=seconds)" "${variant}" "${status}" "${pid}" \
    "${output}" "${log}" >> "${STATUS_FILE}"
}

latest_checkpoint() {
  local checkpoint_root="$1"
  local checkpoint
  checkpoint="$(find "${checkpoint_root}" -mindepth 1 -maxdepth 1 -type d \
    -name 'iteration_*' -printf '%f\n' 2>/dev/null | sort | tail -n 1)"
  if [[ -n "${checkpoint}" ]]; then
    printf '%s/%s\n' "${checkpoint_root}" "${checkpoint}"
  fi
}

run_variant() {
  local variant="$1"
  local output="${RUN_ROOT}/${variant}"
  local log="${LOG_DIR}/${variant}.log"
  local checkpoint_root="${output}/proposed/seed_${SEED}/checkpoints"
  local final_checkpoint="${checkpoint_root}/final"
  local resume_from=""
  local ray_slot=""
  local started_at
  local exit_code

  if [[ -d "${final_checkpoint}" ]]; then
    write_status "${variant}" "skipped_complete" "-" "${output}" "${log}"
    printf '%s\tskipped_complete\t0\t0\t%s\t%s\n' \
      "${variant}" "${output}" "${log}" >> "${SUMMARY_FILE}"
    return 0
  fi

  if [[ -d "${checkpoint_root}" ]]; then
    resume_from="$(latest_checkpoint "${checkpoint_root}")"
  fi

  local -a variant_env=(
    "LOAD_BALANCE_MASK=true"
    "PERSISTENT_PREPARATION=true"
    "LOAD_BALANCE_THRESHOLD=0.70"
    "MIN_HO_GAIN=0.20"
    "RESCUE_BONUS=0.70"
  )

  case "${variant}" in
    no_load_mask) ray_slot='r0'; variant_env+=("LOAD_BALANCE_MASK=false") ;;
    no_rescue_bonus) ray_slot='r1'; variant_env+=("RESCUE_BONUS=0.0") ;;
    no_gain_margin) ray_slot='r2'; variant_env+=("MIN_HO_GAIN=0.0") ;;
    no_preparation_persistence) ray_slot='r3'; variant_env+=("PERSISTENT_PREPARATION=false") ;;
    beta_0_60) ray_slot='r4'; variant_env+=("LOAD_BALANCE_THRESHOLD=0.60") ;;
    beta_0_80) ray_slot='r5'; variant_env+=("LOAD_BALANCE_THRESHOLD=0.80") ;;
    min_gain_0_10) ray_slot='r6'; variant_env+=("MIN_HO_GAIN=0.10") ;;
    min_gain_0_30) ray_slot='r7'; variant_env+=("MIN_HO_GAIN=0.30") ;;
    *)
      echo "Unknown variant: ${variant}" >&2
      return 2
      ;;
  esac

  mkdir -p "${output}" "${RAY_ROOT}/${ray_slot}"
  started_at="$(date +%s)"
  write_status "${variant}" "starting" "${BASHPID}" "${output}" "${log}"

  env \
    "${variant_env[@]}" \
    RAY_TMPDIR="${RAY_ROOT}/${ray_slot}" \
    OUTPUT_ROOT="${output}" \
    RESUME_FROM="${resume_from}" \
    SEED="${SEED}" \
    STOP_ENV_STEPS="${STOP_ENV_STEPS}" \
    NUM_GPUS="${NUM_GPUS_PER_RUN}" \
    NUM_ENV_RUNNERS="${NUM_ENV_RUNNERS:-0}" \
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4096}" \
    MINIBATCH_SIZE="${MINIBATCH_SIZE:-256}" \
    NUM_EPOCHS="${NUM_EPOCHS:-5}" \
    CHECKPOINT_EVERY="${CHECKPOINT_EVERY}" \
    PYTHONUNBUFFERED=1 \
    bash "${SCRIPT_DIR}/rllib/train_ppo_proposed.sh" 60 \
    > "${log}" 2>&1
  exit_code=$?

  local elapsed="$(( $(date +%s) - started_at ))"
  if [[ "${exit_code}" -eq 0 ]]; then
    write_status "${variant}" "completed" "${BASHPID}" "${output}" "${log}"
    printf '%s\tsuccess\t0\t%s\t%s\t%s\n' \
      "${variant}" "${elapsed}" "${output}" "${log}" >> "${SUMMARY_FILE}"
  else
    write_status "${variant}" "failed" "${BASHPID}" "${output}" "${log}"
    printf '%s\tfailed\t%s\t%s\t%s\t%s\n' \
      "${variant}" "${exit_code}" "${elapsed}" "${output}" "${log}" >> "${SUMMARY_FILE}"
  fi
  return "${exit_code}"
}

monitor_resources() {
  printf 'timestamp,gpu_util_percent,gpu_memory_used_mib,gpu_memory_free_mib,ram_available_mib,load_1m\n' \
    > "${RESOURCE_LOG}"
  while :; do
    local gpu_values="NA,NA,NA"
    local ram_available="NA"
    local load_1m="NA"
    if command -v nvidia-smi >/dev/null 2>&1; then
      gpu_values="$(nvidia-smi \
        --query-gpu=utilization.gpu,memory.used,memory.free \
        --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')"
    fi
    if [[ -r /proc/meminfo ]]; then
      ram_available="$(awk '/^MemAvailable:/ {printf "%.0f", $2 / 1024}' /proc/meminfo)"
    fi
    if [[ -r /proc/loadavg ]]; then
      read -r load_1m _ < /proc/loadavg
    fi
    printf '%s,%s,%s,%s\n' "$(date --iso-8601=seconds)" \
      "${gpu_values}" "${ram_available}" "${load_1m}" >> "${RESOURCE_LOG}"
    sleep "${MONITOR_INTERVAL}"
  done
}

child_pids=()
monitor_pid=""

stop_children() {
  local pid
  for pid in "${child_pids[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  if [[ -n "${monitor_pid}" ]] && kill -0 "${monitor_pid}" 2>/dev/null; then
    kill "${monitor_pid}" 2>/dev/null || true
  fi
}
trap stop_children INT TERM

monitor_resources &
monitor_pid=$!

echo "Starting ${#VARIANTS[@]} PPO runs in parallel"
echo "Run root: ${RUN_ROOT}"
echo "Ray temporary root: ${RAY_ROOT}"

for variant in "${VARIANTS[@]}"; do
  run_variant "${variant}" &
  child_pids+=("$!")
done

overall_rc=0
for child_pid in "${child_pids[@]}"; do
  wait "${child_pid}" || overall_rc=1
done

if kill -0 "${monitor_pid}" 2>/dev/null; then
  kill "${monitor_pid}" 2>/dev/null || true
  wait "${monitor_pid}" 2>/dev/null || true
fi

if [[ "${overall_rc}" -eq 0 ]]; then
  write_status "all" "completed" "-" "${RUN_ROOT}" "${SUMMARY_FILE}"
  echo "All experiments completed: ${RUN_ROOT}"
else
  write_status "all" "completed_with_failures" "-" "${RUN_ROOT}" "${SUMMARY_FILE}"
  echo "One or more experiments failed; see ${SUMMARY_FILE}" >&2
fi

exit "${overall_rc}"
