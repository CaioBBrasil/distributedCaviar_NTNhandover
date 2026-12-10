#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/paper_v1_20_100_runs/run_20260914_083256}"
DATASET=100
STOP_STEPS="${STOP_ENV_STEPS:-2976000}"
SEED_VALUE="${SEED:-0}"
GPU_COUNT="${NUM_GPUS:-1}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-60}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:?Set CHECKPOINT_ROOT to the QMIX model directory containing numeric checkpoints}"
LOAD_STEP_VALUE="${LOAD_STEP:-501234}"
STATUS_FILE="${RUN_ROOT}/status.tsv"
SUMMARY_FILE="${RUN_ROOT}/summary.csv"
GPU_LOG="${RUN_ROOT}/gpu_usage.csv"
RESUME_LOG="${RUN_ROOT}/resume_console.log"
DATASET_ROOT="${RUN_ROOT}/resultsns3_100"
DATAFRAME="${PROJECT_ROOT}/Dataset/dataframe/resultsns3_100.pkl"

mkdir -p "${RUN_ROOT}/logs" "${DATASET_ROOT}"
printf '%s\n' "$$" > "${RUN_ROOT}/resume_launcher.pid"
resume_started_at="$(date +%s)"
previous_elapsed="$(tail -n 1 "${STATUS_FILE}" | cut -f6)"
if [[ ! "${previous_elapsed}" =~ ^[0-9]+$ ]]; then
  previous_elapsed=0
fi

write_status() {
  local phase="$1" method="$2" stage_elapsed="$3" output="$4"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date --iso-8601=seconds)" "${phase}" "${DATASET}" "${method}" \
    "${stage_elapsed}" "$(( previous_elapsed + $(date +%s) - resume_started_at ))" \
    "${output}" >> "${STATUS_FILE}"
}

cuda_probe() {
  local python_bin="$1" label="$2"
  "${python_bin}" -c 'import torch; assert torch.ones(1, device="cuda").item() == 1' \
    > /dev/null 2>&1 || {
      write_status "failed_cuda_preflight" "${label}" "0" "${RUN_ROOT}"
      echo "CUDA preflight failed for ${label}" >&2
      exit 2
    }
}

cuda_probe "${PROJECT_ROOT}/.epymarl_env/bin/python" "epymarl"
cuda_probe "${PROJECT_ROOT}/.rl_env/bin/python" "rllib"

monitor_gpu() {
  while true; do
    local phase="resuming" dataset="100" method="-"
    if [[ -s "${STATUS_FILE}" ]]; then
      IFS=$'\t' read -r _ phase dataset method _ < <(tail -n 1 "${STATUS_FILE}")
    fi
    gpu_values="$(nvidia-smi \
      --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null || printf '0,0,0,0,0')"
    printf '%s,%s,%s,%s,%s,%s\n' \
      "$(date --iso-8601=seconds)" "$(( previous_elapsed + $(date +%s) - resume_started_at ))" \
      "${phase}" "${dataset}" "${method}" "${gpu_values}" >> "${GPU_LOG}"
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

run_stage() {
  local method="$1" output="$2" log="$3"
  shift 3
  local stage_started result elapsed outcome
  stage_started="$(date +%s)"
  write_status "training_resumed" "${method}" "0" "${output}"
  echo "[$(date --iso-8601=seconds)] Starting/resuming ${method}, 100 UEs"
  set +e
  "$@" 2>&1 | tee "${log}"
  result="${PIPESTATUS[0]}"
  set -e
  elapsed="$(( $(date +%s) - stage_started ))"
  if [[ "${result}" -eq 0 ]]; then
    outcome="success"
    write_status "completed_stage" "${method}" "${elapsed}" "${output}"
  else
    outcome="failed"
    write_status "failed" "${method}" "${elapsed}" "${output}"
  fi
  printf '%s,%s,%s,%s,%s,%s\n' \
    "${DATASET}" "${method}" "${outcome}" "${elapsed}" "${output}" "${log}" >> "${SUMMARY_FILE}"
  if [[ "${result}" -ne 0 ]]; then
    exit "${result}"
  fi
}

cd "${PROJECT_ROOT}"
export PYTHONUNBUFFERED=1

run_stage "qmix_paper" "${DATASET_ROOT}/qmix_paper" \
  "${RUN_ROOT}/logs/resultsns3_100_qmix_paper_resume.log" \
  env T_MAX="${STOP_STEPS}" USE_CUDA=True SEED="${SEED_VALUE}" N_CANDIDATES=17 \
    LEARNER_MICRO_BATCH_SIZE=16 SAVE_INTERVAL="${QMIX_SAVE_INTERVAL:-100000}" \
    LOCAL_RESULTS_PATH="${DATASET_ROOT}/qmix_paper" \
    RUN_NAME="qmix_ilcho_paper_resultsns3_100_resumed" \
    CHECKPOINT_PATH="${CHECKPOINT_ROOT}" LOAD_STEP="${LOAD_STEP_VALUE}" \
    bash "${PROJECT_ROOT}/scripts/epymarl/train_qmix_paper.sh" "${DATAFRAME}"

run_stage "ppo_paper" "${DATASET_ROOT}/rllib/paper" \
  "${RUN_ROOT}/logs/resultsns3_100_ppo_paper.log" \
  env OUTPUT_ROOT="${DATASET_ROOT}/rllib" STOP_ENV_STEPS="${STOP_STEPS}" \
    NUM_GPUS="${GPU_COUNT}" SEED="${SEED_VALUE}" TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4096}" \
    MINIBATCH_SIZE="${MINIBATCH_SIZE:-256}" NUM_EPOCHS="${NUM_EPOCHS:-5}" \
    CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}" \
    bash "${PROJECT_ROOT}/scripts/rllib/train_ppo_paper.sh" "${DATASET}"

run_stage "ppo_proposed" "${DATASET_ROOT}/rllib/proposed" \
  "${RUN_ROOT}/logs/resultsns3_100_ppo_proposed.log" \
  env OUTPUT_ROOT="${DATASET_ROOT}/rllib" STOP_ENV_STEPS="${STOP_STEPS}" \
    NUM_GPUS="${GPU_COUNT}" SEED="${SEED_VALUE}" TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4096}" \
    MINIBATCH_SIZE="${MINIBATCH_SIZE:-256}" NUM_EPOCHS="${NUM_EPOCHS:-5}" \
    CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}" \
    bash "${PROJECT_ROOT}/scripts/rllib/train_ppo_proposed.sh" "${DATASET}"

write_status "completed_all" "-" "0" "${RUN_ROOT}"
echo "Recovered paper-v1 queue completed: ${RUN_ROOT}"
