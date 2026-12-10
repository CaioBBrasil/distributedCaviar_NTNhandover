#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
DATASET_LIST="${DATASET_LIST:-40 60}"
RUN_LABEL="${RUN_LABEL:-$(tr ' ' '_' <<< "${DATASET_LIST}")}"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/comparison_${RUN_LABEL}_runs/run_${RUN_ID}}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-60}"
STOP_STEPS="${STOP_ENV_STEPS:-2976000}"
SEED_VALUE="${SEED:-0}"
GPU_COUNT="${NUM_GPUS:-1}"
read -r -a DATASETS <<< "${DATASET_LIST}"
METHODS=(qmix_paper ppo_paper ppo_proposed)

STATUS_FILE="${RUN_ROOT}/status.tsv"
SUMMARY_FILE="${RUN_ROOT}/summary.csv"
GPU_LOG="${RUN_ROOT}/gpu_usage.csv"
CONFIG_FILE="${RUN_ROOT}/run_config.txt"

mkdir -p "${RUN_ROOT}/logs"
printf '%s\n' "$$" > "${RUN_ROOT}/launcher.pid"
printf 'timestamp\tphase\tdataset_ues\tmethod\tstage_elapsed_seconds\ttotal_elapsed_seconds\toutput\n' > "${STATUS_FILE}"
printf 'dataset_ues,method,result,elapsed_seconds,output,log\n' > "${SUMMARY_FILE}"
printf 'timestamp,elapsed_seconds,phase,dataset_ues,method,gpu_util_percent,memory_used_mib,memory_total_mib,power_watts,temperature_c\n' > "${GPU_LOG}"
printf '%s\n' \
  "purpose=paper_comparison_${RUN_LABEL}" \
  "datasets=$(IFS=,; echo "${DATASETS[*]}")" \
  "methods=qmix_paper,ppo_paper,ppo_proposed" \
  "stop_env_steps=${STOP_STEPS}" \
  "seed=${SEED_VALUE}" \
  "num_gpus=${GPU_COUNT}" \
  "n_candidates=${N_CANDIDATES:-17}" \
  "max_channels_per_sat=${MAX_CHANNELS_PER_SAT:-8}" \
  "distance_offset_m=${DISTANCE_OFFSET_M:-50000}" \
  "load_balance_threshold=${LOAD_BALANCE_THRESHOLD:-0.70}" \
  "ppo_train_batch_size=${TRAIN_BATCH_SIZE:-4096}" \
  "ppo_minibatch_size=${MINIBATCH_SIZE:-256}" \
  "ppo_num_epochs=${NUM_EPOCHS:-5}" \
  "qmix_microbatch_40=${QMIX_MICROBATCH_40:-16}" \
  "qmix_microbatch_60=${QMIX_MICROBATCH_60:-16}" \
  "qmix_microbatch_80=${QMIX_MICROBATCH_80:-16}" > "${CONFIG_FILE}"

started_at="$(date +%s)"

cuda_probe() {
  local python_bin="$1" environment_name="$2"
  if ! "${python_bin}" -c \
    'import torch; x=torch.ones(1, device="cuda"); assert x.item() == 1' \
    > /dev/null 2>&1; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$(date --iso-8601=seconds)" "failed_cuda_preflight" "-" \
      "${environment_name}" "0" "$(( $(date +%s) - started_at ))" "${RUN_ROOT}" >> "${STATUS_FILE}"
    echo "CUDA preflight failed for ${environment_name}: ${python_bin}" >&2
    return 1
  fi
}

cuda_probe "${PROJECT_ROOT}/.epymarl_env/bin/python" "epymarl" || exit 2
cuda_probe "${PROJECT_ROOT}/.rl_env/bin/python" "rllib" || exit 2

write_status() {
  local phase="$1" dataset="$2" method="$3" stage_elapsed="$4" output="$5"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date --iso-8601=seconds)" "${phase}" "${dataset}" "${method}" \
    "${stage_elapsed}" "$(( $(date +%s) - started_at ))" "${output}" >> "${STATUS_FILE}"
}

monitor_gpu() {
  while true; do
    local phase="starting" dataset="-" method="-" gpu_values
    if [[ "$(wc -l < "${STATUS_FILE}")" -gt 1 ]]; then
      IFS=$'\t' read -r _ phase dataset method _ < <(tail -n 1 "${STATUS_FILE}")
    fi
    gpu_values="$(nvidia-smi \
      --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null || printf '0,0,0,0,0')"
    printf '%s,%s,%s,%s,%s,%s\n' \
      "$(date --iso-8601=seconds)" "$(( $(date +%s) - started_at ))" \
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
  local dataset="$1" method="$2" output="$3" log="$4"
  shift 4
  local stage_started result elapsed outcome phase
  stage_started="$(date +%s)"
  write_status "training" "${dataset}" "${method}" "0" "${output}"
  echo "[$(date --iso-8601=seconds)] Starting ${method}, ${dataset} UEs"

  set +e
  "$@" 2>&1 | tee "${log}"
  result="${PIPESTATUS[0]}"
  set -e

  elapsed="$(( $(date +%s) - stage_started ))"
  if [[ "${result}" -eq 0 ]]; then
    outcome="success"
    phase="completed_stage"
  else
    outcome="failed"
    phase="failed"
  fi
  write_status "${phase}" "${dataset}" "${method}" "${elapsed}" "${output}"
  printf '%s,%s,%s,%s,%s,%s\n' \
    "${dataset}" "${method}" "${outcome}" "${elapsed}" "${output}" "${log}" >> "${SUMMARY_FILE}"
  if [[ "${result}" -ne 0 ]]; then
    echo "Training failed: ${method}, ${dataset} UEs. See ${log}" >&2
    exit "${result}"
  fi
}

cd "${PROJECT_ROOT}"
export PYTHONUNBUFFERED=1

for dataset in "${DATASETS[@]}"; do
  dataframe="${PROJECT_ROOT}/Dataset/dataframe/resultsns3_${dataset}.pkl"
  if [[ ! -f "${dataframe}" ]]; then
    echo "Dataset not found: ${dataframe}" >&2
    exit 1
  fi
  dataset_root="${RUN_ROOT}/resultsns3_${dataset}"
  mkdir -p "${dataset_root}"

  case "${dataset}" in
    40) microbatch="${QMIX_MICROBATCH_40:-16}" ;;
    60) microbatch="${QMIX_MICROBATCH_60:-16}" ;;
    80) microbatch="${QMIX_MICROBATCH_80:-16}" ;;
    *) microbatch="${QMIX_MICROBATCH_DEFAULT:-16}" ;;
  esac

  run_stage "${dataset}" "qmix_paper" "${dataset_root}/qmix_paper" \
    "${RUN_ROOT}/logs/resultsns3_${dataset}_qmix_paper.log" \
    env T_MAX="${STOP_STEPS}" USE_CUDA=True SEED="${SEED_VALUE}" \
      N_CANDIDATES="${N_CANDIDATES:-17}" LEARNER_MICRO_BATCH_SIZE="${microbatch}" \
      SAVE_INTERVAL="${QMIX_SAVE_INTERVAL:-100000}" \
      LOCAL_RESULTS_PATH="${dataset_root}/qmix_paper" \
      RUN_NAME="qmix_ilcho_paper_resultsns3_${dataset}" \
      bash "${PROJECT_ROOT}/scripts/epymarl/train_qmix_paper.sh" "${dataframe}"

  run_stage "${dataset}" "ppo_paper" "${dataset_root}/rllib/paper" \
    "${RUN_ROOT}/logs/resultsns3_${dataset}_ppo_paper.log" \
    env OUTPUT_ROOT="${dataset_root}/rllib" STOP_ENV_STEPS="${STOP_STEPS}" \
      NUM_GPUS="${GPU_COUNT}" SEED="${SEED_VALUE}" \
      TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4096}" MINIBATCH_SIZE="${MINIBATCH_SIZE:-256}" \
      NUM_EPOCHS="${NUM_EPOCHS:-5}" CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}" \
      bash "${PROJECT_ROOT}/scripts/rllib/train_ppo_paper.sh" "${dataset}"

  run_stage "${dataset}" "ppo_proposed" "${dataset_root}/rllib/proposed" \
    "${RUN_ROOT}/logs/resultsns3_${dataset}_ppo_proposed.log" \
    env OUTPUT_ROOT="${dataset_root}/rllib" STOP_ENV_STEPS="${STOP_STEPS}" \
      NUM_GPUS="${GPU_COUNT}" SEED="${SEED_VALUE}" \
      TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4096}" MINIBATCH_SIZE="${MINIBATCH_SIZE:-256}" \
      NUM_EPOCHS="${NUM_EPOCHS:-5}" CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5}" \
      bash "${PROJECT_ROOT}/scripts/rllib/train_ppo_proposed.sh" "${dataset}"
done

write_status "completed_all" "-" "-" "0" "${RUN_ROOT}"
echo "All ${DATASET_LIST} UE trainings completed: ${RUN_ROOT}"
