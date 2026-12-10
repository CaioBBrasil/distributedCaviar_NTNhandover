#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/rllib_ppo_proposed_runs/run_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${RUN_ROOT}/logs"
STATUS_FILE="${RUN_ROOT}/status.tsv"
SUMMARY_FILE="${RUN_ROOT}/summary.csv"
CONFIG_FILE="${RUN_ROOT}/run_config.txt"
DATASETS=(20 40 60 80 100)

mkdir -p "${LOG_DIR}"
printf 'timestamp\tphase\tdataset_ues\tdataset_elapsed_seconds\ttotal_elapsed_seconds\toutput\n' > "${STATUS_FILE}"
printf 'dataset_ues,result,elapsed_seconds,output,log\n' > "${SUMMARY_FILE}"
printf '%s\n' \
  "stop_env_steps=${STOP_ENV_STEPS:-2976000}" \
  "seed=${SEED:-0}" \
  "num_gpus=${NUM_GPUS:-1}" \
  "num_env_runners=${NUM_ENV_RUNNERS:-0}" \
  "train_batch_size=${TRAIN_BATCH_SIZE:-4096}" \
  "minibatch_size=${MINIBATCH_SIZE:-256}" \
  "num_epochs=${NUM_EPOCHS:-5}" \
  "checkpoint_every=${CHECKPOINT_EVERY:-5}" \
  "n_candidates=${N_CANDIDATES:-17}" \
  "max_channels_per_sat=${MAX_CHANNELS_PER_SAT:-8}" \
  "load_balance_threshold=${LOAD_BALANCE_THRESHOLD:-0.70}" \
  "load_balance_mask=true" \
  "reward_scope=individual" \
  "es_reward_weight=${ES_REWARD_WEIGHT:-0.20}" \
  "ho_gain_weight=${HO_GAIN_WEIGHT:-0.80}" \
  "min_ho_gain=${MIN_HO_GAIN:-0.20}" \
  "ho_cost=${HO_COST:-0.10}" \
  "rescue_bonus=${RESCUE_BONUS:-0.70}" \
  "hof_cost=${HOF_COST:-0.30}" \
  "outage_cost=${OUTAGE_COST:-0.50}" \
  "invalid_action_cost=${INVALID_ACTION_COST:-0.20}" > "${CONFIG_FILE}"

batch_started_at="$(date +%s)"

write_status() {
  local phase="$1"
  local dataset="$2"
  local dataset_elapsed="$3"
  local output="$4"
  local total_elapsed="$(( $(date +%s) - batch_started_at ))"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date --iso-8601=seconds)" "${phase}" "${dataset}" \
    "${dataset_elapsed}" "${total_elapsed}" "${output}" >> "${STATUS_FILE}"
}

write_status "starting" "-" "0" "${RUN_ROOT}"

for dataset_ues in "${DATASETS[@]}"; do
  dataset_output="${RUN_ROOT}/resultsns3_${dataset_ues}"
  dataset_log="${LOG_DIR}/resultsns3_${dataset_ues}.log"
  dataset_started_at="$(date +%s)"
  write_status "training" "${dataset_ues}" "0" "${dataset_output}"
  echo "Training proposed PPO: resultsns3_${dataset_ues}"

  set +e
  OUTPUT_ROOT="${dataset_output}" \
    PYTHONUNBUFFERED=1 \
    bash "${SCRIPT_DIR}/train_ppo_proposed.sh" "${dataset_ues}" \
    2>&1 | tee "${dataset_log}"
  result="${PIPESTATUS[0]}"
  set -e

  elapsed="$(( $(date +%s) - dataset_started_at ))"
  if [[ "${result}" -eq 0 ]]; then
    outcome="success"
    write_status "completed_dataset" "${dataset_ues}" "${elapsed}" "${dataset_output}"
  else
    outcome="failed"
    write_status "failed" "${dataset_ues}" "${elapsed}" "${dataset_output}"
  fi
  printf '%s,%s,%s,%s,%s\n' "${dataset_ues}" "${outcome}" "${elapsed}" \
    "${dataset_output}" "${dataset_log}" >> "${SUMMARY_FILE}"

  if [[ "${result}" -ne 0 ]]; then
    echo "Training failed for resultsns3_${dataset_ues}; see ${dataset_log}" >&2
    exit "${result}"
  fi
done

write_status "completed_all" "-" "0" "${RUN_ROOT}"
echo "All proposed PPO training runs completed: ${RUN_ROOT}"
