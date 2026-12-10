#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET_DIR="${PROJECT_ROOT}/Dataset/dataframe"

export USE_CUDA="${USE_CUDA:-True}"
export N_CANDIDATES="${N_CANDIDATES:-17}"
export T_MAX="${T_MAX:-2976000}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-100000}"

datasets=(
  "resultsns3_20.pkl"
  "resultsns3_40.pkl"
  "resultsns3_60.pkl"
  "resultsns3_80.pkl"
  "resultsns3_100.pkl"
)

echo "Starting paper QMIX batch"
echo "CUDA=${USE_CUDA}, candidates=${N_CANDIDATES}, t_max=${T_MAX}"
echo "Microbatches: 20=32, 40=32, 60=16, 80=16, 100=16"

batch_started_at="$(date +%s)"
status_file="${TRAINING_STATUS_FILE:-}"

write_status() {
  local phase="$1"
  local dataset="$2"
  local dataset_elapsed="$3"
  local total_elapsed
  total_elapsed="$(( $(date +%s) - batch_started_at ))"
  if [[ -n "${status_file}" ]]; then
    printf '%s\t%s\t%s\t%s\t%s\n' \
      "$(date --iso-8601=seconds)" "${phase}" "${dataset}" \
      "${dataset_elapsed}" "${total_elapsed}" > "${status_file}"
  fi
}

write_status "starting" "-" "0"

for dataset in "${datasets[@]}"; do
  dataset_path="${DATASET_DIR}/${dataset}"
  if [[ ! -f "${dataset_path}" ]]; then
    echo "Dataset not found: ${dataset_path}" >&2
    exit 1
  fi

  case "${dataset}" in
    resultsns3_20.pkl|resultsns3_40.pkl)
      export LEARNER_MICRO_BATCH_SIZE=32
      ;;
    resultsns3_60.pkl|resultsns3_80.pkl|resultsns3_100.pkl)
      export LEARNER_MICRO_BATCH_SIZE=16
      ;;
    *)
      echo "No microbatch configured for ${dataset}" >&2
      exit 1
      ;;
  esac

  echo "Training ${dataset} with learner microbatch ${LEARNER_MICRO_BATCH_SIZE}"
  dataset_started_at="$(date +%s)"
  write_status "training" "${dataset}" "0"
  bash "${SCRIPT_DIR}/train_qmix_paper.sh" "${dataset_path}"
  dataset_elapsed="$(( $(date +%s) - dataset_started_at ))"
  write_status "completed_dataset" "${dataset}" "${dataset_elapsed}"
done

write_status "completed_all" "-" "0"
echo "All paper QMIX training runs completed"
