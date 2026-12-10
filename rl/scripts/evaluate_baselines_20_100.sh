#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/paper_v1_20_100_runs/run_20260914_083256}"
STATUS_FILE="${RUN_ROOT}/baseline_evaluation_status.tsv"

printf 'timestamp\tdataset_ues\tphase\toutput\n' > "${STATUS_FILE}"

for ues in 20 100; do
  dataset_root="${RUN_ROOT}/resultsns3_${ues}"
  output="${dataset_root}/evaluation/baselines"
  printf '%s\t%s\trunning\t%s\n' \
    "$(date --iso-8601=seconds)" "${ues}" "${output}" >> "${STATUS_FILE}"

  "${PROJECT_ROOT}/.rl_env/bin/python" \
    -m scripts.evaluate_baselines_60 \
    --run-root "${dataset_root}" \
    --dataset "${PROJECT_ROOT}/Dataset/dataframe/resultsns3_${ues}.pkl" \
    --output-dir "${output}" \
    --seed 0

  printf '%s\t%s\tcompleted\t%s\n' \
    "$(date --iso-8601=seconds)" "${ues}" "${output}" >> "${STATUS_FILE}"
done

printf '%s\tall\tcompleted_all\t%s\n' \
  "$(date --iso-8601=seconds)" "${RUN_ROOT}" >> "${STATUS_FILE}"
