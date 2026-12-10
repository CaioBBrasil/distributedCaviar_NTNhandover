#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_ROOT}/results/paper_v1_20_100_runs/run_20260914_083256}"
STATUS_FILE="${RUN_ROOT}/evaluation_status.tsv"

Q20="${RUN_ROOT}/resultsns3_20/qmix_paper/models/qmix_ilcho_paper_resultsns3_20_seed0_ilcho_paper_resultsns3_20_17candidates_2026-09-14 08:33:19.252258"
Q100="${RUN_ROOT}/resultsns3_100/qmix_paper/models/qmix_ilcho_paper_resultsns3_100_resumed_seed0_ilcho_paper_resultsns3_100_17candidates_2026-09-16 08:09:31.940013"

printf 'timestamp\tdataset_ues\tphase\toutput\n' > "${STATUS_FILE}"

evaluate_dataset() {
  local ues="$1" qmix_checkpoint="$2"
  local dataset_root="${RUN_ROOT}/resultsns3_${ues}"
  local output="${dataset_root}/evaluation"

  printf '%s\t%s\trunning\t%s\n' \
    "$(date --iso-8601=seconds)" "${ues}" "${output}" >> "${STATUS_FILE}"

  "${PROJECT_ROOT}/.rl_env/bin/python" \
    -m scripts.evaluate_trained_agents_60 \
    --run-root "${dataset_root}" \
    --dataset "${PROJECT_ROOT}/Dataset/dataframe/resultsns3_${ues}.pkl" \
    --qmix-checkpoint "${qmix_checkpoint}" \
    --ppo-checkpoint "${dataset_root}/rllib/proposed/seed_0/checkpoints/final" \
    --ppo-paper-checkpoint "${dataset_root}/rllib/paper/seed_0/checkpoints/final" \
    --output-dir "${output}" \
    --seed 0 \
    --qmix-cuda \
    --ppo-gpus 1

  printf '%s\t%s\tcompleted\t%s\n' \
    "$(date --iso-8601=seconds)" "${ues}" "${output}" >> "${STATUS_FILE}"
}

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

evaluate_dataset 20 "${Q20}"
evaluate_dataset 100 "${Q100}"

printf '%s\tall\tcompleted_all\t%s\n' \
  "$(date --iso-8601=seconds)" "${RUN_ROOT}" >> "${STATUS_FILE}"
