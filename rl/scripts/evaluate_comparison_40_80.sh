#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="${RUN_ID:-run_$(date +%Y%m%d_%H%M%S)}"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT_ROOT}/results/evaluation_40_80_runs/${RUN_ID}}"
STATUS_FILE="${EVAL_ROOT}/status.tsv"

RUN_40="${PROJECT_ROOT}/results/comparison_40_80_runs/run_20261007_115727/resultsns3_40"
RUN_80="${PROJECT_ROOT}/results/comparison_80_runs/run_20261014_073941/resultsns3_80"

if [[ -e "${EVAL_ROOT}" ]]; then
  echo "Refusing to overwrite existing evaluation directory: ${EVAL_ROOT}" >&2
  exit 2
fi
mkdir -p "${EVAL_ROOT}"
printf 'timestamp\tdataset_ues\tphase\toutput\n' > "${STATUS_FILE}"

latest_qmix_run() {
  local models_root="$1"
  local selected=""
  local directory
  while IFS= read -r directory; do
    if find "${directory}" -mindepth 2 -maxdepth 2 -type f -name agent.th -print -quit | grep -q .; then
      selected="${directory}"
    fi
  done < <(find "${models_root}" -mindepth 1 -maxdepth 1 -type d | sort)
  if [[ -z "${selected}" ]]; then
    echo "No QMIX model directory found below ${models_root}" >&2
    return 1
  fi
  printf '%s\n' "${selected}"
}

evaluate_dataset() {
  local ues="$1"
  local run_root="$2"
  local dataset="${PROJECT_ROOT}/Dataset/dataframe/resultsns3_${ues}.pkl"
  local output="${EVAL_ROOT}/resultsns3_${ues}"
  local trained_output="${output}/trained"
  local baseline_output="${output}/baselines"
  local all_output="${output}/all_methods"
  local qmix_checkpoint
  qmix_checkpoint="$(latest_qmix_run "${run_root}/qmix_paper/models")"

  printf '%s\t%s\tevaluating_trained\t%s\n' "$(date --iso-8601=seconds)" "${ues}" "${trained_output}" >> "${STATUS_FILE}"
  "${PROJECT_ROOT}/.rl_env/bin/python" -m scripts.evaluate_trained_agents_60 \
    --run-root "${run_root}" \
    --dataset "${dataset}" \
    --qmix-checkpoint "${qmix_checkpoint}" \
    --ppo-checkpoint "${run_root}/rllib/proposed/seed_0/checkpoints/final" \
    --ppo-paper-checkpoint "${run_root}/rllib/paper/seed_0/checkpoints/final" \
    --output-dir "${trained_output}" \
    --seed 0 \
    --qmix-cuda \
    --ppo-gpus 1

  printf '%s\t%s\tevaluating_baselines\t%s\n' "$(date --iso-8601=seconds)" "${ues}" "${baseline_output}" >> "${STATUS_FILE}"
  "${PROJECT_ROOT}/.rl_env/bin/python" -m scripts.evaluate_baselines_60 \
    --run-root "${run_root}" \
    --dataset "${dataset}" \
    --output-dir "${baseline_output}" \
    --seed 0

  "${PROJECT_ROOT}/.rl_env/bin/python" -m scripts.combine_evaluation_results \
    --trained-dir "${trained_output}" \
    --baselines-dir "${baseline_output}" \
    --output-dir "${all_output}" \
    --dataset-ues "${ues}"

  printf '%s\t%s\tcompleted\t%s\n' "$(date --iso-8601=seconds)" "${ues}" "${all_output}" >> "${STATUS_FILE}"
}

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

evaluate_dataset 40 "${RUN_40}"
evaluate_dataset 80 "${RUN_80}"

"${PROJECT_ROOT}/.rl_env/bin/python" - "${EVAL_ROOT}" <<'PY'
from pathlib import Path
import sys
import pandas as pd

root = Path(sys.argv[1])
for filename in ("transitions.csv", "steps.csv", "per_ue.csv", "summary.csv"):
    frames = []
    for ues in (40, 80):
        frame = pd.read_csv(root / f"resultsns3_{ues}" / "all_methods" / filename, low_memory=False)
        frame["dataset_ues"] = ues
        frames.append(frame)
    output = root / "all_datasets"
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True, sort=False).to_csv(output / filename, index=False)
PY

printf '%s\tall\tcompleted_all\t%s\n' "$(date --iso-8601=seconds)" "${EVAL_ROOT}/all_datasets" >> "${STATUS_FILE}"
printf 'evaluation_root=%s\n' "${EVAL_ROOT}"
