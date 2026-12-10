#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_ROOT="${PROJECT_ROOT}/results/ppo_proposed_60_ablation_sensitivity"

if [[ -n "${1:-}" ]]; then
  RUN_ROOT="$(realpath -m "$1")"
else
  RUN_ROOT="$(find "${BASE_ROOT}" -mindepth 1 -maxdepth 1 -type d \
    -name 'run_*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
fi

if [[ -z "${RUN_ROOT:-}" || ! -d "${RUN_ROOT}" ]]; then
  echo "No ablation/sensitivity run found under ${BASE_ROOT}" >&2
  exit 1
fi

STOP_ENV_STEPS="${STOP_ENV_STEPS:-}"
if [[ -z "${STOP_ENV_STEPS}" && -f "${RUN_ROOT}/experiment_config.txt" ]]; then
  STOP_ENV_STEPS="$(awk -F= '$1 == "stop_env_steps" {print $2}' \
    "${RUN_ROOT}/experiment_config.txt" | tail -n 1)"
fi
STOP_ENV_STEPS="${STOP_ENV_STEPS:-2976000}"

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

printf 'Run: %s\n' "${RUN_ROOT}"
printf 'Target: %s environment steps per variant\n\n' "${STOP_ENV_STEPS}"
printf '%-28s %-11s %12s %9s %12s\n' \
  'VARIANT' 'STATUS' 'ENV_STEPS' 'PROGRESS' 'CHECKPOINT'
printf '%-28s %-11s %12s %9s %12s\n' \
  '----------------------------' '-----------' '------------' '---------' '------------'

completed=0
failed=0
running=0
pending=0

for variant in "${VARIANTS[@]}"; do
  log="${RUN_ROOT}/logs/${variant}.log"
  output="${RUN_ROOT}/${variant}/proposed"
  seed_dir=""
  if [[ -d "${output}" ]]; then
    seed_dir="$(find "${output}" -mindepth 1 -maxdepth 1 -type d \
      -name 'seed_*' -print | sort | head -n 1)"
  fi

  env_steps=0
  if [[ -f "${log}" ]]; then
    last_progress="$(grep -Eo 'env_steps=[0-9]+' "${log}" 2>/dev/null | tail -n 1)"
    if [[ -n "${last_progress}" ]]; then
      env_steps="${last_progress#env_steps=}"
    fi
  fi

  checkpoint='-'
  if [[ -n "${seed_dir}" && -d "${seed_dir}/checkpoints/final" ]]; then
    status='completed'
    checkpoint='final'
    env_steps="${STOP_ENV_STEPS}"
    completed=$((completed + 1))
  elif [[ -n "${seed_dir}" && -d "${seed_dir}/checkpoints" ]]; then
    checkpoint="$(find "${seed_dir}/checkpoints" -mindepth 1 -maxdepth 1 \
      -type d -name 'iteration_*' -printf '%f\n' 2>/dev/null | sort | tail -n 1)"
    checkpoint="${checkpoint:-none}"
    if [[ -f "${log}" ]] && grep -qE 'Traceback|CUDA out of memory|RayTaskError' "${log}"; then
      status='failed'
      failed=$((failed + 1))
    elif pgrep -f "${seed_dir}" >/dev/null 2>&1 || pgrep -f "${RUN_ROOT}/${variant}" >/dev/null 2>&1; then
      status='running'
      running=$((running + 1))
    else
      status='stopped'
      pending=$((pending + 1))
    fi
  elif [[ -f "${log}" ]] && grep -qE 'Traceback|CUDA out of memory|RayTaskError' "${log}"; then
    status='failed'
    failed=$((failed + 1))
  elif pgrep -f "${RUN_ROOT}/${variant}" >/dev/null 2>&1; then
    status='starting'
    running=$((running + 1))
  else
    status='pending'
    pending=$((pending + 1))
  fi

  progress="$(awk -v done="${env_steps}" -v total="${STOP_ENV_STEPS}" \
    'BEGIN { if (total <= 0) print "0.0%"; else printf "%.1f%%", 100 * done / total }')"
  printf '%-28s %-11s %12s %9s %12s\n' \
    "${variant}" "${status}" "${env_steps}" "${progress}" "${checkpoint}"
done

printf '\nCompleted: %d/%d | Running: %d | Failed: %d | Pending/stopped: %d\n' \
  "${completed}" "${#VARIANTS[@]}" "${running}" "${failed}" "${pending}"

if [[ -f "${RUN_ROOT}/resources.csv" ]]; then
  last_resource="$(tail -n 1 "${RUN_ROOT}/resources.csv")"
  if [[ -n "${last_resource}" && "${last_resource}" != timestamp,* ]]; then
    IFS=',' read -r timestamp gpu_util gpu_used gpu_free ram_available load_1m \
      <<< "${last_resource}"
    printf 'Resources (%s): GPU %s%%, VRAM %s MiB used, RAM %s MiB available, load %s\n' \
      "${timestamp}" "${gpu_util}" "${gpu_used}" "${ram_available}" "${load_1m}"
  fi
fi
