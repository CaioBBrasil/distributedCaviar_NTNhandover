#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EPYMARL_ROOT="${PROJECT_ROOT}/third_party/epymarl"
PYTHON_BIN="${PROJECT_ROOT}/.epymarl_env/bin/python"
DATASET_DIR="${PROJECT_ROOT}/Dataset/dataframe"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
RESULT_DIR="${PROJECT_ROOT}/training_logs/microbatch_benchmark_${RUN_ID}"
SUMMARY="${RESULT_DIR}/summary.csv"
STATUS="${RESULT_DIR}/status.tsv"
GPU_LOG="${RESULT_DIR}/gpu_usage.csv"
MICROBATCHES=(32 16 8 4 2 1)
DATASETS=(20 40 60 80 100)

mkdir -p "${RESULT_DIR}"
printf 'dataset_ues,microbatch,result,elapsed_seconds,peak_allocated_mib,peak_reserved_mib,log_file\n' > "${SUMMARY}"
printf 'timestamp,elapsed_seconds,dataset_ues,microbatch,gpu_util_percent,memory_used_mib,memory_total_mib,temperature_c\n' > "${GPU_LOG}"
printf '%s\n' "$$" > "${RESULT_DIR}/launcher.pid"

benchmark_started_at="$(date +%s)"
printf '%s\tstarting\t-\t-\n' "$(date --iso-8601=seconds)" > "${STATUS}"

monitor_gpu() {
  while true; do
    elapsed="$(( $(date +%s) - benchmark_started_at ))"
    dataset_ues="-"
    microbatch="-"
    if [[ -s "${STATUS}" ]]; then
      IFS=$'\t' read -r _ _ dataset_ues microbatch < "${STATUS}"
    fi
    gpu_values="$(nvidia-smi \
      --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null || printf '0,0,0,0')"
    printf '%s,%s,%s,%s,%s\n' "$(date --iso-8601=seconds)" "${elapsed}" \
      "${dataset_ues}" "${microbatch}" "${gpu_values}" >> "${GPU_LOG}"
    sleep 10
  done
}

monitor_gpu &
monitor_pid="$!"
cleanup() {
  kill "${monitor_pid}" 2>/dev/null || true
  wait "${monitor_pid}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

for dataset_ues in "${DATASETS[@]}"; do
  dataset_path="${DATASET_DIR}/resultsns3_${dataset_ues}.pkl"
  if [[ ! -f "${dataset_path}" ]]; then
    printf '%s\tmissing_dataset\t%s\t-\n' "$(date --iso-8601=seconds)" "${dataset_ues}" > "${STATUS}"
    printf '%s,-,missing,0,0,0,-\n' "${dataset_ues}" >> "${SUMMARY}"
    continue
  fi

  found_safe_microbatch=False
  for microbatch in "${MICROBATCHES[@]}"; do
    log_file="${RESULT_DIR}/resultsns3_${dataset_ues}_microbatch_${microbatch}.log"
    printf '%s\ttesting\t%s\t%s\n' "$(date --iso-8601=seconds)" \
      "${dataset_ues}" "${microbatch}" > "${STATUS}"
    started_at="$(date +%s)"
    map_name="ilcho_microbench_${dataset_ues}ue_mb${microbatch}_${RUN_ID}"

    (
      cd "${EPYMARL_ROOT}" || exit 1
      "${PYTHON_BIN}" src/main.py \
        --config=qmix_ilcho_paper \
        --env-config=ilcho_paper \
        with \
        env_args.dataframe_path="${dataset_path}" \
        env_args.n_candidates=17 \
        env_args.map_name="${map_name}" \
        t_max=30752 \
        batch_size=32 \
        buffer_size=32 \
        learner_micro_batch_size="${microbatch}" \
        learner_log_interval=1 \
        log_interval=1 \
        test_nepisode=0 \
        save_model=False \
        use_cuda=True \
        use_tensorboard=False \
        name="qmix_microbench_${dataset_ues}ue_mb${microbatch}"
    ) > "${log_file}" 2>&1
    result="$?"
    elapsed="$(( $(date +%s) - started_at ))"

    peak_allocated="$(rg -o 'cuda_peak_allocated_mib:[[:space:]]*[0-9.]+' "${log_file}" | tail -1 | awk '{print $2}')"
    peak_reserved="$(rg -o 'cuda_peak_reserved_mib:[[:space:]]*[0-9.]+' "${log_file}" | tail -1 | awk '{print $2}')"
    peak_allocated="${peak_allocated:-0}"
    peak_reserved="${peak_reserved:-0}"

    if [[ "${result}" -eq 0 ]] && rg -q 'cuda_peak_allocated_mib:' "${log_file}"; then
      printf '%s,%s,success,%s,%s,%s,%s\n' "${dataset_ues}" "${microbatch}" \
        "${elapsed}" "${peak_allocated}" "${peak_reserved}" "${log_file}" >> "${SUMMARY}"
      printf '%s\tselected\t%s\t%s\n' "$(date --iso-8601=seconds)" \
        "${dataset_ues}" "${microbatch}" > "${STATUS}"
      found_safe_microbatch=True
      break
    fi

    if rg -qi 'out of memory|cuda error' "${log_file}"; then
      outcome="oom"
    else
      outcome="failed"
    fi
    printf '%s,%s,%s,%s,%s,%s,%s\n' "${dataset_ues}" "${microbatch}" \
      "${outcome}" "${elapsed}" "${peak_allocated}" "${peak_reserved}" "${log_file}" >> "${SUMMARY}"
  done

  if [[ "${found_safe_microbatch}" != True ]]; then
    printf '%s\tno_safe_microbatch\t%s\t-\n' "$(date --iso-8601=seconds)" \
      "${dataset_ues}" > "${STATUS}"
  fi
done

printf '%s\tcompleted\t-\t-\n' "$(date --iso-8601=seconds)" > "${STATUS}"
echo "Benchmark completed: ${SUMMARY}"
