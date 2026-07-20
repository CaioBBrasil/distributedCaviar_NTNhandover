#!/usr/bin/env bash
# Run the same ILCHO PPO sweep over multiple ns-3 merged datasets.
#
# Default datasets:
#   Dataset/merged/resultsns3_20
#   Dataset/merged/resultsns3_40
#   Dataset/merged/resultsns3_60
#   Dataset/merged/resultsns3_80
#   Dataset/merged/resultsns3_100
#
# For each dataset, this script runs the same three cases:
#   1) paper_like_s0_lr1e4_k17
#   2) proposed_safe
#   3) continuous_safe
#
# At most MAX_PARALLEL jobs are kept running at the same time.
#
# Usage:
#   chmod +x run_ppo_sweep_multi_dataset.sh
#   ./run_ppo_sweep_multi_dataset.sh
#
# Optional:
#   MAX_PARALLEL=3 ./run_ppo_sweep_multi_dataset.sh
#   DATASET_IDS="20 40 60 80 100" ./run_ppo_sweep_multi_dataset.sh
#   DATASET_ROOT=Dataset/merged ./run_ppo_sweep_multi_dataset.sh
#   ./run_ppo_sweep_multi_dataset.sh --tmux

set -u
set -o pipefail

# -----------------------------------------------------------------------------
# Optional tmux launcher
# -----------------------------------------------------------------------------
SESSION_NAME="${SESSION_NAME:-ilcho_ppo_sweep}"
if [[ "${1:-}" == "--tmux" ]]; then
  shift || true
  if ! command -v tmux >/dev/null 2>&1; then
    echo "[error] tmux is not installed or not in PATH."
    exit 1
  fi
  if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "[info] tmux session already exists: $SESSION_NAME"
    echo "Attach with: tmux attach -t $SESSION_NAME"
    exit 0
  fi
  tmux new-session -d -s "$SESSION_NAME" "bash '$0' $*"
  tmux split-window -h -t "$SESSION_NAME" "bash -lc 'sleep 2; BASE_OUTPUT=${BASE_OUTPUT:-results/rllib_ppo_sweeps} ./watch_ppo_sweep.sh || true; exec bash'"
  tmux select-pane -t "$SESSION_NAME":0.0
  echo "[ok] Started tmux session: $SESSION_NAME"
  echo "Attach with: tmux attach -t $SESSION_NAME"
  exit 0
fi

# -----------------------------------------------------------------------------
# Project environment
# -----------------------------------------------------------------------------
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# Dataset layout. For each x in DATASET_IDS, the script expects:
#   $DATASET_ROOT/resultsns3_x/$MEASUREMENT_FILE
#   $DATASET_ROOT/resultsns3_x/$SAT_POSITIONS_FILE
#   $DATASET_ROOT/resultsns3_x/$UE_POSITIONS_FILE
DATASET_ROOT="${DATASET_ROOT:-Dataset/merged}"
DATASET_IDS="${DATASET_IDS:-60}"
MEASUREMENT_FILE="${MEASUREMENT_FILE:-output_Satpathloss.json}"
SAT_POSITIONS_FILE="${SAT_POSITIONS_FILE:-output_sat_positions.json}"
UE_POSITIONS_FILE="${UE_POSITIONS_FILE:-output_ue_positions.json}"

# Keep a unique output root for the sweep. The training script itself creates:
#   <output>/<case>/seed_<seed>/...
# Therefore, this script passes --output "$BASE_OUTPUT/$RUN_NAME" to avoid
# overwriting runs that share the same case and seed but differ in dataset.
BASE_OUTPUT="${BASE_OUTPUT:-results/rllib_ppo_sweeps}"
LOG_DIR="${LOG_DIR:-$BASE_OUTPUT/logs}"
STATUS_DIR="${STATUS_DIR:-$BASE_OUTPUT/status}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"

mkdir -p "$BASE_OUTPUT" "$LOG_DIR" "$STATUS_DIR"

# Convert DATASET_IDS string to a bash array.
read -r -a DATASET_IDS_ARRAY <<< "$DATASET_IDS"

# -----------------------------------------------------------------------------
# Case configuration list
# Format:
#   TEMPLATE_NAME|CASE|SEED|EXTRA_ARGS
#
# Important:
# - TEMPLATE_NAME is combined with the dataset id to form RUN_NAME.
# - EXTRA_ARGS must not contain paths with spaces.
# -----------------------------------------------------------------------------
RUN_TEMPLATES=()

# ============================================================
# PAPER-LIKE
# Mais próximo do artigo:
# - lr = 1e-4
# - gamma = 0.99
# - min elevation = 30 graus
# - J = 8 canais por satélite
# - n_candidates = 15, preservando a configuração do script atual
# ============================================================
#RUN_TEMPLATES+=("paper_like0.7|paper|0|--lr 1e-4 --gamma 0.99 --entropy-coeff 0.005 --n-candidates 15 --max-channels-per-sat 8 --min-elevation-deg 30 --distance-offset-m 50000 --train-batch-size 4096 --stop-env-steps 500000 --minibatch-size 256 --num-epochs 5 --checkpoint-every 5")

# ============================================================
# PROPOSED — caso principal
# Reward base normalizada:
# ES=1.0, prep=0.2, HO_gain=0.5, HO_cost=0.1,
# HOF=1.0, outage=2.0, invalid=0.5
# normalizadas por soma aproximada 5.3
# ============================================================
#RUN_TEMPLATES+=("proposed_safe0.7|proposed|0|--lr 1e-4 --stop-env-steps 500000 --gamma 0.99 --entropy-coeff 0.005 --n-candidates 15 --max-channels-per-sat 8 --min-elevation-deg 30 --distance-offset-m 50000 --train-batch-size 4096 --minibatch-size 256 --num-epochs 5 --checkpoint-every 5 --es-reward-weight 0.1887 --prep-reward-weight 0.0377 --ho-gain-weight 0.0943 --ho-cost 0.0189 --hof-cost 0.1887 --outage-cost 0.3774 --invalid-action-cost 0.0943")

# ============================================================
# CONTINUOUS — modo experimental
# Configurações conservadoras para evitar NaN:
# - lr menor
# - entropy_coeff = 0.0
# - menos épocas por batch
# - batch maior
# ============================================================
RUN_TEMPLATES+=("continuous_safe0.7|continuous|0|--lr 1e-4 --stop-env-steps 250000 --gamma 0.99 --entropy-coeff 0.0 --n-candidates 15 --max-channels-per-sat 8 --min-elevation-deg 30 --distance-offset-m 50000 --train-batch-size 4096 --minibatch-size 256 --num-epochs 5 --checkpoint-every 5 --es-reward-weight 0.1887 --prep-reward-weight 0.0377 --ho-gain-weight 0.0943 --ho-cost 0.0189 --hof-cost 0.1887 --outage-cost 0.3774 --invalid-action-cost 0.0943")

# -----------------------------------------------------------------------------
# Expanded run list
# Format:
#   RUN_NAME|CASE|SEED|DATASET_ID|MEASUREMENT|SAT_POSITIONS|UE_POSITIONS|EXTRA_ARGS
# -----------------------------------------------------------------------------
RUNS=()

for dataset_id in "${DATASET_IDS_ARRAY[@]}"; do
  dataset_name="resultsns3_${dataset_id}"
  dataset_dir="$DATASET_ROOT/$dataset_name"
  measurement_path="$dataset_dir/$MEASUREMENT_FILE"
  sat_positions_path="$dataset_dir/$SAT_POSITIONS_FILE"
  ue_positions_path="$dataset_dir/$UE_POSITIONS_FILE"

  for template in "${RUN_TEMPLATES[@]}"; do
    IFS='|' read -r template_name case seed extra_args <<< "$template"
    run_name="${dataset_name}_${template_name}"
    RUNS+=("$run_name|$case|$seed|$dataset_id|$measurement_path|$sat_positions_path|$ue_positions_path|$extra_args")
  done
done

# -----------------------------------------------------------------------------
# Safety checks
# -----------------------------------------------------------------------------
if [[ "${#DATASET_IDS_ARRAY[@]}" -eq 0 ]]; then
  echo "[error] DATASET_IDS is empty."
  exit 1
fi

if [[ "$MAX_PARALLEL" -lt 1 ]]; then
  echo "[error] MAX_PARALLEL must be >= 1"
  exit 1
fi

echo "[info] Checking dataset files..."
missing=0
for dataset_id in "${DATASET_IDS_ARRAY[@]}"; do
  dataset_name="resultsns3_${dataset_id}"
  dataset_dir="$DATASET_ROOT/$dataset_name"
  measurement_path="$dataset_dir/$MEASUREMENT_FILE"
  sat_positions_path="$dataset_dir/$SAT_POSITIONS_FILE"
  ue_positions_path="$dataset_dir/$UE_POSITIONS_FILE"

  for path in "$measurement_path" "$sat_positions_path" "$ue_positions_path"; do
    if [[ ! -f "$path" ]]; then
      echo "[error] Missing file for $dataset_name: $path"
      missing=$((missing + 1))
    fi
  done
done

if [[ "$missing" -gt 0 ]]; then
  cat <<MSG

[hint]
Expected layout:
  $DATASET_ROOT/resultsns3_20/$MEASUREMENT_FILE
  $DATASET_ROOT/resultsns3_20/$SAT_POSITIONS_FILE
  $DATASET_ROOT/resultsns3_20/$UE_POSITIONS_FILE
  ...

Override names if needed, for example:
  MEASUREMENT_FILE=output_Satpathloss_2.json ./run_ppo_sweep_multi_dataset.sh
  DATASET_ROOT=/path/to/Dataset/merged ./run_ppo_sweep_multi_dataset.sh
MSG
  exit 1
fi

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
count_running_jobs() {
  jobs -rp | wc -l | tr -d ' '
}

launch_run() {
  local spec="$1"
  local run_name case seed dataset_id measurement_path sat_positions_path ue_positions_path extra_args
  IFS='|' read -r run_name case seed dataset_id measurement_path sat_positions_path ue_positions_path extra_args <<< "$spec"

  local run_output="$BASE_OUTPUT/$run_name"
  local log_file="$LOG_DIR/$run_name.log"
  local status_file="$STATUS_DIR/$run_name.status"
  local cmd_file="$STATUS_DIR/$run_name.command.sh"

  rm -f "$status_file"
  mkdir -p "$run_output"

  cat > "$cmd_file" <<CMD
export PYTHONPATH="$PWD:\${PYTHONPATH:-}"
python -m scripts.rllib.train_ppo_multiagent \\
  --case "$case" \\
  --measurement "$measurement_path" \\
  --sat-positions "$sat_positions_path" \\
  --ue-positions "$ue_positions_path" \\
  --output "$run_output" \\
  --seed "$seed" \\
  --num-env-runners 0 \\
  $extra_args
CMD
  chmod +x "$cmd_file"

  echo "[start] $run_name | dataset=resultsns3_${dataset_id} case=$case seed=$seed"
  echo "        measurement: $measurement_path"
  echo "        log: $log_file"
  echo "        cmd: $cmd_file"

  (
    set +e
    echo "[run] $run_name"
    echo "[dataset] resultsns3_${dataset_id}"
    echo "[measurement] $measurement_path"
    echo "[sat_positions] $sat_positions_path"
    echo "[ue_positions] $ue_positions_path"
    echo "[start_time] $(date -Is)"
    echo "[command] $cmd_file"
    echo "------------------------------------------------------------"
    bash "$cmd_file"
    exit_code=$?
    echo "------------------------------------------------------------"
    echo "[end_time] $(date -Is)"
    echo "[exit_code] $exit_code"
    echo "$exit_code" > "$status_file"
    exit "$exit_code"
  ) > "$log_file" 2>&1 &
}

print_monitoring_help() {
  cat <<MSG

[monitor]
  Watch compact progress:
    ./watch_ppo_sweep.sh

  One-shot status:
    ./watch_ppo_sweep.sh --once

  Or manually:
    watch -n 10 'grep -H "^iter=" $LOG_DIR/*.log | tail -n 30'

  Follow one run:
    tail -f $LOG_DIR/<run_name>.log

  TensorBoard over all datasets/cases:
    tensorboard --logdir $BASE_OUTPUT

MSG
}

# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------
echo "[info] PYTHONPATH=$PYTHONPATH"
echo "[info] DATASET_ROOT=$DATASET_ROOT"
echo "[info] DATASET_IDS=$DATASET_IDS"
echo "[info] BASE_OUTPUT=$BASE_OUTPUT"
echo "[info] LOG_DIR=$LOG_DIR"
echo "[info] MAX_PARALLEL=$MAX_PARALLEL"
echo "[info] Cases per dataset=${#RUN_TEMPLATES[@]}"
echo "[info] Total runs=${#RUNS[@]}"
print_monitoring_help

for spec in "${RUNS[@]}"; do
  while [[ "$(count_running_jobs)" -ge "$MAX_PARALLEL" ]]; do
    wait -n || true
  done
  launch_run "$spec"
done

# Wait for remaining jobs.
while [[ "$(count_running_jobs)" -gt 0 ]]; do
  wait -n || true
done

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
echo
echo "[summary]"
failed=0
for spec in "${RUNS[@]}"; do
  IFS='|' read -r run_name case seed dataset_id measurement_path sat_positions_path ue_positions_path extra_args <<< "$spec"
  status_file="$STATUS_DIR/$run_name.status"
  if [[ ! -f "$status_file" ]]; then
    echo "  - $run_name: missing status"
    failed=$((failed + 1))
    continue
  fi
  code="$(cat "$status_file")"
  if [[ "$code" == "0" ]]; then
    echo "  - $run_name: OK"
  else
    echo "  - $run_name: FAILED exit_code=$code | log=$LOG_DIR/$run_name.log"
    failed=$((failed + 1))
  fi
done

echo
if [[ "$failed" -eq 0 ]]; then
  echo "[ok] All runs finished successfully."
else
  echo "[warn] $failed run(s) failed. Check logs in: $LOG_DIR"
fi

echo "[done] Outputs: $BASE_OUTPUT"
exit "$failed"
