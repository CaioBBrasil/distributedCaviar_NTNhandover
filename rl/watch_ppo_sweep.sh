#!/usr/bin/env bash
# Robust monitor for ILCHO/RLlib PPO sweep runs.
# It does not depend only on stdout logs. It also reads training_metrics.csv
# and training_results.jsonl produced by train_ppo_multiagent.py.
#
# Usage:
#   chmod +x watch_ppo_sweep_v2.sh
#   ./watch_ppo_sweep_v2.sh
#   BASE_OUTPUT=results/rllib_ppo_sweeps INTERVAL=5 ./watch_ppo_sweep_v2.sh
#   ./watch_ppo_sweep_v2.sh --once

set -u

BASE_OUTPUT="${BASE_OUTPUT:-results/rllib_ppo_sweeps}"
LOG_DIR="${LOG_DIR:-$BASE_OUTPUT/logs}"
STATUS_DIR="${STATUS_DIR:-$BASE_OUTPUT/status}"
INTERVAL="${INTERVAL:-5}"
MODE="${1:-}"

if [[ ! -d "$BASE_OUTPUT" ]]; then
  echo "[error] BASE_OUTPUT not found: $BASE_OUTPUT"
  echo "Set it with: BASE_OUTPUT=/path/to/results ./watch_ppo_sweep_v2.sh"
  exit 1
fi

# Portable clear. In some tmux/remote shells, `clear` can behave oddly if TERM is not set.
_clear_screen() {
  if command -v tput >/dev/null 2>&1 && [[ -n "${TERM:-}" ]]; then
    tput clear || printf '\033c'
  else
    printf '\033c'
  fi
}

_find_run_names() {
  {
    if [[ -d "$LOG_DIR" ]]; then
      find "$LOG_DIR" -maxdepth 1 -type f -name '*.log' -printf '%f\n' 2>/dev/null | sed 's/\.log$//'
    fi
    find "$BASE_OUTPUT" -mindepth 3 -maxdepth 4 -type f \( -name 'training_metrics.csv' -o -name 'training_results.jsonl' \) -printf '%P\n' 2>/dev/null \
      | awk -F/ '{print $1}'
  } | sort -u
}

_last_metric_line() {
  local run_name="$1"
  local metric_file jsonl_file

  metric_file="$(find "$BASE_OUTPUT/$run_name" -type f -name 'training_metrics.csv' 2>/dev/null | head -n 1 || true)"
  jsonl_file="$(find "$BASE_OUTPUT/$run_name" -type f -name 'training_results.jsonl' 2>/dev/null | head -n 1 || true)"

  if [[ -n "$metric_file" && -s "$metric_file" ]]; then
    python3 - "$metric_file" <<'PY'
import csv, sys, math, os, time
path = sys.argv[1]
try:
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(0)
    r = rows[-1]
    def g(*keys, default=''):
        for k in keys:
            v = r.get(k, '')
            if v not in ('', None, 'None', 'nan'):
                return v
        return default
    mtime = time.strftime('%H:%M:%S', time.localtime(os.path.getmtime(path)))
    print(
        f"iter={g('training_iteration')} "
        f"env_steps={g('env_steps')} "
        f"return={g('episode_return_mean')} "
        f"availability={g('custom/service_availability')} "
        f"es={g('custom/serving_esbps_mean')} "
        f"updated={mtime}"
    )
except Exception as e:
    print(f"metrics_error={e}")
PY
    return
  fi

  if [[ -n "$jsonl_file" && -s "$jsonl_file" ]]; then
    python3 - "$jsonl_file" <<'PY'
import json, sys, os, time
path = sys.argv[1]
try:
    line = ''
    with open(path, encoding='utf-8') as f:
        for line in f:
            pass
    if not line.strip():
        sys.exit(0)
    r = json.loads(line)
    mtime = time.strftime('%H:%M:%S', time.localtime(os.path.getmtime(path)))
    print(
        f"iter={r.get('training_iteration')} "
        f"env_steps={r.get('env_steps')} "
        f"return={r.get('episode_return_mean')} "
        f"availability={r.get('custom/service_availability')} "
        f"es={r.get('custom/serving_esbps_mean')} "
        f"updated={mtime}"
    )
except Exception as e:
    print(f"jsonl_error={e}")
PY
    return
  fi

  local log_file="$LOG_DIR/$run_name.log"
  if [[ -f "$log_file" ]]; then
    grep -E 'iter=|env_steps=' "$log_file" | tail -n 1 || true
  fi
}

_last_log_error() {
  local run_name="$1"
  local log_file="$LOG_DIR/$run_name.log"
  [[ -f "$log_file" ]] || return 0
  grep -E 'Traceback|ValueError|RuntimeError|ERROR|nan|NaN' "$log_file" | tail -n 1 || true
}

_status_text() {
  local run_name="$1"
  local status_file="$STATUS_DIR/$run_name.status"
  if [[ -f "$status_file" ]]; then
    local code
    code="$(cat "$status_file" 2>/dev/null || echo '?')"
    if [[ "$code" == "0" ]]; then
      echo "OK"
    else
      echo "FAILED($code)"
    fi
  else
    # If the metric file changed recently, assume running.
    local newest
    newest="$(find "$BASE_OUTPUT/$run_name" -type f \( -name 'training_metrics.csv' -o -name 'training_results.jsonl' \) -printf '%T@\n' 2>/dev/null | sort -n | tail -n 1 || true)"
    if [[ -n "$newest" ]]; then
      python3 - "$newest" <<'PY'
import sys, time
mtime = float(sys.argv[1])
age = time.time() - mtime
print('RUNNING' if age < 180 else f'NO_STATUS age={int(age)}s')
PY
    else
      echo "STARTING"
    fi
  fi
}

_print_once() {
  _clear_screen
  echo "ILCHO PPO sweep monitor | $(date -Is)"
  echo "BASE_OUTPUT=$BASE_OUTPUT"
  echo "LOG_DIR=$LOG_DIR"
  echo "STATUS_DIR=$STATUS_DIR"
  echo "INTERVAL=${INTERVAL}s"
  echo

  mapfile -t names < <(_find_run_names)
  if [[ "${#names[@]}" -eq 0 ]]; then
    echo "No runs found yet."
    echo "Expected logs in: $LOG_DIR/*.log"
    echo "Expected metrics under: $BASE_OUTPUT/<run_name>/<case>/seed_<seed>/training_metrics.csv"
    return
  fi

  for name in "${names[@]}"; do
    status="$(_status_text "$name")"
    metric="$(_last_metric_line "$name")"
    error="$(_last_log_error "$name")"
    echo "============================================================"
    echo "$name [$status]"
    if [[ -n "$metric" ]]; then
      echo "  $metric"
    else
      echo "  no metrics logged yet"
    fi
    if [[ -n "$error" ]]; then
      echo "  last_error: $error"
    fi
  done
  echo
  echo "Ctrl+C to stop. Use INTERVAL=2 for faster refresh."
}

if [[ "$MODE" == "--once" ]]; then
  _print_once
  exit 0
fi

while true; do
  _print_once
  sleep "$INTERVAL"
done
