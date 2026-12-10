#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ENV_PREFIX="${PROJECT_ROOT}/.rl_env"

if [[ ! -d "${ENV_PREFIX}" ]]; then
  "${PYTHON_BIN}" -m venv "${ENV_PREFIX}"
fi

"${ENV_PREFIX}/bin/python" -m pip install --upgrade pip wheel setuptools
"${ENV_PREFIX}/bin/python" -m pip install \
  -r "${PROJECT_ROOT}/requirements-rllib.txt"

echo "RLlib environment ready: ${ENV_PREFIX}"
