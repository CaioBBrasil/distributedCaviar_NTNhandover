#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EPYMARL_ROOT="${PROJECT_ROOT}/third_party/epymarl"
ENV_PREFIX="${PROJECT_ROOT}/.epymarl_env"
EPYMARL_REPOSITORY="https://github.com/uoe-agents/epymarl.git"
EPYMARL_REVISION="cbc38c09588064eab978501d0f12c2cf58fa7fc2"
PATCH_ROOT="${PROJECT_ROOT}/patches/epymarl"

if [[ ! -d "${EPYMARL_ROOT}/.git" ]]; then
  mkdir -p "$(dirname "${EPYMARL_ROOT}")"
  git clone "${EPYMARL_REPOSITORY}" "${EPYMARL_ROOT}"
  git -C "${EPYMARL_ROOT}" checkout --detach "${EPYMARL_REVISION}"
elif [[ "$(git -C "${EPYMARL_ROOT}" rev-parse HEAD)" != "${EPYMARL_REVISION}" ]]; then
  echo "EPyMARL exists at a different revision: ${EPYMARL_ROOT}" >&2
  echo "Move it aside and rerun this setup script." >&2
  exit 1
fi

if git -C "${EPYMARL_ROOT}" apply --reverse --check \
    "${PATCH_ROOT}/ilcho_integration.patch" >/dev/null 2>&1; then
  echo "EPyMARL integration patch is already applied."
elif git -C "${EPYMARL_ROOT}" apply --check \
    "${PATCH_ROOT}/ilcho_integration.patch" >/dev/null 2>&1; then
  git -C "${EPYMARL_ROOT}" apply "${PATCH_ROOT}/ilcho_integration.patch"
else
  echo "EPyMARL contains changes incompatible with the integration patch." >&2
  echo "Move it aside and rerun this setup script." >&2
  exit 1
fi
install -m 0644 "${PATCH_ROOT}/config/algs/qmix_ilcho_paper.yaml" \
  "${EPYMARL_ROOT}/src/config/algs/qmix_ilcho_paper.yaml"
install -m 0644 "${PATCH_ROOT}/config/envs/ilcho_paper.yaml" \
  "${EPYMARL_ROOT}/src/config/envs/ilcho_paper.yaml"

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  conda create --prefix "${ENV_PREFIX}" python=3.11 pip -y
fi
"${ENV_PREFIX}/bin/python" -m pip install --upgrade pip wheel "setuptools<81"
"${ENV_PREFIX}/bin/python" -m pip install -r "${EPYMARL_ROOT}/requirements.txt"
"${ENV_PREFIX}/bin/python" -m pip install pandas pyarrow gymnasium pettingzoo

echo "EPyMARL environment ready: ${ENV_PREFIX}"
