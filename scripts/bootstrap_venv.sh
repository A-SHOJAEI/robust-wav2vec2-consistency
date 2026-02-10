#!/usr/bin/env bash
set -euo pipefail

VENV_DIR=".venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -x "${VENV_DIR}/bin/python" ]]; then
  echo "[setup] Using existing venv: ${VENV_DIR}"
  exit 0
fi

echo "[setup] Creating venv (without pip): ${VENV_DIR}"
"${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"

GET_PIP_URL="https://bootstrap.pypa.io/get-pip.py"
GET_PIP_SHA256="${GET_PIP_SHA256:-}"
GET_PIP_PATH="${VENV_DIR}/get-pip.py"

if command -v curl >/dev/null 2>&1; then
  curl -fsSL "${GET_PIP_URL}" -o "${GET_PIP_PATH}"
elif command -v wget >/dev/null 2>&1; then
  wget -q "${GET_PIP_URL}" -O "${GET_PIP_PATH}"
else
  echo "curl or wget is required to download get-pip.py" >&2
  exit 2
fi

if [[ -n "${GET_PIP_SHA256}" ]]; then
  echo "${GET_PIP_SHA256}  ${GET_PIP_PATH}" | sha256sum -c -
else
  echo "[setup] GET_PIP_SHA256 not set; skipping get-pip.py checksum verification."
fi

echo "[setup] Bootstrapping pip into venv"
"${VENV_DIR}/bin/python" "${GET_PIP_PATH}" >/dev/null

# Basic sanity
"${VENV_DIR}/bin/python" -c "import sys; print('[setup] venv python:', sys.executable)"
"${VENV_DIR}/bin/pip" --version
