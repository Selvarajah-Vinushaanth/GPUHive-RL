#!/usr/bin/env bash
# ==============================================================================
# GPUHive Studio Desktop - Linux / macOS One-Click Launcher
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Activate virtualenv if present
if [ -f "${WORKSPACE_ROOT}/.venv/bin/activate" ]; then
    source "${WORKSPACE_ROOT}/.venv/bin/activate"
fi

# Ensure Python dependencies are in PYTHONPATH
export PYTHONPATH="${WORKSPACE_ROOT}/gpuhive-rl/src:${WORKSPACE_ROOT}/gpuhive-runtime/src:${SCRIPT_DIR}:${PYTHONPATH}"

PYTHON_BIN="$(which python3 || which python || true)"
if [ -z "${PYTHON_BIN}" ]; then
    echo "[ERROR] Python 3 not found in PATH. Please install Python >= 3.10."
    exit 1
fi

if [[ ! " $@ " =~ " --silent " ]] && [[ ! " $@ " =~ " -s " ]]; then
    echo "[*] Launching GPUHive Studio Desktop Application..."
fi
exec "${PYTHON_BIN}" "${SCRIPT_DIR}/run_studio.py" --workspace "${WORKSPACE_ROOT}" "$@"
