#!/usr/bin/env bash
# ==============================================================================
# GPUHive - Multi-GPU Laptop / Server Setup & Hardware Fine-tuning Script
# ==============================================================================
# Run this script when you copy this repository to your laptop with NVIDIA GPUs!
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Always ensure src/ is in PYTHONPATH regardless of environment setup
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH}"

echo "=================================================================="
echo " GPUHive Hardware Testing & Fine-Tuning Suite"
echo "=================================================================="

# 1. Check for NVIDIA Driver & GPUs
if command -v nvidia-smi &> /dev/null; then
    echo "[+] NVIDIA driver detected:"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
else
    echo "[!] Warning: nvidia-smi not found. Ensure NVIDIA drivers are installed."
fi

# 2. Check virtual environment
VENV="${REPO_ROOT}/.venv"
if [ ! -d "${VENV}" ]; then
    echo "[+] Creating virtual environment in ${VENV}..."
    python3 -m venv "${VENV}"
fi

source "${VENV}/bin/activate"

# 3. Install dependencies including GPU telemetry
echo "[+] Ensuring dependencies (including nvidia-ml-py for real telemetry)..."
pip install --quiet numpy gymnasium jinja2 requests pytest
pip install --quiet nvidia-ml-py matplotlib || true

# 4. Link repository source
echo "/home/user/fyp-ag/src" > "${VENV}/lib/python3.12/site-packages/gpuhive.pth" 2>/dev/null || true
# 4. Link repository source dynamically to site-packages for this Python environment
echo "[+] Linking gpuhive source (${REPO_ROOT}/src)..."
python -c "
import site, pathlib
src_dir = '${REPO_ROOT}/src'
for sp in site.getsitepackages():
    try:
        pth = pathlib.Path(sp) / 'gpuhive.pth'
        pth.write_text(src_dir + '\n')
    except Exception:
        pass
"
pip install --no-build-isolation --no-deps -e "${REPO_ROOT}" 2>/dev/null || true

# 5. Run GPUHive Doctor to verify GPU telemetry & topology
echo ""
echo "=================================================================="
echo " Running GPUHive Environment Doctor"
echo "=================================================================="
python -m gpuhive.cli.main doctor

# 6. Run Hardware Characterisation Sweep
echo ""
echo "=================================================================="
echo " Characterising Hardware Throughput theta_i(T) across Workloads"
echo "=================================================================="
python -m gpuhive.cli.main characterise --out artifacts/characterisation.json || true

# 7. Hardware Fine-Tuning
echo ""
echo "=================================================================="
echo " Launching Hardware Fine-Tuning (Stage 3)"
echo "=================================================================="
python "${REPO_ROOT}/scripts/train_agent.py" \
    --machine auto \
    --steps 20000 \
    --finetune-steps 2000 \
    --run-name "hardware-finetuned"

echo ""
echo "=================================================================="
echo " [SUCCESS] GPU testing and fine-tuning complete!"
echo " Results stored in artifacts/policies/hardware-finetuned"
echo "=================================================================="

