#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=================================================================="
echo " GPUHive Execution Plane - Multi-GPU Hardware Testing"
echo "=================================================================="

if command -v nvidia-smi &> /dev/null; then
    echo "[+] NVIDIA GPU Detected:"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
else
    echo "[!] Notice: nvidia-smi not detected. Running in CPU simulation mode."
fi

# Rebuild native execution engine
echo "[+] Rebuilding C++ / CUDA execution engine..."
"${REPO_ROOT}/scripts/build_runtime.sh"

# Run end-to-end demo
echo ""
echo "[+] Launching End-to-End Submission Demo..."
python3 "${REPO_ROOT}/scripts/run_e2e_demo.py"
