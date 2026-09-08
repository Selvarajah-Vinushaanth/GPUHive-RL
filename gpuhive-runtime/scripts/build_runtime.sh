#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=================================================================="
echo " Building GPUHive C++ / CUDA Native Execution Engine"
echo "=================================================================="

cd "${REPO_ROOT}/csrc"
make clean || true
make all

echo ""
echo "[+] Build complete: $(ls -lh "${REPO_ROOT}/lib/libgpuhive_exec.so")"
echo "=================================================================="
