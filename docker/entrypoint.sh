#!/usr/bin/env bash
set -e

# Print hardware environment summary on startup
echo "=================================================================="
echo "           GPUHive (RL-Split) Containerized Environment           "
echo "=================================================================="

if command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
    echo "[+] NVIDIA GPU Hardware Detected:"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
    echo "[+] Hardware Execution Mode: CUDA Native Mode (NVLink/PCIe P2P)"
else
    echo "[!] Notice: NVIDIA GPU not detected or --gpus flag omitted."
    echo "[+] Hardware Execution Mode: High-Fidelity CPU Stream Simulator"
fi
echo "=================================================================="

# Command router
case "$1" in
    dashboard|"")
        echo "[*] Launching GPUHive Visual Operations Dashboard on http://0.0.0.0:8080 ..."
        exec python3 examples/05_interactive_dashboard.py --host 0.0.0.0 --port 8080
        ;;
    studio)
        echo "[*] Launching GPUHive RL Training Studio on http://0.0.0.0:8081 ..."
        exec python3 -m gpuhive.cli.main studio --host 0.0.0.0 --port 8081
        ;;
    test)
        echo "[*] Running complete GPUHive unit test suite (53 tests)..."
        exec pytest gpuhive-rl/tests/ gpuhive-runtime/tests/ -v
        ;;
    doctor)
        echo "[*] Running GPUHive Environment Doctor..."
        exec python3 -m gpuhive.cli.main doctor
        ;;
    bash|sh)
        exec /bin/bash "${@:2}"
        ;;
    *)
        # Allow running any arbitrary command or script (e.g. python3 examples/01_standard_workload_gemm.py)
        exec "$@"
        ;;
esac
