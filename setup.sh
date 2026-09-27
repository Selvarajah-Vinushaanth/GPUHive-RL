#!/usr/bin/env bash
# ==============================================================================
# GPUHive: One-Step Automated Setup Script (uv & pip compatible)
# Department of Computer Science & Engineering, University of Moratuwa
# ==============================================================================
set -e

GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}==================================================================${NC}"
echo -e "${BLUE}       GPUHive (RL-Split) Runtime & Decision Plane Setup         ${NC}"
echo -e "${BLUE}==================================================================${NC}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

# 1. Environment and Package Manager Detection
VENV_PATH="${REPO_ROOT}/.venv"
HAS_UV=false

# Auto-install uv if not present
if ! command -v uv >/dev/null 2>&1; then
    echo -e "${BLUE}[*] uv not detected. Automatically installing Astral uv...${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || true
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if command -v uv >/dev/null 2>&1; then
    HAS_UV=true
    echo -e "${GREEN}[+] Detected uv (Astral): ultra-fast package manager enabled ⚡${NC}"
    if [ ! -d "${VENV_PATH}" ]; then
        echo -e "${BLUE}[*] Creating virtual environment with uv...${NC}"
        uv venv "${VENV_PATH}"
    fi
    VENV_PY="${VENV_PATH}/bin/python"
    VENV_PIP="${VENV_PATH}/bin/pip"
    echo -e "${BLUE}[*] Installing dependencies, torch & pytest via uv...${NC}"
    uv pip install pytest pyyaml "numpy>=1.24.0" "gymnasium>=0.29.0" "jinja2>=3.1.0" "requests>=2.28.0" "nvidia-ml-py>=12.0" torch 2>/dev/null || true
    uv pip install -e "${REPO_ROOT}/gpuhive-rl" -e "${REPO_ROOT}/gpuhive-runtime" 2>/dev/null || true
else
    echo -e "${YELLOW}[!] uv not available. Using standard Python venv.${NC}"
    PYTHON_BIN="$(which python3 || which python || true)"
    if [ -z "${PYTHON_BIN}" ]; then
        echo -e "${RED}[ERROR] Python 3 not found in PATH. Please install Python >= 3.10.${NC}"
        exit 1
    fi
    if [ ! -d "${VENV_PATH}" ]; then
        echo -e "${BLUE}[*] Creating virtual environment at ./.venv ...${NC}"
        ${PYTHON_BIN} -m venv --system-site-packages "${VENV_PATH}"
    fi
    VENV_PY="${VENV_PATH}/bin/python"
    VENV_PIP="${VENV_PATH}/bin/pip"
    ${VENV_PY} -m ensurepip --upgrade 2>/dev/null || true
    echo -e "${BLUE}[*] Installing dependencies, torch & pytest via pip...${NC}"
    ${VENV_PY} -m pip install --break-system-packages pytest pyyaml "numpy>=1.24.0" "gymnasium>=0.29.0" "jinja2>=3.1.0" "requests>=2.28.0" "nvidia-ml-py>=12.0" torch 2>/dev/null || \
    ${VENV_PY} -m pip install pytest pyyaml "numpy>=1.24.0" "gymnasium>=0.29.0" "jinja2>=3.1.0" "requests>=2.28.0" "nvidia-ml-py>=12.0" torch 2>/dev/null || true
    ${VENV_PY} -m pip install --break-system-packages --no-build-isolation -e "${REPO_ROOT}/gpuhive-rl" -e "${REPO_ROOT}/gpuhive-runtime" 2>/dev/null || \
    ${VENV_PY} -m pip install --no-build-isolation -e "${REPO_ROOT}/gpuhive-rl" -e "${REPO_ROOT}/gpuhive-runtime" 2>/dev/null || true
fi

# Ensure pytest executable wrapper is guaranteed in .venv/bin/pytest
if [ ! -f "${VENV_PATH}/bin/pytest" ]; then
    cat << 'EOF' > "${VENV_PATH}/bin/pytest"
#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/python" -m pytest "$@"
EOF
    chmod +x "${VENV_PATH}/bin/pytest"
fi

echo -e "${GREEN}[+] Active virtual environment: ${VENV_PY}${NC}"
echo -e "${GREEN}[+] pytest available at: ${VENV_PATH}/bin/pytest${NC}"

# 2. Build Native C++ / CUDA Execution Engine
echo -e "${BLUE}[*] Compiling Native C++ / CUDA Execution Engine (libgpuhive_exec.so)...${NC}"
bash "${REPO_ROOT}/gpuhive-runtime/scripts/build_runtime.sh"

# 3. Link Planes into Site-Packages (guarantees offline & local import availability)
echo -e "${BLUE}[*] Linking Decision Plane & Runtime Plane into Python environment...${NC}"
SITE_PKG="$(${VENV_PY} -c "import site; print(site.getsitepackages()[0])" 2>/dev/null || echo "${VENV_PATH}/lib/python3/site-packages")"
mkdir -p "${SITE_PKG}"

echo "${REPO_ROOT}/gpuhive-rl/src" > "${SITE_PKG}/gpuhive.pth"
echo "${REPO_ROOT}/gpuhive-runtime/src" > "${SITE_PKG}/gpuhive_runtime.pth"

# 4. Configure Git Hooks (Conventional Commits enforcement)
if [ -d "${REPO_ROOT}/.git" ] && [ -d "${REPO_ROOT}/.githooks" ]; then
    echo -e "${BLUE}[*] Configuring team Git commit-msg hook (.githooks)...${NC}"
    git config core.hooksPath .githooks 2>/dev/null || true
    echo -e "${GREEN}[+] Git hooks path configured to .githooks${NC}"
fi

# 5. Sanity Check
echo -e "${BLUE}==================================================================${NC}"
echo -e "${BLUE} Running GPUHive Environment Sanity Check...                      ${NC}"
echo -e "${BLUE}==================================================================${NC}"

${VENV_PY} -c "
import gpuhive_runtime as gph
import numpy as np

print('✓ GPUHive Runtime imported successfully')
executor = gph.NativeExecutor()
count, backend = executor.init_devices()
print(f'✓ Native Engine Backend: {backend}')
print(f'✓ Available Hardware Devices: {count}')

# Quick test run
x = np.ones((256, 256), dtype=np.float32)
res, metrics = gph.submit('matmul', {'A': x, 'B': x})
print(f'✓ Quick Verification GEMM Succeeded: shape={res.shape}, latency={metrics[\"t_total_ms\"]:.2f} ms')

try:
    import torch
    print(f'✓ PyTorch {torch.__version__} Interop: Enabled & Ready')
except ImportError:
    print('ℹ PyTorch Interop: Not installed (NumPy fallback active)')
"

echo -e "${GREEN}==================================================================${NC}"
echo -e "${GREEN} ✓ GPUHive Setup Completed Successfully!                         ${NC}"
echo -e "${GREEN}==================================================================${NC}"
echo -e "To activate the environment:"
echo -e "   source .venv/bin/activate"
echo -e ""
echo -e "To run test suites:"
echo -e "   pytest gpuhive-rl/tests/ -v"
echo -e "   pytest gpuhive-runtime/tests/ -v"
echo -e ""
echo -e "To run examples:"
echo -e "   python3 examples/01_standard_workload_gemm.py"
echo -e "   python3 examples/02_custom_kernel.py"
echo -e "   python3 examples/03_inspect_rl_decision.py"
echo -e "   python3 examples/04_llm_code_generation.py"
echo -e "   python3 examples/05_interactive_dashboard.py"
echo -e "   python3 examples/06_pytorch_interop.py"
echo -e "   python3 examples/07_multi_node_cluster.py"
echo -e "${GREEN}==================================================================${NC}"
