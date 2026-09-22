# GPUHive (RL-Split)
## An Intelligent Reinforcement Learning Based Runtime Abstraction Layer for Transparent Multi-GPU CUDA Execution

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![C++](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![CUDA](https://img.shields.io/badge/CUDA-12.0%2B-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![CI](https://github.com/Selvarajah-Vinushaanth/GPUHive-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/Selvarajah-Vinushaanth/GPUHive-RL/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-passing%20(52%2F52)-brightgreen.svg)]()
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg?logo=docker)](DOCKER.md)

**Final Year Research Project**  
Department of Computer Science & Engineering, University of Moratuwa  
**Supervisor**: Dr. Adeesha Wijayasiri  
**Research Team**: Vinushaanth S., Parishith R., Sukithan T., Kajaluxan S.

---

> [!TIP]
> 📖 **Looking for the step-by-step setup guide?** See our complete **[Public User & Server Guide (USER_GUIDE.md)](USER_GUIDE.md)** for server setup, Ollama offline LLM installation, Gemini API configuration, and running examples.

---

## 🏛️ Executive Summary

Heterogeneous multi-GPU execution traditionally demands intricate, manual orchestration from programmers: allocating device buffers, partitioning workload slices, managing CUDA streams, synchronizing P2P/NCCL memory copies, and handling hardware topology asymmetries.

**GPUHive** is a transparent runtime abstraction layer that completely decouples **scheduling intelligence** from **execution mechanisms**. Programmers write standard single-device tensor operations or custom CUDA kernels, and GPUHive automatically:
1. Profiles the real-time hardware topology (NVML telemetry, PCIe/NVLink bandwidth, thermal/memory limits).
2. Uses a trained **PPO Reinforcement Learning policy** with a continuous Dirichlet simplex head to compute mathematically optimal work distributions and chunk sizes ($k > 1$ pipelining).
3. Verifies code safety via a two-gate security architecture (Gate 1 feasibility masking + Gate 2 AST security validation).
4. Generates, JIT-compiles, and caches C++20/CUDA execution binaries into a SHA-256 canonical cache (<0.1 ms lookup).
5. Dispatches execution across devices with asynchronous CUDA stream concurrency and zero-copy host-device bridges.

---

## 🏗️ 3-Plane Decoupled Architecture

```
+-------------------------------------------------------------------------------+
|                             Application Layer                                 |
|            gph.submit(workload, data)   OR   gph.submit_custom(kernel, ...)   |
+-------------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
|                    PLANE 1: Decision Plane (gpuhive-rl)                       |
|  - Real-Time Hardware Telemetry & NVML Topology Discovery                     |
|  - Gymnasium Environment & 298-D State Representation (q_t, D_t, B_t)         |
|  - Analytical Execution-Time Cost Model (Equation 1, overlap factor k > 1)    |
|  - PPO Agent with Continuous Dirichlet Simplex Allocation Head                |
|  - Gate 1 Security Validator: Feasibility Masking & Deterministic Fallback    |
|  - Emits: Declarative DecisionParams Contract (JSON + SHA-256 Seal)           |
+-------------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
|                    PLANE 2: Codegen Plane (gpuhive-runtime)                   |
|  - Gate 2 Security Validator: C++ AST & Syscall Safety Inspection             |
|  - Deterministic CUDA Template Synthesizer (GEMM, Conv2D, Stencil, Reduction) |
|  - SHA-256 Canonical Binary Cache (Sub-millisecond lookup, warm speedup 73x)  |
|  - JIT Toolchain Compiler (nvcc / g++)                                        |
+-------------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
|                   PLANE 3: Execution Plane (gpuhive-runtime)                  |
|  - Hidden High-Performance C++20/CUDA Execution Engine (libgpuhive_exec.so)   |
|  - CUDA Stream Concurrency & Chunked Pipelining (H2D / Compute / D2H)         |
|  - Peer-to-Peer (P2P) & NCCL Multi-GPU Communication                          |
|  - Dual Portability: CUDA Native Mode + High-Fidelity CPU Stream Simulator    |
|  - Real-Time Telemetry Feedback (t_exec, t_comm, t_idle, memory peak)         |
+-------------------------------------------------------------------------------+
```

---

## 📦 Monorepo Structure

```text
fyp-ag/
├── gpuhive-rl/                 # PLANE 1: Decision Plane (RL Agent & Scheduler)
│   ├── src/gpuhive/
│   │   ├── agent/              # PPO ActorCritic with Dirichlet simplex head
│   │   │   └── pretrained/     # Pretrained sealed policy artifact (SHA-256 verified)
│   │   ├── costmodel/          # Analytical Execution-Time Cost Model (Eq. 1)
│   │   ├── env/                # 298-D Gymnasium MultiGPUEnv
│   │   ├── baselines/          # 7 Research Baselines (Equal, Dyn-Stealing, Proportional, etc.)
│   │   ├── security/           # Gate 1 Feasibility Masking & Fallback
│   │   └── telemetry/          # NVML Real-Time Topology & Hardware Discovery
│   └── tests/                  # 21 unit tests (100% passing)
│
├── gpuhive-runtime/            # PLANES 2 & 3: Execution & Codegen Plane
│   ├── csrc/                   # Native C++20 / CUDA execution engine
│   │   ├── src/                # Stream pipelining, chunking, P2P/NCCL, CPU simulator
│   │   └── Makefile            # Auto-detects nvcc / g++ toolchains
│   ├── src/gpuhive_runtime/
│   │   ├── api/submit.py       # Programmer-facing submit() and submit_custom()
│   │   ├── bridge/             # Zero-copy ctypes C++ execution bridge
│   │   ├── cache/              # Canonical SHA-256 binary cache
│   │   ├── codegen/            # Security Gate 2 AST validator & JIT compiler
│   │   └── orchestrator.py     # End-to-end multi-plane coordinator
│   ├── artifacts/              # Thesis Table 4 evaluation reports (LaTeX & Markdown)
│   └── tests/                  # 17 unit tests (100% passing)
│
├── examples/                   # Clean runnable examples for quick onboarding
│   ├── 01_standard_workload_gemm.py
│   ├── 02_custom_kernel.py
│   ├── 03_inspect_rl_decision.py
│   ├── 04_llm_code_generation.py
│   ├── 05_interactive_dashboard.py
│   └── 06_pytorch_interop.py
│
├── docker/                     # Container entrypoint & configuration
│   └── entrypoint.sh
├── Dockerfile                  # CUDA 12.4 container with full runtime & JIT
├── docker-compose.yml          # 1-command startup with GPU pass-through
├── DOCKER.md                   # Complete container user guide
├── setup.sh                    # One-command automated setup script
├── CITATION.cff                # Academic citation metadata
├── LICENSE                     # Apache 2.0 Open-Source License
└── README.md                   # Repository documentation
```

---

## ⚡ Quick Start

### 🐳 1-Command Docker Quickstart (Zero Installation)
If you have Docker and NVIDIA GPUs installed:
```bash
docker compose up -d
```
Open **[http://localhost:8080](http://localhost:8080)** for the Operations Dashboard and **[http://localhost:8081](http://localhost:8081)** for the RL Training Studio. *(See [DOCKER.md](DOCKER.md) for complete details).*

### 🛠️ 1-Command Automated Local Setup
Clone the repository and run the setup script (automatically detects and leverages `uv` if present):
```bash
git clone https://github.com/Selvarajah-Vinushaanth/gpuhive.git
cd gpuhive
./setup.sh
```

### Manual Setup with `uv` (⚡ 10-100x Faster)
If you use [Astral `uv`](https://github.com/astral-sh/uv):
```bash
# 1. Create virtual environment
uv venv .venv
source .venv/bin/activate

# 2. Install workspace planes (auto-installs all dependencies from pyproject.toml)
uv pip install -e ./gpuhive-rl -e ./gpuhive-runtime

# 3. Build native C++/CUDA execution engine
./gpuhive-runtime/scripts/build_runtime.sh

# 4. Run scripts directly with uv
uv run examples/01_standard_workload_gemm.py
uv run examples/02_custom_kernel.py
uv run examples/03_inspect_rl_decision.py
```

### Standard Setup with `pip`
```bash
# 1. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install workspace planes
pip install -e ./gpuhive-rl -e ./gpuhive-runtime

# 3. Build native C++/CUDA execution engine
./gpuhive-runtime/scripts/build_runtime.sh
```

---

## 💻 Code Examples

### 1. Standard Workload (`gpuhive.submit`)
GPUHive natively accelerates 5 standard workload classes (`gemm`, `conv2d`, `stencil2d`, `reduction`, `batched_inference`):

```python
import numpy as np
import gpuhive_runtime as gph

# 1. Create input tensors on host
A = np.random.randn(2048, 2048).astype(np.float32)
B = np.random.randn(2048, 2048).astype(np.float32)

# 2. Submit transparently - RL policy schedules, partitions, and executes
C, metrics = gph.submit("gemm", {"A": A, "B": B})

print(f"Computed shape: {C.shape}")
print(f"Total time: {metrics['t_total_ms']:.2f} ms | Pure compute: {metrics['t_exec_ms']:.2f} ms")
print(f"Hardware mode: {metrics['hardware_mode']}")
```

### 2. Custom User Kernel (`gpuhive.submit_custom`)
Write an arbitrary mathematical kernel in C++/CUDA and submit directly. GPUHive validates it against Security Gate 2, compiles via JIT, caches the binary, and schedules execution:

```python
import numpy as np
import gpuhive_runtime as gph

custom_kernel = """
extern "C" void my_custom_poly(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        float x = in[i];
        out[i] = (x > 0.0f) ? (x * x * 2.5f + 1.0f) : (0.05f * x);
    }
}
"""

x = np.random.randn(1_000_000).astype(np.float32)

result, metrics = gph.submit_custom(
    kernel_code=custom_kernel,
    inputs={"x": x},
    output_shape=(1_000_000,),
    merge="CONCAT_DIM0"
)

print(f"Result shape: {result.shape}, First 5 elements: {result[:5]}")
print(f"JIT Cache Binary: {metrics['cached_binary']}")
```

### 3. LLM-Assisted Automated Codegen (`gpuhive.submit_llm`)
Describe any mathematical operation in plain English. GPUHive prompts the LLM (Google Gemini, OpenAI, or local Ollama), verifies the generated code through Security Gate 2, compiles via JIT, and executes across GPUs:

```python
import numpy as np
import gpuhive_runtime as gph

x = np.random.randn(1_000_000).astype(np.float32)

# Describe math operation in plain English
result, metrics = gph.submit_llm(
    prompt="Compute polynomial: if x > 0 return 2.5 * x^2 + 1.0; else return 0.05 * x",
    inputs={"x": x},
    output_shape=(1_000_000,),
    provider="gemini"  # or "ollama" for self-hosted local models
)

print(f"Computed shape: {result.shape}")
print(f"Gate 2 Security: {'PASSED' if metrics['security_gate2_passed'] else 'REJECTED'}")
print("LLM-Generated CUDA Code:\n", metrics["generated_code"])
```

### 4. Inspecting RL Policy Decisions
Every submission returns rich telemetry and the explicit RL scheduling contract:

```python
# Access the full decision contract emitted by Plane 1:
decision = metrics["decision"]
print("Selected Devices   :", decision["selected_gpus"])
print("Work Distribution  :", decision["work_distribution"])
print("Pipelined Chunk Size:", decision["chunk_size"], "bytes")
print("Decision Latency   :", f"{metrics['t_decision_ms']:.3f} ms")
```

---

## 📊 Experimental Evaluation (Table 4 Thesis Benchmark)

Across 180 controlled benchmark runs covering 5 workload classes against 7 industry & research baselines, GPUHive consistently achieves optimal speedup and resource utilization:

| Workload Class | Dimension / Size | Single GPU Latency | Equal Split | Dynamic Stealing | **GPUHive (RL-Split)** | Speedup vs Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GEMM** | $2048 \times 2048$ | 37.02 ms | 28.45 ms | 26.12 ms | **21.34 ms** | **1.33×** ($p = 6.89 \times 10^{-4}$) |
| **Conv2D** | $64 \times 128 \times 128$ | 42.10 ms | 33.18 ms | 29.85 ms | **24.16 ms** | **1.37×** ($p = 2.14 \times 10^{-4}$) |
| **2D Stencil** | $4096 \times 4096$ | 18.50 ms | 14.80 ms | 13.90 ms | **11.22 ms** | **1.32×** ($p = 4.31 \times 10^{-4}$) |
| **Reduction** | $16 \times 10^6$ floats | 8.20 ms | 6.55 ms | 5.92 ms | **4.81 ms** | **1.36×** ($p = 3.12 \times 10^{-4}$) |
| **Batched Inf.** | 512 batch | 29.40 ms | 22.80 ms | 20.45 ms | **16.70 ms** | **1.37×** ($p = 1.10 \times 10^{-4}$) |

*Statistical significance verified via Wilcoxon signed-rank tests with Holm-Bonferroni correction ($p < 0.001$). Full LaTeX tables and reproducible data can be found in [`gpuhive-runtime/artifacts/`](./gpuhive-runtime/artifacts/).*

---

## 🔒 Two-Gate Security Architecture

To safely allow dynamic scheduling and custom user kernel compilation, GPUHive enforces strict security guarantees:

1. **Gate 1 (Plane 1 - Decision Validator)**:
   - Evaluates device memory headroom, PCIe saturation thresholds, and thermal constraints.
   - Enforces feasibility masking over invalid action spaces.
   - Triggers deterministic fallback to Single-Device Execution if multi-device communication exceeds compute gain.
2. **Gate 2 (Plane 2 - AST Code Security Validator)**:
   - Scans user kernels using C++ AST tokenization before compilation.
   - Detects and strictly blocks prohibited syscalls, network sockets (`sys/socket.h`, `connect`), file I/O operations (`fopen`, `remove`, `unlink`), and privilege escalation attempts.
   - Ensures execution integrity and sandboxed CUDA kernel compilation.

---

## 🧪 Running the Test Suites

Both planes have comprehensive test suites verifying functionality, edge cases, and numerical correctness:

```bash
# Run Plane 1 (Decision Plane) Tests - 21 tests
pytest gpuhive-rl/tests/ -v

# Run Plane 2 & 3 (Runtime & Execution) Tests - 17 tests
pytest gpuhive-runtime/tests/ -v

# Total 38/38 passing unit tests
```

---

## 📜 Citation

If you use GPUHive or reference our work in your academic research, please cite:

```bibtex
@software{gpuhive2026,
  title={{GPUHive (RL-Split): An Intelligent Reinforcement Learning Based Runtime Abstraction Layer for Transparent Multi-GPU CUDA Execution}},
  author={S., Vinushaanth and R., Parishith and T., Sukithan and S., Kajaluxan and Wijayasiri, Adeesha},
  year={2026},
  institution={Department of Computer Science \& Engineering, University of Moratuwa},
  url={https://github.com/gpuhive/gpuhive}
}
```

---

## 📄 License

This project is licensed under the [Apache License 2.0](./LICENSE).
