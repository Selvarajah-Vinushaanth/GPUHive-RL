# GPUHive (RL-Split)
## An Intelligent Reinforcement Learning Based Runtime Abstraction Layer for Transparent Multi-GPU CUDA Execution

**Final Year Project** — Department of Computer Science & Engineering, University of Moratuwa  
**Supervisor**: Dr. Adeesha Wijayasiri  
**Project Group**: Vinushaanth S., Parishith R., Sukithan T., Kajaluxan S.

---

## 🏛️ System Architecture

GPUHive implements an intelligent runtime abstraction layer that separates **scheduling intelligence** from **execution mechanisms** across three decoupled planes:

```
+-------------------------------------------------------------------------+
|                           Application Layer                             |
|         Programmer submits task via gpuhive.submit(workload, data)      |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                  PLANE 1: Decision Plane (gpuhive-rl)                   |
|  - Real-Time Hardware Telemetry & NVML Topology Discovery               |
|  - Gymnasium Environment & 298-D State Representation (q_t, D_t, B_t)   |
|  - Analytical Execution-Time Cost Model (Equation 1, overlap factor k)  |
|  - PPO Agent with Dirichlet Continuous Simplex Workload Head            |
|  - Security Gate 1: Feasibility Masking & Deterministic Fallback        |
|  - Emits: Declarative DecisionParams Contract (JSON + SHA-256 Seal)     |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                  PLANE 2: Codegen Plane (gpuhive-runtime)               |
|  - Security Gate 2: Code Security & Integrity AST Validator             |
|  - LLM Code Generation (Gemini / Ollama / Local) + Jinja2 CUDA Fallback |
|  - SHA-256 Canonical Binary Cache (Sub-millisecond cache hits)          |
|  - JIT Compilation (nvcc / g++)                                         |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                 PLANE 3: Execution Plane (gpuhive-runtime)              |
|  - Hidden CUDA/C++ Execution Engine (libgpuhive_exec.so)                |
|  - CUDA Stream Concurrency & Chunked Pipelining (H2D/Compute/D2H)       |
|  - Peer-to-Peer (P2P) & NCCL Multi-GPU Communication                    |
|  - High-Fidelity CPU Simulation Fallback for Non-GPU Development        |
|  - Hardware Telemetry Feedback (t_exec, t_comm, t_idle, memory peak)    |
+-------------------------------------------------------------------------+
```

---

## 📂 Repository Layout

This monorepo contains the decoupled modules of GPUHive:

- **[`gpuhive-rl/`](./gpuhive-rl)**:
  The complete Decision Plane. Contains the RL agent (PPO with Dirichlet simplex allocation), analytical cost model, Gymnasium environment, 7 research baselines, hardware telemetry, and automated training pipeline.
- **[`gpuhive-runtime/`](./gpuhive-runtime)**:
  The Execution Plane and Codegen Plane. Contains the C++20/CUDA execution engine (`libgpuhive_exec.so`), Security Gate 2 AST validator, deterministic CUDA template synthesizer, JIT compiler, SHA-256 binary cache, and the programmer-facing `gpuhive.submit()` API.

---

## 🚀 Quick Start

### 1. Decision Plane (`gpuhive-rl`)
```bash
cd gpuhive-rl
# Run all tests (CPU or GPU machine)
.venv/bin/pytest tests/ -v

# Run 3-stage training pipeline (BC -> Cost Model -> Real Hardware)
.venv/bin/python scripts/train_agent.py

# Benchmark decision latency (<1.0 ms budget)
.venv/bin/python scripts/benchmark_latency.py
```

### 2. Execution Plane & Runtime (`gpuhive-runtime`)
```bash
cd gpuhive-runtime
# Build C++ / CUDA execution engine
./scripts/build_runtime.sh

# Run runtime test suite
pytest tests/ -v

# Run end-to-end transparent submission demo
python3 scripts/run_e2e_demo.py
```

---

## 💻 Hardware Portability

GPUHive is engineered with automatic dual-environment detection:
- **On Development Laptops without dedicated GPUs**:
  The system runs with simulated telemetry and a high-fidelity multithreaded CPU execution engine, allowing full development, testing, and debugging.
- **On Multi-GPU Laptops / Servers (e.g., RTX 4070 Ti SUPER / multi-device clusters)**:
  The system automatically binds to real NVML telemetry, compiles CUDA kernels via `nvcc`, initializes multi-stream pipelining and P2P/NCCL communication, and profiles execution with nanosecond-precision CUDA events.
