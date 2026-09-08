# GPUHive Runtime (`gpuhive-runtime`)
## Multi-GPU CUDA Execution Engine & LLM Codegen Layer

**GPUHive (RL-Split) Phase 2** — University of Moratuwa FYP  
**Components**: Plane 2 (Codegen Plane) & Plane 3 (Hidden Execution Plane)

---

## 🚀 Overview

`gpuhive-runtime` provides the execution mechanisms for GPUHive:
1. **Hidden C++20 / CUDA Native Execution Engine (`libgpuhive_exec.so`)**:
   - Manages asynchronous streams per GPU.
   - Pipelined double-buffering ($k > 1$) overlapping H2D memory transfers, compute kernels, and D2H transfers.
   - P2P direct GPU-to-GPU memory copies & NCCL ring communication.
   - High-fidelity multithreaded CPU stream simulator fallback for development on non-GPU laptops.
2. **Security Gate 2 (Code Security & Integrity Validator)**:
   - Performs static AST and pattern analysis on synthesized CUDA orchestration code.
   - Blocks unsafe syscalls (`system()`, `fork()`, `exec*`, file I/O, socket networking).
   - Validates CUDA block and thread dimensions against hardware limits (<= 1024 threads/block).
   - Verifies SHA-256 checksums of compiled binaries to prevent runtime tampering.
3. **Deterministic & LLM Code Synthesizer**:
   - Generates CUDA orchestration code for arbitrary device partition matrices.
   - Deterministic Jinja2 templates ensure 100% reliability offline without API dependencies.
4. **SHA-256 Canonical Binary Cache**:
   - Caches compiled `.so` modules indexed by `config_hash`.
   - Sub-millisecond lookup (< 0.1 ms) on recurring configurations, eliminating compilation and LLM overhead.
5. **Transparent Programmer API (`gpuhive.submit`)**:
   - Seamless one-line entry point for developers.

---

## 📂 Directory Structure

```
gpuhive-runtime/
├── csrc/                      # C++20 & CUDA hidden runtime
│   ├── include/               # Public C-API & kernel headers
│   ├── src/                   # CPU simulator, CUDA streams, memory pool
│   └── Makefile               # Auto-detects nvcc vs g++
├── lib/                       # Compiled shared object (libgpuhive_exec.so)
├── src/gpuhive_runtime/       # Python runtime package
│   ├── api/                   # Programmer entry: gpuhive.submit()
│   ├── bridge/                # ctypes bridge to libgpuhive_exec.so
│   ├── cache/                 # SHA-256 Canonical Binary Cache
│   ├── codegen/               # Synthesizer, templates, JIT compiler
│   ├── security/              # Security Gate 2 code validator
│   └── orchestrator.py        # End-to-end multi-plane coordinator
├── scripts/
│   ├── build_runtime.sh       # Build execution engine
│   ├── run_e2e_demo.py        # End-to-end demonstration
│   └── test_runtime_gpu.sh    # Multi-GPU launcher
├── tests/                     # Comprehensive test suite
├── pyproject.toml
└── requirements.txt
```

---

## 🛠️ Build & Installation

### 1. Build C++ Execution Engine
```bash
./scripts/build_runtime.sh
```
*Note: If `nvcc` is installed, it compiles with full CUDA acceleration. If on a machine without NVIDIA drivers, it compiles with `g++` in CPU simulation mode.*

### 2. Run Test Suite
```bash
python3 -m pytest tests/ -v
```

### 3. Run End-to-End Demo
```bash
python3 scripts/run_e2e_demo.py
```
