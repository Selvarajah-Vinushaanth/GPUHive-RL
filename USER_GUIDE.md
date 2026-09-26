# GPUHive (RL-Split): Complete Public User & Server Guide

Welcome to **GPUHive**, an intelligent, reinforcement learning-driven runtime abstraction layer for transparent multi-GPU CUDA execution.

This guide provides a comprehensive, step-by-step walkthrough for new users and researchers setting up GPUHive from scratch on any Linux workstation or multi-GPU server.

---

## 📋 Table of Contents

1. [System Prerequisites](#1-system-prerequisites)
2. [Fresh Server Installation &amp; Quickstart](#2-fresh-server-installation--quickstart)
3. [Verification &amp; Running Tests](#3-verification--running-tests)
4. [How to Use GPUHive (3 Programming Modes)](#4-how-to-use-gpuhive-3-programming-modes)
   - [Mode 1: Built-in Tasks (`gpuhive.submit`)](#mode-1-built-in-tasks)
   - [Mode 2: Custom C++/CUDA Kernels (`gpuhive.submit_custom`)](#mode-2-custom-ccuda-kernels)
   - [Mode 3: Natural Language / LLM-Generated CUDA (`gpuhive.submit_llm`)](#mode-3-natural-language--llm-generated-cuda)
5. [Setting Up LLM Backends](#5-setting-up-llm-backends)
   - [Option A: Google Gemini API (Cloud)](#option-a-google-gemini-api-cloud)
   - [Option B: Ollama (100% Local, Offline &amp; Free)](#option-b-ollama-100-local-offline--free)
6. [Managing the SHA-256 Binary Cache](#6-managing-the-sha-256-binary-cache)
7. [Troubleshooting &amp; FAQ](#7-troubleshooting--faq)

---

## 1. System Prerequisites

GPUHive runs on **Linux** (Ubuntu 20.04 / 22.04 / 24.04 recommended).

### Hardware Support

- **Multi-GPU Servers / GPU Laptops**: NVIDIA GPU(s) with CUDA Compute Capability $\ge 7.0$ (e.g., RTX 30/40 series, A100, H100, V100).
- **CPU Laptops (No GPU)**: Supported! GPUHive includes a multithreaded CPU stream simulator that accurately mimics multi-GPU execution without requiring physical GPUs.

### Required Software

- **Python**: 3.10, 3.11, or 3.12
- **Compiler**:
  - For GPU execution: NVIDIA CUDA Toolkit (`nvcc`) $\ge 12.0$
  - For CPU simulation: `g++` (supporting C++20)

---

## 2. Fresh Server Installation & Quickstart

Setting up GPUHive takes less than **2 minutes**.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Selvarajah-Vinushaanth/GPUHive-RL.git
cd GPUHive-RL
```

### Step 2: Run the One-Click Automated Setup

GPUHive includes an automated setup script that installs high-speed dependencies (`uv`, `pytest`, `numpy`, `torch`, `gymnasium`):

```bash
chmod +x setup.sh
./setup.sh
```

### Step 3: Activate the Virtual Environment

```bash
source .venv/bin/activate
```

### Step 4: Build the Native Execution Engine

Compile the native C++20 / CUDA execution engine (`libgpuhive_exec.so`):

```bash
bash gpuhive-runtime/scripts/build_runtime.sh
```

*(If `nvcc` is detected, it builds with full CUDA support. If not, it automatically builds the high-fidelity CPU simulator).*

---

## 3. Verification & Running Tests

Run the full automated test suite to confirm that both the Decision Plane (`gpuhive-rl`) and the Execution Plane (`gpuhive-runtime`) are functioning properly:

```bash
pytest gpuhive-runtime/tests/ gpuhive-rl/tests/ -v
```

You should see:

```text
============================== 38 passed in ~1.0s ==============================
```

---

## 4. How to Use GPUHive (3 Programming Modes)

GPUHive offers three distinct ways to execute computational workloads.

### Mode 1: Built-in Tasks

For common machine learning, image processing, and scientific workloads, GPUHive includes pre-compiled, highly optimized native kernels. You never need to write CUDA code or configure device streams.

The 5 built-in workloads:

1. **`matmul`**: Matrix multiplication ($C = A \times B$)
2. **`conv2d`**: 2D spatial convolution across channels
3. **`stencil`**: 5-point 2D stencil diffusion grid
4. **`reduce`**: Parallel sum and max tree reductions
5. **`batched_infer`**: Multi-batch linear layer with ReLU activation

#### Python Example:

```python
import numpy as np
import gpuhive_runtime as gph

# 1. Prepare standard NumPy data on CPU
M, K, N = 1024, 1024, 1024
A = np.random.randn(M, K).astype(np.float32)
B = np.random.randn(K, N).astype(np.float32)

# 2. Submit to GPUHive
C, metrics = gph.submit("matmul", {"A": A, "B": B})

# 3. Inspect telemetry
print(f"Output shape      : {C.shape}")
print(f"Execution time    : {metrics['wall_time_ms']:.2f} ms")
print(f"Selected GPUs     : {metrics['decision']['selected_gpus']}")
print(f"Work distribution : {metrics['decision']['work_distribution']}")
```

#### Dual PyTorch Tensor Support (Zero-Copy):

GPUHive transparently accepts both NumPy arrays and native PyTorch tensors (`torch.Tensor`). When passing a PyTorch tensor, GPUHive automatically detects the tensor, avoids CPU conversions, and returns a matching `torch.Tensor` on the original device:

```python
import torch
import gpuhive_runtime as gph

# PyTorch tensors (on CPU or CUDA)
A = torch.randn(1024, 1024)
B = torch.randn(1024, 1024)

# Returns a torch.Tensor automatically!
C, metrics = gph.submit("matmul", {"A": A, "B": B})
print(type(C))  # <class 'torch.Tensor'>
```

---

### Mode 2: Custom C++/CUDA Kernels

If you have your own algorithm, you can write the C++/CUDA kernel function as a string. GPUHive validates it through **Security Gate 2**, compiles it via JIT, and caches the binary.

#### Python Example:

```python
import numpy as np
import gpuhive_runtime as gph

# Define your custom CUDA / C++ kernel
custom_cuda_code = """
#include <cuda_runtime.h>

__global__ void custom_vector_math(const float* in, float* out, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        out[i] = (x > 0.0f) ? (x * x + 1.0f) : (0.1f * x);
    }
}

extern "C" void my_custom_kernel(const float* in, float* out, int64_t n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    custom_vector_math<<<blocks, threads>>>(in, out, n);
}
"""

x = np.random.randn(100_000).astype(np.float32)

# GPUHive automatically manages device memory, validates with Gate 2, and executes
out, metrics = gph.submit_custom(
    kernel_code=custom_cuda_code,
    inputs={"x": x},
    output_shape=(100_000,)
)

print(f"Computed results: {out[:5]}")
print(f"Execution time  : {metrics['t_exec_ms']:.2f} ms")
```

---

### Mode 3: Natural Language / LLM-Generated CUDA

Describe any mathematical operation in plain English. GPUHive will:

1. Query an LLM (Google Gemini or local Ollama) to synthesize the CUDA kernel.
2. Validate the synthesized code using **Security Gate 2** (blocking any dangerous system calls).
3. Compile the kernel with `nvcc`.
4. Execute it across your GPU hardware.
5. Cache the compiled binary so **subsequent calls take $< 1\text{ ms}$** without querying the LLM again.

#### Python Example:

```python
import numpy as np
import gpuhive_runtime as gph

x = np.random.randn(500_000).astype(np.float32)

result, metrics = gph.submit_llm(
    prompt="Compute polynomial: if x > 0, return 2.5 * x * x + 1.0; otherwise return 0.05 * x.",
    inputs={"x": x},
    output_shape=(500_000,),
    provider="gemini"  # or "ollama"
)

print(f"Results        : {result[:5]}")
print(f"LLM Latency    : {metrics['llm_latency_ms']:.2f} ms")
print(f"Execution Time : {metrics['t_exec_ms']:.2f} ms")
```

---

## 5. Setting Up LLM Backends

### Option A: Google Gemini API (Cloud)

1. Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).
2. Export your key in your terminal:
   ```bash
   export GEMINI_API_KEY="AIzaSyYourActualKeyHere..."
   ```
3. Run the LLM example:
   ```bash
   python3 examples/04_llm_code_generation.py
   ```

---

### Option B: Ollama (100% Local, Offline & Free)

To run entirely offline without third-party cloud APIs, install Ollama on your server or workstation.

#### 1. Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

#### 2. Download the Recommended Model

We recommend **`qwen2.5-coder:7b`** (state-of-the-art C++/CUDA code synthesis that easily fits within 6 GB of VRAM):

```bash
ollama pull qwen2.5-coder:7b
```

#### 3. Enable Remote Access (Optional, for Headless Servers)

If Ollama is installed on a remote server and you want to connect to it from other machines:

```bash
sudo systemctl edit ollama.service
```

Add the following lines:

```ini
[Service]
Environment="OLLAMA_HOST=0.0.0.0"
Environment="OLLAMA_ORIGINS=*"
```

Save, exit, and restart Ollama:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

#### 4. Run GPUHive with Ollama

```bash
# Point GPUHive to Ollama
export GPUHIVE_LLM_PROVIDER="ollama"

# (Optional: specify remote server IP if running across a network)
# export GPUHIVE_OLLAMA_BASE_URL="http://192.168.1.100:11434/v1"

python3 examples/04_llm_code_generation.py
```

---

## 6. Managing the SHA-256 Binary Cache

GPUHive automatically caches compiled `.so` binaries in `~/.cache/gpuhive/binaries/` and `~/.cache/gpuhive/jit_builds/`.

### Inspect Cache

View cached binaries and hit rates:

```bash
python3 -m gpuhive_runtime cache
```

### Clear Cache

To force recompilation of all kernels:

```bash
rm -rf ~/.cache/gpuhive/*
```

---

## 7. Troubleshooting & FAQ

### Q: `pytest: command not found`

Run `source .venv/bin/activate` or run via `.venv/bin/pytest`.

### Q: `libgpuhive_exec.so not found`

Compile the C++ execution engine by running:

```bash
bash gpuhive-runtime/scripts/build_runtime.sh
```

### Q: Does GPUHive require multiple GPUs to run?

**No.** GPUHive operates seamlessly on:

- Single-GPU laptops (e.g. RTX 4070 Ti SUPER).
- Multi-GPU servers (e.g. 4x A100 / 8x H100).
- Pure CPU workstations (using the multithreaded CPU stream simulator).

### Q: How does GPUHive ensure generated code is safe?

All generated code passes through **Security Gate 2** before compilation. Gate 2 parses the C++ AST to verify that:

1. No prohibited system calls (`system()`, `fork()`, `execve()`, `kill()`) are present.
2. No dangerous POSIX socket or file descriptor operations are performed.
3. Thread block dimensions and array bounds conform to the allocated partition ranges.

---

## 8. Multi-Node Distributed Cluster Setup (Fleet Execution)

GPUHive natively supports distributed execution across multiple networked servers (e.g. `gpuhive1`, `gpuhive2`, `gpuhive3`).

### Step 1: Launch Worker Daemons on Remote Servers
On each remote worker machine (e.g. `10.8.100.16` and `10.8.100.17`), start the GPUHive worker daemon:
```bash
gpuhive worker --host 0.0.0.0 --port 8765
```

### Step 2: Configure Fleet on the Coordinator Node
On the coordinator head node (e.g. `10.8.100.15`), cluster nodes are configured automatically via `cluster.yaml` or `.env`:
```bash
# Option A: Edit cluster.yaml directly, or copy .env.example to .env
cp .env.example .env

# Option B: Or export nodes dynamically via environment variable
export GPUHIVE_NODES="10.8.100.15:8765,10.8.100.16:8765,10.8.100.17:8765"
```


### Step 3: Verify Cluster Fleet Status
Query all fleet nodes and their GPUs:
```bash
gpuhive cluster status
```
Output:
```text
==================================================================
                GPUHive Multi-Node Fleet Status                   
==================================================================
Node       Host Address           Status     Ping       GPUs
------------------------------------------------------------------
gpuhive1   10.8.100.15:8765       ONLINE     0.1 ms     NVIDIA RTX 4070 (16376MB)
gpuhive2   10.8.100.16:8765       ONLINE     1.2 ms     NVIDIA RTX 4070 (16376MB)
gpuhive3   10.8.100.17:8765       ONLINE     1.4 ms     NVIDIA RTX 4070 (16376MB)
==================================================================
[+] Total Active Cluster Nodes: 3/3 | Total Fleet GPUs: 3
```

### Step 4: Run Workloads Across the Multi-Node Fleet
Now simply run any workload or example:
```bash
python3 examples/01_standard_workload_gemm.py
```
GPUHive's RL Decision Plane partitions the workload across all 3 nodes, streams the slices concurrently over high-speed binary RPC, and merges the final outputs seamlessly!
