# 🐳 GPUHive Docker Guide

Run **GPUHive** anywhere with zero manual dependency setup using Docker.

This containerized environment bundles:
* **NVIDIA CUDA 12.4 Devel toolkit** with `nvcc` and C++20 toolchains for on-the-fly JIT compilation.
* Both monorepo planes (`gpuhive-rl` and `gpuhive-runtime`).
* Both interactive Web Dashboards:
  * **Operations Dashboard & Terminal**: Port `8080`
  * **RL Training Studio**: Port `8081`
* **Dual Portability**: Automatically uses all physical GPUs via CUDA native mode when `--gpus all` is provided, or seamlessly falls back to the high-fidelity CPU Stream Simulator on machines without GPUs.

---

## 1. Prerequisites

### For Physical NVIDIA GPU Execution:
1. [Docker Engine](https://docs.docker.com/engine/install/) (v20.10+)
2. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (`nvidia-ctk`)
   ```bash
   # Quick check if your host Docker supports GPUs:
   docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
   ```

### For CPU-Only Machines / Development Laptops:
* Only standard Docker is required. No NVIDIA drivers or GPUs needed!

---

## 2. ⚡ 1-Command Quickstart with Docker Compose

To build the image and launch the full dashboard suite with all GPUs attached:

```bash
# Build and start GPUHive container
docker compose up -d

# View live logs
docker compose logs -f
```

Once running, open your browser:
* **Operations Dashboard:** [http://localhost:8080](http://localhost:8080)
* **RL Training Studio:** [http://localhost:8081](http://localhost:8081)

To stop the container:
```bash
docker compose down
```

---

## 3. 🛠️ Using the Docker CLI Directly

### Build the Image:
```bash
docker build -t gpuhive:latest .
```

### Run on Physical Multi-GPU Servers (`--gpus all`):
```bash
# Launch interactive dashboard on port 8080
docker run -d \
  --name gpuhive \
  --gpus all \
  -p 8080:8080 \
  -p 8081:8081 \
  -v gpuhive-cache:/root/.cache/gpuhive \
  gpuhive:latest
```

### Run on Machines Without a GPU (CPU Simulation Mode):
Omit the `--gpus` flag. GPUHive will detect that no GPU is passed and automatically route all execution through its C++20 stream simulator:
```bash
docker run -d \
  --name gpuhive \
  -p 8080:8080 \
  -p 8081:8081 \
  gpuhive:latest
```

---

## 4. 🧪 Running Tests & Examples in Docker

### Run All 53 Unit Tests:
```bash
docker run --rm gpuhive:latest test
```

### Run Hardware Diagnostic Doctor:
```bash
docker run --rm --gpus all gpuhive:latest doctor
```

### Run a Specific Example:
```bash
# Example 1: Standard GEMM workload
docker run --rm --gpus all gpuhive:latest python3 examples/01_standard_workload_gemm.py

# Example 2: Custom C++/CUDA kernel submission
docker run --rm --gpus all gpuhive:latest python3 examples/02_custom_kernel.py

# Example 3: Inspecting RL Decision Contract
docker run --rm --gpus all gpuhive:latest python3 examples/03_inspect_rl_decision.py
```

### Open an Interactive Terminal Inside the Container:
```bash
docker run -it --rm --gpus all gpuhive:latest bash
```

---

## 5. 📂 Persistent Binary Cache

When GPUHive JIT-compiles custom kernels into `.so` shared libraries, it caches them in `/root/.cache/gpuhive`. 

By mounting a named Docker volume (`-v gpuhive-cache:/root/.cache/gpuhive`), your compiled binaries are preserved across container restarts, giving you instant sub-millisecond warm cache hits.

