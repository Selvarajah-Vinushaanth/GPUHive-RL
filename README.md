




















# GPUHive (RL-Split): Intelligent Reinforcement Learning Agent for Multi-GPU Scheduling

**Final Year Project***Department of Computer Science & Engineering, University of Moratuwa***Supervisor**: Dr. Adeesha Wijayasiri**Team GPUHive**:

- Vinushaanth S. (220668B)
- Parishith R. (220444K)
- Sukithan T. (220625R)
- Kajaluxan S. (220297K)

---

## 1. Project Architecture & Repository Scope

GPUHive (RL-Split) is an intelligent runtime abstraction layer for transparent multi-GPU CUDA execution. It dynamically partitions compute tasks across heterogeneous GPUs and non-uniform communication topologies.

The system enforces a **strict separation of concerns** across three decoupled planes:

```
+-------------------------------------------------------------------------+
|                  APPLICATION LAYER (Unmodified CUDA code)               |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|               DECISION PLANE (THIS REPOSITORY - Phase 1)                |
|  - Task Information Extractor (TaskSpec -> TaskDescriptor)              |
|  - GPU Telemetry Monitor (NVML hardware reader / CPU simulator)         |
|  - Gate 1 Security & Feasibility Validator                              |
|  - Calibrated Execution Cost Model (Equation 1)                         |
|  - Gymnasium Environment & Dirichlet PPO Scheduling Agent               |
|  - Reference Baselines & Table 4 Evaluation Suite                       |
+-------------------------------------------------------------------------+
                                    |
                                    v
                 [ Declarative Decision-Parameter Contract ]
                (selected_gpus, ratios, chunk, block, mode,
                 comm_path, canonical SHA-256 config_hash)
                                    |
                                    v
+-------------------------------------------------------------------------+
|                CODE GENERATION PLANE (Phase 2 - Other Repo)             |
|  - LLM Code Generation Layer (Gemini / Llama)                           |
|  - Gate 2 Code Security & Integrity Gate                                |
|  - Compiled Binary Cache (keyed on config_hash)                         |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                   EXECUTION PLANE (Phase 2 - Other Repo)                |
|  - Hidden CUDA / NCCL Execution Runtime                                 |
|  - Streams, Memory Allocations, P2P / Staged Transfers, Reductions      |
+-------------------------------------------------------------------------+
```

### Why this repository is separate

The RL policy is a **pure mathematical function** mapping `(SystemState, FeasibilityMask) -> DecisionParams`. It consumes live hardware telemetry and task descriptors, emitting a declarative JSON/struct configuration. It **never issues a CUDA call** and **never writes source code**. This ensures the RL scheduler can be trained, evaluated, versioned, and transferred independently of the code synthesis and execution engines.

---

## 2. Quickstart (Current Non-GPU Laptop)

This repository is self-contained. It can be developed, tested, and pretrained immediately on a laptop with no NVIDIA GPUs using the CPU-vectorized cost model.

### 2.1 Activate Virtual Environment

```bash
source .venv/bin/activate
```

### 2.2 Verify Environment Status

```bash
gpuhive doctor
```

*Output demonstrates simulated hardware profiles (e.g. `hetero-4`, `uni-server-2gpu`), memory capacities, and interconnect bandwidth matrices.*

### 2.3 Run the Test Suite

All 21 unit tests verify contract integrity, cost model calculations, action masking, PPO loss gradients, and baseline behaviors:

```bash
pytest tests/ -v
```

### 2.4 Verify Sub-Millisecond Decision Latency

The proposal specifies that inference must execute in under 1 ms:

```bash
python scripts/benchmark_latency.py
```

*Achieves ~0.48 ms mean latency across 1,000 complete decision cycles.*

### 2.5 Run Pretraining on Cost Model (CPU)

Executes Stage 1 (Behaviour Cloning warm-start) and Stage 2 (PPO pretraining on CPU):

```bash
python scripts/train_agent.py --steps 20000 --machine hetero-4 --run-name rl-split-v1
```

### 2.6 Evaluate Against All 7 Baselines (Table 4)

Compares the RL agent against Best Single GPU, Equal Split, Capability-Proportional, Offline Regression, Dynamic Work-Stealing, and Exhaustive Optimum:

```bash
python scripts/evaluate_all.py --quick
```

*Outputs Table 4 with 95% confidence intervals, speedups, and Wilcoxon signed-rank significance tests.*

---

## 3. Transitioning to your GPU Laptop

When ready to test on a physical multi-GPU workstation or laptop:

1. **Clone or copy this folder** to your GPU laptop.
2. **Run the automated hardware setup script**:
   ```bash
   ./scripts/test_on_gpu_machine.sh
   ```

### What happens on the GPU machine:

- **Automatic NVML Detection**: Detects installed NVIDIA GPUs, clock speeds, and free VRAM via `nvidia-ml-py`.
- **Interconnect Topology Measurement**: Probes pairwise peer-to-peer transfer bandwidth ($B_{ij}$) over NVLink and PCIe.
- **Hardware Characterisation**: Automatically runs a characterisation sweep to measure real effective throughput $\hat{\theta}_i(T)$ across the 5 workload classes.
- **Stage 3 Fine-Tuning**: Launches fine-tuning with a calibrated learning rate directly against hardware execution times.

---

## 4. Key Components & Implementation Mapping

| Proposal Component                                 | Code Module                                   | Description                                                                                                                                          |
| :------------------------------------------------- | :-------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Decision Contract (Sec. 3.6.1, Fig. 7)**   | `gpuhive.core.contract`                     | Declarative`DecisionParams` object, well-formedness validation, SHA-256 canonical hashing.                                                         |
| **Cost Model (Sec. 2.3, Eq. 1)**             | `gpuhive.costmodel.model`                   | Analytical completion time simulator: compute, replicated transfers, chunked overlap ($k > 1$), halo exchange, and OOM.                            |
| **Gymnasium Environment (Sec. 3.5.1)**       | `gpuhive.env.scheduling_env`                | 298-dimensional state vector ($s_t = (q_t, D_t, B_t)$), compound action space $(z, w, k, e, c)$, action masking.                                 |
| **Reward Design (Sec. 3.5.4, Eq. 2)**        | `gpuhive.env.reward`                        | $r_t = \lambda_1 R_{\text{speed}} - \lambda_2 R_{\text{comm}} - \lambda_3 R_{\text{idle}} - \lambda_4 R_{\text{reg}} - \lambda_5 R_{\text{fail}}$. |
| **PPO Policy (Sec. 3.5.3 & 3.5.5)**          | `gpuhive.agent.nets`, `gpuhive.agent.ppo` | ActorCritic with Dirichlet continuous ratio head, discrete masked heads, clipped surrogate objective.                                                |
| **Gate 1 Validator (Sec. 3.3, Gate 1)**      | `gpuhive.security.validator`                | Independent recheck of GPU IDs, memory bounds, workload ratios, and communication paths.                                                             |
| **Comparison Baselines (Sec. 3.9.3)**        | `gpuhive.baselines.*`                       | Best Single GPU, Equal Partition, Proportional Split, Offline Regression, Dynamic Scheduling, Exhaustive Optimum.                                    |
| **Evaluation Harness (Sec. 3.9.2, Table 4)** | `gpuhive.eval.harness`                      | Multi-workload benchmarking across 3 load levels with bootstrap 95% CI and non-parametric tests.                                                     |

---

## 5. Standalone Scripts Reference

- **`scripts/train_agent.py`**: Configurable 3-stage training pipeline (BC warm-start $\to$ Cost-model pretraining $\to$ Hardware fine-tuning).
- **`scripts/evaluate_all.py`**: Full comparative evaluation producing Table 4 metrics and statistical significance reports.
- **`scripts/benchmark_latency.py`**: Benchmark verifying sub-millisecond decision latency constraint.
- **`scripts/test_on_gpu_machine.sh`**: One-command initialization and hardware testing for the GPU laptop.

---

## 6. Project Structure

```
├── pyproject.toml              # Package definition
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation
├── scripts/
│   ├── train_agent.py          # Standalone training script
│   ├── evaluate_all.py         # Table 4 baseline comparison script
│   ├── benchmark_latency.py    # Latency verification benchmark (< 1 ms)
│   └── test_on_gpu_machine.sh  # Launch script for GPU machine
├── src/
│   ├── gpuhive/
│   │   ├── agent/              # PPO, ActorCritic, Dirichlet head, Warm-start
│   │   ├── baselines/          # 7 Baseline policies (Single, Equal, Prop, etc.)
│   │   ├── cli/                # Command-line interface (`gpuhive`)
│   │   ├── core/               # DecisionParams contract, State, TaskSpec
│   │   ├── costmodel/          # Equation 1 execution time model & optimum
│   │   ├── env/                # Gymnasium SchedulingEnv & Reward Eq. 2
│   │   ├── eval/               # Table 4 metrics, bootstrap CI & Wilcoxon tests
│   │   ├── security/           # Gate 1 Validator & Feasibility Masker
│   │   └── telemetry/          # NVML hardware reader & simulated profiles
│   └── gpuhive_workloads/      # 5 Workloads: MatMul, Conv2D, Stencil, Reduce, Infer
└── tests/
    ├── test_contract.py        # Contract validation & hashing tests
    ├── test_costmodel.py       # Cost model & overlap equations tests
    ├── test_masking.py         # Feasibility masking tests
    ├── test_ppo.py             # Policy forward pass & training loop tests
    ├── test_validator.py       # Gate 1 Security Validator tests
    └── test_baselines.py       # Comparison baseline policies tests
```
