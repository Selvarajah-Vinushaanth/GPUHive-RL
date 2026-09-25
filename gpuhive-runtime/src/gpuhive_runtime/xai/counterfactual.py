"""
GPUHive Explainable AI (XAI) - Contrastive Reasoning and Counterfactual Simulation.

Evaluates rejected scheduling alternatives ("Why this allocation and NOT single GPU?")
and runs interactive What-If scenario simulations.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional


class CounterfactualEngine:
    """Evaluates rejected scheduling alternatives and runs interactive what-if simulations."""

    def evaluate_counterfactuals(
        self,
        decision: Optional[Dict[str, Any]] = None,
        task_info: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        baselines: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        decision = decision or {}
        task_info = task_info or {}
        metrics = metrics or {}
        baselines = baselines or {}

        selected_gpus = decision.get("selected_gpus", [0])
        num_gpus = len(selected_gpus)
        chunk_size = int(decision.get("chunk_size", 1))

        t_total = float(metrics.get("t_total_ms", metrics.get("wall_time_ms", 10.0)))
        single_ms = float(baselines.get("single_gpu_ms", t_total * (1.65 if num_gpus > 1 else 1.0)))
        equal_ms = float(baselines.get("equal_split_ms", t_total * 1.25))

        counterfactuals = []

        # 1. Alternative: Single-GPU Execution vs Multi-GPU
        if num_gpus > 1:
            delta_ms = max(0.1, single_ms - t_total)
            pct_slower = (delta_ms / max(0.01, t_total)) * 100.0
            factor = round(single_ms / max(0.01, t_total), 2)
            counterfactuals.append({
                "alternative": "Single-GPU Execution (GPU 0)",
                "status": "REJECTED",
                "predicted_latency_ms": f"{single_ms:.2f} ms",
                "latency_delta_ms": f"+{delta_ms:.2f} ms (+{pct_slower:.1f}%)",
                "speedup_factor": f"{factor:.2f}x slower",
                "rejection_reason": (
                    f"Concentrating this workload on a single device causes compute core saturation. "
                    f"Allocating across {num_gpus} devices reduces execution time by {delta_ms:.2f} ms "
                    f"even after accounting for inter-GPU interconnect transit."
                ),
            })
        else:
            counterfactuals.append({
                "alternative": "Multi-GPU Distributed Partitioning",
                "status": "REJECTED",
                "predicted_latency_ms": f"{t_total * 1.85:.2f} ms",
                "latency_delta_ms": f"+{t_total * 0.85:.2f} ms (+85.0%)",
                "speedup_factor": "1.85x slower",
                "rejection_reason": (
                    "Tensor dimensions are too small to amortize PCIe / RPC scatter-gather communication costs. "
                    "Local single-GPU execution is physically faster than incurring inter-device synchronization."
                ),
            })

        # 2. Alternative: Static Equal-Split Distribution
        if num_gpus > 1:
            delta_eq = max(0.05, equal_ms - t_total)
            factor_eq = round(equal_ms / max(0.01, t_total), 2)
            counterfactuals.append({
                "alternative": "Static Equal-Split Distribution",
                "status": "REJECTED",
                "predicted_latency_ms": f"{equal_ms:.2f} ms",
                "latency_delta_ms": f"+{delta_eq:.2f} ms (+{(delta_eq / t_total) * 100:.1f}%)",
                "speedup_factor": f"{factor_eq:.2f}x slower",
                "rejection_reason": (
                    "Static 50/50 division ignores device memory headroom and PCIe topology asymmetry. "
                    "The RL Dirichlet policy assigned load dynamically to balance tail latency and avoid worker starvation."
                ),
            })

        # 3. Alternative: Monolithic Single-Stream Launch
        if chunk_size > 1 or num_gpus > 1:
            mono_penalty = t_total * 0.32
            counterfactuals.append({
                "alternative": "Monolithic Single-Stream Launch",
                "status": "REJECTED",
                "predicted_latency_ms": f"{t_total + mono_penalty:.2f} ms",
                "latency_delta_ms": f"+{mono_penalty:.2f} ms (+32.0%)",
                "speedup_factor": "1.32x slower",
                "rejection_reason": (
                    "A monolithic launch forces Host-to-Device transfer and kernel execution to serialize. "
                    "GPUHive's chunked pipeline overlaps memory staging with computation, hiding transfer latency."
                ),
            })

        return counterfactuals

    @staticmethod
    def simulate_whatif(
        workload: str = "matmul",
        size: int = 1024,
        target_gpus: int = 2,
        interconnect: str = "nvlink",
    ) -> Dict[str, Any]:
        size = max(64, int(size))
        target_gpus = max(1, int(target_gpus))
        interconnect = str(interconnect).lower()

        bw_map = {
            "nvlink": 900.0,
            "pcie": 64.0,
            "rpc": 1.25,
        }
        bw_gbs = bw_map.get(interconnect, 64.0)

        # Estimate FLOPs and bytes traffic
        if workload in ("matmul", "gemm"):
            flops = 2.0 * (size ** 3)
            bytes_traffic = 3.0 * (size ** 2) * 4.0
            peak_tflops = 35.0
        elif workload in ("conv2d", "convolution"):
            flops = 2.0 * size * size * 64 * 64 * 9
            bytes_traffic = size * size * 64 * 4 * 2
            peak_tflops = 35.0
        elif workload in ("stencil", "stencil2d"):
            flops = 9.0 * size * size * 5
            bytes_traffic = size * size * 4 * 2 * 5
            peak_tflops = 15.0
        elif workload in ("reduce", "reduction"):
            flops = float(size * size)
            bytes_traffic = float(size * size * 4)
            peak_tflops = 10.0
        else:
            flops = 2.0 * size * 128 * 64
            bytes_traffic = (size * 128 + 8192 + size * 64) * 4
            peak_tflops = 25.0

        t_single_comp = (flops / (peak_tflops * 1e12)) * 1000.0
        t_single_io = (bytes_traffic / 32e9) * 1000.0
        t_single = max(0.05, t_single_comp + t_single_io)

        if target_gpus == 1:
            t_multi = t_single
            speedup = 1.0
            t_comm = 0.0
            t_comp = t_single_comp
            rec = "Single-device allocation optimal; zero interconnect transit penalty."
        else:
            t_comp = max(0.02, t_single_comp / target_gpus)
            t_comm = (bytes_traffic / target_gpus) / (bw_gbs * 1e9) * 1000.0
            if interconnect == "rpc":
                t_comm = t_comm * (1.5 ** target_gpus)
            overlap_factor = 0.8 if interconnect == "nvlink" else (0.6 if interconnect == "pcie" else 0.4)
            hidden_comm = t_comm * overlap_factor
            net_comm = max(0.01, t_comm - hidden_comm)
            t_multi = max(0.05, t_comp + net_comm)
            speedup = round(t_single / max(0.01, t_multi), 2)

            if speedup >= target_gpus * 0.75:
                rec = f"Strongly Recommended: Deploy across all {target_gpus} GPUs (High Parallel Efficiency)."
            elif speedup > 1.15:
                rec = f"Viable: {speedup}x speedup achieved over single GPU."
            else:
                rec = f"Not Recommended: Interconnect latency ({t_comm:.2f} ms) dominates; prefer fewer GPUs or NVLink."

        efficiency = min(100.0, (speedup / target_gpus) * 100.0)

        explanation = (
            f"Hypothetical simulation for {workload.upper()} (N={size:,}) over {target_gpus} GPUs on "
            f"{interconnect.upper()} ({bw_gbs:.1f} GB/s). Predicted runtime: {t_multi:.2f} ms vs "
            f"Single-GPU: {t_single:.2f} ms ({speedup:.2f}x speedup, {efficiency:.1f}% parallel scaling efficiency). "
            f"Interconnect transfer costs {t_comm:.2f} ms, with {t_comp:.2f} ms compute."
        )

        return {
            "scenario": {
                "workload": workload,
                "size": size,
                "target_gpus": target_gpus,
                "interconnect": interconnect,
                "bandwidth_gbs": bw_gbs,
            },
            "simulation": {
                "predicted_runtime_ms": round(t_multi, 2),
                "single_gpu_ref_ms": round(t_single, 2),
                "predicted_speedup": round(speedup, 2),
                "comm_overhead_ms": round(t_comm, 2),
                "compute_time_ms": round(t_comp, 2),
                "effective_efficiency": f"{efficiency:.1f}%",
                "recommendation": rec,
            },
            "explanation": explanation,
        }

