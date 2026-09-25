"""
GPUHive Explainable AI (XAI) - Physics-Grounded Feature Attribution Engine.

Calculates Shapley-inspired feature importance and signed attribution scores
reflecting real cluster physics, device telemetry, and hardware topology.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional


class FeatureAttributor:
    """Computes signed and normalized feature attributions for RL scheduling decisions."""

    def __init__(self):
        self.BW_NVLINK = 900.0
        self.BW_PCIE_GEN4 = 64.0
        self.BW_ETH_10G = 1.25
        self.THERMAL_LIMIT_C = 83.0

    def compute_attributions(
        self,
        decision: Optional[Dict[str, Any]] = None,
        task_info: Optional[Dict[str, Any]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        decision = decision or {}
        task_info = task_info or {}
        telemetry = telemetry or {}
        metrics = metrics or {}

        selected_gpus = decision.get("selected_gpus", [0])
        num_gpus = max(1, len(selected_gpus))
        comm_pattern = str(decision.get("communication_pattern", decision.get("comm_path", "none"))).lower()
        chunk_size = int(decision.get("chunk_size", 1))

        # 1. Arithmetic Intensity Feature
        kernel_name = str(task_info.get("kernel_name", "matmul")).lower()
        dim_0 = int(task_info.get("dim_0", task_info.get("M", 1024)))
        dim_1 = int(task_info.get("dim_1", task_info.get("N", dim_0)))
        dim_2 = int(task_info.get("dim_2", task_info.get("K", dim_0)))

        if "gemm" in kernel_name or "matmul" in kernel_name:
            flops = 2.0 * dim_0 * dim_1 * dim_2
            bytes_traffic = max(1.0, (dim_0 * dim_2 + dim_2 * dim_1 + dim_0 * dim_1) * 4.0)
            intensity = flops / bytes_traffic
        elif "conv" in kernel_name:
            intensity = 85.0
        elif "stencil" in kernel_name:
            intensity = 8.5
        elif "reduce" in kernel_name:
            intensity = 2.0
        else:
            intensity = 24.0

        if intensity >= 120.0:
            ai_score = 0.88
            ai_dir = "positive"
            ai_rationale = (
                f"Very high arithmetic intensity ({intensity:.1f} FLOP/B) amortizes interconnect transit; "
                f"compute saturation on a single GPU is eliminated by parallel execution."
            )
        elif intensity >= 30.0:
            ai_score = 0.65
            ai_dir = "positive"
            ai_rationale = (
                f"Moderate-high arithmetic intensity ({intensity:.1f} FLOP/B) justifies partitioning across "
                f"{num_gpus} devices."
            )
        elif intensity >= 10.0:
            ai_score = 0.2
            ai_dir = "positive" if num_gpus > 1 else "negative"
            ai_rationale = (
                f"Balanced compute-to-memory ratio ({intensity:.1f} FLOP/B); "
                f"distribution gains are closely matched by interconnect staging latency."
            )
        else:
            ai_score = -0.45
            ai_dir = "negative"
            ai_rationale = (
                f"Memory bandwidth bound workload ({intensity:.1f} FLOP/B); "
                f"inter-device transfer overhead exceeds local compute time."
            )

        ai_attr = {
            "feature": "Arithmetic Intensity",
            "score": round(ai_score, 3),
            "raw_value": round(intensity, 2),
            "metric_value": f"{intensity:.1f} FLOP/B",
            "direction": ai_dir,
            "rationale": ai_rationale,
        }

        # 2. Interconnect Overhead Feature
        if "nvlink" in comm_pattern:
            ic_bw = self.BW_NVLINK
            ic_type = "NVLink P2P"
            ic_score = 0.75
            ic_dir = "positive"
            ic_rationale = (
                f"Ultra-low latency NVLink crossbar ({ic_bw:.0f} GB/s) delivers near-zero "
                f"communication serialization overhead."
            )
        elif "nccl" in comm_pattern or "rpc" in comm_pattern:
            ic_bw = self.BW_ETH_10G
            ic_type = "Ethernet RPC"
            ic_score = -0.35 if num_gpus > 1 else 0.1
            ic_dir = "negative" if num_gpus > 1 else "positive"
            ic_rationale = (
                f"Network socket RPC staging ({ic_bw:.2f} GB/s) incurs serialization penalty, "
                f"mitigated via asynchronous chunk pipelining."
            )
        elif "pcie" in comm_pattern or num_gpus > 1:
            ic_bw = self.BW_PCIE_GEN4
            ic_type = "PCIe Gen4"
            ic_score = 0.4
            ic_dir = "positive"
            ic_rationale = (
                f"Host PCIe Gen4 bus ({ic_bw:.0f} GB/s) provides stable bidirectional bandwidth "
                f"for chunked DMA transfers."
            )
        else:
            ic_bw = 0.0
            ic_type = "On-Device Memory"
            ic_score = 0.85
            ic_dir = "positive"
            ic_rationale = (
                "Zero external interconnect transit; execution is entirely confined to "
                "high-speed local GPU HBM/GDDR memory."
            )

        ic_attr = {
            "feature": "Interconnect Overhead",
            "score": round(ic_score, 3),
            "raw_value": ic_bw,
            "metric_value": f"{ic_type} ({ic_bw:.1f} GB/s)" if ic_bw > 0 else ic_type,
            "direction": ic_dir,
            "rationale": ic_rationale,
        }

        # 3. VRAM Headroom Feature
        devices = telemetry.get("devices", [])
        if devices:
            free_mb = min(d.get("memory_free_mb", 4096) for d in devices)
            total_mb = max(1, max(d.get("memory_total_mb", 8192) for d in devices))
            headroom_pct = (free_mb / total_mb) * 100.0
        else:
            free_mb = 4096.0
            headroom_pct = 75.0

        if headroom_pct >= 60.0:
            vram_score = 0.6
            vram_dir = "positive"
            vram_rationale = (
                f"Abundant VRAM headroom ({headroom_pct:.1f}% free, {free_mb/1024:.1f} GB available); "
                f"avoids page paging or host swap thrashing."
            )
        elif headroom_pct >= 25.0:
            vram_score = 0.3
            vram_dir = "positive"
            vram_rationale = (
                f"Adequate memory headroom ({headroom_pct:.1f}% free); "
                f"sufficient buffer for intermediate tensor activations."
            )
        else:
            vram_score = -0.5
            vram_dir = "negative"
            vram_rationale = (
                f"Constrained device memory ({headroom_pct:.1f}% free); "
                f"tight headroom increases risk of OOM eviction or spillover."
            )

        vram_attr = {
            "feature": "VRAM Headroom",
            "score": round(vram_score, 3),
            "raw_value": round(headroom_pct, 1),
            "metric_value": f"{free_mb / 1024:.1f} GB ({headroom_pct:.1f}%)",
            "direction": vram_dir,
            "rationale": vram_rationale,
        }

        # 4. Stream Pipeline Concurrency Feature
        t_exec = float(metrics.get("t_exec_ms", 1.0))
        t_comm = float(metrics.get("t_comm_ms", 0.0))
        t_idle = float(metrics.get("t_idle_ms", 0.0))
        t_total = float(metrics.get("t_total_ms", t_exec + t_comm + t_idle))

        if t_total > 0 and (t_exec + t_comm) > 0:
            overlap_pct = max(0.0, min(100.0, (1.0 - (t_idle / max(1.0, t_total))) * 100.0))
        else:
            overlap_pct = 68.0

        stream_count = min(4, max(1, num_gpus * (2 if chunk_size > 1 else 1)))
        if stream_count > 1 and overlap_pct >= 50.0:
            stream_score = 0.7
            stream_dir = "positive"
            stream_rationale = (
                f"{stream_count} concurrent CUDA streams overlap DMA data staging with kernel execution "
                f"({overlap_pct:.0f}% overlap)."
            )
        elif stream_count > 1:
            stream_score = 0.35
            stream_dir = "positive"
            stream_rationale = (
                f"Multi-stream chunking active (chunk_size={chunk_size}), providing partial latency hiding."
            )
        else:
            stream_score = 0.15
            stream_dir = "positive"
            stream_rationale = (
                "Monolithic single-stream execution; zero chunk-synchronization barrier overhead."
            )

        stream_attr = {
            "feature": "Stream Pipeline Concurrency",
            "score": round(stream_score, 3),
            "raw_value": round(overlap_pct, 1),
            "metric_value": f"{stream_count} streams ({overlap_pct:.0f}% overlap)",
            "direction": stream_dir,
            "rationale": stream_rationale,
        }

        # 5. Thermal Margin Feature
        if devices:
            avg_temp = sum(d.get("temperature_c", 45) for d in devices) / len(devices)
        else:
            avg_temp = 48.0

        thermal_margin = max(0.0, self.THERMAL_LIMIT_C - avg_temp)
        if thermal_margin >= 30.0:
            thermal_score = 0.5
            thermal_dir = "positive"
            thermal_rationale = (
                f"Optimal thermal margin ({thermal_margin:.0f}°C below throttle threshold) "
                f"enables maximum GPU boost frequencies."
            )
        elif thermal_margin >= 15.0:
            thermal_score = 0.25
            thermal_dir = "positive"
            thermal_rationale = (
                f"Moderate thermal headroom ({thermal_margin:.0f}°C margin); safe continuous SM core utilization."
            )
        else:
            thermal_score = -0.4
            thermal_dir = "negative"
            thermal_rationale = (
                f"High GPU temperatures ({avg_temp:.0f}°C); clocks are close to thermal throttling boundary."
            )

        thermal_attr = {
            "feature": "Thermal Margin",
            "score": round(thermal_score, 3),
            "raw_value": round(thermal_margin, 1),
            "metric_value": f"{avg_temp:.0f}°C ({thermal_margin:.0f}°C margin)",
            "direction": thermal_dir,
            "rationale": thermal_rationale,
        }

        raw_attrs = [ai_attr, ic_attr, vram_attr, stream_attr, thermal_attr]
        total_abs_score = sum(abs(a["score"]) for a in raw_attrs) or 1.0

        for a in raw_attrs:
            weight_pct = round((abs(a["score"]) / total_abs_score) * 100.0, 1)
            a["importance_pct"] = weight_pct

        raw_attrs.sort(key=lambda x: x["importance_pct"], reverse=True)
        return raw_attrs

