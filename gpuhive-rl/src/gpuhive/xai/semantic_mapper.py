"""Semantic mapping and feature metadata for the 298-dimensional observation vector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
from gpuhive.core.enums import DeviceClass, KernelClass, Merge, MAX_DEVICES
from gpuhive.xai.schema import SemanticGroup


@dataclass(frozen=True)
class FeatureMeta:
    index: int
    name: str
    display_name: str
    group: SemanticGroup
    description: str


class StateSemanticMapper:
    """Provides human-readable labels, groups, and semantic context for observation indices."""

    def __init__(self):
        self.features: List[FeatureMeta] = self._build_feature_table()
        self.index_map: Dict[int, FeatureMeta] = {f.index: f for f in self.features}

    def get(self, index: int) -> FeatureMeta:
        if index in self.index_map:
            return self.index_map[index]
        return FeatureMeta(
            index=index,
            name=f"feature_{index}",
            display_name=f"State Feature {index}",
            group=SemanticGroup.GLOBAL_HETEROGENEITY,
            description="Unindexed feature dimension",
        )

    def _build_feature_table(self) -> List[FeatureMeta]:
        table: List[FeatureMeta] = []
        idx = 0

        # ---- Task Features (20 dimensions) ----
        task_scalars = [
            ("task_log_work", "Task Work Volume (log FLOPs)", "Computational complexity / total operation count"),
            ("task_log_bytes", "Task I/O Volume (log Bytes)", "Total data to transfer (H2D and D2H)"),
            ("task_log_mem", "Task Memory Footprint (log Bytes)", "Working memory buffer required by task"),
            ("task_log_intensity", "Arithmetic Intensity (FLOP/Byte)", "Compute-to-communication ratio"),
            ("task_divisible", "Workload Divisibility", "Whether task domain is partitionable across GPUs"),
            ("task_split_extent", "Partition Extent Units", "Number of divisible slices along primary axis"),
            ("task_iterations", "Iterative Step Count", "Number of iterative steps (e.g. stencil sweeps)"),
            ("task_history_conf", "Characterisation History Confidence", "Reliability score of prior telemetry profile"),
        ]
        for name, dname, desc in task_scalars:
            table.append(FeatureMeta(idx, name, dname, SemanticGroup.TASK_COMPLEXITY, desc))
            idx += 1

        for kc in KernelClass:
            table.append(FeatureMeta(
                idx, f"is_kernel_{kc.value}", f"Kernel Class: {kc.name}",
                SemanticGroup.TASK_COMPLEXITY, f"Workload is of type {kc.value}"
            ))
            idx += 1

        for mg in Merge:
            table.append(FeatureMeta(
                idx, f"merge_op_{mg.value}", f"Merge Operator: {mg.name}",
                SemanticGroup.TASK_COMPLEXITY, f"Partial results combine using {mg.value}"
            ))
            idx += 1

        # ---- Per-Device Features (8 * 18 = 144 dimensions) ----
        for slot in range(MAX_DEVICES):
            dev_scalars = [
                (f"gpu{slot}_presence", f"GPU {slot} Presence", SemanticGroup.DEVICE_CAPACITY, "Device exists in topology"),
                (f"gpu{slot}_available", f"GPU {slot} Available", SemanticGroup.DEVICE_CAPACITY, "Device is online and usable"),
                (f"gpu{slot}_peak_tflops", f"GPU {slot} Peak TFLOPs", SemanticGroup.DEVICE_CAPACITY, "Theoretical FP32 peak throughput"),
                (f"gpu{slot}_mem_bw", f"GPU {slot} Memory Bandwidth", SemanticGroup.DEVICE_CAPACITY, "High-bandwidth VRAM bus speed"),
                (f"gpu{slot}_total_mem", f"GPU {slot} Total VRAM", SemanticGroup.DEVICE_CAPACITY, "Total device physical memory"),
                (f"gpu{slot}_free_mem", f"GPU {slot} Free VRAM", SemanticGroup.LIVE_OCCUPANCY, "Available unallocated VRAM"),
                (f"gpu{slot}_free_mem_fraction", f"GPU {slot} Free VRAM %", SemanticGroup.LIVE_OCCUPANCY, "Percentage of memory unallocated"),
                (f"gpu{slot}_utilisation", f"GPU {slot} Utilization %", SemanticGroup.LIVE_OCCUPANCY, "Live compute utilization from NVML"),
                (f"gpu{slot}_resident_procs", f"GPU {slot} Background Procs", SemanticGroup.LIVE_OCCUPANCY, "Competing processes on GPU"),
                (f"gpu{slot}_throughput_hint", f"GPU {slot} Measured Throughput", SemanticGroup.DEVICE_CAPACITY, "Empirical throughput profile"),
                (f"gpu{slot}_h2d_bw", f"GPU {slot} PCIe/H2D Ingestion BW", SemanticGroup.INTERCONNECT_TOPOLOGY, "Host-to-device PCIe transfer speed"),
                (f"gpu{slot}_can_fit_solo", f"GPU {slot} Solo Fit Capability", SemanticGroup.DEVICE_CAPACITY, "Whether whole task fits in device VRAM"),
            ]
            for name, dname, grp, desc in dev_scalars:
                table.append(FeatureMeta(idx, name, dname, grp, desc))
                idx += 1

            for dc in DeviceClass:
                table.append(FeatureMeta(
                    idx, f"gpu{slot}_class_{dc.value}", f"GPU {slot} Tier: {dc.name}",
                    SemanticGroup.DEVICE_CAPACITY, f"GPU {slot} is hardware class {dc.value}"
                ))
                idx += 1

        # ---- Interconnect Bandwidth (64 dimensions) ----
        for src in range(MAX_DEVICES):
            for dst in range(MAX_DEVICES):
                table.append(FeatureMeta(
                    idx, f"interconnect_bw_gpu{src}_to_gpu{dst}",
                    f"Link BW GPU{src} -> GPU{dst}",
                    SemanticGroup.INTERCONNECT_TOPOLOGY,
                    f"Point-to-point interconnect throughput between GPU {src} and GPU {dst}"
                ))
                idx += 1

        # ---- Direct P2P Access Matrix (64 dimensions) ----
        for src in range(MAX_DEVICES):
            for dst in range(MAX_DEVICES):
                table.append(FeatureMeta(
                    idx, f"p2p_direct_gpu{src}_to_gpu{dst}",
                    f"P2P Link GPU{src} -> GPU{dst}",
                    SemanticGroup.INTERCONNECT_TOPOLOGY,
                    f"Direct peer-to-peer CUDA memory access supported between GPU {src} and GPU {dst}"
                ))
                idx += 1

        # ---- Global Fleet Context (6 dimensions) ----
        global_scalars = [
            ("global_device_count", "Cluster GPU Count", SemanticGroup.GLOBAL_HETEROGENEITY, "Total registered GPUs"),
            ("global_available_ratio", "Available GPU Ratio", SemanticGroup.GLOBAL_HETEROGENEITY, "Fraction of healthy GPUs"),
            ("global_node_count", "Cluster Node Count", SemanticGroup.GLOBAL_HETEROGENEITY, "Physical node count in cluster"),
            ("global_heterogeneity_spread", "Fleet Heterogeneity Spread", SemanticGroup.GLOBAL_HETEROGENEITY, "Load-adjusted standard deviation / mean"),
            ("global_any_can_fit_solo", "Single GPU Fit Feasibility", SemanticGroup.GLOBAL_HETEROGENEITY, "Whether any single GPU can host entire workload"),
            ("global_host_memory", "Host RAM Capacity", SemanticGroup.GLOBAL_HETEROGENEITY, "Available CPU host pinned memory"),
        ]
        for name, dname, grp, desc in global_scalars:
            table.append(FeatureMeta(idx, name, dname, grp, desc))
            idx += 1

        return table
