"""Counterfactual and 'What-If' reasoning engine for GPUHive scheduling decisions."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from gpuhive.core import (
    CommPath,
    DecisionParams,
    ExecutionMode,
    FeasibilityMask,
    SystemState,
    TaskDescriptor,
    TaskSpec,
)
from gpuhive.core.device import DeviceState, InterconnectMatrix, SystemSnapshot
from gpuhive.costmodel import CostModel
from gpuhive.baselines import (
    EqualPolicy,
    ProportionalPolicy,
    DynamicPolicy,
)
from gpuhive.security import MaskBuilder
from gpuhive.xai.schema import CounterfactualAlternative


class CounterfactualEngine:
    """Generates baseline comparisons and simulates hypothetical 'What-If' hardware/task perturbations."""

    def __init__(self, cost_model: Optional[CostModel] = None):
        self.cost_model = cost_model or CostModel()
        self.mask_builder = MaskBuilder()

    def generate_baseline_alternatives(
        self,
        state: SystemState,
        mask: FeasibilityMask,
        chosen_params: DecisionParams,
    ) -> List[CounterfactualAlternative]:
        """Compares the chosen configuration against standard scheduling baselines."""
        alternatives: List[CounterfactualAlternative] = []
        chosen_ms = self.cost_model.predict(state, chosen_params, noise=False).total_ms

        # 1. Best Single GPU Baseline
        best_gpu, single_ms = self.cost_model.best_single_device_ms(state)
        single_params = DecisionParams.single_device(best_gpu)
        ratio = single_ms / max(1e-9, chosen_ms)
        diff_str = f"{ratio:.2f}x slower than chosen multi-GPU execution" if ratio > 1.0 else "faster than multi-GPU"
        alternatives.append(
            CounterfactualAlternative(
                name="Best Single GPU",
                description=f"Executes entire task on single fastest GPU (GPU {best_gpu})",
                predicted_ms=float(single_ms),
                speedup_vs_chosen=float(ratio),
                selected_gpus=[best_gpu],
                work_distribution=[1.0],
                chunk_size=1,
                comm_path="none",
                rationale=f"Avoids all inter-GPU data transfer and merge costs, but {diff_str}.",
            )
        )

        # 2. Equal Split Baseline
        try:
            eq_pol = EqualPolicy()
            eq_params = eq_pol.decide(state, mask)
            eq_ms = self.cost_model.predict(state, eq_params, noise=False).total_ms
            eq_ratio = eq_ms / max(1e-9, chosen_ms)
            alternatives.append(
                CounterfactualAlternative(
                    name="Equal Split",
                    description="Divides workload evenly across all available GPUs",
                    predicted_ms=float(eq_ms),
                    speedup_vs_chosen=float(eq_ratio),
                    selected_gpus=list(eq_params.selected_gpus),
                    work_distribution=list(eq_params.shares),
                    chunk_size=eq_params.chunk_size,
                    comm_path=eq_params.comm_path.value,
                    rationale=f"Uniform partitioning ignores device compute asymmetries, resulting in {eq_ratio:.2f}x relative execution time.",
                )
            )
        except Exception:
            pass

        # 3. Proportional Split Baseline
        try:
            prop_pol = ProportionalPolicy()
            prop_params = prop_pol.decide(state, mask)
            prop_ms = self.cost_model.predict(state, prop_params, noise=False).total_ms
            prop_ratio = prop_ms / max(1e-9, chosen_ms)
            alternatives.append(
                CounterfactualAlternative(
                    name="Proportional Split",
                    description="Partitions strictly proportional to nominal peak TFLOPs",
                    predicted_ms=float(prop_ms),
                    speedup_vs_chosen=float(prop_ratio),
                    selected_gpus=list(prop_params.selected_gpus),
                    work_distribution=list(prop_params.shares),
                    chunk_size=prop_params.chunk_size,
                    comm_path=prop_params.comm_path.value,
                    rationale="Static proportional splitting does not adapt chunk pipelining or live memory occupancy.",
                )
            )
        except Exception:
            pass

        # 4. Unpipelined (k=1) Variant of Chosen Action
        if chosen_params.chunk_size > 1:
            unpiped = DecisionParams.from_arrays(
                selected_gpus=chosen_params.selected_gpus,
                shares=chosen_params.shares,
                chunk_size=1,
                block_size=chosen_params.block_size,
                execution_mode=ExecutionMode.DATA_PARALLEL,
                comm_path=chosen_params.comm_path,
                policy_version="counterfactual",
                source="counterfactual",
            )
            unpiped_ms = self.cost_model.predict(state, unpiped, noise=False).total_ms
            unpiped_ratio = unpiped_ms / max(1e-9, chosen_ms)
            alternatives.append(
                CounterfactualAlternative(
                    name="Unpipelined (k=1)",
                    description="Same work split but executes sequentially without stream pipelining",
                    predicted_ms=float(unpiped_ms),
                    speedup_vs_chosen=float(unpiped_ratio),
                    selected_gpus=list(chosen_params.selected_gpus),
                    work_distribution=list(chosen_params.shares),
                    chunk_size=1,
                    comm_path=chosen_params.comm_path.value,
                    rationale=f"Incurs full sequential H2D/Compute latency. Chunked pipelining (k={chosen_params.chunk_size}) saves {unpiped_ms - chosen_ms:.2f} ms.",
                )
            )

        return alternatives

    def perturb_state(
        self,
        base_state: SystemState,
        overrides: Dict[str, Any],
    ) -> SystemState:
        """Constructs a modified SystemState based on hypothetical 'What-If' parameters."""
        new_devices: List[DeviceState] = []
        for dev in base_state.devices:
            dev_dict = dev.to_dict()
            dev_id = dev.index

            # Override utilization
            util_val = None
            if "gpu_utilization" in overrides:
                u_map = overrides["gpu_utilization"]
                if dev_id in u_map:
                    util_val = u_map[dev_id]
                elif str(dev_id) in u_map:
                    util_val = u_map[str(dev_id)]
            elif f"gpu{dev_id}_util" in overrides:
                util_val = overrides[f"gpu{dev_id}_util"]

            if util_val is not None:
                dev_dict["utilisation"] = float(util_val)
                # When background load is simulated, adjust available VRAM accordingly
                dev_dict["free_mem_bytes"] = int(dev.total_mem_bytes * max(0.02, 1.0 - float(util_val)))
                dev_dict["resident_procs"] = max(1, int(float(util_val) * 8)) if float(util_val) > 0.2 else 0

            # Override free memory
            mem_val = None
            if "gpu_free_mem_gb" in overrides:
                m_map = overrides["gpu_free_mem_gb"]
                if dev_id in m_map:
                    mem_val = m_map[dev_id]
                elif str(dev_id) in m_map:
                    mem_val = m_map[str(dev_id)]
            elif f"gpu{dev_id}_free_gb" in overrides:
                mem_val = overrides[f"gpu{dev_id}_free_gb"]

            if mem_val is not None:
                dev_dict["free_mem_bytes"] = int(mem_val * 1e9)

            new_devices.append(DeviceState.from_dict(dev_dict))

        # Interconnect / P2P overrides
        ic_dict = base_state.interconnect.to_dict()
        if overrides.get("disable_p2p", False) or overrides.get("p2p") is False:
            if "p2p_capable" in ic_dict:
                ic_dict["p2p_capable"] = [[False for _ in row] for row in ic_dict["p2p_capable"]]
            if "link_type" in ic_dict:
                ic_dict["link_type"] = [["host" if x in ["nvlink", "p2p"] else x for x in row] for row in ic_dict["link_type"]]
            if "p2p_matrix" in ic_dict:
                ic_dict["p2p_matrix"] = {k: False for k in ic_dict["p2p_matrix"]}
        if overrides.get("disable_nvlink", False) or overrides.get("nvlink") is False:
            if "link_type" in ic_dict:
                ic_dict["link_type"] = [["pcie" if x == "nvlink" else x for x in row] for row in ic_dict["link_type"]]
            if "nvlink_matrix" in ic_dict:
                ic_dict["nvlink_matrix"] = {k: False for k in ic_dict["nvlink_matrix"]}

        new_snapshot = SystemSnapshot(
            devices=new_devices,
            interconnect=InterconnectMatrix.from_dict(ic_dict),
            timestamp=base_state.snapshot.timestamp,
            host_mem_bytes=base_state.snapshot.host_mem_bytes,
            nodes=base_state.snapshot.nodes,
            source=base_state.snapshot.source,
        )

        new_task = base_state.task
        if "task_work_scale" in overrides:
            scale = float(overrides["task_work_scale"])
            from dataclasses import replace
            new_task = replace(
                base_state.task,
                work=base_state.task.work * scale,
                data_bytes=int(base_state.task.data_bytes * scale),
                output_bytes=int(base_state.task.output_bytes * scale),
                memory_bytes=int(base_state.task.memory_bytes * scale),
            )

        return SystemState(
            task=new_task,
            snapshot=new_snapshot,
            ablate=base_state.ablate,
        )
