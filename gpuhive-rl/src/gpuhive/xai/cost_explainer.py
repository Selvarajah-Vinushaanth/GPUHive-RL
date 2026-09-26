"""Cost model physics decomposition and overlap attribution under Equation (1)."""

from __future__ import annotations

from typing import Any, Optional
import numpy as np

from gpuhive.core import DecisionParams, SystemState
from gpuhive.costmodel import CostModel
from gpuhive.xai.schema import CostBreakdownXAI


class CostExplainer:
    """Decomposes the physics terms of Equation (1) to explain latency and overlap gains."""

    def __init__(self, cost_model: Optional[CostModel] = None):
        self.cost_model = cost_model or CostModel()

    def explain(self, state: SystemState, params: DecisionParams) -> CostBreakdownXAI:
        breakdown = self.cost_model.predict(state, params, noise=False)
        best_gpu_id, best_single_ms = self.cost_model.best_single_device_ms(state)

        # 1. Pipelining Overlap Gain
        # Sequential unpipelined baseline for same work allocation:
        unpipelined_compute = breakdown.compute_ms + breakdown.h2d_ms + breakdown.d2h_ms
        overlap_gain_ms = max(0.0, unpipelined_compute - breakdown.total_ms)

        # 2. Predicted Speedup
        speedup = best_single_ms / max(1e-9, breakdown.total_ms)

        # 3. Bottleneck Analysis
        terms = {
            "Compute Execution": breakdown.compute_ms,
            "Host-to-Device Transfer": breakdown.h2d_ms,
            "Device-to-Host Gathering": breakdown.d2h_ms,
            "Inter-GPU Merge Communication": breakdown.merge_ms,
            "Kernel Launch & Stream Sync": breakdown.sync_ms + breakdown.launch_ms,
        }
        bottleneck = max(terms.items(), key=lambda x: x[1])[0]

        crit_dev_idx = breakdown.critical_device
        crit_gpu = params.selected_gpus[crit_dev_idx] if (0 <= crit_dev_idx < len(params.selected_gpus)) else (params.selected_gpus[0] if params.selected_gpus else 0)

        return CostBreakdownXAI(
            total_ms=float(breakdown.total_ms),
            compute_ms=float(breakdown.compute_ms),
            h2d_ms=float(breakdown.h2d_ms),
            d2h_ms=float(breakdown.d2h_ms),
            merge_ms=float(breakdown.merge_ms),
            sync_ms=float(breakdown.sync_ms + breakdown.launch_ms),
            overlap_gain_ms=float(overlap_gain_ms),
            idle_ms=float(breakdown.idle_ms),
            best_single_gpu_id=int(best_gpu_id),
            best_single_gpu_ms=float(best_single_ms),
            predicted_speedup=float(speedup),
            critical_device_id=int(crit_gpu),
            bottleneck_term=bottleneck,
        )
