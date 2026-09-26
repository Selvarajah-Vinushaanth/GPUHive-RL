"""Central XAIEngine coordinating attribution, cost decomposition, counterfactuals, and narrative synthesis."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from gpuhive.core import (
    DecisionParams,
    FeasibilityMask,
    SystemState,
    TaskSpec,
)
from gpuhive.costmodel import CostModel
from gpuhive.security import MaskBuilder
from gpuhive.xai.attribution import FeatureAttributor
from gpuhive.xai.cost_explainer import CostExplainer
from gpuhive.xai.counterfactual import CounterfactualEngine
from gpuhive.xai.schema import (
    CostBreakdownXAI,
    CounterfactualAlternative,
    FeatureAttribution,
    GroupAttribution,
    XAIReport,
)
from gpuhive.xai.semantic_mapper import StateSemanticMapper


class XAIEngine:
    """The central Explainable AI coordinator for GPUHive."""

    def __init__(
        self,
        cost_model: Optional[CostModel] = None,
        mapper: Optional[StateSemanticMapper] = None,
    ):
        self.cost_model = cost_model or CostModel()
        self.mapper = mapper or StateSemanticMapper()
        self.attributor = FeatureAttributor(self.mapper)
        self.cost_explainer = CostExplainer(self.cost_model)
        self.counterfactual_engine = CounterfactualEngine(self.cost_model)
        self.mask_builder = MaskBuilder()

    def explain(
        self,
        state: SystemState,
        params: DecisionParams,
        policy_network: Optional[Any] = None,
        mask: Optional[FeasibilityMask] = None,
        method: str = "integrated_gradients",
        steps: int = 20,
    ) -> XAIReport:
        """
        Produces a complete Explainable AI diagnostic report for a given state and decision.
        """
        if mask is None:
            mask = self.mask_builder.build(state)

        # 1. Cost model physics decomposition
        cost_physics = self.cost_explainer.explain(state, params)

        # 2. Gradient / Perturbation Feature Attribution
        target_idx = params.selected_gpus[0] if params.selected_gpus else 0
        attributions = self.attributor.attribute(
            network=policy_network,
            state=state,
            target_head="allocation",
            target_index=target_idx,
            method=method,
            steps=steps,
            cost_model=self.cost_model,
        )

        group_importances = self.attributor.aggregate_groups(attributions)

        # Separate top positive and negative drivers
        positive_features = sorted([a for a in attributions if a.score > 0], key=lambda x: x.abs_score, reverse=True)
        negative_features = sorted([a for a in attributions if a.score < 0], key=lambda x: x.abs_score, reverse=True)

        # 3. Counterfactual baseline comparisons
        counterfactuals = self.counterfactual_engine.generate_baseline_alternatives(
            state=state,
            mask=mask,
            chosen_params=params,
        )

        # 4. Synthesize natural language executive summary
        executive_summary = self._synthesize_narrative(
            state=state,
            params=params,
            cost=cost_physics,
            top_pos=positive_features,
            top_neg=negative_features,
        )

        # 5. Gate 1 Feasibility audit
        gate1_audit = {
            "allowed_devices": mask.allowed_devices,
            "allowed_solo": mask.allowed_solo,
            "max_participants": mask.max_participants,
            "reasons": dict(mask.reasons) if mask.reasons else {},
        }

        return XAIReport(
            task_name=state.task.name,
            task_kind=state.task.kernel_class.value,
            decision_summary=params.to_dict(),
            executive_summary=executive_summary,
            top_positive_drivers=positive_features[:6],
            top_negative_drivers=negative_features[:4],
            group_importances=group_importances,
            cost_physics=cost_physics,
            counterfactuals=counterfactuals,
            gate1_audit=gate1_audit,
        )

    def what_if(
        self,
        base_state: SystemState,
        policy_fn: Any,
        overrides: Dict[str, Any],
        policy_network: Optional[Any] = None,
    ) -> Tuple[XAIReport, XAIReport, Dict[str, Any]]:
        """
        Executes a 'What-If' hypothetical counterfactual simulation.
        Returns (base_report, perturbed_report, delta_summary).
        """
        # 1. Base diagnosis
        base_mask = self.mask_builder.build(base_state)
        base_params = policy_fn(base_state, base_mask)
        base_report = self.explain(base_state, base_params, policy_network=policy_network, mask=base_mask)

        # 2. Perturbed state diagnosis
        perturbed_state = self.counterfactual_engine.perturb_state(base_state, overrides)
        perturbed_mask = self.mask_builder.build(perturbed_state)
        perturbed_params = policy_fn(perturbed_state, perturbed_mask)
        perturbed_report = self.explain(perturbed_state, perturbed_params, policy_network=policy_network, mask=perturbed_mask)

        # 3. Compute delta summary
        delta = {
            "overrides_applied": overrides,
            "base_selected_gpus": base_report.selected_gpus,
            "perturbed_selected_gpus": perturbed_report.selected_gpus,
            "base_work_distribution": [round(w, 3) for w in base_report.work_distribution],
            "perturbed_work_distribution": [round(w, 3) for w in perturbed_report.work_distribution],
            "base_chunk_size": base_report.chunk_size,
            "perturbed_chunk_size": perturbed_report.chunk_size,
            "base_predicted_ms": base_report.cost_physics.total_ms,
            "perturbed_predicted_ms": perturbed_report.cost_physics.total_ms,
            "latency_delta_ms": round(perturbed_report.cost_physics.total_ms - base_report.cost_physics.total_ms, 3),
            "allocation_shifted": base_report.selected_gpus != perturbed_report.selected_gpus or not np.allclose(base_report.work_distribution, perturbed_report.work_distribution, atol=0.05),
        }

        return base_report, perturbed_report, delta

    def _synthesize_narrative(
        self,
        state: SystemState,
        params: DecisionParams,
        cost: CostBreakdownXAI,
        top_pos: List[FeatureAttribution],
        top_neg: List[FeatureAttribution],
    ) -> str:
        """Generates an intuitive, readable explanation narrative."""
        is_single = len(params.selected_gpus) <= 1

        if is_single:
            gpu_id = params.selected_gpus[0] if params.selected_gpus else 0
            d_bytes = getattr(state.task, "data_bytes", getattr(state.task, "input_bytes", 0))
            narrative = (
                f"Policy selected Single-Device execution on GPU {gpu_id}. "
                f"At this problem size ({d_bytes/1e6:.1f} MB transfer), "
                f"inter-GPU partitioning and merge overheads exceed the compute benefits of parallelization."
            )
        else:
            gpu_str = ", ".join(f"GPU {g} ({w:.1%})" for g, w in zip(params.selected_gpus, params.shares))
            chunk_info = f"with chunked pipelining (k={params.chunk_size}) saving {cost.overlap_gain_ms:.2f} ms" if params.chunk_size > 1 else "unpipelined"
            comm_info = f"over {params.comm_path.value.upper()}"
            speedup_info = f"yielding a predicted {cost.predicted_speedup:.2f}x speedup vs best single GPU"

            primary_driver = top_pos[0].display_name if hasattr(top_pos[0], "display_name") else top_pos[0].name if top_pos else "compute throughput balance"
            narrative = (
                f"Policy scheduled a {len(params.selected_gpus)}-GPU heterogeneous split [{gpu_str}] {comm_info} {chunk_info}, {speedup_info}. "
                f"Primary decision driver was {primary_driver} balancing workload execution across available hardware."
            )

        return narrative
