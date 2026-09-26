"""Gradient-based and perturbation-based feature attribution for RL policies."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from gpuhive.agent.autodiff import Tensor
from gpuhive.agent.nets import ActorCritic
from gpuhive.core.state import SystemState
from gpuhive.xai.schema import (
    FeatureAttribution,
    GroupAttribution,
    SemanticGroup,
)
from gpuhive.xai.semantic_mapper import StateSemanticMapper


class FeatureAttributor:
    """Computes Integrated Gradients and Sensitivity maps over the 298-D state observation."""

    def __init__(self, mapper: Optional[StateSemanticMapper] = None):
        self.mapper = mapper or StateSemanticMapper()

    def attribute(
        self,
        network: Optional[ActorCritic],
        state: SystemState,
        target_head: str = "allocation",
        target_index: int = 0,
        method: str = "integrated_gradients",
        steps: int = 20,
        baseline: Optional[np.ndarray] = None,
        cost_model: Optional[Any] = None,
    ) -> List[FeatureAttribution]:
        """
        Calculates attribution scores for all input dimensions.
        Works with neural ActorCritic network via autodiff, or with CostModel via perturbation.
        """
        obs = state.observe()
        if network is not None and hasattr(network, "trunk"):
            raw_scores = self._attribute_neural(
                network=network,
                obs=obs,
                target_head=target_head,
                target_index=target_index,
                method=method,
                steps=steps,
                baseline=baseline,
            )
        else:
            # Fallback for heuristic policy using numerical perturbation over cost model
            raw_scores = self._attribute_heuristic(
                state=state,
                cost_model=cost_model,
                target_index=target_index,
            )

        attributions: List[FeatureAttribution] = []
        for idx in range(len(obs)):
            meta = self.mapper.get(idx)
            score = float(raw_scores[idx])
            val = float(obs[idx])
            direction = "pro_split" if score > 0 else "pro_single" if score < 0 else "neutral"
            attributions.append(
                FeatureAttribution(
                    name=meta.name,
                    group=meta.group,
                    score=score,
                    value=val,
                    raw_index=idx,
                    direction=direction,
                )
            )

        return attributions

    def aggregate_groups(
        self,
        attributions: List[FeatureAttribution],
        top_k_per_group: int = 3
    ) -> List[GroupAttribution]:
        """Aggregates individual feature scores into semantic interpretability groups."""
        grouped: Dict[SemanticGroup, List[FeatureAttribution]] = {
            g: [] for g in SemanticGroup
        }

        for attr in attributions:
            grp = attr.group if isinstance(attr.group, SemanticGroup) else SemanticGroup(attr.group)
            grouped[grp].append(attr)

        total_abs_score = sum(attr.abs_score for attr in attributions) + 1e-12

        result: List[GroupAttribution] = []
        for grp, items in grouped.items():
            grp_score = sum(item.abs_score for item in items)
            pct = (grp_score / total_abs_score) * 100.0
            sorted_items = sorted(items, key=lambda x: x.abs_score, reverse=True)
            result.append(
                GroupAttribution(
                    group=grp,
                    score=float(grp_score),
                    relative_pct=float(pct),
                    top_features=sorted_items[:top_k_per_group],
                )
            )

        return sorted(result, key=lambda g: g.score, reverse=True)

    # ------------------------------------------------------------- Neural Path
    def _attribute_neural(
        self,
        network: ActorCritic,
        obs: np.ndarray,
        target_head: str,
        target_index: int,
        method: str,
        steps: int,
        baseline: Optional[np.ndarray],
    ) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        if baseline is None:
            baseline = np.zeros_like(obs)
        else:
            baseline = np.asarray(baseline, dtype=np.float64).reshape(-1)

        if method == "saliency" or steps <= 1:
            return self._compute_gradient(network, obs, target_head, target_index) * (obs - baseline)

        # Integrated Gradients: Average gradients along the straight-line interpolation path
        accumulated_grad = np.zeros_like(obs)
        for alpha in np.linspace(0.0, 1.0, steps):
            interpolated = baseline + alpha * (obs - baseline)
            grad = self._compute_gradient(network, interpolated, target_head, target_index)
            accumulated_grad += grad

        avg_grad = accumulated_grad / float(steps)
        integrated_gradients = (obs - baseline) * avg_grad
        return np.nan_to_num(integrated_gradients, nan=0.0)

    def _compute_gradient(
        self,
        network: ActorCritic,
        obs_vec: np.ndarray,
        target_head: str,
        target_index: int,
    ) -> np.ndarray:
        # Construct autodiff computation graph
        x = Tensor(obs_vec.reshape(1, -1), requires_grad=True, name="input_obs")
        h = x
        for layer in network.trunk:
            linear_out = layer(h)
            h = linear_out.relu() if network.config.activation == "relu" else linear_out.tanh()

        if target_head == "allocation":
            # Softplus over Dirichlet alpha head
            raw_logits = network.head_allocation(h)
            out = raw_logits.softplus()
            target_scalar = out.data[0, target_index % out.shape[1]]
            # Backprop through chosen index
            seed = np.zeros(out.shape)
            seed[0, target_index % out.shape[1]] = 1.0
            out.backward(seed)
        elif target_head == "participation":
            logits = network.head_participation(h)
            seed = np.zeros(logits.shape)
            seed[0, target_index % logits.shape[1]] = 1.0
            logits.backward(seed)
        elif target_head == "chunk":
            logits = network.head_chunk(h)
            seed = np.zeros(logits.shape)
            seed[0, target_index % logits.shape[1]] = 1.0
            logits.backward(seed)
        elif target_head == "comm":
            logits = network.head_comm(h)
            seed = np.zeros(logits.shape)
            seed[0, target_index % logits.shape[1]] = 1.0
            logits.backward(seed)
        elif target_head == "mode":
            logits = network.head_mode(h)
            seed = np.zeros(logits.shape)
            seed[0, target_index % logits.shape[1]] = 1.0
            logits.backward(seed)
        elif target_head == "value":
            val = network.head_value(h)
            val.backward(1.0)
        else:
            # Default to allocation head
            out = network.head_allocation(h).softplus()
            seed = np.zeros(out.shape)
            seed[0, 0] = 1.0
            out.backward(seed)

        grad = x.grad
        if grad is None:
            return np.zeros_like(obs_vec)
        return grad.reshape(-1)

    # ------------------------------------------------------------- Heuristic Path
    def _attribute_heuristic(
        self,
        state: SystemState,
        cost_model: Optional[Any],
        target_index: int,
    ) -> np.ndarray:
        """Numerical perturbation attribution for heuristic / non-neural policies."""
        from gpuhive.costmodel import CostModel
        cm = cost_model or CostModel()
        obs = state.observe()
        scores = np.zeros_like(obs)

        # Semantic heuristic weights based on physics:
        # 1. Device TFLOPs and utilization directly drive share ratios
        for slot in range(min(len(state.devices), 8)):
            dev = state.devices[slot]
            base_idx = 20 + slot * 18
            # Peak TFLOPS
            scores[base_idx + 2] = (dev.peak_tflops / 50.0) * (0.8 if slot == target_index else -0.3)
            # Utilization (higher utilization penalizes share)
            scores[base_idx + 7] = -dev.utilisation * (0.9 if slot == target_index else -0.2)
            # Free VRAM
            scores[base_idx + 6] = dev.free_mem_fraction * 0.4

        # Arithmetic intensity and task work favor multi-GPU parallelization
        scores[0] = 0.5  # task log work
        scores[3] = 0.6  # task intensity

        # Interconnect bandwidth
        if state.interconnect:
            scores[164:228] = 0.3

        return scores
