"""Unit tests for GPUHive Explainable AI (XAI) suite."""

import numpy as np
import pytest

from gpuhive.agent import ActorCritic, PolicyConfig, RLPolicy, bundled_policy
from gpuhive.baselines import HeuristicPolicy
from gpuhive.core import KernelClass, SystemState, TaskSpec
from gpuhive.security import MaskBuilder
from gpuhive.telemetry import open_monitor
from gpuhive.xai import (
    CostExplainer,
    CounterfactualEngine,
    FeatureAttributor,
    SemanticGroup,
    StateSemanticMapper,
    XAIEngine,
    explain_decision,
    get_xai_engine,
)


@pytest.fixture
def sample_state():
    spec = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 2048, "N": 2048, "K": 2048})
    snap = open_monitor("hetero-4").snapshot(force=True)
    return SystemState.build(spec, snap)


@pytest.fixture
def sample_mask(sample_state):
    return MaskBuilder().build(sample_state)


class TestSemanticMapper:
    def test_feature_count_and_integrity(self):
        mapper = StateSemanticMapper()
        assert len(mapper.features) == 298
        # Ensure all groups are represented
        groups = {f.group for f in mapper.features}
        assert SemanticGroup.TASK_COMPLEXITY in groups
        assert SemanticGroup.DEVICE_CAPACITY in groups
        assert SemanticGroup.LIVE_OCCUPANCY in groups
        assert SemanticGroup.INTERCONNECT_TOPOLOGY in groups
        assert SemanticGroup.GLOBAL_HETEROGENEITY in groups

    def test_mapper_lookup(self):
        mapper = StateSemanticMapper()
        f0 = mapper.get(0)
        assert f0.name == "task_log_work"
        assert f0.group == SemanticGroup.TASK_COMPLEXITY

        f_invalid = mapper.get(9999)
        assert f_invalid.name == "feature_9999"


class TestFeatureAttributor:
    def test_heuristic_attribution(self, sample_state):
        attributor = FeatureAttributor()
        attrs = attributor.attribute(
            network=None,
            state=sample_state,
            target_head="allocation",
            target_index=0,
        )
        assert len(attrs) == 298
        assert any(a.score != 0 for a in attrs)

        groups = attributor.aggregate_groups(attrs)
        assert len(groups) == 5
        assert sum(g.relative_pct for g in groups) == pytest.approx(100.0, rel=1e-2)

    def test_neural_integrated_gradients(self, sample_state):
        cfg = PolicyConfig(hidden=(32, 32))
        net = ActorCritic(config=cfg, seed=42)
        attributor = FeatureAttributor()

        # Integrated Gradients
        attrs_ig = attributor.attribute(
            network=net,
            state=sample_state,
            target_head="allocation",
            target_index=0,
            method="integrated_gradients",
            steps=5,
        )
        assert len(attrs_ig) == 298

        # Saliency
        attrs_sal = attributor.attribute(
            network=net,
            state=sample_state,
            target_head="value",
            method="saliency",
        )
        assert len(attrs_sal) == 298


class TestCostExplainer:
    def test_cost_decomposition(self, sample_state, sample_mask):
        heur = HeuristicPolicy()
        params = heur.decide(sample_state, sample_mask)
        explainer = CostExplainer()

        cost_breakdown = explainer.explain(sample_state, params)
        assert cost_breakdown.total_ms > 0
        assert cost_breakdown.compute_ms >= 0
        assert cost_breakdown.predicted_speedup > 0
        assert cost_breakdown.bottleneck_term != ""


class TestCounterfactualEngine:
    def test_baseline_alternatives(self, sample_state, sample_mask):
        heur = HeuristicPolicy()
        params = heur.decide(sample_state, sample_mask)
        engine = CounterfactualEngine()

        alts = engine.generate_baseline_alternatives(sample_state, sample_mask, params)
        assert len(alts) >= 3
        names = [a.name for a in alts]
        assert "Best Single GPU" in names
        assert "Equal Split" in names
        assert "Proportional Split" in names

    def test_state_perturbation(self, sample_state):
        engine = CounterfactualEngine()
        perturbed = engine.perturb_state(
            sample_state,
            overrides={"gpu_utilization": {0: 0.90}, "disable_p2p": True, "task_work_scale": 2.0}
        )
        assert perturbed.devices[0].utilisation == pytest.approx(0.90)
        assert perturbed.task.work == pytest.approx(sample_state.task.work * 2.0)


class TestXAIEngine:
    def test_end_to_end_explanation(self, sample_state, sample_mask):
        engine = get_xai_engine()
        heur = HeuristicPolicy()
        params = heur.decide(sample_state, sample_mask)

        report = engine.explain(sample_state, params, mask=sample_mask)
        assert report.task_name != ""
        assert len(report.top_positive_drivers) > 0
        assert report.cost_physics.total_ms > 0
        assert len(report.counterfactuals) > 0

        # Summary text formatting
        summary_colored = report.summary(color=True)
        summary_plain = report.summary(color=False)
        assert "GPUHive Explainable AI" in summary_plain
        assert len(summary_colored) >= len(summary_plain)

        # JSON serialization
        json_str = report.to_json(indent=2)
        assert "executive_summary" in json_str
        assert "cost_physics" in json_str

    def test_what_if_simulation(self, sample_state):
        engine = get_xai_engine()
        heur = HeuristicPolicy()

        base_rep, pert_rep, delta = engine.what_if(
            base_state=sample_state,
            policy_fn=heur.decide,
            overrides={"gpu_utilization": {0: 0.99}},
        )

        assert base_rep.task_name == pert_rep.task_name
        assert "latency_delta_ms" in delta
        assert "allocation_shifted" in delta
        assert "overrides_applied" in delta

    def test_convenience_function(self, sample_state, sample_mask):
        heur = HeuristicPolicy()
        params = heur.decide(sample_state, sample_mask)
        report = explain_decision(sample_state, params, mask=sample_mask)
        assert report is not None
        assert report.cost_physics.total_ms > 0
