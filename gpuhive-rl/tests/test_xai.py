"""Unit tests for GPUHive Explainable AI (XAI) Decision Explainer."""

import pytest
from gpuhive.core import TaskSpec, KernelClass, SystemState
from gpuhive.security.masking import MaskBuilder
from gpuhive.telemetry import build_profile_snapshot
from gpuhive.agent import RLPolicy, bundled_policy, DecisionExplainer, DecisionExplanation


@pytest.fixture
def policy():
    return RLPolicy(artefact=bundled_policy())


@pytest.fixture
def snapshot():
    return build_profile_snapshot("hetero-4")


def test_xai_matmul_explanation(snapshot, policy):
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 1024, "N": 1024, "K": 1024})
    state = SystemState.build(task, snapshot)
    mask = MaskBuilder().build(state)
    decision = policy.decide(state, mask)

    exp = DecisionExplainer.explain(state, decision)
    assert isinstance(exp, DecisionExplanation)
    assert 50.0 <= exp.confidence_pct <= 100.0
    assert exp.confidence_tier in ["High", "Moderate", "Low"]
    assert len(exp.factors) == 4
    assert len(exp.rationales) >= 2

    total_w = sum(f.weight_pct for f in exp.factors)
    assert total_w == 100

    d = exp.to_dict()
    assert "summary" in d
    assert "confidence_pct" in d
    assert "factors" in d
    assert "rationales" in d


@pytest.mark.parametrize(
    "kc,dims",
    [
        (KernelClass.CONV2D, {"N": 4, "C": 16, "H": 64, "W": 64, "K": 32, "R": 3, "S": 3}),
        (KernelClass.STENCIL, {"H": 256, "W": 256}),
        (KernelClass.REDUCE, {"N": 100000}),
        (KernelClass.BATCHED_INFER, {"B": 64, "layers": 12, "hidden": 768}),
    ],
)
def test_xai_all_workload_classes(kc, dims, snapshot, policy):
    task = TaskSpec(kind=kc, dims=dims)
    state = SystemState.build(task, snapshot)
    mask = MaskBuilder().build(state)
    decision = policy.decide(state, mask)

    exp = DecisionExplainer.explain(state, decision)
    d = exp.to_dict()

    assert len(d["factors"]) == 4
    assert sum(f["weight_pct"] for f in d["factors"]) == 100
    assert len(d["rationales"]) >= 2
    assert d["confidence_pct"] > 0
    assert isinstance(d["summary"], str)
    assert len(d["summary"]) > 10


def test_xai_dynamic_scaling_across_dimensions(snapshot, policy):
    task_small = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 128, "N": 128, "K": 128})
    state_small = SystemState.build(task_small, snapshot)
    mask_small = MaskBuilder().build(state_small)
    dec_small = policy.decide(state_small, mask_small)
    exp_small = DecisionExplainer.explain(state_small, dec_small, policy=policy, mask=mask_small)

    task_large = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 4096, "N": 4096, "K": 4096})
    state_large = SystemState.build(task_large, snapshot)
    mask_large = MaskBuilder().build(state_large)
    dec_large = policy.decide(state_large, mask_large)
    exp_large = DecisionExplainer.explain(state_large, dec_large, policy=policy, mask=mask_large)

    weights_small = {f.name: f.weight_pct for f in exp_small.factors}
    weights_large = {f.name: f.weight_pct for f in exp_large.factors}
    assert weights_small != weights_large
    assert sum(weights_small.values()) == 100
    assert sum(weights_large.values()) == 100

    assert weights_large["Interconnect Topology"] > weights_small["Interconnect Topology"]


def test_xai_analytical_fallback(snapshot):
    from gpuhive.baselines import ProportionalPolicy

    pol = ProportionalPolicy()
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 1024, "N": 1024, "K": 1024})
    state = SystemState.build(task, snapshot)
    mask = MaskBuilder().build(state)
    decision = pol.decide(state, mask)

    exp = DecisionExplainer.explain(state, decision, policy=object())
    assert sum(f.weight_pct for f in exp.factors) == 100
    assert exp.confidence_pct >= 50.0

