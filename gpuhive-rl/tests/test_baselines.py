"""Unit tests for the 7 Baseline Policies (Sec. 3.9.3)."""

import pytest
from gpuhive.baselines import (
    BestSingleGPUPolicy,
    DynamicPolicy,
    EqualPolicy,
    ExhaustivePolicy,
    HeuristicPolicy,
    ProportionalPolicy,
    RegressionPolicy,
    VendorLibraryPolicy,
    build_all,
)
from gpuhive.core import KernelClass, SystemState, TaskSpec
from gpuhive.security.masking import MaskBuilder
from gpuhive.telemetry import build_profile_snapshot


def test_build_all_baselines():
    baselines = build_all()
    assert "single" in baselines
    assert "equal" in baselines
    assert "proportional" in baselines
    assert "regression" in baselines
    assert "dynamic" in baselines
    assert "exhaustive" in baselines


def test_best_single_gpu_baseline():
    snapshot = build_profile_snapshot("hetero-4")
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 2048, "N": 2048, "K": 2048})
    state = SystemState.build(task, snapshot)
    mask = MaskBuilder().build(state)

    policy = BestSingleGPUPolicy()
    params = policy.decide(state, mask)

    assert params.is_single_device
    assert len(params.selected_gpus) == 1
    # On hetero-4, RTX 3090 (GPU 1) has highest fp32 throughput
    assert params.selected_gpus[0] == 1


def test_equal_split_baseline():
    snapshot = build_profile_snapshot("hetero-4")
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 4096, "N": 4096, "K": 4096})
    state = SystemState.build(task, snapshot)
    mask = MaskBuilder().build(state)

    policy = EqualPolicy()
    params = policy.decide(state, mask)

    assert len(params.selected_gpus) > 1
    # All shares must be equal
    shares = list(params.work_distribution.values())
    assert all(pytest.approx(s) == shares[0] for s in shares)


def test_proportional_split_baseline():
    snapshot = build_profile_snapshot("hetero-4")
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 4096, "N": 4096, "K": 4096})
    state = SystemState.build(task, snapshot)
    mask = MaskBuilder().build(state)

    policy = ProportionalPolicy()
    params = policy.decide(state, mask)

    # Stronger device gets larger share
    gpu1_share = params.work_distribution.get("GPU1", 0.0)
    gpu2_share = params.work_distribution.get("GPU2", 0.0)
    assert gpu1_share > gpu2_share

