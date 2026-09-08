"""Unit tests for Execution Cost Model (Equation 1 & Sec. 3.5.1)."""

import pytest
from gpuhive.core import KernelClass, SystemState, TaskSpec
from gpuhive.core.contract import DecisionParams
from gpuhive.core.enums import CommPath, ExecutionMode
from gpuhive.costmodel.model import CostModel
from gpuhive.telemetry import build_profile_snapshot


def test_cost_model_single_device():
    snapshot = build_profile_snapshot("hetero-4")
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 2048, "N": 2048, "K": 2048})
    state = SystemState.build(task, snapshot)

    params = DecisionParams(
        selected_gpus=[0],
        work_distribution={"GPU0": 1.0},
        chunk_size=1,
        execution_mode=ExecutionMode.SINGLE_DEVICE,
        comm_path=CommPath.NONE,
    )

    model = CostModel()
    cost = model.predict(state, params, noise=False)

    assert not cost.oom
    assert cost.total_ms > 0.0
    assert cost.comm_ms == 0.0  # Single device has no inter-GPU comm
    assert cost.merge_ms == 0.0


def test_cost_model_multi_gpu_overlap():
    snapshot = build_profile_snapshot("hetero-4")
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 4096, "N": 4096, "K": 4096})
    state = SystemState.build(task, snapshot)

    # Chunk size 1 (no overlap) -> DATA_PARALLEL
    params_k1 = DecisionParams(
        selected_gpus=[0, 1],
        work_distribution={"GPU0": 0.5, "GPU1": 0.5},
        chunk_size=1,
        execution_mode=ExecutionMode.DATA_PARALLEL,
        comm_path=CommPath.HOST_STAGED,
    )

    # Chunk size 4 (pipelined overlap) -> HYBRID_CHUNKED
    params_k4 = DecisionParams(
        selected_gpus=[0, 1],
        work_distribution={"GPU0": 0.5, "GPU1": 0.5},
        chunk_size=4,
        execution_mode=ExecutionMode.HYBRID_CHUNKED,
        comm_path=CommPath.HOST_STAGED,
    )

    model = CostModel()
    cost_k1 = model.predict(state, params_k1, noise=False)
    cost_k4 = model.predict(state, params_k4, noise=False)

    assert not cost_k1.oom
    assert not cost_k4.oom
    # Overlapping chunks reduces effective completion time for transfer+compute
    assert cost_k4.total_ms <= cost_k1.total_ms * 1.05


def test_cost_model_oom_detection():
    snapshot = build_profile_snapshot("uni-server-1gpu")
    # Huge task that exceeds GPU memory
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 100000, "N": 100000, "K": 100000})
    state = SystemState.build(task, snapshot)

    params = DecisionParams(
        selected_gpus=[0],
        work_distribution={"GPU0": 1.0},
        chunk_size=1,
        execution_mode=ExecutionMode.SINGLE_DEVICE,
        comm_path=CommPath.NONE,
    )

    model = CostModel()
    cost = model.predict(state, params, noise=False)

    assert cost.oom
    assert cost.oom_device == 0

