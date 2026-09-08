"""Unit tests for Gate 1: Security & Feasibility Validator (Sec. 3.3 & 3.6.1)."""

import pytest
from gpuhive.core import KernelClass, SystemState, TaskSpec
from gpuhive.core.contract import DecisionParams
from gpuhive.core.enums import CommPath, ExecutionMode
from gpuhive.security.validator import SecurityValidator
from gpuhive.telemetry import build_profile_snapshot


def test_validator_accepts_valid_decision():
    snapshot = build_profile_snapshot("hetero-4")
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 2048, "N": 2048, "K": 2048})
    state = SystemState.build(task, snapshot)

    valid_params = DecisionParams(
        selected_gpus=[0, 1],
        work_distribution={"GPU0": 0.5, "GPU1": 0.5},
        chunk_size=1,
        execution_mode=ExecutionMode.DATA_PARALLEL,
        comm_path=CommPath.HOST_STAGED,
    )

    validator = SecurityValidator()
    result = validator.validate(valid_params, state)

    assert result.accepted
    assert len(result.violations) == 0
    assert result.params.selected_gpus == [0, 1]


def test_validator_rejects_nonexistent_device():
    snapshot = build_profile_snapshot("uni-server-2gpu")  # Has GPUs 0 and 1 only
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 2048, "N": 2048, "K": 2048})
    state = SystemState.build(task, snapshot)

    # Infeasible: selects GPU 7 which does not exist on this machine
    illegal_params = DecisionParams(
        selected_gpus=[0, 7],
        work_distribution={"GPU0": 0.5, "GPU7": 0.5},
        chunk_size=1,
        execution_mode=ExecutionMode.DATA_PARALLEL,
        comm_path=CommPath.HOST_STAGED,
    )

    validator = SecurityValidator()
    result = validator.validate(illegal_params, state, substitute=True)

    assert result.rejected
    assert "device_existence" in result.violated_checks
    # Deterministic fallback substituted
    assert result.params.fallback_used
    assert 7 not in result.params.selected_gpus


def test_validator_rejects_unsupported_comm_path():
    snapshot = build_profile_snapshot("homo-4")  # PCIe interconnect, no NVLink
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 2048, "N": 2048, "K": 2048})
    state = SystemState.build(task, snapshot)

    # Infeasible: selects NVLink P2P on a PCIe-only machine
    invalid_comm_params = DecisionParams(
        selected_gpus=[0, 1],
        work_distribution={"GPU0": 0.5, "GPU1": 0.5},
        chunk_size=1,
        execution_mode=ExecutionMode.DATA_PARALLEL,
        comm_path=CommPath.NVLINK_P2P,
    )

    validator = SecurityValidator()
    result = validator.validate(invalid_comm_params, state, substitute=True)

    assert result.rejected
    assert "comm_path" in result.violated_checks
    assert result.params.fallback_used

