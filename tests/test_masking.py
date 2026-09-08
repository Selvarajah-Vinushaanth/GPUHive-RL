"""Unit tests for Action Masking & Feasibility Bounds (Sec. 3.5.3)."""

import pytest
from gpuhive.core import KernelClass, SystemState, TaskSpec
from gpuhive.core.enums import CommPath, ExecutionMode
from gpuhive.security.masking import MaskBuilder
from gpuhive.telemetry import build_profile_snapshot


def test_masking_allows_feasible_devices():
    snapshot = build_profile_snapshot("hetero-4")
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 2048, "N": 2048, "K": 2048})
    state = SystemState.build(task, snapshot)

    mask = MaskBuilder().build(state)
    assert mask.device_allowed.any()
    assert mask.solo_allowed.any()
    # At least one comm path should be available
    assert mask.comm_allowed.any()


def test_indivisible_task_forces_single_device():
    snapshot = build_profile_snapshot("hetero-4")
    # divisible_dim = -1 marks task indivisible
    task = TaskSpec(kind=KernelClass.REDUCE, dims={"N": 100000}, divisible_dim=-1)
    state = SystemState.build(task, snapshot)

    mask = MaskBuilder().build(state)
    # Mode mask must disallow multi-device modes
    mode_names = [e.name for e in ExecutionMode]
    single_idx = mode_names.index("SINGLE_DEVICE")
    data_par_idx = mode_names.index("DATA_PARALLEL")

    assert mask.mode_allowed[single_idx] is True or mask.mode_allowed[single_idx] == 1
    assert mask.mode_allowed[data_par_idx] is False or mask.mode_allowed[data_par_idx] == 0


def test_masking_blocks_unsupported_p2p():
    # homo-4 has PCIe and no NVLink
    snapshot = build_profile_snapshot("homo-4")
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 2048, "N": 2048, "K": 2048})
    state = SystemState.build(task, snapshot)

    mask = MaskBuilder().build(state)
    comm_names = [c.name for c in CommPath]
    nvlink_idx = comm_names.index("NVLINK_P2P")
    # NVLink P2P must be masked out on machine without NVLink
    assert bool(mask.comm_allowed[nvlink_idx]) is False

