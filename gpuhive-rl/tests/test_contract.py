"""Unit tests for DecisionParams Contract (Sec. 3.6.1 & Figure 7)."""

import json
import pytest
from gpuhive.core.contract import DecisionParams
from gpuhive.core.enums import CommPath, ExecutionMode
from gpuhive.core.errors import ContractViolation


def test_contract_creation_valid():
    params = DecisionParams(
        selected_gpus=[0, 2],
        work_distribution={"GPU0": 0.4, "GPU2": 0.6},
        chunk_size=1,
        execution_mode=ExecutionMode.DATA_PARALLEL,
        comm_path=CommPath.HOST_STAGED,
    )
    assert params.selected_gpus == [0, 2]
    assert params.work_distribution["GPU0"] == pytest.approx(0.4)
    assert params.work_distribution["GPU2"] == pytest.approx(0.6)
    assert params.config_hash != ""
    assert len(params.config_hash) == 64  # SHA-256 hex string


def test_contract_single_device():
    params = DecisionParams(
        selected_gpus=[1],
        work_distribution={"GPU1": 1.0},
        chunk_size=1,
        execution_mode=ExecutionMode.SINGLE_DEVICE,
        comm_path=CommPath.NONE,
    )
    assert params.is_single_device
    assert params.selected_gpus[0] == 1


def test_contract_rejects_unnormalized_shares():
    with pytest.raises(ContractViolation):
        DecisionParams(
            selected_gpus=[0, 1],
            work_distribution={"GPU0": 0.4, "GPU1": 0.4},  # Sum = 0.8 != 1.0
            execution_mode=ExecutionMode.DATA_PARALLEL,
            comm_path=CommPath.HOST_STAGED,
        )


def test_contract_rejects_mismatched_keys():
    with pytest.raises(ContractViolation):
        DecisionParams(
            selected_gpus=[0, 1],
            work_distribution={"GPU0": 0.5, "GPU2": 0.5},  # GPU2 not in selected_gpus
            execution_mode=ExecutionMode.DATA_PARALLEL,
            comm_path=CommPath.HOST_STAGED,
        )


def test_contract_json_roundtrip():
    original = DecisionParams(
        selected_gpus=[0, 2],
        work_distribution={"GPU0": 0.35, "GPU2": 0.65},
        chunk_size=4,
        execution_mode=ExecutionMode.HYBRID_CHUNKED,
        comm_path=CommPath.HOST_STAGED,
    )
    data = original.to_dict()
    reconstructed = DecisionParams.from_dict(data)

    assert reconstructed.selected_gpus == original.selected_gpus
    assert reconstructed.config_hash == original.config_hash
    assert reconstructed.execution_mode == original.execution_mode
    assert reconstructed.comm_path == original.comm_path

