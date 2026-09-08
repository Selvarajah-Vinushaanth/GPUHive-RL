import pytest
import numpy as np
from pathlib import Path
from gpuhive_runtime.bridge.executor import NativeExecutor

def test_c_engine_init():
    executor = NativeExecutor()
    count, backend = executor.init_devices()
    assert count > 0
    assert backend in ["CPU_STREAM_SIMULATOR", "CUDA_NCCL_NATIVE"]

def test_c_engine_matmul_single_device():
    executor = NativeExecutor()
    M, K, N = 64, 64, 64
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)
    expected = A @ B

    decision = {
        "selected_gpus": [0],
        "work_distribution": {"GPU0": 1.0},
        "chunk_size": 1,
        "config_hash": "test_single_dev_hash"
    }
    C, metrics = executor.run_matmul(A, B, decision)
    assert np.allclose(C, expected, atol=1e-3)
    assert metrics["wall_time_ms"] > 0
    assert metrics["peak_vram_mb"] > 0

def test_c_engine_matmul_multi_device():
    executor = NativeExecutor()
    M, K, N = 128, 64, 128
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)
    expected = A @ B

    decision = {
        "selected_gpus": [0, 1],
        "work_distribution": {"GPU0": 0.5, "GPU1": 0.5},
        "chunk_size": 32,
        "config_hash": "test_multi_dev_hash"
    }
    C, metrics = executor.run_matmul(A, B, decision)
    assert np.allclose(C, expected, atol=1e-3)
    assert metrics["t_comm_ms"] > 0
