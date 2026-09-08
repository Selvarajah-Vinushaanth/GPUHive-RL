import pytest
import numpy as np
import gpuhive_runtime as gph

def test_e2e_submit_matmul():
    M, K, N = 64, 64, 64
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)
    expected = A @ B

    # First submission: cold (synthesis + compile + cache)
    C_out, metrics = gph.submit("matmul", {"A": A, "B": B})
    assert np.allclose(C_out, expected, atol=1e-3)
    assert metrics["wall_time_ms"] > 0
    assert "cached_binary" in metrics

    # Second submission: warm (cache hit)
    C_out2, metrics2 = gph.submit("matmul", {"A": A, "B": B})
    assert np.allclose(C_out2, expected, atol=1e-3)
