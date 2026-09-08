import pytest
import numpy as np
import gpuhive_runtime as gph

def test_e2e_submit_matmul():
    M, K, N = 64, 64, 64
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)
    expected = A @ B

    # Cold run
    C_out, metrics = gph.submit("matmul", {"A": A, "B": B})
    assert np.allclose(C_out, expected, atol=1e-3)
    assert metrics["wall_time_ms"] > 0
    assert "cached_binary" in metrics

    # Warm run
    C_out2, metrics2 = gph.submit("matmul", {"A": A, "B": B})
    assert np.allclose(C_out2, expected, atol=1e-3)

def test_e2e_submit_conv2d():
    batch, in_h, in_w, in_c = 2, 16, 16, 3
    k_h, k_w, out_c = 3, 3, 4
    x = np.random.randn(batch, in_h, in_w, in_c).astype(np.float32)
    f = np.random.randn(k_h, k_w, in_c, out_c).astype(np.float32)

    out, metrics = gph.submit("conv2d", {"input": x, "filter": f})
    assert out.shape == (batch, in_h - k_h + 1, in_w - k_w + 1, out_c)
    assert metrics["wall_time_ms"] > 0

def test_e2e_submit_stencil():
    dim_y, dim_x = 32, 32
    grid = np.random.randn(dim_y, dim_x).astype(np.float32)

    out, metrics = gph.submit("stencil", {"input": grid, "iterations": 1})
    assert out.shape == (dim_y, dim_x)
    assert metrics["wall_time_ms"] > 0

def test_e2e_submit_reduce():
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0], dtype=np.float32)

    # SUM reduction
    out_sum, metrics_sum = gph.submit("reduce", {"input": arr, "op": "sum"})
    assert abs(out_sum - 25.0) < 1e-4

    # MAX reduction
    out_max, metrics_max = gph.submit("reduce", {"input": arr, "op": "max"})
    assert abs(out_max - 10.0) < 1e-4

def test_e2e_submit_batched_infer():
    batch_size, in_dim, out_dim = 16, 32, 8
    x = np.random.randn(batch_size, in_dim).astype(np.float32)
    w = np.random.randn(in_dim, out_dim).astype(np.float32)
    b = np.zeros(out_dim, dtype=np.float32)

    out, metrics = gph.submit("batched_infer", {"input": x, "weights": w, "bias": b})
    assert out.shape == (batch_size, out_dim)
    # ReLU implies all non-negative
    assert np.all(out >= 0.0)
    assert metrics["wall_time_ms"] > 0

def test_e2e_submit_custom_kernel():
    custom_c_code = """
    extern "C" void my_vector_sq(const float* in, float* out, int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
            out[i] = in[i] * in[i] + 0.5f;
        }
    }
    """
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    expected = x * x + 0.5

    out, metrics = gph.submit_custom(
        kernel_code=custom_c_code,
        inputs={"x": x},
        output_shape=(4,),
        merge="CONCAT_DIM0"
    )
    assert np.allclose(out, expected, atol=1e-3)
    assert metrics["wall_time_ms"] > 0
    assert "cached_binary" in metrics
