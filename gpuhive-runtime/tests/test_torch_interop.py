"""
Unit tests for GPUHive PyTorch Tensor & NumPy Interop Layer.
"""

import numpy as np
import pytest
import gpuhive_runtime as gph
from gpuhive_runtime.bridge.tensor_adapter import TensorAdapter, is_torch_tensor, TensorContext


def test_numpy_pass_through_untouched():
    """Confirms pure NumPy inputs pass through with zero copying or overhead."""
    A = np.random.randn(64, 64).astype(np.float32)
    B = np.random.randn(64, 64).astype(np.float32)

    inputs = {"A": A, "B": B}
    prepared, ctx = TensorAdapter.prepare_inputs(inputs)

    assert not ctx.is_torch
    assert ctx.device is None
    assert prepared["A"] is A
    assert prepared["B"] is B

    out_wrapped = TensorAdapter.wrap_output(A, ctx)
    assert out_wrapped is A
    assert isinstance(out_wrapped, np.ndarray)


def test_is_torch_tensor_with_non_tensors():
    """Confirms is_torch_tensor correctly rejects non-tensor objects."""
    assert not is_torch_tensor(np.zeros((10, 10)))
    assert not is_torch_tensor(123)
    assert not is_torch_tensor(45.67)
    assert not is_torch_tensor([1, 2, 3])
    assert not is_torch_tensor({"key": "val"})
    assert not is_torch_tensor(None)


class MockDevice:
    def __init__(self, type_name="cpu", index=0):
        self.type = type_name
        self.index = index

    def __str__(self):
        return f"{self.type}:{self.index}" if self.type == "cuda" else "cpu"


class MockTorchTensor:
    """Simulates a PyTorch tensor interface for testing without requiring torch package."""
    def __init__(self, arr: np.ndarray, device=None, is_cuda=False):
        self._arr = arr
        self.device = device or MockDevice("cpu")
        self.is_cuda = is_cuda
        self.dtype = "torch.float32"
        self.shape = arr.shape

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


def test_mock_torch_tensor_adaptation():
    """Verifies that PyTorch-like duck-typed tensors are detected and unpacked."""
    raw = np.ones((32, 32), dtype=np.float32)
    mock_t = MockTorchTensor(raw, device=MockDevice("cuda", 0), is_cuda=True)

    assert is_torch_tensor(mock_t)

    inputs = {"x": mock_t}
    prepared, ctx = TensorAdapter.prepare_inputs(inputs)

    assert ctx.is_torch
    assert ctx.device.type == "cuda"
    assert np.array_equal(prepared["x"], raw)


def test_real_torch_tensor_adaptation():
    """If real PyTorch is installed in the test environment, tests real torch.Tensor."""
    if not TensorAdapter.is_available():
        pytest.skip("PyTorch not installed in this environment")

    import torch
    raw = np.random.randn(32, 32).astype(np.float32)
    t = torch.from_numpy(raw)

    assert is_torch_tensor(t)
    inputs = {"x": t}
    prepared, ctx = TensorAdapter.prepare_inputs(inputs)

    assert ctx.is_torch
    assert np.array_equal(prepared["x"], raw)

    wrapped = TensorAdapter.wrap_output(raw, ctx)
    assert isinstance(wrapped, torch.Tensor)


def test_submit_matmul_with_numpy_regression():
    """Guarantees that existing NumPy submit workflows remain 100% operational."""
    A = np.random.randn(64, 64).astype(np.float32)
    B = np.random.randn(64, 64).astype(np.float32)

    C, metrics = gph.submit("matmul", {"A": A, "B": B})

    assert isinstance(C, np.ndarray)
    assert C.shape == (64, 64)
    assert "t_total_ms" in metrics
    assert metrics["security_gate2_passed"] is True


def test_submit_custom_with_numpy_regression():
    """Guarantees submit_custom continues to work seamlessly with NumPy arrays."""
    code = """extern "C" void my_custom_kernel(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        out[i] = in[i] * 2.0f;
    }
}"""
    x = np.ones(50, dtype=np.float32)
    out, metrics = gph.submit_custom(code, {"x": x}, output_shape=(50,))

    assert isinstance(out, np.ndarray)
    assert out.shape == (50,)
    assert np.allclose(out, 2.0)

