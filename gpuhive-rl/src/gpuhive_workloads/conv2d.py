"""2-D convolution / image processing.

``Y[n,k,oh,ow] = sum_{c,r,s} X[n,c,oh+r,ow+s] * W[k,c,r,s]``

Split along N (the batch), each device owns disjoint images and produces disjoint
output images, so the merge is a concatenation.  The **filter bank is replicated**
to every participant -- small in bytes for a 3x3 kernel, but the structure is the
same one that makes batched inference expensive to spread, and it is what the
``replicated_bytes`` term of the cost model exists to price.

Splitting along H is also declared (``divisible_dim=1``) and requires a halo of
``R//2`` rows, making this the second workload where the boundary crosses a link.
Valid (non-padded) convolution is used, so output extents are ``H-R+1`` by
``W-S+1`` -- stated explicitly because an off-by-one here would show up as a
correctness failure attributed to partitioning.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from gpuhive.core import DType, KernelClass, Merge, TaskSpec
from gpuhive_workloads.base import Buffers, REGISTRY, Workload


def _conv2d_valid(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Direct valid convolution via an as-strided implicit-GEMM lowering.

    Written with stride tricks rather than nested loops because the reference has
    to run on tasks large enough to be interesting; a pure-Python loop over
    ``N*K*OH*OW*C*R*S`` would make the verification step the bottleneck of the
    whole harness.
    """
    N, C, H, W = x.shape
    K, C2, R, S = w.shape
    assert C == C2, (x.shape, w.shape)
    OH, OW = H - R + 1, W - S + 1
    if OH <= 0 or OW <= 0:
        raise ValueError(f"filter {R}x{S} does not fit in input {H}x{W}")
    xs = np.lib.stride_tricks.as_strided(
        x,
        shape=(N, C, OH, OW, R, S),
        strides=x.strides[:2] + (x.strides[2], x.strides[3], x.strides[2], x.strides[3]),
        writeable=False,
    )
    # (N, OH, OW, C*R*S) @ (C*R*S, K)
    patches = xs.transpose(0, 2, 3, 1, 4, 5).reshape(N, OH, OW, C * R * S)
    weights = w.reshape(K, C * R * S).T
    out = patches @ weights                       # (N, OH, OW, K)
    return np.ascontiguousarray(out.transpose(0, 3, 1, 2))


class Conv2DWorkload(Workload):
    kind = KernelClass.CONV2D
    dim_names = ("N", "C", "H", "W", "K", "R", "S")

    def make_buffers(self, spec: TaskSpec, rng: np.random.Generator) -> Buffers:
        d = spec.dims
        dtype = np.dtype(spec.dtype.numpy_name)
        x = (rng.random((d["N"], d["C"], d["H"], d["W"]), dtype=np.float32) - 0.5).astype(dtype)
        w = (
            rng.random((d["K"], d["C"], d["R"], d["S"]), dtype=np.float32) - 0.5
        ).astype(dtype) / np.float32(np.sqrt(d["C"] * d["R"] * d["S"]))
        return Buffers(
            inputs={"x": x, "w": w},
            output_shape=(d["N"], d["K"], d["H"] - d["R"] + 1, d["W"] - d["S"] + 1),
            output_dtype=np.dtype(np.float32),
        )

    def reference(self, spec: TaskSpec, buffers: Buffers) -> np.ndarray:
        x = buffers.inputs["x"].astype(np.float32)
        w = buffers.inputs["w"].astype(np.float32)
        out = _conv2d_valid(x, w)
        return out * float(spec.iterations) if spec.iterations > 1 else out

    def compute_slice(
        self, spec: TaskSpec, buffers: Buffers, begin: int, end: int
    ) -> np.ndarray:
        x = buffers.inputs["x"].astype(np.float32)
        w = buffers.inputs["w"].astype(np.float32)
        d = spec.dims
        if end <= begin:
            shape = (0, d["K"], d["H"] - d["R"] + 1, d["W"] - d["S"] + 1)
            return np.zeros(shape, dtype=np.float32)
        if spec.split_axis == "H":
            # Rows [begin, end) of the *output* need input rows
            # [begin, end + R - 1) -- the halo is R-1 rows, not R//2, because the
            # convolution is valid rather than same-padded.
            R = d["R"]
            lo, hi = begin, min(x.shape[2], end + R - 1)
            part = _conv2d_valid(x[:, :, lo:hi, :], w)
        else:
            part = _conv2d_valid(x[begin:end], w)
        return part * float(spec.iterations) if spec.iterations > 1 else part

    def merge(
        self, spec: TaskSpec, partials: Sequence[np.ndarray],
        ranges: Sequence[tuple[int, int]],
    ) -> np.ndarray:
        axis = 2 if spec.split_axis == "H" else 0
        keep = [p for p in partials if p.shape[axis] > 0]
        return np.concatenate(keep, axis=axis)

    def reduction_depth(self, spec: TaskSpec) -> int:
        d = spec.dims
        return int(d["C"] * d["R"] * d["S"])

    def spec(
        self, N: int = 32, C: int = 3, H: int = 256, W: int = 256,
        K: int = 64, R: int = 3, S: int = 3, split_h: bool = False, **kw
    ) -> TaskSpec:
        if split_h:
            kw.setdefault("halo", R - 1)
        return TaskSpec(
            kind=KernelClass.CONV2D,
            dims={"N": N, "C": C, "H": H, "W": W, "K": K, "R": R, "S": S},
            divisible_dim=1 if split_h else 0,
            merge=Merge.CONCAT, **kw,
        )

    def cuda_kernel(self, spec: TaskSpec) -> str:
        ctype = spec.dtype.c_name
        return f"""
// Direct valid convolution over this device's slice of the batch.
// One thread per output element; the filter bank is replicated on every device.
extern "C" __global__ void gpuhive_conv2d(
    float* __restrict__ y, const {ctype}* __restrict__ x,
    const {ctype}* __restrict__ w,
    int n_count, int C, int H, int W, int K, int R, int S, int iterations)
{{
    const int OH = H - R + 1;
    const int OW = W - S + 1;
    const long long total = (long long)n_count * K * OH * OW;
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= total) return;                       // bounds guard

    const int ow =  idx % OW;
    const int oh = (idx / OW) % OH;
    const int k  = (idx / ((long long)OW * OH)) % K;
    const int n  =  idx / ((long long)OW * OH * K);

    float acc = 0.0f;
    for (int c = 0; c < C; ++c) {{
        const {ctype}* xp = x + ((size_t)n * C + c) * H * W;
        const {ctype}* wp = w + ((size_t)k * C + c) * R * S;
        for (int r = 0; r < R; ++r) {{
            for (int s = 0; s < S; ++s) {{
                acc += (float)xp[(size_t)(oh + r) * W + (ow + s)]
                     * (float)wp[(size_t)r * S + s];
            }}
        }}
    }}
    y[idx] = acc * (float)iterations;
}}
"""


REGISTRY.register(Conv2DWorkload())
