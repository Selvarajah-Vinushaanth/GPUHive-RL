"""Large-scale reduction -- the memory-bandwidth-bound extreme.

``out = sum(x)`` over an array of ``N`` elements.

Arithmetic intensity is 0.25 FLOP per byte, so this workload ranks devices purely
by memory bandwidth.  It is the class where an RTX 4090 loses to an A100 despite
four times the fp32 peak, and therefore the sharpest test of whether a policy has
learned ``theta_i(T)`` or is quietly using a capability scalar.

The merge is a genuine reduction: every device returns one scalar (or a small
vector) and they are summed.  The merge volume is therefore *negligible*, which
makes this the class where recruiting every available device usually wins -- the
opposite conclusion from matmul, from the same runtime.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from gpuhive.core import DType, KernelClass, Merge, TaskSpec
from gpuhive_workloads.base import Buffers, REGISTRY, Workload


class ReduceWorkload(Workload):
    kind = KernelClass.REDUCE
    dim_names = ("N",)

    def make_buffers(self, spec: TaskSpec, rng: np.random.Generator) -> Buffers:
        n = spec.dims["N"]
        dtype = np.dtype(spec.dtype.numpy_name)
        x = (rng.random(n, dtype=np.float32) - 0.5).astype(dtype)
        return Buffers(
            inputs={"x": x},
            output_shape=(int(spec.attrs.get("reduce_outputs", 1)),),
            output_dtype=np.dtype(np.float64),
        )

    def reference(self, spec: TaskSpec, buffers: Buffers) -> np.ndarray:
        # float64 accumulation so the reference is not itself the error source.
        total = np.sum(buffers.inputs["x"], dtype=np.float64)
        return np.array([total * spec.iterations], dtype=np.float64)

    def compute_slice(
        self, spec: TaskSpec, buffers: Buffers, begin: int, end: int
    ) -> np.ndarray:
        chunk = buffers.inputs["x"][begin:end]
        total = np.sum(chunk, dtype=np.float64) if chunk.size else 0.0
        return np.array([total * spec.iterations], dtype=np.float64)

    def merge(
        self, spec: TaskSpec, partials: Sequence[np.ndarray],
        ranges: Sequence[tuple[int, int]],
    ) -> np.ndarray:
        out = np.zeros_like(partials[0])
        for part in partials:
            out += part
        return out

    def reduction_depth(self, spec: TaskSpec) -> int:
        return int(spec.dims["N"])

    def spec(self, N: int = 1 << 24, **kw) -> TaskSpec:
        return TaskSpec(
            kind=KernelClass.REDUCE, dims={"N": N},
            divisible_dim=0, merge=Merge.SUM, **kw,
        )

    def cuda_kernel(self, spec: TaskSpec) -> str:
        ctype = spec.dtype.c_name
        return f"""
// Two-stage reduction over this device's contiguous slice [begin, begin+count).
// Stage one reduces into one partial per block; the host (or a second launch)
// finishes the block partials.  Grid-stride so the launch configuration is
// independent of the slice length, which matters because every device gets a
// different length.
extern "C" __global__ void gpuhive_reduce(
    double* __restrict__ block_sums, const {ctype}* __restrict__ x,
    long long begin, long long count, int iterations)
{{
    extern __shared__ double sdata[];
    const unsigned tid = threadIdx.x;
    double acc = 0.0;
    for (long long i = blockIdx.x * (long long)blockDim.x + tid;
         i < count; i += (long long)blockDim.x * gridDim.x) {{
        acc += (double)x[begin + i];
    }}
    sdata[tid] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {{
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }}
    if (tid == 0) block_sums[blockIdx.x] = sdata[0] * (double)iterations;
}}

extern "C" __global__ void gpuhive_reduce_finish(
    double* __restrict__ out, const double* __restrict__ block_sums, int n_blocks)
{{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double acc = 0.0;
    for (int i = 0; i < n_blocks; ++i) acc += block_sums[i];
    out[0] = acc;
}}
"""


REGISTRY.register(ReduceWorkload())
