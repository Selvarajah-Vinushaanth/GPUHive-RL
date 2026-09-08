"""Dense matrix multiplication -- the compute-bound reference workload.

``C[M,N] = A[M,K] @ B[K,N]``

Two divisible axes, and the difference between them is the clearest illustration
in the whole suite of why the merge semantics must be *declared* rather than
inferred:

* **Split along M** (``divisible_dim=0``).  Each device owns disjoint rows of A
  and the whole of B, and produces disjoint rows of C.  Merge is a concatenation.
  B is replicated to every participant, so input transfer does *not* fall as 1/M
  -- recruiting a fourth device costs a whole extra copy of B.
* **Split along K** (``divisible_dim=1``).  Each device owns a slab of A's
  columns and the matching rows of B, and produces a **full-size** partial C.
  Merge is a sum. Every device holds a full M x N output, so the memory cost per
  device is higher than the single-device case, and the merge moves the entire
  output volume across the fabric.

A runtime that treated these as the same "split a matmul" operation would be
wrong in both directions.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from gpuhive.core import DType, KernelClass, Merge, TaskSpec
from gpuhive_workloads.base import Buffers, REGISTRY, Workload


class MatmulWorkload(Workload):
    kind = KernelClass.MATMUL
    dim_names = ("M", "N", "K")

    def make_buffers(self, spec: TaskSpec, rng: np.random.Generator) -> Buffers:
        M, N, K = spec.dims["M"], spec.dims["N"], spec.dims["K"]
        dtype = np.dtype(spec.dtype.numpy_name)
        # Values in [-1, 1) keep fp16 well inside its range for K up to ~10^5,
        # so a correctness failure means a real bug and not an overflow.
        A = (rng.random((M, K), dtype=np.float32) * 2.0 - 1.0).astype(dtype)
        B = (rng.random((K, N), dtype=np.float32) * 2.0 - 1.0).astype(dtype)
        return Buffers(
            inputs={"A": A, "B": B},
            output_shape=(M, N),
            output_dtype=np.dtype(np.float32 if dtype == np.float16 else dtype),
        )

    def reference(self, spec: TaskSpec, buffers: Buffers) -> np.ndarray:
        A, B = buffers.inputs["A"], buffers.inputs["B"]
        acc = np.float32 if A.dtype == np.float16 else A.dtype
        out = A.astype(acc) @ B.astype(acc)
        if spec.iterations > 1:
            # Repeat the kernel body the declared number of times.  Scaling
            # rather than re-multiplying keeps the reference O(1) in iterations
            # while matching what an iterated kernel would produce.
            out = out * float(spec.iterations)
        return out

    def compute_slice(
        self, spec: TaskSpec, buffers: Buffers, begin: int, end: int
    ) -> np.ndarray:
        A, B = buffers.inputs["A"], buffers.inputs["B"]
        acc = np.float32 if A.dtype == np.float16 else A.dtype
        scale = float(spec.iterations)
        if spec.split_axis == "K":
            # Full-size partial over a slab of the inner dimension.
            part = A[:, begin:end].astype(acc) @ B[begin:end, :].astype(acc)
        else:
            # Disjoint output rows.
            part = A[begin:end, :].astype(acc) @ B.astype(acc)
        return part * scale if spec.iterations > 1 else part

    def merge(
        self, spec: TaskSpec, partials: Sequence[np.ndarray],
        ranges: Sequence[tuple[int, int]],
    ) -> np.ndarray:
        if spec.split_axis == "K":
            out = partials[0].copy()
            for part in partials[1:]:
                out += part
            return out
        return np.concatenate([p for p in partials if p.shape[0] > 0], axis=0)

    def reduction_depth(self, spec: TaskSpec) -> int:
        return int(spec.dims["K"])

    def spec(self, M: int = 4096, N: int = 4096, K: int = 4096, **kw) -> TaskSpec:
        split_k = kw.pop("split_k", False)
        return TaskSpec(
            kind=KernelClass.MATMUL,
            dims={"M": M, "N": N, "K": K},
            divisible_dim=1 if split_k else 0,
            merge=Merge.SUM if split_k else Merge.CONCAT,
            **kw,
        )

    def cuda_kernel(self, spec: TaskSpec) -> str:
        ctype = spec.dtype.c_name
        acc = "float" if spec.dtype in (DType.FP16, DType.BF16, DType.FP32) else ctype
        return f"""
// Tiled GEMM over a row band of A.  `m_begin`/`m_count` describe this device's
// share along M; `k_begin`/`k_count` describe it along K.  One kernel serves
// both split axes so the generated orchestration differs only in which extents
// it passes -- the decision-parameter contract chooses, the kernel does not.
#define GPUHIVE_TILE 16

extern "C" __global__ void gpuhive_matmul(
    {acc}* __restrict__ C, const {ctype}* __restrict__ A,
    const {ctype}* __restrict__ B,
    int M, int N, int K,
    int m_begin, int m_count, int k_begin, int k_count,
    int lda, int ldb, int ldc, int iterations)
{{
    __shared__ {acc} As[GPUHIVE_TILE][GPUHIVE_TILE];
    __shared__ {acc} Bs[GPUHIVE_TILE][GPUHIVE_TILE];

    const int row = blockIdx.y * GPUHIVE_TILE + threadIdx.y;   // within the band
    const int col = blockIdx.x * GPUHIVE_TILE + threadIdx.x;

    {acc} acc = ({acc})0;
    const int tiles = (k_count + GPUHIVE_TILE - 1) / GPUHIVE_TILE;
    for (int t = 0; t < tiles; ++t) {{
        const int ka = t * GPUHIVE_TILE + threadIdx.x;
        const int kb = t * GPUHIVE_TILE + threadIdx.y;
        // Bounds guards on every shared-memory load: a band whose extent is not
        // a multiple of the tile is the common case, not the exception.
        As[threadIdx.y][threadIdx.x] =
            (row < m_count && ka < k_count)
                ? ({acc})A[(size_t)(m_begin + row) * lda + (k_begin + ka)] : ({acc})0;
        Bs[threadIdx.y][threadIdx.x] =
            (kb < k_count && col < N)
                ? ({acc})B[(size_t)(k_begin + kb) * ldb + col] : ({acc})0;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < GPUHIVE_TILE; ++i) {{
            acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }}
        __syncthreads();
    }}
    if (row >= m_count || col >= N) return;
    C[(size_t)row * ldc + col] = acc * ({acc})iterations;
}}
"""


REGISTRY.register(MatmulWorkload())
