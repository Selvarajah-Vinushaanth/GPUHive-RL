"""Batched neural-network inference -- the workload with the largest replicated
input relative to its divisible input, and therefore the one that most often
tells the agent *not* to recruit another device.

An ``L``-layer MLP with ReLU: ``h <- relu(h @ W_l)`` for ``l = 0..L-1``, over a
batch of ``B`` rows of width ``hidden``.

Split along B, each device owns disjoint rows and produces disjoint rows, so the
merge is a concatenation.  But **every device needs the whole weight stack**:
``L * hidden^2`` elements.  For ``B = 1024``, ``L = 8``, ``hidden = 1024`` the
batch is 4 MB and the weights are 32 MB, so an extra participant costs eight
times the input it saves.  This is the concrete case behind Sec. 1.2's "more
devices are not always better", and a policy that has learned it will decline to
split small batches while happily splitting large ones -- the crossover the
proposal predicts the agent will discover from reward alone.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from gpuhive.core import DType, KernelClass, Merge, TaskSpec
from gpuhive_workloads.base import Buffers, REGISTRY, Workload


class BatchedInferWorkload(Workload):
    kind = KernelClass.BATCHED_INFER
    dim_names = ("B", "layers", "hidden")

    def make_buffers(self, spec: TaskSpec, rng: np.random.Generator) -> Buffers:
        d = spec.dims
        B, L, Hd = d["B"], d["layers"], d["hidden"]
        dtype = np.dtype(spec.dtype.numpy_name)
        x = (rng.random((B, Hd), dtype=np.float32) - 0.5).astype(dtype)
        # He-style scaling keeps activations O(1) through L layers, so a
        # correctness failure is a bug rather than an overflow or a collapse to
        # zero that would make any comparison pass trivially.
        scale = np.float32(np.sqrt(2.0 / Hd))
        w = ((rng.standard_normal((L, Hd, Hd), dtype=np.float32)) * scale).astype(dtype)
        return Buffers(
            inputs={"x": x, "w": w},
            output_shape=(B, Hd),
            output_dtype=np.dtype(np.float32),
        )

    @staticmethod
    def _forward(x: np.ndarray, w: np.ndarray, iterations: int) -> np.ndarray:
        h = x.astype(np.float32)
        for _ in range(max(1, iterations)):
            for layer in w:
                h = np.maximum(h @ layer.astype(np.float32), 0.0)
        return h

    def reference(self, spec: TaskSpec, buffers: Buffers) -> np.ndarray:
        return self._forward(buffers.inputs["x"], buffers.inputs["w"], spec.iterations)

    def compute_slice(
        self, spec: TaskSpec, buffers: Buffers, begin: int, end: int
    ) -> np.ndarray:
        if end <= begin:
            return np.zeros((0, spec.dims["hidden"]), dtype=np.float32)
        return self._forward(
            buffers.inputs["x"][begin:end], buffers.inputs["w"], spec.iterations
        )

    def merge(
        self, spec: TaskSpec, partials: Sequence[np.ndarray],
        ranges: Sequence[tuple[int, int]],
    ) -> np.ndarray:
        return np.concatenate([p for p in partials if p.shape[0] > 0], axis=0)

    def reduction_depth(self, spec: TaskSpec) -> int:
        return int(spec.dims["hidden"] * spec.dims["layers"])

    def spec(self, B: int = 1024, layers: int = 4, hidden: int = 512, **kw) -> TaskSpec:
        return TaskSpec(
            kind=KernelClass.BATCHED_INFER,
            dims={"B": B, "layers": layers, "hidden": hidden},
            divisible_dim=0, merge=Merge.CONCAT, **kw,
        )

    def cuda_kernel(self, spec: TaskSpec) -> str:
        ctype = spec.dtype.c_name
        return f"""
// One MLP layer over this device's slice of the batch, fused with ReLU.
// The orchestration launches it `layers * iterations` times, ping-ponging the
// two activation buffers; the weight stack is resident on every participant.
#define GPUHIVE_TILE 16

extern "C" __global__ void gpuhive_mlp_layer(
    float* __restrict__ out, const float* __restrict__ in,
    const {ctype}* __restrict__ weight,
    int rows, int hidden, int apply_relu)
{{
    __shared__ float As[GPUHIVE_TILE][GPUHIVE_TILE];
    __shared__ float Bs[GPUHIVE_TILE][GPUHIVE_TILE];

    const int row = blockIdx.y * GPUHIVE_TILE + threadIdx.y;
    const int col = blockIdx.x * GPUHIVE_TILE + threadIdx.x;
    float acc = 0.0f;

    const int tiles = (hidden + GPUHIVE_TILE - 1) / GPUHIVE_TILE;
    for (int t = 0; t < tiles; ++t) {{
        const int ka = t * GPUHIVE_TILE + threadIdx.x;
        const int kb = t * GPUHIVE_TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (row < rows && ka < hidden) ? in[(size_t)row * hidden + ka] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (kb < hidden && col < hidden)
                ? (float)weight[(size_t)kb * hidden + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < GPUHIVE_TILE; ++i) acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        __syncthreads();
    }}
    if (row >= rows || col >= hidden) return;        // bounds guard
    out[(size_t)row * hidden + col] = apply_relu ? fmaxf(acc, 0.0f) : acc;
}}
"""


REGISTRY.register(BatchedInferWorkload())
