"""Iterative 5-point stencil -- the workload with a halo, and therefore the one
that makes communication topology matter *during* execution rather than only at
the merge.

``u'[i,j] = c0*u[i,j] + c1*(u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1])``, repeated
``steps`` times.

Split along H, device *d* owns rows ``[begin, end)`` but must read ``halo`` rows
on each side belonging to its neighbours.  Those rows are exchanged **every
step**, so unlike every other class in the suite the communication cost scales
with the iteration count and not just with the output size.  A partitioning that
puts a boundary across a slow link therefore pays for it ``steps`` times over,
which is precisely the effect Sec. 2.4.3 describes and the reason ``comm_path``
belongs in the action rather than in the execution layer's defaults.

Memory-bandwidth bound (AI ~0.6), so like the reduction it ranks devices by
bandwidth rather than by FLOPs.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from gpuhive.core import DType, KernelClass, Merge, TaskSpec
from gpuhive_workloads.base import Buffers, REGISTRY, Workload

#: Coefficients of the 5-point Laplacian update.  Chosen to be stable (the
#: iteration is an averaging filter, so values stay bounded) -- a diverging
#: stencil would make the correctness check meaningless at large step counts.
_C0 = np.float32(0.6)
_C1 = np.float32(0.1)


class StencilWorkload(Workload):
    kind = KernelClass.STENCIL
    dim_names = ("H", "W")

    def make_buffers(self, spec: TaskSpec, rng: np.random.Generator) -> Buffers:
        H, W = spec.dims["H"], spec.dims["W"]
        dtype = np.dtype(spec.dtype.numpy_name)
        u = rng.random((H, W), dtype=np.float32).astype(dtype)
        return Buffers(inputs={"u": u}, output_shape=(H, W), output_dtype=dtype)

    @staticmethod
    def _sweep(u: np.ndarray, steps: int) -> np.ndarray:
        """Apply *steps* stencil updates with fixed (Dirichlet) boundaries."""
        cur = u.astype(np.float32, copy=True)
        for _ in range(steps):
            nxt = cur.copy()
            nxt[1:-1, 1:-1] = (
                _C0 * cur[1:-1, 1:-1]
                + _C1 * (cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:])
            )
            cur = nxt
        return cur

    def _steps(self, spec: TaskSpec) -> int:
        return max(1, int(spec.dims.get("steps", 1)) * max(1, spec.iterations))

    def reference(self, spec: TaskSpec, buffers: Buffers) -> np.ndarray:
        return self._sweep(buffers.inputs["u"], self._steps(spec))

    def compute_slice(
        self, spec: TaskSpec, buffers: Buffers, begin: int, end: int
    ) -> np.ndarray:
        """Compute rows ``[begin, end)`` after all steps.

        The halo needed grows with the step count: after ``s`` steps a row
        depends on rows up to ``s`` away.  Taking the full dependency cone here
        rather than exchanging once per step is *mathematically* equivalent and
        is what lets the CPU backend verify correctness exactly; the real
        execution layer exchanges per step instead, trading redundant compute for
        communication.  Which of the two a generated implementation uses is an
        execution-layer choice, and the results must agree either way -- that
        agreement is what this reference establishes.
        """
        u = buffers.inputs["u"]
        H = u.shape[0]
        steps = self._steps(spec)
        halo = max(spec.halo, steps)
        lo = max(0, begin - halo)
        hi = min(H, end + halo)
        if end <= begin:
            return np.zeros((0, u.shape[1]), dtype=np.float32)

        # Rows outside [lo, hi) are unreachable within `steps` updates, but the
        # domain boundary is fixed, so an interior sub-block must be swept with
        # its own outer rows held fixed only if they are genuinely the domain
        # boundary.  Sweeping the padded block and cropping reproduces the global
        # result exactly for the interior; edge blocks inherit the true boundary.
        block = u[lo:hi]
        swept = self._sweep(block, steps)
        return swept[begin - lo: end - lo]

    def merge(
        self, spec: TaskSpec, partials: Sequence[np.ndarray],
        ranges: Sequence[tuple[int, int]],
    ) -> np.ndarray:
        return np.concatenate([p for p in partials if p.shape[0] > 0], axis=0)

    def reduction_depth(self, spec: TaskSpec) -> int:
        return 5 * self._steps(spec)

    def tolerance(self, spec: TaskSpec) -> tuple[float, float]:
        # The stencil is an averaging (contractive) operator, so errors decay
        # rather than accumulate; a depth-scaled tolerance would be far too
        # loose. Use a fixed, tight bound instead.
        base = {DType.FP16: 3e-3, DType.BF16: 2e-2}.get(spec.dtype, 2e-5)
        return float(base), float(base)

    def spec(self, H: int = 4096, W: int = 4096, steps: int = 8, **kw) -> TaskSpec:
        kw.setdefault("halo", 1)
        return TaskSpec(
            kind=KernelClass.STENCIL,
            dims={"H": H, "W": W, "steps": steps},
            divisible_dim=0, merge=Merge.CONCAT,
            attrs={"stencil_points": 5}, **kw,
        )

    def cuda_kernel(self, spec: TaskSpec) -> str:
        ctype = spec.dtype.c_name
        return f"""
// One stencil step over this device's row band, reading `halo` rows above and
// below from the neighbour buffers.  The band-local row index is offset by
// `halo` in the padded buffer, so index 0 of the output corresponds to global
// row `row_begin`.
extern "C" __global__ void gpuhive_stencil_step(
    {ctype}* __restrict__ dst, const {ctype}* __restrict__ src,
    int rows, int cols, int halo, int row_begin, int row_total)
{{
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;               // bounds guard

    const int pr = r + halo;                          // padded row index
    const size_t idx = (size_t)pr * cols + c;
    const int gr = row_begin + r;                     // global row

    // Domain boundary is held fixed; interior cells read their four neighbours,
    // which for the first and last `halo` rows of the band live in the halo the
    // neighbour device supplied.
    if (gr == 0 || gr == row_total - 1 || c == 0 || c == cols - 1) {{
        dst[idx] = src[idx];
        return;
    }}
    dst[idx] = ({ctype})({_C0!r}f * (float)src[idx]
        + {_C1!r}f * ((float)src[idx - cols] + (float)src[idx + cols]
                    + (float)src[idx - 1]    + (float)src[idx + 1]));
}}
"""


REGISTRY.register(StencilWorkload())
