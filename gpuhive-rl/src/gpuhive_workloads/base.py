"""What every workload class must provide."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from gpuhive.core import DType, KernelClass, Merge, TaskSpec


@dataclass
class Buffers:
    """The concrete arrays one task operates on.

    ``inputs`` are named so a partitioned implementation can say *which* input it
    is slicing without positional guesswork -- ``"A"`` is split along M while
    ``"B"`` is replicated, and getting that backwards produces a wrong answer that
    still runs.
    """

    inputs: dict[str, np.ndarray]
    output_shape: tuple[int, ...]
    output_dtype: np.dtype

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.inputs.values())


class Workload(abc.ABC):
    """One of the five divisible workload classes."""

    #: The kernel class this workload implements.
    kind: KernelClass = KernelClass.CUSTOM
    #: Axis names in ``TaskSpec.dims``, in the order the CUDA kernel expects.
    dim_names: tuple[str, ...] = ()

    # ------------------------------------------------------------ data setup
    @abc.abstractmethod
    def make_buffers(self, spec: TaskSpec, rng: np.random.Generator) -> Buffers:
        """Allocate and fill the input arrays for *spec*."""

    @abc.abstractmethod
    def reference(self, spec: TaskSpec, buffers: Buffers) -> np.ndarray:
        """Single-device ground truth.  Deliberately the simplest correct code."""

    @abc.abstractmethod
    def compute_slice(
        self, spec: TaskSpec, buffers: Buffers, begin: int, end: int
    ) -> np.ndarray:
        """Compute the partial result for units ``[begin, end)`` of the split axis.

        This is what one device does with its share.  For a concat merge the
        return value is that device's disjoint slice of the output; for a
        reduction merge it is a full-size partial that will be reduced.
        """

    @abc.abstractmethod
    def merge(
        self, spec: TaskSpec, partials: Sequence[np.ndarray], ranges: Sequence[tuple[int, int]]
    ) -> np.ndarray:
        """Combine per-device partials into the final result."""

    # -------------------------------------------------------- code generation
    def cuda_kernel(self, spec: TaskSpec) -> str:
        """CUDA source for the single-device kernel this class launches.

        Optional, and empty by default. Requiring it made ``cuda_kernel`` the
        one abstract method a workload author could not skip, which contradicts
        the arrangement the framework is for: the author describes the task in
        Python and the code-generation plane produces the CUDA. Anyone forced to
        write a kernel to define a workload has already done the work the
        framework exists to remove.

        Supplying one is still worth doing where a good kernel already exists.
        It is offered to the generator as a reference implementation to
        orchestrate rather than reinvent, which is a much easier request than
        "write a correct kernel and a correct multi-device orchestration".
        """
        return ""

    def kernel_name(self, spec: TaskSpec) -> str:
        return f"gpuhive_{self.kind.value}"

    def kernel_signature(self, spec: TaskSpec) -> str:
        """Signature string used in the code-cache key."""
        return f"{self.kernel_name(spec)}/{spec.dtype.value}"

    # ------------------------------------------------------------- tolerances
    def tolerance(self, spec: TaskSpec) -> tuple[float, float]:
        """``(atol, rtol)`` for the numerical correctness check.

        Partitioning changes the *order* of floating-point accumulation, so bit
        exactness is not a legitimate requirement -- the tolerance has to scale
        with the reduction depth or the check will fail on correct code.  For a
        reduction of depth ``K`` in fp32 the accumulated error grows roughly as
        ``sqrt(K) * eps``.
        """
        eps = {DType.FP16: 1e-3, DType.BF16: 8e-3, DType.FP32: 1.2e-7, DType.FP64: 2.3e-16}
        base = eps.get(spec.dtype, 1e-6)
        depth = max(1, self.reduction_depth(spec))
        rtol = float(base * 8.0 * np.sqrt(depth))
        return float(rtol * 10.0), rtol

    def reduction_depth(self, spec: TaskSpec) -> int:
        """How many values are summed into one output element."""
        return 1

    # ------------------------------------------------------------------ specs
    def spec(self, **dims: int) -> TaskSpec:
        """Build a well-formed :class:`TaskSpec` for this class."""
        raise NotImplementedError

    def describe(self) -> str:
        return f"{self.kind.value} over dims {self.dim_names}"


class WorkloadRegistry(dict):
    """Name -> workload instance."""

    def register(self, workload: Workload) -> Workload:
        self[workload.kind.value] = workload
        return workload


REGISTRY = WorkloadRegistry()


def get_workload(kind: KernelClass | str) -> Workload:
    key = kind.value if isinstance(kind, KernelClass) else str(kind)
    if key not in REGISTRY:
        raise KeyError(f"no workload registered for {key!r}; have {sorted(REGISTRY)}")
    return REGISTRY[key]
