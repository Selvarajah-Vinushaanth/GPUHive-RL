"""What the programmer declares, and what the framework derives from it.

:class:`TaskSpec` is the *entry path* of Sec. 3.6.2 -- the structural information
the framework cannot infer from a CUDA kernel: which dimension may be divided,
how partial results combine, and how wide a halo the kernel reads.  Everything
else (work volume, data volume, arithmetic intensity, memory requirement) is
*derived* by :meth:`TaskSpec.describe`, which is the "task information extractor"
of Sec. 3.3 component (2).

The split is deliberate.  Anything in :class:`TaskSpec` is a promise made by the
programmer and cannot be checked cheaply; anything in :class:`TaskDescriptor` is
computed by the framework and is therefore trustworthy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Mapping, Sequence

from gpuhive.core.enums import DType, KernelClass, Merge
from gpuhive.core.errors import ContractViolation


def _as_int(value: Any, name: str, minimum: int = 1) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ContractViolation(f"{name} must be an integer, got {value!r}") from exc
    if out < minimum:
        raise ContractViolation(f"{name} must be >= {minimum}, got {out}")
    return out


@dataclass
class TaskSpec:
    """A task submitted through :meth:`gpuhive.runtime.Agent.optimize`.

    Mirrors the C++ ``gpuopt::TaskSpec`` of Figure 8 field for field, so a task
    can cross the language boundary without translation.

    Parameters
    ----------
    kind:
        Workload class.  Determines the reference implementation, the code
        template and part of the cache key.
    dims:
        Problem extents, named per kernel class.  ``matmul`` uses ``M``/``N``/``K``,
        ``conv2d`` uses ``N``/``C``/``H``/``W``/``K``/``R``/``S``, ``stencil`` uses
        ``H``/``W``/``steps``, ``reduce`` uses ``N``, ``batched_infer`` uses
        ``B``/``layers``/``hidden``.
    dtype:
        Element type of the inputs and outputs.
    divisible_dim:
        Index into :attr:`divisible_axes` naming the axis that may be split.
        ``-1`` declares the task indivisible, which forces single-device
        execution regardless of what the policy would prefer.
    merge:
        How per-device partial results combine.
    halo:
        Number of boundary elements each device must additionally read from its
        neighbours' shares.  Non-zero only for stencils; drives the halo-exchange
        term of the cost model and the generated communication code.
    iterations:
        How many times the kernel body runs over the same data (stencil sweeps,
        training steps).  Multiplies compute but not the input transfer, which is
        exactly the regime in which multi-GPU execution pays off.
    name:
        Human label used in logs and evaluation tables.
    kernel_signature:
        Free-form signature of the programmer's kernel (e.g.
        ``"void saxpy(float*, const float*, int)"``).  Part of the cache key so
        that two different kernels of the same class never share a binary.
    kernel_source:
        Optional CUDA source for the single-device kernel.  When present the
        code-generation plane wraps it; when absent a built-in kernel for the
        declared class is used.
    attrs:
        Free-form extras passed through to code generation (e.g. ``stride``).
    """

    kind: KernelClass | str = KernelClass.CUSTOM
    dims: Mapping[str, int] = field(default_factory=dict)
    dtype: DType | str = DType.FP32
    divisible_dim: int = 0
    merge: Merge | str = Merge.CONCAT
    halo: int = 0
    iterations: int = 1
    name: str = ""
    kernel_signature: str = ""
    kernel_source: str | None = None
    attrs: Mapping[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ setup
    def __post_init__(self) -> None:
        self.kind = KernelClass.coerce(self.kind)
        self.dtype = DType.coerce(self.dtype)
        self.merge = Merge.coerce(self.merge)
        self.dims = {str(k): _as_int(v, f"dims[{k}]") for k, v in dict(self.dims).items()}
        self.halo = _as_int(self.halo, "halo", minimum=0)
        self.iterations = _as_int(self.iterations, "iterations")
        self.attrs = dict(self.attrs)
        if not self.name:
            self.name = f"{self.kind.value}-" + "x".join(
                str(self.dims[k]) for k in self._axis_names() if k in self.dims
            )
        if not self.kernel_signature:
            self.kernel_signature = f"builtin::{self.kind.value}/{self.dtype.value}"
        self._check_dims()
        axes = self.divisible_axes
        if self.divisible_dim < -1 or self.divisible_dim >= len(axes):
            raise ContractViolation(
                f"divisible_dim={self.divisible_dim} out of range for {self.kind.value} "
                f"(axes {axes})"
            )
        if self.halo and self.kind is not KernelClass.STENCIL:
            # Not fatal, but the cost model only knows how to price a stencil halo.
            self.attrs.setdefault("halo_warning", True)

    _REQUIRED_DIMS: dict[KernelClass, tuple[str, ...]] = None  # set below

    @classmethod
    def _required(cls, kind: KernelClass) -> tuple[str, ...]:
        return {
            KernelClass.MATMUL: ("M", "N", "K"),
            KernelClass.CONV2D: ("N", "C", "H", "W", "K", "R", "S"),
            KernelClass.STENCIL: ("H", "W"),
            KernelClass.REDUCE: ("N",),
            KernelClass.BATCHED_INFER: ("B", "layers", "hidden"),
            KernelClass.CUSTOM: ("N",),
        }[kind]

    def _axis_names(self) -> tuple[str, ...]:
        return self._required(self.kind)

    def _check_dims(self) -> None:
        missing = [d for d in self._required(self.kind) if d not in self.dims]
        if missing:
            raise ContractViolation(
                f"{self.kind.value} task requires dims {missing} (got {sorted(self.dims)})"
            )

    # ------------------------------------------------------- derived geometry
    @property
    def divisible_axes(self) -> tuple[str, ...]:
        """Axes along which this kernel class may legally be partitioned.

        This is the framework's own knowledge of each class -- a matmul may be
        split along M (rows of A, disjoint output rows) or along K (an inner
        reduction requiring a sum-merge), but never along N without transposing
        the output layout; a stencil may be split along H with a halo.
        """
        return {
            KernelClass.MATMUL: ("M", "K"),
            KernelClass.CONV2D: ("N", "H"),
            KernelClass.STENCIL: ("H",),
            KernelClass.REDUCE: ("N",),
            KernelClass.BATCHED_INFER: ("B",),
            KernelClass.CUSTOM: ("N",),
        }[self.kind]

    @property
    def split_axis(self) -> str | None:
        """Name of the axis actually being split, or ``None`` if indivisible."""
        if self.divisible_dim < 0:
            return None
        return self.divisible_axes[self.divisible_dim]

    @property
    def divisible(self) -> bool:
        return self.divisible_dim >= 0 and self.split_extent > 1

    @property
    def split_extent(self) -> int:
        """Number of indivisible units along the split axis."""
        axis = self.split_axis
        if axis is None:
            return 1
        return int(self.dims[axis])

    @property
    def implied_merge(self) -> Merge:
        """The merge the geometry demands, which may differ from the declared one.

        Splitting a matmul along K makes every device produce a full-size partial
        that must be summed; splitting along M produces disjoint row blocks that
        concatenate.  The validator compares this against :attr:`merge` and
        rejects the mismatch rather than silently producing a wrong answer.
        """
        if not self.divisible:
            return Merge.CONCAT
        if self.kind is KernelClass.MATMUL:
            return Merge.SUM if self.split_axis == "K" else Merge.CONCAT
        if self.kind is KernelClass.REDUCE:
            return Merge.SUM if self.merge is Merge.CONCAT else self.merge
        return Merge.CONCAT if self.merge is Merge.CONCAT else self.merge

    # ------------------------------------------------------------ work / bytes
    @property
    def flops(self) -> float:
        """Total floating-point work ``W`` of Eq. (1), in FLOPs."""
        d = self.dims
        it = self.iterations
        if self.kind is KernelClass.MATMUL:
            return 2.0 * d["M"] * d["N"] * d["K"] * it
        if self.kind is KernelClass.CONV2D:
            out_h = d["H"] - d["R"] + 1
            out_w = d["W"] - d["S"] + 1
            return 2.0 * d["N"] * d["K"] * out_h * out_w * d["C"] * d["R"] * d["S"] * it
        if self.kind is KernelClass.STENCIL:
            points = int(self.attrs.get("stencil_points", 5))
            steps = int(d.get("steps", 1))
            return 2.0 * d["H"] * d["W"] * points * steps * it
        if self.kind is KernelClass.REDUCE:
            return 1.0 * d["N"] * it
        if self.kind is KernelClass.BATCHED_INFER:
            return 2.0 * d["B"] * d["layers"] * d["hidden"] * d["hidden"] * it
        return float(d.get("N", 1)) * float(self.attrs.get("flops_per_element", 2.0)) * it

    @property
    def input_bytes(self) -> int:
        """Input data volume ``D`` of Eq. (1), in bytes."""
        d = self.dims
        w = self.dtype.itemsize
        if self.kind is KernelClass.MATMUL:
            return w * (d["M"] * d["K"] + d["K"] * d["N"])
        if self.kind is KernelClass.CONV2D:
            return w * (d["N"] * d["C"] * d["H"] * d["W"] + d["K"] * d["C"] * d["R"] * d["S"])
        if self.kind is KernelClass.STENCIL:
            return w * d["H"] * d["W"]
        if self.kind is KernelClass.REDUCE:
            return w * d["N"]
        if self.kind is KernelClass.BATCHED_INFER:
            return w * (d["B"] * d["hidden"] + d["layers"] * d["hidden"] * d["hidden"])
        return w * d.get("N", 1)

    @property
    def output_bytes(self) -> int:
        """Result volume returned to the application, in bytes."""
        d = self.dims
        w = self.dtype.itemsize
        if self.kind is KernelClass.MATMUL:
            return w * d["M"] * d["N"]
        if self.kind is KernelClass.CONV2D:
            return w * d["N"] * d["K"] * (d["H"] - d["R"] + 1) * (d["W"] - d["S"] + 1)
        if self.kind is KernelClass.STENCIL:
            return w * d["H"] * d["W"]
        if self.kind is KernelClass.REDUCE:
            return w * int(self.attrs.get("reduce_outputs", 1))
        if self.kind is KernelClass.BATCHED_INFER:
            return w * d["B"] * d["hidden"]
        return w * d.get("N", 1)

    @property
    def replicated_bytes(self) -> int:
        """Input bytes every participating device needs a *full copy* of.

        A matmul split along M gives each device its own rows of A but the whole
        of B; the whole of B is therefore replicated.  This term is what makes
        recruiting an extra device cost more than 1/M of the transfer, and it is
        the reason the agent must be able to decline to parallelise.
        """
        d = self.dims
        w = self.dtype.itemsize
        if self.kind is KernelClass.MATMUL:
            return w * d["K"] * d["N"] if self.split_axis == "M" else 0
        if self.kind is KernelClass.CONV2D:
            return w * d["K"] * d["C"] * d["R"] * d["S"]
        if self.kind is KernelClass.BATCHED_INFER:
            return w * d["layers"] * d["hidden"] * d["hidden"]
        return 0

    @property
    def memory_bytes(self) -> int:
        """Peak device memory for the whole task on one device."""
        working = int(self.attrs.get("workspace_bytes", 0))
        return self.input_bytes + self.output_bytes + working

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per byte of **input data**, i.e. ``W / D`` from Eq. (1).

        Not the roofline arithmetic intensity, and the difference matters enough
        to be worth stating: the roofline quantity is FLOPs per byte of *DRAM
        traffic*, which counts every re-read of a tile during execution and is a
        property of how the kernel is written.  This is FLOPs per byte the task
        *ships*, which is a property of the problem and is what the decision
        plane needs -- it says how much compute each transferred byte buys, and
        therefore whether spreading the task can pay for the transfer it adds.

        The two differ by more than an order of magnitude for a tiled GEMM (1024
        against 64 here), so they are deliberately kept apart:
        :data:`gpuhive.telemetry.profiles.CLASS_INTENSITY` holds the roofline
        figure and is used only to derive device throughput.
        """
        return self.flops / max(1.0, float(self.input_bytes))

    # ----------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        out = asdict(self)
        out["kind"] = self.kind.value
        out["dtype"] = self.dtype.value
        out["merge"] = self.merge.value
        out["dims"] = dict(self.dims)
        out["attrs"] = dict(self.attrs)
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TaskSpec":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})

    def describe(self) -> "TaskDescriptor":
        """Run the task-information extractor (Sec. 3.3, component 2)."""
        return TaskDescriptor.from_spec(self)

    def scaled(self, factor: float, axis: str | None = None) -> "TaskSpec":
        """Return a copy with one axis scaled -- used to sweep problem sizes."""
        axis = axis or (self.split_axis or next(iter(self.dims)))
        dims = dict(self.dims)
        dims[axis] = max(1, int(round(dims[axis] * factor)))
        payload = self.to_dict()
        payload["dims"] = dims
        payload["name"] = ""
        return TaskSpec.from_dict(payload)


@dataclass(frozen=True)
class TaskDescriptor:
    """Derived, framework-computed view of a task -- the ``q_t`` of Sec. 3.5.2.

    Every field is a number the RL agent can consume directly.  ``history_conf``
    is the only field that is not a property of the task alone: it records how
    much measured history the runtime holds for this (kernel class, size) region,
    so the policy can be more conservative on tasks it has never seen.
    """

    kernel_class: KernelClass
    dtype: DType
    merge: Merge
    #: Total work W (FLOPs).
    work: float
    #: Input data volume D (bytes).
    data_bytes: int
    #: Result volume (bytes).
    output_bytes: int
    #: Bytes replicated to every participant regardless of its share.
    replicated_bytes: int
    #: Peak single-device memory requirement (bytes).
    memory_bytes: int
    #: FLOPs per input byte.
    intensity: float
    #: Whether the task may be split at all.
    divisible: bool
    #: Number of indivisible units along the split axis.
    split_extent: int
    #: Halo width in elements (0 for non-stencils).
    halo: int
    #: Kernel-body repetitions.
    iterations: int
    #: Confidence in the throughput history for this task region, in [0, 1].
    history_conf: float = 0.0
    #: Cache-key component; never used as a learning feature.
    kernel_signature: str = ""
    name: str = ""

    @classmethod
    def from_spec(cls, spec: TaskSpec, history_conf: float = 0.0) -> "TaskDescriptor":
        return cls(
            kernel_class=spec.kind,
            dtype=spec.dtype,
            merge=spec.implied_merge,
            work=spec.flops,
            data_bytes=spec.input_bytes,
            output_bytes=spec.output_bytes,
            replicated_bytes=spec.replicated_bytes,
            memory_bytes=spec.memory_bytes,
            intensity=spec.arithmetic_intensity,
            divisible=spec.divisible,
            split_extent=spec.split_extent,
            halo=spec.halo,
            iterations=spec.iterations,
            history_conf=float(history_conf),
            kernel_signature=spec.kernel_signature,
            name=spec.name,
        )

    def with_history(self, confidence: float) -> "TaskDescriptor":
        from dataclasses import replace

        return replace(self, history_conf=float(min(1.0, max(0.0, confidence))))

    # Log-scaled features keep the observation numerically sane across the eight
    # orders of magnitude that separate a 1 K reduction from a 100 K matmul.
    @property
    def log_work(self) -> float:
        return math.log10(max(1.0, self.work))

    @property
    def log_bytes(self) -> float:
        return math.log10(max(1.0, float(self.data_bytes)))

    @property
    def log_mem(self) -> float:
        return math.log10(max(1.0, float(self.memory_bytes)))

    @property
    def log_intensity(self) -> float:
        return math.log10(max(1e-6, self.intensity))

    def to_dict(self) -> dict:
        out = asdict(self)
        out["kernel_class"] = self.kernel_class.value
        out["dtype"] = self.dtype.value
        out["merge"] = self.merge.value
        return out


TaskSpec._REQUIRED_DIMS = {k: TaskSpec._required(k) for k in KernelClass}
