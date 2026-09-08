"""Closed vocabularies used by the decision-parameter contract.

Every enum here is *closed on purpose*: the action space of the RL agent is
defined by these sets, the security validator checks membership in them, and the
code-generation templates are indexed by them.  Adding a member is a contract
change (see :data:`gpuhive.core.version.CONTRACT_VERSION`).
"""

from __future__ import annotations

from enum import Enum


class _StrEnum(str, Enum):
    """Enum whose members compare equal to their own string value."""

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value

    @classmethod
    def coerce(cls, value):
        """Accept a member, its ``.value``, or a case-insensitive name."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            for member in cls:
                if value == member.value or value.upper() == member.name:
                    return member
        raise ValueError(f"{value!r} is not a valid {cls.__name__}")


class DType(_StrEnum):
    """Element types the execution layer knows how to allocate and transfer."""

    FP16 = "fp16"
    BF16 = "bf16"
    FP32 = "fp32"
    FP64 = "fp64"
    INT8 = "int8"
    INT32 = "int32"

    @property
    def itemsize(self) -> int:
        return {
            DType.FP16: 2,
            DType.BF16: 2,
            DType.FP32: 4,
            DType.FP64: 8,
            DType.INT8: 1,
            DType.INT32: 4,
        }[self]

    @property
    def numpy_name(self) -> str:
        # bf16 has no numpy equivalent; the reference path widens it to fp32.
        return {
            DType.FP16: "float16",
            DType.BF16: "float32",
            DType.FP32: "float32",
            DType.FP64: "float64",
            DType.INT8: "int8",
            DType.INT32: "int32",
        }[self]

    @property
    def c_name(self) -> str:
        return {
            DType.FP16: "__half",
            DType.BF16: "__nv_bfloat16",
            DType.FP32: "float",
            DType.FP64: "double",
            DType.INT8: "signed char",
            DType.INT32: "int",
        }[self]

    @property
    def nccl_name(self) -> str:
        return {
            DType.FP16: "ncclFloat16",
            DType.BF16: "ncclBfloat16",
            DType.FP32: "ncclFloat32",
            DType.FP64: "ncclFloat64",
            DType.INT8: "ncclInt8",
            DType.INT32: "ncclInt32",
        }[self]


class Merge(_StrEnum):
    """How partial results from participating devices combine.

    This is declared by the programmer (the framework cannot infer it) and it is
    what makes the merge cost of Eq. (1) concrete.
    """

    #: Disjoint output slices, concatenated in device order. No reduction.
    CONCAT = "concat"
    #: Every device produces a full-size partial that is summed elementwise.
    SUM = "sum"
    #: Elementwise maximum over full-size partials.
    MAX = "max"
    #: Elementwise minimum over full-size partials.
    MIN = "min"
    #: Sum then divide by the number of contributing elements.
    MEAN = "mean"
    #: Programmer-supplied merge; the framework only gathers to host.
    CUSTOM = "custom"

    @property
    def is_reduction(self) -> bool:
        return self in (Merge.SUM, Merge.MAX, Merge.MIN, Merge.MEAN)

    @property
    def nccl_op(self) -> str | None:
        return {
            Merge.SUM: "ncclSum",
            Merge.MAX: "ncclMax",
            Merge.MIN: "ncclMin",
            Merge.MEAN: "ncclAvg",
        }.get(self)


class KernelClass(_StrEnum):
    """The five divisible workload classes of the evaluation plan (Sec. 3.9.1).

    The class is part of the code-cache key and is a categorical feature of the
    RL state, because relative device throughput is a property of the *kernel*
    and not of the hardware alone.
    """

    MATMUL = "matmul"
    CONV2D = "conv2d"
    STENCIL = "stencil"
    REDUCE = "reduce"
    BATCHED_INFER = "batched_infer"
    #: Escape hatch for a user kernel that does not match the five classes.
    CUSTOM = "custom"

    @property
    def index(self) -> int:
        return list(KernelClass).index(self)


class ExecutionMode(_StrEnum):
    """The small declared set of execution strategies (Sec. 3.5.3, item 4)."""

    #: One device does all the work; no partitioning, transfer or merge.
    SINGLE_DEVICE = "single_device"
    #: Each device gets a contiguous share, one launch per device.
    DATA_PARALLEL = "data_parallel"
    #: Each device's share is issued as ``chunk_size`` sub-chunks on a stream so
    #: transfer and compute overlap.
    HYBRID_CHUNKED = "hybrid_chunked"


class CommPath(_StrEnum):
    """How partial results travel (Sec. 3.5.3, item 5)."""

    #: No inter-device communication needed at all (single device).
    NONE = "none"
    #: Direct peer-to-peer over NVLink. Intra-node only.
    NVLINK_P2P = "nvlink_p2p"
    #: Direct peer-to-peer over PCIe. Intra-node only.
    PCIE_P2P = "pcie_p2p"
    #: NCCL collective; intra-node, or inter-node over the network fabric.
    NCCL_COLLECTIVE = "nccl_collective"
    #: Staged through pinned host memory. Always available, always slowest.
    HOST_STAGED = "host_staged"

    @property
    def is_p2p(self) -> bool:
        return self in (CommPath.NVLINK_P2P, CommPath.PCIE_P2P)

    @property
    def requires_multi_device(self) -> bool:
        return self is not CommPath.NONE


class DeviceClass(_StrEnum):
    """Coarse capability tier, used as a categorical device feature."""

    DATACENTER = "datacenter"     # A100 / H100 / V100
    WORKSTATION = "workstation"   # RTX A-series, Quadro
    CONSUMER = "consumer"         # GeForce RTX
    EMBEDDED = "embedded"         # Jetson
    VIRTUAL = "virtual"           # simulated / MIG instance
    UNKNOWN = "unknown"


#: Chunk-count choices of the discrete action head (Sec. 3.5.3, item 3).
CHUNK_CHOICES: tuple[int, ...] = (1, 2, 4, 8, 16)

#: CUDA thread-block sizes the agent may pick for the generated launch config.
BLOCK_CHOICES: tuple[int, ...] = (64, 128, 256, 512, 1024)

#: Upper bound on devices in one decision (Sec. 1.6: "2-8 GPUs in total").
#: The observation vector and every action head are sized to this constant so a
#: policy trained on N devices can be evaluated on M != N devices.
MAX_DEVICES: int = 8
