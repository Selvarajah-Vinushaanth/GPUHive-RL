"""Live device and interconnect state -- the ``D_t`` and ``B_t`` of Sec. 3.5.2.

These are *observations*, not configuration.  A :class:`DeviceState` is what the
GPU monitoring module (Sec. 3.3, component 3) read a moment ago; the security
validator re-reads it before trusting a decision, because a stale snapshot is
exactly how an out-of-memory failure gets through.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict, replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from gpuhive.core.enums import CommPath, DeviceClass, KernelClass, MAX_DEVICES
from gpuhive.core.errors import ContractViolation

#: Bandwidth below which a "link" is treated as absent.
MIN_USABLE_BANDWIDTH_GBPS = 0.05


@dataclass
class DeviceState:
    """One GPU as the decision plane sees it.

    Attributes
    ----------
    index:
        Framework-global device index.  On a single machine this equals the CUDA
        ordinal; across a cluster it is a flat index and :attr:`node_id` and
        :attr:`local_index` disambiguate.
    peak_tflops / mem_bandwidth_gbps:
        Nominal specification figures.  Used *only* by the capability-proportional
        baseline and as a weak prior; the learned policy is expected to beat them
        precisely because they mispredict per kernel.
    throughput_hint:
        Measured effective throughput ``theta_i(T)`` per kernel class, in FLOP/s,
        from the characterisation harness.  Empty until the machine has been
        characterised, which is why ``history_conf`` exists.
    utilisation / free_mem_bytes / temperature_c / power_headroom:
        Live NVML readings.
    resident_procs:
        Number of other processes holding a context on this device.  This plus
        ``utilisation`` is what no offline ratio can see (gap G4).
    h2d_gbps / d2h_gbps:
        Measured host transfer bandwidth for this device, ``beta_0i`` of Eq. (1).
    """

    index: int
    name: str = "unknown"
    uuid: str = ""
    device_class: DeviceClass | str = DeviceClass.UNKNOWN
    node_id: int = 0
    local_index: int = -1

    # --- nominal specification -------------------------------------------
    sm_count: int = 0
    clock_mhz: float = 0.0
    total_mem_bytes: int = 0
    peak_tflops: float = 0.0
    mem_bandwidth_gbps: float = 0.0
    compute_capability: tuple[int, int] = (0, 0)

    # --- measured --------------------------------------------------------
    throughput_hint: Mapping[str, float] = field(default_factory=dict)
    h2d_gbps: float = 0.0
    d2h_gbps: float = 0.0

    # --- live ------------------------------------------------------------
    utilisation: float = 0.0            # in [0, 1]
    free_mem_bytes: int = 0
    temperature_c: float = 0.0
    power_watts: float = 0.0
    power_limit_watts: float = 0.0
    resident_procs: int = 0
    clock_throttled: bool = False
    available: bool = True

    def __post_init__(self) -> None:
        self.device_class = DeviceClass.coerce(self.device_class)
        self.index = int(self.index)
        if self.index < 0:
            raise ContractViolation(f"device index must be >= 0, got {self.index}")
        if self.local_index < 0:
            self.local_index = self.index
        self.utilisation = float(min(1.0, max(0.0, self.utilisation)))
        self.throughput_hint = {str(k): float(v) for k, v in dict(self.throughput_hint).items()}
        if self.free_mem_bytes <= 0 and self.total_mem_bytes > 0:
            self.free_mem_bytes = self.total_mem_bytes
        if self.total_mem_bytes and self.free_mem_bytes > self.total_mem_bytes:
            self.free_mem_bytes = self.total_mem_bytes

    # ------------------------------------------------------------- derived
    @property
    def free_mem_fraction(self) -> float:
        if self.total_mem_bytes <= 0:
            return 0.0
        return self.free_mem_bytes / self.total_mem_bytes

    @property
    def power_headroom(self) -> float:
        """Fraction of the power budget still unused, in [0, 1]."""
        if self.power_limit_watts <= 0:
            return 1.0
        return float(min(1.0, max(0.0, 1.0 - self.power_watts / self.power_limit_watts)))

    @property
    def spec_capability(self) -> float:
        """Single nominal capability scalar, for the proportional baseline.

        Blends peak arithmetic throughput with memory bandwidth because the two
        rank devices differently and neither alone is a defensible summary; this
        is the metric whose inadequacy motivates the learned policy.
        """
        if self.peak_tflops > 0 and self.mem_bandwidth_gbps > 0:
            return math.sqrt(self.peak_tflops * self.mem_bandwidth_gbps / 100.0)
        if self.peak_tflops > 0:
            return self.peak_tflops
        if self.sm_count and self.clock_mhz:
            return self.sm_count * self.clock_mhz / 1000.0
        return 1.0

    def effective_throughput(self, kernel_class: KernelClass | str, *, apply_load: bool = True) -> float:
        """``theta_i(T)`` -- FLOP/s this device sustains on *this kernel*, now.

        Uses a measured hint when the machine has been characterised, and falls
        back to a specification-derived estimate otherwise.  ``apply_load``
        discounts by the fraction of the device other processes are already
        using, which is the live-state term of gap G4.
        """
        key = kernel_class.value if isinstance(kernel_class, KernelClass) else str(kernel_class)
        measured = self.throughput_hint.get(key)
        if measured is None:
            measured = self.throughput_hint.get("default")
        if measured is None or measured <= 0:
            measured = max(1e9, self.peak_tflops * 1e12 * _CLASS_EFFICIENCY.get(key, 0.35))
        if apply_load:
            measured *= max(0.05, 1.0 - self.utilisation)
            if self.clock_throttled:
                measured *= 0.80
        return float(measured)

    def can_fit(self, nbytes: int, *, reserve: float = 0.10) -> bool:
        """Whether *nbytes* fits in free memory keeping a fragmentation reserve."""
        return nbytes <= self.free_mem_bytes * (1.0 - reserve)

    def with_load(self, utilisation: float, free_fraction: float | None = None) -> "DeviceState":
        """Copy with synthetic background load applied (used by the simulator)."""
        free = (
            int(self.total_mem_bytes * free_fraction)
            if free_fraction is not None
            else self.free_mem_bytes
        )
        return replace(self, utilisation=float(utilisation), free_mem_bytes=free)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["device_class"] = self.device_class.value
        out["compute_capability"] = list(self.compute_capability)
        out["throughput_hint"] = dict(self.throughput_hint)
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DeviceState":
        payload = dict(payload)
        if "compute_capability" in payload:
            payload["compute_capability"] = tuple(payload["compute_capability"])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


#: Fraction of peak FLOPs a class of kernel typically achieves.  Only used when
#: no measurement exists; the characterisation harness replaces it immediately.
_CLASS_EFFICIENCY = {
    KernelClass.MATMUL.value: 0.70,
    KernelClass.CONV2D.value: 0.55,
    KernelClass.STENCIL.value: 0.12,
    KernelClass.REDUCE.value: 0.06,
    KernelClass.BATCHED_INFER.value: 0.45,
    KernelClass.CUSTOM.value: 0.30,
}


@dataclass
class InterconnectMatrix:
    """``B_t`` -- the measured pairwise bandwidth map (Sec. 3.5.2).

    ``bandwidth[i][j]`` is GB/s achievable from device *i* to device *j*, zero
    where no direct path exists.  ``link_type[i][j]`` names the mechanism.  The
    matrix is *measured*, not assumed: Sec. 3.9.1 requires the pairwise bandwidth
    matrix be measured rather than derived from topology tables.
    """

    device_ids: tuple[int, ...]
    bandwidth: np.ndarray                    # (n, n) GB/s
    latency_us: np.ndarray | None = None     # (n, n) microseconds
    link_type: list[list[str]] | None = None
    p2p_capable: np.ndarray | None = None    # (n, n) bool

    def __post_init__(self) -> None:
        self.device_ids = tuple(int(d) for d in self.device_ids)
        n = len(self.device_ids)
        self.bandwidth = np.asarray(self.bandwidth, dtype=float).reshape(n, n)
        if self.latency_us is None:
            self.latency_us = np.full((n, n), 10.0)
            np.fill_diagonal(self.latency_us, 0.0)
        else:
            self.latency_us = np.asarray(self.latency_us, dtype=float).reshape(n, n)
        if self.p2p_capable is None:
            self.p2p_capable = self.bandwidth > MIN_USABLE_BANDWIDTH_GBPS
            np.fill_diagonal(self.p2p_capable, False)
        else:
            self.p2p_capable = np.asarray(self.p2p_capable, dtype=bool).reshape(n, n)
        if self.link_type is None:
            self.link_type = [
                [self._infer_link(self.bandwidth[i, j], i == j) for j in range(n)]
                for i in range(n)
            ]

    @staticmethod
    def _infer_link(gbps: float, is_self: bool) -> str:
        if is_self:
            return "self"
        if gbps >= 40.0:
            return "nvlink"
        if gbps >= 4.0:
            return "pcie"
        if gbps > MIN_USABLE_BANDWIDTH_GBPS:
            return "network"
        return "none"

    def _pos(self, device_id: int) -> int:
        try:
            return self.device_ids.index(int(device_id))
        except ValueError as exc:
            raise ContractViolation(f"device {device_id} not in interconnect map") from exc

    def bw(self, src: int, dst: int) -> float:
        """GB/s from device *src* to device *dst* (0.0 if no direct path)."""
        if src == dst:
            return float("inf")
        return float(self.bandwidth[self._pos(src), self._pos(dst)])

    def latency(self, src: int, dst: int) -> float:
        if src == dst:
            return 0.0
        return float(self.latency_us[self._pos(src), self._pos(dst)])

    def link(self, src: int, dst: int) -> str:
        return self.link_type[self._pos(src)][self._pos(dst)]

    def has_p2p(self, src: int, dst: int) -> bool:
        if src == dst:
            return True
        return bool(self.p2p_capable[self._pos(src), self._pos(dst)])

    def all_p2p(self, subset: Sequence[int]) -> bool:
        """Whether every ordered pair in *subset* supports direct peer access."""
        return all(
            self.has_p2p(a, b) for a in subset for b in subset if a != b
        )

    def min_bandwidth(self, subset: Sequence[int]) -> float:
        """Bandwidth of the worst link inside *subset* -- the merge bottleneck."""
        pairs = [self.bw(a, b) for a in subset for b in subset if a != b]
        return min(pairs) if pairs else float("inf")

    def supported_paths(self, subset: Sequence[int], same_node: bool) -> list[CommPath]:
        """Communication paths physically available for *subset*, best-effort first."""
        if len(subset) <= 1:
            return [CommPath.NONE]
        paths: list[CommPath] = []
        if same_node and self.all_p2p(subset):
            links = {self.link(a, b) for a in subset for b in subset if a != b}
            if links == {"nvlink"}:
                paths.append(CommPath.NVLINK_P2P)
            elif links <= {"nvlink", "pcie"}:
                paths.append(CommPath.PCIE_P2P)
        if self.min_bandwidth(subset) > MIN_USABLE_BANDWIDTH_GBPS:
            paths.append(CommPath.NCCL_COLLECTIVE)
        paths.append(CommPath.HOST_STAGED)
        return paths

    def submatrix(self, subset: Sequence[int]) -> np.ndarray:
        idx = [self._pos(d) for d in subset]
        return self.bandwidth[np.ix_(idx, idx)]

    def to_dict(self) -> dict:
        return {
            "device_ids": list(self.device_ids),
            "bandwidth": self.bandwidth.tolist(),
            "latency_us": self.latency_us.tolist(),
            "link_type": self.link_type,
            "p2p_capable": self.p2p_capable.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "InterconnectMatrix":
        return cls(
            device_ids=tuple(payload["device_ids"]),
            bandwidth=np.asarray(payload["bandwidth"], dtype=float),
            latency_us=np.asarray(payload["latency_us"], dtype=float)
            if payload.get("latency_us") is not None
            else None,
            link_type=payload.get("link_type"),
            p2p_capable=np.asarray(payload["p2p_capable"], dtype=bool)
            if payload.get("p2p_capable") is not None
            else None,
        )

    @classmethod
    def uniform(cls, device_ids: Sequence[int], gbps: float = 10.0) -> "InterconnectMatrix":
        ids = tuple(int(d) for d in device_ids)
        n = len(ids)
        bw = np.full((n, n), float(gbps))
        np.fill_diagonal(bw, 0.0)
        return cls(device_ids=ids, bandwidth=bw)

    @classmethod
    def disconnected(cls, device_ids: Sequence[int]) -> "InterconnectMatrix":
        """No peer paths at all -- every merge must stage through the host."""
        ids = tuple(int(d) for d in device_ids)
        return cls(device_ids=ids, bandwidth=np.zeros((len(ids), len(ids))))


@dataclass
class SystemSnapshot:
    """Everything the monitoring module read in one pass.

    Carries the timestamp because a snapshot older than the NVML cache window is
    not a safe basis for a memory-feasibility decision.
    """

    devices: list[DeviceState]
    interconnect: InterconnectMatrix
    timestamp: float = 0.0
    host_mem_bytes: int = 0
    nodes: int = 1
    source: str = "unknown"     # "nvml" | "simulated" | "replay"

    def __post_init__(self) -> None:
        if not self.devices:
            raise ContractViolation("a system snapshot needs at least one device")
        if len(self.devices) > MAX_DEVICES:
            raise ContractViolation(
                f"{len(self.devices)} devices exceeds MAX_DEVICES={MAX_DEVICES}"
            )
        ids = [d.index for d in self.devices]
        if len(set(ids)) != len(ids):
            raise ContractViolation(f"duplicate device indices: {ids}")
        self.nodes = max(1, len({d.node_id for d in self.devices}))

    @property
    def device_ids(self) -> list[int]:
        return [d.index for d in self.devices]

    @property
    def n_devices(self) -> int:
        return len(self.devices)

    def device(self, index: int) -> DeviceState:
        for dev in self.devices:
            if dev.index == index:
                return dev
        raise ContractViolation(f"no device with index {index}")

    def available_ids(self) -> list[int]:
        return [d.index for d in self.devices if d.available]

    def same_node(self, subset: Iterable[int]) -> bool:
        return len({self.device(i).node_id for i in subset}) <= 1

    def fastest_device(self, kernel_class: KernelClass | str) -> DeviceState:
        """The single device the "best single GPU" baseline would pick."""
        return max(
            (d for d in self.devices if d.available),
            key=lambda d: d.effective_throughput(kernel_class),
        )

    def to_dict(self) -> dict:
        return {
            "devices": [d.to_dict() for d in self.devices],
            "interconnect": self.interconnect.to_dict(),
            "timestamp": self.timestamp,
            "host_mem_bytes": self.host_mem_bytes,
            "nodes": self.nodes,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SystemSnapshot":
        return cls(
            devices=[DeviceState.from_dict(d) for d in payload["devices"]],
            interconnect=InterconnectMatrix.from_dict(payload["interconnect"]),
            timestamp=float(payload.get("timestamp", 0.0)),
            host_mem_bytes=int(payload.get("host_mem_bytes", 0)),
            nodes=int(payload.get("nodes", 1)),
            source=payload.get("source", "unknown"),
        )
