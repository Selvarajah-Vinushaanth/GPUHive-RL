"""Live GPU monitoring (Sec. 3.3, component 3; workflow step 3).

The interface is one method, :meth:`GPUMonitor.snapshot`, and three
implementations behind it:

``NVMLMonitor``
    Real telemetry through NVML.  Readings are cached for a short window
    (``cache_ms``) because Sec. 3.7 step 3 requires that "a burst of submissions
    does not repay the cost" -- an NVML query is ~0.3 ms and the decision itself
    is budgeted at under 1 ms.

``SimulatedMonitor``
    A deterministic machine assembled from device profiles, with a background
    load process that evolves over time.  This is what lets the agent be trained,
    the code-generation path exercised and the evaluation harness debugged on a
    machine with no GPU.

``ReplayMonitor``
    Replays a recorded trace of snapshots.  Used to make an evaluation run
    reproducible: the same sequence of device states is presented to every
    policy, so a difference in measured time is attributable to the decision and
    not to a different background load having happened to be present.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from gpuhive.core import (
    DeviceClass,
    DeviceState,
    InterconnectMatrix,
    SystemSnapshot,
    get_logger,
)
from gpuhive.core.errors import TelemetryError
from gpuhive.telemetry.profiles import DEVICE_PROFILES, build_profile_snapshot

log = get_logger("gpuhive.telemetry.monitor")

_NVML_LOCK = threading.Lock()
_nvml = None
_nvml_checked = False


def _load_nvml():
    """Import pynvml lazily; the framework must work without it."""
    global _nvml, _nvml_checked
    with _NVML_LOCK:
        if _nvml_checked:
            return _nvml
        _nvml_checked = True
        import warnings
        for module_name in ("pynvml", "py3nvml.py3nvml"):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning, message=".*pynvml.*")
                    module = __import__(module_name, fromlist=["*"])
                module.nvmlInit()
                _nvml = module
                log.debug("NVML initialised via %s", module_name)
                return _nvml
            except Exception:  # pragma: no cover - depends on host
                continue
        log.debug("NVML unavailable; simulated telemetry will be used")
        return None


def nvml_available() -> bool:
    """Whether real GPU telemetry can be read on this host."""
    if os.environ.get("GPUHIVE_FORCE_SIMULATION", "").lower() in ("1", "true", "yes"):
        return False
    nvml = _load_nvml()
    if nvml is None:
        return False
    try:
        return nvml.nvmlDeviceGetCount() > 0
    except Exception:  # pragma: no cover
        return False


class GPUMonitor:
    """Interface every monitor implements."""

    #: How long a snapshot may be reused before it is re-read.
    cache_ms: float = 50.0
    source: str = "unknown"

    def __init__(self, cache_ms: float = 50.0):
        self.cache_ms = float(cache_ms)
        self._cached: SystemSnapshot | None = None
        self._cached_at: float = -math.inf

    # ------------------------------------------------------------- interface
    def _read(self) -> SystemSnapshot:  # pragma: no cover - abstract
        raise NotImplementedError

    def snapshot(self, *, force: bool = False) -> SystemSnapshot:
        """Current device state, possibly served from the short-lived cache.

        ``force=True`` bypasses the cache.  The security validator always forces,
        because validating against a cached snapshot is how a stale free-memory
        reading turns into an out-of-memory failure.
        """
        now = time.perf_counter() * 1000.0
        if not force and self._cached is not None and (now - self._cached_at) < self.cache_ms:
            return self._cached
        snap = self._read()
        self._cached = snap
        self._cached_at = now
        return snap

    def invalidate(self) -> None:
        self._cached = None
        self._cached_at = -math.inf

    def apply_characterisation(self, table: dict[str, dict[str, float]]) -> None:
        """Attach measured ``theta_i(T)`` values, keyed by device UUID or name."""
        self._characterisation = dict(table)
        self.invalidate()

    def _inject_characterisation(self, devices: list[DeviceState]) -> list[DeviceState]:
        table = getattr(self, "_characterisation", None)
        if not table:
            return devices
        out = []
        for dev in devices:
            hints = table.get(dev.uuid) or table.get(dev.name) or table.get(str(dev.index))
            if hints:
                merged = dict(dev.throughput_hint)
                merged.update({str(k): float(v) for k, v in hints.items()})
                dev = replace(dev, throughput_hint=merged)
            out.append(dev)
        return out

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class NVMLMonitor(GPUMonitor):
    """Real telemetry.  Used automatically whenever a GPU is present."""

    source = "nvml"

    def __init__(self, cache_ms: float = 50.0, visible: Sequence[int] | None = None):
        super().__init__(cache_ms)
        self._nvml = _load_nvml()
        if self._nvml is None:
            raise TelemetryError("NVML is not available on this host")
        self._visible = list(visible) if visible is not None else None
        self._static: dict[int, dict] = {}
        self._interconnect: InterconnectMatrix | None = None

    # ------------------------------------------------------------------ read
    def _handles(self):
        n = self._nvml.nvmlDeviceGetCount()
        indices = self._visible if self._visible is not None else list(range(n))
        return [(i, self._nvml.nvmlDeviceGetHandleByIndex(i)) for i in indices if i < n]

    def _static_info(self, index: int, handle) -> dict:
        if index in self._static:
            return self._static[index]
        nvml = self._nvml

        def _txt(value):
            return value.decode() if isinstance(value, bytes) else str(value)

        try:
            name = _txt(nvml.nvmlDeviceGetName(handle))
        except Exception:
            name = f"gpu{index}"
        try:
            uuid = _txt(nvml.nvmlDeviceGetUUID(handle))
        except Exception:
            uuid = f"GPU-{index}"
        try:
            major, minor = nvml.nvmlDeviceGetCudaComputeCapability(handle)
        except Exception:
            major, minor = 0, 0
        try:
            cores = int(nvml.nvmlDeviceGetNumGpuCores(handle))
            cores_per_sm = self._cores_per_sm(int(major), int(minor))
            sm = cores // cores_per_sm if cores_per_sm > 0 else 0
        except Exception:
            cores = 0
            sm = 0
        try:
            clock = float(nvml.nvmlDeviceGetMaxClockInfo(handle, nvml.NVML_CLOCK_SM))
        except Exception:
            clock = 0.0
        try:
            bus_width = nvml.nvmlDeviceGetMemoryBusWidth(handle)
            mem_clock = nvml.nvmlDeviceGetMaxClockInfo(handle, nvml.NVML_CLOCK_MEM)
            mem_bw = 2.0 * mem_clock * 1e6 * bus_width / 8.0 / 1e9
        except Exception:
            mem_bw = 0.0
        try:
            limit = nvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
        except Exception:
            limit = 0.0

        profile = self._match_profile(name)
        est_tflops = (2.0 * cores * clock / 1e6) if (cores > 0 and clock > 0) else 0.0
        info = {
            "name": name,
            "uuid": uuid,
            "compute_capability": (int(major), int(minor)),
            "sm_count": int(sm) or (profile.sm_count if profile else 0),
            "clock_mhz": clock or (profile.clock_mhz if profile else 0.0),
            "mem_bandwidth_gbps": mem_bw or (profile.mem_bandwidth_gbps if profile else 0.0),
            "power_limit_watts": limit,
            "peak_tflops": profile.peak_tflops_fp32 if profile else est_tflops,
            "device_class": profile.device_class if profile else self._infer_class(name),
            "throughput_hint": profile.throughput_table() if profile else {},
        }
        self._static[index] = info
        return info

    @staticmethod
    def _cores_per_sm(major: int, minor: int) -> int:
        """CUDA FP32 cores per SM by compute capability."""
        if (major, minor) in ((6, 0), (7, 0), (7, 2), (7, 5), (8, 0)):
            return 64
        if (major, minor) in ((5, 0), (5, 2), (5, 3), (6, 1), (6, 2), (8, 6), (8, 7), (8, 9), (9, 0)):
            return 128
        if major >= 10:
            return 128
        return 64

    @staticmethod
    def _match_profile(name: str):
        lowered = name.lower().replace(" ", "").replace("-", "")
        for key, profile in DEVICE_PROFILES.items():
            token = key.lower().replace("-", "")
            if token in lowered or profile.name.lower().replace(" ", "").replace("-", "") == lowered:
                return profile
        return None

    @staticmethod
    def _infer_class(name: str) -> DeviceClass:
        lowered = name.lower()
        if any(t in lowered for t in ("a100", "h100", "v100", "a30", "a40", "l4", "l40", "tesla")):
            return DeviceClass.DATACENTER
        if any(t in lowered for t in ("geforce", "rtx", "gtx")):
            return DeviceClass.CONSUMER
        if any(t in lowered for t in ("quadro", "rtx a")):
            return DeviceClass.WORKSTATION
        if "jetson" in lowered or "orin" in lowered or "tegra" in lowered:
            return DeviceClass.EMBEDDED
        return DeviceClass.UNKNOWN

    def _read(self) -> SystemSnapshot:
        nvml = self._nvml
        devices: list[DeviceState] = []
        for index, handle in self._handles():
            info = self._static_info(index, handle)
            try:
                mem = nvml.nvmlDeviceGetMemoryInfo(handle)
                total, free = int(mem.total), int(mem.free)
            except Exception:
                total = free = 0
            try:
                util = nvml.nvmlDeviceGetUtilizationRates(handle).gpu / 100.0
            except Exception:
                util = 0.0
            try:
                temp = float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))
            except Exception:
                temp = 0.0
            try:
                power = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            except Exception:
                power = 0.0
            try:
                procs = len(nvml.nvmlDeviceGetComputeRunningProcesses(handle))
            except Exception:
                procs = 0
            throttled = False
            try:
                reasons = nvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
                throttled = bool(reasons & ~nvml.nvmlClocksThrottleReasonGpuIdle)
            except Exception:
                pass
            devices.append(
                DeviceState(
                    index=index,
                    name=info["name"],
                    uuid=info["uuid"],
                    device_class=info["device_class"],
                    node_id=int(os.environ.get("GPUHIVE_NODE_ID", "0")),
                    sm_count=info["sm_count"],
                    clock_mhz=info["clock_mhz"],
                    total_mem_bytes=total,
                    peak_tflops=info["peak_tflops"],
                    mem_bandwidth_gbps=info["mem_bandwidth_gbps"],
                    compute_capability=info["compute_capability"],
                    throughput_hint=info["throughput_hint"],
                    h2d_gbps=self._host_bw(index),
                    d2h_gbps=self._host_bw(index),
                    utilisation=float(util),
                    free_mem_bytes=free,
                    temperature_c=temp,
                    power_watts=power,
                    power_limit_watts=info["power_limit_watts"],
                    resident_procs=procs,
                    clock_throttled=throttled,
                    available=True,
                )
            )
        if not devices:
            raise TelemetryError("NVML reports zero devices")
        devices = self._inject_characterisation(devices)
        if self._interconnect is None:
            from gpuhive.telemetry.topology import estimate_interconnect

            self._interconnect = estimate_interconnect([d.index for d in devices])
        try:
            import shutil

            host_mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError):  # pragma: no cover
            host_mem = 0
        return SystemSnapshot(
            devices=devices,
            interconnect=self._interconnect,
            timestamp=time.time(),
            host_mem_bytes=int(host_mem),
            source="nvml",
        )

    def _host_bw(self, index: int) -> float:
        """Measured host bandwidth if the topology probe has run, else a default."""
        measured = getattr(self, "_host_bw_table", None)
        if measured and index in measured:
            return float(measured[index])
        return 12.0

    def set_interconnect(self, matrix: InterconnectMatrix) -> None:
        """Install a *measured* bandwidth matrix (Sec. 3.9.1)."""
        self._interconnect = matrix
        self.invalidate()

    def set_host_bandwidth(self, table: dict[int, float]) -> None:
        self._host_bw_table = dict(table)
        self.invalidate()

    def close(self) -> None:  # pragma: no cover - depends on host
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass


class SimulatedMonitor(GPUMonitor):
    """A reproducible virtual machine, with evolving background load.

    The load model is an Ornstein-Uhlenbeck-like process per device: it drifts,
    mean-reverts, and occasionally jumps when a synthetic "other job" starts.
    That combination is what makes live occupancy worth observing -- a constant
    load would be learnable from the task descriptor alone and would not test
    supposition (ii).
    """

    source = "simulated"

    def __init__(
        self,
        preset: str | Sequence[str] = "hetero-4",
        *,
        cache_ms: float = 0.0,
        seed: int = 0,
        load_level: float = 0.0,
        load_volatility: float = 0.0,
        free_fraction: float | Sequence[float] = 0.92,
        clock_scales: Sequence[float] | None = None,
        clock_jitter: float = 0.0,
    ):
        super().__init__(cache_ms)
        self.preset = preset
        self.seed = int(seed)
        self.load_level = float(load_level)
        self.load_volatility = float(load_volatility)
        self._rng = np.random.default_rng(seed)
        self._base = build_profile_snapshot(
            preset, seed=seed, free_fraction=free_fraction,
            clock_scales=clock_scales, clock_jitter=clock_jitter,
        )
        n = self._base.n_devices
        self._load = np.full(n, self.load_level, dtype=float)
        self._free = np.array([d.free_mem_fraction for d in self._base.devices])
        self._step = 0

    # ------------------------------------------------------------- controls
    def set_load(self, load: float | Sequence[float]) -> None:
        """Pin background load -- the three levels of Sec. 3.9.1."""
        n = self._base.n_devices
        self._load = (
            np.full(n, float(load)) if np.isscalar(load) else np.asarray(load, dtype=float)
        )
        self.load_level = float(np.mean(self._load))
        self.invalidate()

    def set_free_fraction(self, free: float | Sequence[float]) -> None:
        n = self._base.n_devices
        self._free = (
            np.full(n, float(free)) if np.isscalar(free) else np.asarray(free, dtype=float)
        )
        self.invalidate()

    def occupy(self, device_index: int, amount: float) -> None:
        """Simulate another process taking *amount* of a device."""
        pos = self._base.device_ids.index(int(device_index))
        self._load[pos] = float(min(1.0, self._load[pos] + amount))
        self.invalidate()

    def advance(self, steps: int = 1) -> None:
        """Let the background-load process evolve."""
        for _ in range(int(steps)):
            self._step += 1
            if self.load_volatility > 0:
                drift = -0.25 * (self._load - self.load_level)
                noise = self.load_volatility * self._rng.standard_normal(self._load.shape)
                self._load = np.clip(self._load + drift + noise, 0.0, 0.97)
                # Occasional arrival of another job.
                if self._rng.random() < 0.05:
                    victim = self._rng.integers(0, len(self._load))
                    self._load[victim] = float(
                        min(0.97, self._load[victim] + self._rng.uniform(0.2, 0.6))
                    )
                # And memory pressure that comes with it.
                self._free = np.clip(
                    self._free + 0.02 * self._rng.standard_normal(self._free.shape),
                    0.15,
                    0.98,
                )
        self.invalidate()

    def fail_device(self, device_index: int, available: bool = False) -> None:
        """Mark a device unavailable, to exercise the fallback path."""
        for i, dev in enumerate(self._base.devices):
            if dev.index == int(device_index):
                self._base.devices[i] = replace(dev, available=available)
        self.invalidate()

    # ------------------------------------------------------------------ read
    def _read(self) -> SystemSnapshot:
        devices = []
        for i, dev in enumerate(self._base.devices):
            load = float(self._load[i])
            devices.append(
                replace(
                    dev,
                    utilisation=load,
                    free_mem_bytes=int(dev.total_mem_bytes * float(self._free[i])),
                    temperature_c=40.0 + 35.0 * load,
                    power_watts=70.0 + 250.0 * load,
                    resident_procs=int(load > 0.05) + int(load > 0.5),
                )
            )
        devices = self._inject_characterisation(devices)
        return SystemSnapshot(
            devices=devices,
            interconnect=self._base.interconnect,
            timestamp=time.time(),
            host_mem_bytes=self._base.host_mem_bytes,
            nodes=self._base.nodes,
            source="simulated",
        )


class ReplayMonitor(GPUMonitor):
    """Replay a recorded snapshot trace so every policy sees the same machine."""

    source = "replay"

    def __init__(self, trace: Iterable[SystemSnapshot] | str | Path, *, loop: bool = True):
        super().__init__(cache_ms=0.0)
        if isinstance(trace, (str, Path)):
            payload = json.loads(Path(trace).read_text())
            self._trace = [SystemSnapshot.from_dict(s) for s in payload["snapshots"]]
        else:
            self._trace = list(trace)
        if not self._trace:
            raise TelemetryError("replay trace is empty")
        self._loop = bool(loop)
        self._pos = 0

    def _read(self) -> SystemSnapshot:
        snap = self._trace[self._pos]
        if self._pos + 1 < len(self._trace):
            self._pos += 1
        elif self._loop:
            self._pos = 0
        return replace(snap, source="replay")

    def reset(self) -> None:
        self._pos = 0
        self.invalidate()

    @staticmethod
    def record(monitor: GPUMonitor, steps: int, path: str | Path) -> list[SystemSnapshot]:
        """Capture *steps* snapshots from *monitor* into a replayable trace."""
        trace = []
        for _ in range(int(steps)):
            trace.append(monitor.snapshot(force=True))
            if isinstance(monitor, SimulatedMonitor):
                monitor.advance()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"snapshots": [s.to_dict() for s in trace]}, indent=1)
        )
        return trace


def open_monitor(
    spec: str | None = None, **kwargs
) -> GPUMonitor:
    """Return the right monitor for this host.

    ``spec`` may be ``"auto"`` (default), ``"nvml"``, ``"replay:<path>"``, or the
    name of a machine preset (e.g. ``"hetero-4"``, ``"uni-server-2gpu"``).  With
    ``"auto"`` a real GPU is used when present and the ``hetero-4`` simulation
    otherwise, so the same command works on the laptop and on the server.
    """
    spec = spec or os.environ.get("GPUHIVE_MACHINE", "auto")
    if spec.startswith("replay:"):
        return ReplayMonitor(spec.split(":", 1)[1], **kwargs)
    if spec == "nvml":
        return NVMLMonitor(**{k: v for k, v in kwargs.items() if k in ("cache_ms", "visible")})
    if spec == "auto":
        if nvml_available():
            try:
                return NVMLMonitor(
                    **{k: v for k, v in kwargs.items() if k in ("cache_ms", "visible")}
                )
            except TelemetryError:  # pragma: no cover
                log.warning("NVML present but unusable; falling back to simulation")
        return SimulatedMonitor("hetero-4", **kwargs)
    return SimulatedMonitor(spec, **kwargs)
