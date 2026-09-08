"""Machine characterisation (Sec. 3.5.5 stage 1; milestone M3).

Produces the artefact the rest of the framework leans on: for every device and
every kernel class, the *measured* effective throughput ``theta_i(T)``, plus
transfer bandwidths and kernel-launch overheads.  Three consumers:

* the cost model, which is calibrated against these numbers rather than against
  vendor specifications;
* the capability-proportional and offline-regression baselines, which need cost
  estimates and would otherwise be strawmen;
* the RL state, as the ``theta_hat_i(kernel)`` device feature.

The harness deliberately measures *per kernel class* and not one scalar per
device.  That is the empirical claim of Sec. 1.2 -- that the relative order of
two GPUs depends on the kernel -- and characterisation is where the project
either demonstrates it on the real machine or does not.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from gpuhive.core import (
    DeviceState,
    KernelClass,
    SystemSnapshot,
    TaskSpec,
    get_logger,
)

log = get_logger("gpuhive.telemetry.characterise")

#: Problem sizes swept per class during characterisation.  Small enough to run in
#: seconds, large enough to be past the launch-overhead regime at the top end --
#: the sweep itself is informative because the throughput a device sustains at
#: 1 K is not the throughput it sustains at 16 K.
DEFAULT_SIZES: dict[str, list[dict[str, int]]] = {
    KernelClass.MATMUL.value: [
        {"M": s, "N": s, "K": s} for s in (512, 1024, 2048, 4096)
    ],
    KernelClass.CONV2D.value: [
        {"N": 8, "C": 3, "H": h, "W": h, "K": 32, "R": 3, "S": 3} for h in (128, 256, 512)
    ],
    KernelClass.STENCIL.value: [
        {"H": h, "W": h, "steps": 4} for h in (512, 1024, 2048)
    ],
    KernelClass.REDUCE.value: [
        {"N": n} for n in (1 << 20, 1 << 23, 1 << 25)
    ],
    KernelClass.BATCHED_INFER.value: [
        {"B": b, "layers": 4, "hidden": 512} for b in (64, 256, 1024)
    ],
}


@dataclass
class DeviceCharacterisation:
    """Everything measured about one device."""

    index: int
    name: str
    uuid: str
    #: kernel class -> achieved FLOP/s at the largest size that fit.
    throughput: dict[str, float] = field(default_factory=dict)
    #: kernel class -> {size label: achieved FLOP/s}, the full sweep.
    throughput_sweep: dict[str, dict[str, float]] = field(default_factory=dict)
    h2d_gbps: float = 0.0
    d2h_gbps: float = 0.0
    #: Fixed cost of one kernel launch, in milliseconds.  This is what makes
    #: chunking a trade-off rather than a free win.
    launch_overhead_ms: float = 0.0
    #: Cost of one device synchronisation.
    sync_overhead_ms: float = 0.0
    total_mem_bytes: int = 0
    peak_tflops: float = 0.0
    samples: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CharacterisationResult:
    """The M3 deliverable: a characterisation dataset for one machine."""

    devices: list[DeviceCharacterisation]
    interconnect: dict | None = None
    interconnect_measured: bool = False
    host: str = ""
    timestamp: float = 0.0
    backend: str = ""
    notes: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------- accessors
    def throughput_table(self) -> dict[str, dict[str, float]]:
        """``{device uuid: {kernel class: FLOP/s}}`` for ``apply_characterisation``."""
        table: dict[str, dict[str, float]] = {}
        for dev in self.devices:
            entry = dict(dev.throughput)
            if entry:
                entry.setdefault("default", float(np.mean(list(entry.values()))))
            key = dev.uuid or dev.name or str(dev.index)
            table[key] = entry
            table[str(dev.index)] = entry
        return table

    def relative_order(self, kernel_class: str) -> list[int]:
        """Device indices from fastest to slowest *on this kernel*."""
        return [
            d.index
            for d in sorted(
                self.devices,
                key=lambda d: d.throughput.get(kernel_class, 0.0),
                reverse=True,
            )
        ]

    def order_disagreement(self) -> dict[tuple[str, str], float]:
        """How differently each pair of kernels ranks the devices.

        Reported as Spearman footrule distance normalised to [0, 1].  A non-zero
        value is direct evidence for the claim in Sec. 1.2 that a single
        capability scalar cannot rank devices for every kernel; a zero value
        across the board would weaken the motivation and is worth knowing.
        """
        classes = sorted({k for d in self.devices for k in d.throughput})
        out: dict[tuple[str, str], float] = {}
        n = len(self.devices)
        if n < 2:
            return out
        worst = (n * n) / 2.0 if n % 2 == 0 else (n * n - 1) / 2.0
        for i, a in enumerate(classes):
            for b in classes[i + 1:]:
                ra = {d: r for r, d in enumerate(self.relative_order(a))}
                rb = {d: r for r, d in enumerate(self.relative_order(b))}
                dist = sum(abs(ra[d] - rb[d]) for d in ra)
                out[(a, b)] = dist / worst if worst else 0.0
        return out

    def to_dict(self) -> dict:
        return {
            "devices": [d.to_dict() for d in self.devices],
            "interconnect": self.interconnect,
            "interconnect_measured": self.interconnect_measured,
            "host": self.host,
            "timestamp": self.timestamp,
            "backend": self.backend,
            "notes": dict(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CharacterisationResult":
        return cls(
            devices=[DeviceCharacterisation(**d) for d in payload["devices"]],
            interconnect=payload.get("interconnect"),
            interconnect_measured=bool(payload.get("interconnect_measured", False)),
            host=payload.get("host", ""),
            timestamp=float(payload.get("timestamp", 0.0)),
            backend=payload.get("backend", ""),
            notes=dict(payload.get("notes", {})),
        )

    def summary(self) -> str:
        lines = [
            f"Machine characterisation  host={self.host}  backend={self.backend}",
            f"  interconnect: {'measured' if self.interconnect_measured else 'ESTIMATED'}",
        ]
        classes = sorted({k for d in self.devices for k in d.throughput})
        header = f"  {'device':<28}" + "".join(f"{c[:9]:>11}" for c in classes)
        lines.append(header)
        for dev in self.devices:
            row = f"  {dev.name[:26]:<28}"
            for c in classes:
                tf = dev.throughput.get(c, 0.0) / 1e12
                row += f"{tf:>10.2f}T"
            lines.append(row)
        disagree = self.order_disagreement()
        if disagree:
            worst = max(disagree.items(), key=lambda kv: kv[1])
            lines.append(
                f"  device ordering disagreement: max {worst[1]:.2f} "
                f"between {worst[0][0]} and {worst[0][1]}"
            )
        return "\n".join(lines)


def save_characterisation(result: CharacterisationResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2))
    log.info("characterisation written to %s", path)
    return path


def load_characterisation(path: str | Path) -> CharacterisationResult:
    return CharacterisationResult.from_dict(json.loads(Path(path).read_text()))


class Characteriser:
    """Runs the characterisation sweep against an execution backend.

    The backend is injected rather than imported so that this module works
    identically against real CUDA, the CPU multi-device backend and the
    simulator; the difference shows up only in ``result.backend`` and in whether
    the interconnect was measured.
    """

    def __init__(
        self,
        backend,
        monitor,
        *,
        repeats: int = 5,
        warmup: int = 2,
        sizes: Mapping[str, Sequence[Mapping[str, int]]] | None = None,
    ):
        self.backend = backend
        self.monitor = monitor
        self.repeats = int(repeats)
        self.warmup = int(warmup)
        self.sizes = {k: list(v) for k, v in (sizes or DEFAULT_SIZES).items()}

    # ----------------------------------------------------------------- sweep
    def run(
        self,
        *,
        classes: Sequence[str] | None = None,
        probe_interconnect: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> CharacterisationResult:
        snapshot: SystemSnapshot = self.monitor.snapshot(force=True)
        classes = list(classes or self.sizes.keys())
        results: list[DeviceCharacterisation] = []

        for dev in snapshot.devices:
            entry = DeviceCharacterisation(
                index=dev.index,
                name=dev.name,
                uuid=dev.uuid,
                total_mem_bytes=dev.total_mem_bytes,
                peak_tflops=dev.peak_tflops,
            )
            for kclass in classes:
                sweep: dict[str, float] = {}
                for dims in self.sizes.get(kclass, []):
                    spec = TaskSpec(kind=kclass, dims=dims, dtype="fp32", divisible_dim=0)
                    if not dev.can_fit(spec.memory_bytes):
                        continue
                    label = "x".join(str(v) for v in dims.values())
                    if progress:
                        progress(f"GPU{dev.index} {kclass} {label}")
                    try:
                        flops_per_s = self._time_single_device(spec, dev)
                    except Exception as exc:
                        log.warning("GPU%d %s %s failed: %s", dev.index, kclass, label, exc)
                        continue
                    sweep[label] = flops_per_s
                    entry.samples += 1
                if sweep:
                    entry.throughput_sweep[kclass] = sweep
                    # The largest size that fit is the asymptotic figure; smaller
                    # sizes are launch-overhead dominated and would understate the
                    # device.
                    entry.throughput[kclass] = max(sweep.values())
            entry.h2d_gbps, entry.d2h_gbps = self._time_host_transfers(dev)
            entry.launch_overhead_ms, entry.sync_overhead_ms = self._time_overheads(dev)
            results.append(entry)
            # A characterisation with no throughput at all is not a
            # characterisation, and writing it out as one is the worse failure:
            # every measurement below was skipped by the `except: continue`
            # above, so a missing dependency or a broken backend produced a file
            # that looks like data. Milestone M3 is *measured* theta_i(T); an
            # empty table has to say so here rather than at analysis time.
            if not entry.throughput:
                raise RuntimeError(
                    f"GPU{dev.index} {dev.name}: every timing attempt failed, so "
                    f"there is nothing to characterise. The individual reasons "
                    f"are logged above as warnings -- fix those rather than "
                    f"keeping this result."
                )
            log.info(
                "GPU%d %s characterised: %s",
                dev.index,
                dev.name,
                ", ".join(f"{k}={v/1e12:.2f}T" for k, v in entry.throughput.items()),
            )

        interconnect = None
        measured = False
        if probe_interconnect and snapshot.n_devices > 1:
            from gpuhive.telemetry.topology import probe_or_estimate

            probe = probe_or_estimate(snapshot.device_ids)
            interconnect = probe.matrix.to_dict()
            measured = probe.measured
            for entry in results:
                if entry.index in probe.host_h2d_gbps and entry.h2d_gbps <= 0:
                    entry.h2d_gbps = probe.host_h2d_gbps[entry.index]
                    entry.d2h_gbps = probe.host_d2h_gbps[entry.index]
        elif snapshot.n_devices == 1:
            interconnect = snapshot.interconnect.to_dict()

        return CharacterisationResult(
            devices=results,
            interconnect=interconnect,
            interconnect_measured=measured,
            host=platform.node(),
            timestamp=time.time(),
            backend=getattr(self.backend, "name", type(self.backend).__name__),
            notes={
                "repeats": self.repeats,
                "warmup": self.warmup,
                "telemetry_source": snapshot.source,
                "n_devices": snapshot.n_devices,
            },
        )

    # ------------------------------------------------------------- primitives
    def _time_single_device(self, spec: TaskSpec, dev: DeviceState) -> float:
        """Median achieved FLOP/s for *spec* running alone on *dev*."""
        from gpuhive.core import DecisionParams

        params = DecisionParams.single_device(dev.index, source="characterise")
        for _ in range(self.warmup):
            self.backend.execute(spec, params, verify=False)
        times = []
        for _ in range(self.repeats):
            metrics = self.backend.execute(spec, params, verify=False)
            if metrics.failed:
                raise RuntimeError(metrics.error)
            times.append(metrics.compute_ms or metrics.total_ms)
        median_ms = float(np.median(times))
        if median_ms <= 0:
            raise RuntimeError("non-positive execution time")
        return spec.flops / (median_ms / 1000.0)

    def _time_host_transfers(self, dev: DeviceState) -> tuple[float, float]:
        if getattr(self.backend, "supports_transfer_probe", False):
            try:
                nbytes = 64 << 20
                h2d = self.backend.measure_host_bandwidth(
                    dev.index, nbytes, self.repeats, direction="h2d"
                )
                d2h = self.backend.measure_host_bandwidth(
                    dev.index, nbytes, self.repeats, direction="d2h"
                )
                return h2d, d2h
            except Exception as exc:  # pragma: no cover - hardware dependent
                log.debug("host transfer probe failed on GPU%d: %s", dev.index, exc)
        return dev.h2d_gbps, dev.d2h_gbps

    def _time_overheads(self, dev: DeviceState) -> tuple[float, float]:
        if getattr(self.backend, "supports_overhead_probe", False):
            try:
                return self.backend.measure_overheads(dev.index, self.repeats)
            except Exception as exc:  # pragma: no cover
                log.debug("overhead probe failed on GPU%d: %s", dev.index, exc)
        # Published-order defaults; the cost model calibration corrects them.
        return 0.012, 0.020
