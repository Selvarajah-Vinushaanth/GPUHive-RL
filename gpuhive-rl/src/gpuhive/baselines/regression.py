"""Baseline 5: offline regression partitioning, in the tradition of Qilin [4].

    "Qilin is the foundational work: it profiles a kernel across input sizes,
    fits regression models of execution time, and uses them to compute an
    adaptive partitioning ratio" (Sec. 2.5).

and the limitation the proposal is testing:

    "the models are trained offline per kernel and per machine, so they neither
    generalize to a new kernel nor react to a device's current occupancy."

This implementation is faithful to both halves.  It fits a genuine per-device,
per-kernel-class model of execution time against problem size from *profiling
data collected offline*, then solves for the ratio that equalises predicted
finishing times.  And it is blind to live occupancy by construction -- the
profile was taken on an idle machine and there is nowhere in the method for
current load to enter.

That blindness is the experiment.  Supposition (ii) of Sec. 1.7 says including
live device occupancy "will be what separates the learned policy from any static
ratio".  This baseline is the static ratio, fitted as well as the method allows,
so that the comparison isolates exactly that variable.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from gpuhive.agent.policy import Policy
from gpuhive.baselines.simple import BestSingleGPUPolicy, _best_comm, _block
from gpuhive.core import (
    DecisionParams,
    ExecutionMode,
    FeasibilityMask,
    KernelClass,
    SystemState,
    TaskSpec,
    get_logger,
)

log = get_logger("gpuhive.baselines.regression")


@dataclass
class ProfileTable:
    """Offline profiling data: ``(device, kernel class) -> fitted time model``.

    The model is ``log t = a + b * log W``, i.e. ``t = exp(a) * W^b``.  Log-log
    linear because that is what Qilin-style methods fit and because it captures
    the one real non-linearity: ``b < 1`` in the launch-overhead-dominated regime
    at small sizes and ``b -> 1`` asymptotically.  A model linear in ``W`` would
    predict zero time for a zero-size problem and would badly misfit the small
    end, which is where the interesting decision lives.
    """

    #: (device index, kernel class) -> (intercept a, slope b, n samples, rmse)
    coefficients: dict[tuple[int, str], tuple[float, float, int, float]] = field(
        default_factory=dict
    )
    #: (device index) -> fitted host bandwidth in bytes/ms.
    transfer: dict[int, float] = field(default_factory=dict)
    host: str = ""
    collected_at: float = 0.0

    def predict_ms(self, device: int, kernel_class: str, work: float) -> float | None:
        key = (int(device), str(kernel_class))
        entry = self.coefficients.get(key)
        if entry is None:
            return None
        a, b, _, _ = entry
        return float(math.exp(a + b * math.log(max(1.0, work))))

    def covers(self, device: int, kernel_class: str) -> bool:
        return (int(device), str(kernel_class)) in self.coefficients

    def to_dict(self) -> dict:
        return {
            "coefficients": {
                f"{d}|{k}": list(v) for (d, k), v in self.coefficients.items()
            },
            "transfer": {str(k): v for k, v in self.transfer.items()},
            "host": self.host,
            "collected_at": self.collected_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProfileTable":
        coefficients = {}
        for key, value in payload.get("coefficients", {}).items():
            device, kclass = key.split("|", 1)
            coefficients[(int(device), kclass)] = tuple(value)
        return cls(
            coefficients=coefficients,
            transfer={int(k): float(v) for k, v in payload.get("transfer", {}).items()},
            host=payload.get("host", ""),
            collected_at=float(payload.get("collected_at", 0.0)),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ProfileTable":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def summary(self) -> str:
        lines = [f"Offline profile ({len(self.coefficients)} device-kernel pairs)"]
        for (device, kclass), (a, b, n, rmse) in sorted(self.coefficients.items()):
            lines.append(
                f"  GPU{device} {kclass:<14} t = {math.exp(a):.3e} * W^{b:.3f}  "
                f"(n={n}, rmse={rmse:.1%})"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------ profiling
    @classmethod
    def collect(
        cls,
        backend,
        snapshot,
        tasks: Sequence[TaskSpec],
        *,
        repeats: int = 3,
        progress=None,
    ) -> "ProfileTable":
        """Run the offline profiling sweep this baseline depends on.

        Single-device runs only, on an idle machine -- which is exactly the
        method's premise and exactly its limitation.
        """
        import time as _time

        from gpuhive.exec.base import ExecutionRequest

        samples: dict[tuple[int, str], list[tuple[float, float]]] = {}
        for device in snapshot.device_ids:
            for task in tasks:
                params = DecisionParams.single_device(device, source="profiling")
                times = []
                for _ in range(max(1, repeats)):
                    if progress:
                        progress(f"profiling GPU{device} on {task.name}")
                    try:
                        metrics = backend.run(ExecutionRequest(
                            spec=task, params=params, verify=False,
                            options={"snapshot": snapshot},
                        ))
                    except Exception as exc:
                        log.debug("profiling GPU%d/%s failed: %s", device, task.name, exc)
                        break
                    if metrics.failed:
                        break
                    times.append(metrics.total_ms)
                if times:
                    samples.setdefault((device, task.kind.value), []).append(
                        (task.flops, float(np.median(times)))
                    )

        coefficients: dict[tuple[int, str], tuple[float, float, int, float]] = {}
        for key, points in samples.items():
            if len(points) < 2:
                # A single point cannot identify a slope; extrapolating from one
                # measurement is how offline models produce confident nonsense.
                continue
            work = np.log([max(1.0, w) for w, _ in points])
            times = np.log([max(1e-6, t) for _, t in points])
            slope, intercept = np.polyfit(work, times, 1)
            predicted = intercept + slope * work
            rmse = float(np.sqrt(np.mean((np.exp(predicted) / np.exp(times) - 1.0) ** 2)))
            coefficients[key] = (float(intercept), float(slope), len(points), rmse)

        transfer = {
            d.index: max(1.0, d.h2d_gbps * 1e9 / 1000.0) for d in snapshot.devices
        }
        return cls(
            coefficients=coefficients, transfer=transfer,
            host=snapshot.source, collected_at=_time.time(),
        )


class RegressionPolicy(Policy):
    """Partition by solving the fitted time model for equal finishing times."""

    name = "regression"
    version = "offline-regression"

    def __init__(self, profile: ProfileTable | None = None, min_speedup: float = 1.0):
        self.profile = profile or ProfileTable()
        self.min_speedup = float(min_speedup)

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        task = state.task
        devices = mask.allowed_devices[: mask.max_participants]
        if len(devices) < 2 or not task.divisible:
            return BestSingleGPUPolicy().decide(state, mask)

        kclass = task.kernel_class.value
        covered = [g for g in devices if self.profile.covers(g, kclass)]
        if len(covered) < 2:
            # The defining limitation: no profile for this kernel on this
            # machine, so the method has nothing to say.  Reported rather than
            # silently substituted, because "needs retraining when the kernel
            # changes" is one of the findings the comparison is meant to produce.
            params = BestSingleGPUPolicy().decide(state, mask)
            params.notes["regression"] = (
                f"no offline profile for {kclass} on GPUs {devices}; the method "
                "would require a new profiling run"
            )
            return params

        # Rate per unit of work, from the fitted model, plus the transfer term.
        rates = []
        divisible_bytes = max(0, task.data_bytes - task.replicated_bytes)
        for g in covered:
            compute_ms = self.profile.predict_ms(g, kclass, task.work) or 1e9
            transfer_ms = divisible_bytes / max(1.0, self.profile.transfer.get(g, 1e6))
            rates.append(1.0 / max(1e-9, compute_ms + transfer_ms))
        weights = np.asarray(rates, dtype=float)
        weights = weights / weights.sum()

        return DecisionParams.from_arrays(
            covered, weights, chunk_size=1, block_size=_block(mask),
            execution_mode=ExecutionMode.DATA_PARALLEL,
            comm_path=_best_comm(state, covered, mask),
            policy_version=self.version, source=self.name, prune=False,
        )
