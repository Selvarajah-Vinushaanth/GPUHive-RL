"""Calibrating the cost model against measured executions, and reporting its error.

Sec. 3.4.1 commits to reporting the model's error before using it to pretrain,
and the risk register lists "cost model too inaccurate for the pretrained policy
to transfer" as a medium-likelihood, medium-impact risk mitigated by "validate
and report model error before training".  This module is that mitigation.

The fit is deliberately simple and *bounded*.  There are only a handful of free
constants and a few hundred measurements at most, so a high-capacity fit would
memorise noise; a coordinate-descent search over a small box around the defaults,
minimising median absolute percentage error in log space, is both sufficient and
inspectable.  Log space matters: execution times in this study span microseconds
to seconds, and a least-squares fit in linear space would optimise the large
tasks and ignore the small ones -- which are exactly where the single-device
crossover the agent must learn actually lives.
"""

from __future__ import annotations

import json
import math
import platform
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from gpuhive.core import DecisionParams, ExecutionMetrics, SystemState, get_logger
from gpuhive.costmodel.model import CostModel
from gpuhive.costmodel.params import CostParams

log = get_logger("gpuhive.costmodel.calibrate")

#: Parameters the calibrator is allowed to move, with their search bounds.
#: Anything not listed here is held at its default: a constant that cannot be
#: identified from end-to-end timings should not be fitted from them.
_SEARCH_SPACE: dict[str, tuple[float, float]] = {
    "kernel_launch_ms": (0.002, 0.20),
    "stream_setup_ms": (0.005, 0.60),
    "device_sync_ms": (0.002, 0.30),
    "dispatch_ms": (0.005, 0.50),
    "p2p_efficiency": (0.30, 0.98),
    "nccl_efficiency": (0.25, 0.95),
    "host_staged_efficiency": (0.20, 0.92),
    "h2d_efficiency": (0.40, 0.98),
    "small_share_penalty": (0.05, 1.00),
    "small_share_threshold": (0.01, 0.30),
    "merge_flops_per_byte": (0.0, 4.0),
    "collective_latency_us": (1.0, 200.0),
}


@dataclass
class CalibrationSample:
    """One measured execution paired with the state and decision that produced it."""

    state: SystemState
    params: DecisionParams
    measured_ms: float
    cache_hit: bool = True

    def to_dict(self) -> dict:
        return {
            "state": self.state.to_dict(),
            "params": self.params.to_dict(),
            "measured_ms": self.measured_ms,
            "cache_hit": self.cache_hit,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CalibrationSample":
        return cls(
            state=SystemState.from_dict(payload["state"]),
            params=DecisionParams.from_dict(payload["params"]),
            measured_ms=float(payload["measured_ms"]),
            cache_hit=bool(payload.get("cache_hit", True)),
        )


@dataclass
class CalibrationReport:
    """Fitted parameters and, more importantly, the honest error figures.

    ``median_ape`` is the headline: the median absolute percentage error of the
    model's prediction against measurement.  ``rank_correlation`` matters more
    for RL pretraining than absolute accuracy, because a policy trained in the
    model only needs the model to *order* configurations the way the hardware
    does; a model with 25% absolute error but 0.95 rank correlation transfers
    well, and one with 8% error but 0.6 rank correlation does not.
    """

    params: CostParams
    n_samples: int
    median_ape: float
    mean_ape: float
    p90_ape: float
    rank_correlation: float
    baseline_median_ape: float
    per_class_ape: dict[str, float] = field(default_factory=dict)
    per_ndevices_ape: dict[str, float] = field(default_factory=dict)
    host: str = ""
    improved: bool = False

    def summary(self) -> str:
        lines = [
            f"Cost-model calibration on {self.host}  ({self.n_samples} samples)",
            f"  median APE   {self.median_ape:6.1f}%   "
            f"(uncalibrated {self.baseline_median_ape:.1f}%)",
            f"  mean APE     {self.mean_ape:6.1f}%",
            f"  p90 APE      {self.p90_ape:6.1f}%",
            f"  Spearman rho {self.rank_correlation:6.3f}   "
            "(configuration ordering; the figure that matters for pretraining)",
        ]
        if self.per_class_ape:
            lines.append("  by kernel class:")
            for k, v in sorted(self.per_class_ape.items()):
                lines.append(f"    {k:<16} {v:6.1f}%")
        if self.per_ndevices_ape:
            lines.append("  by participant count:")
            for k, v in sorted(self.per_ndevices_ape.items()):
                lines.append(f"    {k:<16} {v:6.1f}%")
        if self.median_ape > 30.0:
            lines.append(
                "  WARNING: median error above 30%. Pretraining in this model is "
                "still useful for shaping, but hardware fine-tuning is not "
                "optional and the reported gap must say so."
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["params"] = self.params.to_dict()
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path


def _spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Rank correlation without a scipy dependency."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 3:
        return float("nan")

    def rank(x):
        order = np.argsort(x)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(x), dtype=float)
        # average ties
        _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        if counts.max() > 1:
            sums = np.zeros(len(counts))
            np.add.at(sums, inverse, ranks)
            ranks = (sums / counts)[inverse]
        return ranks

    ra, rb = rank(a), rank(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


class Calibrator:
    """Fits :class:`CostParams` to measured executions by coordinate descent."""

    def __init__(
        self,
        samples: Iterable[CalibrationSample],
        *,
        base: CostParams | None = None,
        search_space: dict[str, tuple[float, float]] | None = None,
    ):
        self.samples = [s for s in samples if math.isfinite(s.measured_ms) and s.measured_ms > 0]
        if not self.samples:
            raise ValueError("no usable calibration samples")
        self.base = base or CostParams()
        self.space = dict(search_space or _SEARCH_SPACE)

    # ---------------------------------------------------------------- error
    def _predictions(self, params: CostParams) -> np.ndarray:
        model = CostModel(params, rng=np.random.default_rng(0))
        out = []
        for sample in self.samples:
            breakdown = model.predict(
                sample.state, sample.params, noise=False, cache_hit=sample.cache_hit
            )
            out.append(breakdown.total_ms if math.isfinite(breakdown.total_ms) else np.nan)
        return np.asarray(out, dtype=float)

    def _loss(self, params: CostParams) -> float:
        """Median absolute log-ratio -- scale-free and robust to a few outliers."""
        pred = self._predictions(params)
        meas = np.asarray([s.measured_ms for s in self.samples], dtype=float)
        ok = np.isfinite(pred) & (pred > 0)
        if ok.sum() < max(3, 0.5 * len(meas)):
            return float("inf")
        return float(np.median(np.abs(np.log(pred[ok] / meas[ok]))))

    # -------------------------------------------------------------- fitting
    def fit(
        self,
        *,
        rounds: int = 6,
        probes: int = 9,
        progress: Callable[[str], None] | None = None,
    ) -> CalibrationReport:
        """Coordinate descent over the bounded search space.

        Each round sweeps every free parameter, trying ``probes`` values
        log-spaced across its bounds and keeping the best.  With ~12 parameters
        and 6 rounds that is ~650 model evaluations, each of which is a few
        hundred microseconds -- the whole calibration takes under a second, which
        is the point of having an analytical model.
        """
        best = self.base
        best_loss = self._loss(best)
        baseline_loss = best_loss

        for round_idx in range(int(rounds)):
            improved_this_round = False
            for name, (low, high) in self.space.items():
                current = getattr(best, name)
                candidates = np.geomspace(max(low, 1e-6), high, probes) if low > 0 else np.linspace(low, high, probes)
                # Always include a local refinement around the current value.
                candidates = np.unique(
                    np.concatenate([candidates, [current * 0.8, current, current * 1.25]])
                )
                candidates = candidates[(candidates >= low) & (candidates <= high)]
                for value in candidates:
                    from dataclasses import replace as _replace

                    trial = _replace(best, **{name: float(value)})
                    loss = self._loss(trial)
                    if loss < best_loss - 1e-9:
                        best, best_loss = trial, loss
                        improved_this_round = True
                if progress:
                    progress(f"round {round_idx+1} {name}={getattr(best, name):.5g} loss={best_loss:.4f}")
            if not improved_this_round:
                log.debug("calibration converged after %d rounds", round_idx + 1)
                break

        return self._report(best, baseline_loss)

    def _report(self, params: CostParams, baseline_loss: float) -> CalibrationReport:
        from dataclasses import replace as _replace

        pred = self._predictions(params)
        meas = np.asarray([s.measured_ms for s in self.samples], dtype=float)
        ok = np.isfinite(pred) & (pred > 0)
        ape = 100.0 * np.abs(pred[ok] - meas[ok]) / meas[ok]

        per_class: dict[str, list[float]] = {}
        per_ndev: dict[str, list[float]] = {}
        for sample, p, good in zip(self.samples, pred, ok):
            if not good:
                continue
            err = 100.0 * abs(p - sample.measured_ms) / sample.measured_ms
            per_class.setdefault(sample.state.task.kernel_class.value, []).append(err)
            per_ndev.setdefault(f"{sample.params.n_devices} device(s)", []).append(err)

        median_ape = float(np.median(ape)) if ape.size else float("nan")
        final = _replace(
            params,
            calibrated=True,
            calibration_host=platform.node(),
            calibration_error_pct=median_ape,
            calibration_samples=int(ok.sum()),
        )
        return CalibrationReport(
            params=final,
            n_samples=int(ok.sum()),
            median_ape=median_ape,
            mean_ape=float(np.mean(ape)) if ape.size else float("nan"),
            p90_ape=float(np.percentile(ape, 90)) if ape.size else float("nan"),
            rank_correlation=_spearman(pred[ok], meas[ok]),
            baseline_median_ape=100.0 * (math.exp(baseline_loss) - 1.0),
            per_class_ape={k: float(np.median(v)) for k, v in per_class.items()},
            per_ndevices_ape={k: float(np.median(v)) for k, v in per_ndev.items()},
            host=platform.node(),
            improved=median_ape < 100.0 * (math.exp(baseline_loss) - 1.0),
        )


def calibrate_from_records(
    records: Iterable[dict],
    *,
    base: CostParams | None = None,
    rounds: int = 6,
) -> CalibrationReport:
    """Calibrate from serialised ``{state, params, measured_ms}`` records.

    This is the entry point used by ``gpuhive calibrate``, which replays the
    execution log produced during characterisation and hardware fine-tuning.
    """
    samples = [CalibrationSample.from_dict(r) for r in records]
    return Calibrator(samples, base=base).fit(rounds=rounds)
