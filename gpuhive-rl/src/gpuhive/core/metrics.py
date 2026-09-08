"""What one execution produced, and the reward computed from it (Sec. 3.5.4).

:class:`ExecutionMetrics` is filled in by the execution plane (real or
simulated) and is the *only* thing the reward function is allowed to see.  Every
evaluation metric of Table 4 is derivable from it, which is what lets the same
record serve both RL training and the results tables.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping

import numpy as np


@dataclass
class ExecutionMetrics:
    """Measured outcome of executing one task under one configuration.

    All times are milliseconds and all volumes are bytes.  ``total_ms`` is the
    end-to-end wall time the application observes -- transfers, launches, merge
    and synchronisation included -- and it is the dependent variable of the whole
    study.

    Attributes
    ----------
    per_device_ms:
        Busy time per participating device, in :attr:`selected_gpus` order.  The
        spread of this vector is the load imbalance of Table 4 and the idle-time
        term of the reward.
    baseline_single_ms:
        Time the best single GPU took (measured, or the cost model's estimate).
        The denominator of speedup and the reference for the regression penalty
        that stops the agent parallelising when it should not.
    cache_hit:
        Whether the compiled artefact was reused.  Tracked as a training
        diagnostic (Sec. 3.4.1: the cache is expected to warm up over training)
        and reported as code-generation overhead at inference.
    """

    total_ms: float
    compute_ms: float = 0.0
    h2d_ms: float = 0.0
    d2h_ms: float = 0.0
    comm_ms: float = 0.0
    merge_ms: float = 0.0
    sync_ms: float = 0.0
    launch_overhead_ms: float = 0.0

    #: The merged result, when the caller asked for it with ``return_output``.
    #: Deliberately absent from :meth:`to_dict`: a metrics record is one row of
    #: a results table, and an array of hundreds of megabytes has no business
    #: being serialised into it, copied by ``asdict``, or compared for equality.
    output: Any = field(default=None, repr=False, compare=False)

    per_device_ms: list[float] = field(default_factory=list)
    per_device_bytes: list[int] = field(default_factory=list)
    per_device_util: list[float] = field(default_factory=list)
    selected_gpus: list[int] = field(default_factory=list)

    bytes_h2d: int = 0
    bytes_d2h: int = 0
    bytes_p2p: int = 0

    baseline_single_ms: float = 0.0
    decision_ms: float = 0.0
    codegen_ms: float = 0.0
    compile_ms: float = 0.0
    validation_ms: float = 0.0

    cache_hit: bool = False
    fallback_used: bool = False
    oom: bool = False
    failed: bool = False
    error: str = ""
    correct: bool | None = None
    max_abs_error: float = 0.0
    max_rel_error: float = 0.0

    backend: str = ""
    config_hash: str = ""
    policy_source: str = ""
    task_name: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    # --------------------------------------------------------------- derived
    @property
    def n_devices(self) -> int:
        return max(1, len(self.selected_gpus))

    @property
    def speedup(self) -> float:
        """Best-single-GPU time divided by achieved time (Table 4)."""
        if self.failed or self.total_ms <= 0 or self.baseline_single_ms <= 0:
            return 0.0
        return self.baseline_single_ms / self.total_ms

    @property
    def throughput_ratio(self) -> float:
        return self.speedup / self.n_devices if self.n_devices else 0.0

    @property
    def idle_ms(self) -> float:
        """Device-idle time, **summed across participants**.

        Devices that finish before the last one are idle for the difference, and
        this is the sum of those differences -- exactly the hatched area of
        Figure 2(a).  Note it is not a fraction of the wall time and can exceed
        it: four devices each idle for half the run accumulate two run-lengths of
        idle.  The reward normalises by the participant count for that reason.
        """
        if len(self.per_device_ms) < 2:
            return 0.0
        finish = max(self.per_device_ms)
        return float(sum(finish - t for t in self.per_device_ms))

    @property
    def load_imbalance(self) -> float:
        """Max-to-mean ratio minus one; 0 when all devices finish together."""
        if len(self.per_device_ms) < 2:
            return 0.0
        arr = np.asarray(self.per_device_ms, dtype=float)
        mean = float(arr.mean())
        if mean <= 0:
            return 0.0
        return float(arr.max() / mean - 1.0)

    @property
    def utilisation(self) -> float:
        """Mean fraction of the wall time each participant was busy."""
        if not self.per_device_ms or self.total_ms <= 0:
            return 0.0
        return float(np.mean([min(1.0, t / self.total_ms) for t in self.per_device_ms]))

    @property
    def comm_fraction(self) -> float:
        if self.total_ms <= 0:
            return 0.0
        return float((self.comm_ms + self.merge_ms + self.h2d_ms + self.d2h_ms) / self.total_ms)

    @property
    def overhead_ms(self) -> float:
        """Framework overhead the application would not pay without us."""
        return self.decision_ms + self.codegen_ms + self.compile_ms + self.validation_ms

    def to_dict(self) -> dict:
        # A field-by-field copy rather than ``asdict``: ``asdict`` deep-copies,
        # which for a returned result array means duplicating the whole answer
        # every time a record is written.
        out = {f.name: getattr(self, f.name)
               for f in fields(self) if f.name != "output"}
        out.update(
            speedup=self.speedup,
            idle_ms=self.idle_ms,
            load_imbalance=self.load_imbalance,
            utilisation=self.utilisation,
            comm_fraction=self.comm_fraction,
            overhead_ms=self.overhead_ms,
        )
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExecutionMetrics":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})

    @classmethod
    def failure(cls, error: str, *, oom: bool = False, **kwargs: Any) -> "ExecutionMetrics":
        return cls(total_ms=float("inf"), failed=True, oom=oom, error=error, **kwargs)


@dataclass
class RewardTerms:
    """The decomposed reward of Eq. (2), kept so ablations can drop one term.

    ``r = l1*speed - l2*comm - l3*idle - l4*regression - l5*fail``

    Storing the terms rather than only the scalar is what makes the reward
    ablation of Sec. 3.9.3 ("drop each reward term in turn") a configuration
    change rather than a code change, and it makes training curves diagnosable:
    a policy that stops improving usually has one term dominating.
    """

    speed: float = 0.0
    comm: float = 0.0
    idle: float = 0.0
    regression: float = 0.0
    failure: float = 0.0
    weights: tuple[float, float, float, float, float] = (1.0, 0.3, 0.3, 1.0, 10.0)
    enabled: tuple[bool, bool, bool, bool, bool] = (True, True, True, True, True)

    @property
    def total(self) -> float:
        l1, l2, l3, l4, l5 = self.weights
        e = self.enabled
        return float(
            (l1 * self.speed if e[0] else 0.0)
            - (l2 * self.comm if e[1] else 0.0)
            - (l3 * self.idle if e[2] else 0.0)
            - (l4 * self.regression if e[3] else 0.0)
            - (l5 * self.failure if e[4] else 0.0)
        )

    def to_dict(self) -> dict:
        out = asdict(self)
        out["total"] = self.total
        return out
