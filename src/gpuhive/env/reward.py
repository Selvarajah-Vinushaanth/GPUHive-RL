"""The reward function, Eq. (2) of the proposal.

    r_t = l1*R_speed - l2*R_comm - l3*R_idle - l4*R_reg - l5*R_fail

Each term is defined here concretely, because "achieved execution speedup" and
"GPU idle time" admit several definitions and the choice changes what is learned.

``R_speed``
    ``log2`` of the speedup over the best single device, clipped.  Log rather
    than raw ratio for two reasons.  It makes the reward symmetric around
    "no better than one device" -- halving the time and doubling it are equal and
    opposite -- so the agent is not systematically biased toward parallelising.
    And it bounds the influence of the very large speedups available on the
    biggest tasks, which would otherwise dominate every gradient and let the
    agent ignore the small-task regime where the interesting decision lives.

``R_comm``
    Fraction of wall time spent moving data.  Penalised *in addition to* its
    effect on time, deliberately: two configurations with equal completion time
    are not equally good if one saturates the fabric, because the fabric is
    shared with whatever else the machine is doing.

``R_idle``
    Accumulated device-idle time as a fraction of the critical path -- exactly
    the hatched area of Figure 2(a).  This is the term that expresses the
    divisible-load insight directly: a share vector that leaves devices finishing
    at different times is penalised even when the total time happens to be good.

``R_reg``
    The regression penalty.  Non-zero only when the configuration is *worse* than
    the best single device.  This is what teaches the crossover of gap G4 -- the
    agent learns to decline to parallelise because parallelising badly is
    explicitly punished, not merely unrewarded.

``R_fail``
    Out-of-memory or execution failure.  Large, because a failed task is not a
    slow task: it is a broken application.

Every term is switchable, because Sec. 3.9.3 requires the ablation "drop each
reward term in turn, particularly the regression penalty".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Mapping

import numpy as np

from gpuhive.core import ExecutionMetrics, RewardTerms, get_logger

log = get_logger("gpuhive.env.reward")


@dataclass
class RewardConfig:
    """Weights and switches of Eq. (2)."""

    #: lambda_1 .. lambda_5
    w_speed: float = 1.0
    w_comm: float = 0.30
    w_idle: float = 0.30
    w_regression: float = 1.0
    #: Must exceed the worst reward a *successful* execution can earn, or the
    #: agent learns that failing is preferable to being very slow.  With every
    #: term clipped, that worst case is
    #:     w_speed*clip + w_comm*1 + w_idle*1 + w_regression*clip
    #:   = 1.0*3 + 0.3 + 0.3 + 1.0*3 = 6.6
    #: so 10.0 leaves a clear margin.  :meth:`RewardConfig.check` asserts it.
    w_failure: float = 10.0

    #: Per-term enable flags for the ablation study.
    use_speed: bool = True
    use_comm: bool = True
    use_idle: bool = True
    use_regression: bool = True
    use_failure: bool = True

    #: Clip on the log2 speedup term, so one enormous task cannot dominate.
    #: Applied to the regression penalty as well: an unbounded penalty means a
    #: single pathological episode contributes a gradient orders of magnitude
    #: larger than the rest of the batch combined, which is the training
    #: instability the risk register lists first.
    speed_clip: float = 3.0
    #: Extra penalty per participating device beyond the first, charged whatever
    #: the timing says.  Small on purpose: it represents the real but hard-to-
    #: measure cost of occupying a device another job could have used, and it
    #: breaks ties toward fewer devices when the timing is indistinguishable.
    device_cost: float = 0.01
    #: Reward for a cache hit.  Nudges the policy toward configurations it has
    #: already paid to compile, which is the RL-side expression of the
    #: cache-first design; zero during pretraining where compilation is not
    #: simulated.
    cache_bonus: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def ablated(cls, drop: str, **kwargs) -> "RewardConfig":
        """A config with one term switched off, for the reward ablation."""
        field_name = f"use_{drop}"
        if field_name not in cls.__dataclass_fields__:
            raise KeyError(
                f"no reward term {drop!r}; have "
                f"{[f[4:] for f in cls.__dataclass_fields__ if f.startswith('use_')]}"
            )
        return cls(**{**kwargs, field_name: False})

    @property
    def weights(self) -> tuple[float, float, float, float, float]:
        return (self.w_speed, self.w_comm, self.w_idle, self.w_regression, self.w_failure)

    @property
    def enabled(self) -> tuple[bool, bool, bool, bool, bool]:
        return (
            self.use_speed, self.use_comm, self.use_idle,
            self.use_regression, self.use_failure,
        )

    @property
    def worst_successful_reward(self) -> float:
        """Lower bound on the reward a successful execution can receive."""
        return -(
            (self.w_speed * self.speed_clip if self.use_speed else 0.0)
            + (self.w_comm if self.use_comm else 0.0)
            + (self.w_idle if self.use_idle else 0.0)
            + (self.w_regression * self.speed_clip if self.use_regression else 0.0)
        )

    def check(self) -> None:
        """Assert that failing is never preferable to succeeding slowly."""
        if not self.use_failure:
            return
        if -self.w_failure > self.worst_successful_reward:
            raise ValueError(
                f"w_failure={self.w_failure} is too small: a failure scores "
                f"{-self.w_failure:.2f} while the worst possible successful "
                f"execution scores {self.worst_successful_reward:.2f}, so the "
                "agent would learn that failing is the better option"
            )


class RewardFunction:
    """Turns :class:`ExecutionMetrics` into a scalar and its decomposition."""

    def __init__(self, config: RewardConfig | None = None):
        self.config = config or RewardConfig()
        self.config.check()

    def __call__(self, metrics: ExecutionMetrics, n_devices: int = 1) -> RewardTerms:
        return self.compute(metrics, n_devices)

    def compute(self, metrics: ExecutionMetrics, n_devices: int = 1) -> RewardTerms:
        cfg = self.config

        if metrics.failed:
            # A failure carries no timing information, so every other term is
            # meaningless and reporting them as zero would let a failed episode
            # look merely mediocre.
            return RewardTerms(
                speed=0.0, comm=0.0, idle=0.0, regression=0.0, failure=1.0,
                weights=cfg.weights, enabled=cfg.enabled,
            )

        baseline = metrics.baseline_single_ms
        total = max(1e-6, metrics.total_ms)

        if baseline > 0:
            speedup = baseline / total
            speed = float(np.clip(math.log2(max(1e-6, speedup)), -cfg.speed_clip, cfg.speed_clip))
            # The regression penalty is the shortfall below parity, and nothing
            # above it: a configuration that is faster than one device is not
            # rewarded twice.
            regression = float(
                min(cfg.speed_clip, max(0.0, -math.log2(max(1e-6, speedup))))
            )
        else:
            speed = 0.0
            regression = 0.0

        comm = float(np.clip(metrics.comm_fraction, 0.0, 1.0))

        # Idle time normalised by the critical path times the number of
        # participants, so the term is in [0, 1) and comparable across device
        # counts: four devices idle for half the run scores the same as two.
        if len(metrics.per_device_ms) > 1:
            critical = max(metrics.per_device_ms)
            denom = critical * len(metrics.per_device_ms)
            idle = float(metrics.idle_ms / denom) if denom > 0 else 0.0
        else:
            idle = 0.0

        terms = RewardTerms(
            speed=speed, comm=comm, idle=idle, regression=regression, failure=0.0,
            weights=cfg.weights, enabled=cfg.enabled,
        )

        # Two small adjustments folded into the speed term so the decomposition
        # still sums to the scalar the agent sees.
        extra = 0.0
        if cfg.device_cost:
            extra -= cfg.device_cost * max(0, n_devices - 1)
        if cfg.cache_bonus and metrics.cache_hit:
            extra += cfg.cache_bonus
        if extra and cfg.use_speed and cfg.w_speed:
            terms.speed += extra / cfg.w_speed
        return terms

    def describe(self) -> str:
        cfg = self.config
        parts = []
        for name, weight, on in zip(
            ("speed", "comm", "idle", "regression", "failure"),
            cfg.weights, cfg.enabled,
        ):
            parts.append(f"{name}={weight:g}" if on else f"{name}=OFF")
        return "r = " + " ".join(parts)
