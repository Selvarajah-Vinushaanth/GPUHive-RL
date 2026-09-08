"""Reference optima: exhaustive search and the closed-form divisible-load solution.

Two baselines of Sec. 3.9.3 live here, plus the *measured bound* that makes the
headline result interpretable.

``exhaustive_optimum``
    Baseline 7.  Enumerates the reachable configuration space and returns the
    best.  On small instances this is the "measured optimum" against which the
    learned policy's optimality gap is reported -- the most demanding and most
    informative comparison in the evaluation (Sec. 3.8).

``analytic_divisible_load_shares``
    The classical closed-form solution of divisible load theory [3]: shares that
    equalise finishing times.  It is optimal under the linear cost assumptions of
    the theory and *not* optimal here, because replication, merge and the small-
    share penalty break linearity.  Reporting where it falls short is precisely
    the theoretical contribution claimed in Sec. 1.7.

The enumeration is deliberately explicit about what "the reachable space" means:
it is the space expressible through the decision-parameter contract.  Comparing
that optimum against a hand-written CUDA implementation is a separate experiment
(Sec. 3.9.3, "contract expressiveness") that measures what the abstraction costs.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from gpuhive.core import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    DecisionParams,
    ExecutionMode,
    SystemState,
    get_logger,
)
from gpuhive.costmodel.model import CostModel

log = get_logger("gpuhive.costmodel.optimum")


def _simplex_grid(n: int, steps: int) -> Iterator[tuple[float, ...]]:
    """All points on an ``n``-simplex quantised to ``1/steps``.

    The count is ``C(steps + n - 1, n - 1)``: 21 for two devices at 5% resolution,
    231 for three, 1771 for four.  That is small enough to sweep exhaustively for
    the reference optimum and far too large to sweep at runtime, which is the
    argument for a learned policy in the first place.
    """
    if n == 1:
        yield (1.0,)
        return
    # Stars and bars: choose n-1 separator positions out of steps + n - 1, so
    # the parts sum to exactly `steps` and the grid contains the equal split.
    for cut in itertools.combinations(range(1, steps + n), n - 1):
        prev = 0
        parts = []
        for c in cut:
            parts.append(c - prev - 1)
            prev = c
        parts.append(steps + n - 1 - prev)
        yield tuple(p / steps for p in parts)


def enumerate_configurations(
    state: SystemState,
    *,
    share_steps: int = 20,
    max_devices: int | None = None,
    include_single: bool = True,
    chunk_choices: Sequence[int] | None = None,
    block_choices: Sequence[int] | None = None,
    mask=None,
) -> Iterator[DecisionParams]:
    """Yield every configuration expressible through the contract on *state*.

    ``share_steps=20`` gives a 5% grid, which Sec. 3.9.3 describes as "sweeping
    the ratio simplex on a grid".  Raising it improves the bound and costs
    combinatorially.
    """
    ids = [d.index for d in state.snapshot.devices if d.available]
    if mask is not None:
        ids = [d for d in ids if d in mask.allowed_devices or d in mask.allowed_solo]
    max_devices = min(max_devices or len(ids), len(ids))
    chunks = list(chunk_choices or CHUNK_CHOICES)
    blocks = list(block_choices or BLOCK_CHOICES)

    if include_single:
        for dev in ids:
            if mask is not None and dev not in mask.allowed_solo:
                continue
            for block in blocks:
                yield DecisionParams.single_device(
                    dev, block_size=block, source="exhaustive"
                )

    if not state.task.divisible:
        return

    for k in range(2, max_devices + 1):
        for subset in itertools.combinations(ids, k):
            same_node = state.snapshot.same_node(subset)
            paths = state.interconnect.supported_paths(subset, same_node)
            if mask is not None:
                paths = [p for p in paths if p in mask.allowed_comms()]
            if not paths:
                continue
            for shares in _simplex_grid(k, share_steps):
                if min(shares) <= 0:
                    continue          # a zero share is the (k-1)-subset case
                for path in paths:
                    for chunk in chunks:
                        mode = (
                            ExecutionMode.DATA_PARALLEL if chunk == 1
                            else ExecutionMode.HYBRID_CHUNKED
                        )
                        if mask is not None and mode not in mask.allowed_modes():
                            continue
                        for block in blocks:
                            try:
                                yield DecisionParams.from_arrays(
                                    list(subset), list(shares),
                                    chunk_size=chunk, block_size=block,
                                    execution_mode=mode, comm_path=path,
                                    source="exhaustive", prune=False,
                                )
                            except Exception:
                                continue


@dataclass
class OptimumResult:
    """Best configuration found, and how much of the space was searched."""

    params: DecisionParams
    predicted_ms: float
    evaluated: int
    exhaustive: bool
    best_single_ms: float
    best_single_device: int

    @property
    def speedup_over_single(self) -> float:
        if self.predicted_ms <= 0 or not math.isfinite(self.predicted_ms):
            return 0.0
        return self.best_single_ms / self.predicted_ms


def exhaustive_optimum(
    state: SystemState,
    model: CostModel | None = None,
    *,
    share_steps: int = 20,
    max_devices: int | None = None,
    budget: int = 200_000,
    chunk_choices: Sequence[int] | None = None,
    block_choices: Sequence[int] | None = (256,),
    mask=None,
) -> OptimumResult:
    """Baseline 7 -- the measured bound on achievable performance.

    Noise is disabled during the sweep: the reference is the model's *expected*
    time for each configuration, not one noisy draw, or the "optimum" would be
    whichever configuration happened to get a lucky sample.

    ``block_choices`` defaults to a single value because block size is nearly
    orthogonal to the partitioning decision and including it multiplies the sweep
    fivefold for very little movement in the optimum; pass ``None`` to search it
    too when that assumption is being tested.
    """
    model = model or CostModel()
    best: DecisionParams | None = None
    best_ms = float("inf")
    evaluated = 0
    truncated = False

    for candidate in enumerate_configurations(
        state,
        share_steps=share_steps,
        max_devices=max_devices,
        chunk_choices=chunk_choices,
        block_choices=block_choices,
        mask=mask,
    ):
        if evaluated >= budget:
            truncated = True
            break
        breakdown = model.predict(state, candidate, noise=False, cache_hit=True)
        evaluated += 1
        if breakdown.oom:
            continue
        if breakdown.total_ms < best_ms:
            best_ms = breakdown.total_ms
            best = candidate

    if best is None:
        # Everything was infeasible; the largest-memory device alone is the only
        # remaining option and the caller's validator will handle it if it fails.
        fallback = max(state.snapshot.devices, key=lambda d: d.free_mem_bytes)
        best = DecisionParams.single_device(fallback.index, source="exhaustive")
        best_ms = model.predict(state, best, noise=False).total_ms

    single_dev, single_ms = model.best_single_device_ms(state)
    return OptimumResult(
        params=best,
        predicted_ms=float(best_ms),
        evaluated=evaluated,
        exhaustive=not truncated,
        best_single_ms=float(single_ms),
        best_single_device=int(single_dev),
    )


def analytic_divisible_load_shares(
    state: SystemState,
    subset: Sequence[int],
    *,
    include_transfer: bool = True,
) -> np.ndarray:
    """Closed-form shares that equalise finishing times [3].

    Solving ``w_i (W/theta_i + D/beta_0i) = const`` subject to ``sum w_i = 1``
    gives ``w_i proportional to 1 / (W/theta_i + D/beta_0i)``.  With
    ``include_transfer=False`` this degenerates to shares proportional to
    throughput, which is the "capability proportional" idea done with *measured*
    rather than nominal capability -- a deliberately stronger baseline than the
    specification-derived one.

    The result is optimal only under the linear cost assumptions of divisible
    load theory.  It cannot express the replication term, the merge cost, or the
    small-share penalty, so where it loses to the learned policy the loss is
    attributable to a specific missing term rather than to tuning.
    """
    task = state.task
    rates = []
    for g in subset:
        dev = state.snapshot.device(g)
        theta = dev.effective_throughput(task.kernel_class)
        compute_per_unit = task.work / max(1.0, theta)
        transfer_per_unit = 0.0
        if include_transfer:
            divisible_bytes = max(0, task.data_bytes - task.replicated_bytes)
            transfer_per_unit = divisible_bytes / max(1e8, dev.h2d_gbps * 1e9)
        rates.append(1.0 / max(1e-12, compute_per_unit + transfer_per_unit))
    weights = np.asarray(rates, dtype=float)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    return weights / weights.sum()
