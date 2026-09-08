"""Baseline 6: dynamic chunked scheduling with work stealing.

    "Self scheduling and its refinements hand out chunks of decreasing size from
    a shared pool so that faster workers consume more, with guided self-
    scheduling formalizing the chunk size schedule [22]. Work stealing lets an
    idle worker take work from a busy one [23]. On GPUs these transfer only
    partially, because each chunk carries kernel-launch and transfer cost, so the
    chunk size must amortize dispatch while still balancing load -- and choosing
    it is itself the tuning problem the runtime is supposed to eliminate."
    (Sec. 2.4.2)

That last clause is why this baseline is interesting and why implementing it
honestly matters.  Dynamic scheduling *does* adapt to heterogeneity and to
background load without being told about either -- it is the strongest of the
non-learned baselines under exactly the conditions supposition (ii) is about.
Its weakness is not adaptivity; it is that its own tuning parameter is
unspecified, and the wrong choice costs more than the imbalance it fixes.

The implementation therefore does two things:

1. It genuinely simulates the guided self-scheduling handout, so the resulting
   shares are what a work-stealing runtime would actually converge to on this
   machine under this load -- not a proportional split relabelled.
2. It exposes the chunk-size schedule as the free parameter it is, and the
   evaluation sweeps it, so the reported comparison is against the *best* setting
   of the baseline rather than a convenient one.
"""

from __future__ import annotations

import math

import numpy as np

from gpuhive.agent.policy import Policy
from gpuhive.baselines.simple import BestSingleGPUPolicy, _best_comm, _block
from gpuhive.core import (
    CHUNK_CHOICES,
    DecisionParams,
    ExecutionMode,
    FeasibilityMask,
    SystemState,
    get_logger,
)

log = get_logger("gpuhive.baselines.dynamic")


class DynamicPolicy(Policy):
    """Guided self-scheduling, resolved into an equivalent share vector.

    The runtime's contract is declarative, so a genuinely dynamic scheduler has
    to be expressed as the allocation it *would produce*.  That is not a
    weakening: guided self-scheduling is deterministic given the device rates,
    so simulating the handout gives exactly the shares the real thing converges
    to, and expressing them through the contract means this baseline drives the
    same execution path as every other -- which is the comparison's whole basis.

    What the simulation captures that a static ratio does not:

    * faster devices pull more chunks, without anyone computing a ratio;
    * a device that is busy pulls fewer, because its rate is its *live* rate;
    * the dispatch cost of each pull is charged, so a too-small chunk size makes
      the schedule worse rather than merely finer.
    """

    name = "dynamic"
    version = "guided-self-scheduling"

    def __init__(
        self,
        chunk_size: int = 4,
        *,
        guided: bool = True,
        steal: bool = True,
        dispatch_ms: float = 0.05,
    ):
        self.chunk_size = int(chunk_size)
        self.guided = bool(guided)
        self.steal = bool(steal)
        # Per-pull cost: a launch plus a transfer set-up. This is what makes the
        # chunk size a trade-off rather than "smaller is always better".
        self.dispatch_ms = float(dispatch_ms)
        self.version = (
            f"guided-self-scheduling-k{chunk_size}" if guided
            else f"fixed-chunk-k{chunk_size}"
        )

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        task = state.task
        devices = mask.allowed_devices[: mask.max_participants]
        if len(devices) < 2 or not task.divisible:
            return BestSingleGPUPolicy().decide(state, mask)

        shares = self._simulate_handout(state, devices)
        chunk = self.chunk_size if self.chunk_size in mask.allowed_chunks() else 1
        mode = (
            ExecutionMode.HYBRID_CHUNKED if chunk > 1 else ExecutionMode.DATA_PARALLEL
        )
        if mode not in mask.allowed_modes():
            mode, chunk = ExecutionMode.DATA_PARALLEL, 1

        return DecisionParams.from_arrays(
            devices, shares, chunk_size=chunk, block_size=_block(mask),
            execution_mode=mode, comm_path=_best_comm(state, devices, mask),
            policy_version=self.version, source=self.name, prune=False,
        )

    def _simulate_handout(self, state: SystemState, devices) -> np.ndarray:
        """Run the guided self-scheduling loop and report the resulting shares.

        Guided self-scheduling hands the next worker ``remaining / P`` units,
        so chunk sizes decay geometrically: large early to amortise dispatch,
        small at the end to balance the tail.  Each device is charged its own
        rate plus the dispatch cost, so a device that is busy or slow simply
        arrives back at the pool later and takes fewer chunks.
        """
        rates = np.array([
            max(1e-9, state.snapshot.device(g).effective_throughput(
                state.task.kernel_class, apply_load=True
            ))
            for g in devices
        ])
        total_work = max(1.0, state.task.work)
        n = len(devices)

        # Resolution of the simulated handout.  Finer than the real chunk count
        # so the converged shares are not quantised by the simulation itself.
        units = max(n * 64, 512)
        unit_work = total_work / units
        remaining = units
        assigned = np.zeros(n)
        available_at = np.zeros(n)          # when each device next asks for work
        min_chunk = max(1, units // (n * max(1, self.chunk_size) * 8))

        guard = 0
        while remaining > 0 and guard < 100_000:
            guard += 1
            worker = int(np.argmin(available_at))
            if self.guided:
                take = max(min_chunk, int(math.ceil(remaining / n)))
            else:
                take = max(min_chunk, units // (n * max(1, self.chunk_size)))
            take = min(take, remaining)
            assigned[worker] += take
            duration_ms = 1000.0 * (take * unit_work) / rates[worker] + self.dispatch_ms
            available_at[worker] += duration_ms
            remaining -= take

        if self.steal and assigned.min() == 0:
            # A device that never got a chunk would not exist in the real
            # scheduler's output either; give it the floor so the contract stays
            # well-formed and the device is pruned by from_arrays if tiny.
            assigned = np.maximum(assigned, 1.0)

        shares = assigned / assigned.sum()
        return shares

    @staticmethod
    def sweep() -> list["DynamicPolicy"]:
        """Every chunk-size setting, for reporting the baseline at its best.

        Comparing against one arbitrary chunk size would understate the
        baseline; the harness runs all of these and reports the best, which is
        the honest comparison given the proposal's own criticism is that the
        chunk size is *untuned* in practice, not that it cannot be tuned.
        """
        return [DynamicPolicy(chunk_size=k) for k in CHUNK_CHOICES if k > 1]
