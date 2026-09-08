"""Baseline 7 (the measured optimum) and the analytical divisible-load solution.

    "Exhaustive search -- finds the best configuration for smaller workloads and
    provides a reference for evaluating the RL policy." (Sec. 3.9.3)

and why it is the most important comparison in the study (Sec. 3.8):

    "The comparison against the exhaustive optimum is the most demanding and the
    most informative, since it quantifies how much of the achievable gain the
    learned policy actually captures."

Two important caveats, stated here because they bound what the optimality gap
means:

1. The search is over the space **expressible through the decision-parameter
   contract**.  It is therefore an upper bound on what the framework can achieve,
   not on what hand-written CUDA can.  Sec. 3.9.3's separate "contract
   expressiveness" experiment measures the difference, and that is where the cost
   of the abstraction is quantified.
2. Evaluated with the cost model, the optimum is the model's optimum.  Against
   real execution, the search is over *measured* times and the bound is real but
   expensive -- which is why it is restricted to small instances.
"""

from __future__ import annotations

import itertools
import time
from typing import Sequence

import numpy as np

from gpuhive.agent.policy import Policy
from gpuhive.baselines.simple import BestSingleGPUPolicy, _best_comm, _block
from gpuhive.core import (
    DecisionParams,
    ExecutionMode,
    FeasibilityMask,
    SystemState,
    get_logger,
)

log = get_logger("gpuhive.baselines.exhaustive")


class ExhaustivePolicy(Policy):
    """Sweeps the contract-expressible space and returns the best configuration.

    Parameters
    ----------
    share_steps:
        Resolution of the simplex grid.  20 gives 5% granularity, which is the
        "sweeping the ratio simplex on a grid" of Sec. 3.9.3.  The number of grid
        points is ``C(steps + n - 1, n - 1)``: 21 for two devices, 231 for three,
        1771 for four -- feasible offline, and hopeless at runtime, which is the
        argument for a learned policy.
    measured:
        When true the sweep is timed on real hardware instead of scored by the
        cost model.  Combinatorially expensive, so ``budget`` bounds it and the
        result records whether the search was truly exhaustive.
    """

    name = "exhaustive"
    version = "exhaustive-search"

    def __init__(
        self,
        cost_model=None,
        *,
        share_steps: int = 20,
        budget: int = 200_000,
        block_choices: Sequence[int] | None = (256,),
        backend=None,
        measured: bool = False,
        repeats: int = 1,
    ):
        if cost_model is None:
            from gpuhive.costmodel import CostModel

            cost_model = CostModel()
        self.cost_model = cost_model
        self.share_steps = int(share_steps)
        self.budget = int(budget)
        self.block_choices = block_choices
        self.backend = backend
        self.measured = bool(measured)
        self.repeats = int(repeats)
        self.last_evaluated = 0
        self.last_exhaustive = True
        self.last_search_seconds = 0.0

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        started = time.perf_counter()
        if self.measured:
            params = self._search_measured(state, mask)
        else:
            params = self._search_modelled(state, mask)
        self.last_search_seconds = time.perf_counter() - started
        params.notes.update({
            "evaluated": self.last_evaluated,
            "exhaustive": self.last_exhaustive,
            "search_seconds": round(self.last_search_seconds, 3),
            "search_basis": "measured" if self.measured else "cost-model",
        })
        return params

    def _search_modelled(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        from gpuhive.costmodel import exhaustive_optimum

        result = exhaustive_optimum(
            state, self.cost_model,
            share_steps=self.share_steps, budget=self.budget,
            block_choices=self.block_choices, mask=mask,
        )
        self.last_evaluated = result.evaluated
        self.last_exhaustive = result.exhaustive
        params = result.params
        return DecisionParams.from_dict({
            **params.to_dict(), "source": self.name, "policy_version": self.version,
        })

    def _search_measured(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        """Time every candidate on hardware.  Only sane for small instances."""
        from gpuhive.costmodel.optimum import enumerate_configurations
        from gpuhive.exec.base import ExecutionRequest

        if self.backend is None:
            raise ValueError("measured exhaustive search needs a backend")

        best, best_ms, evaluated = None, float("inf"), 0
        truncated = False
        for candidate in enumerate_configurations(
            state, share_steps=self.share_steps, block_choices=self.block_choices,
            mask=mask,
        ):
            if evaluated >= self.budget:
                truncated = True
                break
            times = []
            for _ in range(max(1, self.repeats)):
                metrics = self.backend.run(ExecutionRequest(
                    spec=state.task if hasattr(state.task, "dims") else None,
                    params=candidate, verify=False,
                    options={"state": state, "snapshot": state.snapshot},
                ))
                if metrics.failed:
                    times = []
                    break
                times.append(metrics.total_ms)
            evaluated += 1
            if not times:
                continue
            elapsed = float(np.median(times))
            if elapsed < best_ms:
                best, best_ms = candidate, elapsed
        self.last_evaluated = evaluated
        self.last_exhaustive = not truncated
        if best is None:
            return BestSingleGPUPolicy().decide(state, mask)
        return DecisionParams.from_dict({
            **best.to_dict(), "source": self.name, "policy_version": self.version,
        })


class AnalyticalPolicy(Policy):
    """The closed-form divisible-load solution [3].

    Shares that equalise finishing times under the linear cost assumptions of
    divisible load theory.  Not one of the seven baselines, but included because
    Sec. 1.7 makes a specific theoretical claim about it: the work "tests whether
    the classical divisible load result that optimal shares equalise finishing
    times can be recovered by a learning agent under realistic conditions where
    transfer cost, memory limits and interference make the closed form solution
    inapplicable."

    Measuring where this policy falls short of the exhaustive optimum is how that
    claim is tested, and the shortfall is attributable to specific missing terms:
    replication, merge cost, and the small-share occupancy penalty, none of which
    the closed form can express.
    """

    name = "analytical"
    version = "divisible-load-theory"

    def __init__(self, include_transfer: bool = True, participants: int | None = None):
        self.include_transfer = bool(include_transfer)
        self.participants = participants

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        from gpuhive.costmodel import analytic_divisible_load_shares

        devices = mask.allowed_devices[: self.participants or mask.max_participants]
        if len(devices) < 2 or not state.task.divisible:
            return BestSingleGPUPolicy().decide(state, mask)
        shares = analytic_divisible_load_shares(
            state, devices, include_transfer=self.include_transfer
        )
        return DecisionParams.from_arrays(
            devices, shares, chunk_size=1, block_size=_block(mask),
            execution_mode=ExecutionMode.DATA_PARALLEL,
            comm_path=_best_comm(state, devices, mask),
            policy_version=self.version, source=self.name, prune=False,
        )
