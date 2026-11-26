"""Baselines 1-3, plus the fallback heuristic and a random control."""

from __future__ import annotations

import numpy as np

from gpuhive.agent.policy import Policy
from gpuhive.core import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    DecisionParams,
    ExecutionMode,
    FeasibilityMask,
    SystemState,
    get_logger,
)

log = get_logger("gpuhive.baselines")


def _best_comm(state: SystemState, subset, mask: FeasibilityMask) -> CommPath:
    """The fastest available path for *subset*, respecting the mask.

    Every multi-device baseline uses this, so none of them is disadvantaged by a
    bad communication choice: the comparison is about *partitioning*, and giving
    a baseline a worse comm path than the learned policy would flatter the
    learned policy for the wrong reason.
    """
    same_node = state.snapshot.same_node(subset)
    supported = [
        p for p in state.interconnect.supported_paths(subset, same_node)
        if p is not CommPath.NONE and p in mask.allowed_comms()
    ]
    if not supported:
        return CommPath.HOST_STAGED
    # Ordered best-first by supported_paths(); prefer a peer path when the merge
    # is a reduction and host staging when it is a concatenation, which is the
    # asymmetry the cost model prices.
    if state.task.merge.is_reduction:
        return supported[0]
    return CommPath.HOST_STAGED if CommPath.HOST_STAGED in supported else supported[0]


class BestSingleGPUPolicy(Policy):
    """Baseline 1: the fastest individual GPU.

    "Fastest" is decided by measured effective throughput *for this kernel*, not
    by a specification figure -- using nominal capability here would make the
    reference weaker than it should be on memory-bound workloads and would
    inflate every reported speedup.
    """

    name = "single"
    version = "best-single-gpu"

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        candidates = mask.allowed_solo or mask.allowed_devices
        if not candidates:
            candidates = state.device_ids
        task = state.task

        def _solo_score(g: int) -> float:
            dev = state.snapshot.device(g)
            theta = max(1.0, dev.effective_throughput(task.kernel_class))
            comp_s = task.work / theta
            xfer_s = (
                task.data_bytes / (max(0.1, dev.h2d_gbps) * 1e9)
                + task.output_bytes / (max(0.1, dev.d2h_gbps) * 1e9)
            )
            return 1.0 / max(1e-12, comp_s + xfer_s)

        best = max(candidates, key=_solo_score)
        return DecisionParams.single_device(
            best, block_size=_block(mask), policy_version=self.version, source=self.name
        )


class EqualPolicy(Policy):
    """Baseline 2: equal shares over every usable device.

    The practical default, and the one Figure 2(a) is about.  It uses *all*
    admissible devices deliberately: the whole point of the comparison is that a
    fixed rule cannot decide how many devices to recruit, so letting it choose
    would make it a different baseline.
    """

    name = "equal"
    version = "equal-split"

    def __init__(self, chunk_size: int = 1):
        self.chunk_size = int(chunk_size)

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        devices = mask.allowed_devices[: mask.max_participants]
        if len(devices) < 2 or not state.task.divisible:
            return BestSingleGPUPolicy().decide(state, mask)
        shares = np.full(len(devices), 1.0 / len(devices))
        chunk = self.chunk_size if self.chunk_size in mask.allowed_chunks() else 1
        return DecisionParams.from_arrays(
            devices, shares,
            chunk_size=chunk,
            block_size=_block(mask),
            execution_mode=(
                ExecutionMode.DATA_PARALLEL if chunk == 1 else ExecutionMode.HYBRID_CHUNKED
            ),
            comm_path=_best_comm(state, devices, mask),
            policy_version=self.version, source=self.name, prune=False,
        )


class ProportionalPolicy(Policy):
    """Baseline 3: shares proportional to device capability.

    Two variants, and the difference between them is the point of Sec. 2.5.

    ``metric="spec"`` (default) weights by the *nominal* capability scalar that a
    specification sheet supplies.  This is the honest version of the baseline as
    practised, and it is the one that mispredicts per kernel: it cannot know that
    an RTX 4090 loses to an A100 on a stencil.

    ``metric="measured"`` weights by the *measured* per-kernel throughput from the
    characterisation sweep.  This is a deliberately stronger baseline than the
    literature's, and it is the one that matters: if the learned policy cannot
    beat proportional splitting with measured throughputs, then what it has
    learned is only what characterisation already knew, and the proposal's
    supposition (ii) -- that the payoff comes from live adaptation -- is where the
    remaining gain has to come from.
    """

    name = "proportional"

    def __init__(self, metric: str = "spec", include_load: bool = False):
        if metric not in ("spec", "measured"):
            raise ValueError(f"metric must be 'spec' or 'measured', got {metric!r}")
        self.metric = metric
        self.include_load = bool(include_load)
        self.version = f"proportional-{metric}" + ("-load" if include_load else "")
        self.name = f"proportional-{metric}"

    def weights(self, state: SystemState, devices) -> np.ndarray:
        out = []
        for g in devices:
            dev = state.snapshot.device(g)
            if self.metric == "spec":
                value = dev.spec_capability
                if self.include_load:
                    value *= max(0.05, 1.0 - dev.utilisation)
            else:
                value = dev.effective_throughput(
                    state.task.kernel_class, apply_load=self.include_load
                )
            out.append(max(1e-9, float(value)))
        weights = np.asarray(out, dtype=float)
        return weights / weights.sum()

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        devices = mask.allowed_devices[: mask.max_participants]
        if len(devices) < 2 or not state.task.divisible:
            return BestSingleGPUPolicy().decide(state, mask)
        return DecisionParams.from_arrays(
            devices, self.weights(state, devices),
            chunk_size=1, block_size=_block(mask),
            execution_mode=ExecutionMode.DATA_PARALLEL,
            comm_path=_best_comm(state, devices, mask),
            policy_version=self.version, source=self.name, prune=False,
        )


class HeuristicPolicy(Policy):
    """The deterministic fallback the runtime uses when the policy is unavailable.

    Sec. 3.10: "a failure of the learning component still leaves a working
    transparent multi GPU runtime driven by a heuristic policy".

    It is not a strawman.  It uses measured throughput, discounts for background
    load, and -- unlike every fixed baseline -- it *declines to parallelise* when
    the estimated transfer and merge cost exceeds the estimated compute saving.
    That last behaviour is what a serious hand-written rule would do, and
    including it is what makes the learned policy's advantage a real result
    rather than an artefact of a weak comparison.
    """

    name = "heuristic"
    version = "heuristic-v1"

    def __init__(self, cost_model=None, min_speedup: float = 1.08):
        if cost_model is None:
            from gpuhive.costmodel import CostModel

            cost_model = CostModel()
        self.cost_model = cost_model
        self.min_speedup = float(min_speedup)

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        single = BestSingleGPUPolicy().decide(state, mask)
        devices = mask.allowed_devices[: mask.max_participants]
        if len(devices) < 2 or not state.task.divisible:
            return single

        single_ms = self.cost_model.predict(state, single, noise=False).total_ms
        best, best_ms = single, single_ms

        # Greedy recruitment in throughput order: add the next device only if it
        # actually helps.  This directly encodes the observation of Eq. (1) that
        # the merge and sync terms grow with the participant count while the
        # compute term shrinks, so there is an optimal count to stop at.
        order = sorted(
            devices,
            key=lambda g: state.snapshot.device(g).effective_throughput(
                state.task.kernel_class
            ),
            reverse=True,
        )
        weights = ProportionalPolicy(metric="measured", include_load=True)
        for count in range(2, len(order) + 1):
            subset = order[:count]
            shares = weights.weights(state, subset)
            candidate = DecisionParams.from_arrays(
                subset, shares, chunk_size=1, block_size=_block(mask),
                execution_mode=ExecutionMode.DATA_PARALLEL,
                comm_path=_best_comm(state, subset, mask),
                policy_version=self.version, source=self.name, prune=False,
            )
            breakdown = self.cost_model.predict(state, candidate, noise=False)
            if breakdown.oom:
                continue
            if breakdown.total_ms < best_ms:
                best, best_ms = candidate, breakdown.total_ms

        if best.n_devices > 1 and single_ms / max(1e-9, best_ms) < self.min_speedup:
            # Not enough of a win to be worth occupying extra devices.
            return single
        return best


class RandomPolicy(Policy):
    """The noise floor.

    Sampled uniformly over the *feasible* action space, so it is not a strawman
    made of invalid configurations -- it is what "no information" looks like
    under the same mask every other policy obeys.
    """

    name = "random"
    version = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        devices = mask.allowed_devices
        if not devices or not state.task.divisible:
            return BestSingleGPUPolicy().decide(state, mask)
        count = int(self.rng.integers(1, min(len(devices), mask.max_participants) + 1))
        subset = sorted(self.rng.choice(devices, size=count, replace=False).tolist())
        if count == 1:
            solo = mask.allowed_solo or devices
            return DecisionParams.single_device(
                int(self.rng.choice(solo)), block_size=_block(mask, self.rng),
                policy_version=self.version, source=self.name,
            )
        shares = self.rng.dirichlet(np.ones(count))
        chunks = mask.allowed_chunks()
        chunk = int(self.rng.choice(chunks))
        return DecisionParams.from_arrays(
            subset, shares, chunk_size=chunk, block_size=_block(mask, self.rng),
            execution_mode=(
                ExecutionMode.DATA_PARALLEL if chunk == 1 else ExecutionMode.HYBRID_CHUNKED
            ),
            comm_path=_best_comm(state, subset, mask),
            policy_version=self.version, source=self.name, prune=False,
        )


def _block(mask: FeasibilityMask, rng: np.random.Generator | None = None) -> int:
    allowed = mask.allowed_blocks()
    if rng is not None:
        return int(rng.choice(allowed))
    return 256 if 256 in allowed else int(allowed[len(allowed) // 2])
