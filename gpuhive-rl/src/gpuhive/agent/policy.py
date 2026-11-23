"""The decision-plane interface every policy implements.

    "The policy is a pure function from state to configuration, so it can be
    trained, validated, versioned and replaced without touching how code is
    produced or executed." (Sec. 3.1)

That sentence is this module's whole contract: a :class:`Policy` maps
``(SystemState, FeasibilityMask) -> DecisionParams``.  The learned policy, all
seven baselines of Sec. 3.9.3 and the heuristic fallback all implement it, which
is what lets the evaluation harness drive every one of them through the identical
code-generation and execution path -- so a measured difference is attributable to
the decision and nothing else.
"""

from __future__ import annotations

import abc
import time
from pathlib import Path
from typing import Any

import numpy as np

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

log = get_logger("gpuhive.agent.policy")


class Policy(abc.ABC):
    """A pure function from observed state to a configuration."""

    name: str = "abstract"
    version: str = "v0"

    @abc.abstractmethod
    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        """Emit a configuration.  Must not perform I/O or touch a device."""

    def __call__(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        started = time.perf_counter()
        params = self.decide(state, mask)
        params.decision_latency_ms = (time.perf_counter() - started) * 1000.0
        return params

    def reset(self) -> None:
        """Clear any per-episode state.  Stateless policies need not override."""

    def describe(self) -> str:
        return f"{self.name} ({self.version})"


class RLPolicy(Policy):
    """The trained policy at inference (Sec. 3.4.2).

    Deterministic by default: "No learning, exploration or profiling happens on
    this path, which matters because an exploring policy in production would
    occasionally choose a deliberately bad configuration."
    """

    name = "rl"

    def __init__(
        self,
        network=None,
        artefact: str | Path | None = None,
        *,
        deterministic: bool = True,
        seed: int = 0,
        version: str | None = None,
        fallback: Policy | None = None,
    ):
        if network is None and artefact is None:
            raise ValueError("RLPolicy needs either a network or an artefact path")
        self.meta: dict = {}
        if network is None:
            from gpuhive.agent.artefact import load_policy

            network, self.meta = load_policy(artefact)
        self.network = network
        self.deterministic = bool(deterministic)
        self.rng = np.random.default_rng(seed)
        self.version = version or self.meta.get("training", {}).get("version") or (
            f"ppo-{self.meta.get('training', {}).get('timesteps', 0)}"
        )
        # A policy that raises must not take the application down with it, so a
        # heuristic stands behind it. This is the graceful degradation of
        # Sec. 3.1: "A failure of either the learning component or the code
        # generation component degrades gracefully to a heuristic policy."
        self.fallback = fallback
        self.decision_times: list[float] = []

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        try:
            return self._decide(state, mask)
        except Exception as exc:
            log.error("learned policy failed (%s); using the heuristic fallback", exc)
            if self.fallback is None:
                from gpuhive.baselines import ProportionalPolicy

                self.fallback = ProportionalPolicy()
            params = self.fallback.decide(state, mask)
            return params.with_fallback(f"policy error: {exc}")

    def _decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        import time as _time

        t0 = _time.perf_counter()
        obs = state.observe()[None, :]
        masks = {
            "device_mask": mask.device_allowed[None, :],
            "solo_mask": mask.solo_allowed[None, :],
            "chunk_mask": mask.chunk_allowed[None, :],
            "block_mask": mask.block_allowed[None, :],
            "mode_mask": mask.mode_allowed[None, :],
            "comm_mask": mask.comm_allowed[None, :],
        }
        action = self.network.act(
            obs, masks, self.rng, deterministic=self.deterministic
        )
        decision = decode(action.at(0), state, mask, source="rl", version=self.version)
        elapsed_ms = (_time.perf_counter() - t0) * 1000.0
        self.decision_times.append(elapsed_ms)
        if len(self.decision_times) > 1000:
            del self.decision_times[: len(self.decision_times) - 1000]
        return decision

    @property
    def mean_decision_ms(self) -> float:
        return float(np.mean(self.decision_times)) if self.decision_times else 0.0


def decode(
    action: dict,
    state: SystemState,
    mask: FeasibilityMask,
    *,
    source: str = "rl",
    version: str = "v0",
) -> DecisionParams:
    """Turn a raw network action into a well-formed decision under the mask.

    Shared with :meth:`gpuhive.env.SchedulingEnv.decode_action` in intent and
    kept consistent with it: the environment decodes during training and this
    decodes at inference, and a divergence between the two would mean the policy
    is evaluated on a different action space than it was trained on.
    """
    ids = list(mask.device_ids)
    participation = np.asarray(action["participation"], dtype=float).reshape(-1)[: len(ids)]
    alpha = np.asarray(action["alpha"], dtype=float).reshape(-1)[: len(ids)]
    alpha = np.clip(np.nan_to_num(alpha, nan=1.0), 1e-9, None)

    allowed = np.asarray(mask.device_allowed, dtype=bool)
    chosen = (participation > 0.5) & allowed
    if not chosen.any():
        solo = np.asarray(mask.solo_allowed, dtype=bool)
        pool = solo if solo.any() else allowed
        chosen = np.zeros_like(allowed)
        chosen[int(np.argmax(np.where(pool, alpha, -np.inf)))] = True

    selected = [ids[i] for i in range(len(ids)) if chosen[i]]
    if len(selected) > mask.max_participants:
        order = np.argsort(-np.where(chosen, alpha, -np.inf))
        keep = {int(i) for i in order[: mask.max_participants]}
        selected = [ids[i] for i in range(len(ids)) if chosen[i] and i in keep]

    block = _nearest(BLOCK_CHOICES, int(action.get("block", 2)), mask.block_allowed)
    if len(selected) == 1:
        target = selected[0]
        if target not in mask.allowed_solo and mask.allowed_solo:
            target = mask.allowed_solo[0]
        return DecisionParams.single_device(
            target, block_size=block, policy_version=version, source=source
        )

    shares = np.array([alpha[ids.index(g)] for g in selected], dtype=float)
    if shares.sum() <= 0:
        shares = np.ones_like(shares)
    shares = shares / shares.sum()

    chunk = _nearest(CHUNK_CHOICES, int(action.get("chunk", 0)), mask.chunk_allowed)
    mode = _nearest_enum(
        ExecutionMode, int(action.get("mode", 1)), mask.mode_allowed,
        exclude=ExecutionMode.SINGLE_DEVICE,
    )
    if mode is ExecutionMode.DATA_PARALLEL:
        chunk = 1
    elif chunk < 2:
        chunk = 2

    same_node = state.snapshot.same_node(selected)
    supported = [
        p for p in state.interconnect.supported_paths(selected, same_node)
        if p is not CommPath.NONE
    ] or [CommPath.HOST_STAGED]
    members = list(CommPath)
    wanted = members[min(len(members) - 1, max(0, int(action.get("comm", 4))))]
    comm = wanted if wanted in supported else min(
        supported, key=lambda p: abs(members.index(p) - members.index(wanted))
    )

    return DecisionParams.from_arrays(
        selected, shares, chunk_size=chunk, block_size=block,
        execution_mode=mode, comm_path=comm,
        policy_version=version, source=source,
    )


def _nearest(choices, index: int, allowed) -> int:
    allowed = np.asarray(allowed, dtype=bool)
    index = max(0, min(len(choices) - 1, index))
    for candidate in np.argsort(np.abs(np.arange(len(choices)) - index)):
        if allowed[candidate]:
            return int(choices[candidate])
    return int(choices[0])


def _nearest_enum(enum_cls, index: int, allowed, exclude=None):
    members = list(enum_cls)
    allowed = np.asarray(allowed, dtype=bool).copy()
    if exclude is not None:
        allowed[members.index(exclude)] = False
    index = max(0, min(len(members) - 1, index))
    for candidate in np.argsort(np.abs(np.arange(len(members)) - index)):
        if allowed[candidate]:
            return members[candidate]
    return members[index]
