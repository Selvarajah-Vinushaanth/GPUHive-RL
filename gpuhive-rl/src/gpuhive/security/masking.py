"""Feasibility masking (Sec. 3.5.3, final paragraph).

    "Invalid configurations, such as those exceeding GPU memory or using
    unsupported communication paths, are masked before the action is executed.
    ... This masking also functions as a security control: it prevents the agent
    from producing an executable configuration that exceeds device, memory, or
    communication resource bounds, independent of whether the policy itself was
    compromised or simply mistaken."

The mask is computed from the *same* live snapshot the policy observes, and the
validator re-derives its own view from a *fresh* snapshot afterwards.  The
redundancy is deliberate: masking is a learning aid and a first line of defence,
validation is the authority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from gpuhive.core import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    ExecutionMode,
    FeasibilityMask,
    SystemState,
    get_logger,
)

log = get_logger("gpuhive.security.masking")

#: Smallest share the runtime will consider assigning to a participant.  Used to
#: decide whether a device could hold *any* useful piece of the task.
_MIN_USEFUL_SHARE = 0.05


@dataclass
class MaskBuilder:
    """Derives a :class:`FeasibilityMask` from a system state.

    Parameters
    ----------
    memory_reserve:
        Fraction of free memory held back for fragmentation and framework
        allocations.  Matching the cost model's ``oom_reserve`` keeps the mask
        and the model consistent; a mask looser than the model produces
        configurations the model then rejects, which shows up as wasted
        exploration.
    max_participants:
        Hard cap on participants regardless of what the machine offers.
    allow_host_staged:
        Host staging always works, so it is the mask's guarantee that at least
        one multi-device comm path survives.  Disabling it is only for testing
        that the mask correctly collapses to single-device.
    """

    memory_reserve: float = 0.10
    max_participants: int | None = None
    allow_host_staged: bool = True
    #: Minimum number of divisible units per participant.  Splitting 4 rows
    #: across 4 devices is legal but pointless; this stops the agent wasting
    #: exploration on it.
    min_units_per_device: int = 8

    def build(self, state: SystemState) -> FeasibilityMask:
        devices = state.snapshot.devices
        task = state.task
        ids = tuple(d.index for d in devices)
        n = len(devices)
        reasons: dict[str, str] = {}

        device_allowed = np.zeros(n, dtype=bool)
        solo_allowed = np.zeros(n, dtype=bool)

        divisible_bytes = max(0, task.data_bytes - task.replicated_bytes)
        for i, dev in enumerate(devices):
            if not dev.available:
                reasons[f"GPU{dev.index}"] = "device reported unavailable"
                continue
            budget = dev.free_mem_bytes * (1.0 - self.memory_reserve)
            # Could it hold the whole task alone?
            if task.memory_bytes <= budget:
                solo_allowed[i] = True
            # Could it hold a minimally useful share?
            share_footprint = (
                _MIN_USEFUL_SHARE * divisible_bytes
                + task.replicated_bytes
                + (task.output_bytes if task.merge.is_reduction
                   else _MIN_USEFUL_SHARE * task.output_bytes)
            )
            if share_footprint <= budget:
                device_allowed[i] = True
            elif not solo_allowed[i]:
                reasons[f"GPU{dev.index}"] = (
                    f"cannot hold a {_MIN_USEFUL_SHARE:.0%} share "
                    f"({share_footprint/1e9:.2f} GB) in {budget/1e9:.2f} GB"
                )

        if not device_allowed.any() and not solo_allowed.any():
            # Nothing fits anywhere.  Rather than raise here -- which would make
            # the mask itself a failure mode -- allow the largest device solo and
            # let the validator produce the honest error with a real footprint.
            largest = int(np.argmax([d.free_mem_bytes for d in devices]))
            solo_allowed[largest] = True
            reasons["fallback"] = (
                "no device can hold the task; largest device offered so the "
                "validator can report a precise out-of-memory failure"
            )

        # ---- participant cap --------------------------------------------
        usable = int(device_allowed.sum())
        cap = usable
        if task.divisible and task.split_extent > 0:
            cap = min(cap, max(1, task.split_extent // max(1, self.min_units_per_device)))
        if not task.divisible:
            cap = 1
            reasons["divisibility"] = "task declared indivisible; single device only"
        if self.max_participants is not None:
            cap = min(cap, int(self.max_participants))
        cap = max(1, cap)

        # ---- execution modes --------------------------------------------
        mode_allowed = np.zeros(len(ExecutionMode), dtype=bool)
        modes = list(ExecutionMode)
        mode_allowed[modes.index(ExecutionMode.SINGLE_DEVICE)] = bool(solo_allowed.any())
        multi_possible = cap >= 2 and usable >= 2
        mode_allowed[modes.index(ExecutionMode.DATA_PARALLEL)] = multi_possible
        mode_allowed[modes.index(ExecutionMode.HYBRID_CHUNKED)] = multi_possible
        if not mode_allowed.any():
            mode_allowed[modes.index(ExecutionMode.SINGLE_DEVICE)] = True
            solo_allowed[int(np.argmax([d.free_mem_bytes for d in devices]))] = True

        # ---- communication paths ----------------------------------------
        comm_allowed = np.zeros(len(CommPath), dtype=bool)
        paths = list(CommPath)
        comm_allowed[paths.index(CommPath.NONE)] = bool(
            mode_allowed[modes.index(ExecutionMode.SINGLE_DEVICE)]
        )
        if multi_possible:
            candidates = [ids[i] for i in range(n) if device_allowed[i]]
            available: set[CommPath] = set()
            # A path is offered if *some* admissible pair supports it, because
            # the subset is not chosen yet.  The validator re-checks the path
            # against the subset the policy actually picked.
            for a_pos in range(len(candidates)):
                for b_pos in range(a_pos + 1, len(candidates)):
                    pair = [candidates[a_pos], candidates[b_pos]]
                    same_node = state.snapshot.same_node(pair)
                    for path in state.interconnect.supported_paths(pair, same_node):
                        available.add(path)
            if not self.allow_host_staged:
                available.discard(CommPath.HOST_STAGED)
            for path in available:
                comm_allowed[paths.index(path)] = True
            if not any(comm_allowed[paths.index(p)] for p in paths if p is not CommPath.NONE):
                reasons["comm"] = "no multi-device communication path available"
                for idx, mode in enumerate(modes):
                    if mode is not ExecutionMode.SINGLE_DEVICE:
                        mode_allowed[idx] = False

        # ---- chunk and block --------------------------------------------
        chunk_allowed = np.ones(len(CHUNK_CHOICES), dtype=bool)
        if task.divisible and task.split_extent > 0:
            # A chunk count that would make sub-chunks smaller than one unit is
            # not expressible.
            per_device_units = task.split_extent / max(1, cap)
            for i, chunk in enumerate(CHUNK_CHOICES):
                if chunk > 1 and per_device_units / chunk < 1.0:
                    chunk_allowed[i] = False
        if not chunk_allowed.any():
            chunk_allowed[0] = True

        block_allowed = np.ones(len(BLOCK_CHOICES), dtype=bool)
        # A block larger than the whole problem row count wastes threads.
        if task.split_extent > 0:
            for i, block in enumerate(BLOCK_CHOICES):
                if block > max(1, task.split_extent):
                    block_allowed[i] = False
        if not block_allowed.any():
            block_allowed[0] = True

        return FeasibilityMask(
            device_ids=ids,
            device_allowed=device_allowed,
            solo_allowed=solo_allowed,
            chunk_allowed=chunk_allowed,
            block_allowed=block_allowed,
            mode_allowed=mode_allowed,
            comm_allowed=comm_allowed,
            max_participants=cap,
            reasons=reasons,
        )


def build_mask(state: SystemState, **kwargs) -> FeasibilityMask:
    """Convenience wrapper around :class:`MaskBuilder`."""
    return MaskBuilder(**kwargs).build(state)
