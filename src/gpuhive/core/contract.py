"""The decision-parameter contract (Sec. 3.6.1, Figure 7).

This module is the whole architectural claim of the project in code form: the
policy emits *this object* and nothing else -- never a CUDA call, never source
text.  Everything downstream (code generation, validation, execution, the code
cache, the evaluation harness) consumes only this object.

Two properties are load-bearing and are enforced here rather than by convention:

* **Well-formedness is checked at construction.**  A ``DecisionParams`` that
  exists is internally consistent: shares sum to one over exactly the selected
  devices, the mode agrees with the device count, the comm path agrees with the
  mode.  This is *not* feasibility -- whether the configuration fits on the
  current machine is re-checked independently by
  :mod:`gpuhive.security.validator`, because a policy must never be able to
  authorise its own decision.

* **Identity is a hash.**  ``config_hash`` is computed over the canonical form of
  the decision, excluding itself and the ``fallback_used`` bookkeeping flag, so
  the same decision made by two different policies on two different machines
  produces the same hash and hits the same cache entry.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from gpuhive.core.enums import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    ExecutionMode,
    MAX_DEVICES,
)
from gpuhive.core.errors import ContractViolation
from gpuhive.core.hashing import config_hash
from gpuhive.core.version import CONTRACT_VERSION

#: Shares below this are treated as "device not really participating" and are
#: folded away, because a device given 0.1% of the work still pays a full
#: kernel-launch and transfer setup cost for nothing.
MIN_SHARE = 1e-3

#: Below this, a share sum is treated as exactly one and silently renormalised.
SHARE_TOLERANCE = 1e-6

#: Above this, a share sum is treated as a malformed decision and rejected.
#:
#: The band between the two is float error from a Dirichlet sample, which must be
#: absorbed -- rejecting it would make the policy unusable for reasons unrelated
#: to its quality.  A sum off by more than a percent is not float error; it is a
#: policy or a caller that has miscomputed, and silently renormalising it would
#: turn a bug into a subtly wrong split.
SHARE_REJECT_TOLERANCE = 0.01


def _device_key(index: int) -> str:
    """Wire representation of a device in ``work_distribution`` (Figure 7)."""
    return f"GPU{int(index)}"


def _parse_device_key(key: str) -> int:
    text = str(key)
    if text.upper().startswith("GPU"):
        text = text[3:]
    try:
        return int(text)
    except ValueError as exc:
        raise ContractViolation(f"malformed device key {key!r}") from exc


@dataclass
class DecisionParams:
    """A complete, serialisable scheduling decision.

    Field-for-field the object of Figure 7, plus ``block_size`` (named in
    Sec. 3.1 as part of the emitted configuration) and provenance fields used by
    the evaluation harness.

    Parameters
    ----------
    selected_gpus:
        Participating device indices, ascending.  Length 1 means the agent
        declined to parallelise, which is a first-class outcome (gap G4).
    work_distribution:
        ``{"GPU0": 0.4, "GPU2": 0.6}`` -- fraction of the divisible domain each
        selected device receives.  Keys must be exactly the selected devices and
        the values must sum to one.
    chunk_size:
        Number of sub-chunks each device's share is issued as.  Drawn from
        :data:`gpuhive.core.enums.CHUNK_CHOICES`.  ``1`` means one launch per
        device; larger values overlap transfer with compute at the cost of more
        launches.
    block_size:
        CUDA thread-block size for the generated launch configuration.
    execution_mode / comm_path:
        Members of the closed vocabularies.  Consistency between them, and with
        the device count, is enforced.
    policy_version:
        Which policy artefact produced this.  Recorded so results can be
        attributed and so a stale policy is detectable.
    fallback_used:
        True when this object was substituted by the deterministic fallback after
        the emitted decision failed validation.  Excluded from the hash.
    source:
        Which policy family emitted it -- ``"rl"``, ``"equal"``, ``"proportional"``,
        ``"vendor"``, ``"regression"``, ``"dynamic"``, ``"exhaustive"``,
        ``"single"``, ``"fallback"``, ``"manual"``.  Lets the harness attribute
        every measurement to a policy without a side channel.
    decision_latency_ms:
        Wall time the decision plane took.  One of the reported metrics
        (target: < 1 ms, Sec. 3.8).
    notes:
        Free-form diagnostics; never affects the hash-relevant fields.
    """

    selected_gpus: list[int]
    work_distribution: dict[str, float]
    chunk_size: int = 1
    block_size: int = 256
    execution_mode: ExecutionMode | str = ExecutionMode.DATA_PARALLEL
    comm_path: CommPath | str = CommPath.NONE
    policy_version: str = "v0"
    fallback_used: bool = False
    config_hash: str = ""
    contract_version: str = CONTRACT_VERSION
    source: str = "unknown"
    decision_latency_ms: float = 0.0
    notes: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ validation
    def __post_init__(self) -> None:
        self.selected_gpus = sorted({int(g) for g in self.selected_gpus})
        if not self.selected_gpus:
            raise ContractViolation("selected_gpus must not be empty")
        if len(self.selected_gpus) > MAX_DEVICES:
            raise ContractViolation(
                f"{len(self.selected_gpus)} devices exceeds MAX_DEVICES={MAX_DEVICES}"
            )
        if any(g < 0 for g in self.selected_gpus):
            raise ContractViolation(f"negative device index in {self.selected_gpus}")

        self.work_distribution = {
            _device_key(_parse_device_key(k)): float(v)
            for k, v in dict(self.work_distribution).items()
        }
        expected = {_device_key(g) for g in self.selected_gpus}
        got = set(self.work_distribution)
        if got != expected:
            raise ContractViolation(
                f"work_distribution keys {sorted(got)} do not match "
                f"selected_gpus {sorted(expected)}"
            )
        if any(v < 0.0 for v in self.work_distribution.values()):
            raise ContractViolation(
                f"negative work share in {self.work_distribution}"
            )
        total = sum(self.work_distribution.values())
        if total <= 0.0:
            raise ContractViolation("work shares sum to zero")
        if abs(total - 1.0) > SHARE_REJECT_TOLERANCE:
            raise ContractViolation(
                f"work shares sum to {total:.6f}, outside the "
                f"{SHARE_REJECT_TOLERANCE:.0%} tolerance for float error"
            )
        # Always renormalise, so a constructed object's shares sum to one
        # exactly and downstream code never has to re-check.
        self.work_distribution = {
            k: v / total for k, v in self.work_distribution.items()
        }

        self.chunk_size = int(self.chunk_size)
        if self.chunk_size not in CHUNK_CHOICES:
            raise ContractViolation(
                f"chunk_size={self.chunk_size} not in {CHUNK_CHOICES}"
            )
        self.block_size = int(self.block_size)
        if self.block_size not in BLOCK_CHOICES:
            raise ContractViolation(
                f"block_size={self.block_size} not in {BLOCK_CHOICES}"
            )

        self.execution_mode = ExecutionMode.coerce(self.execution_mode)
        self.comm_path = CommPath.coerce(self.comm_path)

        n = len(self.selected_gpus)
        if n == 1:
            if self.execution_mode is not ExecutionMode.SINGLE_DEVICE:
                raise ContractViolation(
                    f"one device selected but execution_mode={self.execution_mode.value}"
                )
            if self.comm_path is not CommPath.NONE:
                raise ContractViolation(
                    f"one device selected but comm_path={self.comm_path.value}"
                )
        else:
            if self.execution_mode is ExecutionMode.SINGLE_DEVICE:
                raise ContractViolation(
                    f"execution_mode=single_device but {n} devices selected"
                )
            if self.comm_path is CommPath.NONE:
                raise ContractViolation(
                    f"{n} devices selected but comm_path=none"
                )
        if self.execution_mode is ExecutionMode.DATA_PARALLEL and self.chunk_size != 1:
            raise ContractViolation(
                "data_parallel issues one launch per device; use hybrid_chunked "
                f"for chunk_size={self.chunk_size}"
            )
        if self.execution_mode is ExecutionMode.HYBRID_CHUNKED and self.chunk_size < 2:
            raise ContractViolation("hybrid_chunked requires chunk_size >= 2")

        self.notes = dict(self.notes)
        self.contract_version = str(self.contract_version)
        if self.contract_version != CONTRACT_VERSION:
            raise ContractViolation(
                f"contract version {self.contract_version} != {CONTRACT_VERSION}"
            )
        self.config_hash = config_hash(self._hashable())

    def _hashable(self) -> dict:
        return {
            "selected_gpus": list(self.selected_gpus),
            "work_distribution": dict(self.work_distribution),
            "chunk_size": self.chunk_size,
            "block_size": self.block_size,
            "execution_mode": self.execution_mode.value,
            "comm_path": self.comm_path.value,
            "contract_version": self.contract_version,
        }

    # -------------------------------------------------------------- accessors
    @property
    def n_devices(self) -> int:
        return len(self.selected_gpus)

    @property
    def is_single_device(self) -> bool:
        return self.n_devices == 1

    @property
    def shares(self) -> np.ndarray:
        """Share vector aligned with :attr:`selected_gpus`."""
        return np.array(
            [self.work_distribution[_device_key(g)] for g in self.selected_gpus],
            dtype=float,
        )

    def share_of(self, device_index: int) -> float:
        return self.work_distribution.get(_device_key(device_index), 0.0)

    @property
    def share_bucket(self) -> tuple[int, ...]:
        """Which participants have a non-trivial share -- for the cache key.

        Deliberately a participation indicator rather than a quantisation of the
        ratio.  Quantising to, say, 5% looks harmless and is not: a Dirichlet
        sample essentially never repeats its bucket, so every task would miss
        the cache, the LLM would be invoked per task, and the whole
        cache-first design of Sec. 3.1 would silently stop working -- while
        looking, from the outside, merely slow.

        What actually changes the *shape* of the generated code is which devices
        appear in the launch sequence at all.  The shares themselves are runtime
        arguments to the generated orchestration, so one artefact serves every
        ratio over the same participants.
        """
        return tuple(1 if s >= MIN_SHARE else 0 for s in self.shares)

    @property
    def imbalance(self) -> float:
        """Max minus min share; 0 for equal splits, 0 for single device."""
        s = self.shares
        return float(s.max() - s.min()) if s.size > 1 else 0.0

    def partition(self, extent: int) -> list[tuple[int, int]]:
        """Turn shares into concrete ``[begin, end)`` index ranges (workflow step 8).

        Ranges are contiguous, cover ``[0, extent)`` exactly, and every
        participant receives at least one unit -- a device given a share that
        rounds to zero units is still allocated one rather than launched on an
        empty range, which some kernels do not tolerate.  When ``extent`` is
        smaller than the number of participants the trailing devices get empty
        ranges and the execution layer skips them.
        """
        extent = int(extent)
        if extent <= 0:
            raise ContractViolation(f"extent must be positive, got {extent}")
        shares = self.shares
        if not np.all(np.isfinite(shares)):
            raise ContractViolation(
                f"cannot partition with non-finite shares {shares.tolist()}"
            )
        counts = np.floor(shares * extent).astype(int)
        if extent >= len(shares):
            counts = np.maximum(counts, 1)
        # Distribute the rounding remainder to the largest fractional parts.
        deficit = extent - int(counts.sum())
        if deficit > 0:
            order = np.argsort(-(shares * extent - np.floor(shares * extent)))
            for i in range(deficit):
                counts[order[i % len(order)]] += 1
        elif deficit < 0:
            order = np.argsort(shares)
            i = 0
            while deficit < 0:
                pos = order[i % len(order)]
                if counts[pos] > (1 if extent >= len(shares) else 0):
                    counts[pos] -= 1
                    deficit += 1
                i += 1
                if i > 10 * len(shares) + extent:
                    raise ContractViolation("could not fit shares into extent")
        ranges: list[tuple[int, int]] = []
        cursor = 0
        for c in counts:
            ranges.append((cursor, cursor + int(c)))
            cursor += int(c)
        if cursor != extent:  # pragma: no cover - guarded by the loops above
            raise ContractViolation(f"partition covers {cursor} of {extent} units")
        return ranges

    def realised_shares(self, extent: int) -> np.ndarray:
        """Shares after integer partitioning -- what the hardware actually ran.

        Differs from :attr:`shares` for small extents, and the difference is a
        real source of load imbalance that the cost model must not ignore.
        """
        ranges = self.partition(extent)
        return np.array([(hi - lo) / extent for lo, hi in ranges], dtype=float)

    # ---------------------------------------------------------- construction
    @classmethod
    def from_arrays(
        cls,
        selected: Sequence[int],
        shares: Sequence[float],
        *,
        chunk_size: int = 1,
        block_size: int = 256,
        execution_mode: ExecutionMode | str | None = None,
        comm_path: CommPath | str | None = None,
        policy_version: str = "v0",
        source: str = "unknown",
        prune: bool = True,
        **kwargs: Any,
    ) -> "DecisionParams":
        """Build from a device list and a raw share vector.

        This is the constructor the policies use.  With ``prune=True`` devices
        whose share falls below :data:`MIN_SHARE` are dropped and the remainder
        renormalised, and the mode/comm path are downgraded consistently if that
        leaves a single participant -- so a policy that *effectively* chose one
        device produces a legal single-device contract instead of an error.
        """
        selected = [int(g) for g in selected]
        shares = np.asarray(shares, dtype=float).reshape(-1)
        if len(selected) != len(shares):
            raise ContractViolation(
                f"{len(selected)} devices but {len(shares)} shares"
            )
        shares = np.clip(shares, 0.0, None)
        if shares.sum() <= 0:
            shares = np.ones_like(shares)
        shares = shares / shares.sum()

        if prune and len(selected) > 1:
            keep = shares >= MIN_SHARE
            if not keep.any():
                keep[int(np.argmax(shares))] = True
            selected = [g for g, k in zip(selected, keep) if k]
            shares = shares[keep]
            shares = shares / shares.sum()

        if len(selected) == 1:
            execution_mode = ExecutionMode.SINGLE_DEVICE
            comm_path = CommPath.NONE
            chunk_size = 1
        else:
            if execution_mode is None:
                execution_mode = (
                    ExecutionMode.HYBRID_CHUNKED if chunk_size > 1
                    else ExecutionMode.DATA_PARALLEL
                )
            execution_mode = ExecutionMode.coerce(execution_mode)
            if execution_mode is ExecutionMode.SINGLE_DEVICE:
                execution_mode = ExecutionMode.DATA_PARALLEL
            if execution_mode is ExecutionMode.DATA_PARALLEL:
                chunk_size = 1
            elif chunk_size < 2:
                chunk_size = 2
            if comm_path is None or CommPath.coerce(comm_path) is CommPath.NONE:
                comm_path = CommPath.HOST_STAGED

        return cls(
            selected_gpus=selected,
            work_distribution={
                _device_key(g): float(s) for g, s in zip(selected, shares)
            },
            chunk_size=int(chunk_size),
            block_size=int(block_size),
            execution_mode=execution_mode,
            comm_path=comm_path,
            policy_version=policy_version,
            source=source,
            **kwargs,
        )

    @classmethod
    def single_device(
        cls,
        device_index: int,
        *,
        block_size: int = 256,
        policy_version: str = "v0",
        source: str = "single",
        **kwargs: Any,
    ) -> "DecisionParams":
        """The "decline to parallelise" decision."""
        return cls(
            selected_gpus=[int(device_index)],
            work_distribution={_device_key(device_index): 1.0},
            chunk_size=1,
            block_size=block_size,
            execution_mode=ExecutionMode.SINGLE_DEVICE,
            comm_path=CommPath.NONE,
            policy_version=policy_version,
            source=source,
            **kwargs,
        )

    def with_fallback(self, reason: str) -> "DecisionParams":
        """Mark this object as a fallback substitution, recording why."""
        notes = dict(self.notes)
        notes["fallback_reason"] = reason
        return replace(self, fallback_used=True, notes=notes, source="fallback")

    def rebind(self, mapping: Mapping[int, int]) -> "DecisionParams":
        """Renumber devices, e.g. when replaying a decision on another machine."""
        selected = [mapping[g] for g in self.selected_gpus]
        return DecisionParams.from_arrays(
            selected,
            self.shares,
            chunk_size=self.chunk_size,
            block_size=self.block_size,
            execution_mode=self.execution_mode,
            comm_path=self.comm_path,
            policy_version=self.policy_version,
            source=self.source,
            prune=False,
        )

    # --------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        return {
            "selected_gpus": list(self.selected_gpus),
            "work_distribution": dict(self.work_distribution),
            "chunk_size": self.chunk_size,
            "block_size": self.block_size,
            "execution_mode": self.execution_mode.value,
            "comm_path": self.comm_path.value,
            "policy_version": self.policy_version,
            "fallback_used": self.fallback_used,
            "config_hash": self.config_hash,
            "contract_version": self.contract_version,
            "source": self.source,
            "decision_latency_ms": self.decision_latency_ms,
            "notes": dict(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DecisionParams":
        payload = dict(payload)
        payload.pop("config_hash", None)
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})

    def verify_hash(self) -> bool:
        """Recompute the hash and compare -- the check of Sec. 3.6.1."""
        return self.config_hash == config_hash(self._hashable())

    def __str__(self) -> str:
        parts = ", ".join(
            f"GPU{g}:{self.work_distribution[_device_key(g)]:.0%}"
            for g in self.selected_gpus
        )
        return (
            f"<{self.execution_mode.value} [{parts}] k={self.chunk_size} "
            f"b={self.block_size} via {self.comm_path.value} "
            f"({self.source}{'/fallback' if self.fallback_used else ''})>"
        )


@dataclass
class FeasibilityMask:
    """Which actions are physically executable *before* the policy samples.

    Masking is applied inside the policy (Sec. 3.5.3: "invalid configurations
    ... are masked before the action is executed").  It is a security control as
    well as a learning aid: an out-of-bounds action is not merely penalised, it
    is unreachable, so a compromised or simply mistaken policy cannot express
    it.  The independent validator still re-checks afterwards -- masking is the
    first of two gates, not a replacement for the second.

    Attributes
    ----------
    device_ids:
        The devices this mask is about, in observation order.
    device_allowed:
        Per-device: exists, is available, and can hold at least a minimal share.
    solo_allowed:
        Per-device: could run the *whole* task alone (memory permitting).
    chunk_allowed / block_allowed / mode_allowed / comm_allowed:
        Per-choice masks over the closed vocabularies.
    max_participants:
        Cap on how many devices may participate, from the divisible extent (you
        cannot split 3 rows across 4 devices usefully) and from memory.
    """

    device_ids: tuple[int, ...]
    device_allowed: np.ndarray
    solo_allowed: np.ndarray
    chunk_allowed: np.ndarray
    block_allowed: np.ndarray
    mode_allowed: np.ndarray
    comm_allowed: np.ndarray
    max_participants: int
    reasons: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.device_ids = tuple(int(d) for d in self.device_ids)
        n = len(self.device_ids)
        self.device_allowed = np.asarray(self.device_allowed, dtype=bool).reshape(n)
        self.solo_allowed = np.asarray(self.solo_allowed, dtype=bool).reshape(n)
        self.chunk_allowed = np.asarray(self.chunk_allowed, dtype=bool).reshape(
            len(CHUNK_CHOICES)
        )
        self.block_allowed = np.asarray(self.block_allowed, dtype=bool).reshape(
            len(BLOCK_CHOICES)
        )
        self.mode_allowed = np.asarray(self.mode_allowed, dtype=bool).reshape(
            len(ExecutionMode)
        )
        self.comm_allowed = np.asarray(self.comm_allowed, dtype=bool).reshape(
            len(CommPath)
        )
        self.max_participants = int(self.max_participants)
        if not self.device_allowed.any() and not self.solo_allowed.any():
            raise ContractViolation(
                "feasibility mask leaves no executable action: " + str(self.reasons)
            )

    @property
    def allowed_devices(self) -> list[int]:
        return [d for d, ok in zip(self.device_ids, self.device_allowed) if ok]

    @property
    def allowed_solo(self) -> list[int]:
        return [d for d, ok in zip(self.device_ids, self.solo_allowed) if ok]

    def allowed_modes(self) -> list[ExecutionMode]:
        return [m for m, ok in zip(ExecutionMode, self.mode_allowed) if ok]

    def allowed_comms(self) -> list[CommPath]:
        return [c for c, ok in zip(CommPath, self.comm_allowed) if ok]

    def allowed_chunks(self) -> list[int]:
        return [c for c, ok in zip(CHUNK_CHOICES, self.chunk_allowed) if ok]

    def allowed_blocks(self) -> list[int]:
        return [b for b, ok in zip(BLOCK_CHOICES, self.block_allowed) if ok]

    def permits(self, params: DecisionParams) -> tuple[bool, str]:
        """Whether *params* is expressible under this mask, and why not if not."""
        for g in params.selected_gpus:
            if g not in self.device_ids:
                return False, f"GPU{g} not present"
            pos = self.device_ids.index(g)
            if params.is_single_device:
                if not self.solo_allowed[pos]:
                    return False, f"GPU{g} cannot hold the whole task"
            elif not self.device_allowed[pos]:
                return False, f"GPU{g} not usable"
        if params.n_devices > self.max_participants:
            return False, (
                f"{params.n_devices} participants exceeds max {self.max_participants}"
            )
        if params.chunk_size not in self.allowed_chunks():
            return False, f"chunk_size {params.chunk_size} masked"
        if params.block_size not in self.allowed_blocks():
            return False, f"block_size {params.block_size} masked"
        if params.execution_mode not in self.allowed_modes():
            return False, f"execution_mode {params.execution_mode.value} masked"
        if params.comm_path not in self.allowed_comms():
            return False, f"comm_path {params.comm_path.value} masked"
        return True, ""

    def to_dict(self) -> dict:
        return {
            "device_ids": list(self.device_ids),
            "device_allowed": self.device_allowed.tolist(),
            "solo_allowed": self.solo_allowed.tolist(),
            "chunk_allowed": self.chunk_allowed.tolist(),
            "block_allowed": self.block_allowed.tolist(),
            "mode_allowed": self.mode_allowed.tolist(),
            "comm_allowed": self.comm_allowed.tolist(),
            "max_participants": self.max_participants,
            "reasons": dict(self.reasons),
        }
