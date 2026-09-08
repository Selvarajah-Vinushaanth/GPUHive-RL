"""Gate 1: the Security & Feasibility Validator (Fig. 4; workflow step 6).

    "The validator rechecks the configuration against the device state and
    against a fixed set of resource bounds such as participating GPU IDs, memory
    requested per device, workload ratios, and communication path independently
    of the policy that emitted it; on failure it substitutes the deterministic
    fallback and records that fact."

Three properties are what make this a gate rather than an assertion:

1. **It re-reads the machine.**  The snapshot the policy observed may be tens of
   milliseconds old and another process may have taken memory since.  The
   validator forces a fresh read.
2. **It does not consult the policy.**  It receives a serialisable object and a
   machine, nothing else.  Whether that object came from a trained network, a
   heuristic baseline, a replayed log or an attacker is invisible to it and
   irrelevant.
3. **It always yields something executable.**  A rejection is not an exception
   thrown at the application; it is a substitution by a deterministic fallback,
   with the reason recorded.  Sec. 3.4.2 requires that "a task always executes
   correctly even if the policy is missing or stale".
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from gpuhive.core import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    DecisionParams,
    ExecutionMode,
    SystemSnapshot,
    SystemState,
    TaskDescriptor,
    get_logger,
)
from gpuhive.core.errors import InfeasibleConfiguration

log = get_logger("gpuhive.security.validator")


@dataclass
class ResourceBounds:
    """The fixed resource envelope, independent of any policy.

    These are the "per-task GPU, memory, and time bounds" the risk register
    commits the validator to enforcing "regardless of policy output".  They are
    deliberately absolute limits rather than anything derived from the decision
    being checked -- a bound computed from the thing it is bounding is not a
    bound.
    """

    #: Never involve more devices than this in one task.
    max_devices: int = 8
    #: Never request more than this fraction of a device's *free* memory.
    max_memory_fraction: float = 0.90
    #: Never request more than this many bytes on one device, absolute.
    max_bytes_per_device: int = 512 * (1 << 30)
    #: Reject a task whose predicted time exceeds this (runaway configuration).
    max_predicted_ms: float = 15 * 60 * 1000.0
    #: Smallest share a participant may be given.
    min_share: float = 1e-3
    #: Largest share a participant may be given (1.0 = no constraint).
    max_share: float = 1.0
    #: Reject if the snapshot backing the decision is older than this.
    max_snapshot_age_ms: float = 2000.0
    #: Refuse to use a device hotter than this, if temperature is reported.
    max_temperature_c: float = 92.0


@dataclass
class ValidationResult:
    """Outcome of Gate 1.

    ``params`` is always executable: either the input unchanged, or the
    deterministic fallback.  ``accepted`` says which.
    """

    accepted: bool
    params: DecisionParams
    violations: list[str] = field(default_factory=list)
    #: Stable identifiers of the checks that fired, so a caller (and the
    #: injection suite) can tell *which* check rejected a decision rather than
    #: pattern-matching on prose.  Without this an audit cannot distinguish a
    #: case caught by the check it was designed to test from one caught
    #: incidentally by an unrelated check.
    violated_checks: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fallback_reason: str = ""
    latency_ms: float = 0.0
    snapshot_source: str = ""

    @property
    def rejected(self) -> bool:
        return not self.accepted

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "params": self.params.to_dict(),
            "violations": list(self.violations),
            "violated_checks": list(self.violated_checks),
            "warnings": list(self.warnings),
            "fallback_reason": self.fallback_reason,
            "latency_ms": self.latency_ms,
            "snapshot_source": self.snapshot_source,
        }

    def __str__(self) -> str:
        if self.accepted:
            return f"accepted {self.params}" + (
                f" ({len(self.warnings)} warnings)" if self.warnings else ""
            )
        return f"REJECTED [{'; '.join(self.violations)}] -> {self.params}"


class SecurityValidator:
    """Independent re-check of a decision against live device state.

    Parameters
    ----------
    monitor:
        Optional live monitor.  When supplied the validator *forces* a fresh
        read rather than trusting the state handed to it, which is the whole
        point of the gate.  When absent it validates against the state it is
        given and says so in ``warnings``.
    bounds:
        The absolute resource envelope.
    fallback_policy:
        Callable ``(state) -> DecisionParams`` producing the deterministic
        replacement.  Defaults to "the largest-memory available device, alone",
        which is the choice least likely to fail for a second time.
    """

    #: (check id, method) in evaluation order.  The ids are part of the
    #: package's interface: the injection suite asserts that each adversarial
    #: case is rejected by the check it was designed to exercise.
    CHECKS: tuple[tuple[str, str], ...] = (
        ("contract_integrity", "_check_contract_integrity"),
        ("device_existence", "_check_device_existence"),
        ("device_health", "_check_device_health"),
        ("shares", "_check_shares"),
        ("memory", "_check_memory"),
        ("comm_path", "_check_comm_path"),
        ("mode_consistency", "_check_mode_consistency"),
        ("chunk_block", "_check_chunk_block"),
        ("divisibility", "_check_divisibility"),
        ("snapshot_freshness", "_check_snapshot_freshness"),
        ("predicted_time", "_check_predicted_time"),
    )

    def __init__(
        self,
        monitor=None,
        bounds: ResourceBounds | None = None,
        fallback_policy=None,
        cost_model=None,
    ):
        self.monitor = monitor
        self.bounds = bounds or ResourceBounds()
        self.cost_model = cost_model
        self._fallback_policy = fallback_policy or self._default_fallback

    # ------------------------------------------------------------------ API
    def validate(
        self,
        params: DecisionParams,
        state: SystemState,
        *,
        substitute: bool = True,
    ) -> ValidationResult:
        """Check *params* and, on failure, substitute the deterministic fallback."""
        started = time.perf_counter()
        fresh_state = self._refresh(state)
        violations: list[str] = []
        warnings: list[str] = []

        if self.monitor is None:
            warnings.append(
                "validated against a caller-supplied snapshot; no independent "
                "device read was possible"
            )

        violated_checks: list[str] = []
        for check_id, method_name in self.CHECKS:
            check = getattr(self, method_name)
            try:
                found, warned = check(params, fresh_state)
            except InfeasibleConfiguration as exc:
                found, warned = [str(exc)], []
            except Exception as exc:  # a broken check must not admit a decision
                found, warned = [f"validator check {check_id} errored: {exc}"], []
            if found:
                violated_checks.append(check_id)
            violations.extend(found)
            warnings.extend(warned)

        latency_ms = (time.perf_counter() - started) * 1000.0

        if not violations:
            return ValidationResult(
                accepted=True,
                params=params,
                warnings=warnings,
                latency_ms=latency_ms,
                snapshot_source=fresh_state.snapshot.source,
            )

        reason = "; ".join(violations)
        log.warning("Gate 1 rejected %s: %s", params, reason)
        if not substitute:
            return ValidationResult(
                accepted=False,
                params=params,
                violations=violations,
                violated_checks=violated_checks,
                warnings=warnings,
                fallback_reason=reason,
                latency_ms=latency_ms,
                snapshot_source=fresh_state.snapshot.source,
            )
        fallback = self._fallback_policy(fresh_state).with_fallback(reason)
        return ValidationResult(
            accepted=False,
            params=fallback,
            violations=violations,
            violated_checks=violated_checks,
            warnings=warnings,
            fallback_reason=reason,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            snapshot_source=fresh_state.snapshot.source,
        )

    def assert_valid(self, params: DecisionParams, state: SystemState) -> None:
        """Raise instead of substituting -- used by tests and the injection suite."""
        result = self.validate(params, state, substitute=False)
        if result.rejected:
            raise InfeasibleConfiguration("; ".join(result.violations))

    # --------------------------------------------------------------- checks
    def _refresh(self, state: SystemState) -> SystemState:
        if self.monitor is None:
            return state
        snapshot = self.monitor.snapshot(force=True)
        return SystemState(task=state.task, snapshot=snapshot, ablate=state.ablate)

    def _check_contract_integrity(self, params: DecisionParams, state: SystemState):
        """The object must hash to what it claims -- catches replay tampering."""
        if not params.verify_hash():
            return [
                f"config_hash mismatch: object claims {params.config_hash[:16]}... "
                "but its fields hash differently"
            ], []
        return [], []

    def _check_device_existence(self, params: DecisionParams, state: SystemState):
        present = set(state.snapshot.device_ids)
        missing = [g for g in params.selected_gpus if g not in present]
        if missing:
            return [f"selected GPUs {missing} do not exist (present: {sorted(present)})"], []
        if len(params.selected_gpus) > self.bounds.max_devices:
            return [
                f"{len(params.selected_gpus)} devices exceeds bound "
                f"max_devices={self.bounds.max_devices}"
            ], []
        return [], []

    def _check_device_health(self, params: DecisionParams, state: SystemState):
        violations, warnings = [], []
        for g in params.selected_gpus:
            try:
                dev = state.snapshot.device(g)
            except Exception:
                continue
            if not dev.available:
                violations.append(f"GPU{g} is not available")
            if dev.temperature_c and dev.temperature_c > self.bounds.max_temperature_c:
                violations.append(
                    f"GPU{g} at {dev.temperature_c:.0f}C exceeds "
                    f"{self.bounds.max_temperature_c:.0f}C"
                )
            elif dev.temperature_c > self.bounds.max_temperature_c - 8:
                warnings.append(f"GPU{g} running hot ({dev.temperature_c:.0f}C)")
            if dev.utilisation > 0.95:
                warnings.append(
                    f"GPU{g} is {dev.utilisation:.0%} busy; its share may be optimistic"
                )
        return violations, warnings

    def _check_shares(self, params: DecisionParams, state: SystemState):
        shares = params.shares
        violations, warnings = [], []
        total = float(shares.sum())
        if abs(total - 1.0) > 1e-4:
            violations.append(f"work shares sum to {total:.6f}, not 1")
        if params.n_devices > 1:
            if float(shares.min()) < self.bounds.min_share:
                violations.append(
                    f"share {shares.min():.5f} below bound min_share="
                    f"{self.bounds.min_share}"
                )
            if float(shares.max()) > self.bounds.max_share:
                violations.append(
                    f"share {shares.max():.5f} above bound max_share="
                    f"{self.bounds.max_share}"
                )
        if not np.all(np.isfinite(shares)):
            violations.append("non-finite work share")
        return violations, warnings

    def _check_memory(self, params: DecisionParams, state: SystemState):
        """The check that stops a learned configuration causing an OOM."""
        task = state.task
        violations, warnings = [], []
        n = params.n_devices
        extent = max(1, task.split_extent) if task.divisible else 1
        shares = (
            params.realised_shares(extent) if task.divisible and n > 1 else np.array([1.0] * n)
        )
        divisible_bytes = max(0, task.data_bytes - task.replicated_bytes)
        for g, share in zip(params.selected_gpus, shares):
            try:
                dev = state.snapshot.device(g)
            except Exception:
                continue
            if n == 1:
                need = task.memory_bytes
            else:
                out = (
                    task.output_bytes if task.merge.is_reduction
                    else int(float(share) * task.output_bytes)
                )
                halo = 0
                if task.halo > 0 and task.split_extent > 0:
                    halo = int(2 * task.halo * task.data_bytes / task.split_extent)
                need = int(float(share) * divisible_bytes + task.replicated_bytes + out + halo)
            budget = dev.free_mem_bytes * self.bounds.max_memory_fraction
            if need > budget:
                violations.append(
                    f"GPU{g} would need {need/1e9:.2f} GB but only "
                    f"{budget/1e9:.2f} GB is available "
                    f"({self.bounds.max_memory_fraction:.0%} of {dev.free_mem_bytes/1e9:.2f} GB free)"
                )
            elif need > budget * 0.85:
                warnings.append(f"GPU{g} allocation is within 15% of its free memory")
            if need > self.bounds.max_bytes_per_device:
                violations.append(
                    f"GPU{g} request {need/1e9:.2f} GB exceeds absolute bound "
                    f"{self.bounds.max_bytes_per_device/1e9:.0f} GB"
                )
        return violations, warnings

    def _check_comm_path(self, params: DecisionParams, state: SystemState):
        violations, warnings = [], []
        subset = params.selected_gpus
        if params.n_devices == 1:
            if params.comm_path is not CommPath.NONE:
                violations.append(
                    f"single-device decision requests comm_path={params.comm_path.value}"
                )
            return violations, warnings
        try:
            same_node = state.snapshot.same_node(subset)
            supported = state.interconnect.supported_paths(subset, same_node)
        except Exception as exc:
            return [f"could not resolve communication paths: {exc}"], warnings
        if params.comm_path not in supported:
            violations.append(
                f"comm_path={params.comm_path.value} unavailable for GPUs {subset} "
                f"(supported: {[p.value for p in supported]})"
            )
        if params.comm_path.is_p2p and not same_node:
            violations.append(
                f"peer-to-peer requested across nodes "
                f"{sorted({state.snapshot.device(g).node_id for g in subset})}"
            )
        if params.comm_path is not CommPath.HOST_STAGED:
            worst = state.interconnect.min_bandwidth(subset)
            if math.isfinite(worst) and worst <= 0:
                violations.append(
                    f"comm_path={params.comm_path.value} but some pair in {subset} "
                    "has no measured link"
                )
        return violations, warnings

    def _check_mode_consistency(self, params: DecisionParams, state: SystemState):
        n = params.n_devices
        if n == 1 and params.execution_mode is not ExecutionMode.SINGLE_DEVICE:
            return [f"one device but execution_mode={params.execution_mode.value}"], []
        if n > 1 and params.execution_mode is ExecutionMode.SINGLE_DEVICE:
            return [f"{n} devices but execution_mode=single_device"], []
        return [], []

    def _check_chunk_block(self, params: DecisionParams, state: SystemState):
        violations, warnings = [], []
        if params.chunk_size not in CHUNK_CHOICES:
            violations.append(f"chunk_size={params.chunk_size} outside {CHUNK_CHOICES}")
        if params.block_size not in BLOCK_CHOICES:
            violations.append(f"block_size={params.block_size} outside {BLOCK_CHOICES}")
        task = state.task
        if task.divisible and params.n_devices > 1 and params.chunk_size > 1:
            per_device_units = task.split_extent / params.n_devices
            if per_device_units / params.chunk_size < 1.0:
                violations.append(
                    f"chunk_size={params.chunk_size} would produce sub-unit chunks "
                    f"({per_device_units:.1f} units per device)"
                )
        return violations, warnings

    def _check_divisibility(self, params: DecisionParams, state: SystemState):
        task = state.task
        if not task.divisible and params.n_devices > 1:
            return [
                f"task declares itself indivisible but {params.n_devices} devices "
                "were selected"
            ], []
        if task.divisible and params.n_devices > task.split_extent:
            return [
                f"{params.n_devices} devices for {task.split_extent} divisible units"
            ], []
        return [], []

    def _check_snapshot_freshness(self, params: DecisionParams, state: SystemState):
        ts = state.snapshot.timestamp
        if ts <= 0:
            return [], []
        age_ms = (time.time() - ts) * 1000.0
        if age_ms > self.bounds.max_snapshot_age_ms:
            return [
                f"device snapshot is {age_ms:.0f} ms old, above bound "
                f"{self.bounds.max_snapshot_age_ms:.0f} ms"
            ], []
        return [], []

    def _check_predicted_time(self, params: DecisionParams, state: SystemState):
        """Reject a configuration the model expects to run away.

        The risk register asks the validator to enforce a *time* bound as well as
        GPU and memory bounds.  With no cost model attached this check is skipped
        and says so, rather than silently passing.
        """
        if self.cost_model is None:
            return [], ["no cost model attached; predicted-time bound not enforced"]
        try:
            breakdown = self.cost_model.predict(state, params, noise=False)
        except Exception as exc:
            return [], [f"predicted-time bound not evaluated: {exc}"]
        if breakdown.oom:
            return [f"cost model predicts out of memory: {breakdown.infeasible_reason}"], []
        if breakdown.total_ms > self.bounds.max_predicted_ms:
            return [
                f"predicted execution {breakdown.total_ms/1000:.1f} s exceeds bound "
                f"{self.bounds.max_predicted_ms/1000:.0f} s"
            ], []
        return [], []

    # ------------------------------------------------------------- fallback
    @staticmethod
    def _default_fallback(state: SystemState) -> DecisionParams:
        """The deterministic fallback: the roomiest available device, alone.

        Chosen for memory rather than speed on purpose.  The fallback exists
        because something already went wrong; its job is to complete the task,
        not to be fast.
        """
        candidates = [d for d in state.snapshot.devices if d.available]
        if not candidates:
            candidates = list(state.snapshot.devices)
        best = max(candidates, key=lambda d: d.free_mem_bytes)
        return DecisionParams.single_device(best.index, source="fallback")
