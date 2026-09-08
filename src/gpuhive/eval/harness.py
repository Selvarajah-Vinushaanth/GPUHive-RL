"""The shared measurement harness (gap G5).

Every policy sees the *same* sequence of (task, machine state) pairs.  That is
achieved by generating the conditions once, up front, and replaying them for each
policy -- not by running each policy against a live monitor and hoping the
background load was comparable.  Without that, a policy evaluated while another
job happened to be running would look worse for a reason that has nothing to do
with its decisions, and with 30+ repetitions per configuration that confound
would be invisible in the aggregate.

The protocol follows Sec. 3.9.3:

* warm-up iterations discarded before timing;
* at least 30 repetitions per configuration;
* medians with 95% confidence intervals;
* non-parametric tests;
* identical hardware, workloads and execution path for every policy.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field, replace as _replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from gpuhive.core import (
    DecisionParams,
    ExecutionMetrics,
    SystemSnapshot,
    SystemState,
    TaskSpec,
    get_logger,
)
from gpuhive.eval.records import ExecutionRecord, ResultSet

log = get_logger("gpuhive.eval.harness")


@dataclass
class HarnessConfig:
    """The measurement protocol."""

    machine: str = "hetero-4"
    backend: str = "simulated"
    #: Sec. 3.9.3: "Each configuration will be tested at least 30 times".
    repeats: int = 30
    #: Discarded before timing.
    warmup: int = 3
    #: Background load levels, per Sec. 3.9.1's "three levels of background GPU
    #: load".  0.0 idle, 0.35 moderate, 0.70 heavy.
    load_levels: tuple[float, ...] = (0.0, 0.35, 0.70)
    #: Load exactly one device instead of all, at each non-zero level.  This is
    #: the condition supposition (ii) is about: a uniformly loaded machine still
    #: has one right answer that a static ratio could express.
    asymmetric_load: bool = True
    seed: int = 0
    verify: bool = False
    #: Compute the exhaustive optimum for the optimality gap.  On by default
    #: because it is the study's most informative comparison, and easily the most
    #: expensive thing here: the sweep is ~15,000 cost-model evaluations per
    #: distinct machine state, against ~1 for an ordinary execution.  Results are
    #: cached per (task, device state), so idle conditions cost it once rather
    #: than once per repetition.  Turn it off for a smoke run -- at the price of
    #: the optimality gap and the single-GPU decision accuracy, and with them two
    #: of the Sec. 3.8 targets.
    compute_optimum: bool = True
    #: Grid resolution for the reference optimum.  Must match the resolution the
    #: ExhaustivePolicy searches, or that policy will appear to beat the
    #: reference: a policy searching a finer grid than the reference finds
    #: configurations the reference could not express, and its optimality gap
    #: comes out negative.
    optimum_share_steps: int = 20
    #: Free-memory fraction; lowering it exercises the memory-feasibility path.
    free_fraction: float = 0.92
    max_participants: int | None = None
    ablate: tuple[str, ...] = ()
    progress_every: int = 50

    def to_dict(self) -> dict:
        from dataclasses import asdict

        out = asdict(self)
        out["load_levels"] = list(self.load_levels)
        out["ablate"] = list(self.ablate)
        return out


@dataclass
class Condition:
    """One (task, machine state) pair, fixed so every policy sees it identically."""

    task: TaskSpec
    snapshot: SystemSnapshot
    load_level: float
    repetition: int
    size_regime: str
    seed: int


class EvaluationHarness:
    """Runs a set of policies over a task suite under fixed conditions."""

    def __init__(
        self,
        config: HarnessConfig | None = None,
        *,
        monitor=None,
        backend=None,
        cost_model=None,
        validator=None,
        code_plane=None,
    ):
        self.config = config or HarnessConfig()
        cfg = self.config

        from gpuhive.telemetry import open_monitor

        self.monitor = monitor or open_monitor(cfg.machine, seed=cfg.seed)
        base_snapshot = self.monitor.snapshot(force=True)

        if cost_model is None:
            from gpuhive.costmodel import CostModel

            cost_model = CostModel(rng=np.random.default_rng(cfg.seed + 31))
        self.cost_model = cost_model

        if backend is None:
            from gpuhive.exec import open_backend

            backend = open_backend(
                cfg.backend, base_snapshot,
                **({"cost_model": cost_model} if cfg.backend == "simulated" else {}),
            )
        self.backend = backend

        if validator is None:
            from gpuhive.security import SecurityValidator

            validator = SecurityValidator(cost_model=cost_model)
        self.validator = validator
        self.code_plane = code_plane

        from gpuhive.security import MaskBuilder

        self.mask_builder = MaskBuilder(max_participants=cfg.max_participants)
        self.rng = np.random.default_rng(cfg.seed)
        self._optimum_cache: dict[str, float] = {}

    # ------------------------------------------------------------ conditions
    def build_conditions(self, tasks: Sequence[TaskSpec]) -> list[Condition]:
        """Generate the shared sequence of conditions, once.

        Both the task order and the machine state are fixed here, so replaying
        them for each policy gives every policy a bit-identical environment.
        """
        cfg = self.config
        from gpuhive.telemetry import SimulatedMonitor
        from gpuhive_workloads.suite import WORKLOAD_SUITE

        regimes = {
            (kind, point.label): point.regime
            for kind, points in WORKLOAD_SUITE.items()
            for point in points
        }

        conditions: list[Condition] = []
        n_devices = self.monitor.snapshot().n_devices
        for task in tasks:
            regime = regimes.get((task.kind.value, task.name.split("/")[-1]), "medium")
            for load in cfg.load_levels:
                for repetition in range(cfg.repeats):
                    seed = int(self.rng.integers(0, 2**31 - 1))
                    snapshot = self._snapshot_for(load, n_devices, seed)
                    conditions.append(Condition(
                        task=task, snapshot=snapshot, load_level=load,
                        repetition=repetition, size_regime=regime, seed=seed,
                    ))
        log.info(
            "%d conditions: %d tasks x %d load levels x %d repetitions",
            len(conditions), len(tasks), len(cfg.load_levels), cfg.repeats,
        )
        return conditions

    def _snapshot_for(self, load: float, n_devices: int, seed: int) -> SystemSnapshot:
        cfg = self.config
        from gpuhive.telemetry import SimulatedMonitor

        rng = np.random.default_rng(seed)
        if isinstance(self.monitor, SimulatedMonitor):
            if load <= 0:
                loads = np.zeros(n_devices)
            elif cfg.asymmetric_load:
                # One heavily loaded device plus light noise elsewhere. A
                # uniformly loaded machine is still expressible by a static
                # ratio; an asymmetrically loaded one is not, and that asymmetry
                # is the whole content of supposition (ii).
                loads = rng.uniform(0.0, load * 0.25, n_devices)
                loads[int(rng.integers(0, n_devices))] = load
            else:
                loads = np.full(n_devices, load)
            self.monitor.set_load(loads)
            self.monitor.set_free_fraction(cfg.free_fraction)
            return self.monitor.snapshot(force=True)
        # A real machine's load cannot be dictated. Record what it actually was;
        # the load_level field then describes the *intended* condition and the
        # snapshot describes the real one.
        return self.monitor.snapshot(force=True)

    # ------------------------------------------------------------------- run
    def run(
        self,
        policies: Mapping[str, Any],
        tasks: Sequence[TaskSpec],
        *,
        conditions: Sequence[Condition] | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ResultSet:
        """Measure every policy over every condition."""
        cfg = self.config
        conditions = list(conditions or self.build_conditions(tasks))
        results = ResultSet()
        results.metadata = {
            "config": cfg.to_dict(),
            "policies": list(policies),
            "n_tasks": len(tasks),
            "n_conditions": len(conditions),
            "backend": getattr(self.backend, "name", "?"),
            "measured": bool(getattr(self.backend, "measured", False)),
            "started_at": time.time(),
        }

        total = len(policies) * len(conditions)
        done = 0
        started = time.perf_counter()

        for name, policy in policies.items():
            if hasattr(policy, "reset"):
                policy.reset()
            for condition in conditions:
                record = self._one(name, policy, condition)
                results.add(record)
                done += 1
                if progress and cfg.progress_every and done % cfg.progress_every == 0:
                    elapsed = time.perf_counter() - started
                    rate = done / max(1e-9, elapsed)
                    progress(
                        f"{done}/{total} ({done/total:.0%}) "
                        f"{rate:.0f}/s eta {(total-done)/max(1e-9, rate):.0f}s"
                    )

        results.metadata["finished_at"] = time.time()
        results.metadata["wall_seconds"] = time.perf_counter() - started
        log.info(
            "harness complete: %d records in %.1f s",
            len(results), results.metadata["wall_seconds"],
        )
        return results

    def _one(self, name: str, policy, condition: Condition) -> ExecutionRecord:
        cfg = self.config
        # Re-stamp the snapshot as current.  Conditions are generated once and
        # replayed for every policy so that all of them see a bit-identical
        # machine -- that is the harness's whole point -- but a snapshot minutes
        # old trips the validator's staleness bound, which exists to stop a live
        # runtime deciding against out-of-date telemetry.  For a replayed
        # condition the snapshot *is* the current state by construction, so it
        # is stamped as such.  Without this every policy's decision is rejected
        # and silently replaced by the single-device fallback, and the results
        # table shows seven policies that all mysteriously agree.
        snapshot = _replace(condition.snapshot, timestamp=time.time())
        state = SystemState.build(condition.task, snapshot, ablate=cfg.ablate)
        mask = self.mask_builder.build(state)

        # ---- decision ---------------------------------------------------
        decision_started = time.perf_counter()
        try:
            params = policy(state, mask) if callable(policy) else policy.decide(state, mask)
        except Exception as exc:
            log.error("policy %s raised on %s: %s", name, condition.task.name, exc)
            from gpuhive.baselines import BestSingleGPUPolicy

            params = BestSingleGPUPolicy().decide(state, mask).with_fallback(str(exc))
        if not params.decision_latency_ms:
            params.decision_latency_ms = (time.perf_counter() - decision_started) * 1000.0

        # ---- Gate 1 -----------------------------------------------------
        validation = self.validator.validate(params, state, substitute=True)
        executed = validation.params

        # ---- code generation (optional) ---------------------------------
        artefact, cache_hit = None, True
        if self.code_plane is not None:
            outcome = self.code_plane.resolve(condition.task, executed)
            artefact, cache_hit = outcome.artefact, outcome.cache_hit

        # ---- execution ---------------------------------------------------
        metrics = self._execute(condition, state, executed, artefact, cache_hit,
                                snapshot=snapshot)

        record = ExecutionRecord.build(
            policy=name, task=condition.task, params=executed, metrics=metrics,
            machine=cfg.machine, load_level=condition.load_level,
            repetition=condition.repetition, size_regime=condition.size_regime,
            validated=validation.accepted,
            measured=bool(getattr(self.backend, "measured", False)),
            seed=condition.seed,
        )
        if cfg.compute_optimum:
            record.optimum_ms = self._optimum(state, mask, condition)
        return record

    def _execute(
        self, condition: Condition, state: SystemState,
        params: DecisionParams, artefact, cache_hit: bool,
        *, snapshot: SystemSnapshot | None = None,
    ) -> ExecutionMetrics:
        from gpuhive.exec.base import ExecutionRequest

        cfg = self.config
        snapshot = snapshot or condition.snapshot
        self.backend.set_snapshot(snapshot)
        try:
            return self.backend.run(ExecutionRequest(
                spec=condition.task, params=params, artefact=artefact,
                verify=cfg.verify, repeats=1, warmup=cfg.warmup if cfg.verify else 0,
                seed=condition.seed,
                options={"state": state, "snapshot": snapshot,
                         "cache_hit": cache_hit},
            ))
        except Exception as exc:
            log.error("execution failed for %s: %s", condition.task.name, exc)
            return ExecutionMetrics.failure(
                str(exc), selected_gpus=list(params.selected_gpus),
                backend=getattr(self.backend, "name", "?"),
                task_name=condition.task.name,
            )

    def _optimum(self, state: SystemState, mask, condition: Condition) -> float:
        """Exhaustive-search optimum, cached per (task, machine state).

        Cached because the optimum depends only on the task and the machine, not
        on the policy, so recomputing it per policy would multiply the most
        expensive part of the evaluation by the number of policies.

        The key is a fingerprint of the *device state*, not the condition's seed.
        Keying on the seed looks equivalent and is not: every condition draws a
        distinct seed, so the cache would never hit at all -- and at idle, where
        every repetition produces a bit-identical machine, that is a factor of
        `repeats` of the most expensive computation in the evaluation thrown away.
        """
        fingerprint = ";".join(
            f"{d.index}:{d.utilisation:.4f}:{d.free_mem_bytes}"
            for d in state.snapshot.devices
        )
        key = f"{condition.task.name}|{fingerprint}"
        if key in self._optimum_cache:
            return self._optimum_cache[key]
        from gpuhive.costmodel import exhaustive_optimum

        try:
            result = exhaustive_optimum(
                state, self.cost_model,
                share_steps=self.config.optimum_share_steps,
                block_choices=(256,), mask=mask,
            )
            value = float(result.predicted_ms)
        except Exception as exc:
            log.debug("optimum search failed for %s: %s", condition.task.name, exc)
            value = float("nan")
        if len(self._optimum_cache) > 4096:
            self._optimum_cache.clear()
        self._optimum_cache[key] = value
        return value

    def close(self) -> None:
        try:
            self.backend.close()
        except Exception:  # pragma: no cover
            pass
