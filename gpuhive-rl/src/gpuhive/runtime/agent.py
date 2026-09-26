"""``gpuopt::Agent`` in Python -- the framework's single entry path.

The per-task workflow of Sec. 3.7, executed in order:

    1. submission          the application hands over a TaskSpec
    2. task extraction     work volume, data volume, intensity, divisibility
    3. device monitoring   live telemetry, NVML queries briefly cached
    4. state and masking   infeasible configurations made unreachable
    5. policy inference    one forward pass -> a decision-parameter object
    6. GATE 1 validation   re-checked against fresh state, independently
    7. code generation     cache lookup with GATE 2b, or generate with GATE 2a
    8. partitioning        shares become concrete index ranges
    9. transfer and launch async copies on per-device streams
   10. communication       peer-to-peer or NCCL merge
   11. collection          the merged result returns
   12. feedback logging    throughput history updated immediately

Steps 8-11 belong to the execution plane and are not re-implemented here; the
runtime's job is to walk the task down the spine and to keep the recovery
guarantee at every joint.
"""

from __future__ import annotations

import logging

import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from gpuhive.core import (
    DecisionParams,
    ExecutionMetrics,
    FeasibilityMask,
    SystemSnapshot,
    SystemState,
    TaskSpec,
    get_logger,
)
from gpuhive.core.errors import GPUHiveError
from gpuhive.runtime.telemetry_log import DecisionLog

log = get_logger("gpuhive.runtime.agent")


@dataclass
class AgentConfig:
    """How the runtime is wired together."""

    #: Trained policy artefact.  Absent or unloadable -> the heuristic policy,
    #: which is a working system rather than an error (Sec. 3.10).
    policy: str | None = None
    machine: str = "auto"
    backend: str = "auto"
    #: Code generation is off by default: the execution plane's built-in kernels
    #: are correct and fast, and turning generation on costs an LLM call the
    #: first time each configuration is seen. Turn it on to exercise RQ1.
    codegen: bool = False
    llm_provider: str | None = None
    cache_dir: str = "artifacts/code-cache"
    #: Sample from the policy instead of taking its mode.  Never on the
    #: inference path in production (Sec. 3.4.2).
    explore: bool = False
    verify: bool = False
    log_path: str | None = None
    log_capacity: int = 10_000
    #: Feed the measured throughput history back into the state.
    use_history: bool = True
    max_participants: int | None = None
    ablate: tuple[str, ...] = ()
    seed: int = 0

    def to_dict(self) -> dict:
        out = asdict(self)
        out["ablate"] = list(self.ablate)
        return out


@dataclass
class TaskResult:
    """What ``execute`` returns."""

    params: DecisionParams
    metrics: ExecutionMetrics
    output: Any = None
    validated: bool = True
    fallback_reason: str = ""
    codegen_fell_back: bool = False
    codegen_note: str = ""

    @property
    def total_ms(self) -> float:
        return self.metrics.total_ms

    @property
    def speedup(self) -> float:
        return self.metrics.speedup

    @property
    def ok(self) -> bool:
        return not self.metrics.failed

    def summary(self) -> str:
        head = "ok" if self.ok else f"FAILED ({self.metrics.error})"
        return (
            f"{head}: {self.params} -> {self.metrics.total_ms:.3f} ms "
            f"({self.metrics.speedup:.2f}x over best single GPU"
            + (", fallback" if self.params.fallback_used else "")
            + (", cache hit" if self.metrics.cache_hit else "")
            + ")"
        )

    def to_dict(self) -> dict:
        return {
            "params": self.params.to_dict(),
            "metrics": self.metrics.to_dict(),
            "validated": self.validated,
            "fallback_reason": self.fallback_reason,
            "codegen_fell_back": self.codegen_fell_back,
            "codegen_note": self.codegen_note,
        }


class Agent:
    """The framework entry point.

    >>> from gpuhive.runtime import Agent
    >>> from gpuhive.core import TaskSpec
    >>> agent = Agent()                                   # doctest: +SKIP
    >>> task = TaskSpec(kind="matmul", dims={"M": 8192, "N": 8192, "K": 8192},
    ...                 dtype="fp32", divisible_dim=0, merge="concat")
    >>> params = agent.optimize(task)                     # doctest: +SKIP
    >>> result = agent.execute(task, params)              # doctest: +SKIP
    """

    def __init__(
        self,
        policy: str | Any | None = None,
        config: AgentConfig | None = None,
        *,
        monitor=None,
        backend=None,
        validator=None,
        cost_model=None,
        code_plane=None,
        **kwargs: Any,
    ):
        if isinstance(policy, (str, Path)) or policy is None:
            config = config or AgentConfig(**kwargs)
            if policy is not None:
                config.policy = str(policy)
        else:
            config = config or AgentConfig(**kwargs)
        self.config = config

        from gpuhive.telemetry import open_monitor

        self.monitor = monitor or open_monitor(config.machine, seed=config.seed)
        snapshot = self.monitor.snapshot(force=True)

        if cost_model is None:
            from gpuhive.costmodel import CostModel

            cost_model = CostModel()
        self.cost_model = cost_model

        if backend is None:
            from gpuhive.exec import open_backend

            backend = open_backend(
                config.backend, snapshot,
                **({"cost_model": cost_model} if config.backend == "simulated" else {}),
            )
        self.backend = backend

        if validator is None:
            from gpuhive.security import SecurityValidator

            validator = SecurityValidator(monitor=self.monitor, cost_model=cost_model)
        self.validator = validator

        from gpuhive.security import MaskBuilder

        self.mask_builder = MaskBuilder(max_participants=config.max_participants)

        self.code_plane = code_plane
        if self.code_plane is None and config.codegen:
            from gpuhive.codegen import CodeGenerationPlane

            self.code_plane = CodeGenerationPlane(
                provider=config.llm_provider, cache_dir=config.cache_dir
            )

        self.decision_log = DecisionLog(
            capacity=config.log_capacity, path=config.log_path
        )
        self.policy = self._load_policy(policy if not isinstance(policy, (str, Path)) else None)
        log.info(
            "runtime ready: %d device(s), backend=%s, policy=%s, codegen=%s",
            snapshot.n_devices, getattr(self.backend, "name", "?"),
            self.policy.describe(), "on" if self.code_plane else "off",
        )

    # --------------------------------------------------------------- policy
    def _load_policy(self, given=None):
        if given is not None:
            return given
        from gpuhive.baselines import HeuristicPolicy

        heuristic = HeuristicPolicy(cost_model=self.cost_model)

        artefact = self.config.policy
        if artefact == "":
            # Empty string, as distinct from None: "do not use the bundled
            # policy". None means "give me whatever ships". The distinction
            # exists so that a caller -- or a test about the heuristic's own
            # behaviour -- can ask for the heuristic without it looking like a
            # failed load.
            log.info("heuristic policy requested explicitly")
            return heuristic

        explicit = artefact is not None
        if not explicit:
            # A framework whose contribution is a learned decision maker should
            # not arrive without one. The distribution ships a trained policy,
            # and it is used unless the caller names their own -- otherwise a
            # user's first run silently exercises the heuristic, which is a
            # working system and not the one they installed this for.
            from gpuhive.agent import bundled_policy

            bundled = bundled_policy()
            if bundled is None:
                log.info(
                    "no trained policy supplied and none bundled with this "
                    "installation; using the heuristic policy. The framework is "
                    "fully functional this way -- train one with `gpuhive train` "
                    "to enable the learned decisions."
                )
                return heuristic
            artefact = str(bundled)

        try:
            from gpuhive.agent import RLPolicy

            policy = RLPolicy(
                artefact=artefact,
                deterministic=not self.config.explore,
                seed=self.config.seed,
                fallback=heuristic,
            )
            if not explicit:
                log.info("using the policy bundled with this installation (%s)",
                         artefact)
            return policy
        except Exception as exc:
            # A named artefact that will not load is the caller's problem and is
            # reported as an error; a bundled one that will not load is ours, and
            # is still not a reason to refuse to run.
            log.log(
                logging.ERROR if explicit else logging.WARNING,
                "could not load policy %s (%s); falling back to the heuristic "
                "policy. This is the graceful degradation of Sec. 3.1, not a "
                "silent substitution -- the decisions below are heuristic.",
                artefact, exc,
            )
            return heuristic

    @property
    def policy_loaded(self) -> bool:
        return getattr(self.policy, "name", "") == "rl"

    # ------------------------------------------------------------- the spine
    def observe(self, task: TaskSpec) -> tuple[SystemState, FeasibilityMask]:
        """Steps 2-4: extract, monitor, assemble state, mask."""
        snapshot = self.monitor.snapshot()
        confidence = (
            self.decision_log.mean_confidence(task.kind.value)
            if self.config.use_history else 0.0
        )
        state = SystemState.build(
            task, snapshot, history_conf=confidence, ablate=self.config.ablate
        )
        return state, self.mask_builder.build(state)

    def optimize(self, task: TaskSpec, *, state: SystemState | None = None) -> DecisionParams:
        """Steps 5-6: the decision plane, then Gate 1.

        Returns a configuration that is *executable*: either what the policy
        emitted, or -- if Gate 1 rejected it -- the deterministic fallback, with
        ``fallback_used`` set and the reason in ``notes``.  The caller can always
        pass the result straight to :meth:`execute`.
        """
        if state is None:
            state, mask = self.observe(task)
        else:
            mask = self.mask_builder.build(state)

        started = time.perf_counter()
        params = self.policy(state, mask)
        decision_ms = (time.perf_counter() - started) * 1000.0

        validation = self.validator.validate(params, state, substitute=True)
        executed = validation.params
        executed.decision_latency_ms = decision_ms
        if not validation.accepted:
            log.warning(
                "Gate 1 rejected the emitted configuration (%s); using the "
                "deterministic fallback", validation.fallback_reason,
            )
        self._last_validation = validation
        self._last_state = state
        return executed

    def execute(
        self,
        task: TaskSpec,
        params: DecisionParams | None = None,
        *,
        state: SystemState | None = None,
        verify: bool | None = None,
        return_output: bool = False,
        buffers: Any = None,
    ) -> TaskResult:
        """Steps 7-12: code generation, execution, merge, return, log.

        Accepts *any* well-formed configuration, whatever produced it.  That is
        how every baseline policy in the evaluation drives the same execution
        path as the learned one, and how a configuration can be hand-written for
        testing.

        ``buffers`` supplies the caller's own input arrays, as a ``Buffers`` or
        a ``{name: ndarray}`` mapping; omitted, the workload generates its own.
        The evaluation wants them generated -- it measures decisions, and any
        8192-cubed matmul takes the same time whatever the numbers are -- but a
        programmer with matrices to multiply wants the opposite, and without
        this the framework is a benchmark rather than a library. Names, shapes
        and the output shape are checked against what the workload declares,
        because supplying an array under the wrong name produces a plausible
        wrong answer rather than a crash.

        ``return_output`` hands back the merged result on
        :attr:`TaskResult.output`.
        """
        if params is None:
            params = self.optimize(task, state=state)
        if state is None:
            state = getattr(self, "_last_state", None)
        if state is None or state.task.name != task.name:
            state, _ = self.observe(task)

        # A configuration that reached here without passing Gate 1 -- because
        # the caller built it by hand, replayed it from a log, or received it
        # over a wire -- is validated now. Executing an unvalidated decision is
        # exactly what the gate exists to prevent, and "the caller said it was
        # fine" is not validation.
        validation = getattr(self, "_last_validation", None)
        if validation is None or validation.params.config_hash != params.config_hash:
            validation = self.validator.validate(params, state, substitute=True)
            params = validation.params

        # ---- step 7: code generation ---------------------------------
        artefact, cache_hit, codegen_note, fell_back = None, True, "", False
        if self.code_plane is not None:
            outcome = self.code_plane.resolve(task, params)
            artefact = outcome.artefact
            cache_hit = outcome.cache_hit
            fell_back = outcome.fell_back
            codegen_note = outcome.unavailable_reason or (
                f"generated in {outcome.total_ms:.0f} ms" if not cache_hit
                else "cache hit"
            )

        # ---- steps 8-11: execution -----------------------------------
        from gpuhive.exec.base import ExecutionRequest

        try:
            metrics = self.backend.run(ExecutionRequest(
                spec=task, params=params, artefact=artefact,
                verify=self.config.verify if verify is None else verify,
                return_output=return_output,
                buffers=buffers,
                seed=self.config.seed,
                options={"state": state, "snapshot": state.snapshot,
                         "cache_hit": cache_hit},
            ))
        except Exception as exc:
            log.error("execution failed for %s: %s", task.name, exc)
            metrics = ExecutionMetrics.failure(
                str(exc), selected_gpus=list(params.selected_gpus),
                backend=getattr(self.backend, "name", "?"), task_name=task.name,
            )
        metrics.decision_ms = params.decision_latency_ms
        metrics.validation_ms = validation.latency_ms

        # ---- step 12: feedback ---------------------------------------
        self.decision_log.record(
            state, params, metrics,
            validated=validation.accepted,
            fallback_reason=validation.fallback_reason,
            codegen_fell_back=fell_back,
            machine=self.config.machine,
        )
        if self.config.use_history:
            table = self.decision_log.throughput_table()
            if table:
                self.monitor.apply_characterisation(table)

        return TaskResult(
            params=params, metrics=metrics,
            output=metrics.output,
            validated=validation.accepted,
            fallback_reason=validation.fallback_reason,
            codegen_fell_back=fell_back,
            codegen_note=codegen_note,
        )

    def run(self, task: TaskSpec, **kwargs) -> TaskResult:
        """``optimize`` then ``execute``.

        Kept as a convenience rather than the default, so the two-call form
        stays the natural reading of the API and the separation of the planes
        stays visible at the call site.
        """
        return self.execute(task, self.optimize(task), **kwargs)

    # -------------------------------------------------------------- extras
    def validate(self, task: TaskSpec, params: DecisionParams) -> tuple[DecisionParams, str]:
        """Run Gate 1 on a configuration without executing it."""
        state, _ = self.observe(task)
        result = self.validator.validate(params, state, substitute=True)
        return result.params, result.fallback_reason

    def diagnose_xai(self, task: TaskSpec, steps: int = 20) -> Any:
        """Run full Explainable AI diagnostic producing an XAIReport."""
        from gpuhive.xai import get_xai_engine
        state, mask = self.observe(task)
        params = self.optimize(task, state=state)
        policy_net = getattr(self.policy, "network", None)
        engine = get_xai_engine()
        return engine.explain(
            state=state,
            params=params,
            policy_network=policy_net,
            mask=mask,
            steps=steps,
        )

    def explain(self, task: TaskSpec, detailed: bool = True) -> str:
        """Why the runtime would decide what it decides -- a diagnostic.

        Uses the Explainable AI (XAI) engine to compute feature attribution,
        cost model physics decomposition, and counterfactual baseline comparisons.
        """
        try:
            report = self.diagnose_xai(task)
            return report.summary(color=True)
        except Exception as exc:
            log.warning("XAI diagnostic generation failed (%s); falling back to basic explanation", exc)
            state, mask = self.observe(task)
            params = self.optimize(task, state=state)
            breakdown = self.cost_model.predict(state, params, noise=False)
            best_device, best_ms = self.cost_model.best_single_device_ms(state)

            lines = [
                f"task {task.name}: {task.flops:.3e} FLOP, {task.input_bytes/1e6:.1f} MB in, "
                f"{task.output_bytes/1e6:.1f} MB out, "
                f"{'divisible' if task.divisible else 'INDIVISIBLE'} along "
                f"{task.split_axis or '-'} ({task.split_extent} units), "
                f"merge={task.implied_merge.value}",
                "",
                "devices:",
            ]
            for dev in state.devices:
                theta = dev.effective_throughput(task.kind)
                allowed = dev.index in mask.allowed_devices
                solo = dev.index in mask.allowed_solo
                lines.append(
                    f"  GPU{dev.index} {dev.name[:26]:<26} "
                    f"theta={theta/1e12:6.2f} TFLOP/s  util={dev.utilisation:4.0%}  "
                    f"free={dev.free_mem_bytes/1e9:5.1f} GB  "
                    f"{'share-ok' if allowed else 'no-share'} "
                    f"{'solo-ok' if solo else 'no-solo'}"
                )
            lines += [
                "",
                f"mask: up to {mask.max_participants} participant(s), "
                f"modes={[m.value for m in mask.allowed_modes()]}, "
                f"comms={[c.value for c in mask.allowed_comms()]}, "
                f"chunks={mask.allowed_chunks()}",
                "",
                f"policy ({self.policy.describe()}) chose: {params}",
                f"  decision latency  {params.decision_latency_ms:.3f} ms",
                f"  predicted time    {breakdown.total_ms:.3f} ms",
                f"  best single GPU   {best_ms:.3f} ms on GPU{best_device}  "
                f"-> predicted speedup {best_ms/max(1e-9, breakdown.total_ms):.2f}x",
            ]
            return "\n".join(lines)

    def devices(self) -> list[dict]:
        return [d.to_dict() for d in self.monitor.snapshot(force=True).devices]

    def close(self) -> None:
        self.decision_log.close()
        try:
            self.backend.close()
        except Exception:  # pragma: no cover
            pass
        try:
            self.monitor.close()
        except Exception:  # pragma: no cover
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
