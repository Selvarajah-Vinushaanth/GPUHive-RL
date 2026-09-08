"""A long-lived runtime session, for submitting a stream of tasks.

:class:`~gpuhive.runtime.agent.Agent` handles one task at a time.  A session adds
what a service needs on top: aggregate statistics, the periodic re-characterisation
that keeps ``theta_hat_i(kernel)`` current, and the drift monitoring Sec. 3.4.2
mentions --

    "Optionally, measurements from the inference path are logged for periodic
    offline retraining, so the policy can track drift in the workload mix without
    ever exploring at the user's expense."

The drift signal implemented here is deliberately simple and interpretable: the
fraction of recent tasks whose measured time falls outside what the cost model
predicted.  A rising value means the machine no longer behaves the way the policy
was trained against -- a driver update, a new co-tenant, a hardware change -- and
that is a signal to retrain, not something to correct silently at runtime.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Iterable, Sequence

import numpy as np

from gpuhive.core import TaskSpec, get_logger
from gpuhive.runtime.agent import Agent, AgentConfig, TaskResult

log = get_logger("gpuhive.runtime.session")


@dataclass
class SessionStats:
    """What the session has seen."""

    tasks: int = 0
    failures: int = 0
    fallbacks: int = 0
    rejections: int = 0
    cache_hits: int = 0
    total_ms: float = 0.0
    total_baseline_ms: float = 0.0
    decision_ms: float = 0.0
    codegen_ms: float = 0.0
    single_device: int = 0
    device_seconds: float = 0.0

    @property
    def mean_speedup(self) -> float:
        """Aggregate speedup: total baseline time over total achieved time.

        A *ratio of totals*, not a mean of ratios.  The mean of per-task speedups
        is dominated by whichever tiny task happened to get a lucky 3x, and would
        report a healthy figure for a runtime that is slow on everything that
        matters.
        """
        if self.total_ms <= 0:
            return 0.0
        return self.total_baseline_ms / self.total_ms

    @property
    def time_saved_ms(self) -> float:
        return max(0.0, self.total_baseline_ms - self.total_ms)

    @property
    def failure_rate(self) -> float:
        return self.failures / self.tasks if self.tasks else 0.0

    @property
    def fallback_rate(self) -> float:
        return self.fallbacks / self.tasks if self.tasks else 0.0

    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.tasks if self.tasks else 0.0

    @property
    def single_device_rate(self) -> float:
        return self.single_device / self.tasks if self.tasks else 0.0

    def summary(self) -> str:
        return (
            f"{self.tasks} tasks, {self.total_ms/1000:.2f} s of execution\n"
            f"  aggregate speedup     {self.mean_speedup:.2f}x "
            f"({self.time_saved_ms/1000:.2f} s saved against best-single-GPU)\n"
            f"  single-device chosen  {self.single_device_rate:.1%}\n"
            f"  decision overhead     {self.decision_ms/max(1,self.tasks):.3f} ms/task "
            f"({self.decision_ms/max(1e-9,self.total_ms):.2%} of execution time)\n"
            f"  code-gen overhead     {self.codegen_ms/max(1,self.tasks):.1f} ms/task "
            f"(cache hit rate {self.cache_hit_rate:.1%})\n"
            f"  Gate 1 rejections     {self.rejections} "
            f"({self.fallback_rate:.1%} fell back)\n"
            f"  failures              {self.failures} ({self.failure_rate:.2%})"
        )

    def to_dict(self) -> dict:
        from dataclasses import asdict

        out = asdict(self)
        out.update(
            mean_speedup=self.mean_speedup,
            time_saved_ms=self.time_saved_ms,
            failure_rate=self.failure_rate,
            fallback_rate=self.fallback_rate,
            cache_hit_rate=self.cache_hit_rate,
            single_device_rate=self.single_device_rate,
        )
        return out


class RuntimeSession:
    """Submits a stream of tasks and tracks the framework's own behaviour."""

    def __init__(
        self,
        agent: Agent | None = None,
        config: AgentConfig | None = None,
        *,
        drift_window: int = 64,
        drift_threshold: float = 0.35,
        **kwargs: Any,
    ):
        self.agent = agent or Agent(config=config, **kwargs)
        self.stats = SessionStats()
        self.results: list[TaskResult] = []
        self._drift: Deque[float] = deque(maxlen=int(drift_window))
        self.drift_threshold = float(drift_threshold)
        self._warned_drift = False

    # ---------------------------------------------------------------- submit
    def submit(self, task: TaskSpec, **kwargs) -> TaskResult:
        """Run one task and fold it into the session statistics."""
        result = self.agent.run(task, **kwargs)
        self._account(task, result)
        return result

    def submit_all(
        self, tasks: Iterable[TaskSpec], *, progress=None, **kwargs
    ) -> list[TaskResult]:
        out = []
        for i, task in enumerate(tasks):
            result = self.submit(task, **kwargs)
            out.append(result)
            if progress:
                progress(f"[{i + 1}] {task.name}: {result.summary()}")
        return out

    def _account(self, task: TaskSpec, result: TaskResult) -> None:
        stats = self.stats
        metrics = result.metrics
        stats.tasks += 1
        if metrics.failed:
            stats.failures += 1
            return
        stats.total_ms += metrics.total_ms
        stats.total_baseline_ms += metrics.baseline_single_ms
        stats.decision_ms += metrics.decision_ms
        stats.codegen_ms += metrics.codegen_ms + metrics.compile_ms
        stats.cache_hits += int(metrics.cache_hit)
        stats.single_device += int(result.params.is_single_device)
        stats.device_seconds += sum(metrics.per_device_ms) / 1000.0
        if result.params.fallback_used:
            stats.fallbacks += 1
        if not result.validated:
            stats.rejections += 1
        self.results.append(result)
        self._check_drift(task, result)

    # ----------------------------------------------------------------- drift
    def _check_drift(self, task: TaskSpec, result: TaskResult) -> None:
        """Flag when measured time stops matching the model's prediction."""
        state = getattr(self.agent, "_last_state", None)
        if state is None or result.metrics.failed:
            return
        try:
            predicted = self.agent.cost_model.predict(
                state, result.params, noise=False
            ).total_ms
        except Exception:
            return
        if predicted <= 0:
            return
        ratio = result.metrics.total_ms / predicted
        # Outside [0.5x, 2x] counts as a miss.  Wide on purpose: the model is
        # calibrated to a median error of tens of percent, so a tighter band
        # would fire on ordinary model error rather than on drift.
        self._drift.append(0.0 if 0.5 <= ratio <= 2.0 else 1.0)
        if len(self._drift) == self._drift.maxlen:
            rate = float(np.mean(self._drift))
            if rate > self.drift_threshold and not self._warned_drift:
                self._warned_drift = True
                log.warning(
                    "workload/machine drift: %.0f%% of the last %d tasks fell "
                    "outside the cost model's prediction band. The policy was "
                    "trained against a machine that no longer behaves this way. "
                    "Re-run `gpuhive characterise` and retrain from the logged "
                    "corpus; do not expect the runtime to correct for this "
                    "itself.", rate * 100, self._drift.maxlen,
                )
            elif rate <= self.drift_threshold:
                self._warned_drift = False

    @property
    def drift_rate(self) -> float:
        return float(np.mean(self._drift)) if self._drift else 0.0

    # ------------------------------------------------------------ retraining
    def export_corpus(self, path: str | Path) -> Path:
        """Write the logged decisions for offline retraining (Sec. 3.4.2)."""
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        corpus = self.agent.decision_log.retraining_corpus()
        path.write_text(json.dumps({"records": corpus}, indent=1))
        log.info("exported %d records for retraining to %s", len(corpus), path)
        return path

    def close(self) -> None:
        self.agent.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
