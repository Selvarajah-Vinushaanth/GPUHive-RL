"""The cost-model backend: modelled timing, real answers.

This is the pretraining environment of Sec. 3.4.1 and the backend that lets the
entire framework run on a machine with no GPU.  Two things it is careful about:

* **It never pretends to be measured.**  ``measured = False``, every metric it
  produces carries ``backend="simulated"``, and the evaluation harness labels
  simulated results as such.  A modelled speedup reported as a measured one would
  invalidate the whole study.
* **The numerical result is real.**  Timing comes from the model, but when
  ``verify=True`` the partition is actually computed with NumPy and checked
  against the reference.  So a configuration that would produce a *wrong* answer
  is caught here, in the environment where millions of configurations are tried,
  rather than only on hardware.  Verification is off by default during
  pretraining for speed and on during integration testing.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from gpuhive.core import (
    DecisionParams,
    ExecutionMetrics,
    SystemSnapshot,
    SystemState,
    TaskSpec,
    get_logger,
)
from gpuhive.exec.base import ExecutionBackend, ExecutionRequest, register_backend
from gpuhive.exec.verify import ResultVerifier

log = get_logger("gpuhive.exec.simulated")


@register_backend("simulated")
class SimulatedBackend(ExecutionBackend):
    """Times with :class:`~gpuhive.costmodel.model.CostModel`.

    Parameters
    ----------
    snapshot:
        The machine to simulate.  Usually supplied fresh per call by the
        environment, so that background load evolves between steps.
    cost_model:
        The model.  Calibrate it before reporting anything.
    verify_default:
        Whether ``verify`` defaults to true.  False during pretraining.
    """

    measured = False
    supports_generated_code = True

    def __init__(
        self,
        snapshot: SystemSnapshot | None = None,
        cost_model=None,
        *,
        verify_default: bool = False,
        noise: bool = True,
    ):
        super().__init__(snapshot)
        if cost_model is None:
            from gpuhive.costmodel import CostModel

            cost_model = CostModel()
        self.cost_model = cost_model
        self.verify_default = bool(verify_default)
        self.noise = bool(noise)
        self._verifier = ResultVerifier()
        self._buffer_cache: dict[tuple, Any] = {}
        self._reference_cache: dict[tuple, np.ndarray] = {}
        self._baseline_cache: dict[str, float] = {}

    # ------------------------------------------------------------------- run
    def run(self, request: ExecutionRequest) -> ExecutionMetrics:
        spec, params = request.spec, request.params
        snapshot = request.options.get("snapshot") or self._snapshot
        if snapshot is None:
            raise ValueError("SimulatedBackend needs a SystemSnapshot")

        state = request.options.get("state") or SystemState.build(spec, snapshot)
        # Default to a cache hit: the built-in kernel path involves no code
        # generation at all, so charging every execution an LLM call and an
        # nvcc invocation would make the model's absolute times meaningless and
        # would drown every effect the study is about.  The runtime orchestrator
        # passes the *actual* cache status, and only a genuine miss is charged.
        cache_hit = bool(request.options.get("cache_hit", True))

        breakdown = self.cost_model.predict(
            state, params, noise=self.noise, cache_hit=cache_hit
        )
        baseline = self._baseline(state, cache_hit=cache_hit)
        metrics = self.cost_model.to_metrics(
            state, params, breakdown, baseline_ms=baseline, cache_hit=cache_hit
        )
        metrics.backend = self.name
        metrics.task_name = spec.name

        verify = request.verify if request.verify is not None else self.verify_default
        if (verify or request.return_output) and not metrics.failed:
            # One computation serves both: the arithmetic is real on this
            # backend even though the timing is modelled, so verifying and
            # returning the answer are the same work done once.
            produced, reference = self._compute(
                spec, params, request.seed, request.buffers,
            )
            if request.return_output:
                metrics.output = produced
            if verify:
                outcome = self._verifier.check(spec, produced, reference)
                metrics.correct = outcome.correct
                metrics.max_abs_error = outcome.max_abs_error
                metrics.max_rel_error = outcome.max_rel_error
                metrics.extra["verification"] = outcome.to_dict()
                if not outcome.correct:
                    log.error("simulated run of %s: %s", spec.name, outcome.summary())
        return metrics

    # ------------------------------------------------------------- internals
    def _baseline(self, state: SystemState, *, cache_hit: bool = True) -> float:
        key = f"{state.task.name}|{id(state.snapshot)}|{cache_hit}"
        if key not in self._baseline_cache:
            if len(self._baseline_cache) > 512:
                self._baseline_cache.clear()
            _, ms = self.cost_model.best_single_device_ms(state, cache_hit=cache_hit)
            self._baseline_cache[key] = ms
        return self._baseline_cache[key]

    def _compute(self, spec: TaskSpec, params: DecisionParams, seed: int,
                 supplied: Any = None):
        """Run the configuration for real and return ``(produced, reference)``.

        The split, the per-device slices and the merge are genuinely carried
        out; only the *timing* on this backend comes from the cost model. That
        is what lets a machine with no GPU return a correct answer.
        """
        from gpuhive_workloads import get_workload

        from gpuhive.exec.base import coerce_buffers

        workload = get_workload(spec.kind)

        own = coerce_buffers(spec, supplied, workload)
        if own is not None:
            # Neither the buffers nor the reference can be cached: the key does
            # not describe the caller's contents, so caching would serve one
            # call's data to another.
            ranges = self._ranges(spec, params)
            partials = [workload.compute_slice(spec, own, lo, hi) for lo, hi in ranges]
            return workload.merge(spec, partials, ranges), workload.reference(spec, own)

        key = (spec.name, spec.dtype.value, tuple(sorted(spec.dims.items())), seed)
        if key not in self._buffer_cache:
            if len(self._buffer_cache) > 8:
                self._buffer_cache.clear()
                self._reference_cache.clear()
            self._buffer_cache[key] = workload.make_buffers(spec, np.random.default_rng(seed))
        buffers = self._buffer_cache[key]
        if key not in self._reference_cache:
            self._reference_cache[key] = workload.reference(spec, buffers)
        reference = self._reference_cache[key]

        ranges = self._ranges(spec, params)
        partials = [workload.compute_slice(spec, buffers, lo, hi) for lo, hi in ranges]
        produced = workload.merge(spec, partials, ranges)
        return produced, reference

    @staticmethod
    def _ranges(spec: TaskSpec, params: DecisionParams) -> list[tuple[int, int]]:
        """The index ranges each participant computes."""
        extent = max(1, spec.split_extent) if spec.divisible else 1
        if params.n_devices > 1 and spec.divisible:
            return list(params.partition(extent))
        return [(0, extent)]

    def close(self) -> None:
        self._buffer_cache.clear()
        self._reference_cache.clear()
        self._baseline_cache.clear()
