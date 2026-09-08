"""The CPU multi-device backend: real partitioned execution, no GPU required.

Each participating "device" is a worker thread that computes its own share with
NumPy.  Every structural element of a real multi-GPU execution is present and
genuinely exercised:

* the share vector becomes concrete index ranges (workflow step 8);
* per-device buffers are actually sliced and materialised, with the replicated
  inputs copied per worker so the replication cost is real;
* chunked execution issues ``chunk_size`` sub-launches per device;
* the halo is actually gathered from neighbours;
* the merge runs the declared reduction or concatenation;
* the result is verified against the single-device reference.

What it does *not* reproduce is GPU timing, and the class says so: ``measured``
is True (the wall times are real measurements of real work) but the device model
is a thread pool, so absolute numbers are not comparable to GPU numbers.  Its
value is that it catches partitioning, halo and merge defects on a laptop, which
is where the schedule needs them caught.

NumPy releases the GIL inside BLAS and large elementwise kernels, so worker
threads do run concurrently for the workloads in this suite; the backend measures
and reports the achieved concurrency rather than assuming it.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from gpuhive.core import (
    CommPath,
    DecisionParams,
    ExecutionMetrics,
    ExecutionMode,
    SystemSnapshot,
    TaskSpec,
    get_logger,
)
from gpuhive.core.errors import ExecutionError
from gpuhive.exec.base import (
    ExecutionBackend,
    ExecutionRequest,
    coerce_buffers,
    register_backend,
)
from gpuhive.exec.verify import ResultVerifier

log = get_logger("gpuhive.exec.cpu")


@register_backend("cpu")
class CpuMultiDeviceBackend(ExecutionBackend):
    """Executes a decision across worker threads standing in for devices.

    Parameters
    ----------
    snapshot:
        Machine description.  Used for memory feasibility and for the emulated
        transfer costs; the compute is real.
    emulate_transfers:
        When true, host-to-device and merge transfers are *charged* using the
        snapshot's bandwidths (by sleeping) so that the shape of the trade-off
        between compute and communication is reproduced.  When false only real
        compute is timed.  Defaults to false: a sleep is not a measurement, and
        conflating the two would put fabricated numbers into results tables.  The
        cost-model backend is the honest place to model transfers.
    """

    measured = True
    supports_generated_code = False

    def __init__(
        self,
        snapshot: SystemSnapshot | None = None,
        *,
        max_workers: int | None = None,
        emulate_transfers: bool = False,
        cost_model=None,
    ):
        super().__init__(snapshot)
        self.max_workers = int(max_workers or min(8, os.cpu_count() or 4))
        self.emulate_transfers = bool(emulate_transfers)
        self.cost_model = cost_model
        self._verifier = ResultVerifier()
        self._pool = ThreadPoolExecutor(
            max_workers=self.max_workers, thread_name_prefix="gpuhive-dev"
        )
        self._buffer_cache: dict[tuple, Any] = {}
        self._reference_cache: dict[tuple, np.ndarray] = {}

    # ------------------------------------------------------------------- run
    def run(self, request: ExecutionRequest) -> ExecutionMetrics:
        spec, params = request.spec, request.params
        from gpuhive_workloads import get_workload

        workload = get_workload(spec.kind)
        # Coerced rather than taken as given: this accepted request.buffers
        # before the other backends did, but only as an already-built Buffers,
        # so a caller passing the natural {name: array} mapping got
        # "'dict' object has no attribute 'inputs'" from inside the executor.
        own = coerce_buffers(spec, request.buffers, workload)
        buffers = own if own is not None else self._buffers(spec, workload, request.seed)

        if self._snapshot is not None:
            failure = self._memory_check(spec, params)
            if failure is not None:
                return failure

        extent = max(1, spec.split_extent) if spec.divisible else 1
        if params.n_devices > 1 and spec.divisible:
            ranges = params.partition(extent)
        else:
            ranges = [(0, extent)]

        for _ in range(max(0, request.warmup)):
            self._one_pass(spec, params, workload, buffers, ranges)

        results = []
        for _ in range(max(1, request.repeats)):
            results.append(self._one_pass(spec, params, workload, buffers, ranges))
        # Median over repeats, keeping the timing vector of that same repeat so
        # per-device times and total time describe one consistent execution.
        results.sort(key=lambda r: r[0])
        total_ms, per_device_ms, merge_ms, produced, transfer_ms = results[len(results) // 2]

        metrics = ExecutionMetrics(
            total_ms=total_ms,
            compute_ms=float(sum(per_device_ms)),
            h2d_ms=transfer_ms,
            merge_ms=merge_ms,
            per_device_ms=list(per_device_ms),
            per_device_bytes=self._per_device_bytes(spec, params, ranges),
            selected_gpus=list(params.selected_gpus),
            bytes_h2d=int(spec.input_bytes),
            bytes_d2h=int(spec.output_bytes),
            baseline_single_ms=self._baseline_ms(spec, workload, buffers, request),
            fallback_used=params.fallback_used,
            backend=self.name,
            config_hash=params.config_hash,
            policy_source=params.source,
            task_name=spec.name,
            extra={
                "workers": min(self.max_workers, params.n_devices),
                "achieved_concurrency": (
                    float(sum(per_device_ms) / total_ms) if total_ms > 0 else 0.0
                ),
            },
        )

        if request.return_output:
            # ``produced`` is the merged result of the repeat that was reported,
            # so the answer and the timing describe the same execution.
            metrics.output = produced

        if request.verify:
            reference = (workload.reference(spec, buffers) if own is not None
                         else self._reference(spec, workload, buffers, request.seed))
            outcome = self._verifier.check(spec, produced, reference)
            metrics.correct = outcome.correct
            metrics.max_abs_error = outcome.max_abs_error
            metrics.max_rel_error = outcome.max_rel_error
            metrics.extra["verification"] = outcome.to_dict()
            if not outcome.correct:
                log.error(
                    "%s under %s produced an incorrect result: %s",
                    spec.name, params, outcome.summary(),
                )
        return metrics

    # ------------------------------------------------------------- internals
    def _one_pass(
        self, spec: TaskSpec, params: DecisionParams, workload,
        buffers, ranges: Sequence[tuple[int, int]],
    ) -> tuple[float, list[float], float, np.ndarray, float]:
        chunks = params.chunk_size if params.execution_mode is ExecutionMode.HYBRID_CHUNKED else 1
        per_device_ms: list[float] = [0.0] * len(ranges)
        transfer_ms = 0.0

        def work(slot: int) -> np.ndarray:
            begin, end = ranges[slot]
            started = time.perf_counter()
            if self.emulate_transfers:
                self._charge_transfer(spec, params, slot, begin, end)
            if chunks <= 1 or end - begin < chunks:
                out = workload.compute_slice(spec, buffers, begin, end)
            else:
                # Sub-chunking: several launches over the device's own share.
                # The results concatenate along the split axis for a concat
                # merge, and reduce for a reduction merge -- the same merge the
                # device-level step uses, one level down.
                edges = np.linspace(begin, end, chunks + 1).astype(int)
                pieces = [
                    workload.compute_slice(spec, buffers, int(a), int(b))
                    for a, b in zip(edges[:-1], edges[1:]) if b > a
                ]
                sub_ranges = [
                    (int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a
                ]
                out = workload.merge(spec, pieces, sub_ranges)
            per_device_ms[slot] = (time.perf_counter() - started) * 1000.0
            return out

        started = time.perf_counter()
        if len(ranges) == 1:
            partials = [work(0)]
        else:
            partials = list(self._pool.map(work, range(len(ranges))))
        compute_wall = time.perf_counter()

        merged = workload.merge(spec, partials, list(ranges))
        merge_ms = (time.perf_counter() - compute_wall) * 1000.0
        if self.emulate_transfers and len(ranges) > 1:
            merge_ms += self._charge_merge(spec, params)
        total_ms = (time.perf_counter() - started) * 1000.0
        return total_ms, per_device_ms, merge_ms, merged, transfer_ms

    def _charge_transfer(
        self, spec: TaskSpec, params: DecisionParams, slot: int, begin: int, end: int
    ) -> None:
        """Sleep for the modelled host-to-device time of this device's share."""
        if self._snapshot is None:
            return
        dev = self._snapshot.device(params.selected_gpus[slot])
        extent = max(1, spec.split_extent)
        share = (end - begin) / extent
        divisible = max(0, spec.input_bytes - spec.replicated_bytes)
        nbytes = share * divisible + (spec.replicated_bytes if params.n_devices > 1 else 0)
        seconds = nbytes / max(1e8, dev.h2d_gbps * 1e9)
        if seconds > 0:
            time.sleep(seconds)

    def _charge_merge(self, spec: TaskSpec, params: DecisionParams) -> float:
        if self._snapshot is None:
            return 0.0
        n = params.n_devices
        if params.comm_path is CommPath.HOST_STAGED:
            gbps = min(
                self._snapshot.device(g).d2h_gbps for g in params.selected_gpus
            )
        else:
            gbps = max(0.1, self._snapshot.interconnect.min_bandwidth(params.selected_gpus))
        moved = spec.output_bytes * (2.0 if spec.implied_merge.is_reduction else 1.0) * (n - 1) / n
        seconds = moved / max(1e8, gbps * 1e9)
        time.sleep(seconds)
        return seconds * 1000.0

    def _memory_check(self, spec: TaskSpec, params: DecisionParams) -> ExecutionMetrics | None:
        """Refuse configurations that would not fit, the way a GPU would.

        Without this the CPU backend would happily run a configuration the real
        machine cannot, and the agent would learn a policy that fails the moment
        it meets hardware.
        """
        extent = max(1, spec.split_extent) if spec.divisible else 1
        n = params.n_devices
        shares = params.realised_shares(extent) if spec.divisible and n > 1 else np.array([1.0] * n)
        divisible = max(0, spec.input_bytes - spec.replicated_bytes)
        for g, share in zip(params.selected_gpus, shares):
            dev = self._snapshot.device(g)
            if n == 1:
                need = spec.memory_bytes
            else:
                out = (
                    spec.output_bytes if spec.implied_merge.is_reduction
                    else int(float(share) * spec.output_bytes)
                )
                need = int(float(share) * divisible + spec.replicated_bytes + out)
            if need > dev.free_mem_bytes * 0.90:
                return ExecutionMetrics.failure(
                    f"GPU{g} would need {need/1e9:.2f} GB of {dev.free_mem_bytes/1e9:.2f} GB free",
                    oom=True,
                    selected_gpus=list(params.selected_gpus),
                    backend=self.name,
                    config_hash=params.config_hash,
                    policy_source=params.source,
                    task_name=spec.name,
                )
        return None

    def _per_device_bytes(
        self, spec: TaskSpec, params: DecisionParams, ranges: Sequence[tuple[int, int]]
    ) -> list[int]:
        extent = max(1, spec.split_extent)
        divisible = max(0, spec.input_bytes - spec.replicated_bytes)
        return [
            int((end - begin) / extent * divisible + spec.replicated_bytes)
            for begin, end in ranges
        ]

    def _buffers(self, spec: TaskSpec, workload, seed: int):
        key = (spec.name, spec.kind.value, spec.dtype.value, tuple(sorted(spec.dims.items())), seed)
        if key not in self._buffer_cache:
            if len(self._buffer_cache) > 8:
                self._buffer_cache.clear()
                self._reference_cache.clear()
            self._buffer_cache[key] = workload.make_buffers(
                spec, np.random.default_rng(seed)
            )
        return self._buffer_cache[key]

    def _reference(self, spec: TaskSpec, workload, buffers, seed: int) -> np.ndarray:
        key = (spec.name, spec.kind.value, spec.dtype.value,
               tuple(sorted(spec.dims.items())), seed, "ref")
        if key not in self._reference_cache:
            self._reference_cache[key] = workload.reference(spec, buffers)
        return self._reference_cache[key]

    def _baseline_ms(self, spec: TaskSpec, workload, buffers, request) -> float:
        """Time the best single device would take -- the speedup denominator.

        Measured by actually running the task on one worker, once, and cached per
        task.  Estimating it instead would put a modelled number in the
        denominator of a measured speedup.
        """
        key = (spec.name, "baseline")
        cached = self._buffer_cache.get(key)
        if cached is not None:
            return float(cached)
        extent = max(1, spec.split_extent) if spec.divisible else 1
        started = time.perf_counter()
        workload.compute_slice(spec, buffers, 0, extent)
        elapsed = (time.perf_counter() - started) * 1000.0
        self._buffer_cache[key] = elapsed
        return elapsed

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self._buffer_cache.clear()
        self._reference_cache.clear()
