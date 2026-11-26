"""The execution-time model -- Eq. (1), fully written out.

The proposal states completion time as

    T_exec = max_i [ w_i W / theta_i(T) + w_i D / beta_0i ] + T_merge + T_sync

and observes two consequences: because the outer operator is a maximum, any share
vector that leaves devices finishing at different times is improvable; and
because ``T_merge`` and ``T_sync`` grow with the participant count while the
compute term shrinks, there is an optimal number of participants.

This module makes that equation executable, adding the terms Eq. (1) abbreviates
because each one changes the optimum:

* **Replicated input.**  A matmul split along M gives every device the whole of
  B.  Transfer therefore does not fall as 1/M, and this term alone is often what
  makes a fourth device unprofitable.
* **Chunked overlap.**  With ``chunk_size = k > 1``, transfer and compute overlap
  so the device pays ``max(compute, transfer) + one chunk of the other`` rather
  than their sum -- at the price of ``k`` kernel launches.
* **Halo exchange.**  A stencil split along H makes each interior device exchange
  ``halo`` rows per step with each neighbour, over the chosen comm path.
* **Merge by path.**  A sum-merge over NVLink and the same merge staged through
  host memory differ by an order of magnitude, which is why the comm path is part
  of the action and not an implementation detail.
* **Small-share and ragged-tile penalties.**  A device given 3% of the work does
  not achieve its measured throughput, because the launch under-fills it.
* **Memory failure.**  A configuration whose per-device footprint exceeds free
  memory returns an OOM outcome rather than a time, so the reward can penalise it
  and the mask can make it unreachable.

Every term is priced from *measured* quantities where the machine has been
characterised (``theta_i(T)`` from the characterisation sweep, ``beta_ij`` from
the topology probe) and from calibratable constants otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Sequence

import numpy as np

from gpuhive.core import (
    CommPath,
    DecisionParams,
    ExecutionMetrics,
    ExecutionMode,
    KernelClass,
    Merge,
    SystemState,
    TaskDescriptor,
    get_logger,
)
from gpuhive.costmodel.params import DEFAULT_PARAMS, CostParams

log = get_logger("gpuhive.costmodel.model")


@dataclass
class CostBreakdown:
    """Per-term decomposition of a predicted execution time.

    Returned alongside the total so that a configuration can be *explained* --
    which term dominates is the difference between "this split is unbalanced" and
    "this split is fine but the merge path is wrong", and the evaluation needs
    to be able to say which.
    """

    total_ms: float
    per_device_ms: list[float] = field(default_factory=list)
    compute_ms: float = 0.0
    h2d_ms: float = 0.0
    d2h_ms: float = 0.0
    comm_ms: float = 0.0
    merge_ms: float = 0.0
    sync_ms: float = 0.0
    launch_ms: float = 0.0
    dispatch_ms: float = 0.0
    bytes_h2d: int = 0
    bytes_d2h: int = 0
    bytes_p2p: int = 0
    oom: bool = False
    oom_device: int = -1
    infeasible_reason: str = ""

    @property
    def critical_device(self) -> int:
        return int(np.argmax(self.per_device_ms)) if self.per_device_ms else -1

    @property
    def idle_ms(self) -> float:
        if len(self.per_device_ms) < 2:
            return 0.0
        finish = max(self.per_device_ms)
        return float(sum(finish - t for t in self.per_device_ms))

    def to_dict(self) -> dict:
        out = asdict(self)
        out["idle_ms"] = self.idle_ms
        out["critical_device"] = self.critical_device
        return out


class CostModel:
    """Analytical execution-time model for one machine.

    Parameters
    ----------
    params:
        Calibratable constants.  Replace with a calibrated set from
        :mod:`gpuhive.costmodel.calibrate` before reporting any number derived
        from the model.
    rng:
        Source of the multiplicative timing noise.  Pass a seeded generator for
        reproducible pretraining.
    """

    def __init__(self, params: CostParams | None = None, rng: np.random.Generator | None = None):
        self.params = params or DEFAULT_PARAMS
        self.rng = rng if rng is not None else np.random.default_rng(0)

    # ------------------------------------------------------------ public API
    def predict(
        self,
        state: SystemState,
        params: DecisionParams,
        *,
        noise: bool = True,
        cache_hit: bool = True,
    ) -> CostBreakdown:
        """Predicted breakdown of executing *params* on *state*.

        ``cache_hit=False`` prices the LLM call and the ``nvcc`` invocation, so a
        policy that thrashes the code cache by emitting a never-repeating
        configuration is charged for it.
        """
        task = state.task
        cp = self.params
        selected = params.selected_gpus
        devices = [state.snapshot.device(g) for g in selected]

        # Shares as the hardware will actually realise them, after integer
        # partitioning -- not the ideal real-valued vector.
        extent = max(1, task.split_extent) if task.divisible else 1
        shares = (
            params.realised_shares(extent) if task.divisible and len(selected) > 1
            else np.array([1.0] * len(selected)) / len(selected)
        )
        if len(selected) == 1:
            shares = np.array([1.0])

        n = len(selected)
        multi = n > 1

        # ---- memory feasibility -----------------------------------------
        footprints = [self._device_footprint(task, float(s), n) for s in shares]
        for dev, need in zip(devices, footprints):
            if need > dev.free_mem_bytes * (1.0 - cp.oom_reserve):
                return CostBreakdown(
                    total_ms=float("inf"),
                    oom=True,
                    oom_device=dev.index,
                    infeasible_reason=(
                        f"GPU{dev.index} needs {need/1e9:.2f} GB but has "
                        f"{dev.free_mem_bytes/1e9:.2f} GB free"
                    ),
                    per_device_ms=[],
                )

        # ---- per-device compute and input transfer ----------------------
        per_device: list[float] = []
        compute_terms: list[float] = []
        h2d_terms: list[float] = []
        remote_indices: list[int] = []
        bytes_h2d = 0
        chunks = max(1, params.chunk_size)

        divisible_bytes = max(0, task.data_bytes - task.replicated_bytes)
        for idx, (dev, share) in enumerate(zip(devices, shares)):
            share = float(share)
            theta = dev.effective_throughput(
                task.kernel_class,
                apply_load="occupancy" not in state.ablate,
            )
            # Occupancy is decided by the size of one *launch*, not by the size
            # of the device's total share: chunking into k pieces means each
            # launch covers share/k of the domain.  Without this the model would
            # report chunking as almost free and the pretrained policy would
            # arrive at the hardware convinced that chunk_size=16 is always
            # right, which is exactly the tuning error the runtime exists to
            # avoid making on the programmer's behalf.
            launch_share = share / chunks if chunks > 1 else share
            theta *= self._share_efficiency(launch_share, n if n > 1 else 2 if chunks > 1 else 1)
            compute_ms = 1000.0 * (share * task.work) / max(1.0, theta)
            compute_ms *= 1.0 + cp.ragged_tile_penalty * self._raggedness(
                share, extent, params.block_size
            )

            in_bytes = share * divisible_bytes + (task.replicated_bytes if multi else 0)
            if not multi:
                in_bytes = task.data_bytes
            h2d_gbps = max(0.1, dev.h2d_gbps) * cp.h2d_efficiency
            h2d_ms = 1000.0 * in_bytes / (h2d_gbps * 1e9)
            bytes_h2d += int(in_bytes)

            launch_ms = cp.kernel_launch_ms * chunks * max(1, task.iterations if
                                                           task.kernel_class is KernelClass.STENCIL
                                                           else 1)
            setup_ms = cp.stream_setup_ms

            if params.execution_mode is ExecutionMode.HYBRID_CHUNKED and chunks > 1:
                # Overlapped: the device pays the larger of the two pipelines plus
                # one chunk of the smaller to fill and drain it.
                device_ms = (
                    max(compute_ms, h2d_ms)
                    + min(compute_ms, h2d_ms) / chunks
                    + launch_ms
                    + setup_ms
                )
            else:
                device_ms = compute_ms + h2d_ms + launch_ms + setup_ms

            compute_terms.append(compute_ms)
            h2d_terms.append(h2d_ms)
            per_device.append(device_ms)
            if dev.node_id > 0 and dev.h2d_gbps < 5.0:
                remote_indices.append(idx)

        # Remote nodes over TCP/LAN share the coordinator's single NIC egress,
        # so concurrent remote H2D transfers serialize on wire bandwidth.
        effective_h2d_ms = max(h2d_terms) if h2d_terms else 0.0
        if len(remote_indices) >= 2:
            remote_h2d_sum = sum(h2d_terms[i] for i in remote_indices)
            effective_h2d_ms = max(effective_h2d_ms, remote_h2d_sum)
            remote_comp_max = max(compute_terms[i] for i in remote_indices)
            remote_extra = max(
                per_device[i] - (
                    max(compute_terms[i], h2d_terms[i]) + min(compute_terms[i], h2d_terms[i]) / chunks
                    if params.execution_mode is ExecutionMode.HYBRID_CHUNKED and chunks > 1
                    else compute_terms[i] + h2d_terms[i]
                )
                for i in remote_indices
            )
            if params.execution_mode is ExecutionMode.HYBRID_CHUNKED and chunks > 1:
                remote_group_ms = (
                    max(remote_comp_max, remote_h2d_sum)
                    + min(remote_comp_max, remote_h2d_sum) / chunks
                    + remote_extra
                )
            else:
                remote_group_ms = remote_comp_max + remote_h2d_sum + remote_extra
            max_remote_dev = max(per_device[i] for i in remote_indices)
            if remote_group_ms > max_remote_dev > 1e-9:
                scale = remote_group_ms / max_remote_dev
                for i in remote_indices:
                    per_device[i] *= scale

        # ---- output transfer, merge, communication ----------------------
        d2h_ms, bytes_d2h = self._output_cost(task, params, state, shares)
        comm_ms, bytes_p2p = self._communication_cost(task, params, state, shares)
        merge_ms = self._merge_cost(task, params, state, shares)

        sync_ms = 0.0
        if multi:
            sync_ms = cp.device_sync_ms * n + cp.context_switch_ms * n
            if params.comm_path is CommPath.NCCL_COLLECTIVE:
                sync_ms += cp.nccl_init_ms * cp.nccl_amortised_fraction
        remote_nodes = sum(1 for dev in devices if dev.node_id > 0)
        if remote_nodes > 0:
            rpc_lat_us = max(
                (
                    state.interconnect.latency(0, g)
                    for g in selected
                    if g != 0 and 0 in state.device_ids
                ),
                default=2000.0,
            )
            sync_ms += max(1.5, float(rpc_lat_us) / 1000.0)

        dispatch_ms = cp.dispatch_ms + cp.cache_lookup_ms
        if cache_hit:
            dispatch_ms += cp.hash_verify_ms
        else:
            dispatch_ms += cp.codegen_ms + cp.compile_ms
        dispatch_ms += cp.validation_ms

        total = max(per_device) + comm_ms + merge_ms + d2h_ms + sync_ms + dispatch_ms

        if noise and cp.noise_sigma > 0:
            factor = float(self.rng.lognormal(0.0, cp.noise_sigma))
            total *= factor
            per_device = [t * factor for t in per_device]

        return CostBreakdown(
            total_ms=float(total),
            per_device_ms=[float(t) for t in per_device],
            compute_ms=float(sum(compute_terms)),
            h2d_ms=float(effective_h2d_ms),
            d2h_ms=float(d2h_ms),
            comm_ms=float(comm_ms),
            merge_ms=float(merge_ms),
            sync_ms=float(sync_ms),
            launch_ms=float(cp.kernel_launch_ms * chunks * n),
            dispatch_ms=float(dispatch_ms),
            bytes_h2d=int(bytes_h2d),
            bytes_d2h=int(bytes_d2h),
            bytes_p2p=int(bytes_p2p),
        )

    def predict_ms(self, state: SystemState, params: DecisionParams, **kwargs) -> float:
        return self.predict(state, params, **kwargs).total_ms

    def best_single_device_ms(
        self, state: SystemState, *, noise: bool = False, cache_hit: bool = True
    ) -> tuple[int, float]:
        """Time and identity of the fastest single device -- the speedup denominator.

        Every device that can hold the task is tried, not just the one with the
        highest nominal capability, because on a memory-bound kernel the nominal
        ranking is wrong (that is the whole point).

        ``cache_hit`` must match the run this will be divided into. On a miss
        ``predict`` charges the generation and compile time to ``total_ms``, and
        this denominator was hardcoded to assume a hit -- so with code
        generation enabled and a cold cache the numerator carried a six-second
        charge the denominator did not, and the speedup read 0.00 for a
        configuration that was perfectly good. A single-device baseline would
        need its own kernel generated too, so charging both is the consistent
        convention; charging one is a ratio between two different quantities.
        """
        best_ms = float("inf")
        best_dev = -1
        for dev in state.snapshot.devices:
            if not dev.available:
                continue
            candidate = DecisionParams.single_device(dev.index, source="reference")
            breakdown = self.predict(state, candidate, noise=noise, cache_hit=cache_hit)
            if breakdown.oom:
                continue
            if breakdown.total_ms < best_ms:
                best_ms = breakdown.total_ms
                best_dev = dev.index
        return best_dev, best_ms

    def to_metrics(
        self,
        state: SystemState,
        params: DecisionParams,
        breakdown: CostBreakdown,
        *,
        baseline_ms: float | None = None,
        cache_hit: bool = True,
    ) -> ExecutionMetrics:
        """Convert a prediction into the same record a real execution produces.

        This is what lets the RL environment, the baselines and the evaluation
        harness be written once and run against either the model or the hardware.
        """
        if breakdown.oom:
            return ExecutionMetrics.failure(
                breakdown.infeasible_reason,
                oom=True,
                selected_gpus=list(params.selected_gpus),
                backend="costmodel",
                config_hash=params.config_hash,
                policy_source=params.source,
                task_name=state.task.name,
                baseline_single_ms=baseline_ms or 0.0,
            )
        if baseline_ms is None:
            _, baseline_ms = self.best_single_device_ms(state, cache_hit=cache_hit)
        return ExecutionMetrics(
            total_ms=breakdown.total_ms,
            compute_ms=breakdown.compute_ms,
            h2d_ms=breakdown.h2d_ms,
            d2h_ms=breakdown.d2h_ms,
            comm_ms=breakdown.comm_ms,
            merge_ms=breakdown.merge_ms,
            sync_ms=breakdown.sync_ms,
            launch_overhead_ms=breakdown.launch_ms,
            per_device_ms=list(breakdown.per_device_ms),
            per_device_bytes=[],
            selected_gpus=list(params.selected_gpus),
            bytes_h2d=breakdown.bytes_h2d,
            bytes_d2h=breakdown.bytes_d2h,
            bytes_p2p=breakdown.bytes_p2p,
            baseline_single_ms=float(baseline_ms),
            decision_ms=params.decision_latency_ms,
            codegen_ms=0.0 if cache_hit else self.params.codegen_ms,
            compile_ms=0.0 if cache_hit else self.params.compile_ms,
            validation_ms=self.params.validation_ms,
            cache_hit=cache_hit,
            fallback_used=params.fallback_used,
            backend="costmodel",
            config_hash=params.config_hash,
            policy_source=params.source,
            task_name=state.task.name,
            correct=True,
        )

    # ------------------------------------------------------------- internals
    def _device_footprint(self, task: TaskDescriptor, share: float, n_devices: int) -> int:
        """Bytes one device must hold for its share.

        Replicated inputs are held in full by every participant; the divisible
        part is held in proportion.  For a reduction merge every device also
        holds a full-size output partial, which is the reason a K-split matmul
        can be *more* memory-hungry per device than the single-device case.
        """
        if n_devices == 1:
            return int(task.memory_bytes)
        divisible_in = max(0, task.data_bytes - task.replicated_bytes)
        out = (
            task.output_bytes
            if task.merge.is_reduction
            else int(share * task.output_bytes)
        )
        halo = 0
        if task.halo > 0 and task.split_extent > 0:
            row_bytes = task.data_bytes / max(1, task.split_extent)
            halo = int(2 * task.halo * row_bytes)
        return int(share * divisible_in + task.replicated_bytes + out + halo)

    def _share_efficiency(self, share: float, n_devices: int) -> float:
        """Throughput retention for a device given *share* of the work.

        A device handed a sliver cannot fill its SMs for long enough to reach its
        measured asymptotic rate.  Without this term the model would happily
        recommend recruiting eight devices for a tiny task and the pretrained
        policy would carry that error onto the hardware.
        """
        cp = self.params
        if n_devices == 1:
            return 1.0
        if share >= cp.small_share_threshold:
            return 1.0
        ratio = share / max(1e-9, cp.small_share_threshold)
        return float(cp.small_share_penalty + (1.0 - cp.small_share_penalty) * ratio)

    def _raggedness(self, share: float, extent: int, block_size: int) -> float:
        """How badly this share's row count fails to tile the block size, in [0, 1]."""
        rows = max(1.0, share * extent)
        remainder = rows % block_size
        if remainder == 0:
            return 0.0
        return float(min(1.0, (block_size - remainder) / max(1.0, rows)))

    def _link_bandwidth(self, state: SystemState, params: DecisionParams) -> float:
        """Effective GB/s for the chosen comm path over the chosen subset."""
        cp = self.params
        selected = params.selected_gpus
        if len(selected) < 2:
            return float("inf")
        path = params.comm_path
        if path is CommPath.HOST_STAGED:
            worst_h2d = min(
                max(0.1, state.snapshot.device(g).h2d_gbps) for g in selected
            )
            return worst_h2d * cp.host_staged_efficiency
        raw = state.interconnect.min_bandwidth(selected)
        if not math.isfinite(raw) or raw <= 0:
            worst_h2d = min(
                max(0.1, state.snapshot.device(g).h2d_gbps) for g in selected
            )
            return worst_h2d * cp.host_staged_efficiency
        efficiency = cp.p2p_efficiency if path.is_p2p else cp.nccl_efficiency
        return raw * efficiency

    def _output_cost(
        self, task: TaskDescriptor, params: DecisionParams,
        state: SystemState, shares: np.ndarray,
    ) -> tuple[float, int]:
        """Cost of returning the result to host memory.

        The shape of this term depends on the merge, and getting it wrong changes
        which configurations look good:

        * **Concatenation, host-staged.**  Each device owns a disjoint slice of
          the output and copies *its own slice* straight to host memory on its
          own stream.  The copies proceed concurrently, so the cost is the
          slowest single copy, not their sum.
        * **Concatenation, peer path.**  The generated code gathers slices onto a
          root device first, so the host then sees one full-size copy from one
          device.  For a concat merge that is usually a pessimisation, which is
          why the comm path is a real decision even when nothing is reduced.
        * **Reduction.**  After the collective only the root holds the result, so
          one full-size copy from one device.
        """
        selected = params.selected_gpus
        cp = self.params
        if len(selected) == 1:
            dev = state.snapshot.device(selected[0])
            gbps = max(0.1, dev.d2h_gbps) * cp.h2d_efficiency
            return 1000.0 * task.output_bytes / (gbps * 1e9), int(task.output_bytes)

        if not task.merge.is_reduction and params.comm_path is CommPath.HOST_STAGED:
            local_worst = 0.0
            remote_sum = 0.0
            for g, share in zip(selected, shares):
                dev = state.snapshot.device(g)
                gbps = max(0.1, dev.d2h_gbps) * cp.h2d_efficiency
                t_ms = 1000.0 * float(share) * task.output_bytes / (gbps * 1e9)
                if dev.node_id > 0 and dev.d2h_gbps < 5.0:
                    remote_sum += t_ms
                else:
                    local_worst = max(local_worst, t_ms)
            return max(local_worst, remote_sum), int(task.output_bytes)

        root = state.snapshot.device(selected[0])
        gbps = max(0.1, root.d2h_gbps) * cp.h2d_efficiency
        return 1000.0 * task.output_bytes / (gbps * 1e9), int(task.output_bytes)

    def _communication_cost(
        self, task: TaskDescriptor, params: DecisionParams,
        state: SystemState, shares: np.ndarray,
    ) -> tuple[float, int]:
        """Halo exchange during execution -- stencils only."""
        selected = params.selected_gpus
        if len(selected) < 2 or task.halo <= 0 or task.split_extent <= 0:
            return 0.0, 0
        cp = self.params
        row_bytes = task.data_bytes / max(1, task.split_extent)
        # Each interior boundary exchanges `halo` rows in both directions.
        boundaries = len(selected) - 1
        per_step_bytes = 2.0 * boundaries * task.halo * row_bytes
        steps = max(1, task.iterations) * cp.halo_rounds_per_step
        total_bytes = per_step_bytes * steps
        gbps = self._link_bandwidth(state, params)
        latency_ms = (
            cp.collective_latency_us * boundaries * steps / 1000.0
        )
        return 1000.0 * total_bytes / (gbps * 1e9) + latency_ms, int(total_bytes)

    def _merge_cost(
        self, task: TaskDescriptor, params: DecisionParams,
        state: SystemState, shares: np.ndarray,
    ) -> float:
        """``T_merge`` of Eq. (1), priced by merge semantics and comm path.

        A **reduction** merge moves full-size partials and does arithmetic on
        them; over a ring allreduce that is ``2(n-1)/n`` times the output volume.
        This is why a K-split matmul across four devices can spend more on the
        merge than it saves on compute -- and why the agent must be able to
        prefer an M-split, or fewer devices, or one device.

        A **concatenation** merge over the host path costs nothing beyond the
        per-device copies already priced in :meth:`_output_cost`; over a peer
        path it costs a gather onto the root.  The asymmetry is real and the
        policy is expected to exploit it.
        """
        selected = params.selected_gpus
        n = len(selected)
        if n < 2:
            return 0.0
        cp = self.params
        latency_ms = cp.collective_latency_us * (n - 1) / 1000.0
        out_bytes = float(task.output_bytes)

        if not task.merge.is_reduction:
            if params.comm_path is CommPath.HOST_STAGED:
                return float(latency_ms)
            gbps = self._link_bandwidth(state, params)
            moved = out_bytes * (n - 1) / n
            return float(1000.0 * moved / (gbps * 1e9) + latency_ms)

        gbps = self._link_bandwidth(state, params)
        moved = out_bytes * 2.0 * (n - 1) / n           # ring allreduce volume
        transfer_ms = 1000.0 * moved / (gbps * 1e9)
        mean_theta = float(np.mean([
            state.snapshot.device(g).effective_throughput(task.kernel_class)
            for g in selected
        ]))
        arithmetic_ms = 1000.0 * moved * cp.merge_flops_per_byte / max(1.0, mean_theta)
        return float(transfer_ms + arithmetic_ms + latency_ms)
