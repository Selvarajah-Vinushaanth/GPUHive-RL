"""Device profiles for building synthetic but realistic machines.

These are published specifications, used for two legitimate purposes:

1. **Development without hardware.**  The whole framework -- agent, code
   generation, validation, evaluation harness -- runs against a simulated machine
   assembled from these profiles.  This is what makes the project's schedule
   possible when the departmental server has one GPU today and two later.
2. **Induced heterogeneity.**  Sec. 3.9.1 requires that where only identical
   devices are available, heterogeneity be induced reproducibly and that genuine
   and induced settings be reported separately.  A profile carries a
   ``clock_scale`` so the same physical card can be presented as a slower one.

Nothing here is used when real NVML telemetry is available, except the class
label and the peak-throughput fallback for devices the characteriser has not yet
measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from gpuhive.core import (
    DeviceClass,
    DeviceState,
    InterconnectMatrix,
    KernelClass,
    SystemSnapshot,
)


_M = KernelClass.MATMUL.value
_C = KernelClass.CONV2D.value
_S = KernelClass.STENCIL.value
_R = KernelClass.REDUCE.value
_B = KernelClass.BATCHED_INFER.value
_X = KernelClass.CUSTOM.value


#: Roofline arithmetic intensity of each workload class, in FLOPs per byte of
#: **DRAM traffic** -- counting every re-read of a tile during execution.
#:
#: Not to be confused with :attr:`gpuhive.core.TaskSpec.arithmetic_intensity`,
#: which is FLOPs per byte of *input data* and answers a different question (how
#: much compute each transferred byte buys).  For a tiled GEMM the two differ by
#: more than an order of magnitude.  This one is used for exactly one purpose:
#: placing a kernel on a device's roofline to derive ``theta_i(T)``.
#:
#: It is a property of the *kernel*, not of the device, which is exactly why one
#: capability scalar per device cannot rank devices correctly: a matmul at AI=64
#: is limited by arithmetic throughput while a 5-point stencil at AI=0.6 is
#: limited by memory bandwidth, and the two orderings differ.
CLASS_INTENSITY: dict[str, float] = {
    _M: 64.0,    # tiled GEMM, large tiles, high reuse
    _C: 25.0,    # implicit-GEMM convolution
    _S: 0.60,    # 5-point stencil in fp32: ~2 FLOP per element touched
    _R: 0.25,    # 1 FLOP per 4-byte element read
    _B: 16.0,    # batched GEMM with a modest batch
    _X: 4.0,     # unclassified kernel: assume mildly memory-bound
}


@dataclass(frozen=True)
class DeviceProfile:
    """Nominal specification of one GPU model.

    Throughput is derived by a **roofline**, not asserted:

        theta_i(T) = min( P_i * e_i(T),  beta_mem_i * I(T) )

    where ``P_i`` is peak arithmetic throughput, ``e_i(T)`` the fraction of it
    this architecture reaches when compute-bound on kernel class *T*,
    ``beta_mem_i`` the device's achievable DRAM bandwidth and ``I(T)`` the
    kernel's arithmetic intensity from :data:`CLASS_INTENSITY`.

    The consequence is the point of the whole exercise.  An RTX 3090 has 1.8x
    the fp32 peak of an A100-40 but 0.6x its memory bandwidth, so it wins on
    matmul and loses on stencil and reduction.  No single "capability" number
    orders those two devices correctly for both kernels, which is why the
    capability-proportional baseline must lose to a policy that learns
    theta_i(T) from measurement (Sec. 1.2).
    """

    name: str
    device_class: DeviceClass
    sm_count: int
    clock_mhz: float
    total_mem_gb: float
    peak_tflops_fp32: float
    mem_bandwidth_gbps: float
    compute_capability: tuple[int, int]
    #: Fraction of peak reached when *compute*-bound, per kernel class.
    compute_efficiency: Mapping[str, float]
    #: Fraction of nominal DRAM bandwidth a streaming kernel actually achieves.
    mem_efficiency: float = 0.82
    #: Multiplier on fp32 peak for fp16/bf16 (tensor cores where present).
    fp16_speedup: float = 2.0

    def throughput_table(self, dtype_scale: float = 1.0) -> dict[str, float]:
        """``theta_i(T)`` per kernel class, in FLOP/s, from the roofline."""
        peak = self.peak_tflops_fp32 * 1e12 * dtype_scale
        stream = self.mem_bandwidth_gbps * 1e9 * self.mem_efficiency
        table: dict[str, float] = {}
        for kclass, intensity in CLASS_INTENSITY.items():
            table[kclass] = float(
                min(peak * self.compute_efficiency.get(kclass, 0.5), stream * intensity)
            )
        table["default"] = float(np.exp(np.mean(np.log(list(table.values())))))
        return table

    @property
    def efficiency(self) -> dict[str, float]:
        """Achieved fraction of peak per class -- derived, and reportable."""
        peak = self.peak_tflops_fp32 * 1e12
        return {k: v / peak for k, v in self.throughput_table().items() if k != "default"}

    def to_device_state(
        self,
        index: int,
        *,
        node_id: int = 0,
        clock_scale: float = 1.0,
        utilisation: float = 0.0,
        free_fraction: float = 0.92,
        h2d_gbps: float = 12.0,
        d2h_gbps: float = 12.0,
        resident_procs: int = 0,
    ) -> DeviceState:
        """Instantiate a live-looking :class:`DeviceState` from this profile.

        ``clock_scale`` below 1.0 models the per-device clock locking of
        Sec. 3.9.1: the card is genuinely slower, its telemetry says so, and the
        induced setting is reported as induced.  Note that clock locking scales
        arithmetic and memory throughput together, so it does *not* change which
        kernel each device is relatively good at.  Induced heterogeneity is
        therefore a weaker test than genuine heterogeneity, and the evaluation
        reports the two separately for exactly that reason.
        """
        total = int(self.total_mem_gb * (1 << 30))
        scaled = scale_profile(self, clock_scale)
        return DeviceState(
            index=index,
            name=self.name if clock_scale >= 0.999 else f"{self.name} @{clock_scale:.2f}x",
            uuid=f"GPU-SIM-{index:04d}",
            device_class=self.device_class,
            node_id=node_id,
            sm_count=self.sm_count,
            clock_mhz=self.clock_mhz * clock_scale,
            total_mem_bytes=total,
            peak_tflops=self.peak_tflops_fp32 * clock_scale,
            mem_bandwidth_gbps=self.mem_bandwidth_gbps * clock_scale,
            compute_capability=self.compute_capability,
            throughput_hint=scaled.throughput_table(),
            h2d_gbps=h2d_gbps,
            d2h_gbps=d2h_gbps,
            utilisation=utilisation,
            free_mem_bytes=int(total * free_fraction),
            temperature_c=40.0 + 30.0 * utilisation,
            power_watts=80.0 + 200.0 * utilisation,
            power_limit_watts=350.0,
            resident_procs=resident_procs,
            clock_throttled=clock_scale < 0.999,
            available=True,
        )


def scale_profile(profile: "DeviceProfile", scale: float) -> "DeviceProfile":
    """A copy of *profile* with both roofline ceilings scaled by *scale*."""
    if scale >= 0.999:
        return profile
    return DeviceProfile(
        name=profile.name,
        device_class=profile.device_class,
        sm_count=profile.sm_count,
        clock_mhz=profile.clock_mhz * scale,
        total_mem_gb=profile.total_mem_gb,
        peak_tflops_fp32=profile.peak_tflops_fp32 * scale,
        mem_bandwidth_gbps=profile.mem_bandwidth_gbps * scale,
        compute_capability=profile.compute_capability,
        compute_efficiency=profile.compute_efficiency,
        mem_efficiency=profile.mem_efficiency,
        fp16_speedup=profile.fp16_speedup,
    )


#: A deliberately heterogeneous catalogue.  Published fp32 peak and DRAM
#: bandwidth figures; ``compute_efficiency`` is the achievable fraction of peak
#: for a well-written kernel of each class on that architecture.
DEVICE_PROFILES: dict[str, DeviceProfile] = {
    "a100-40": DeviceProfile(
        name="NVIDIA A100-PCIE-40GB", device_class=DeviceClass.DATACENTER,
        sm_count=108, clock_mhz=1410, total_mem_gb=40.0,
        peak_tflops_fp32=19.5, mem_bandwidth_gbps=1555.0, compute_capability=(8, 0),
        compute_efficiency={_M: 0.88, _C: 0.72, _S: 0.60, _R: 0.55, _B: 0.68, _X: 0.50},
        mem_efficiency=0.85, fp16_speedup=8.0,
    ),
    "v100-16": DeviceProfile(
        name="Tesla V100-PCIE-16GB", device_class=DeviceClass.DATACENTER,
        sm_count=80, clock_mhz=1380, total_mem_gb=16.0,
        peak_tflops_fp32=14.0, mem_bandwidth_gbps=900.0, compute_capability=(7, 0),
        compute_efficiency={_M: 0.85, _C: 0.70, _S: 0.58, _R: 0.52, _B: 0.66, _X: 0.48},
        mem_efficiency=0.83, fp16_speedup=8.0,
    ),
    "rtx4090": DeviceProfile(
        name="NVIDIA GeForce RTX 4090", device_class=DeviceClass.CONSUMER,
        sm_count=128, clock_mhz=2520, total_mem_gb=24.0,
        peak_tflops_fp32=82.6, mem_bandwidth_gbps=1008.0, compute_capability=(8, 9),
        # Enormous fp32 peak behind ~2/3 of an A100's bandwidth: dominates
        # matmul, falls behind the A100 on anything memory-bound.
        compute_efficiency={_M: 0.52, _C: 0.42, _S: 0.40, _R: 0.35, _B: 0.40, _X: 0.30},
        mem_efficiency=0.80, fp16_speedup=2.0,
    ),
    "rtx4070tisuper": DeviceProfile(
        name="NVIDIA GeForce RTX 4070 Ti SUPER", device_class=DeviceClass.CONSUMER,
        sm_count=66, clock_mhz=2610, total_mem_gb=16.0,
        peak_tflops_fp32=66.0, mem_bandwidth_gbps=672.0, compute_capability=(8, 9),
        # The departmental server's card. Same Ada SM as the 4090 -- so the same
        # compute efficiencies -- behind two thirds of its bandwidth and a
        # quarter of an A100's. That ratio is why it is a good matmul device and
        # a poor stencil one, and why a single-card measurement here does not
        # generalise to a memory-bound kernel on a datacentre part.
        compute_efficiency={_M: 0.52, _C: 0.42, _S: 0.40, _R: 0.35, _B: 0.40, _X: 0.30},
        mem_efficiency=0.80, fp16_speedup=2.0,
    ),
    "rtx3090": DeviceProfile(
        name="NVIDIA GeForce RTX 3090", device_class=DeviceClass.CONSUMER,
        sm_count=82, clock_mhz=1695, total_mem_gb=24.0,
        peak_tflops_fp32=35.6, mem_bandwidth_gbps=936.0, compute_capability=(8, 6),
        compute_efficiency={_M: 0.60, _C: 0.48, _S: 0.45, _R: 0.40, _B: 0.46, _X: 0.35},
        mem_efficiency=0.80, fp16_speedup=2.0,
    ),
    "rtx3080": DeviceProfile(
        name="NVIDIA GeForce RTX 3080", device_class=DeviceClass.CONSUMER,
        sm_count=68, clock_mhz=1710, total_mem_gb=10.0,
        peak_tflops_fp32=29.8, mem_bandwidth_gbps=760.0, compute_capability=(8, 6),
        compute_efficiency={_M: 0.59, _C: 0.47, _S: 0.45, _R: 0.40, _B: 0.45, _X: 0.34},
        mem_efficiency=0.80, fp16_speedup=2.0,
    ),
    "rtx2080ti": DeviceProfile(
        name="NVIDIA GeForce RTX 2080 Ti", device_class=DeviceClass.CONSUMER,
        sm_count=68, clock_mhz=1545, total_mem_gb=11.0,
        peak_tflops_fp32=13.4, mem_bandwidth_gbps=616.0, compute_capability=(7, 5),
        compute_efficiency={_M: 0.66, _C: 0.53, _S: 0.48, _R: 0.42, _B: 0.50, _X: 0.38},
        mem_efficiency=0.78, fp16_speedup=2.0,
    ),
    "t4": DeviceProfile(
        name="Tesla T4", device_class=DeviceClass.DATACENTER,
        sm_count=40, clock_mhz=1590, total_mem_gb=16.0,
        peak_tflops_fp32=8.1, mem_bandwidth_gbps=320.0, compute_capability=(7, 5),
        compute_efficiency={_M: 0.70, _C: 0.56, _S: 0.50, _R: 0.45, _B: 0.54, _X: 0.40},
        mem_efficiency=0.76, fp16_speedup=8.0,
    ),
    "gtx1080ti": DeviceProfile(
        name="NVIDIA GeForce GTX 1080 Ti", device_class=DeviceClass.CONSUMER,
        sm_count=28, clock_mhz=1582, total_mem_gb=11.0,
        peak_tflops_fp32=11.3, mem_bandwidth_gbps=484.0, compute_capability=(6, 1),
        compute_efficiency={_M: 0.55, _C: 0.44, _S: 0.42, _R: 0.38, _B: 0.42, _X: 0.32},
        mem_efficiency=0.74, fp16_speedup=1.0,
    ),
    "l4": DeviceProfile(
        name="NVIDIA L4", device_class=DeviceClass.DATACENTER,
        sm_count=58, clock_mhz=2040, total_mem_gb=24.0,
        peak_tflops_fp32=30.3, mem_bandwidth_gbps=300.0, compute_capability=(8, 9),
        # The extreme case: Ada compute behind Turing-class bandwidth. Excellent
        # on matmul, near-useless on a stencil relative to its FLOP count. A
        # device the agent should learn to recruit selectively, by kernel.
        compute_efficiency={_M: 0.55, _C: 0.44, _S: 0.42, _R: 0.38, _B: 0.44, _X: 0.32},
        mem_efficiency=0.78, fp16_speedup=4.0,
    ),
}


def profile_names() -> list[str]:
    return sorted(DEVICE_PROFILES)


#: Named machine layouts.  ``uni-server-1gpu`` and ``uni-server-2gpu`` are the
#: project's actual deployment targets: one departmental GPU today, a second one
#: later.  Everything else exists so the policy can be trained and the evaluation
#: rehearsed before the hardware arrives.
MACHINE_PRESETS: dict[str, dict] = {
    "uni-server-1gpu": {
        # The card actually installed (csetuf08, verified 2026-09-06), not a
        # datacentre part: a consumer Ada GPU with a quarter of an A100's
        # bandwidth behind three times its fp32 peak. Simulating an A100 here
        # would flatter every memory-bound prediction the server is used to
        # check.
        "devices": [("rtx4070tisuper", 1.0, 0)],
        "link_gbps": {},
        "host_gbps": 20.0,
        "host_mem_gb": 128,
        "description": "Departmental server as it stands today: a single GPU. "
                       "Every multi-device action is masked out; the framework "
                       "still exercises decision, codegen, validation and execution.",
    },
    "uni-server-2gpu": {
        "devices": [("rtx4070tisuper", 1.0, 0), ("rtx4070tisuper", 1.0, 0)],
        "link_gbps": {(0, 1): 24.0},
        "host_gbps": 20.0,
        "host_mem_gb": 128,
        "description": "The server after the second GPU arrives: two identical "
                       "cards over PCIe. Heterogeneity must be induced by clock "
                       "locking or calibrated background load (Sec. 3.9.1).",
    },
    "uni-server-2gpu-induced": {
        "devices": [("rtx4070tisuper", 1.0, 0), ("rtx4070tisuper", 0.6, 0)],
        "link_gbps": {(0, 1): 24.0},
        "host_gbps": 20.0,
        "host_mem_gb": 128,
        "description": "Two identical cards with the second clock-locked to 60%: "
                       "the reproducible induced-heterogeneity setting.",
    },
    "hetero-4": {
        "devices": [("a100-40", 1.0, 0), ("rtx3090", 1.0, 0),
                    ("rtx2080ti", 1.0, 0), ("t4", 1.0, 0)],
        "link_gbps": {(0, 1): 50.0, (2, 3): 12.0},
        "host_gbps": 12.0,
        "host_mem_gb": 256,
        "description": "Genuinely heterogeneous four-GPU workstation with a "
                       "non-uniform fabric: GPUs 0-1 on NVLink, 2-3 on PCIe, "
                       "cross pairs host-staged. The headline evaluation setting.",
    },
    "hetero-4-nvlink": {
        "devices": [("a100-40", 1.0, 0), ("a100-40", 1.0, 0),
                    ("v100-16", 1.0, 0), ("t4", 1.0, 0)],
        "link_gbps": {(0, 1): 300.0, (0, 2): 50.0, (1, 2): 50.0},
        "host_gbps": 16.0,
        "host_mem_gb": 256,
        "description": "Mixed datacenter box: an NVLink island plus a PCIe tail.",
    },
    "homo-4": {
        "devices": [("rtx3090", 1.0, 0)] * 4,
        "link_gbps": {(i, j): 12.0 for i in range(4) for j in range(4) if i != j},
        "host_gbps": 12.0,
        "host_mem_gb": 128,
        "description": "Four identical cards. Supposition (vi) predicts the "
                       "learned policy will not beat proportional splitting here; "
                       "reporting that is a result, not a failure.",
    },
    "extreme-8": {
        "devices": [("a100-40", 1.0, 0), ("rtx4090", 1.0, 0), ("rtx3090", 1.0, 0),
                    ("rtx3080", 1.0, 0), ("v100-16", 1.0, 0), ("t4", 1.0, 0),
                    ("gtx1080ti", 1.0, 0), ("l4", 1.0, 0)],
        "link_gbps": {(0, 1): 50.0, (2, 3): 12.0, (4, 5): 12.0},
        "host_gbps": 10.0,
        "host_mem_gb": 512,
        "description": "The MAX_DEVICES corner: eight cards spanning four "
                       "generations. Stress-tests the subset choice.",
    },
    "cluster-2x2": {
        "devices": [("a100-40", 1.0, 0), ("a100-40", 1.0, 0),
                    ("rtx3090", 1.0, 1), ("rtx3090", 1.0, 1)],
        "link_gbps": {(0, 1): 50.0, (2, 3): 12.0},
        "cross_node_gbps": 2.5,
        "host_gbps": 12.0,
        "host_mem_gb": 256,
        "description": "Two networked machines, two GPUs each. Intra-node pairs "
                       "are fast; cross-node pairs go over a 25 GbE fabric, so "
                       "the topology term dominates the subset choice.",
    },
    "cluster-fleet-3node": {
        "devices": [("rtx4070tisuper", 1.0, 0), ("rtx4070tisuper", 1.0, 1),
                    ("rtx4070tisuper", 1.0, 2)],
        "link_gbps": {},
        "cross_node_gbps": 0.115,
        "host_gbps": 12.0,
        "host_mem_gb": 192,
        "description": "Three physical networked GPU machines, one RTX 4070 GPU each "
                       "(gpuhive1, gpuhive2, gpuhive3). Cross-node communication goes "
                       "over Gigabit LAN fabric (~0.115 GB/s) with TCP_NODELAY RPC.",
    },
    "laptop-none": {
        "devices": [("t4", 0.35, 0)],
        "link_gbps": {},
        "host_gbps": 6.0,
        "host_mem_gb": 16,
        "description": "Stand-in single virtual device for a developer machine "
                       "with no dedicated GPU, so the full pipeline still runs.",
    },
}


def build_profile_snapshot(
    preset: str | Sequence[str] = "hetero-4",
    *,
    utilisation: Sequence[float] | float = 0.0,
    free_fraction: Sequence[float] | float = 0.92,
    seed: int | None = None,
    clock_scales: Sequence[float] | None = None,
    clock_jitter: float = 0.0,
) -> SystemSnapshot:
    """Assemble a :class:`SystemSnapshot` from a named preset or profile list.

    Parameters
    ----------
    preset:
        A key of :data:`MACHINE_PRESETS`, or an explicit sequence of profile keys.
    utilisation:
        Background load per device, or one value for all.  This is the variable
        that separates a learned policy from any static ratio (supposition ii),
        so the training curriculum sweeps it.
    clock_scales:
        Optional per-device clock multipliers overriding the preset's, for
        induced heterogeneity.
    clock_jitter:
        Relative standard deviation of card-to-card variation.  **Zero by
        default**, and that default is deliberate: the presets are reference
        machines whose device orderings are a stated property, and a silent
        few-percent perturbation of published specifications can flip a close
        ordering from one seed to the next.  That makes a result depend on the
        seed for no analytical benefit and turns a demonstration of the
        kernel-dependent ordering (Sec. 1.2) into something that sometimes does
        not demonstrate it.  Set it explicitly to model real variation between
        nominally identical cards.
    """
    rng = np.random.default_rng(seed)
    if isinstance(preset, str):
        if preset not in MACHINE_PRESETS:
            raise KeyError(
                f"unknown machine preset {preset!r}; have {sorted(MACHINE_PRESETS)}"
            )
        cfg = MACHINE_PRESETS[preset]
        entries = list(cfg["devices"])
        link_gbps = dict(cfg.get("link_gbps", {}))
        host_gbps = float(cfg.get("host_gbps", 12.0))
        host_mem = int(cfg.get("host_mem_gb", 64) * (1 << 30))
        cross_node = float(cfg.get("cross_node_gbps", 0.0))
    else:
        entries = [(str(p), 1.0, 0) for p in preset]
        link_gbps = {}
        host_gbps = 12.0
        host_mem = 64 * (1 << 30)
        cross_node = 0.0

    n = len(entries)
    utils = (
        [float(utilisation)] * n if np.isscalar(utilisation) else list(utilisation)
    )
    frees = (
        [float(free_fraction)] * n if np.isscalar(free_fraction) else list(free_fraction)
    )
    if len(utils) != n or len(frees) != n:
        raise ValueError(f"expected {n} utilisation/free_fraction values")

    devices: list[DeviceState] = []
    for i, (key, scale, node) in enumerate(entries):
        if clock_scales is not None:
            scale = float(clock_scales[i])
        profile = DEVICE_PROFILES[key]
        jitter = 1.0 + clock_jitter * rng.standard_normal() if clock_jitter > 0 else 1.0
        dev_h2d = min(host_gbps, cross_node) if (node > 0 and cross_node > 0) else host_gbps
        devices.append(
            profile.to_device_state(
                i,
                node_id=node,
                clock_scale=float(scale) * jitter,
                utilisation=utils[i],
                free_fraction=frees[i],
                h2d_gbps=dev_h2d,
                d2h_gbps=dev_h2d,
                resident_procs=1 if utils[i] > 0.05 else 0,
            )
        )

    bw = np.zeros((n, n))
    lat = np.full((n, n), 8.0)
    np.fill_diagonal(lat, 0.0)
    for (a, b), gbps in link_gbps.items():
        if a < n and b < n:
            bw[a, b] = bw[b, a] = float(gbps)
    if cross_node > 0:
        cross_lat_us = 2500.0 if cross_node <= 0.5 else 250.0
        for i in range(n):
            for j in range(n):
                if i != j and entries[i][2] != entries[j][2]:
                    bw[i, j] = cross_node
                    lat[i, j] = cross_lat_us
    for i in range(n):
        for j in range(n):
            if i != j and bw[i, j] >= 40.0:
                lat[i, j] = 2.0
    np.fill_diagonal(bw, 0.0)

    return SystemSnapshot(
        devices=devices,
        interconnect=InterconnectMatrix(
            device_ids=tuple(range(n)), bandwidth=bw, latency_us=lat
        ),
        host_mem_bytes=host_mem,
        source="simulated",
    )
