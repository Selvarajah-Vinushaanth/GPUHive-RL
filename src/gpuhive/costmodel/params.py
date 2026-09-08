"""Free parameters of the cost model, and their defaults.

Everything here is a number that can, in principle, be *measured* on the target
machine.  Keeping them in one dataclass rather than scattered as literals is what
makes :mod:`gpuhive.costmodel.calibrate` possible and what lets a calibration be
serialised with the trained policy so a result can be reproduced.

The defaults are order-of-magnitude figures for a PCIe workstation.  They are
deliberately not tuned to make the framework look good: an uncalibrated model is
reported as uncalibrated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Any, Mapping


@dataclass
class CostParams:
    """Calibratable constants of the execution-time model.

    Attributes
    ----------
    kernel_launch_ms:
        Fixed cost of one kernel launch.  Multiplied by the chunk count, this is
        what makes ``chunk_size`` a trade-off: more chunks overlap more transfer
        but pay more launches.
    stream_setup_ms:
        Per-device, per-task cost of creating/binding a stream and its buffers.
        Paid once per participant, so it is part of why a fourth device may not
        pay for itself.
    device_sync_ms:
        Cost of one device synchronisation.
    context_switch_ms:
        Cost of ``cudaSetDevice`` between devices in a launch loop.
    nccl_init_ms:
        One-off communicator construction when the comm path is NCCL. Amortised
        by the runtime across tasks with the same device subset, which the model
        represents through ``nccl_amortised_fraction``.
    p2p_efficiency / host_staged_efficiency / nccl_efficiency:
        Fraction of nominal link bandwidth each mechanism achieves.
    merge_flops_per_byte:
        Arithmetic cost of the reduction itself, on top of moving the bytes.
    dispatch_ms:
        Fixed framework overhead per task on the execution path.
    codegen_ms / compile_ms:
        Cost of an LLM call and an ``nvcc`` invocation on a cache miss.  Present
        so the model can price a cache miss honestly rather than pretending code
        generation is free (Sec. 3.1: caching exists so that "introducing an LLM
        into the runtime path does not reintroduce the per task latency").
    noise_sigma:
        Relative standard deviation of multiplicative timing noise.  Non-zero
        during pretraining on purpose: a policy trained in a noiseless world
        overfits to differences smaller than the measurement error it will face.
    oom_reserve:
        Fraction of free memory held back for fragmentation and framework
        allocations before a configuration is declared to fit.
    """

    # --- fixed overheads --------------------------------------------------
    kernel_launch_ms: float = 0.012
    stream_setup_ms: float = 0.045
    device_sync_ms: float = 0.020
    context_switch_ms: float = 0.005
    nccl_init_ms: float = 8.0
    nccl_amortised_fraction: float = 0.05
    dispatch_ms: float = 0.030

    # --- transfer efficiency ---------------------------------------------
    p2p_efficiency: float = 0.85
    nccl_efficiency: float = 0.78
    host_staged_efficiency: float = 0.60
    h2d_efficiency: float = 0.88

    # --- compute ----------------------------------------------------------
    #: Fraction of a device's measured throughput retained when its share is
    #: small: a tiny slice under-fills the machine, so the effective rate drops.
    small_share_penalty: float = 0.35
    #: Share below which the penalty is fully applied (linear ramp above).
    small_share_threshold: float = 0.08
    #: Extra multiplier on compute when the share does not tile the block size.
    ragged_tile_penalty: float = 0.04

    # --- merge / communication -------------------------------------------
    merge_flops_per_byte: float = 0.25
    #: Latency term per participating pair in a collective.
    collective_latency_us: float = 12.0
    #: Halo exchange rounds per stencil step.
    halo_rounds_per_step: float = 1.0

    # --- code generation --------------------------------------------------
    codegen_ms: float = 1800.0
    compile_ms: float = 4200.0
    cache_lookup_ms: float = 0.35
    hash_verify_ms: float = 0.9
    validation_ms: float = 0.25

    # --- stochasticity ----------------------------------------------------
    noise_sigma: float = 0.03
    oom_reserve: float = 0.10

    # --- provenance -------------------------------------------------------
    calibrated: bool = False
    calibration_host: str = ""
    calibration_error_pct: float = float("nan")
    calibration_samples: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CostParams":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CostParams":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def with_noise(self, sigma: float) -> "CostParams":
        return replace(self, noise_sigma=float(sigma))

    def randomised(self, rng, strength: float = 0.35) -> "CostParams":
        """Domain randomisation for the pretraining stage.

        Sec. 3.10's risk register mitigates "cost model too inaccurate for the
        pretrained policy to transfer" with "domain randomisation over throughput
        and bandwidth".  This perturbs the overhead and efficiency constants so
        the pretrained policy cannot depend on their exact values.
        """
        def jitter(value: float) -> float:
            return float(value * float(rng.lognormal(0.0, strength)))

        return replace(
            self,
            kernel_launch_ms=jitter(self.kernel_launch_ms),
            stream_setup_ms=jitter(self.stream_setup_ms),
            device_sync_ms=jitter(self.device_sync_ms),
            nccl_init_ms=jitter(self.nccl_init_ms),
            dispatch_ms=jitter(self.dispatch_ms),
            p2p_efficiency=float(min(0.98, max(0.30, self.p2p_efficiency * rng.uniform(0.8, 1.15)))),
            nccl_efficiency=float(min(0.95, max(0.25, self.nccl_efficiency * rng.uniform(0.8, 1.15)))),
            host_staged_efficiency=float(
                min(0.90, max(0.20, self.host_staged_efficiency * rng.uniform(0.75, 1.2)))
            ),
            h2d_efficiency=float(min(0.98, max(0.40, self.h2d_efficiency * rng.uniform(0.85, 1.1)))),
            small_share_penalty=float(min(0.9, max(0.05, self.small_share_penalty * rng.uniform(0.6, 1.5)))),
        )


DEFAULT_PARAMS = CostParams()
