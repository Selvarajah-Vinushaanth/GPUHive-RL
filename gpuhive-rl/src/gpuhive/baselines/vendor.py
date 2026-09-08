"""Baseline 4: a vendor multi-GPU library's fixed internal policy.

    "Vendor numerical libraries (NVIDIA cuBLASXt) include multi device modes that
    tile a single operation across the available GPUs, which is the closest
    existing thing to the transparency this project targets ... The partitioning
    policy inside such a library is, however, fixed and largely capability
    agnostic, so it inherits every weakness of a static rule." (Sec. 2.2)

Modelling it rather than calling it is a deliberate methodological choice, and it
cuts both ways, so it is worth being explicit.

*Against* modelling: a real cuBLASXt call would be the genuine article.
*For* modelling: cuBLASXt covers only dense BLAS, so four of the five workload
classes have no vendor equivalent at all; and a real call would run through a
different execution path from every other policy, which is precisely the
confound the layered architecture exists to remove -- a measured difference would
then be attributable to NVIDIA's kernels rather than to the distribution
decision.

So this baseline reproduces the *policy* -- uniform tiling over all visible
devices, a fixed tile size, no awareness of live load -- and runs it through the
shared execution path.  Where cuBLASXt genuinely applies (fp32/fp64 GEMM), the
evaluation harness additionally reports a real cuBLASXt measurement alongside it,
clearly labelled, so the modelling assumption is checkable rather than asserted.
"""

from __future__ import annotations

import numpy as np

from gpuhive.agent.policy import Policy
from gpuhive.baselines.simple import BestSingleGPUPolicy, _best_comm, _block
from gpuhive.core import (
    CommPath,
    DecisionParams,
    ExecutionMode,
    FeasibilityMask,
    KernelClass,
    SystemState,
    get_logger,
)

log = get_logger("gpuhive.baselines.vendor")


class VendorLibraryPolicy(Policy):
    """Uniform tiling over all visible devices, with a fixed tile size.

    Three behaviours reproduced from the real thing, each of which is a weakness
    the learned policy is supposed to expose:

    * **Uniform shares.**  Tiles are handed out round-robin, so a heterogeneous
      set finishes at the pace of the slowest device.
    * **All visible devices.**  The library uses what it is given; it has no
      notion of declining to recruit a device that will not pay for itself.
    * **No live state.**  A device already 80% occupied by another process gets
      the same share as an idle one.

    One behaviour is *not* a weakness and is reproduced faithfully so the
    baseline is not weaker than reality: the library tiles finely (many tiles per
    device), which gives it some dynamic load balancing for free.  Modelling it
    as a single launch per device would make it look worse than cuBLASXt actually
    is.
    """

    name = "vendor"
    version = "vendor-multigpu"

    #: Classes a real vendor multi-GPU library covers.  Outside these it has no
    #: multi-device mode at all and falls back to one device, which is what this
    #: policy does too rather than pretending to a capability the comparison
    #: target does not have.
    SUPPORTED = (KernelClass.MATMUL, KernelClass.BATCHED_INFER)

    def __init__(self, tiles_per_device: int = 4, restrict_to_supported: bool = True):
        # cuBLASXt's default block dimension gives several tiles per device on a
        # problem of the sizes used here; 4 is representative.
        self.tiles_per_device = int(tiles_per_device)
        self.restrict_to_supported = bool(restrict_to_supported)

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        task = state.task
        if self.restrict_to_supported and task.kernel_class not in self.SUPPORTED:
            # No vendor multi-GPU path for this operation.
            params = BestSingleGPUPolicy().decide(state, mask)
            params.notes["vendor"] = (
                f"no vendor multi-GPU mode for {task.kernel_class.value}; "
                "single device is what the library would do"
            )
            return params

        devices = mask.allowed_devices[: mask.max_participants]
        if len(devices) < 2 or not task.divisible:
            return BestSingleGPUPolicy().decide(state, mask)

        shares = np.full(len(devices), 1.0 / len(devices))

        # Fine tiling, expressed through the contract's chunk head.  This is the
        # one respect in which the vendor baseline is genuinely competitive.
        chunk = 1
        for candidate in sorted(mask.allowed_chunks(), reverse=True):
            if candidate <= self.tiles_per_device:
                chunk = candidate
                break

        mode = (
            ExecutionMode.HYBRID_CHUNKED if chunk > 1 else ExecutionMode.DATA_PARALLEL
        )
        if mode not in mask.allowed_modes():
            mode = ExecutionMode.DATA_PARALLEL
            chunk = 1

        return DecisionParams.from_arrays(
            devices, shares, chunk_size=chunk, block_size=_block(mask),
            execution_mode=mode, comm_path=_best_comm(state, devices, mask),
            policy_version=self.version, source=self.name, prune=False,
        )
