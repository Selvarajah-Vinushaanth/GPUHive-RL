"""The five divisible workload classes of the evaluation plan (Sec. 3.9.1).

    "matrix multiplication, 2-D convolution and image processing, stencil
    computation, large scale reduction, and batched neural network inference.
    These workloads represent different computational and communication
    characteristics."

Each class provides three things:

* a **reference implementation** in NumPy, which is the ground truth every
  execution is verified against (Sec. 3.3 component 7: "checked for build,
  memory, bounds, and numerical correctness");
* a **partitioned implementation**, which is how the CPU multi-device backend
  actually executes a :class:`~gpuhive.core.contract.DecisionParams` -- this is
  where the partitioning and merge logic is genuinely exercised, on real data,
  without a GPU;
* the **CUDA kernel source** the code-generation plane wraps.

Keeping the reference and the partitioned path in the same file, side by side, is
deliberate: the invariant they must satisfy is that partitioning does not change
the answer, and that is easiest to keep true when the two are read together.
"""

from gpuhive_workloads.base import Workload, WorkloadRegistry, REGISTRY, get_workload
from gpuhive_workloads.matmul import MatmulWorkload
from gpuhive_workloads.conv2d import Conv2DWorkload
from gpuhive_workloads.stencil import StencilWorkload
from gpuhive_workloads.reduce import ReduceWorkload
from gpuhive_workloads.batched_infer import BatchedInferWorkload
from gpuhive_workloads.suite import (
    WORKLOAD_SUITE,
    size_sweep,
    training_tasks,
    evaluation_tasks,
    transfer_split,
)

__all__ = [
    "Workload",
    "WorkloadRegistry",
    "REGISTRY",
    "get_workload",
    "MatmulWorkload",
    "Conv2DWorkload",
    "StencilWorkload",
    "ReduceWorkload",
    "BatchedInferWorkload",
    "WORKLOAD_SUITE",
    "size_sweep",
    "training_tasks",
    "evaluation_tasks",
    "transfer_split",
]
