"""gpuhive.exec -- the hidden execution plane (Sec. 3.3, component 8).

    "Executes the validated binary by handling memory allocation, data transfers,
    kernel launches, synchronization, communication, reduction, and result
    gathering. It contains no scheduling or LLM logic, keeping execution
    deterministic and independently testable."

That last sentence is the design constraint.  Nothing in this package knows what
an RL agent is, and nothing in it can make a scheduling decision: it receives a
:class:`~gpuhive.core.contract.DecisionParams` and carries it out.  The practical
consequence is that every baseline policy in Sec. 3.9.3 drives *this* code, so a
measured difference between two policies is attributable to the decision rather
than to implementation quality -- which is the methodological benefit the layered
architecture was chosen for.

Three backends implement the same interface:

``SimulatedBackend``
    Times with the calibrated cost model and computes the *real* answer with
    NumPy.  This is the pretraining environment and the one that runs on a
    machine with no GPU.

``CpuMultiDeviceBackend``
    Genuinely executes the partition concurrently across worker threads, each
    standing in for a device.  Wall time is real (if not GPU-like), and every
    piece of partitioning, halo and merge logic is exercised against real data.
    This is what catches partitioning bugs before there is hardware to catch them
    on.

``CudaBackend``
    The real thing: per-device streams, asynchronous copies, peer-to-peer or NCCL
    merges, CUDA-event timing.  Loads ``libgpuhive_exec.so`` built from ``cpp/``,
    and reports itself unavailable rather than failing obscurely when CUDA is
    absent.

``open_backend("auto")`` picks CUDA when it can and simulation otherwise, so the
same command line works on the laptop and on the departmental server.
"""

from gpuhive.exec.base import ExecutionBackend, ExecutionRequest, backend_registry
from gpuhive.exec.simulated import SimulatedBackend
from gpuhive.exec.cpu import CpuMultiDeviceBackend
from gpuhive.exec.cuda import CudaBackend, cuda_available
from gpuhive.exec.verify import ResultVerifier, VerificationOutcome
from gpuhive.exec.factory import open_backend, available_backends

__all__ = [
    "ExecutionBackend",
    "ExecutionRequest",
    "backend_registry",
    "SimulatedBackend",
    "CpuMultiDeviceBackend",
    "CudaBackend",
    "cuda_available",
    "ResultVerifier",
    "VerificationOutcome",
    "open_backend",
    "available_backends",
]
