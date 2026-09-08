"""
Programmer-facing transparent submission API.
"""

from typing import Dict, Any, Tuple, Optional
from gpuhive_runtime.orchestrator import GPUHiveOrchestrator

_DEFAULT_ORCHESTRATOR: Optional[GPUHiveOrchestrator] = None

def get_default_orchestrator() -> GPUHiveOrchestrator:
    global _DEFAULT_ORCHESTRATOR
    if _DEFAULT_ORCHESTRATOR is None:
        _DEFAULT_ORCHESTRATOR = GPUHiveOrchestrator()
    return _DEFAULT_ORCHESTRATOR

def submit(
    workload: str,
    inputs: Dict[str, Any],
    decision_override: Optional[Dict[str, Any]] = None
) -> Tuple[Any, Dict[str, Any]]:
    """
    Submits a compute task to the GPUHive runtime.
    The runtime automatically chooses GPUs, work ratios, chunk size,
    execution mode, and communication strategy transparently.

    Example:
    >>> import numpy as np
    >>> import gpuhive_runtime as gph
    >>> A = np.random.randn(512, 512).astype(np.float32)
    >>> B = np.random.randn(512, 512).astype(np.float32)
    >>> C, metrics = gph.submit("matmul", {"A": A, "B": B})
    """
    orch = get_default_orchestrator()
    return orch.submit(workload, inputs, decision_override=decision_override)
