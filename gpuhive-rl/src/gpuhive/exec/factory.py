"""Choosing a backend.

``open_backend("auto")`` is the call every entry point makes.  It picks the CUDA
backend when a GPU and the compiled execution library are both present, and the
cost-model backend otherwise, so one command line works unchanged on a laptop
with no GPU, on the departmental server with one, and on the same server with two.
"""

from __future__ import annotations

import os
from typing import Any

from gpuhive.core import SystemSnapshot, get_logger
from gpuhive.exec.base import ExecutionBackend, backend_registry

log = get_logger("gpuhive.exec.factory")


def available_backends() -> dict[str, str]:
    """Backend name -> a one-line statement of whether it can be used here."""
    from gpuhive.exec.cuda import cuda_available, cuda_unavailable_reason

    out = {
        "simulated": "always available (modelled timing, real numerical results)",
        "cpu": "always available (real threaded execution, CPU timing)",
    }
    if cuda_available():
        out["cuda"] = "available (real GPU execution and CUDA-event timing)"
    else:
        out["cuda"] = f"unavailable: {cuda_unavailable_reason()}"
    return out


def open_backend(
    spec: str | None = None,
    snapshot: SystemSnapshot | None = None,
    **kwargs: Any,
) -> ExecutionBackend:
    """Instantiate a backend by name.

    ``spec`` may be ``auto`` (default), ``cuda``, ``cpu`` or ``simulated``, and
    defaults to ``$GPUHIVE_BACKEND``.  ``auto`` never fails: if CUDA is requested
    implicitly and unavailable it falls back with a logged explanation, because
    a training run that dies at 3 a.m. because a driver was updated is worse than
    one that continues in simulation and says so.  An *explicit* ``cuda`` request
    does fail, because silently simulating when the user asked for hardware would
    put modelled numbers in a results table.
    """
    spec = (spec or os.environ.get("GPUHIVE_BACKEND", "auto")).lower()
    from gpuhive.exec.cuda import CudaBackend, cuda_available, cuda_unavailable_reason

    if spec == "auto":
        if cuda_available():
            try:
                return CudaBackend(snapshot, **kwargs)
            except Exception as exc:  # pragma: no cover - hardware dependent
                log.warning("CUDA backend unusable (%s); falling back to simulation", exc)
        else:
            log.info("CUDA unavailable (%s); using the cost-model backend",
                     cuda_unavailable_reason())
        from gpuhive.exec.simulated import SimulatedBackend

        return SimulatedBackend(snapshot, **kwargs)

    if spec not in backend_registry:
        raise KeyError(f"unknown backend {spec!r}; have {sorted(backend_registry)}")
    return backend_registry[spec](snapshot, **kwargs)
