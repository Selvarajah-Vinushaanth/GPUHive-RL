"""The execution-backend interface.

Deliberately narrow.  A backend receives a task and a validated configuration and
returns an :class:`~gpuhive.core.metrics.ExecutionMetrics`.  It never sees a
policy, a reward, an LLM or a state vector.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from gpuhive.core import (
    DecisionParams,
    ExecutionError,
    ExecutionMetrics,
    SystemSnapshot,
    TaskSpec,
    get_logger,
)

log = get_logger("gpuhive.exec.base")


@dataclass
class ExecutionRequest:
    """Everything one execution needs.

    ``artefact`` is the compiled binary produced by the code-generation plane,
    already hash-verified by Gate 2b.  It is optional because the execution layer
    must work without the code-generation plane at all -- that is the
    "deterministic fallback to a hand written generic execution template,
    bypassing the LLM entirely" of Sec. 3.4.2, and it is what guarantees a task
    always completes even when the LLM endpoint is unreachable.
    """

    spec: TaskSpec
    params: DecisionParams
    #: The caller's own input arrays, as a :class:`Buffers` or a plain
    #: ``{name: ndarray}`` mapping. ``None`` means the workload generates its
    #: own, which is what the evaluation wants -- it measures decisions, and any
    #: 8192-cubed matmul takes the same time whatever the numbers are. A
    #: programmer with actual matrices to multiply wants the opposite, and
    #: without this the framework is a benchmark rather than a library.
    buffers: Any = None
    artefact: Any = None
    verify: bool = True
    #: Return the merged result on the metrics rather than only timing it.
    #: Off by default because the evaluation runs thousands of executions and
    #: has no use for the arrays, and holding one per record would dominate
    #: memory. A programmer submitting a task, on the other hand, wants the
    #: answer and not a stopwatch reading.
    return_output: bool = False
    #: Number of timed repetitions; the median is reported.
    repeats: int = 1
    warmup: int = 0
    seed: int = 0
    #: Free-form pass-through for a backend's own options.
    options: dict = field(default_factory=dict)


def coerce_buffers(spec: TaskSpec, supplied: Any, workload: Any) -> Any:
    """Validate and normalise caller-supplied inputs into a ``Buffers``.

    Accepts a ``Buffers`` or a plain ``{name: array}`` mapping, and checks the
    arrays against what the workload declares. The checking is the point: an
    input of the wrong shape, or under the wrong name, produces a *plausible
    wrong answer* rather than a crash, and a wrong answer that runs is the worst
    outcome this framework can have. Everything here would otherwise be found
    by ``--verify`` -- if the caller remembered to ask for it.
    """
    from gpuhive_workloads.base import Buffers

    if supplied is None:
        return None
    if isinstance(supplied, Buffers):
        return supplied
    if not isinstance(supplied, Mapping):
        raise ExecutionError(
            f"buffers must be a Buffers or a mapping of name to array, "
            f"not {type(supplied).__name__}"
        )

    # The workload's own buffers are the specification: they fix the names, the
    # shapes, the dtypes and the output shape for this task.
    expected = workload.make_buffers(spec, np.random.default_rng(0))

    missing = set(expected.inputs) - set(supplied)
    extra = set(supplied) - set(expected.inputs)
    if missing or extra:
        raise ExecutionError(
            f"{spec.kind.value} expects inputs {sorted(expected.inputs)}"
            + (f"; missing {sorted(missing)}" if missing else "")
            + (f"; unexpected {sorted(extra)}" if extra else "")
        )

    inputs: dict[str, np.ndarray] = {}
    for name, want in expected.inputs.items():
        got = np.asarray(supplied[name])
        if got.shape != want.shape:
            raise ExecutionError(
                f"input {name!r} has shape {got.shape}, expected {want.shape} "
                f"for {spec.name}"
            )
        # Cast rather than reject: a caller holding float64 data for an fp32
        # task has supplied the right numbers in the wrong container, and
        # refusing that would be pedantry. A shape mismatch is a different
        # thing -- it means they meant a different task.
        inputs[name] = np.ascontiguousarray(got, dtype=want.dtype)

    return Buffers(
        inputs=inputs,
        output_shape=expected.output_shape,
        output_dtype=expected.output_dtype,
    )


class ExecutionBackend(abc.ABC):
    """Carries out a decision.  Makes none."""

    name: str = "abstract"
    #: Whether :meth:`measure_peer_bandwidth` / :meth:`measure_host_bandwidth` work.
    supports_transfer_probe: bool = False
    #: Whether :meth:`measure_overheads` works.
    supports_overhead_probe: bool = False
    #: Whether the backend can run a compiled artefact from the code-gen plane.
    supports_generated_code: bool = False
    #: Whether the numbers it reports are measured on hardware.
    measured: bool = False

    def __init__(self, snapshot: SystemSnapshot | None = None):
        self._snapshot = snapshot

    # ------------------------------------------------------------- interface
    @abc.abstractmethod
    def run(self, request: ExecutionRequest) -> ExecutionMetrics:
        """Execute one request and return measured metrics."""

    def execute(
        self,
        spec: TaskSpec,
        params: DecisionParams,
        *,
        verify: bool = True,
        **kwargs: Any,
    ) -> ExecutionMetrics:
        """Convenience wrapper around :meth:`run`."""
        return self.run(ExecutionRequest(spec=spec, params=params, verify=verify, **kwargs))

    # --------------------------------------------------------- optional probes
    def measure_host_bandwidth(
        self, device: int, nbytes: int, repeats: int, *, direction: str = "h2d"
    ) -> float:
        raise NotImplementedError(f"{self.name} cannot probe host bandwidth")

    def measure_peer_bandwidth(
        self, src: int, dst: int, nbytes: int, repeats: int
    ) -> tuple[float, float]:
        raise NotImplementedError(f"{self.name} cannot probe peer bandwidth")

    def can_access_peer(self, src: int, dst: int) -> bool:
        return False

    def measure_overheads(self, device: int, repeats: int) -> tuple[float, float]:
        raise NotImplementedError(f"{self.name} cannot probe launch overhead")

    # ------------------------------------------------------------- lifecycle
    def snapshot(self) -> SystemSnapshot | None:
        return self._snapshot

    def set_snapshot(self, snapshot: SystemSnapshot) -> None:
        self._snapshot = snapshot

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} measured={self.measured}>"


#: Name -> factory, populated by each backend module at import.
backend_registry: dict[str, Callable[..., ExecutionBackend]] = {}


def register_backend(name: str):
    def wrap(cls):
        backend_registry[name] = cls
        cls.name = name
        return cls

    return wrap
