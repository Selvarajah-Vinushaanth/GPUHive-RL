"""gpuhive.runtime -- the framework as the programmer sees it (Sec. 3.6.2, Fig. 8).

    gpuopt::Agent agent("trained_policy_v1");
    auto params = agent.optimize(task);
    auto result = agent.execute(task, params);

:class:`Agent` is the Python equivalent of that C++ interface, field for field.
``optimize`` and ``execute`` stay separate calls because that separation *is* the
architectural claim: a configuration can be inspected, logged, diffed between
policy versions, or replaced by a hand-written one, and the execution layer will
run any of them.

The runtime is the only component that knows about all four planes, and its job
is to walk one task down the vertical spine of Figure 4 in the right order:

    extract -> monitor -> mask -> policy -> GATE 1 -> cache/codegen -> GATE 2
    -> execute -> merge -> return -> log

Everything about that sequence is recoverable.  A missing policy falls back to
the heuristic; a rejected decision falls back to the deterministic single-device
configuration; a failed generation falls back to the built-in kernels; a
corrupted cache entry is regenerated.  Sec. 3.4.2 requires that "a task always
executes correctly even if the policy is missing or stale, or if code generation
fails or is unavailable", and :class:`Agent` is where that guarantee is kept.
"""

from gpuhive.runtime.agent import Agent, AgentConfig, TaskResult
from gpuhive.runtime.session import RuntimeSession, SessionStats
from gpuhive.runtime.telemetry_log import DecisionLog, LoggedDecision

__all__ = [
    "Agent",
    "AgentConfig",
    "TaskResult",
    "RuntimeSession",
    "SessionStats",
    "DecisionLog",
    "LoggedDecision",
]
