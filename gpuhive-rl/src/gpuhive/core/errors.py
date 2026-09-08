"""Exception hierarchy.

The distinction that matters operationally is between errors that must abort the
task and errors that must trigger the *deterministic fallback* (Sec. 3.4.2).
:class:`InfeasibleConfiguration`, :class:`CodeGenerationError` and
:class:`IntegrityError` are all recoverable in that sense: the runtime records
them, substitutes the fallback path, and the task still completes correctly.
"""

from __future__ import annotations


class GPUHiveError(Exception):
    """Base class for every error raised by the framework."""


class ContractViolation(GPUHiveError):
    """A decision-parameter object is malformed or self-inconsistent.

    Raised at construction time, before the security validator ever sees it.
    """


class InfeasibleConfiguration(GPUHiveError):
    """A well-formed configuration cannot be executed on the current machine.

    Examples: a selected GPU does not exist, a per-device share exceeds free
    memory, or the requested communication path is unavailable between the
    selected devices.  Recoverable: the runtime falls back.
    """

    def __init__(self, reason: str, field: str | None = None):
        super().__init__(reason if field is None else f"{field}: {reason}")
        self.reason = reason
        self.field = field


class SecurityViolation(GPUHiveError):
    """Generated code or a configuration tripped a security gate.

    Distinct from :class:`InfeasibleConfiguration` because the response is
    different: an infeasible configuration is replaced, an unsafe artefact is
    *quarantined* and never cached.
    """

    def __init__(self, rule_id: str, message: str, evidence: str | None = None):
        super().__init__(f"[{rule_id}] {message}")
        self.rule_id = rule_id
        self.message = message
        self.evidence = evidence


class IntegrityError(SecurityViolation):
    """A sealed artefact failed verification.

    ``reason`` distinguishes the ways that can happen -- a corrupted binary, a
    rewritten seal, a stale contract version, a missing seal -- because they call
    for different responses and a log in which they all read identically is a log
    that cannot be acted on.
    """

    def __init__(
        self, path: str, expected: str, actual: str, reason: str = "hash mismatch"
    ):
        super().__init__(
            "INTEGRITY",
            f"{reason} for {path}",
            evidence=f"expected={str(expected)[:24]} actual={str(actual)[:24]}",
        )
        self.path = path
        self.expected = expected
        self.actual = actual
        self.reason = reason


class CodeGenerationError(GPUHiveError):
    """The LLM produced nothing usable, or compilation failed. Recoverable."""

    def __init__(self, message: str, stage: str = "generate", log: str = ""):
        super().__init__(f"{stage}: {message}")
        self.stage = stage
        self.log = log


class ExecutionError(GPUHiveError):
    """The execution plane failed while running a validated artefact."""


class TelemetryError(GPUHiveError):
    """Device telemetry could not be read."""
