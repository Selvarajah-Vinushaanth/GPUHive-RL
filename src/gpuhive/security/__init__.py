"""gpuhive.security -- the two gates on the vertical spine of Figure 4.

The architectural claim of Sec. 3.1 is that "neither the RL agent's decisions nor
the LLM's generated code are treated as trusted inputs to execution".  This
package is where that stops being a claim.

``Gate 1`` -- :mod:`gpuhive.security.validator`
    The Security & Feasibility Validator.  Re-checks every field of a
    :class:`~gpuhive.core.contract.DecisionParams` against *freshly read* device
    state, independently of the policy that produced it.  A stale, corrupted or
    adversarially perturbed policy cannot authorise its own configuration.

``Gate 2`` -- :mod:`gpuhive.security.codegate` and :mod:`gpuhive.security.integrity`
    The Code Security & Integrity Gate.  Scans newly generated CUDA for unsafe
    memory access, unauthorised device or system operations and excessive
    resource requests; and re-verifies the SHA-256 of a cached binary *before
    every reuse*, so a repeated configuration is hash-verified rather than
    dispatched unchecked (the purple arrow of Figure 4).

:mod:`gpuhive.security.masking` builds the feasibility mask the policy samples
under, which is the same boundary enforced one step earlier: an out-of-bounds
action is unreachable, not merely penalised.

:mod:`gpuhive.security.injection` generates the deliberately invalid and unsafe
artefacts that Sec. 3.9.1 requires for measuring "security validation coverage"
(Table 4) -- infeasible GPU IDs, over-budget memory requests, corrupted cache
entries, and code containing each vulnerability class the gate claims to catch.
"""

from gpuhive.security.validator import (
    SecurityValidator,
    ValidationResult,
    ResourceBounds,
)
from gpuhive.security.masking import build_mask, MaskBuilder
from gpuhive.security.codegate import (
    CodeSecurityGate,
    CodeScanResult,
    Finding,
    Severity,
    RULES,
)
from gpuhive.security.integrity import (
    ArtefactIntegrity,
    IntegrityRecord,
    verify_artefact,
    seal_artefact,
)
from gpuhive.security.injection import (
    InjectionSuite,
    injected_configurations,
    injected_sources,
)

__all__ = [
    "SecurityValidator",
    "ValidationResult",
    "ResourceBounds",
    "build_mask",
    "MaskBuilder",
    "CodeSecurityGate",
    "CodeScanResult",
    "Finding",
    "Severity",
    "RULES",
    "ArtefactIntegrity",
    "IntegrityRecord",
    "verify_artefact",
    "seal_artefact",
    "InjectionSuite",
    "injected_configurations",
    "injected_sources",
]
