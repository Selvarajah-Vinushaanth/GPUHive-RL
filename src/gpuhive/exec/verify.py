"""Numerical correctness checking (Sec. 3.3, component 7).

    "The generated code is compiled and checked for build, memory, bounds, and
    numerical correctness."

Verification compares a partitioned execution against the workload's
single-device reference.  Two points about the tolerance are worth stating
explicitly, because getting either wrong makes the check either useless or
permanently red:

* **Bit-exactness is not the right requirement.**  Partitioning changes the order
  of floating-point accumulation, so a *correct* multi-device result differs from
  the single-device one in the last bits.  Requiring equality would fail correct
  code and, worse, would make the check depend on the split ratio.
* **The tolerance must scale with reduction depth.**  Summing K values in fp32
  accumulates error of order ``sqrt(K) * eps``.  Each workload declares its own
  depth, so a 16384-deep matmul and a 5-point stencil are held to different but
  equally principled standards.

A verification failure is a *correctness* failure and is reported separately from
a security failure -- Sec. 3.1 keeps the two apart deliberately, because the
response differs: incorrect code is regenerated, unsafe code is quarantined.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from gpuhive.core import TaskSpec, get_logger

log = get_logger("gpuhive.exec.verify")


@dataclass
class VerificationOutcome:
    """Result of comparing an execution against the reference."""

    correct: bool
    max_abs_error: float
    max_rel_error: float
    atol: float
    rtol: float
    n_mismatched: int = 0
    total_elements: int = 0
    shape_mismatch: str = ""
    nan_or_inf: bool = False

    @property
    def mismatch_fraction(self) -> float:
        return self.n_mismatched / self.total_elements if self.total_elements else 0.0

    def summary(self) -> str:
        if self.shape_mismatch:
            return f"SHAPE MISMATCH {self.shape_mismatch}"
        if self.nan_or_inf:
            return "NaN or Inf in result"
        verdict = "correct" if self.correct else "INCORRECT"
        return (
            f"{verdict}: max_abs={self.max_abs_error:.3e} max_rel={self.max_rel_error:.3e} "
            f"(atol={self.atol:.1e} rtol={self.rtol:.1e}), "
            f"{self.n_mismatched}/{self.total_elements} elements outside tolerance"
        )

    def to_dict(self) -> dict:
        return {
            "correct": self.correct,
            "max_abs_error": self.max_abs_error,
            "max_rel_error": self.max_rel_error,
            "atol": self.atol,
            "rtol": self.rtol,
            "n_mismatched": self.n_mismatched,
            "total_elements": self.total_elements,
            "mismatch_fraction": self.mismatch_fraction,
            "shape_mismatch": self.shape_mismatch,
            "nan_or_inf": self.nan_or_inf,
        }


class ResultVerifier:
    """Compares an execution result against a workload's reference."""

    def __init__(self, workload=None):
        self.workload = workload

    def check(
        self,
        spec: TaskSpec,
        produced: np.ndarray,
        reference: np.ndarray,
        *,
        atol: float | None = None,
        rtol: float | None = None,
    ) -> VerificationOutcome:
        if atol is None or rtol is None:
            workload = self.workload
            if workload is None:
                from gpuhive_workloads import get_workload

                workload = get_workload(spec.kind)
            default_atol, default_rtol = workload.tolerance(spec)
            atol = default_atol if atol is None else atol
            rtol = default_rtol if rtol is None else rtol

        produced = np.asarray(produced)
        reference = np.asarray(reference)
        if produced.shape != reference.shape:
            return VerificationOutcome(
                correct=False, max_abs_error=float("inf"), max_rel_error=float("inf"),
                atol=atol, rtol=rtol,
                shape_mismatch=f"produced {produced.shape}, expected {reference.shape}",
                total_elements=int(reference.size),
            )

        a = produced.astype(np.float64, copy=False)
        b = reference.astype(np.float64, copy=False)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return VerificationOutcome(
                correct=False, max_abs_error=float("inf"), max_rel_error=float("inf"),
                atol=atol, rtol=rtol, nan_or_inf=True, total_elements=int(b.size),
            )

        diff = np.abs(a - b)
        scale = np.maximum(np.abs(b), 1e-30)
        rel = diff / scale
        allowed = atol + rtol * np.abs(b)
        bad = diff > allowed
        return VerificationOutcome(
            correct=not bool(bad.any()),
            max_abs_error=float(diff.max()) if diff.size else 0.0,
            max_rel_error=float(rel.max()) if rel.size else 0.0,
            atol=float(atol),
            rtol=float(rtol),
            n_mismatched=int(bad.sum()),
            total_elements=int(b.size),
        )
