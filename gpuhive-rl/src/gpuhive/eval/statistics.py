"""Statistical treatment, per Sec. 3.9.3.

    "GPU clocks will be kept stable and warm-up iterations will be performed
    before timing. Each configuration will be tested at least 30 times, and
    median execution time with 95% confidence intervals will be reported to
    ensure reliable and consistent results."

and from the risk register, the mitigation for measurement noise:

    "Use fixed clocks, warm-up iterations, 30+ repetitions, medians with
    confidence intervals, and non-parametric statistical tests."

Non-parametric throughout, and that is the right call rather than a conservative
one: GPU execution times are right-skewed (a scheduling hiccup adds time, nothing
subtracts it), so the mean is pulled by the tail and a t-test's normality
assumption is simply false.  The median is the honest location estimate and the
Wilcoxon signed-rank test is the honest comparison.

Everything here is implemented directly over NumPy rather than pulled from SciPy,
so the evaluation package has the same single dependency as the rest of the
framework and a result can be reproduced without a scientific stack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class Interval:
    """A point estimate with a confidence interval."""

    point: float
    low: float
    high: float
    level: float = 0.95
    n: int = 0

    @property
    def width(self) -> float:
        return self.high - self.low

    def excludes(self, value: float) -> bool:
        """Whether *value* lies outside the interval -- the usual significance read."""
        return value < self.low or value > self.high

    def format(self, unit: str = "", digits: int = 3) -> str:
        return (
            f"{self.point:.{digits}f}{unit} "
            f"[{self.low:.{digits}f}, {self.high:.{digits}f}]"
        )

    def to_dict(self) -> dict:
        return {
            "point": self.point, "low": self.low, "high": self.high,
            "level": self.level, "n": self.n,
        }


def bootstrap_ci(
    values: Sequence[float],
    statistic=np.median,
    *,
    level: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap confidence interval.

    Chosen over a normal-approximation interval because the statistic of interest
    is usually a median or a ratio of medians, neither of which has a convenient
    sampling distribution, and because the bootstrap makes no distributional
    assumption at all -- which matters when the underlying times are skewed.
    """
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if values.size == 0:
        return Interval(float("nan"), float("nan"), float("nan"), level, 0)
    if values.size == 1:
        v = float(values[0])
        return Interval(v, v, v, level, 1)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(resamples, values.size))
    samples = statistic(values[indices], axis=1)
    alpha = (1.0 - level) / 2.0
    return Interval(
        point=float(statistic(values)),
        low=float(np.quantile(samples, alpha)),
        high=float(np.quantile(samples, 1.0 - alpha)),
        level=level,
        n=int(values.size),
    )


def median_ci(values: Sequence[float], *, level: float = 0.95, **kwargs) -> Interval:
    return bootstrap_ci(values, np.median, level=level, **kwargs)


def ratio_ci(
    numerator: Sequence[float],
    denominator: Sequence[float],
    *,
    paired: bool = False,
    level: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> Interval:
    """CI for a ratio of medians -- the form every speedup in the study takes.

    When ``paired=True`` (used by :func:`gpuhive.eval.metrics.compare` on matched
    ``(task, load, repetition)`` pairs), computes the median and bootstrap CI of
    the elementwise paired ratios ``a_i / b_i`` so between-task scale variance
    across tiny-to-huge workloads cancels out as intended.
    """
    if paired:
        a_raw = np.asarray(numerator, dtype=float)
        b_raw = np.asarray(denominator, dtype=float)
        valid = np.isfinite(a_raw) & np.isfinite(b_raw) & (b_raw > 0)
        if not np.any(valid):
            return Interval(float("nan"), float("nan"), float("nan"), level, 0)
        elem_ratios = a_raw[valid] / b_raw[valid]
        return bootstrap_ci(elem_ratios, np.median, level=level, resamples=resamples, seed=seed)

    a = np.asarray([v for v in numerator if np.isfinite(v)], dtype=float)
    b = np.asarray([v for v in denominator if np.isfinite(v) and v > 0], dtype=float)
    if a.size == 0 or b.size == 0:
        return Interval(float("nan"), float("nan"), float("nan"), level, 0)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(resamples, a.size))
    ib = rng.integers(0, b.size, size=(resamples, b.size))
    ratios = np.median(a[ia], axis=1) / np.maximum(np.median(b[ib], axis=1), 1e-12)
    alpha = (1.0 - level) / 2.0
    return Interval(
        point=float(np.median(a) / max(1e-12, np.median(b))),
        low=float(np.quantile(ratios, alpha)),
        high=float(np.quantile(ratios, 1.0 - alpha)),
        level=level,
        n=int(min(a.size, b.size)),
    )


@dataclass
class TestResult:
    """Outcome of a hypothesis test."""

    name: str
    statistic: float
    p_value: float
    n: int
    effect_size: float = float("nan")
    effect_name: str = ""

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha

    def format(self) -> str:
        stars = (
            "***" if self.p_value < 0.001 else
            "**" if self.p_value < 0.01 else
            "*" if self.p_value < 0.05 else "ns"
        )
        effect = (
            f", {self.effect_name}={self.effect_size:+.3f}"
            if math.isfinite(self.effect_size) else ""
        )
        return f"{self.name}: p={self.p_value:.4g} {stars} (n={self.n}{effect})"

    def to_dict(self) -> dict:
        return {
            "name": self.name, "statistic": self.statistic,
            "p_value": self.p_value, "n": self.n,
            "effect_size": self.effect_size, "effect_name": self.effect_name,
            "significant": self.significant(),
        }


def _normal_sf(z: float) -> float:
    """Upper tail of the standard normal, via the error function."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def wilcoxon_signed_rank(
    a: Sequence[float], b: Sequence[float], *, name: str = "wilcoxon"
) -> TestResult:
    """Paired non-parametric test.

    The right test for this study's main comparison: each task is run under both
    policies on the same machine under the same conditions, so the observations
    are paired and pairing removes the between-task variance, which is far larger
    than the between-policy effect being measured.

    Uses the normal approximation with a tie correction and a continuity
    correction; exact for the sample sizes here would be gratuitous, and n >= 30
    is the stated protocol.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired test needs equal shapes, got {a.shape} and {b.shape}")
    finite = np.isfinite(a) & np.isfinite(b)
    differences = a[finite] - b[finite]
    differences = differences[differences != 0]
    n = differences.size
    if n < 6:
        return TestResult(name, float("nan"), float("nan"), n)

    ranks = _rank(np.abs(differences))
    positive = float(ranks[differences > 0].sum())
    negative = float(ranks[differences < 0].sum())
    statistic = min(positive, negative)

    mean = n * (n + 1) / 4.0
    _, counts = np.unique(np.abs(differences), return_counts=True)
    tie_correction = float(np.sum(counts ** 3 - counts)) / 48.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0 - tie_correction
    if variance <= 0:
        return TestResult(name, statistic, 1.0, n)
    z = (abs(statistic - mean) - 0.5) / math.sqrt(variance)
    p = 2.0 * _normal_sf(z)
    return TestResult(
        name, statistic, min(1.0, p), n,
        effect_size=cliffs_delta(a[finite], b[finite]), effect_name="cliffs_delta",
    )


def mann_whitney_u(
    a: Sequence[float], b: Sequence[float], *, name: str = "mann-whitney"
) -> TestResult:
    """Unpaired non-parametric test, for comparisons that cannot be paired."""
    a = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    b = np.asarray([v for v in b if np.isfinite(v)], dtype=float)
    na, nb = a.size, b.size
    if na < 3 or nb < 3:
        return TestResult(name, float("nan"), float("nan"), na + nb)
    combined = np.concatenate([a, b])
    ranks = _rank(combined)
    rank_a = float(ranks[:na].sum())
    u_a = rank_a - na * (na + 1) / 2.0
    u = min(u_a, na * nb - u_a)

    mean = na * nb / 2.0
    _, counts = np.unique(combined, return_counts=True)
    n = na + nb
    tie_term = float(np.sum(counts ** 3 - counts))
    variance = (na * nb / 12.0) * ((n + 1) - tie_term / (n * (n - 1)))
    if variance <= 0:
        return TestResult(name, u, 1.0, n)
    z = (abs(u - mean) - 0.5) / math.sqrt(variance)
    return TestResult(
        name, u, min(1.0, 2.0 * _normal_sf(z)), n,
        effect_size=cliffs_delta(a, b), effect_name="cliffs_delta",
    )


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Non-parametric effect size in [-1, 1].

    Reported alongside every p-value because with 30+ repetitions almost any
    difference becomes statistically significant, and "significant" without an
    effect size says nothing about whether the difference matters.  Conventional
    reading: |d| < 0.147 negligible, < 0.33 small, < 0.474 medium, else large.
    """
    a = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    b = np.asarray([v for v in b if np.isfinite(v)], dtype=float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    # Rank-based computation: O(n log n) instead of the naive O(n^2) pairwise
    # comparison, which matters when a sweep produces thousands of records.
    combined = np.concatenate([a, b])
    ranks = _rank(combined)
    rank_a = float(ranks[: a.size].sum())
    u_a = rank_a - a.size * (a.size + 1) / 2.0
    return float(2.0 * u_a / (a.size * b.size) - 1.0)


def interpret_delta(delta: float) -> str:
    magnitude = abs(delta)
    if not math.isfinite(magnitude):
        return "undefined"
    if magnitude < 0.147:
        return "negligible"
    if magnitude < 0.33:
        return "small"
    if magnitude < 0.474:
        return "medium"
    return "large"


def holm_bonferroni(results: Sequence[TestResult], alpha: float = 0.05) -> list[dict]:
    """Multiplicity correction over a family of tests.

    The evaluation compares the learned policy against seven baselines across
    five workload classes.  Without correction, thirty-five tests at alpha=0.05
    yield roughly two spurious "significant" results by construction, and a
    results table containing them is not evidence.  Holm rather than plain
    Bonferroni because it is uniformly more powerful at the same family-wise
    error rate.
    """
    ordered = sorted(
        [r for r in results if math.isfinite(r.p_value)], key=lambda r: r.p_value
    )
    m = len(ordered)
    out = []
    rejected_so_far = True
    for i, result in enumerate(ordered):
        threshold = alpha / (m - i)
        rejected = rejected_so_far and result.p_value <= threshold
        rejected_so_far = rejected
        out.append({
            **result.to_dict(),
            "holm_threshold": threshold,
            "holm_significant": rejected,
            "effect_interpretation": interpret_delta(result.effect_size),
        })
    return out


def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    ranks[order] = np.arange(1, values.size + 1, dtype=float)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if counts.max() > 1:
        sums = np.zeros(unique.size)
        np.add.at(sums, inverse, ranks)
        ranks = (sums / counts)[inverse]
    return ranks
