"""Every metric of Table 4, computed from one shared set of records.

    | Metric | Objective |
    | Task execution time      | minimise |
    | Speedup                  | maximise |
    | GPU utilisation          | maximise |
    | Load imbalance           | minimise |
    | Communication overhead   | minimise |
    | Optimality gap           | minimise |
    | Single-GPU decision accuracy | maximise |
    | Reliability              | minimise |
    | Inference latency        | minimise |
    | Security validation coverage | maximise |

Computing them all from one record set rather than from separate measurement
passes matters: a speedup and a utilisation figure taken from different runs
describe different executions, and a table built that way can be internally
inconsistent without anyone noticing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Sequence

import numpy as np

from gpuhive.eval.records import ResultSet
from gpuhive.eval.statistics import (
    Interval,
    TestResult,
    bootstrap_ci,
    cliffs_delta,
    interpret_delta,
    median_ci,
    ratio_ci,
    wilcoxon_signed_rank,
)


@dataclass
class MetricSummary:
    """Table 4 for one policy over one slice of the records."""

    policy: str
    n: int
    n_failed: int

    execution_time: Interval
    speedup: Interval
    utilisation: Interval
    load_imbalance: Interval
    comm_overhead: Interval
    optimality_gap: Interval
    decision_latency: Interval

    single_device_rate: float
    single_device_accuracy: float
    single_device_support: int
    mean_devices: float
    fallback_rate: float
    failure_rate: float
    oom_rate: float
    correctness_rate: float
    cache_hit_rate: float
    codegen_overhead_ms: float

    def to_dict(self) -> dict:
        out = {
            "policy": self.policy, "n": self.n, "n_failed": self.n_failed,
            "single_device_rate": self.single_device_rate,
            "single_device_accuracy": self.single_device_accuracy,
            "single_device_support": self.single_device_support,
            "mean_devices": self.mean_devices,
            "fallback_rate": self.fallback_rate,
            "failure_rate": self.failure_rate,
            "oom_rate": self.oom_rate,
            "correctness_rate": self.correctness_rate,
            "cache_hit_rate": self.cache_hit_rate,
            "codegen_overhead_ms": self.codegen_overhead_ms,
        }
        for name in ("execution_time", "speedup", "utilisation", "load_imbalance",
                     "comm_overhead", "optimality_gap", "decision_latency"):
            out[name] = getattr(self, name).to_dict()
        return out


def summarise(
    results: ResultSet,
    policy: str | None = None,
    *,
    oracle: str = "exhaustive",
    seed: int = 0,
) -> MetricSummary:
    """Compute Table 4 for one policy.

    ``single_device_accuracy`` needs the oracle: it is the proportion of cases
    where the policy's use-one-device-or-not decision agrees with the best
    configuration found by exhaustive search.  Without an oracle in the record
    set it is reported as NaN with a support of zero, rather than as a number
    computed against an assumption.
    """
    subset = results if policy is None else results.filter(policy=policy)
    name = policy or (subset.policies[0] if subset.policies else "?")
    ok = subset.successful()
    n = len(subset)
    n_failed = n - len(ok)

    accuracy, support = _single_device_accuracy(results, name, oracle)

    return MetricSummary(
        policy=name,
        n=n,
        n_failed=n_failed,
        execution_time=median_ci(ok.values("total_ms"), seed=seed),
        speedup=median_ci(ok.values("speedup"), seed=seed),
        utilisation=median_ci(ok.values("utilisation"), seed=seed),
        load_imbalance=median_ci(ok.values("load_imbalance"), seed=seed),
        comm_overhead=median_ci(ok.values("comm_fraction"), seed=seed),
        optimality_gap=median_ci(ok.values("optimality_gap"), seed=seed),
        decision_latency=median_ci(subset.values("decision_ms"), seed=seed),
        single_device_rate=_rate(subset, lambda r: r.is_single_device),
        single_device_accuracy=accuracy,
        single_device_support=support,
        mean_devices=float(np.mean([r.n_devices for r in subset])) if n else 0.0,
        fallback_rate=_rate(subset, lambda r: r.fallback_used),
        failure_rate=_rate(subset, lambda r: r.failed),
        oom_rate=_rate(subset, lambda r: r.oom),
        correctness_rate=_correctness_rate(ok),
        cache_hit_rate=_rate(subset, lambda r: r.cache_hit),
        codegen_overhead_ms=(
            float(np.mean([r.codegen_ms for r in subset])) if n else 0.0
        ),
    )


def _rate(results: ResultSet, predicate) -> float:
    if not len(results):
        return 0.0
    return float(np.mean([1.0 if predicate(r) else 0.0 for r in results]))


def _correctness_rate(results: ResultSet) -> float:
    """Proportion verified correct, among those actually verified.

    Records with ``correct=None`` were not verified -- verification is off during
    large sweeps because it dominates the cost -- and counting them as either
    correct or incorrect would misreport.  A rate of NaN over zero verified
    records is the honest answer.
    """
    checked = [r for r in results if r.correct is not None]
    if not checked:
        return float("nan")
    return float(np.mean([1.0 if r.correct else 0.0 for r in checked]))


def _single_device_accuracy(
    results: ResultSet, policy: str, oracle: str
) -> tuple[float, int]:
    """Agreement with the oracle on whether to use one device (Table 4).

    "Percentage of cases where the system correctly decides whether to use a
    single GPU or multiple GPUs."  Measured against the exhaustive optimum,
    which is the only available ground truth for what the right answer was.
    """
    if oracle not in results.policies or policy == oracle:
        return float("nan"), 0
    predicted, truth = [], []

    def key(record):
        return (record.task, record.load_level, record.repetition, record.seed)

    oracle_index = {key(r): r for r in results.filter(policy=oracle)}
    for record in results.filter(policy=policy):
        reference = oracle_index.get(key(record))
        if reference is None or reference.failed:
            continue
        predicted.append(record.is_single_device)
        truth.append(reference.is_single_device)
    if not predicted:
        return float("nan"), 0
    return (
        float(np.mean([p == t for p, t in zip(predicted, truth)])),
        len(predicted),
    )


@dataclass
class Comparison:
    """One policy against another, with a test and an effect size."""

    policy: str
    reference: str
    metric: str
    n_pairs: int
    #: Ratio of medians, e.g. 0.75 means "25% faster than the reference".
    ratio: Interval
    #: Percentage improvement, sign-corrected so positive is always better.
    improvement_pct: float
    test: TestResult
    effect_interpretation: str
    #: Set by :func: when the family-wise correction is applied.
    holm_significant: bool | None = None
    holm_threshold: float = float("nan")

    def to_dict(self) -> dict:
        return {
            "policy": self.policy, "reference": self.reference,
            "metric": self.metric, "n_pairs": self.n_pairs,
            "ratio": self.ratio.to_dict(),
            "improvement_pct": self.improvement_pct,
            "test": self.test.to_dict(),
            "effect_interpretation": self.effect_interpretation,
            "holm_significant": self.holm_significant,
            "holm_threshold": self.holm_threshold,
        }

    def format(self) -> str:
        return (
            f"{self.policy} vs {self.reference} ({self.metric}): "
            f"{self.improvement_pct:+.1f}% "
            f"[{self.ratio.low:.3f}, {self.ratio.high:.3f}] ratio, "
            f"{self.test.format()}, effect {self.effect_interpretation}"
        )


#: Metrics where a smaller value is better.
_LOWER_IS_BETTER = {
    "total_ms", "load_imbalance", "comm_fraction", "idle_ms",
    "optimality_gap", "decision_ms",
}


def compare(
    results: ResultSet,
    policy: str,
    reference: str,
    metric: str = "total_ms",
    *,
    seed: int = 0,
) -> Comparison:
    """Paired comparison of *policy* against *reference*.

    Paired on (task, load, repetition, seed): the same task under the same
    conditions ran under both policies, so pairing removes the between-task
    variance that would otherwise swamp the effect.
    """
    a, b = results.paired(policy, reference, metric)
    ratio = ratio_ci(a, b, paired=True, seed=seed) if a.size else Interval(
        float("nan"), float("nan"), float("nan"), 0.95, 0
    )
    test = wilcoxon_signed_rank(a, b, name=f"{policy} vs {reference} [{metric}]")

    if metric in _LOWER_IS_BETTER:
        improvement = (1.0 - ratio.point) * 100.0 if math.isfinite(ratio.point) else float("nan")
    else:
        improvement = (ratio.point - 1.0) * 100.0 if math.isfinite(ratio.point) else float("nan")

    return Comparison(
        policy=policy, reference=reference, metric=metric, n_pairs=int(a.size),
        ratio=ratio, improvement_pct=float(improvement), test=test,
        effect_interpretation=interpret_delta(test.effect_size),
    )


def compare_all(
    results: ResultSet,
    policy: str,
    references: Sequence[str] | None = None,
    metric: str = "total_ms",
    *,
    seed: int = 0,
) -> list[Comparison]:
    """Compare one policy against every other, with Holm correction applied.

    The correction is not optional here.  Seven baselines times five workload
    classes is thirty-five tests; at alpha = 0.05 roughly two will look
    significant by chance alone, and a table containing them is not evidence.
    """
    from gpuhive.eval.statistics import holm_bonferroni

    references = list(references or [p for p in results.policies if p != policy])
    comparisons = [
        compare(results, policy, reference, metric, seed=seed)
        for reference in references
    ]
    corrected = holm_bonferroni([c.test for c in comparisons])
    by_name = {row["name"]: row for row in corrected}
    for comparison in comparisons:
        row = by_name.get(comparison.test.name)
        if row is None:
            continue
        comparison.test.effect_name = comparison.test.effect_name or "cliffs_delta"
        # Attached rather than declared as fields, because the corrected verdict
        # is a property of the *family* of comparisons and is only meaningful
        # when they are produced together.
        comparison.holm_significant = row["holm_significant"]
        comparison.holm_threshold = row["holm_threshold"]
    return comparisons
