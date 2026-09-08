"""gpuhive.eval -- the evaluation harness (Sec. 3.9, milestone M10).

Gap G5 asks for something that does not exist in the literature:

    "A calibrated cost model plus a harness in which fixed, vendor, analytical,
    offline learned and RL policies are measured on identical hardware and
    workloads with an exhaustive search providing a measured bound."

This package is that harness.  Its central discipline is that **every policy is
run through the identical path** -- same feasibility mask, same Gate 1, same
code-generation plane, same execution backend, same timing -- so that a
difference in the results table is attributable to the decision and to nothing
else.  That is the methodological pay-off of the layered architecture, and it is
enforced here by construction: the harness never calls a policy's internals, only
:meth:`Policy.decide`.

Contents:

* :mod:`gpuhive.eval.harness` -- run policies over a task suite, with warm-up,
  repetitions and a shared machine trace.
* :mod:`gpuhive.eval.metrics` -- every metric of Table 4, computed from the same
  execution records.
* :mod:`gpuhive.eval.statistics` -- medians, 95% confidence intervals and
  non-parametric tests, per Sec. 3.9.3's statistical treatment.
* :mod:`gpuhive.eval.experiments` -- the ablation, transfer and optimality-gap
  studies of Sec. 3.9.3, and the falsifiable-target check of Sec. 3.8.
* :mod:`gpuhive.eval.report` -- tables and figures.
"""

from gpuhive.eval.records import ExecutionRecord, ResultSet
from gpuhive.eval.statistics import (
    bootstrap_ci,
    median_ci,
    wilcoxon_signed_rank,
    mann_whitney_u,
    cliffs_delta,
    holm_bonferroni,
)
from gpuhive.eval.metrics import MetricSummary, summarise, compare
from gpuhive.eval.harness import EvaluationHarness, HarnessConfig
from gpuhive.eval.experiments import (
    AblationStudy,
    TransferStudy,
    OptimalityStudy,
    TargetCheck,
    run_target_check,
)
from gpuhive.eval.report import (
    render_comparison_table,
    render_metric_table,
    render_markdown_report,
    plot_results,
)

__all__ = [
    "ExecutionRecord",
    "ResultSet",
    "bootstrap_ci",
    "median_ci",
    "wilcoxon_signed_rank",
    "mann_whitney_u",
    "cliffs_delta",
    "holm_bonferroni",
    "MetricSummary",
    "summarise",
    "compare",
    "EvaluationHarness",
    "HarnessConfig",
    "AblationStudy",
    "TransferStudy",
    "OptimalityStudy",
    "TargetCheck",
    "run_target_check",
    "render_comparison_table",
    "render_metric_table",
    "render_markdown_report",
    "plot_results",
]
