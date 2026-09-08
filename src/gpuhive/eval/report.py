"""Tables and figures.

Plain text and Markdown by default, so a results table is readable in a terminal,
pasteable into the thesis, and diffable between runs.  Matplotlib figures are
produced when matplotlib is installed and skipped with a note when it is not --
the framework's single hard dependency stays NumPy.

Every table states its provenance: which backend produced the numbers, whether
they were measured on hardware or predicted by the cost model, and how many
repetitions stand behind each figure.  A results table that does not say which of
those it is cannot be interpreted.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from gpuhive.core import get_logger
from gpuhive.eval.metrics import Comparison, MetricSummary, compare, summarise
from gpuhive.eval.records import ResultSet

log = get_logger("gpuhive.eval.report")


def _table(rows: Sequence[Sequence[str]], header: Sequence[str], align: str = "") -> str:
    """Fixed-width text table."""
    columns = list(zip(*([header] + [list(r) for r in rows]))) if rows else [header]
    widths = [max(len(str(cell)) for cell in column) for column in columns]
    align = (align + "l" * len(header))[: len(header)]

    def render(cells):
        return "  ".join(
            str(cell).ljust(w) if a == "l" else str(cell).rjust(w)
            for cell, w, a in zip(cells, widths, align)
        )

    lines = [render(header), "  ".join("-" * w for w in widths)]
    lines.extend(render(row) for row in rows)
    return "\n".join(lines)


def _provenance(results: ResultSet) -> str:
    meta = results.metadata
    measured = meta.get("measured", False)
    backend = meta.get("backend", "?")
    config = meta.get("config", {})
    return (
        f"backend={backend} "
        f"({'MEASURED on hardware' if measured else 'PREDICTED by the cost model'}), "
        f"machine={config.get('machine', '?')}, "
        f"{config.get('repeats', '?')} repetitions x "
        f"{len(config.get('load_levels', []))} load levels, "
        f"n={len(results)} records"
    )


def render_metric_table(
    results: ResultSet, policies: Sequence[str] | None = None, *, oracle: str = "exhaustive"
) -> str:
    """Table 4 for every policy."""
    policies = list(policies or results.policies)
    summaries = [summarise(results, p, oracle=oracle) for p in policies]
    rows = []
    for s in summaries:
        rows.append([
            s.policy,
            f"{s.execution_time.point:9.3f}",
            f"[{s.execution_time.low:.3f},{s.execution_time.high:.3f}]",
            f"{s.speedup.point:5.2f}",
            f"{s.utilisation.point:5.1%}",
            f"{s.load_imbalance.point:6.3f}",
            f"{s.comm_overhead.point:5.1%}",
            (f"{s.optimality_gap.point:+6.1%}"
             if math.isfinite(s.optimality_gap.point) else "     -"),
            f"{s.mean_devices:4.2f}",
            f"{s.single_device_rate:5.1%}",
            (f"{s.single_device_accuracy:5.1%}"
             if math.isfinite(s.single_device_accuracy) else "    -"),
            f"{s.fallback_rate:5.1%}",
            f"{s.failure_rate:5.1%}",
            f"{s.decision_latency.point:7.3f}",
        ])
    header = [
        "policy", "time ms", "95% CI", "speedup", "util", "imbal",
        "comm", "opt gap", "devs", "single", "1-dev acc", "fallback", "fail",
        "decide ms",
    ]
    note = ""
    worst_fallback = max((s.fallback_rate for s in summaries), default=0.0)
    if worst_fallback > 0.10:
        # A high fallback rate means Gate 1 is rejecting decisions and
        # substituting the deterministic single-device configuration, so the
        # table is measuring the fallback rather than the policies. Saying so
        # here costs one line and prevents an entire misread run.
        note = (
            f"  WARNING: up to {worst_fallback:.0%} of decisions were rejected by "
            "Gate 1 and replaced by the deterministic fallback.\n"
            "  Those rows describe the fallback, not the policy. Check the "
            "validator's bounds and the snapshot freshness.\n"
        )
    return (
        "Table 4 -- key evaluation metrics\n"
        f"  {_provenance(results)}\n"
        + note
        + "\n"
        + _table(rows, header, align="lrrrrrrrrrrrrr")
    )


def render_comparison_table(
    results: ResultSet,
    policy: str = "rl",
    references: Sequence[str] | None = None,
    metric: str = "total_ms",
) -> str:
    """The headline comparison: one policy against every baseline."""
    from gpuhive.eval.metrics import compare_all

    references = list(references or [p for p in results.policies if p != policy])
    comparisons = compare_all(results, policy, references, metric)
    rows = []
    for c in comparisons:
        holm = c.holm_significant
        marker = (
            "yes" if holm else ("no" if holm is not None else
                                ("yes" if c.test.significant() else "no"))
        )
        rows.append([
            c.reference,
            f"{c.improvement_pct:+7.1f}%",
            f"[{(1-c.ratio.high)*100:+6.1f}, {(1-c.ratio.low)*100:+6.1f}]",
            f"{c.n_pairs:>5}",
            f"{c.test.p_value:.2e}" if math.isfinite(c.test.p_value) else "   -",
            marker,
            f"{c.test.effect_size:+.3f}" if math.isfinite(c.test.effect_size) else "   -",
            c.effect_interpretation,
        ])
    header = [
        "vs baseline", "improvement", "95% CI", "pairs", "p", "sig(Holm)",
        "Cliff's d", "effect",
    ]
    return (
        f"Comparison of '{policy}' against the baselines ({metric})\n"
        f"  {_provenance(results)}\n"
        "  Paired Wilcoxon signed-rank on matched (task, load, repetition); "
        "positive improvement = faster.\n"
        "  Holm-Bonferroni correction applied across the family of comparisons.\n\n"
        + _table(rows, header, align="lrrrrlrl")
    )


def render_breakdown(
    results: ResultSet, by: str = "kernel_class", policy: str | None = None,
    reference: str = "equal",
) -> str:
    """Per-class or per-regime breakdown -- where the gain actually comes from."""
    groups = results.group_by(by)
    rows = []
    for key, subset in sorted(groups.items(), key=lambda kv: str(kv[0])):
        label = key[0]
        available = subset.policies
        target = policy or ("rl" if "rl" in available else available[0])
        if target not in available or reference not in available:
            continue
        c = compare(subset, target, reference)
        s = summarise(subset, target)
        rows.append([
            str(label),
            f"{len(subset):>5}",
            f"{s.execution_time.point:9.3f}",
            f"{s.speedup.point:5.2f}",
            f"{c.improvement_pct:+7.1f}%",
            f"{c.test.p_value:.2e}" if math.isfinite(c.test.p_value) else "   -",
            f"{s.mean_devices:4.2f}",
            f"{s.single_device_rate:5.1%}",
        ])
    header = [by, "n", "time ms", "speedup", f"vs {reference}", "p", "devs", "single"]
    return f"Breakdown by {by}\n\n" + _table(rows, header, align="lrrrrrrr")


def render_crossover(results: ResultSet, policy: str = "rl") -> str:
    """Where multi-device execution stops paying (gap G4).

    The single-device crossover is a first-order effect for small tasks and is
    not portable between machines, so it is reported as a table over size
    regimes rather than asserted as a threshold.
    """
    order = ["tiny", "small", "medium", "large", "huge"]
    groups = results.group_by("size_regime")
    rows = []
    for regime in order:
        subset = groups.get((regime,))
        if subset is None or policy not in subset.policies:
            continue
        s = summarise(subset, policy)
        oracle = (
            summarise(subset, "exhaustive") if "exhaustive" in subset.policies else None
        )
        rows.append([
            regime,
            f"{len(subset.filter(policy=policy)):>5}",
            f"{s.single_device_rate:6.1%}",
            f"{oracle.single_device_rate:6.1%}" if oracle else "     -",
            (f"{s.single_device_accuracy:6.1%}"
             if math.isfinite(s.single_device_accuracy) else "     -"),
            f"{s.speedup.point:5.2f}",
            f"{s.mean_devices:4.2f}",
        ])
    header = [
        "size regime", "n", f"{policy} single", "optimal single",
        "agreement", "speedup", "devices",
    ]
    return (
        "Single-device crossover (gap G4)\n"
        "  'optimal single' is how often the exhaustive optimum used one device;\n"
        "  'agreement' is Table 4's single-GPU decision accuracy.\n\n"
        + _table(rows, header, align="lrrrrrr")
    )


def render_markdown_report(
    results: ResultSet,
    *,
    policy: str = "rl",
    title: str = "RL-Split evaluation",
    extras: Mapping[str, str] | None = None,
) -> str:
    """Full Markdown report, ready to paste into the thesis."""
    parts = [
        f"# {title}",
        "",
        f"*{_provenance(results)}*",
        "",
    ]
    if not results.metadata.get("measured", False):
        parts.extend([
            "> **These numbers are cost-model predictions, not hardware "
            "measurements.** They are valid for comparing policies against each "
            "other under the model, and they are what the pretraining stage "
            "optimises. Absolute times and any claim about achieved hardware "
            "performance require a run with `--backend cuda`.",
            "",
        ])
    parts += [
        "## Headline comparison",
        "",
        "```",
        render_comparison_table(results, policy),
        "```",
        "",
        "## Table 4 metrics",
        "",
        "```",
        render_metric_table(results),
        "```",
        "",
        "## By workload class",
        "",
        "```",
        render_breakdown(results, "kernel_class", policy),
        "```",
        "",
        "## By problem size",
        "",
        "```",
        render_breakdown(results, "size_regime", policy),
        "```",
        "",
        "## By background load",
        "",
        "```",
        render_breakdown(results, "load_level", policy),
        "```",
        "",
        "## Single-device crossover",
        "",
        "```",
        render_crossover(results, policy),
        "```",
        "",
    ]
    for heading, body in (extras or {}).items():
        parts += [f"## {heading}", "", "```", body, "```", ""]
    return "\n".join(parts)


def plot_results(
    results: ResultSet, out_dir: str | Path, *, policy: str = "rl"
) -> list[Path]:
    """Figures, when matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning(
            "matplotlib is not installed; skipping figures. "
            "Install it with `pip install matplotlib` or use the CSV export."
        )
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    policies = results.policies

    # 1. Speedup by policy.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = [results.filter(policy=p).successful().values("speedup") for p in policies]
    data = [d if d.size else np.array([0.0]) for d in data]
    ax.boxplot(data, labels=policies, showfliers=False)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1,
               label="best single GPU")
    ax.set_ylabel("speedup over best single GPU")
    ax.set_title("Speedup by policy")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "speedup_by_policy.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # 2. Speedup against problem size -- where the crossover lives.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    regimes = ["tiny", "small", "medium", "large", "huge"]
    for name in policies:
        xs, ys = [], []
        for i, regime in enumerate(regimes):
            subset = results.filter(policy=name, size_regime=regime).successful()
            values = subset.values("speedup")
            if values.size:
                xs.append(i)
                ys.append(float(np.median(values)))
        if xs:
            ax.plot(xs, ys, marker="o", label=name)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(regimes)))
    ax.set_xticklabels(regimes)
    ax.set_ylabel("median speedup")
    ax.set_xlabel("problem size regime")
    ax.set_title("Speedup against problem size (the single-device crossover)")
    ax.legend(fontsize="small")
    fig.tight_layout()
    path = out_dir / "speedup_by_size.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # 3. Adaptation to background load -- supposition (ii).
    fig, ax = plt.subplots(figsize=(8, 4.5))
    loads = sorted({r.load_level for r in results})
    for name in policies:
        ys = []
        for load in loads:
            values = results.filter(policy=name, load_level=load).successful().values("speedup")
            ys.append(float(np.median(values)) if values.size else np.nan)
        ax.plot(loads, ys, marker="s", label=name)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("background load on one device")
    ax.set_ylabel("median speedup")
    ax.set_title("Adaptation to background load (supposition ii)")
    ax.legend(fontsize="small")
    fig.tight_layout()
    path = out_dir / "speedup_by_load.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # 4. Optimality gap.
    gaps = {p: results.filter(policy=p).successful().values("optimality_gap")
            for p in policies}
    gaps = {p: v for p, v in gaps.items() if v.size}
    if gaps:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.boxplot(list(gaps.values()), labels=list(gaps), showfliers=False)
        ax.axhline(0.0, color="grey", linestyle="--", linewidth=1,
                   label="exhaustive optimum")
        ax.axhline(0.10, color="tab:red", linestyle=":", linewidth=1,
                   label="10% target (Sec. 3.8)")
        ax.set_ylabel("fraction slower than the optimum")
        ax.set_title("Optimality gap")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize="small")
        fig.tight_layout()
        path = out_dir / "optimality_gap.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    log.info("wrote %d figures to %s", len(written), out_dir)
    return written
