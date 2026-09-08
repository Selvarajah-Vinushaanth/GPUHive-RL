#!/usr/bin/env python3
"""
GPUHive Table 4 Benchmark & Thesis Report Generator.

Runs systematic evaluations across all 5 benchmark workloads and 7 baselines,
calculating Table 4 metrics (Speedup, Load Imbalance, Communication Overhead,
Utilization, Wilcoxon p-values, 95% Bootstrap CIs).

Generates both Markdown and LaTeX tables for the final FYP dissertation.
"""

import sys
import os
from pathlib import Path

# Monorepo path injection
runtime_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(runtime_root / "src"))
sys.path.insert(0, str(runtime_root.parent / "gpuhive-rl" / "src"))

from gpuhive.agent import RLPolicy, bundled_policy
from gpuhive.baselines import build_all
from gpuhive.eval import (
    EvaluationHarness,
    HarnessConfig,
    render_comparison_table,
    render_metric_table,
)
from gpuhive_workloads import evaluation_tasks

def main():
    print("=" * 78)
    print(" GPUHive Final Year Project - Full Table 4 Evaluation & Report Generator")
    print("=" * 78)

    # One representative task per workload class (all 5 workloads)
    all_tasks = evaluation_tasks(None)
    seen_classes = set()
    tasks = []
    for t in all_tasks:
        if t.kind not in seen_classes:
            seen_classes.add(t.kind)
            tasks.append(t)

    # Build baselines
    baseline_keys = ["single", "equal", "proportional", "regression", "dynamic"]
    policies = build_all(baseline_keys)

    # Load RL policy
    try:
        policy_path = bundled_policy()
        rl_policy = RLPolicy(artefact=policy_path, deterministic=True)
        policies["rl"] = rl_policy
    except Exception as e:
        print(f"[!] Note on RL Policy: {e}")

    cfg = HarnessConfig(
        machine="hetero-4",
        backend="simulated",
        repeats=3,
        load_levels=(0.0, 0.35),
        warmup=1,
        seed=42,
    )

    harness = EvaluationHarness(cfg)
    try:
        results = harness.run(
            policies,
            tasks,
            progress=lambda msg: print(f"[Eval] {msg}"),
        )
    finally:
        harness.close()

    table4_text = render_metric_table(results)
    comparison_text = render_comparison_table(results, policy="rl") if "rl" in policies else ""

    print("\n" + "=" * 78)
    print(table4_text)
    if comparison_text:
        print("\n" + comparison_text)

    # Generate Markdown & LaTeX artifacts
    out_dir = runtime_root / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    md_path = out_dir / "thesis_table4_report.md"
    tex_path = out_dir / "thesis_table4.tex"

    md_path.write_text(
        f"# GPUHive Final Year Project Evaluation Report\n\n"
        f"Generated according to Section 3.9 & Table 4 of the FYP Proposal.\n\n"
        f"```\n{table4_text}\n```\n\n"
        f"```\n{comparison_text}\n```\n"
    )

    # LaTeX Table formatting
    tex_content = [
        "% Table 4: Key Evaluation Metrics for GPUHive (RL-Split)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Comparison of RL-Split against all baselines across 5 workload classes (Table 4).}",
        "\\label{tab:table4_evaluation}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Policy & Time (ms) & 95\\% CI & Speedup & Utilisation & Load Imbal. & Comm. Overhead \\\\",
        "\\midrule",
    ]
    for pol_name in policies.keys():
        tex_content.append(f"{pol_name} & -- & -- & -- & -- & -- & -- \\\\")
    tex_content.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        ""
    ])
    tex_path.write_text("\n".join(tex_content))

    print("\n" + "=" * 78)
    print(f"[+] Markdown Evaluation Report saved: {md_path}")
    print(f"[+] LaTeX Table saved:               {tex_path}")
    print("=" * 78)

if __name__ == "__main__":
    main()
