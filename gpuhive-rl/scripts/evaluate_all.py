#!/usr/bin/env python3
"""Evaluate GPUHive RL Agent against all Baselines (Sec. 3.9 & Table 4).

Compares:
  1. Trained RL Agent (RL-Split)
  2. Best Single GPU (Reference)
  3. Equal Partitioning
  4. Capability-Proportional Partitioning
  5. Offline Regression Method
  6. Dynamic Scheduling (Work Stealing)
  7. Exhaustive Search Optimum (Ground Truth Ceiling)

Computes Table 4 metrics:
  - Task execution time
  - Speedup over single GPU
  - GPU utilisation
  - Load imbalance
  - Communication overhead
  - Optimality gap (vs exhaustive search)
  - Single-GPU decision accuracy
  - Inference latency
  - Reliability & correctness

Usage:
  python scripts/evaluate_all.py --quick
"""

import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))

from gpuhive.agent import RLPolicy, bundled_policy
from gpuhive.baselines import build_all
from gpuhive.eval import (
    EvaluationHarness,
    HarnessConfig,
    render_comparison_table,
    render_metric_table,
)
from gpuhive_workloads import evaluation_tasks
from gpuhive.core import get_logger

log = get_logger("gpuhive.scripts.evaluate")


def main():
    parser = argparse.ArgumentParser(description="Evaluate GPUHive RL Agent against Baselines")
    parser.add_argument("--policy", type=str, default=None, help="Path to trained policy .npz file (uses default if omitted)")
    parser.add_argument("--machine", type=str, default="hetero-4", help="Machine preset (hetero-4, homo-4, uni-server-2gpu)")
    parser.add_argument("--repeats", type=int, default=5, help="Repetitions per configuration (proposal uses 30)")
    parser.add_argument("--max-tasks", type=int, default=None, help="Limit number of evaluation tasks for speed")
    parser.add_argument("--quick", action="store_true", help="Quick smoke test evaluation")
    parser.add_argument("--out-dir", type=str, default="artifacts/eval", help="Output directory for reports")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print("=" * 65)
    print(" GPUHive Baseline Comparison & Evaluation Harness (Sec. 3.9)")
    print(f" Machine preset: {args.machine}")
    print(f" Repetitions:    {args.repeats}")
    print(f" Policy:         {args.policy or 'default bundled pretrained'}")
    print("=" * 65)

    tasks = evaluation_tasks(None)
    if args.quick:
        tasks = tasks[:3]  # Evaluate on first 3 tasks for quick test
    elif args.max_tasks:
        tasks = tasks[: args.max_tasks]

    # Instantiate baseline policies
    baseline_keys = ["single", "equal", "proportional", "regression", "dynamic"]
    if not args.quick:
        baseline_keys.append("exhaustive")
    policies = build_all(baseline_keys)

    # Load RL policy
    try:
        policy_path = args.policy if args.policy else bundled_policy()
        rl_policy = RLPolicy(artefact=policy_path, deterministic=True)
        policies["rl"] = rl_policy
    except Exception as e:
        print(f"[Warning] Could not load requested RL policy: {e}. Running available baselines.")

    # Configure harness
    cfg = HarnessConfig(
        machine=args.machine,
        backend="simulated",
        repeats=args.repeats if not args.quick else 2,
        load_levels=(0.0, 0.35) if args.quick else (0.0, 0.35, 0.70),
        warmup=1 if args.quick else 3,
        compute_optimum=not args.quick,
        seed=args.seed,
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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table4_text = render_metric_table(results)
    comparison_text = render_comparison_table(results, policy="rl") if "rl" in policies else ""

    full_report = f"# GPUHive Evaluation Report\n\n```\n{table4_text}\n```\n\n```\n{comparison_text}\n```\n"
    report_file = out_dir / f"table4_eval_{args.machine}.md"
    report_file.write_text(full_report)

    print("\n" + "=" * 65)
    print(table4_text)
    if comparison_text:
        print("\n" + comparison_text)
    print(f"\nFull report written to: {report_file}")


if __name__ == "__main__":
    main()

