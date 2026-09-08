#!/usr/bin/env python3
"""Train the GPUHive Reinforcement Learning Agent.

Executes the 3-stage training pipeline (Sec. 3.4.1):
  Stage 1: Behaviour Cloning warm-start on capability-proportional splitting
  Stage 2: Fast large-scale pretraining on the calibrated cost model (CPU-only)
  Stage 3: Hardware fine-tuning (activated when NVIDIA GPUs are detected)

Usage:
  python scripts/train_agent.py --steps 50000 --machine hetero-4 --out-dir artifacts/policies
"""

import argparse
import sys
from pathlib import Path

# Ensure src/ is in sys.path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))

from gpuhive.agent.train import PipelineConfig, TrainingPipeline
from gpuhive.core import get_logger

log = get_logger("gpuhive.scripts.train")


def main():
    parser = argparse.ArgumentParser(description="Train GPUHive RL Scheduling Agent")
    parser.add_argument("--steps", type=int, default=20000, help="Pretraining steps on cost model")
    parser.add_argument("--clone-samples", type=int, default=2048, help="Samples for behaviour cloning")
    parser.add_argument("--no-clone", action="store_true", help="Skip behaviour cloning warm start")
    parser.add_argument("--machine", type=str, default="hetero-4", help="Machine configuration preset")
    parser.add_argument("--run-name", type=str, default="rl-split-v1", help="Name for this training run")
    parser.add_argument("--out-dir", type=str, default="artifacts/policies", help="Directory to store artefacts")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--envs", type=int, default=4, help="Parallel environments for CPU pretraining")
    parser.add_argument("--finetune-steps", type=int, default=0, help="Hardware fine-tuning steps (on GPU laptop)")
    args = parser.parse_args()

    print("=" * 60)
    print(" GPUHive RL Agent Training Pipeline (Sec. 3.4.1)")
    print(f" Run name:        {args.run_name}")
    print(f" Target machine:  {args.machine}")
    print(f" Pretrain steps:  {args.steps:,}")
    print(f" Warm-start BC:   {not args.no_clone}")
    print(f" Output dir:      {args.out_dir}/{args.run_name}")
    print("=" * 60)

    cfg = PipelineConfig(
        out_dir=args.out_dir,
        run_name=args.run_name,
        seed=args.seed,
        clone=not args.no_clone,
        clone_samples=args.clone_samples,
        pretrain_steps=args.steps,
        pretrain_machine=args.machine,
        pretrain_envs=args.envs,
        finetune_steps=args.finetune_steps,
    )

    pipeline = TrainingPipeline(cfg)
    results = pipeline.run(progress=lambda msg: print(f"[{args.run_name}] {msg}"))

    print("\n" + "=" * 60)
    print(" Training Pipeline Completed Successfully!")
    print("=" * 60)
    for r in results:
        status = f"skipped ({r.skipped})" if r.skipped else f"{r.steps:,} steps in {r.wall_seconds:.1f}s"
        print(f" - Stage '{r.name}': {status}")
        if r.artefact:
            print(f"   Artefact: {r.artefact}")
    print(f"\nFinal summary written to: {pipeline.out_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()

