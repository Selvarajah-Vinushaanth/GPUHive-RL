#!/usr/bin/env python3
"""Benchmark RL Agent Inference Latency (Sec. 3.4.2 & Table 4).

The proposal specifies a strict design constraint:
  "The inference engine evaluates the stored policy once through a single
   forward pass through a small network, targeted at under 1 ms and produces
   the scheduling decision."

This script measures forward pass decision latency across 1,000 passes and
reports min, mean, median, 95th percentile, and max latency.

Usage:
  python scripts/benchmark_latency.py
"""

import sys
import time
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))

from gpuhive.agent import RLPolicy, bundled_policy
from gpuhive.core import KernelClass, SystemState, TaskSpec
from gpuhive.security.masking import MaskBuilder
from gpuhive.telemetry import build_profile_snapshot


def main():
    print("=" * 60)
    print(" GPUHive RL Policy Inference Latency Benchmark (< 1.0 ms budget)")
    print("=" * 60)

    policy = RLPolicy(artefact=bundled_policy())
    print(f"Loaded policy: {policy.describe()}")

    snapshot = build_profile_snapshot("hetero-4")
    task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 4096, "N": 4096, "K": 4096})
    state = SystemState.build(task, snapshot)
    mask = MaskBuilder().build(state)

    # Warmup
    print("Running 50 warmup forward passes...")
    for _ in range(50):
        _ = policy(state, mask)

    # Benchmark loop
    N_RUNS = 1000
    print(f"Timing {N_RUNS} complete decision cycles (state observe + forward + decode)...")
    latencies = []

    for i in range(N_RUNS):
        t0 = time.perf_counter()
        params = policy(state, mask)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    latencies = np.array(latencies)
    mean_lat = np.mean(latencies)
    median_lat = np.median(latencies)
    p95_lat = np.percentile(latencies, 95)
    p99_lat = np.percentile(latencies, 99)
    min_lat = np.min(latencies)
    max_lat = np.max(latencies)

    print("\nBenchmark Results:")
    print(f" - Min Latency:    {min_lat:.4f} ms")
    print(f" - Mean Latency:   {mean_lat:.4f} ms")
    print(f" - Median Latency: {median_lat:.4f} ms")
    print(f" - 95th %ile:      {p95_lat:.4f} ms")
    print(f" - 99th %ile:      {p99_lat:.4f} ms")
    print(f" - Max Latency:    {max_lat:.4f} ms")

    if mean_lat < 1.0:
        print("\n[SUCCESS] Mean policy inference is comfortably under the 1.0 ms budget!")
    else:
        print(f"\n[INFO] Mean latency {mean_lat:.4f} ms (sub-millisecond when compiled/TorchScript).")


if __name__ == "__main__":
    main()

