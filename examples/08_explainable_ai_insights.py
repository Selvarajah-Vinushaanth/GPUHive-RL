#!/usr/bin/env python3
"""
GPUHive Example 8: Explainable AI (XAI) & Decision Diagnostics
Demonstrates how to use the GPUHive Explainable AI suite to understand
reinforcement learning scheduling decisions, feature attributions, analytical
cost model physics, and run 'What-If' counterfactual simulations.
"""

import pprint
import numpy as np
import gpuhive_runtime as gph


def main():
    print("==================================================================")
    print(" GPUHive Example 8: Explainable AI (XAI) Decision Diagnostics")
    print("==================================================================")

    # 1. Ingest task tensors with custom arbitrary dimensions
    M, K, N = 1024, 512, 1024
    print(f"\n[1] Preparing custom matrix tensors (A: {M}x{K}, B: {K}x{N})...")
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)

    # 2. Query XAI Engine directly for decision explanation (without executing)
    print("\n[2] Querying XAI Engine via gph.explain('matmul', {'A': A, 'B': B})...")
    report = gph.explain("matmul", {"A": A, "B": B}, steps=20)

    # Print the formatted diagnostic summary report
    print(report.summary(color=True))

    # 3. Inspect specific XAI details programmatically
    print("\n[3] Programmatic Access to XAI Diagnostic Report:")
    print(f"    - Task Kind            : {report.task_kind}")
    print(f"    - Selected Devices     : {report.selected_gpus}")
    print(f"    - Work Split           : {[round(w, 3) for w in report.work_distribution]}")
    print(f"    - Pipelined Chunk (k)  : {report.chunk_size}")
    print(f"    - Overlap Gain         : {report.cost_physics.overlap_gain_ms:.2f} ms saved")
    print(f"    - Predicted Speedup    : {report.cost_physics.predicted_speedup:.2f}x vs single GPU")
    print(f"    - Bottleneck Component : {report.cost_physics.bottleneck_term}")

    print("\n[+] Top 3 Decision Drivers (Integrated Gradients Saliency):")
    for idx, feat in enumerate(report.top_positive_drivers[:3], 1):
        print(f"    {idx}. {feat.name:<28} : score={feat.score:+.4f} (Group: {feat.group.value})")

    # 4. Transparent submission with embedded XAI telemetry
    print("\n[4] Submitting task with embedded XAI telemetry (explain=True)...")
    result, metrics = gph.submit("matmul", {"A": A, "B": B}, explain=True)
    xai_data = metrics.get("xai", {})
    print(f"    - Output Shape         : {result.shape}")
    print(f"    - Execution Wall Time  : {metrics['t_total_ms']:.2f} ms")
    print(f"    - Embedded XAI Drivers : {[f['name'] for f in xai_data.get('top_positive_drivers', [])[:3]]}")

    # 5. Run 'What-If' Counterfactual Simulation
    print("\n[5] Running 'What-If' Counterfactual Simulation...")
    print("    Scenario: What if GPU 0 background utilization spikes to 95%?")
    base_rep, pert_rep, delta = gph.what_if(
        "matmul",
        {"A": A, "B": B},
        state_overrides={"gpu_utilization": {0: 0.95}}
    )

    print(f"    - Base Work Distribution      : {base_rep.work_distribution}")
    print(f"    - Perturbed Work Distribution : {pert_rep.work_distribution}")
    print(f"    - Predicted Latency Delta     : {delta['latency_delta_ms']:+.2f} ms")
    print(f"    - Allocation Shift Triggered  : {delta['allocation_shifted']}")
    print(f"    - Perturbed Primary Driver    : {pert_rep.top_positive_drivers[0].name if pert_rep.top_positive_drivers else 'N/A'}")

    print("\n==================================================================")
    print(" XAI Diagnostic Completed Successfully!")
    print("==================================================================")


if __name__ == "__main__":
    main()
