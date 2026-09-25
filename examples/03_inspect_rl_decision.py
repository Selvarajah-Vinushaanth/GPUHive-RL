#!/usr/bin/env python3
"""
GPUHive Example 3: Inspecting RL Policy Decisions & Explainable AI (XAI)
Demonstrates:
1. Accessing and inspecting the DecisionParams contract emitted by Plane 1.
2. Physics-grounded Explainable AI (XAI) feature attributions.
3. Counterfactual alternative rejection analysis ("Why this and NOT single-GPU?").
4. Interactive What-If simulation across cluster interconnect topologies.
"""

import pprint
import numpy as np
import gpuhive_runtime as gph


def main():
    print("=" * 70)
    print("=== GPUHive Example 3: RL Decision Inspection & Explainable AI (XAI) ===")
    print("=" * 70)

    # 1. Submit a workload
    A = np.random.randn(1024, 1024).astype(np.float32)
    B = np.random.randn(1024, 1024).astype(np.float32)

    print("\n[1] Submitting GEMM Workload (1024x1024)...")
    _, metrics = gph.submit("gemm", {"A": A, "B": B})

    # 2. Extract and inspect the decision dictionary
    decision = metrics.get("decision", {})

    print("\n[2] RL Decision Parameters Emitted by Plane 1:")
    print(f"    - Target Device IDs (GPUs) : {decision.get('selected_gpus')}")
    print(f"    - Work Allocation Head     : {decision.get('work_distribution')}")
    print(f"    - Pipelined Chunk Size     : {decision.get('chunk_size')} bytes")
    print(f"    - Communication Pattern    : {decision.get('comm_path') or decision.get('communication_pattern')}")
    print(f"    - Decision Source / Policy : {decision.get('source', 'rl')} ({decision.get('policy_version', 'v1.0')})")
    print(f"    - SHA-256 Config Hash      : {decision.get('config_hash')}")
    lat_ms = float(decision.get('decision_latency_ms') or metrics.get('t_decision_ms', 0.0))
    print(f"    - RL Policy Decision Latency: {lat_ms:.3f} ms (<1.0 ms budget)")

    if "participating_nodes" in metrics:
        print("\n[+] Multi-Node Distributed Cluster Fleet Verification:")
        print(f"    - Participating Nodes     : {metrics.get('participating_nodes')}")
        print(f"    - Per-Node Execution Times: {metrics.get('node_latencies_ms')}")

    # 3. Explainable AI (XAI) Contract
    print("\n" + "=" * 70)
    print("[3] Explainable AI (XAI) - Decision Explanation Contract:")
    print("=" * 70)

    # Can be accessed directly from metrics["xai"] or synthesized via gph.explain(metrics)
    explanation = gph.explain(metrics)

    print(f"\n🧠 Executive Summary:")
    print(f"   {explanation.summary}")
    print(f"\n📊 Diagnostics:")
    print(f"   - Confidence Score : {explanation.confidence_score * 100:.1f}%")
    print(f"   - Primary Driver   : {explanation.primary_driver}")
    print(f"   - Bottleneck Type  : {explanation.bottleneck_type}")

    # 4. Physics Feature Attributions
    print(f"\n🔬 Physics Feature Importance Waterfall (Top Factors):")
    for a in explanation.attributions:
        sign = "+" if a["score"] > 0 else ""
        print(f"   [{a['importance_pct']:5.1f}%] {a['feature']:<28} | Score: {sign}{a['score']:<5.2f} | Metric: {a['metric_value']}")
        print(f"          Rationale: {a['rationale']}")

    # 5. Counterfactual Reasoning
    print(f"\n⚖️ Contrastive Counterfactual Analysis (Why Not Alternatives?):")
    for cf in explanation.counterfactuals:
        print(f"   - Alternative : {cf['alternative']} [{cf['status']}]")
        print(f"     Penalty     : {cf['latency_delta_ms']} ({cf['speedup_factor']})")
        print(f"     Reason      : {cf['rejection_reason']}")

    # 6. Interactive What-If Simulation
    print("\n" + "=" * 70)
    print("[4] Interactive What-If Scenario Simulation:")
    print("=" * 70)
    sim = gph.simulate_whatif(workload="matmul", size=2048, target_gpus=4, interconnect="nvlink")
    print(f"Scenario    : {sim['scenario']['workload'].upper()} (N={sim['scenario']['size']:,}) on {sim['scenario']['target_gpus']} GPUs via {sim['scenario']['interconnect'].upper()}")
    print(f"Runtime     : {sim['simulation']['predicted_runtime_ms']} ms (vs Single-GPU {sim['simulation']['single_gpu_ref_ms']} ms)")
    print(f"Speedup     : {sim['simulation']['predicted_speedup']}x (Efficiency: {sim['simulation']['effective_efficiency']})")
    print(f"Verdict     : {sim['simulation']['recommendation']}")
    print(f"Narrative   : {sim['explanation']}")
    print("=" * 70)


if __name__ == "__main__":
    main()

