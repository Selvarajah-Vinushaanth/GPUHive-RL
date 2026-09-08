#!/usr/bin/env python3
"""
GPUHive Example 3: Inspecting RL Policy Scheduling Decisions
Demonstrates how to access and inspect the full DecisionParams contract emitted
by Plane 1 (Decision Plane RL policy) inside the returned metrics dictionary.
"""

import pprint
import numpy as np
import gpuhive_runtime as gph

def main():
    print("=== GPUHive Example 3: Inspecting RL Policy Scheduling Decisions ===")
    
    # 1. Submit a workload
    A = np.random.randn(1024, 1024).astype(np.float32)
    B = np.random.randn(1024, 1024).astype(np.float32)
    
    _, metrics = gph.submit("gemm", {"A": A, "B": B})
    
    # 2. Extract and inspect the decision dictionary
    decision = metrics.get("decision", {})
    
    print("\n[+] Full RL Decision Contract Emitted by Plane 1:")
    pprint.pprint(decision)
    
    print("\n[+] Key RL Policy Hyperparameters & Allocations:")
    print(f"    - Target Device IDs (GPUs) : {decision.get('selected_gpus')}")
    print(f"    - Work Allocation Head     : {decision.get('work_distribution')}")
    print(f"    - Pipelined Chunk Size (B) : {decision.get('chunk_size')} bytes")
    print(f"    - P2P / NCCL Routing Path  : {decision.get('communication_pattern')}")
    print(f"    - SHA-256 Config Hash      : {decision.get('config_hash')}")
    print(f"    - RL Policy Decision Latency: {metrics.get('t_decision_ms', 0.0):.3f} ms (<1.0 ms budget)")

if __name__ == "__main__":
    main()

