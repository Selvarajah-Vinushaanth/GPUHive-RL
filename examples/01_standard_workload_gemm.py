#!/usr/bin/env python3
"""
GPUHive Example 1: Standard Predefined Workload (GEMM)
Demonstrates transparent execution of standard matrix multiplication across GPUs.
"""

import numpy as np
import gpuhive_runtime as gph

def main():
    print("=== GPUHive Example 1: Standard Workload Execution (GEMM) ===")
    
    # 1. Prepare input tensors
    matrix_dim = 1024
    print(f"[*] Generating random input matrices A and B of size ({matrix_dim}, {matrix_dim})...")
    A = np.random.randn(matrix_dim, matrix_dim).astype(np.float32)
    B = np.random.randn(matrix_dim, matrix_dim).astype(np.float32)
    
    # 2. Transparent submission: RL policy determines optimal GPU partitioning & pipelining
    print("[*] Submitting task via transparent gpuhive.submit() API...")
    C, metrics = gph.submit("gemm", {"A": A, "B": B})
    
    # 3. Output results and execution metrics
    print("\n[+] Task Completed Successfully!")
    print(f"    - Output Matrix Shape     : {C.shape}")
    print(f"    - Total End-to-End Latency: {metrics['t_total_ms']:.2f} ms")
    print(f"    - Pure Kernel Compute Time: {metrics['t_exec_ms']:.2f} ms")
    print(f"    - Communications Latency  : {metrics['t_comm_ms']:.2f} ms")
    print(f"    - Hardware Execution Mode : {metrics.get('hardware_mode')}")
    if "participating_nodes" in metrics:
        print(f"    - Participating Nodes     : {metrics.get('participating_nodes')}")
        print(f"    - Node Compute Latencies  : {metrics.get('node_latencies_ms')}")
    if "decision" in metrics:
        print(f"    - RL Work Distribution    : {metrics['decision'].get('work_distribution')}")
    print(f"    - Gate 2 AST Verification : {'PASSED' if metrics.get('security_gate2_passed') else 'FAILED'}")
    print(f"    - Binary Cache Hash       : {metrics.get('binary_cache_hit')}")

if __name__ == "__main__":
    main()
