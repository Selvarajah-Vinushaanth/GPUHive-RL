#!/usr/bin/env python3
"""
GPUHive Example 7: Multi-Node Multi-GPU Cluster Execution
Demonstrates distributed execution across multiple networked GPU servers
(e.g., gpuhive1, gpuhive2, gpuhive3).
"""

import sys
import numpy as np
import gpuhive_runtime as gph
from gpuhive_runtime.cluster.manager import ClusterManager


def main():
    print("==================================================================")
    print("      GPUHive Multi-Node Multi-GPU Fleet Execution Test           ")
    print("==================================================================")

    # 1. Inspect cluster topology and connectivity
    print("\n[*] Probing cluster nodes from cluster.yaml or GPUHIVE_NODES...")
    cm = ClusterManager()
    nodes = cm.probe_cluster()

    print(f"\n{'Node':<10} {'Host Address':<22} {'Status':<10} {'Ping':<10} {'GPUs'}")
    print("-" * 66)
    online_count = 0
    for n in nodes:
        status_str = "ONLINE" if n.online else "OFFLINE"
        ping_str = f"{n.ping_ms:.1f} ms" if n.online else "N/A"
        gpu_summary = ", ".join(f"{g.get('name', 'GPU')} ({g.get('vram_total_mb', 0)}MB)" for g in n.gpus) if n.gpus else ("Local Host" if n.is_local else "None detected")
        print(f"{n.name:<10} {n.host + ':' + str(n.port):<22} {status_str:<10} {ping_str:<10} {gpu_summary}")
        if n.online:
            online_count += 1
    print("-" * 66)
    print(f"[+] Active Cluster Nodes: {online_count}/{len(nodes)}")

    # 2. Prepare distributed workload (GEMM / Matrix Multiplication)
    N = 2048
    print(f"\n[*] Generating test matrices A and B of size ({N}, {N}) [~{N*N*4/(1024*1024):.1f} MB each]...")
    A = np.random.randn(N, N).astype(np.float32)
    B = np.random.randn(N, N).astype(np.float32)

    # 3. Submit transparently across cluster
    print("[*] Submitting workload via transparent gph.submit('gemm')...")
    C, metrics = gph.submit("gemm", {"A": A, "B": B})

    # 4. Numerical verification
    print("\n[*] Verifying numerical correctness against local reference...")
    ref = np.matmul(A, B)
    max_abs_diff = float(np.max(np.abs(C - ref)))
    is_correct = max_abs_diff < 1e-2

    print("\n[+] Execution Completed!")
    print(f"    - Output Shape            : {C.shape}")
    print(f"    - Execution Mode          : {metrics.get('hardware_mode')}")
    print(f"    - Participating Nodes     : {metrics.get('participating_nodes', ['local'])}")
    print(f"    - Total End-to-End Latency: {metrics.get('t_total_ms', 0):.2f} ms")
    if "node_latencies_ms" in metrics:
        print("    - Per-Node Latencies      :")
        for node_name, lat in metrics["node_latencies_ms"].items():
            print(f"        * {node_name:<10} : {lat:.2f} ms")
    print(f"    - Max Absolute Difference : {max_abs_diff:.6e} ({'PASSED' if is_correct else 'CHECK TOLERANCE'})")
    print("==================================================================")


if __name__ == "__main__":
    main()

