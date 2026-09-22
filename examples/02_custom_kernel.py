#!/usr/bin/env python3
"""
GPUHive Example 2: Arbitrary Custom C++/CUDA Kernel Execution
Demonstrates writing an arbitrary mathematical kernel in C++/CUDA and submitting
it to GPUHive via submit_custom(). The kernel passes through Gate 2 security analysis,
is compiled via JIT, cached in the SHA-256 binary cache, and executed across available hardware.
"""

import numpy as np
import gpuhive_runtime as gph

# Define an arbitrary custom kernel (Polynomial + LeakyReLU)
CUSTOM_KERNEL = """
extern "C" void my_custom_poly(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        float x = in[i];
        out[i] = (x > 0.0f) ? (x * x * 2.5f + 1.0f) : (0.05f * x);
    }
}
"""

def main():
    print("=== GPUHive Example 2: Custom C++/CUDA Kernel Execution ===")
    
    # 1. Prepare 1,000,000 input elements
    n_elements = 1_000_000
    print(f"[*] Creating input tensor with {n_elements:,} float32 elements...")
    x = np.random.randn(n_elements).astype(np.float32)
    
    # 2. Submit custom kernel code directly
    print("[*] Submitting custom kernel code to GPUHive via submit_custom()...")
    result, metrics = gph.submit_custom(
        kernel_code=CUSTOM_KERNEL,
        inputs={"x": x},
        output_shape=(n_elements,),
        merge="CONCAT_DIM0"
    )
    
    # 3. Output results and execution metrics
    print("\n[+] Custom Kernel Completed Successfully!")
    print(f"    - Output Array Shape      : {result.shape}")
    print(f"    - First 5 Elements Computed: {result[:5]}")
    print(f"    - Pure Kernel Compute Time: {metrics['t_exec_ms']:.2f} ms")
    print(f"    - Total End-to-End Time   : {metrics['t_total_ms']:.2f} ms")
    print(f"    - Hardware Execution Mode : {metrics.get('hardware_mode')}")
    if "participating_nodes" in metrics:
        print(f"    - Participating Nodes     : {metrics.get('participating_nodes')}")
        print(f"    - Node Compute Latencies  : {metrics.get('node_latencies_ms')}")
    if "decision" in metrics:
        print(f"    - RL Work Distribution    : {metrics['decision'].get('work_distribution')}")
    print(f"    - Gate 2 AST Security     : {'PASSED' if metrics.get('security_gate2_passed') else 'FAILED'}")
    print(f"    - JIT Cached Binary       : {metrics.get('cached_binary')}")

if __name__ == "__main__":
    main()

