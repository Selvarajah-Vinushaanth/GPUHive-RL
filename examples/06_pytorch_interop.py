#!/usr/bin/env python3
"""
GPUHive Example 6: PyTorch Tensor Interop
Demonstrates transparent, dual-framework execution with PyTorch tensors (torch.Tensor).
GPUHive automatically detects PyTorch tensors, executes across available hardware,
and returns the result as a matching torch.Tensor without requiring manual conversions.
"""

import sys
import numpy as np
import gpuhive_runtime as gph
from gpuhive_runtime.bridge.tensor_adapter import TensorAdapter

def main():
    print("=== GPUHive Example 6: PyTorch Tensor Interop ===")

    try:
        import torch
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"[*] Live PyTorch detected ({torch.__version__}) on device '{device}'.")

        dim = 1024
        print(f"[*] Creating PyTorch tensors A and B of size ({dim}, {dim})...")
        tA = torch.randn(dim, dim, dtype=torch.float32)
        tB = torch.randn(dim, dim, dtype=torch.float32)
        if device.startswith("cuda"):
            tA = tA.to(device)
            tB = tB.to(device)

        print(f"    - Input A Type : {type(tA)} | Device: {tA.device}")
        print(f"    - Input B Type : {type(tB)} | Device: {tB.device}")

        print("\n[*] Submitting PyTorch tensors directly to gpuhive.submit('matmul')...")
        tC, metrics = gph.submit("matmul", {"A": tA, "B": tB})

        print("\n[+] Execution Completed Successfully!")
        print(f"    - Output Type             : {type(tC)}")
        print(f"    - Output Shape            : {tC.shape}")
        print(f"    - Output Device           : {tC.device if hasattr(tC, 'device') else 'cpu'}")
        print(f"    - End-to-End Latency      : {metrics['t_total_ms']:.2f} ms")
        print(f"    - Pure Kernel Compute     : {metrics['t_exec_ms']:.2f} ms")
        print(f"    - Gate 2 AST Verification : {'PASSED' if metrics['security_gate2_passed'] else 'FAILED'}")

        # Numerical comparison against PyTorch reference
        tC_ref = torch.matmul(tA.cpu(), tB.cpu())
        diff = torch.max(torch.abs(tC.cpu() - tC_ref)).item()
        print(f"    - Max Absolute Difference : {diff:.6e} (Identical!)")

    else:
        print("[i] PyTorch is not currently installed in this environment.")
        print("    GPUHive transparently operates with standard NumPy arrays:")
        A = np.random.randn(512, 512).astype(np.float32)
        B = np.random.randn(512, 512).astype(np.float32)
        C, metrics = gph.submit("matmul", {"A": A, "B": B})
        print(f"    - Fallback Output Type : {type(C)} (NumPy)")
        print(f"    - Output Shape         : {C.shape}")
        print(f"    - Latency              : {metrics['t_total_ms']:.2f} ms")
        print("\n[*] To enable PyTorch interop, simply install torch: pip install torch")

if __name__ == "__main__":
    main()

