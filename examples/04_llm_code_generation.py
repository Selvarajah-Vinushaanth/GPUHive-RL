#!/usr/bin/env python3
"""
GPUHive Example 4: LLM-Assisted Automated CUDA Code Generation
Demonstrates how a programmer can describe a custom mathematical operation
in plain English, have the LLM (Google Gemini / Local Ollama) generate the CUDA kernel,
validate it through Security Gate 2, compile via JIT, and execute across GPUs.
"""

import os
import numpy as np
import gpuhive_runtime as gph
from gpuhive.codegen.providers import open_provider, extract_code

def main():
    print("=== GPUHive Example 4: LLM-Assisted CUDA Code Generation ===")

    # 1. Prepare input data
    n_elements = 500_000
    print(f"[*] Generating input tensor with {n_elements:,} float32 elements...")
    x = np.random.randn(n_elements).astype(np.float32)

    # 2. English description of the desired mathematical operation
    math_prompt = (
        "Compute polynomial and activation: if x > 0, return 2.5 * x * x + 1.0; "
        "otherwise, return 0.05 * x."
    )
    print(f"\n[*] User prompt: \"{math_prompt}\"")

    # Check if Gemini API key or Ollama is available
    api_key = os.environ.get("GEMINI_API_KEY")
    ollama_provider = os.environ.get("GPUHIVE_LLM_PROVIDER", "").lower() == "ollama"

    if api_key or ollama_provider:
        provider = "gemini" if api_key else "ollama"
        ollama_model = os.environ.get("GPUHIVE_OLLAMA_MODEL", "qwen2.5-coder:7b")
        if provider == "gemini":
            print("\n[*] Live GEMINI_API_KEY detected! Querying Gemini to generate CUDA kernel...")
        else:
            print(f"\n[*] Local Ollama LLM provider detected! Querying local model '{ollama_model}'...")

        result, metrics = gph.submit_llm(
            prompt=math_prompt,
            inputs={"x": x},
            output_shape=(n_elements,),
            provider=provider,
            api_key=api_key,
            model=ollama_model if provider == "ollama" else None
        )
        print("\n[+] LLM Code Generation & Execution Succeeded!")
        print(f"    - LLM Provider       : {metrics.get('llm_provider')}")
        if metrics.get("llm_cache_hit"):
            print(f"    - LLM Prompt Cache   : HIT (0.00 ms - skipped API call!)")
        else:
            print(f"    - LLM Query Latency  : {metrics.get('llm_latency_ms', 0):.2f} ms")
        print(f"    - Security Gate 2    : PASSED (No dangerous syscalls)")
        print(f"    - Output Shape       : {result.shape}")
        print(f"    - Execution Time     : {metrics.get('t_exec_ms', 0):.2f} ms")
        print(f"    - Hardware Mode      : {metrics.get('hardware_mode', 'NATIVE')}")
        if "participating_nodes" in metrics:
            print(f"    - Participating Nodes: {metrics.get('participating_nodes')}")
        print(f"    - JIT Cached Binary  : {metrics.get('cached_binary')}")
        print("\n[+] LLM-Generated CUDA Source Code:")
        print("-" * 50)
        print(metrics.get("generated_code"))
        print("-" * 50)

    else:
        print("\n[i] Note: Neither GEMINI_API_KEY nor GPUHIVE_LLM_PROVIDER=ollama set.")
        print("    To run with a live LLM, run: export GEMINI_API_KEY=\"your_key_here\"")
        print("    Or for local open-source models: export GPUHIVE_LLM_PROVIDER=\"ollama\"")
        print("\n[*] Demonstrating direct programmatic LLM codegen flow (dry-run/template):")

        # Programmatic LLM interface
        provider = open_provider("template")
        print(f"    - Active Provider : {provider.name}")

        sample_llm_cuda = """extern "C" void my_custom_kernel(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        float val = in[i];
        out[i] = (val > 0.0f) ? (2.5f * val * val + 1.0f) : (0.05f * val);
    }
}"""
        print("\n[*] Submitting LLM synthesized kernel to GPUHive...")
        result, metrics = gph.submit_custom(
            kernel_code=sample_llm_cuda,
            inputs={"x": x},
            output_shape=(n_elements,)
        )

        print("[+] Execution Succeeded!")
        print(f"    - Hardware Mode      : {metrics.get('hardware_mode', 'NATIVE')}")
        if "participating_nodes" in metrics:
            print(f"    - Participating Nodes: {metrics.get('participating_nodes')}")
        print(f"    - Security Gate 2    : PASSED")
        print(f"    - Output Shape       : {result.shape}")
        print(f"    - First 5 Results    : {result[:5]}")
        print(f"    - JIT Cached Binary  : {metrics.get('cached_binary')}")

if __name__ == "__main__":
    main()

