"""
GPUHive Runtime Command-Line Interface (CLI).
Allows end users to inspect GPUs, execute workloads, and manage binary caches directly from the terminal.
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np

import gpuhive_runtime as gph
from gpuhive_runtime.cache.binary_cache import BinaryCache
from gpuhive_runtime.bridge.executor import NativeExecutor

def cmd_status(args):
    print("=" * 65)
    print(" GPUHive Runtime System Status")
    print("=" * 65)
    try:
        executor = NativeExecutor()
        count, backend = executor.init_devices()
        print(f"  [+] Active Backend:      {backend}")
        print(f"  [+] Detected Devices:    {count}")
        print(f"  [+] Library Path:        {executor.lib_path}")
    except Exception as e:
        print(f"  [!] Backend Init Error:  {e}")

    cache = BinaryCache()
    index = cache._index
    print(f"  [+] Cached Binaries:     {len(index)} modules")
    print(f"  [+] Cache Directory:     {cache.cache_dir}")
    print("=" * 65)

def cmd_run(args):
    workload = args.workload.lower()
    print(f"[+] Submitting '{workload}' via GPUHive transparent runtime...")

    if workload == "matmul":
        size = args.size or 1024
        print(f"    Generating matrices: {size}x{size}")
        A = np.random.randn(size, size).astype(np.float32)
        B = np.random.randn(size, size).astype(np.float32)
        t0 = time.perf_counter()
        C, metrics = gph.submit("matmul", {"A": A, "B": B})
        lat = (time.perf_counter() - t0) * 1000.0

    elif workload == "conv2d":
        batch = args.batch or 4
        x = np.random.randn(batch, 32, 32, 8).astype(np.float32)
        f = np.random.randn(3, 3, 8, 16).astype(np.float32)
        t0 = time.perf_counter()
        C, metrics = gph.submit("conv2d", {"input": x, "filter": f})
        lat = (time.perf_counter() - t0) * 1000.0

    elif workload == "stencil":
        dim = args.size or 64
        grid = np.random.randn(dim, dim).astype(np.float32)
        t0 = time.perf_counter()
        C, metrics = gph.submit("stencil", {"input": grid, "iterations": 1})
        lat = (time.perf_counter() - t0) * 1000.0

    elif workload == "reduce":
        n = args.size or 1_000_000
        arr = np.random.randn(n).astype(np.float32)
        t0 = time.perf_counter()
        res, metrics = gph.submit("reduce", {"input": arr, "op": "sum"})
        lat = (time.perf_counter() - t0) * 1000.0

    elif workload in ["infer", "batched_infer"]:
        batch = args.batch or 64
        x = np.random.randn(batch, 128).astype(np.float32)
        w = np.random.randn(128, 64).astype(np.float32)
        t0 = time.perf_counter()
        C, metrics = gph.submit("batched_infer", {"input": x, "weights": w})
        lat = (time.perf_counter() - t0) * 1000.0

    else:
        print(f"[!] Unknown workload: {workload}")
        return

    print("\n--- Execution Telemetry ---")
    print(f"  ✓ Total Latency:    {lat:.2f} ms")
    print(f"  ✓ Kernel Compute:   {metrics['t_exec_ms']:.2f} ms")
    print(f"  ✓ Data Transfer:    {metrics['t_comm_ms']:.2f} ms")
    print(f"  ✓ Backend Used:     {metrics['backend']}")
    print(f"  ✓ Config Hash:      {metrics['config_hash']}")
    print(f"  ✓ Cached Binary:    {metrics['cached_binary']}")

def cmd_cache(args):
    cache = BinaryCache()
    if getattr(args, "clear", False):
        cache.clear()
        print("[+] Binary cache cleared.")
        return

    index = cache._index
    print(f"GPUHive Binary Cache ({len(index)} items at {cache.cache_dir}):")
    if not index:
        print("  (cache is empty)")
        return
    for h, meta in index.items():
        print(f"  - Hash: {h[:16]}... | Hits: {meta.get('hits', 0)} | Path: {meta.get('path')}")

def main():
    parser = argparse.ArgumentParser(description="GPUHive Runtime CLI")
    subparsers = parser.add_subparsers(dest="command")

    # status
    subparsers.add_parser("status", help="Inspect GPUs and runtime environment")

    # run
    run_p = subparsers.add_parser("run", help="Execute a workload transparently")
    run_p.add_argument("workload", choices=["matmul", "conv2d", "stencil", "reduce", "infer"], help="Workload name")
    run_p.add_argument("--size", type=int, default=None, help="Dimension or element count")
    run_p.add_argument("--batch", type=int, default=None, help="Batch size")

    # cache
    cache_p = subparsers.add_parser("cache", help="Manage synthesized binary cache")
    cache_p.add_argument("--clear", action="store_true", help="Clear binary cache")
    cache_p.add_argument("--list", action="store_true", help="List cached binaries")

    args = parser.parse_args()
    if args.command == "status":
        cmd_status(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "cache":
        cmd_cache(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
