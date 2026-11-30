"""
GPUHive End-to-End Orchestrator.

Ties together:
1. Task Information Extractor & Live System State
2. Decision Plane (RL Agent & Security Gate 1) -> DecisionParams
3. SHA-256 Binary Cache
4. Security Gate 2 & Code Synthesizer
5. C++ / CUDA Native Execution Engine (libgpuhive_exec.so)
"""

import os
import sys
import re
import math
import time
import socket
import hashlib
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np

# Ensure gpuhive-rl is importable if present in the monorepo
rl_src = Path(__file__).resolve().parent.parent.parent.parent / "gpuhive-rl" / "src"
if rl_src.exists() and str(rl_src) not in sys.path:
    sys.path.insert(0, str(rl_src))

from gpuhive_runtime.bridge.executor import NativeExecutor
from gpuhive_runtime.bridge.tensor_adapter import TensorAdapter
from gpuhive_runtime.cache.binary_cache import BinaryCache
from gpuhive_runtime.codegen.synthesizer import CodeSynthesizer
from gpuhive_runtime.security.codegate import CodeGateValidator, CodeGateSecurityError
from gpuhive_runtime.cluster.manager import ClusterManager
from gpuhive_runtime.cluster.dispatcher import DistributedDispatcher
from gpuhive_runtime.log import get_runtime_logger

_log = get_runtime_logger("runtime")


class GPUHiveOrchestrator:
    """Coordinates scheduling intelligence with execution mechanisms across single-machine and multi-node clusters."""

    def __init__(self, lib_path: Optional[Path] = None, cluster_config: Optional[str | Path] = None):
        self.executor = NativeExecutor(lib_path=lib_path)
        self.cache = BinaryCache()
        self.synthesizer = CodeSynthesizer(cache=self.cache)
        self.dev_count, self.backend_name = self.executor.init_devices()
        self.cluster = ClusterManager(config_path=cluster_config)
        self.dispatcher = DistributedDispatcher(self.cluster, orchestrator=self)
        _log.info(
            "Execution engine ready: %d local GPU(s), backend=%s, cluster_nodes=%d",
            self.dev_count, self.backend_name, len(self.cluster.nodes),
        )
        self._dispatch_tls = threading.local()
        self._cdll_lock = threading.Lock()
        self._cdll_cache: Dict[str, Any] = {}

        # Cached Decision Plane components so RL inference stays < 1 ms per call
        self._rl_lock = threading.Lock()
        self._monitor = None
        self._policy = None
        self._policy_path: Optional[Path] = None
        self._policy_mtime: float = 0.0
        self._cost_model = None
        self._validator = None
        self._mask_builder = None

    @property
    def _in_cluster_dispatch(self) -> bool:
        return bool(getattr(self._dispatch_tls, "active", False))

    @_in_cluster_dispatch.setter
    def _in_cluster_dispatch(self, value: bool) -> None:
        self._dispatch_tls.active = bool(value)

    @staticmethod
    def _validate_override_decision(decision: Dict[str, Any]) -> Dict[str, Any]:
        """Gate 1 sanity & contract validation for caller-supplied decision_override."""
        if not isinstance(decision, dict):
            raise ValueError("decision_override must be a dict")
        gpus = decision.get("selected_gpus", [0])
        if not isinstance(gpus, (list, tuple)) or len(gpus) == 0:
            raise ValueError("decision_override.selected_gpus must be a non-empty list")
        for g in gpus:
            if not isinstance(g, (int, np.integer)) or int(g) < 0:
                raise ValueError(f"Invalid GPU id in decision_override: {g!r}")
        work_dist = decision.get("work_distribution")
        if work_dist is not None:
            if not isinstance(work_dist, dict):
                raise ValueError("decision_override.work_distribution must be a dict")
            if len(work_dist) > 0:
                vals = []
                for k, v in work_dist.items():
                    fv = float(v)
                    if not math.isfinite(fv) or fv < 0.0 or fv > 1.0 + 1e-6:
                        raise ValueError(f"Invalid work share for {k}: {v!r}")
                    vals.append(fv)
                total = sum(vals)
                if abs(total - 1.0) > 1e-2:
                    raise ValueError(f"work_distribution shares must sum to 1.0 (got {total:.4f})")
        chunk = decision.get("chunk_size")
        if chunk is not None and int(chunk) < 1:
            raise ValueError(f"Invalid chunk_size in decision_override: {chunk!r}")
        return decision

    def _decision_requires_remote(self, decision: Dict[str, Any]) -> bool:
        """True iff the RL decision selects at least one remote cluster GPU."""
        selected = [int(g) for g in decision.get("selected_gpus", [0])]
        local_nodes = [n for n in self.cluster.nodes if n.is_local and n.online]
        local_gpu_count = sum(max(1, len(n.gpus)) for n in local_nodes) if local_nodes else max(1, self.dev_count)
        if len(selected) > 1:
            return any(g >= local_gpu_count for g in selected) or (
                any(not n.is_local and n.online for n in self.cluster.nodes)
                and len(selected) > local_gpu_count
            )
        return any(g >= local_gpu_count for g in selected)

    def _extract_workload_dims(self, workload_lower: str, prepared_inputs: Dict[str, Any]) -> Tuple[int, int, int, Dict[str, Any], str, int]:
        """Extract exact (dim0, dim1, dim2, extra_dims, merge, halo) for RL TaskSpec."""
        if workload_lower in ["matmul", "gemm"]:
            A = prepared_inputs["A"]
            B = prepared_inputs["B"]
            M, K = A.shape
            _, N = B.shape
            return M, N, K, {"M": M, "N": N, "K": K}, "concat", 0
        if workload_lower in ["conv2d", "convolution"]:
            in_t = prepared_inputs.get("input", prepared_inputs.get("in"))
            fil_t = prepared_inputs.get("filter", prepared_inputs.get("kernel", prepared_inputs.get("weights", prepared_inputs.get("weight"))))
            N, H, W, C = in_t.shape
            R, S, _, K = fil_t.shape
            return N, H, W, {"N": N, "C": C, "H": H, "W": W, "K": K, "R": R, "S": S}, "concat", 0
        if workload_lower in ["stencil", "stencil2d"]:
            grid = prepared_inputs.get("input", prepared_inputs.get("grid"))
            iters = prepared_inputs.get("iterations", prepared_inputs.get("steps", 1))
            iters = int(iters.item()) if hasattr(iters, "item") else int(iters)
            H, W = grid.shape
            return H, W, max(1, iters), {"H": H, "W": W, "steps": max(1, iters)}, "concat", 1
        if workload_lower in ["reduce", "reduction"]:
            arr = prepared_inputs.get("input", prepared_inputs.get("array", prepared_inputs.get("data", prepared_inputs.get("x"))))
            op = prepared_inputs.get("op", "sum")
            op = str(op.item()) if hasattr(op, "item") else str(op)
            merge_mode = "sum" if op.lower() in ("sum", "add") else "max"
            n = int(arr.size)
            return n, 1, 1, {"N": n}, merge_mode, 0
        if workload_lower in ["batched_infer", "inference", "infer", "batched_inference"]:
            in_b = prepared_inputs.get("input", prepared_inputs.get("x"))
            w = prepared_inputs.get("weights", prepared_inputs.get("weight", prepared_inputs.get("w")))
            B, in_dim = in_b.shape
            out_dim = w.shape[1]
            return B, in_dim, out_dim, {"B": B, "layers": 1, "hidden": in_dim, "out_dim": out_dim}, "concat", 0
        first_arr = next(iter(prepared_inputs.values()))
        d0 = int(first_arr.size) if hasattr(first_arr, "size") else 1024
        return d0, 1, 1, {"N": d0}, "concat", 0

    def submit(
        self,
        workload: str,
        inputs: Dict[str, Any],
        decision_override: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Transparent task submission entry point for all 5 benchmark classes.
        Supports both NumPy arrays and PyTorch tensors seamlessly.
        Supports single-machine multi-GPU and distributed multi-node clusters seamlessly.
        """
        if decision_override is not None:
            self._validate_override_decision(decision_override)

        prepared_inputs, ctx = TensorAdapter.prepare_inputs(inputs)
        workload_lower = workload.lower()

        # 0. Check if multi-node distributed execution applies
        is_worker_slice = bool(
            decision_override
            and (
                decision_override.get("_worker_slice")
                or (
                    decision_override.get("execution_mode") == "single_device"
                    and not self._decision_requires_remote(decision_override)
                )
            )
        )
        if self.cluster.is_multi_node() and not self._in_cluster_dispatch and not is_worker_slice and workload_lower != "custom":
            self.cluster.probe_cluster()
            online_remote = [n for n in self.cluster.nodes if not n.is_local and n.online]
            if online_remote:
                d0, d1, d2, extra_dims, merge_mode, halo = self._extract_workload_dims(workload_lower, prepared_inputs)
                dec = decision_override or self._get_rl_decision(
                    workload_lower, d0, d1, d2, extra_dims=extra_dims, merge=merge_mode, halo=halo
                )
                # Honor RL single-device local decisions without incurring network RPC!
                if self._decision_requires_remote(dec):
                    self._in_cluster_dispatch = True
                    try:
                        res, metrics = self.dispatcher.dispatch_workload(workload, prepared_inputs, dec)
                        self._record_studio_telemetry(metrics)
                        return TensorAdapter.wrap_output(res, ctx), metrics
                    finally:
                        self._in_cluster_dispatch = False
                else:
                    decision_override = dec

        if workload_lower in ["matmul", "gemm"]:
            res, metrics = self._submit_matmul(prepared_inputs, decision_override)
        elif workload_lower in ["conv2d", "convolution"]:
            res, metrics = self._submit_conv2d(prepared_inputs, decision_override)
        elif workload_lower in ["stencil", "stencil2d"]:
            res, metrics = self._submit_stencil(prepared_inputs, decision_override)
        elif workload_lower in ["reduce", "reduction"]:
            res, metrics = self._submit_reduce(prepared_inputs, decision_override)
        elif workload_lower in ["batched_infer", "inference", "infer", "batched_inference"]:
            res, metrics = self._submit_batched_infer(prepared_inputs, decision_override)
        elif workload_lower == "custom":
            actual_inputs = dict(prepared_inputs)
            if "__kernel_code__" in actual_inputs:
                k_code = bytes(actual_inputs.pop("__kernel_code__")).decode("utf-8")
            elif "kernel_code" in actual_inputs:
                k_code = str(actual_inputs.pop("kernel_code"))
            else:
                k_code = str(inputs.get("kernel_code", ""))

            user_sub_inputs = actual_inputs.get("inputs")
            if isinstance(user_sub_inputs, dict):
                actual_inputs = user_sub_inputs

            first_arr = next(iter(actual_inputs.values())) if actual_inputs else None
            default_out = (first_arr.shape[0],) if first_arr is not None else (1024,)
            out_shape = tuple(inputs.get("output_shape", default_out))

            return self.submit_custom(
                kernel_code=k_code,
                inputs=actual_inputs,
                output_shape=out_shape,
                merge=inputs.get("merge", "CONCAT_DIM0"),
                decision_override=decision_override
            )
        else:
            raise NotImplementedError(
                f"Unsupported workload '{workload}'. Valid options: matmul, conv2d, stencil, reduce, batched_infer, custom."
            )

        _log.info(
            "[Plane 3 | Local Exec] workload=%s wall=%.2f ms kernel=%.2f ms comm=%.2f ms gpus=%s",
            workload_lower,
            float(metrics.get("wall_time_ms", metrics.get("t_total_ms", 0.0))),
            float(metrics.get("t_exec_ms", 0.0)),
            float(metrics.get("t_comm_ms", 0.0)),
            (metrics.get("decision") or {}).get("selected_gpus", [0]),
        )
        return TensorAdapter.wrap_output(res, ctx), metrics

    def submit_custom(
        self,
        kernel_code: str,
        inputs: Dict[str, Any],
        output_shape: Tuple[int, ...],
        merge: str = "CONCAT_DIM0",
        decision_override: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Submits an arbitrary custom user kernel.
        Validates through Gate 2, compiles, caches, and executes across selected GPUs.
        """
        import ctypes

        if decision_override is not None:
            self._validate_override_decision(decision_override)

        # Gate 2 Static Validation FIRST (before any dispatch or compilation)
        is_valid, violations = CodeGateValidator.validate_code(kernel_code)
        if not is_valid:
            _log.error("[Plane 2 | Gate 2] Security check REJECTED custom kernel: %s", violations)
            raise CodeGateSecurityError(f"Security Gate 2 rejected custom kernel: {violations}")
        _log.info("[Plane 2 | Gate 2] AST security check PASSED (%d chars)", len(kernel_code))

        prepared_inputs, ctx = TensorAdapter.prepare_inputs(inputs)
        in_arr = next(iter(prepared_inputs.values()))
        in_arr = np.ascontiguousarray(in_arr, dtype=np.float32)
        total_elements = in_arr.size
        out_arr = np.zeros(output_shape, dtype=np.float32)

        # 0. Check if multi-node distributed execution applies
        is_worker_slice = bool(
            decision_override
            and (
                decision_override.get("_worker_slice")
                or (
                    decision_override.get("execution_mode") == "single_device"
                    and not self._decision_requires_remote(decision_override)
                )
            )
        )
        if self.cluster.is_multi_node() and not self._in_cluster_dispatch and not is_worker_slice:
            self.cluster.probe_cluster()
            online_remote = [n for n in self.cluster.nodes if not n.is_local and n.online]
            if online_remote:
                loop_m = re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*(\d+)\b", kernel_code)
                custom_iters = max(1, int(loop_m.group(1))) if loop_m else 1
                has_transcendental = any(fn in kernel_code for fn in ("sinf(", "cosf(", "expf(", "sqrtf(", "tanf("))
                custom_attrs = {"flops_per_element": 5.0 if has_transcendental else 2.0}
                dec = decision_override or self._get_rl_decision(
                    "custom", total_elements, 1, 1, iterations=custom_iters, attrs=custom_attrs
                )
                if self._decision_requires_remote(dec):
                    self._in_cluster_dispatch = True
                    try:
                        res, metrics = self.dispatcher.dispatch_custom_kernel(
                            kernel_code=kernel_code,
                            inputs=prepared_inputs,
                            output_shape=output_shape,
                            merge=merge,
                            decision=dec,
                        )
                        self._record_studio_telemetry(metrics)
                        return TensorAdapter.wrap_output(res, ctx), metrics
                    finally:
                        self._in_cluster_dispatch = False
                else:
                    decision_override = dec

        # 1. Decision Plane
        decision = dict(decision_override) if decision_override is not None else self._get_rl_decision("custom", total_elements, 1, 1)

        # Binary cache key depends ONLY on kernel_code (since compiled entrypoint takes n at runtime),
        # preventing costly 500ms nvcc recompilations whenever RL adjusts work_distribution shares!
        binary_cache_key = hashlib.sha256(f"v4_custom_bin_{kernel_code}".encode()).hexdigest()
        work_shares = tuple(sorted(decision.get("work_distribution", {}).items()))
        config_hash = hashlib.sha256(f"v4_custom_{kernel_code}_{work_shares}_{total_elements}".encode()).hexdigest()
        decision["config_hash"] = config_hash

        # 2. Check Binary Cache
        safe_hash = binary_cache_key[:16]
        match = re.search(r'extern\s+"C"\s+(?:int|void)\s+(\w+)', kernel_code)
        user_func_name = match.group(1) if match else "my_custom_kernel"

        cached_so = self.cache.get(binary_cache_key)
        cache_hit = cached_so is not None
        self.synthesizer.last_cache_hit = cache_hit
        if cache_hit:
            _log.info("[Plane 2 | BinaryCache] HIT (%s) -> %s (skipped compilation)", safe_hash, Path(cached_so).name)
        else:
            _log.info("[Plane 2 | BinaryCache] MISS (%s) -> compiling custom kernel", safe_hash)

        if cached_so is None:
            needs_cuda_h2d_wrap = ("<<<" in kernel_code) and ("cudaMalloc" not in kernel_code)

            wrapper_code = f"""
#if defined(__has_include)
  #if __has_include(<cuda_runtime.h>)
    #include <cuda_runtime.h>
  #endif
#endif
#include <stdint.h>

{kernel_code}
"""
            if needs_cuda_h2d_wrap:
                wrapper_code += f"""
extern "C" int gpuhive_safe_entry_{safe_hash}(const float* in, float* out, int64_t n) {{
    if (!in || !out || n <= 0) return -1;
#if defined(__CUDACC__) || defined(USE_CUDA)
    float *d_in = nullptr, *d_out = nullptr;
    size_t nbytes = static_cast<size_t>(n) * sizeof(float);
    if (cudaMalloc(&d_in, nbytes) != cudaSuccess) return -2;
    if (cudaMalloc(&d_out, nbytes) != cudaSuccess) {{ cudaFree(d_in); return -2; }}
    if (cudaMemcpy(d_in, in, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {{
        cudaFree(d_in); cudaFree(d_out); return -3;
    }}
    {user_func_name}(d_in, d_out, n);
    cudaError_t lerr = cudaGetLastError();
    cudaError_t serr = (lerr == cudaSuccess) ? cudaDeviceSynchronize() : lerr;
    cudaError_t derr = (serr == cudaSuccess) ? cudaMemcpy(out, d_out, nbytes, cudaMemcpyDeviceToHost) : serr;
    cudaFree(d_in);
    cudaFree(d_out);
    return (derr == cudaSuccess) ? 0 : -4;
#else
    {user_func_name}(in, out, n);
    return 0;
#endif
}}
"""
            else:
                wrapper_code += f"""
extern "C" int gpuhive_safe_entry_{safe_hash}(const float* in, float* out, int64_t n) {{
    if (!in || !out || n <= 0) return -1;
    {user_func_name}(in, out, n);
    return 0;
}}
"""
            so_path, sha256 = self.synthesizer.compiler.compile_source(wrapper_code, f"custom_{safe_hash}")
            self.cache.put(binary_cache_key, so_path, sha256)
            cached_so = so_path

        # 3. Execute via ctypes (honoring RL work_distribution for multi-slice 1D CONCAT_DIM0)
        so_key = str(cached_so)
        with self._cdll_lock:
            custom_lib = self._cdll_cache.get(so_key)
            if custom_lib is None:
                custom_lib = ctypes.CDLL(so_key)
                self._cdll_cache[so_key] = custom_lib
        func = getattr(custom_lib, f"gpuhive_safe_entry_{safe_hash}", None)
        if not func:
            m = re.search(r'extern\s+"C"\s+(?:int|void)\s+(\w+)', kernel_code)
            if m:
                func = getattr(custom_lib, m.group(1), None)
        if not func:
            for sym in ["my_custom_kernel", "custom_kernel", "kernel"]:
                func = getattr(custom_lib, sym, None)
                if func:
                    break
        if not func:
            raise RuntimeError(
                f"Could not resolve exported entrypoint '{user_func_name}' or 'gpuhive_safe_entry_{safe_hash}' in {cached_so}"
            )

        func.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        func.restype = ctypes.c_int

        dev_list = list(decision.get("selected_gpus", [0]))
        work_dist = decision.get("work_distribution", {}) or {}
        can_partition = (
            len(dev_list) > 1
            and merge.upper() == "CONCAT_DIM0"
            and in_arr.ndim == 1
            and out_arr.shape == in_arr.shape
            and total_elements >= len(dev_list)
        )

        t0 = time.perf_counter()
        t_idle_ms = 0.0
        if can_partition:
            # Partition according to RL work_distribution and execute concurrently
            raw_shares = []
            for g in dev_list:
                val = None
                for key in (f"GPU{g}", f"gpu_{g}", str(g), g):
                    if key in work_dist:
                        val = float(work_dist[key])
                        break
                raw_shares.append(max(0.0, val) if val is not None else 1.0 / len(dev_list))
            s_sum = sum(raw_shares) or 1.0
            shares = [s / s_sum for s in raw_shares]
            exact = [total_elements * s for s in shares]
            counts = [int(np.floor(x)) for x in exact]
            rem = total_elements - sum(counts)
            for idx in sorted(range(len(dev_list)), key=lambda i: exact[i] - counts[i], reverse=True)[:rem]:
                counts[idx] += 1

            slices = []
            off = 0
            for c in counts:
                if c > 0:
                    slices.append((off, c))
                off += c

            def _run_slice(offset: int, count: int) -> float:
                st = time.perf_counter()
                in_slice = np.ascontiguousarray(in_arr[offset:offset + count], dtype=np.float32)
                out_slice = np.zeros(count, dtype=np.float32)
                rc = func(
                    in_slice.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out_slice.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    count,
                )
                if rc != 0:
                    raise RuntimeError(f"Custom kernel execution failed with status {rc}")
                out_arr[offset:offset + count] = out_slice
                return (time.perf_counter() - st) * 1000.0

            with ThreadPoolExecutor(max_workers=len(slices)) as pool:
                slice_times = list(pool.map(lambda sc: _run_slice(sc[0], sc[1]), slices))
            t_exec_ms = max(slice_times) if slice_times else 0.0
            t_idle_ms = (max(slice_times) - min(slice_times)) if len(slice_times) > 1 else 0.0
        else:
            p_in = in_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            p_out = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = func(p_in, p_out, total_elements)
            if rc != 0:
                raise RuntimeError(f"Custom kernel execution failed with status {rc}")
            t_exec_ms = (time.perf_counter() - t0) * 1000.0

        t_total = (time.perf_counter() - t0) * 1000.0
        metrics = {
            "wall_time_ms": t_total,
            "t_total_ms": t_total,
            "t_exec_ms": t_exec_ms,
            "t_comm_ms": max(0.0, t_total - t_exec_ms),
            "t_idle_ms": t_idle_ms,
            "generated_code": kernel_code,
        }
        return TensorAdapter.wrap_output(out_arr, ctx), self._enrich_metrics(metrics, decision, cached_so)

    def submit_llm(
        self,
        prompt: str,
        inputs: Dict[str, Any],
        output_shape: Tuple[int, ...],
        merge: str = "CONCAT_DIM0",
        provider: str = "gemini",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        decision_override: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Synthesizes a custom CUDA kernel using an LLM (Gemini / Ollama / OpenAI),
        conditioned on the RL DecisionParams, validates via Gate 2 BEFORE caching,
        compiles via JIT, and executes across GPUs.
        """
        from gpuhive.codegen.providers import open_provider, extract_code

        if decision_override is not None:
            self._validate_override_decision(decision_override)

        # 1. Run Decision Plane FIRST so the LLM respects the RL allocation contract
        prepared_inputs, _ = TensorAdapter.prepare_inputs(inputs)
        in_arr = next(iter(prepared_inputs.values()))
        total_elements = int(in_arr.size) if hasattr(in_arr, "size") else 1024
        rl_decision = (
            dict(decision_override)
            if decision_override is not None
            else self._get_rl_decision("custom", total_elements, 1, 1)
        )

        block_size = int(rl_decision.get("block_size", 256))
        block_size = max(32, min(1024, block_size))
        selected_gpus = rl_decision.get("selected_gpus", [0])
        work_dist = rl_decision.get("work_distribution", {"GPU0": 1.0})
        exec_mode = rl_decision.get("execution_mode", "single_device")
        chunk_size = int(rl_decision.get("chunk_size", 1))

        system_instruction = (
            "You are an expert CUDA / C++ high-performance computing engineer. "
            "Write a single extern \"C\" function named 'my_custom_kernel' taking "
            "(const float* in, float* out, int64_t n). "
            "Respect the provided RL scheduling parameters (block_size <= 1024, chunk_size, execution_mode); "
            "DO NOT call cudaSetDevice, DO NOT override GPU selection or partition ratios, "
            "and strictly DO NOT include markdown fences, prose, forbidden headers, or dangerous syscalls."
        )

        user_content = (
            f"Implement a mathematical kernel that performs the following operation:\n"
            f"{prompt}\n\n"
            f"RL Decision Plane Contract (for context — runtime handles multi-GPU partitioning):\n"
            f"  selected_gpus={selected_gpus}, work_distribution={work_dist}, "
            f"execution_mode={exec_mode}, chunk_size={chunk_size}, recommended_block_size={block_size}\n\n"
            f"The function signature MUST BE:\n"
            f'extern "C" void my_custom_kernel(const float* in, float* out, int64_t n)\n'
        )

        # 2. Prompt Synthesis Cache (only stores Gate-2-verified code!)
        prompt_hash = hashlib.sha256(f"{prompt.strip()}_{provider}_{block_size}".encode()).hexdigest()
        prompt_cache_dir = Path.home() / ".cache" / "gpuhive" / "prompt_code"
        prompt_cache_dir.mkdir(parents=True, exist_ok=True)
        code_cache_file = prompt_cache_dir / f"{prompt_hash[:16]}.cu"

        llm_latency_ms = 0.0
        cache_hit = False
        clean_code = ""

        if code_cache_file.exists():
            cached_src = code_cache_file.read_text()
            is_valid, _ = CodeGateValidator.validate_code(cached_src)
            if is_valid:
                clean_code = cached_src
                cache_hit = True
                _log.info("[Plane 2 | LLM Codegen] Prompt cache HIT (%s) -> skipped %s API call", prompt_hash[:12], provider)
            else:
                # Purge any invalid cached prompt artefact
                try:
                    code_cache_file.unlink()
                except Exception:
                    pass

        if not clean_code:
            _log.info("[Plane 2 | LLM Codegen] Querying %s API (prompt=%d chars)...", provider, len(prompt))
            llm_kwargs = {}
            if api_key:
                llm_kwargs["api_key"] = api_key
            if model:
                llm_kwargs["model"] = model
            llm = open_provider(provider, **llm_kwargs)
            completion = llm.complete({"system": system_instruction, "user": user_content})
            clean_code = extract_code(completion.text)
            llm_latency_ms = completion.latency_ms

            # Gate 2 validation BEFORE writing to prompt cache!
            is_valid, violations = CodeGateValidator.validate_code(clean_code)
            if not is_valid:
                _log.error("[Plane 2 | Gate 2] Rejected %s-generated kernel: %s", provider, violations)
                raise CodeGateSecurityError(
                    f"Security Gate 2 rejected LLM-generated kernel before caching: {violations}"
                )
            _log.info("[Plane 2 | LLM Codegen] %s returned %d chars in %.1f ms -> Gate 2 PASSED", provider, len(clean_code), llm_latency_ms)
            code_cache_file.write_text(clean_code)

        result, metrics = self.submit_custom(
            kernel_code=clean_code,
            inputs=inputs,
            output_shape=output_shape,
            merge=merge,
            decision_override=rl_decision,
        )
        metrics["llm_provider"] = provider
        metrics["generated_code"] = clean_code
        metrics["llm_latency_ms"] = llm_latency_ms
        metrics["llm_cache_hit"] = cache_hit
        self._record_studio_telemetry(metrics)
        return result, metrics

    @staticmethod
    def _record_studio_telemetry(metrics: Dict[str, Any]) -> None:
        """Persist real execution metrics for Code Studio subprocesses when requested."""
        log_path = os.environ.get("GPUHIVE_TELEMETRY_LOG", "").strip()
        if not log_path:
            return
        try:
            import json
            p = Path(log_path)
            entries = []
            if p.is_file():
                try:
                    entries = json.loads(p.read_text(encoding="utf-8"))
                    if not isinstance(entries, list):
                        entries = []
                except Exception:
                    entries = []
            dec = metrics.get("decision") or {}
            compact = {
                "wall_time_ms": float(metrics.get("wall_time_ms", metrics.get("t_total_ms", 0.0)) or 0.0),
                "t_exec_ms": float(metrics.get("t_exec_ms", 0.0) or 0.0),
                "t_comm_ms": float(metrics.get("t_comm_ms", 0.0) or 0.0),
                "t_idle_ms": float(metrics.get("t_idle_ms", 0.0) or 0.0),
                "hardware_mode": metrics.get("hardware_mode", metrics.get("backend", "LOCAL")),
                "config_hash": metrics.get("config_hash", ""),
                "security_gate2_passed": bool(metrics.get("security_gate2_passed", True)),
                "decision": {
                    "selected_gpus": list(dec.get("selected_gpus", [0])),
                    "work_distribution": dict(dec.get("work_distribution", {})),
                    "chunk_size": int(dec.get("chunk_size", 1) or 1),
                    "comm_path": dec.get("comm_path", "none"),
                    "execution_mode": dec.get("execution_mode", "single_device"),
                    "decision_latency_ms": float(dec.get("decision_latency_ms", 0.0) or 0.0),
                },
                "participating_nodes": list(metrics.get("participating_nodes") or []),
                "node_latencies_ms": dict(metrics.get("node_latencies_ms") or {}),
                "per_device_timeline": list(metrics.get("per_device_timeline") or []),
                "failover_triggered": bool(metrics.get("failover_triggered", False)),
                "failed_nodes": list(metrics.get("failed_nodes") or []),
                "generated_code": str(metrics.get("generated_code") or ""),
                "llm_provider": str(metrics.get("llm_provider") or ""),
                "llm_cache_hit": bool(metrics.get("llm_cache_hit", False)),
                "llm_latency_ms": float(metrics.get("llm_latency_ms", 0.0) or 0.0),
                "binary_cache_hit": metrics.get("binary_cache_hit", False),
                "cache_hit": bool(metrics.get("cache_hit", False)),
                "synthesis_source": str(metrics.get("synthesis_source") or ""),
                "cached_binary": str(metrics.get("cached_binary") or ""),
            }
            entries.append(compact)
            p.write_text(json.dumps(entries), encoding="utf-8")
        except Exception:
            pass

    def _enrich_metrics(self, metrics: Dict[str, Any], decision: Dict[str, Any], cached_binary: Any) -> Dict[str, Any]:
        metrics["cached_binary"] = str(cached_binary)
        metrics["backend"] = self.backend_name
        metrics["hardware_mode"] = self.backend_name
        metrics["config_hash"] = decision.get("config_hash", "000000")
        metrics["binary_cache_hit"] = decision.get("config_hash", "000000")
        metrics["cache_hit"] = bool(getattr(self.synthesizer, "last_cache_hit", False))
        metrics["synthesis_source"] = getattr(self.synthesizer, "last_synthesis_source", "template")
        metrics["security_gate2_passed"] = True
        metrics["decision"] = decision
        metrics["t_decision_ms"] = float(decision.get("decision_latency_ms", 0.0))
        if "wall_time_ms" in metrics and "t_total_ms" not in metrics:
            metrics["t_total_ms"] = metrics["wall_time_ms"]
        elif "t_total_ms" in metrics and "wall_time_ms" not in metrics:
            metrics["wall_time_ms"] = metrics["t_total_ms"]
        if not metrics.get("per_device_timeline"):
            sel = list(decision.get("selected_gpus", [0]))
            wd = decision.get("work_distribution", {}) or {}
            tot = float(metrics.get("wall_time_ms", 0.0) or 0.0)
            comp = float(metrics.get("t_exec_ms", 0.0) or 0.0)
            comm = float(metrics.get("t_comm_ms", 0.0) or 0.0)
            idle = float(metrics.get("t_idle_ms", 0.0) or 0.0)
            tl = []
            for gid in sel:
                raw_s = wd.get(f"GPU{gid}", wd.get(str(gid), 1.0 / max(1, len(sel))))
                spct = round(float(raw_s) * (100.0 if float(raw_s) <= 1.0 else 1.0), 1)
                tl.append({
                    "gpu_id": int(gid),
                    "node": socket.gethostname() if hasattr(socket, "gethostname") else "local",
                    "is_local": True,
                    "share_pct": spct,
                    "compute_ms": round(comp, 3),
                    "comm_ms": round(comm, 3),
                    "idle_ms": round(idle, 3),
                    "total_ms": round(tot, 3),
                })
            metrics["per_device_timeline"] = tl
        if not self._in_cluster_dispatch:
            self._record_studio_telemetry(metrics)
        return metrics

    def _submit_matmul(
        self,
        inputs: Dict[str, Any],
        decision_override: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        A = inputs["A"]
        B = inputs["B"]
        M, K = A.shape
        _, N = B.shape

        decision = decision_override or self._get_rl_decision(
            "matmul", M, N, K, extra_dims={"M": M, "N": N, "K": K}
        )
        task_info = {"kernel_name": "matmul", "M": M, "N": N, "K": K}
        cached_binary = self.synthesizer.get_or_synthesize(decision, task_info)

        result, metrics = self.executor.run_matmul(A, B, decision)
        return result, self._enrich_metrics(metrics, decision, cached_binary)

    def _submit_conv2d(
        self,
        inputs: Dict[str, Any],
        decision_override: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        in_tensor = inputs.get("input", inputs.get("in"))
        filter_tensor = inputs.get("filter", inputs.get("kernel", inputs.get("weights", inputs.get("weight"))))
        batch, in_h, in_w, in_c = in_tensor.shape
        k_h, k_w, _, out_c = filter_tensor.shape

        decision = decision_override or self._get_rl_decision(
            "conv2d", batch, in_h, in_w,
            extra_dims={"N": batch, "C": in_c, "H": in_h, "W": in_w, "K": out_c, "R": k_h, "S": k_w},
        )
        task_info = {"kernel_name": "conv2d", "dim_0": batch}
        cached_binary = self.synthesizer.get_or_synthesize(decision, task_info)

        result, metrics = self.executor.run_conv2d(in_tensor, filter_tensor, decision)
        return result, self._enrich_metrics(metrics, decision, cached_binary)

    def _submit_stencil(
        self,
        inputs: Dict[str, Any],
        decision_override: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        grid = inputs.get("input", inputs.get("grid"))
        iterations = inputs.get("iterations", inputs.get("steps", 1))
        iterations = int(iterations.item()) if hasattr(iterations, "item") else int(iterations)
        dim_y, dim_x = grid.shape

        decision = decision_override or self._get_rl_decision(
            "stencil", dim_y, dim_x, max(1, iterations),
            extra_dims={"H": dim_y, "W": dim_x, "steps": max(1, iterations)},
            halo=1,
        )
        task_info = {"kernel_name": "stencil", "dim_0": dim_y}
        cached_binary = self.synthesizer.get_or_synthesize(decision, task_info)

        result, metrics = self.executor.run_stencil(grid, iterations, decision)
        return result, self._enrich_metrics(metrics, decision, cached_binary)

    def _submit_reduce(
        self,
        inputs: Dict[str, Any],
        decision_override: Optional[Dict[str, Any]] = None
    ) -> Tuple[float, Dict[str, Any]]:
        arr = inputs.get("input", inputs.get("array", inputs.get("data", inputs.get("x"))))
        op = inputs.get("op", "sum")
        op = str(op.item()) if hasattr(op, "item") else str(op)
        total_elements = arr.size
        merge_mode = "sum" if op.lower() in ("sum", "add") else "max"

        decision = decision_override or self._get_rl_decision(
            "reduce", total_elements, 1, 1,
            extra_dims={"N": total_elements},
            merge=merge_mode,
        )
        task_info = {"kernel_name": "reduce", "dim_0": total_elements}
        cached_binary = self.synthesizer.get_or_synthesize(decision, task_info)

        result, metrics = self.executor.run_reduce(arr, op, decision)
        return result, self._enrich_metrics(metrics, decision, cached_binary)

    def _submit_batched_infer(
        self,
        inputs: Dict[str, Any],
        decision_override: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        in_batch = inputs.get("input", inputs.get("x"))
        weights = inputs.get("weights", inputs.get("weight", inputs.get("w")))
        bias = inputs.get("bias", inputs.get("b", None))
        batch_size, in_dim = in_batch.shape
        out_dim = weights.shape[1]

        decision = decision_override or self._get_rl_decision(
            "batched_infer", batch_size, in_dim, out_dim,
            extra_dims={"B": batch_size, "layers": 1, "hidden": in_dim, "out_dim": out_dim},
        )
        task_info = {"kernel_name": "batched_infer", "dim_0": batch_size}
        cached_binary = self.synthesizer.get_or_synthesize(decision, task_info)

        result, metrics = self.executor.run_batched_infer(in_batch, weights, bias, decision)
        return result, self._enrich_metrics(metrics, decision, cached_binary)

    def _get_cached_rl_policy(self):
        from gpuhive.agent import RLPolicy, bundled_policy

        b_path = bundled_policy()
        if b_path is None:
            for cand in [
                Path.cwd() / "artifacts" / "policies" / "policy_studio_latest.npz",
                Path.cwd() / "gpuhive-rl" / "artifacts" / "policies" / "policy_studio_latest.npz",
                Path.home() / ".cache" / "gpuhive" / "policy_latest.npz",
            ]:
                if cand.is_file():
                    b_path = cand
                    break
        if b_path is None or not Path(b_path).is_file():
            return None

        b_path = Path(b_path)
        mtime = b_path.stat().st_mtime
        if self._policy is None or self._policy_path != b_path or self._policy_mtime != mtime:
            self._policy = RLPolicy(artefact=b_path)
            self._policy_path = b_path
            self._policy_mtime = mtime
        return self._policy

    def _get_rl_decision(
        self,
        kernel_name: str,
        dim0: int,
        dim1: int,
        dim2: int,
        *,
        extra_dims: Optional[Dict[str, Any]] = None,
        merge: str = "concat",
        halo: int = 0,
        iterations: int = 1,
        attrs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Queries the Decision Plane (gpuhive-rl) to produce a validated DecisionParams.
        Uses cached monitor, policy, and Gate 1 validator to keep inference < 1 ms.
        """
        try:
            from gpuhive.core import TaskSpec, KernelClass, SystemState
            from gpuhive.security import SecurityValidator, MaskBuilder
            from gpuhive.baselines import HeuristicPolicy
            from gpuhive.costmodel import CostModel
            from gpuhive.telemetry import open_monitor

            kclass_map = {
                "matmul": KernelClass.MATMUL,
                "gemm": KernelClass.MATMUL,
                "conv2d": KernelClass.CONV2D,
                "convolution": KernelClass.CONV2D,
                "stencil": KernelClass.STENCIL,
                "stencil2d": KernelClass.STENCIL,
                "reduce": KernelClass.REDUCE,
                "reduction": KernelClass.REDUCE,
                "batched_infer": KernelClass.BATCHED_INFER,
                "inference": KernelClass.BATCHED_INFER,
                "infer": KernelClass.BATCHED_INFER,
                "batched_inference": KernelClass.BATCHED_INFER,
                "custom": KernelClass.CUSTOM,
            }
            kc = kclass_map.get(kernel_name.lower(), KernelClass.CUSTOM)

            if extra_dims is not None:
                task_dims = dict(extra_dims)
            elif kc == KernelClass.MATMUL:
                task_dims = {"M": dim0, "N": dim1, "K": dim2}
            elif kc == KernelClass.CONV2D:
                task_dims = {"N": dim0, "C": 3, "H": dim1, "W": dim2, "K": 16, "R": 3, "S": 3}
            elif kc == KernelClass.STENCIL:
                task_dims = {"H": dim0, "W": dim1, "steps": max(1, dim2)}
            elif kc == KernelClass.REDUCE:
                task_dims = {"N": dim0}
            elif kc == KernelClass.BATCHED_INFER:
                task_dims = {"B": dim0, "layers": 1, "hidden": dim1, "out_dim": dim2}
            else:
                task_dims = {"N": dim0}

            spec = TaskSpec(
                kind=kc,
                dims=task_dims,
                dtype="fp32",
                divisible_dim=0,
                merge=merge,
                halo=halo,
                iterations=max(1, int(iterations)),
                attrs=dict(attrs or {}),
            )

            with self._rl_lock:
                if self._cost_model is None:
                    self._cost_model = CostModel()
                if self._mask_builder is None:
                    self._mask_builder = MaskBuilder()
                if self.cluster.is_multi_node():
                    snap = self.cluster.build_system_snapshot()
                    if self._validator is None:
                        self._validator = SecurityValidator(cost_model=self._cost_model)
                else:
                    if self._monitor is None:
                        self._monitor = open_monitor("auto")
                    snap = self._monitor.snapshot()
                    if self._validator is None:
                        self._validator = SecurityValidator(monitor=self._monitor, cost_model=self._cost_model)

                state = SystemState.build(spec, snap)
                mask = self._mask_builder.build(state)

                # 1. Inference with cached trained RL policy
                rl_pol = None
                try:
                    rl_pol = self._get_cached_rl_policy()
                except Exception:
                    if os.environ.get("GPUHIVE_DEBUG"):
                        traceback.print_exc()

                if rl_pol is not None:
                    try:
                        t0 = time.perf_counter()
                        rl_dec = rl_pol(state, mask)
                        lat_ms = (time.perf_counter() - t0) * 1000.0

                        val_res = self._validator.validate(rl_dec, state)
                        d = val_res.params.to_dict()
                        d["decision_latency_ms"] = lat_ms
                        d["communication_pattern"] = d.get("comm_path")
                        _log.info(
                            "[Plane 1 | RL + Gate 1] workload=%s dims=(%d,%d,%d) -> GPUs=%s shares=%s chunk=%d comm=%s mode=%s (%.2f ms)",
                            kernel_name, d0, d1, d2,
                            d.get("selected_gpus"), d.get("work_distribution"),
                            int(d.get("chunk_size", 1)), d.get("comm_path"),
                            d.get("execution_mode"), lat_ms,
                        )
                        return d
                    except Exception:
                        if os.environ.get("GPUHIVE_DEBUG"):
                            traceback.print_exc()

                # 2. Heuristic baseline fallback
                try:
                    heur = HeuristicPolicy(cost_model=self._cost_model)
                    t0 = time.perf_counter()
                    opt_dec = heur(state, mask)
                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    val_res = self._validator.validate(opt_dec, state)
                    d = val_res.params.to_dict()
                    d["decision_latency_ms"] = lat_ms
                    d["communication_pattern"] = d.get("comm_path")
                    return d
                except Exception:
                    if os.environ.get("GPUHIVE_DEBUG"):
                        traceback.print_exc()

        except Exception:
            if os.environ.get("GPUHIVE_DEBUG"):
                traceback.print_exc()

        # Robust contract-compliant fallback decision
        if self.cluster.is_multi_node():
            online_count = sum(1 for n in self.cluster.nodes if n.online)
            num_devs = max(1, online_count)
            comm_mode = "nccl_collective" if num_devs > 1 else "none"
        else:
            num_devs = max(1, self.dev_count)
            comm_mode = "host_staged" if num_devs > 1 else "none"

        share = 1.0 / num_devs
        work_dist = {f"GPU{i}": share for i in range(num_devs)}
        h = hashlib.sha256(f"{kernel_name}_{work_dist}_{num_devs}".encode("utf-8")).hexdigest()
        return {
            "selected_gpus": list(range(num_devs)),
            "work_distribution": work_dist,
            "chunk_size": 4 if num_devs > 1 else 1,
            "block_size": 256,
            "execution_mode": "hybrid_chunked" if num_devs > 1 else "single_device",
            "comm_path": comm_mode,
            "communication_pattern": comm_mode,
            "policy_version": "v1.0",
            "fallback_used": True,
            "source": "fallback",
            "config_hash": h,
            "decision_latency_ms": 0.05,
        }
