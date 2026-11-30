"""Lightweight low-latency Decision Plane & Gate-2 JIT IPC service for C++ callers.

Exposes persistent keep-alive line-delimited JSON RPC over a UNIX domain socket
(default ``/tmp/gpuhive_rl.sock``) so in-process C++ callers linking ``libgpuhive_exec.so``
can obtain live PPO RL scheduling decisions (< 1 ms), Gate-1 feasibility validation,
cluster topology snapshots, and Gate-2 custom CUDA kernel compilation without moving
tensor buffers across Python or loopback sockets.
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional


DEFAULT_RL_SOCK = os.environ.get("GPUHIVE_RL_SOCK", "/tmp/gpuhive_rl.sock")
_SNAP_LOCK = threading.Lock()
_CACHED_SNAP = None
_CACHED_SNAP_TS = 0.0
_CACHED_NODES: list[dict[str, Any]] = []
_SNAP_TTL_S = 0.25


def _get_snapshot_and_nodes(orch, force: bool = False):
    global _CACHED_SNAP, _CACHED_SNAP_TS, _CACHED_NODES
    now = time.perf_counter()
    with _SNAP_LOCK:
        if not force and _CACHED_SNAP is not None and (now - _CACHED_SNAP_TS) < _SNAP_TTL_S:
            return _CACHED_SNAP, _CACHED_NODES
        if orch.cluster.is_multi_node():
            orch.cluster.probe_cluster(force=force)
            snap = orch.cluster.build_system_snapshot(force_probe=False)
            nodes = _extract_node_descriptors(orch)
        else:
            from gpuhive.telemetry import open_monitor
            snap = open_monitor("auto").snapshot()
            nodes = _extract_node_descriptors(orch)
        _CACHED_SNAP = snap
        _CACHED_SNAP_TS = now
        _CACHED_NODES = nodes
        return snap, nodes


def _fast_rl_decide(orch, wl: str, dims: dict, merge: str, halo: int, iterations: int, attrs: dict, snap) -> dict:
    from gpuhive.core import TaskSpec, KernelClass, SystemState
    from gpuhive.security import SecurityValidator, MaskBuilder
    from gpuhive.costmodel import CostModel

    kmap = {
        "matmul": KernelClass.MATMUL, "gemm": KernelClass.MATMUL,
        "conv2d": KernelClass.CONV2D, "convolution": KernelClass.CONV2D,
        "stencil": KernelClass.STENCIL, "stencil2d": KernelClass.STENCIL,
        "reduce": KernelClass.REDUCE, "reduction": KernelClass.REDUCE,
        "batched_infer": KernelClass.BATCHED_INFER, "inference": KernelClass.BATCHED_INFER,
        "infer": KernelClass.BATCHED_INFER, "batched_inference": KernelClass.BATCHED_INFER,
        "custom": KernelClass.CUSTOM,
    }
    spec = TaskSpec(
        kind=kmap.get(wl, KernelClass.CUSTOM),
        dims=dims,
        dtype="fp32",
        divisible_dim=0,
        merge=merge,
        halo=halo,
        iterations=max(1, int(iterations)),
        attrs=dict(attrs or {}),
    )
    with orch._rl_lock:
        if orch._cost_model is None:
            orch._cost_model = CostModel()
        if orch._mask_builder is None:
            orch._mask_builder = MaskBuilder()
        if orch._validator is None:
            orch._validator = SecurityValidator(cost_model=orch._cost_model)
        rl_pol = orch._get_cached_rl_policy()
        t0 = time.perf_counter()
        state = SystemState.build(spec, snap)
        mask = orch._mask_builder.build(state)
        rl_dec = rl_pol(state, mask)
        val_res = orch._validator.validate(rl_dec, state)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        d = val_res.params.to_dict()
        d["decision_latency_ms"] = lat_ms
        d["communication_pattern"] = d.get("comm_path")
        return d


def _extract_node_descriptors(orch) -> list[dict[str, Any]]:
    nodes_out = []
    for n in orch.cluster.nodes:
        if not n.online:
            continue
        free_mb = 0.0
        total_mb = 0.0
        util = 0.0
        if n.gpus:
            free_mb = float(n.gpus[0].get("vram_free_mb", n.gpus[0].get("free_mem_mb", 0.0)) or 0.0)
            total_mb = float(n.gpus[0].get("vram_total_mb", n.gpus[0].get("total_mem_mb", 0.0)) or 0.0)
            util = float(n.gpus[0].get("utilization_pct", 0.0) or 0.0)
        nodes_out.append({
            "node_id": int(n.node_id),
            "name": str(n.name),
            "host": str(n.host),
            "port": int(n.port),
            "is_local": bool(n.is_local),
            "free_mem_mb": free_mb,
            "total_mem_mb": total_mb,
            "util_pct": util,
            "ping_ms": float(n.ping_ms),
        })
    return nodes_out


def handle_decision_request(orch, req: Dict[str, Any]) -> Dict[str, Any]:
    """Processes one JSON RPC request from the C++ client."""
    action = str(req.get("action", "rl_decide")).lower()
    if action == "health":
        return {"ok": True, "multi_node": orch.cluster.is_multi_node()}

    if action == "probe":
        _, nodes = _get_snapshot_and_nodes(orch, force=bool(req.get("force", True)))
        return {"ok": True, "nodes": nodes}

    if action == "rl_decide":
        wl = str(req.get("workload", "matmul")).lower().strip()
        dims = dict(req.get("dims") or {})
        merge = str(req.get("merge", "concat"))
        halo = int(req.get("halo", 1 if wl in ("stencil", "stencil2d") else 0))
        iterations = int(req.get("iterations", 1))
        attrs = dict(req.get("attrs") or {})

        if wl in ("matmul", "gemm"):
            d0, d1, d2 = int(dims.get("M", 1024)), int(dims.get("N", 1024)), int(dims.get("K", 1024))
        elif wl in ("conv2d", "convolution"):
            d0, d1, d2 = int(dims.get("N", 1)), int(dims.get("H", 64)), int(dims.get("W", 64))
        elif wl in ("stencil", "stencil2d"):
            d0, d1, d2 = int(dims.get("H", 512)), int(dims.get("W", 512)), max(1, int(dims.get("steps", iterations)))
            iterations = d2
        elif wl in ("reduce", "reduction"):
            d0, d1, d2 = int(dims.get("N", 1024)), 1, 1
        elif wl in ("batched_infer", "inference", "infer", "batched_inference"):
            d0, d1, d2 = int(dims.get("B", 1024)), int(dims.get("hidden", 512)), int(dims.get("out_dim", dims.get("hidden", 512)))
        else:
            d0, d1, d2 = int(dims.get("N", 1024)), 1, 1

        snap, nodes = _get_snapshot_and_nodes(orch, force=False)
        override = req.get("decision_override")
        if override is not None:
            dec = dict(override)
            dec.setdefault("decision_latency_ms", 0.0)
        else:
            dec = _fast_rl_decide(orch, wl, dims, merge, halo, iterations, attrs, snap)

        return {
            "ok": True,
            "decision": dec,
            "requires_remote": bool(orch._decision_requires_remote(dec)) if orch.cluster.is_multi_node() else False,
            "nodes": nodes,
        }

    if action == "compile_custom":
        from gpuhive_runtime.security.codegate import CodeGateValidator
        import hashlib

        kernel_code = str(req.get("kernel_code", ""))
        valid, violations = CodeGateValidator.validate_code(kernel_code)
        if not valid:
            return {"ok": False, "error": f"Gate-2 rejected custom kernel: {violations}"}

        n_elems = int(req.get("N", 1024))
        loop_m = re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*(\d+)\b", kernel_code)
        custom_iters = int(req.get("iterations") or (int(loop_m.group(1)) if loop_m else 1))
        has_trans = any(fn in kernel_code for fn in ("sinf(", "cosf(", "expf(", "sqrtf(", "tanf("))
        custom_attrs = {"flops_per_element": 5.0 if has_trans else 2.0}

        if orch.cluster.is_multi_node():
            orch.cluster.probe_cluster(force=False)
        override = req.get("decision_override")
        dec = dict(override) if override is not None else orch._get_rl_decision(
            "custom", n_elems, 1, 1, iterations=max(1, custom_iters), attrs=custom_attrs
        )

        bkey = hashlib.sha256(f"v4_custom_bin_{kernel_code}".encode()).hexdigest()
        shash = bkey[:16]
        m = re.search(r'extern\s+"C"\s+(?:int|void)\s+(\w+)', kernel_code)
        user_fn = m.group(1) if m else "my_custom_kernel"
        cached_so = orch.cache.get(bkey)
        cache_hit = cached_so is not None
        if cached_so is None:
            needs_wrap = ("<<<" in kernel_code) and ("cudaMalloc" not in kernel_code)
            wrapper = f"""
#if defined(__has_include)
  #if __has_include(<cuda_runtime.h>)
    #include <cuda_runtime.h>
  #endif
#endif
#include <stdint.h>

{kernel_code}
"""
            if needs_wrap:
                wrapper += f"""
extern "C" int gpuhive_safe_entry_{shash}(const float* in, float* out, int64_t n) {{
    if (!in || !out || n <= 0) return -1;
#if defined(__CUDACC__) || defined(USE_CUDA)
    float *d_in = nullptr, *d_out = nullptr;
    size_t nbytes = static_cast<size_t>(n) * sizeof(float);
    if (cudaMalloc(&d_in, nbytes) != cudaSuccess) return -2;
    if (cudaMalloc(&d_out, nbytes) != cudaSuccess) {{ cudaFree(d_in); return -2; }}
    if (cudaMemcpy(d_in, in, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {{
        cudaFree(d_in); cudaFree(d_out); return -3;
    }}
    {user_fn}(d_in, d_out, n);
    cudaError_t lerr = cudaGetLastError();
    cudaError_t serr = (lerr == cudaSuccess) ? cudaDeviceSynchronize() : lerr;
    cudaError_t derr = (serr == cudaSuccess) ? cudaMemcpy(out, d_out, nbytes, cudaMemcpyDeviceToHost) : serr;
    cudaFree(d_in);
    cudaFree(d_out);
    return (derr == cudaSuccess) ? 0 : -4;
#else
    {user_fn}(in, out, n);
    return 0;
#endif
}}
"""
            else:
                wrapper += f"""
extern "C" int gpuhive_safe_entry_{shash}(const float* in, float* out, int64_t n) {{
    if (!in || !out || n <= 0) return -1;
    {user_fn}(in, out, n);
    return 0;
}}
"""
            so_path, sha256 = orch.synthesizer.compiler.compile_source(wrapper, f"custom_{shash}")
            orch.cache.put(bkey, so_path, sha256)
            cached_so = so_path

        return {
            "ok": True,
            "so_path": str(cached_so),
            "symbol": f"gpuhive_safe_entry_{shash}",
            "cache_hit": cache_hit,
            "decision": dec,
            "requires_remote": bool(orch._decision_requires_remote(dec)) if orch.cluster.is_multi_node() else False,
            "nodes": _extract_node_descriptors(orch),
        }

    if action == "eval_baselines":
        from gpuhive.core import TaskSpec, KernelClass, SystemState
        from gpuhive.security import SecurityValidator, MaskBuilder
        from gpuhive.baselines import BestSingleGPUPolicy, EqualPolicy, ProportionalPolicy, DynamicPolicy
        from gpuhive.baselines.regression import RegressionPolicy
        from gpuhive.costmodel import CostModel

        wl = str(req.get("workload", "matmul")).lower().strip()
        dims = dict(req.get("dims") or {})
        merge = str(req.get("merge", "concat"))
        halo = int(req.get("halo", 1 if wl in ("stencil", "stencil2d") else 0))
        iterations = int(req.get("iterations", 1))
        attrs = dict(req.get("attrs") or {})
        kmap = {
            "matmul": KernelClass.MATMUL, "gemm": KernelClass.MATMUL,
            "conv2d": KernelClass.CONV2D, "convolution": KernelClass.CONV2D,
            "heavy_compute": KernelClass.CUSTOM, "custom": KernelClass.CUSTOM,
            "stencil": KernelClass.STENCIL, "stencil2d": KernelClass.STENCIL,
            "reduce": KernelClass.REDUCE, "reduction": KernelClass.REDUCE,
            "batched_infer": KernelClass.BATCHED_INFER,
        }
        spec = TaskSpec(
            kind=kmap.get(wl, KernelClass.MATMUL),
            dims=dims,
            dtype="fp32",
            divisible_dim=0,
            merge=merge,
            halo=halo,
            iterations=max(1, iterations),
            attrs=attrs,
        )
        if orch.cluster.is_multi_node():
            orch.cluster.probe_cluster(force=False)
        snap = orch.cluster.build_system_snapshot()
        cm = CostModel()
        val_obj = SecurityValidator(cost_model=cm)
        mb = MaskBuilder()
        baselines = [
            ("single_gpu", BestSingleGPUPolicy()),
            ("equal_split", EqualPolicy()),
            ("proportional", ProportionalPolicy(metric="spec")),
            ("regression", RegressionPolicy()),
            ("dynamic", DynamicPolicy(chunk_size=4)),
        ]
        strategies_out = {}
        for bid, bpol in baselines:
            st_obj = SystemState.build(spec, snap)
            mk_obj = mb.build(st_obj)
            raw_dec = bpol.decide(st_obj, mk_obj)
            vres = val_obj.validate(raw_dec, st_obj, substitute=False)
            bdict = raw_dec.to_dict()
            strategies_out[bid] = {
                "feasible": bool(vres.accepted),
                "reason": vres.fallback_reason if not vres.accepted else "",
                "decision": bdict,
            }
        return {"ok": True, "strategies": strategies_out}

    return {"ok": False, "error": f"Unknown action '{action}'"}


def _serve_client(conn: socket.socket, orch) -> None:
    f = conn.makefile("r", encoding="utf-8")
    try:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = handle_decision_request(orch, req)
            except Exception as exc:
                resp = {"ok": False, "error": str(exc)}
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    except OSError:
        pass
    finally:
        try:
            f.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


def run_decision_service(sock_path: str = DEFAULT_RL_SOCK) -> None:
    """Starts the persistent UNIX-socket Decision Plane server for C++ callers."""
    # Decision Service only runs CPU/NumPy RL inference, NVML/nvidia-smi telemetry, and nvcc JIT.
    # Avoid creating a dormant CUDA context on GPU0 so C++ worker binaries keep full VRAM headroom.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from gpuhive_runtime.api.submit import get_default_orchestrator

    orch = get_default_orchestrator()
    if orch.cluster.is_multi_node():
        orch.cluster.probe_cluster(force=True)
    # Warm RL policy & cost model once at daemon startup so first C++ call is < 1 ms
    orch._get_rl_decision("matmul", 1024, 1024, 1024, extra_dims={"M": 1024, "N": 1024, "K": 1024})

    sp = Path(sock_path)
    if sp.exists():
        sp.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sp))
    srv.listen(32)
    print(f"[+] GPUHive C++ RL Decision Service listening on unix://{sp}", flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            t = threading.Thread(target=_serve_client, args=(conn, orch), daemon=True)
            t.start()
    finally:
        srv.close()
        if sp.exists():
            sp.unlink()


if __name__ == "__main__":
    run_decision_service()
