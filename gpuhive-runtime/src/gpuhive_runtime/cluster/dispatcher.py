"""
GPUHive Distributed Dispatcher: Slices input tensors, streams work to cluster nodes in parallel, and merges outputs.
"""

from __future__ import annotations

import time
import json
import socket
import threading
import http.client
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Tuple, List, Optional
import numpy as np

from gpuhive_runtime.cluster.protocol import TensorProtocol
from gpuhive_runtime.cluster.quic_transport import quic_request
from gpuhive_runtime.cluster.manager import ClusterManager, ClusterNode
from gpuhive_runtime.config import get_active_transport


def _safe_log(msg: str) -> None:
    """Write console telemetry without crashing when daemon stdout/PTY is detached."""
    try:
        print(msg, flush=True)
    except OSError:
        pass


class DistributedDispatcher:
    """Dispatches workload slices across multi-node cluster and merges the resulting tensors."""

    def __init__(self, cluster_manager: ClusterManager, orchestrator: Any = None):
        self.cluster = cluster_manager
        self.orchestrator = orchestrator

    def _get_orchestrator(self):
        if self.orchestrator is not None:
            return self.orchestrator
        from gpuhive_runtime.api.submit import get_default_orchestrator
        return get_default_orchestrator()

    @staticmethod
    def _send_remote_slice(
        node: ClusterNode,
        payload: bytes,
        timeout: float = 300.0,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Transmit a serialized TensorProtocol slice to a remote worker node using the active
        transport ('quic' = RFC 9000 over UDP + TLS 1.3; 'tcp' = HTTP/1.1 + TCP_NODELAY).
        """
        transport = get_active_transport()
        if transport == "quic":
            status, _hdrs, body = quic_request(
                host=node.host,
                port=node.port,
                method="POST",
                path="/api/execute",
                body=payload,
                headers={
                    "Content-Type": "application/octet-stream",
                    "User-Agent": "GPUHive-Coordinator/QUIC",
                },
                timeout=timeout,
            )
            if status != 200:
                raw_body = body.decode("utf-8", errors="replace")
                raise RuntimeError(f"QUIC {status}: {raw_body}")
            out_tensors, out_meta = TensorProtocol.deserialize_tensors(body)
            del body
            return out_tensors, out_meta

        conn = None
        try:
            conn = http.client.HTTPConnection(node.host, node.port, timeout=timeout)
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            conn.putrequest("POST", "/api/execute")
            conn.putheader("Content-Type", "application/octet-stream")
            conn.putheader("Content-Length", str(len(payload)))
            conn.putheader("User-Agent", "GPUHive-Coordinator/TCP")
            conn.endheaders()
            conn.send(payload)

            resp = conn.getresponse()
            if resp.status != 200:
                raw_body = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {resp.status}: {raw_body}")
            body = resp.read()
            out_tensors, out_meta = TensorProtocol.deserialize_tensors(body)
            del body
            return out_tensors, out_meta
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass

    def dispatch_workload(
        self,
        workload: str,
        inputs: Dict[str, np.ndarray],
        decision: Optional[Dict[str, Any]] = None,
        *,
        _failover_depth: int = 0,
        _failed_nodes: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Main entry point for multi-node task partitioning, streaming, and output merging.
        Includes automatic mid-flight worker failure detection and workload redistribution.
        """
        decision = dict(decision) if decision else {}
        failed_nodes_accum: List[str] = list(_failed_nodes or [])
        online_nodes = [n for n in self.cluster.nodes if n.online]
        if not online_nodes:
            # Fallback to local single-GPU execution
            local_dec = dict(decision)
            local_dec.update({"selected_gpus": [0], "work_distribution": {"GPU0": 1.0}, "execution_mode": "single_device"})
            res, m = self._get_orchestrator().submit(workload, inputs, decision_override=local_dec)
            if failed_nodes_accum:
                m["failover_triggered"] = True
                m["failed_nodes"] = failed_nodes_accum
            return res, m

        num_nodes = len(online_nodes)
        workload_lower = workload.lower()

        # 1. Determine primary tensor and split axis
        if workload_lower in ["matmul", "gemm"]:
            primary_key = "A"
            split_axis = 0
            merge_op = "concat"
        elif workload_lower in ["conv2d", "convolution"]:
            for k in ["input", "in", "X", "x", "features"]:
                if k in inputs:
                    primary_key = k
                    break
            else:
                primary_key = next(iter(inputs.keys()))
            split_axis = 0
            merge_op = "concat"
        elif workload_lower in ["stencil", "stencil2d"]:
            for k in ["input", "grid", "in"]:
                if k in inputs:
                    primary_key = k
                    break
            else:
                primary_key = next(iter(inputs.keys()))
            split_axis = 0
            merge_op = "concat"
        elif workload_lower in ["reduce", "reduction"]:
            for k in ["input", "in", "array", "data", "x"]:
                if k in inputs:
                    primary_key = k
                    break
            else:
                primary_key = next(iter(inputs.keys()))
            split_axis = 0
            op_val = inputs.get("op", "sum")
            op_str = str(op_val.item()) if hasattr(op_val, "item") else str(op_val)
            op_clean = op_str.lower()
            if op_clean in ["max"]:
                merge_op = "max"
            elif op_clean in ["min"]:
                merge_op = "min"
            else:
                merge_op = "sum"
        elif workload_lower in ["batched_infer", "inference", "infer", "batched_inference"]:
            for k in ["input", "in", "x", "batch"]:
                if k in inputs:
                    primary_key = k
                    break
            else:
                primary_key = next(iter(inputs.keys()))
            split_axis = 0
            merge_op = "concat"
        else:
            primary_key = next(iter(inputs.keys()))
            split_axis = 0
            merge_op = "concat"

        primary_arr = inputs[primary_key]
        total_units = primary_arr.shape[split_axis]

        # 2. Compute shares per node strictly honoring RL selected_gpus & work_distribution
        work_dist = decision.get("work_distribution", {}) or {}
        selected_gpus = decision.get("selected_gpus")
        selected_set = {int(g) for g in selected_gpus} if selected_gpus else None

        shares: List[float] = []
        for i in range(num_nodes):
            if selected_set is not None and i not in selected_set:
                shares.append(0.0)
                continue
            val = None
            for key in (f"GPU{i}", f"gpu_{i}", str(i), i):
                if key in work_dist:
                    val = float(work_dist[key])
                    break
            if val is not None:
                shares.append(max(0.0, val))
            elif work_dist:
                # Explicit work_distribution omitted this node -> do not force work onto it
                shares.append(0.0)
            else:
                denom = len(selected_set) if selected_set else num_nodes
                shares.append(1.0 / max(1, denom))

        s_sum = sum(shares)
        if s_sum <= 0.0:
            # Fallback if decision referenced out-of-range GPU ids: assign to first online node
            shares = [1.0 if i == 0 else 0.0 for i in range(num_nodes)]
        else:
            shares = [s / s_sum for s in shares]

        # Exact partition across active nodes (unselected nodes receive strictly (cur, cur))
        active_indices = [i for i, s in enumerate(shares) if s > 0.0]
        counts = [0] * num_nodes
        if len(active_indices) == 1:
            counts[active_indices[0]] = total_units
        else:
            exact = [total_units * shares[i] for i in active_indices]
            floored = [int(np.floor(x)) for x in exact]
            rem = total_units - sum(floored)
            order = sorted(range(len(active_indices)), key=lambda k: exact[k] - floored[k], reverse=True)
            for k in order[:rem]:
                floored[k] += 1
            for k, idx in enumerate(active_indices):
                counts[idx] = floored[k]

        slices: List[Tuple[int, int]] = []
        cur = 0
        for i in range(num_nodes):
            end = cur + counts[i]
            slices.append((cur, end))
            cur = end

        active_node_count = sum(1 for c in counts if c > 0)
        _safe_log(f"\n[+] Multi-Node Dispatcher: Slicing '{workload}' across {active_node_count}/{num_nodes} active GPU nodes (RL-Split):")
        for i, n in enumerate(online_nodes):
            _safe_log(f"    • Node {i} ({n.name} @ {n.host}): rows {slices[i][0]}..{slices[i][1]} ({shares[i]*100:.1f}% share)")

        # Special handling for 2D Stencil: pad 1-row top/bottom halos and iterate per step
        # so seam rows match single-GPU numerical execution identically.
        is_stencil = workload_lower in ["stencil", "stencil2d"]
        stencil_iters = 1
        if is_stencil:
            it_raw = inputs.get("iterations", inputs.get("steps", 1))
            stencil_iters = max(1, int(it_raw.item()) if hasattr(it_raw, "item") else int(it_raw))

        t_dispatch_start = time.perf_counter()
        cur_primary = primary_arr
        node_latencies: Dict[str, float] = {}
        node_metrics_by_idx: Dict[int, Dict[str, Any]] = {}
        worker_metrics_list: List[Dict[str, Any]] = []
        final_output: Any = None

        n_passes = stencil_iters if is_stencil else 1
        for _pass in range(n_passes):
            # 3. Pre-build node-specific input slices and serialized payloads upfront
            node_tasks: List[Dict[str, Any]] = []
            for idx, node in enumerate(online_nodes):
                start_row, end_row = slices[idx]
                count = end_row - start_row
                has_top = is_stencil and (count > 0) and (start_row > 0)
                has_bot = is_stencil and (count > 0) and (end_row < total_units)
                pad_start = start_row - (1 if has_top else 0)
                pad_end = end_row + (1 if has_bot else 0)

                node_tensors: Dict[str, np.ndarray] = {}
                node_params: Dict[str, Any] = {}
                if count > 0:
                    for k, v in inputs.items():
                        if k == primary_key:
                            idx_tuple = [slice(None)] * cur_primary.ndim
                            idx_tuple[split_axis] = slice(pad_start, pad_end)
                            node_tensors[k] = np.ascontiguousarray(cur_primary[tuple(idx_tuple)])
                        elif is_stencil and k in ("iterations", "steps"):
                            node_params[k] = 1
                        elif isinstance(v, np.ndarray):
                            node_tensors[k] = v
                        elif hasattr(v, "detach") and hasattr(v, "numpy"):
                            node_tensors[k] = v.detach().cpu().numpy()
                        else:
                            node_params[k] = v
                    if is_stencil:
                        node_params["iterations"] = 1

                node_decision = dict(decision) if decision else {}
                node_decision.update({
                    "selected_gpus": [0],
                    "work_distribution": {"GPU0": 1.0},
                    "execution_mode": "single_device",
                    "_worker_slice": True,
                })

                payload = None
                stored_tensors = node_tensors
                if not node.is_local and count > 0:
                    rpc_meta = {"workload": workload, "decision": node_decision}
                    rpc_meta.update(node_params)
                    payload = TensorProtocol.serialize_tensors(node_tensors, rpc_meta)
                    stored_tensors = {}

                node_tasks.append({
                    "idx": idx,
                    "node": node,
                    "count": count,
                    "has_top": has_top,
                    "has_bot": has_bot,
                    "node_tensors": stored_tensors,
                    "node_params": node_params,
                    "node_decision": node_decision,
                    "payload": payload,
                })

            # 4. Concurrent Multi-Node Dispatch with Mid-Flight Failover Detection
            # Local GPU compute starts immediately in parallel with remote TCP uploads (no idle wait!).
            results: List[Optional[np.ndarray]] = [None] * num_nodes
            remote_tasks = [t for t in node_tasks if not t["node"].is_local and t["count"] > 0]
            local_tasks = [t for t in node_tasks if t["node"].is_local and t["count"] > 0]

            failed_remote_nodes: List[Tuple[ClusterNode, Exception]] = []
            failed_lock = threading.Lock()

            def _trim_halo(res_arr: Any, task: Dict[str, Any]) -> Any:
                if not is_stencil or res_arr is None or not hasattr(res_arr, "shape"):
                    return res_arr
                lo = 1 if task["has_top"] else 0
                hi = res_arr.shape[0] - (1 if task["has_bot"] else 0)
                return res_arr[lo:hi]

            def _execute_remote_task(task: Dict[str, Any]) -> Tuple[int, Optional[np.ndarray], Dict[str, Any]]:
                idx = task["idx"]
                node = task["node"]
                node_t0 = time.perf_counter()
                try:
                    payload = task["payload"]
                    task["payload"] = None
                    out_tensors, out_meta = self._send_remote_slice(node, payload, timeout=300.0)
                    del payload
                    dt = (time.perf_counter() - node_t0) * 1000.0
                    node_latencies[node.name] = node_latencies.get(node.name, 0.0) + dt
                    return idx, _trim_halo(out_tensors.get("output"), task), out_meta.get("metrics", {})
                except Exception as e:
                    with failed_lock:
                        failed_remote_nodes.append((node, e))
                    return idx, None, {"error": str(e)}

            def _execute_local_task(task: Dict[str, Any]) -> Tuple[int, np.ndarray, Dict[str, Any]]:
                idx = task["idx"]
                node = task["node"]
                node_t0 = time.perf_counter()
                local_inputs = dict(task["node_tensors"])
                local_inputs.update(task["node_params"])
                res, metrics = self._get_orchestrator().submit(
                    workload, local_inputs, decision_override=task["node_decision"]
                )
                dt = (time.perf_counter() - node_t0) * 1000.0
                node_latencies[node.name] = node_latencies.get(node.name, 0.0) + dt
                return idx, _trim_halo(res, task), metrics

            ordered_tasks = remote_tasks + local_tasks
            with ThreadPoolExecutor(max_workers=max(len(ordered_tasks), 1)) as pool:
                futures = []
                for t in ordered_tasks:
                    if t["node"].is_local:
                        futures.append(pool.submit(_execute_local_task, t))
                    else:
                        futures.append(pool.submit(_execute_remote_task, t))

                for fut in as_completed(futures):
                    idx, res_tensor, w_metrics = fut.result()
                    results[idx] = res_tensor
                    if w_metrics and "error" not in w_metrics:
                        worker_metrics_list.append(w_metrics)
                        prev = node_metrics_by_idx.get(idx)
                        if prev is None:
                            node_metrics_by_idx[idx] = dict(w_metrics)
                        else:
                            for k_acc in ("t_exec_ms", "t_comm_ms", "t_idle_ms", "worker_total_latency_ms", "wall_time_ms"):
                                prev[k_acc] = float(prev.get(k_acc, 0.0) or 0.0) + float(w_metrics.get(k_acc, 0.0) or 0.0)

            # Mid-flight automatic failover & redistribution if any remote worker failed!
            if failed_remote_nodes:
                for fnode, ferr in failed_remote_nodes:
                    fnode.online = False
                    fnode.ping_ms = 999.0
                    if fnode.name not in failed_nodes_accum:
                        failed_nodes_accum.append(fnode.name)
                    _safe_log(
                        f"[!] Failover: Worker '{fnode.name}' ({fnode.host}:{fnode.port}) failed mid-flight ({ferr}). "
                        f"Marking offline and redistributing workload..."
                    )
                self.cluster.invalidate_cache()
                surviving = [n for n in self.cluster.nodes if n.online]
                if not surviving or _failover_depth >= len(self.cluster.nodes):
                    err_summary = "; ".join(f"{n.name}: {e}" for n, e in failed_remote_nodes)
                    raise RuntimeError(f"All remote workers failed with no surviving nodes: {err_summary}")
                if len(surviving) == 1 and surviving[0].is_local:
                    local_dec = dict(decision)
                    local_dec.update({
                        "selected_gpus": [0],
                        "work_distribution": {"GPU0": 1.0},
                        "execution_mode": "single_device",
                        "comm_path": "none",
                        "fallback_used": True,
                    })
                    res, m = self._get_orchestrator().submit(workload, inputs, decision_override=local_dec)
                    m["failover_triggered"] = True
                    m["failed_nodes"] = failed_nodes_accum
                    m["participating_nodes"] = [surviving[0].name]
                    m["node_count"] = 1
                    return res, m
                # Redistribute across surviving online nodes (equalized or re-normalized)
                n_surv = len(surviving)
                redist_dec = dict(decision)
                redist_dec["selected_gpus"] = list(range(n_surv))
                redist_dec["work_distribution"] = {f"GPU{i}": 1.0 / n_surv for i in range(n_surv)}
                redist_dec["fallback_used"] = True
                return self.dispatch_workload(
                    workload,
                    inputs,
                    decision=redist_dec,
                    _failover_depth=_failover_depth + 1,
                    _failed_nodes=failed_nodes_accum,
                )

            # 5. Merge results for this pass
            if merge_op == "concat":
                valid_results = [r for r in results if r is not None and getattr(r, "size", 1) > 0]
                final_output = np.concatenate(valid_results, axis=split_axis)
                results.clear()
                del valid_results
                if is_stencil:
                    cur_primary = final_output
            elif merge_op in ["sum", "add"]:
                scalars = [float(r.item()) if hasattr(r, "item") and getattr(r, "size", 1) == 1 else float(r) for r in results if r is not None]
                final_output = float(sum(scalars))
            elif merge_op == "max":
                scalars = [float(r.item()) if hasattr(r, "item") and getattr(r, "size", 1) == 1 else float(r) for r in results if r is not None]
                final_output = float(max(scalars))
            elif merge_op == "min":
                scalars = [float(r.item()) if hasattr(r, "item") and getattr(r, "size", 1) == 1 else float(r) for r in results if r is not None]
                final_output = float(min(scalars))
            else:
                final_output = next((r for r in results if r is not None), None)

        participating = [online_nodes[i].name for i in range(num_nodes) if counts[i] > 0]
        for i in range(num_nodes):
            if counts[i] > 0:
                n_name = online_nodes[i].name
                _safe_log(f"    ✓ Node {i} ({n_name}): GPU compute finished in {node_latencies.get(n_name, 0.0):.2f} ms")

        shape_desc = str(final_output.shape) if hasattr(final_output, "shape") else f"scalar={final_output:.4f}"
        _safe_log(f"[+] Multi-Node Dispatcher: Gathered and merged results ({shape_desc}) via {merge_op.upper()}.\n")

        t_total_ms = (time.perf_counter() - t_dispatch_start) * 1000.0
        per_device_timeline, node_shares, node_roles, real_compute_ms, real_comm_ms, t_idle = (
            self._build_node_timeline_and_metrics(
                online_nodes=online_nodes,
                counts=counts,
                shares=shares,
                total_units=total_units,
                node_latencies=node_latencies,
                node_metrics_by_idx=node_metrics_by_idx,
                t_dispatch_ms=t_total_ms,
                custom_mode=False,
            )
        )

        cached_bin = next(
            (m.get("cached_binary") for m in worker_metrics_list if m.get("cached_binary")),
            "MULTI_NODE_RPC",
        )
        metrics = {
            "t_total_ms": t_total_ms,
            "wall_time_ms": t_total_ms,
            "t_exec_ms": real_compute_ms,
            "t_comm_ms": real_comm_ms,
            "t_idle_ms": t_idle,
            "per_device_timeline": per_device_timeline,
            "backend": "MULTI_NODE_DISTRIBUTED",
            "hardware_mode": "MULTI_NODE_DISTRIBUTED",
            "transport_protocol": get_active_transport(),
            "config_hash": decision.get("config_hash", "000000"),
            "security_gate2_passed": all(m.get("security_gate2_passed", True) for m in worker_metrics_list),
            "binary_cache_hit": "MULTI_NODE_RPC",
            "cached_binary": cached_bin,
            "t_decision_ms": float(decision.get("decision_latency_ms", 0.0)),
            "participating_nodes": participating,
            "node_count": len(participating),
            "node_latencies_ms": node_latencies,
            "node_shares": node_shares,
            "node_roles": node_roles,
            "failover_triggered": bool(failed_nodes_accum),
            "failed_nodes": failed_nodes_accum,
            "decision": decision,
        }

        return final_output, metrics

    def _build_node_timeline_and_metrics(
        self,
        *,
        online_nodes: List[ClusterNode],
        counts: List[int],
        shares: List[float],
        total_units: int,
        node_latencies: Dict[str, float],
        node_metrics_by_idx: Dict[int, Dict[str, Any]],
        t_dispatch_ms: float,
        custom_mode: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float], Dict[str, str], float, float, float]:
        """Compute exact integer-conserving per-node shares (summing to 100.0%), roles, and timings."""
        num_nodes = len(online_nodes)
        active_indices = [i for i in range(num_nodes) if counts[i] > 0]
        lat_vals = [node_latencies.get(online_nodes[i].name, 0.0) for i in active_indices]
        max_node_wall = max(lat_vals) if lat_vals else t_dispatch_ms
        t_idle = float(max_node_wall - min(lat_vals)) if len(lat_vals) > 1 else 0.0

        # Largest-remainder rounding in tenths of a percent from actual dispatched unit counts
        denom = max(1, int(total_units))
        raw_tenths = {i: (counts[i] / denom) * 1000.0 for i in active_indices}
        floor_tenths = {i: int(raw_tenths[i]) for i in active_indices}
        rem_tenths = max(0, 1000 - sum(floor_tenths.values()))
        for i in sorted(active_indices, key=lambda idx: raw_tenths[idx] - floor_tenths[idx], reverse=True)[:rem_tenths]:
            floor_tenths[i] += 1

        per_device_timeline: List[Dict[str, Any]] = []
        node_shares: Dict[str, float] = {}
        node_roles: Dict[str, str] = {}
        comp_vals: List[float] = []
        comm_vals: List[float] = []

        for i in active_indices:
            n_obj = online_nodes[i]
            n_name = n_obj.name
            n_wall = float(node_latencies.get(n_name, 0.0))
            wm = node_metrics_by_idx.get(i, {})
            gpu_comp = float(wm.get("t_exec_ms", 0.0) or 0.0)
            gpu_h2d = float(wm.get("t_comm_ms", 0.0) or 0.0)
            worker_wall = float(wm.get("worker_total_latency_ms", wm.get("wall_time_ms", n_wall)) or n_wall)
            if custom_mode:
                total_comm = gpu_h2d + (max(0.0, n_wall - worker_wall) if not n_obj.is_local else 0.0)
            else:
                net_rpc_comm = max(0.0, n_wall - worker_wall) if not n_obj.is_local else max(0.0, n_wall - gpu_comp - gpu_h2d)
                total_comm = gpu_h2d + net_rpc_comm
                if not n_obj.is_local and gpu_comp <= 0.0:
                    total_comm = max(0.0, n_wall)
            barrier_idle = max(0.0, max_node_wall - n_wall)
            share_pct = round(floor_tenths[i] / 10.0, 1)
            role = "Master / Coordinator" if n_obj.is_local else "Remote Worker"

            comp_vals.append(gpu_comp)
            comm_vals.append(total_comm)
            node_shares[n_name] = share_pct
            node_roles[n_name] = role
            per_device_timeline.append({
                "gpu_id": i,
                "node": n_name,
                "is_local": bool(n_obj.is_local),
                "role": role,
                "share_pct": share_pct,
                "compute_ms": round(gpu_comp, 3),
                "comm_ms": round(total_comm, 3),
                "idle_ms": round(barrier_idle, 3),
                "total_ms": round(n_wall, 3),
            })

        real_compute_ms = float(max(comp_vals)) if comp_vals else 0.0
        real_comm_ms = float(max(comm_vals)) if comm_vals else max(0.0, float(t_dispatch_ms - real_compute_ms))
        return per_device_timeline, node_shares, node_roles, real_compute_ms, real_comm_ms, t_idle

    def dispatch_custom_kernel(
        self,
        kernel_code: str,
        inputs: Dict[str, np.ndarray],
        output_shape: Tuple[int, ...],
        merge: str = "CONCAT_DIM0",
        decision: Optional[Dict[str, Any]] = None,
        *,
        _failover_depth: int = 0,
        _failed_nodes: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Dispatches an arbitrary custom CUDA / C++ kernel across all available cluster nodes.
        Slices the input tensor along dimension 0 according to RL work_distribution,
        transfers code and slices to worker nodes, executes, and concatenates results.
        Supports automatic mid-flight worker failure detection and redistribution.
        """
        failed_nodes_accum: List[str] = list(_failed_nodes or [])
        online_nodes = [n for n in self.cluster.nodes if n.online]
        if not online_nodes:
            raise RuntimeError("No cluster nodes available for multi-node custom kernel execution.")

        num_nodes = len(online_nodes)
        primary_key = next(iter(inputs.keys()))
        primary_arr = inputs[primary_key]
        total_elements = primary_arr.shape[0]

        work_dist = decision.get("work_distribution", {}) if decision else {}
        selected_gpus = decision.get("selected_gpus") if decision else None
        selected_set = {int(g) for g in selected_gpus} if selected_gpus else None

        shares: List[float] = []
        for i in range(num_nodes):
            if selected_set is not None and i not in selected_set:
                shares.append(0.0)
                continue
            val = None
            for key in (f"GPU{i}", f"gpu_{i}", str(i), i):
                if key in work_dist:
                    val = float(work_dist[key])
                    break
            if val is not None:
                shares.append(max(0.0, val))
            elif work_dist:
                shares.append(0.0)
            else:
                denom = len(selected_set) if selected_set else num_nodes
                shares.append(1.0 / max(1, denom))

        s_sum = sum(shares)
        if s_sum <= 0.0:
            shares = [1.0 if i == 0 else 0.0 for i in range(num_nodes)]
        else:
            shares = [s / s_sum for s in shares]

        active_indices = [i for i, s in enumerate(shares) if s > 0.0]
        counts = [0] * num_nodes
        if len(active_indices) == 1:
            counts[active_indices[0]] = total_elements
        else:
            exact = [total_elements * shares[i] for i in active_indices]
            floored = [int(np.floor(x)) for x in exact]
            rem = total_elements - sum(floored)
            order = sorted(range(len(active_indices)), key=lambda k: exact[k] - floored[k], reverse=True)
            for k in order[:rem]:
                floored[k] += 1
            for k, idx in enumerate(active_indices):
                counts[idx] = floored[k]

        slices: List[Tuple[int, int]] = []
        cur = 0
        for i in range(num_nodes):
            end = cur + counts[i]
            slices.append((cur, end))
            cur = end

        _safe_log(f"\n[+] Multi-Node Dispatcher: Slicing custom kernel across {num_nodes} active GPU nodes (RL-Split):")
        for i, n in enumerate(online_nodes):
            _safe_log(f"    • Node {i} ({n.name} @ {n.host}): elements {slices[i][0]}..{slices[i][1]} ({shares[i]*100:.1f}% share)")

        # 3. Pre-build node-specific inputs and serialized payloads upfront
        node_tasks: List[Dict[str, Any]] = []
        for idx, node in enumerate(online_nodes):
            start_row, end_row = slices[idx]
            count = end_row - start_row
            node_inputs = {primary_key: primary_arr[start_row:end_row]} if count > 0 else {}
            node_decision = dict(decision) if decision else {}
            node_decision.update({
                "selected_gpus": [0],
                "work_distribution": {"GPU0": 1.0},
                "execution_mode": "single_device",
                "_worker_slice": True,
            })

            payload = None
            if not node.is_local and count > 0:
                node_inputs_rpc = dict(node_inputs)
                node_inputs_rpc["__kernel_code__"] = np.frombuffer(kernel_code.encode("utf-8"), dtype=np.uint8)
                payload = TensorProtocol.serialize_tensors(
                    node_inputs_rpc,
                    {
                        "workload": "custom",
                        "kernel_code": kernel_code,
                        "output_shape": (count,) + output_shape[1:],
                        "merge": merge,
                        "decision": node_decision,
                    }
                )

            node_tasks.append({
                "idx": idx,
                "node": node,
                "count": count,
                "node_inputs": node_inputs,
                "node_decision": node_decision,
                "payload": payload,
            })

        # 4. Concurrent Multi-Node Dispatch for Custom Kernel with Mid-Flight Failover:
        t_dispatch_start = time.perf_counter()
        results: List[Optional[np.ndarray]] = [None] * num_nodes
        node_latencies: Dict[str, float] = {}

        remote_tasks = [t for t in node_tasks if not t["node"].is_local and t["count"] > 0]
        local_tasks = [t for t in node_tasks if t["node"].is_local and t["count"] > 0]

        failed_remote_nodes: List[Tuple[ClusterNode, Exception]] = []
        failed_lock = threading.Lock()

        def _execute_custom_remote_task(task: Dict[str, Any]) -> Tuple[int, Optional[np.ndarray], Dict[str, Any]]:
            idx = task["idx"]
            node = task["node"]
            node_t0 = time.perf_counter()
            try:
                payload = task["payload"]
                task["payload"] = None
                out_tensors, out_meta = self._send_remote_slice(node, payload, timeout=300.0)
                del payload
                node_latencies[node.name] = (time.perf_counter() - node_t0) * 1000.0
                return idx, out_tensors.get("output"), out_meta.get("metrics", {})
            except Exception as e:
                with failed_lock:
                    failed_remote_nodes.append((node, e))
                return idx, None, {"error": str(e)}

        def _execute_custom_local_task(task: Dict[str, Any]) -> Tuple[int, np.ndarray, Dict[str, Any]]:
            idx = task["idx"]
            node = task["node"]
            count = task["count"]
            node_t0 = time.perf_counter()
            res, metrics = self._get_orchestrator().submit_custom(
                kernel_code=kernel_code,
                inputs=task["node_inputs"],
                output_shape=(count,) + output_shape[1:],
                merge=merge,
                decision_override=task["node_decision"],
            )
            node_latencies[node.name] = (time.perf_counter() - node_t0) * 1000.0
            return idx, res, metrics

        node_metrics_by_idx: Dict[int, Dict[str, Any]] = {}
        worker_metrics_list = []
        ordered_tasks = remote_tasks + local_tasks

        with ThreadPoolExecutor(max_workers=max(len(ordered_tasks), 1)) as pool:
            futures = []
            for t in ordered_tasks:
                if t["node"].is_local:
                    futures.append(pool.submit(_execute_custom_local_task, t))
                else:
                    futures.append(pool.submit(_execute_custom_remote_task, t))

            for fut in as_completed(futures):
                idx, res_tensor, w_metrics = fut.result()
                results[idx] = res_tensor
                if w_metrics and "error" not in w_metrics:
                    worker_metrics_list.append(w_metrics)
                    node_metrics_by_idx[idx] = dict(w_metrics)
                    n_name = online_nodes[idx].name
                    lat = node_latencies.get(n_name, 0.0)
                    _safe_log(f"    ✓ Node {idx} ({n_name}): custom kernel slice finished in {lat:.2f} ms")

        if failed_remote_nodes:
            for fnode, ferr in failed_remote_nodes:
                fnode.online = False
                fnode.ping_ms = 999.0
                if fnode.name not in failed_nodes_accum:
                    failed_nodes_accum.append(fnode.name)
                _safe_log(
                    f"[!] Failover (custom): Worker '{fnode.name}' ({fnode.host}:{fnode.port}) failed mid-flight ({ferr}). "
                    f"Redistributing across surviving nodes..."
                )
            self.cluster.invalidate_cache()
            surviving = [n for n in self.cluster.nodes if n.online]
            if not surviving or _failover_depth >= len(self.cluster.nodes):
                err_summary = "; ".join(f"{n.name}: {e}" for n, e in failed_remote_nodes)
                raise RuntimeError(f"Custom kernel dispatch failed with no surviving nodes: {err_summary}")
            if len(surviving) == 1 and surviving[0].is_local:
                local_dec = dict(decision) if decision else {}
                local_dec.update({
                    "selected_gpus": [0],
                    "work_distribution": {"GPU0": 1.0},
                    "execution_mode": "single_device",
                    "comm_path": "none",
                    "fallback_used": True,
                })
                res, m = self._get_orchestrator().submit_custom(
                    kernel_code=kernel_code,
                    inputs=inputs,
                    output_shape=output_shape,
                    merge=merge,
                    decision_override=local_dec,
                )
                m["failover_triggered"] = True
                m["failed_nodes"] = failed_nodes_accum
                m["participating_nodes"] = [surviving[0].name]
                m["node_count"] = 1
                return res, m
            n_surv = len(surviving)
            redist_dec = dict(decision) if decision else {}
            redist_dec["selected_gpus"] = list(range(n_surv))
            redist_dec["work_distribution"] = {f"GPU{i}": 1.0 / n_surv for i in range(n_surv)}
            redist_dec["fallback_used"] = True
            return self.dispatch_custom_kernel(
                kernel_code=kernel_code,
                inputs=inputs,
                output_shape=output_shape,
                merge=merge,
                decision=redist_dec,
                _failover_depth=_failover_depth + 1,
                _failed_nodes=failed_nodes_accum,
            )

        valid_results = [r for r in results if r is not None and r.size > 0]
        final_output = np.concatenate(valid_results, axis=0) if valid_results else np.zeros(output_shape, dtype=primary_arr.dtype)
        _safe_log(f"[+] Multi-Node Dispatcher: Gathered and merged results into {final_output.shape} array.\n")

        t_total_ms = (time.perf_counter() - t_dispatch_start) * 1000.0
        per_device_timeline, node_shares, node_roles, real_compute_ms, real_comm_ms, t_idle = (
            self._build_node_timeline_and_metrics(
                online_nodes=online_nodes,
                counts=counts,
                shares=shares,
                total_units=total_elements,
                node_latencies=node_latencies,
                node_metrics_by_idx=node_metrics_by_idx,
                t_dispatch_ms=t_total_ms,
                custom_mode=True,
            )
        )

        cached_bin = next(
            (m.get("cached_binary") for m in worker_metrics_list if m.get("cached_binary")),
            "MULTI_NODE_RPC",
        )
        participating = [online_nodes[i].name for i in range(num_nodes) if counts[i] > 0]
        metrics = {
            "t_total_ms": t_total_ms,
            "wall_time_ms": t_total_ms,
            "t_exec_ms": real_compute_ms,
            "t_comm_ms": real_comm_ms,
            "t_idle_ms": t_idle,
            "per_device_timeline": per_device_timeline,
            "backend": "MULTI_NODE_DISTRIBUTED",
            "hardware_mode": "MULTI_NODE_DISTRIBUTED",
            "transport_protocol": get_active_transport(),
            "config_hash": decision.get("config_hash", "000000") if decision else "000000",
            "security_gate2_passed": all(m.get("security_gate2_passed", True) for m in worker_metrics_list),
            "binary_cache_hit": "MULTI_NODE_RPC",
            "cached_binary": cached_bin,
            "t_decision_ms": float(decision.get("decision_latency_ms", 0.0)) if decision else 0.0,
            "participating_nodes": participating,
            "node_count": len(participating),
            "node_latencies_ms": node_latencies,
            "node_shares": node_shares,
            "node_roles": node_roles,
            "failover_triggered": bool(failed_nodes_accum),
            "failed_nodes": failed_nodes_accum,
            "decision": decision,
        }
        return final_output, metrics

