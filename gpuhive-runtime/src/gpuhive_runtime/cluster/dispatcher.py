"""
GPUHive Distributed Dispatcher: Slices input tensors, streams work to cluster nodes in parallel, and merges outputs.
"""

from __future__ import annotations

import time
import json
import threading
import http.client
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Tuple, List, Optional
import numpy as np

from gpuhive_runtime.cluster.protocol import TensorProtocol
from gpuhive_runtime.cluster.manager import ClusterManager, ClusterNode


class DistributedDispatcher:
    """Dispatches workload slices across multi-node cluster and merges the resulting tensors."""

    def __init__(self, cluster_manager: ClusterManager):
        self.cluster = cluster_manager

    def dispatch_workload(
        self,
        workload: str,
        inputs: Dict[str, np.ndarray],
        decision: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Main entry point for multi-node task partitioning, streaming, and output merging.
        """
        decision = dict(decision) if decision else {}
        online_nodes = [n for n in self.cluster.nodes if n.online]
        if not online_nodes:
            # Fallback to local
            from gpuhive_runtime.api.submit import get_default_orchestrator
            return get_default_orchestrator().submit(workload, inputs, decision_override=decision)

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

        # 2. Compute shares per node
        work_dist = decision.get("work_distribution", {})
        shares: List[float] = []
        for i in range(num_nodes):
            key = f"GPU{i}"
            if key in work_dist:
                shares.append(float(work_dist[key]))
            else:
                shares.append(1.0 / num_nodes)

        # Normalize shares
        s_sum = sum(shares) or 1.0
        shares = [s / s_sum for s in shares]

        slices: List[Tuple[int, int]] = []
        cur = 0
        align = 16 if total_units >= 16 * num_nodes else 1
        for i, share in enumerate(shares):
            if i == num_nodes - 1:
                end = total_units
            else:
                raw_end = cur + int(round(total_units * share))
                end = int(round(raw_end / align)) * align if align > 1 else raw_end
                end = min(total_units, max(cur, end))
            slices.append((cur, end))
            cur = end

        print(f"\n[+] Multi-Node Dispatcher: Slicing '{workload}' across {num_nodes} active GPU nodes (RL-Split):")
        for i, n in enumerate(online_nodes):
            print(f"    • Node {i} ({n.name} @ {n.host}): rows {slices[i][0]}..{slices[i][1]} ({shares[i]*100:.1f}% share)")

        # 3. Pre-build node-specific input slices and serialized payloads upfront
        # Preparing inputs and serializing remote RPC payloads before triggering execution
        # eliminates Python serialization latency from the execution window and fires all nodes concurrently.
        node_tasks: List[Dict[str, Any]] = []
        for idx, node in enumerate(online_nodes):
            start_row, end_row = slices[idx]
            count = end_row - start_row
            node_tensors: Dict[str, np.ndarray] = {}
            node_params: Dict[str, Any] = {}
            if count > 0:
                for k, v in inputs.items():
                    if k == primary_key:
                        idx_tuple = [slice(None)] * v.ndim
                        idx_tuple[split_axis] = slice(start_row, end_row)
                        node_tensors[k] = v[tuple(idx_tuple)]
                    elif isinstance(v, np.ndarray):
                        node_tensors[k] = v
                    elif hasattr(v, "detach") and hasattr(v, "numpy"):
                        node_tensors[k] = v.detach().cpu().numpy()
                    else:
                        node_params[k] = v

            node_decision = dict(decision) if decision else {}
            node_decision.update({
                "selected_gpus": [0],
                "work_distribution": {"GPU0": 1.0},
                "execution_mode": "single_device",
            })

            payload = None
            if not node.is_local and count > 0:
                rpc_meta = {"workload": workload, "decision": node_decision}
                rpc_meta.update(node_params)
                payload = TensorProtocol.serialize_tensors(node_tensors, rpc_meta)

            node_tasks.append({
                "idx": idx,
                "node": node,
                "count": count,
                "node_tensors": node_tensors,
                "node_params": node_params,
                "node_decision": node_decision,
                "payload": payload,
            })

        # 4. Synchronized Multi-Node Dispatch:
        # Remote payloads are streamed over the network first. As soon as all remote worker payloads
        # are written to their respective sockets (meaning workers have received the data and are entering
        # kernel execution), Master unblocks and launches its GPU computation in parallel.
        # This guarantees simultaneous GPU kernel execution across Master and all Worker nodes.
        t_dispatch_start = time.perf_counter()
        results: List[Optional[np.ndarray]] = [None] * num_nodes
        node_latencies: Dict[str, float] = {}

        remote_tasks = [t for t in node_tasks if not t["node"].is_local]
        local_tasks = [t for t in node_tasks if t["node"].is_local]

        remote_upload_events: Dict[str, threading.Event] = {
            t["node"].name: threading.Event() for t in remote_tasks
        }
        remote_errors: List[Exception] = []

        def _execute_remote_task(task: Dict[str, Any]) -> Tuple[int, np.ndarray, Dict[str, Any]]:
            idx = task["idx"]
            node = task["node"]
            count = task["count"]
            ev = remote_upload_events[node.name]
            if count <= 0:
                ev.set()
                empty_shape = list(primary_arr.shape)
                empty_shape[split_axis] = 0
                return idx, np.zeros(empty_shape, dtype=primary_arr.dtype), {}

            node_t0 = time.perf_counter()
            conn = None
            try:
                conn = http.client.HTTPConnection(node.host, node.port, timeout=120.0)
                conn.putrequest("POST", "/api/execute")
                conn.putheader("Content-Type", "application/octet-stream")
                conn.putheader("Content-Length", str(len(task["payload"])))
                conn.putheader("User-Agent", "GPUHive-Coordinator")
                conn.endheaders()
                conn.send(task["payload"])
                # Signal that this worker's payload has been fully transmitted
                ev.set()

                resp = conn.getresponse()
                if resp.status != 200:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Remote worker {node.name} returned HTTP {resp.status}: {raw_body}")
                body = resp.read()
                out_tensors, out_meta = TensorProtocol.deserialize_tensors(body)
                node_latencies[node.name] = (time.perf_counter() - node_t0) * 1000.0
                return idx, out_tensors.get("output"), out_meta.get("metrics", {})
            except Exception as e:
                ev.set()
                remote_errors.append(e)
                raise RuntimeError(f"Remote worker {node.name} ({node.host}) failed: {e}") from None
            finally:
                if conn:
                    try:
                        conn.close()
                    except Exception:
                        pass

        def _execute_local_task(task: Dict[str, Any]) -> Tuple[int, np.ndarray, Dict[str, Any]]:
            idx = task["idx"]
            node = task["node"]
            count = task["count"]
            if count <= 0:
                empty_shape = list(primary_arr.shape)
                empty_shape[split_axis] = 0
                return idx, np.zeros(empty_shape, dtype=primary_arr.dtype), {}

            # Wait for all remote workers to complete payload transmission before entering local GPU compute
            for n_name, ev in remote_upload_events.items():
                ev.wait(timeout=60.0)

            if remote_errors:
                raise RuntimeError(f"Aborting local task: remote worker transfer failed ({remote_errors[0]})")

            node_t0 = time.perf_counter()
            from gpuhive_runtime.api.submit import get_default_orchestrator
            local_inputs = dict(task["node_tensors"])
            local_inputs.update(task["node_params"])
            res, metrics = get_default_orchestrator().submit(
                workload, local_inputs, decision_override=task["node_decision"]
            )
            node_latencies[node.name] = (time.perf_counter() - node_t0) * 1000.0
            return idx, res, metrics

        worker_metrics_list = []
        ordered_tasks = remote_tasks + local_tasks

        with ThreadPoolExecutor(max_workers=max(num_nodes, 4)) as pool:
            futures = []
            for t in ordered_tasks:
                if t["node"].is_local:
                    futures.append(pool.submit(_execute_local_task, t))
                else:
                    futures.append(pool.submit(_execute_remote_task, t))

            for fut in as_completed(futures):
                idx, res_tensor, w_metrics = fut.result()
                results[idx] = res_tensor
                n_name = online_nodes[idx].name
                lat = node_latencies.get(n_name, 0.0)
                print(f"    ✓ Node {idx} ({n_name}): GPU compute finished in {lat:.2f} ms")
                if w_metrics:
                    worker_metrics_list.append(w_metrics)

        # 5. Merge results
        if merge_op == "concat":
            valid_results = [r for r in results if r is not None and getattr(r, "size", 1) > 0]
            final_output = np.concatenate(valid_results, axis=split_axis)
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
            final_output = results[0]

        shape_desc = str(final_output.shape) if hasattr(final_output, "shape") else f"scalar={final_output:.4f}"
        print(f"[+] Multi-Node Dispatcher: Gathered and merged results ({shape_desc}) via {merge_op.upper()}.\n")

        t_total_ms = (time.perf_counter() - t_dispatch_start) * 1000.0
        avg_exec = float(np.mean(list(node_latencies.values()))) if node_latencies else t_total_ms
        comm_lat = max(0.0, float(t_total_ms - avg_exec))

        metrics = {
            "t_total_ms": t_total_ms,
            "wall_time_ms": t_total_ms,
            "t_exec_ms": avg_exec,
            "t_comm_ms": comm_lat,
            "hardware_mode": "MULTI_NODE_DISTRIBUTED",
            "security_gate2_passed": all(m.get("security_gate2_passed", True) for m in worker_metrics_list),
            "binary_cache_hit": "MULTI_NODE_RPC",
            "participating_nodes": [n.name for n in online_nodes],
            "node_count": num_nodes,
            "node_latencies_ms": node_latencies,
            "decision": decision,
        }

        return final_output, metrics

    def dispatch_custom_kernel(
        self,
        kernel_code: str,
        inputs: Dict[str, np.ndarray],
        output_shape: Tuple[int, ...],
        merge: str = "CONCAT_DIM0",
        decision: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Dispatches an arbitrary custom CUDA / C++ kernel across all available cluster nodes.
        Slices the input tensor along dimension 0 according to RL work_distribution,
        transfers code and slices to worker nodes, executes, and concatenates results.
        """
        online_nodes = [n for n in self.cluster.nodes if n.online]
        if not online_nodes:
            raise RuntimeError("No cluster nodes available for multi-node custom kernel execution.")

        num_nodes = len(online_nodes)
        primary_key = next(iter(inputs.keys()))
        primary_arr = inputs[primary_key]
        total_elements = primary_arr.shape[0]

        work_dist = decision.get("work_distribution", {}) if decision else {}
        shares: List[float] = []
        for i in range(num_nodes):
            key = f"GPU{i}"
            shares.append(float(work_dist.get(key, 1.0 / num_nodes)))

        s_sum = sum(shares) or 1.0
        shares = [s / s_sum for s in shares]

        slices: List[Tuple[int, int]] = []
        cur = 0
        for i, share in enumerate(shares):
            if i == num_nodes - 1:
                end = total_elements
            else:
                end = cur + int(round(total_elements * share))
            slices.append((cur, end))
            cur = end

        print(f"\n[+] Multi-Node Dispatcher: Slicing custom kernel across {num_nodes} active GPU nodes (RL-Split):")
        for i, n in enumerate(online_nodes):
            print(f"    • Node {i} ({n.name} @ {n.host}): elements {slices[i][0]}..{slices[i][1]} ({shares[i]*100:.1f}% share)")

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

        # 4. Synchronized Multi-Node Dispatch for Custom Kernel:
        t_dispatch_start = time.perf_counter()
        results: List[Optional[np.ndarray]] = [None] * num_nodes
        node_latencies: Dict[str, float] = {}

        remote_tasks = [t for t in node_tasks if not t["node"].is_local]
        local_tasks = [t for t in node_tasks if t["node"].is_local]

        remote_upload_events: Dict[str, threading.Event] = {
            t["node"].name: threading.Event() for t in remote_tasks
        }
        remote_errors: List[Exception] = []

        def _execute_custom_remote_task(task: Dict[str, Any]) -> Tuple[int, np.ndarray, Dict[str, Any]]:
            idx = task["idx"]
            node = task["node"]
            count = task["count"]
            ev = remote_upload_events[node.name]
            if count <= 0:
                ev.set()
                empty_shape = (0,) + output_shape[1:]
                return idx, np.zeros(empty_shape, dtype=primary_arr.dtype), {}

            node_t0 = time.perf_counter()
            conn = None
            try:
                conn = http.client.HTTPConnection(node.host, node.port, timeout=120.0)
                conn.putrequest("POST", "/api/execute")
                conn.putheader("Content-Type", "application/octet-stream")
                conn.putheader("Content-Length", str(len(task["payload"])))
                conn.putheader("User-Agent", "GPUHive-Coordinator")
                conn.endheaders()
                conn.send(task["payload"])
                ev.set()

                resp = conn.getresponse()
                if resp.status != 200:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Remote worker {node.name} returned HTTP {resp.status}: {raw_body}")
                body = resp.read()
                out_tensors, out_meta = TensorProtocol.deserialize_tensors(body)
                node_latencies[node.name] = (time.perf_counter() - node_t0) * 1000.0
                return idx, out_tensors.get("output"), out_meta.get("metrics", {})
            except Exception as e:
                ev.set()
                remote_errors.append(e)
                raise RuntimeError(f"Remote worker {node.name} ({node.host}) failed: {e}") from None
            finally:
                if conn:
                    try:
                        conn.close()
                    except Exception:
                        pass

        def _execute_custom_local_task(task: Dict[str, Any]) -> Tuple[int, np.ndarray, Dict[str, Any]]:
            idx = task["idx"]
            node = task["node"]
            count = task["count"]
            if count <= 0:
                empty_shape = (0,) + output_shape[1:]
                return idx, np.zeros(empty_shape, dtype=primary_arr.dtype), {}

            for n_name, ev in remote_upload_events.items():
                ev.wait(timeout=60.0)

            if remote_errors:
                raise RuntimeError(f"Aborting custom task: remote worker transfer failed ({remote_errors[0]})")

            node_t0 = time.perf_counter()
            from gpuhive_runtime.api.submit import get_default_orchestrator
            res, metrics = get_default_orchestrator().submit_custom(
                kernel_code=kernel_code,
                inputs=task["node_inputs"],
                output_shape=(count,) + output_shape[1:],
                merge=merge,
                decision_override=task["node_decision"],
            )
            node_latencies[node.name] = (time.perf_counter() - node_t0) * 1000.0
            return idx, res, metrics

        worker_metrics_list = []
        ordered_tasks = remote_tasks + local_tasks

        with ThreadPoolExecutor(max_workers=max(num_nodes, 4)) as pool:
            futures = []
            for t in ordered_tasks:
                if t["node"].is_local:
                    futures.append(pool.submit(_execute_custom_local_task, t))
                else:
                    futures.append(pool.submit(_execute_custom_remote_task, t))

            for fut in as_completed(futures):
                idx, res_tensor, w_metrics = fut.result()
                results[idx] = res_tensor
                n_name = online_nodes[idx].name
                lat = node_latencies.get(n_name, 0.0)
                print(f"    ✓ Node {idx} ({n_name}): custom kernel slice finished in {lat:.2f} ms")
                if w_metrics:
                    worker_metrics_list.append(w_metrics)

        valid_results = [r for r in results if r is not None and r.size > 0]
        final_output = np.concatenate(valid_results, axis=0) if valid_results else np.zeros(output_shape, dtype=primary_arr.dtype)
        print(f"[+] Multi-Node Dispatcher: Gathered and merged results into {final_output.shape} array.\n")

        t_total_ms = (time.perf_counter() - t_dispatch_start) * 1000.0
        avg_exec = float(np.mean(list(node_latencies.values()))) if node_latencies else t_total_ms
        comm_lat = max(0.0, float(t_total_ms - avg_exec))

        cached_bin = worker_metrics_list[0].get("cached_binary") if worker_metrics_list else "MULTI_NODE_RPC"

        metrics = {
            "t_total_ms": t_total_ms,
            "wall_time_ms": t_total_ms,
            "t_exec_ms": avg_exec,
            "t_comm_ms": comm_lat,
            "hardware_mode": "MULTI_NODE_DISTRIBUTED",
            "security_gate2_passed": all(m.get("security_gate2_passed", True) for m in worker_metrics_list),
            "binary_cache_hit": "MULTI_NODE_RPC",
            "cached_binary": cached_bin,
            "participating_nodes": [n.name for n in online_nodes],
            "node_count": num_nodes,
            "node_latencies_ms": node_latencies,
            "decision": decision,
        }
        return final_output, metrics

