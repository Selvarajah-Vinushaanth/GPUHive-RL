"""Phase 2 runtime verification tests: remote solo GPU routing (I-1), TCP_NODELAY (I-5), and 6-strategy winner (I-3)."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from http.server import HTTPServer

import numpy as np

from gpuhive_runtime.cluster.manager import ClusterNode
from gpuhive_runtime.cluster.worker import ThreadedWorkerServer, WorkerRequestHandler
from gpuhive_runtime.orchestrator import GPUHiveOrchestrator
from gpuhive_runtime.webui.dashboard import GPUHiveDashboardHandler


def test_remote_solo_gpu_override_routes_to_remote_worker():
    """Bug I-1 regression test: single_device override on GPU 1 must execute on remote worker, NOT local GPU 0."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    srv = ThreadedWorkerServer(("127.0.0.1", port), WorkerRequestHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    try:
        orch = GPUHiveOrchestrator()
        orch.cluster.nodes = [
            ClusterNode(node_id=0, name="master_node", host="127.0.0.1", port=8765, is_local=True, online=True, gpus=[{"id": 0}]),
            ClusterNode(node_id=1, name="worker_node_1", host="127.0.0.1", port=port, is_local=False, online=True, gpus=[{"id": 0}]),
        ]
        # Prevent probe_cluster from overwriting synthetic 2-node topology
        orch.cluster._last_probe_ts = time.time() + 60.0

        A = np.random.default_rng(11).standard_normal((32, 32), dtype=np.float32)
        B = np.random.default_rng(22).standard_normal((32, 32), dtype=np.float32)

        out, metrics = orch.submit(
            "matmul",
            {"A": A, "B": B},
            decision_override={
                "selected_gpus": [1],
                "work_distribution": {"GPU1": 1.0},
                "chunk_size": 1,
                "execution_mode": "single_device",
            },
        )
        assert np.allclose(out, A @ B, atol=1e-3)
        assert metrics["hardware_mode"] == "MULTI_NODE_DISTRIBUTED"
        assert metrics["participating_nodes"] == ["worker_node_1"]
        assert metrics["node_count"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_dashboard_benchmark_returns_6_strategies_and_honest_winner():
    """Bug I-3 regression test: /api/run_benchmark returns all 6 strategies and marks only the true minimum-ms winner."""
    srv = HTTPServer(("127.0.0.1", 0), GPUHiveDashboardHandler)
    _, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/run_benchmark",
            data=json.dumps({"workload": "matmul", "size": 256}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        strategies = data["baselines"].get("strategies", [])
        assert len(strategies) == 6
        ids = {s["id"] for s in strategies}
        assert ids == {"gpuhive_rl", "single_gpu", "equal_split", "proportional", "regression", "dynamic"}

        feasible = [s for s in strategies if s["feasible"] and s["ms"] is not None]
        min_ms = min(s["ms"] for s in feasible)
        winners = [s for s in strategies if s["winner"]]
        assert len(winners) == 1
        assert winners[0]["ms"] <= min_ms * 1.01 + 1e-6
    finally:
        srv.shutdown()
        srv.server_close()


def test_dispatcher_safe_log_and_per_device_timeline(monkeypatch):
    """Ensure detached PTY stdout (OSError) never crashes DistributedDispatcher and per_device_timeline is populated."""
    import builtins
    from gpuhive_runtime.cluster import dispatcher as disp_mod

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    srv = ThreadedWorkerServer(("127.0.0.1", port), WorkerRequestHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    try:
        orch = GPUHiveOrchestrator()
        orch.cluster.nodes = [
            ClusterNode(node_id=0, name="master_node", host="127.0.0.1", port=8765, is_local=True, online=True, gpus=[{"id": 0}]),
            ClusterNode(node_id=1, name="worker_node_1", host="127.0.0.1", port=port, is_local=False, online=True, gpus=[{"id": 0}]),
        ]
        orch.cluster._last_probe_ts = time.time() + 60.0

        def _broken_print(*args, **kwargs):
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(builtins, "print", _broken_print)

        A = np.random.default_rng(7).standard_normal((64, 64), dtype=np.float32)
        B = np.random.default_rng(8).standard_normal((64, 64), dtype=np.float32)
        out, metrics = orch.submit(
            "matmul",
            {"A": A, "B": B},
            decision_override={
                "selected_gpus": [0, 1],
                "work_distribution": {"GPU0": 0.5, "GPU1": 0.5},
                "chunk_size": 1,
                "execution_mode": "data_parallel",
            },
        )
        assert np.allclose(out, A @ B, atol=1e-3)
        tl = metrics.get("per_device_timeline", [])
        assert len(tl) == 2
        assert all("compute_ms" in d and "comm_ms" in d and "total_ms" in d for d in tl)
    finally:
        srv.shutdown()
        srv.server_close()


def test_scaling_sweep_6_strategies_and_policy_playground_hw_verify():
    """Verify /api/run_scaling_sweep returns 6 real strategies + geomean summary and /api/test_policy supports hardware verification."""
    srv = HTTPServer(("127.0.0.1", 0), GPUHiveDashboardHandler)
    _, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/run_scaling_sweep",
            data=json.dumps({"workload": "matmul", "sizes": [256, 512]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            sweep = json.loads(resp.read().decode("utf-8"))
        assert len(sweep["results"]) == 2
        row = sweep["results"][0]
        for col in ("gpuhive_ms", "single_gpu_ms", "equal_split_ms", "proportional_ms", "regression_ms", "dynamic_ms"):
            assert col in row
        assert "geomean_ms" in sweep["summary"]

        req_tp = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/test_policy",
            data=json.dumps({"task": "matmul", "size": 512, "verify_hardware": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_tp, timeout=30) as resp:
            assert resp.status == 200
            tp = json.loads(resp.read().decode("utf-8"))["result"]
        hw = tp["hardware_verification"]
        assert hw["ran"] is True
        assert hw["parity_passed"] is True
    finally:
        srv.shutdown()
        srv.server_close()
