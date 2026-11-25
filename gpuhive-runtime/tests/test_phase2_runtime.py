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
