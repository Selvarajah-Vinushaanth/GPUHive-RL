"""
Unit and integration tests for GPUHive Visual Operations Studio dashboard backend API.
Covers:
- /api/cluster_info
- /api/cache_info
- /api/cache_clear
- /api/run_scaling_sweep
"""

import json
import threading
import urllib.request
from http.server import HTTPServer
import pytest
from gpuhive_runtime.dashboard import GPUHiveDashboardHandler
from gpuhive_runtime.webui import GPUHiveDashboardHandler



class ThreadedServer(HTTPServer):
    pass


@pytest.fixture(scope="module")
def dashboard_server():
    server = ThreadedServer(("127.0.0.1", 0), GPUHiveDashboardHandler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    yield base_url
    server.shutdown()
    server.server_close()


def test_dashboard_cluster_info(dashboard_server):
    url = f"{dashboard_server}/api/cluster_info"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert "devices" in data
        assert "backend" in data
        assert "cached_binaries" in data


def test_dashboard_cache_info_and_clear(dashboard_server):
    # Test GET /api/cache_info
    url_info = f"{dashboard_server}/api/cache_info"
    with urllib.request.urlopen(url_info, timeout=5) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert "total_binaries" in data
        assert "total_bytes" in data
        assert "catalog" in data

    # Test POST /api/cache_clear
    url_clear = f"{dashboard_server}/api/cache_clear"
    post_req = urllib.request.Request(
        url_clear,
        data=json.dumps({}).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(post_req, timeout=5) as resp:
        assert resp.status == 200
        clear_data = json.loads(resp.read().decode("utf-8"))
        assert clear_data["status"] == "cleared"
        assert "freed_bytes" in clear_data
        assert "stats" in clear_data
        assert clear_data["stats"]["total_binaries"] == 0


def test_dashboard_run_scaling_sweep_matmul(dashboard_server):
    url = f"{dashboard_server}/api/run_scaling_sweep"
    payload = {
        "workload": "matmul",
        "sizes": [128, 256]
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["workload"] == "matmul"
        assert len(data["results"]) == 2
        for r in data["results"]:
            assert "size" in r
            assert "label" in r
            assert "gpuhive_ms" in r
            assert "single_gpu_ms" in r
            assert "equal_split_ms" in r
            assert "speedup_vs_single" in r
            assert "speedup_vs_equal" in r
            assert r["gpuhive_ms"] > 0
            assert r["speedup_vs_single"] > 0


def test_dashboard_run_scaling_sweep_all_workloads(dashboard_server):
    url = f"{dashboard_server}/api/run_scaling_sweep"
    for wl in ["stencil", "reduce", "batched_infer"]:
        payload = {"workload": wl, "sizes": [128, 256]}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["workload"] == wl
            assert len(data["results"]) == 2
            for r in data["results"]:
                assert r["gpuhive_ms"] > 0
                assert r["single_gpu_ms"] > 0
                assert r["equal_split_ms"] > 0


def test_dashboard_run_benchmark_all_workloads(dashboard_server):
    url = f"{dashboard_server}/api/run_benchmark"
    for wl in ["matmul", "conv2d", "heavy_compute", "stencil", "reduce", "batched_infer"]:
        payload = {"workload": wl, "size": 256}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["workload"] == wl
            assert data["total_latency_ms"] > 0
            assert "baselines" in data
            assert data["baselines"]["single_gpu_ms"] > 0
            assert data["baselines"]["equal_split_ms"] > 0


def test_dashboard_recent_runs_experiments_and_no_hardcoded_html(dashboard_server):
    """Verify new telemetry endpoints, real node state fields, and zero hardcoded GPU strings in HTML."""
    with urllib.request.urlopen(f"{dashboard_server}/", timeout=5) as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert "GPUHive Operations Studio" in html
        assert "RTX 4070 Ti SUPER" not in html
        assert "CUDA 12.8" not in html

    with urllib.request.urlopen(f"{dashboard_server}/api/status", timeout=5) as resp:
        status = json.loads(resp.read().decode("utf-8"))
        assert "active_policy" in status
        assert "recent_runs_count" in status
        if status.get("cluster", {}).get("is_multi_node"):
            for node in status["cluster"]["nodes"]:
                assert node["state"] in ("connected", "busy", "offline", "failed")
                assert node["role"] in ("Master", "Worker")

    with urllib.request.urlopen(f"{dashboard_server}/api/recent_runs", timeout=5) as resp:
        runs_data = json.loads(resp.read().decode("utf-8"))
        assert isinstance(runs_data.get("runs"), list)
        assert len(runs_data["runs"]) >= 1  # populated by earlier benchmark tests

    with urllib.request.urlopen(f"{dashboard_server}/api/experiments", timeout=5) as resp:
        exp_data = json.loads(resp.read().decode("utf-8"))
        assert isinstance(exp_data.get("experiments"), list)
        assert "active_policy" in exp_data

    # Verify unified /training route & /api/training_status on Operations Studio port
    with urllib.request.urlopen(f"{dashboard_server}/training", timeout=5) as resp:
        assert resp.status == 200
        t_html = resp.read().decode("utf-8")
        assert "GPUHive RL" in t_html and "Training Studio" in t_html

    with urllib.request.urlopen(f"{dashboard_server}/api/training_status", timeout=5) as resp:
        ts = json.loads(resp.read().decode("utf-8"))
        assert "training" in ts and "hardware" in ts and "active_policy" in ts


def test_worker_remote_exec_command_allowlist_and_routing():
    """Verify WorkerRequestHandler /api/exec_command enforces allowlist and rejects shell injection."""
    import socket
    import urllib.error
    from gpuhive_runtime.cluster.worker import ThreadedWorkerServer, WorkerRequestHandler

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    srv = ThreadedWorkerServer(("127.0.0.1", port), WorkerRequestHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Blocked command / shell injection -> 403
        for bad in ["cat /etc/passwd", 'python -c "print(1)" && id']:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/exec_command",
                data=json.dumps({"command": bad}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=5)
            assert exc.value.code == 403

        # 2. Allowlisted command -> 200
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/exec_command",
            data=json.dumps({"command": 'python -c "print(99)"'}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["exit_code"] == 0
            assert "99" in data["stdout"]
    finally:
        srv.shutdown()
        srv.server_close()




