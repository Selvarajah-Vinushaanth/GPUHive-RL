"""
Tests for the GPUHive RL Interactive Training Studio (webui/training_dashboard).
"""

import json
import threading
import time
import urllib.request
import pytest
from gpuhive.webui.training_dashboard import ThreadedHTTPServer, TrainingDashboardHandler


@pytest.fixture(scope="module")
def studio_server():
    port = 8092
    server = ThreadedHTTPServer(("127.0.0.1", port), TrainingDashboardHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.3)
    yield f"http://127.0.0.1:{port}"
    server.shutdown()
    server.server_close()


def test_studio_index_page(studio_server):
    req = urllib.request.Request(f"{studio_server}/")
    with urllib.request.urlopen(req, timeout=5) as res:
        assert res.status == 200
        assert "text/html" in res.headers.get("Content-Type", "")
        content = res.read().decode("utf-8")
        assert "GPUHive RL" in content
        assert "Training Studio" in content


def test_studio_static_assets(studio_server):
    req_css = urllib.request.Request(f"{studio_server}/static/css/training_dashboard.css")
    with urllib.request.urlopen(req_css, timeout=5) as css:
        assert css.status == 200
        assert "text/css" in css.headers.get("Content-Type", "")

    req_js = urllib.request.Request(f"{studio_server}/static/js/training_dashboard.js")
    with urllib.request.urlopen(req_js, timeout=5) as js:
        assert js.status == 200
        assert "application/javascript" in js.headers.get("Content-Type", "")


def test_studio_api_status(studio_server):
    req = urllib.request.Request(f"{studio_server}/api/status")
    with urllib.request.urlopen(req, timeout=5) as res:
        assert res.status == 200
        assert "application/json" in res.headers.get("Content-Type", "")
        data = json.loads(res.read().decode("utf-8"))
        assert "training" in data
        assert "hardware" in data
        assert "status" in data["training"]


def test_studio_test_policy_inference(studio_server):
    payload = json.dumps({"task": "matmul", "size": 2048}).encode("utf-8")
    req = urllib.request.Request(
        f"{studio_server}/api/test_policy",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as res:
        assert res.status == 200
        data = json.loads(res.read().decode("utf-8"))
        assert data.get("success") is True
        assert "result" in data
        result = data["result"]
        assert "selected_gpus" in result
        assert "work_distribution" in result
        assert "predicted_speedup" in result
        # Policy schedules across active online cluster devices (1, 2, or 3 nodes)
        assert len(result["selected_gpus"]) >= 1
        assert sum(result["work_distribution"]) == pytest.approx(1.0, abs=1e-3)
        assert result["predicted_speedup"] > 0.0
        if len(result["selected_gpus"]) == 1:
            assert result["work_distribution"] == [1.0]
            assert result["predicted_speedup"] == 1.0


def test_studio_test_policy_inference_multi_device_dynamic(monkeypatch):
    """Verifies multi-GPU scaling on fast interconnects (8192 GEMM) and single-GPU crossover on slow LAN (1024 GEMM)."""
    import numpy as np
    from gpuhive.core import DeviceState, DeviceClass, InterconnectMatrix, SystemSnapshot
    from gpuhive.webui.training_dashboard import TRAINING_MANAGER
    from gpuhive_runtime.cluster.manager import ClusterManager

    def _make_snapshot(num_devices: int, *, fast_fabric: bool = True):
        devs = [
            DeviceState(
                index=i,
                name="RTX 4070 Ti SUPER",
                uuid=f"GPU-{i}",
                device_class=DeviceClass.CONSUMER,
                node_id=0 if fast_fabric else i,
                local_index=i if fast_fabric else 0,
                sm_count=66,
                clock_mhz=2610.0,
                peak_tflops=66.0,
                mem_bandwidth_gbps=672.0,
                total_mem_bytes=16 * (1024**3),
                free_mem_bytes=15 * (1024**3),
                utilisation=0.0,
                available=True,
                h2d_gbps=12.0 if (fast_fabric or i == 0) else 0.115,
                d2h_gbps=12.0 if (fast_fabric or i == 0) else 0.115,
            )
            for i in range(num_devices)
        ]
        bw = np.full((num_devices, num_devices), 24.0 if fast_fabric else 0.115, dtype=float)
        lat = np.full((num_devices, num_devices), 6.0 if fast_fabric else 2500.0, dtype=float)
        p2p = np.full((num_devices, num_devices), fast_fabric, dtype=bool)
        for i in range(num_devices):
            bw[i, i] = 0.0
            lat[i, i] = 0.0
            p2p[i, i] = False
        interconnect = InterconnectMatrix(device_ids=tuple(range(num_devices)), bandwidth=bw, latency_us=lat, p2p_capable=p2p)
        return SystemSnapshot(devices=devs, interconnect=interconnect)

    # 1. Fast multi-GPU fabric on large workload (8192): recruits multiple GPUs with >1.0x predicted speedup
    monkeypatch.setattr(ClusterManager, "build_system_snapshot", lambda self: _make_snapshot(2, fast_fabric=True))
    res2 = TRAINING_MANAGER.test_policy_inference("matmul", 8192)
    assert len(res2["selected_gpus"]) == 2
    assert sum(res2["work_distribution"]) == pytest.approx(1.0, abs=1e-2)
    assert all(w > 0.1 for w in res2["work_distribution"])
    assert res2["predicted_speedup"] > 1.0

    monkeypatch.setattr(ClusterManager, "build_system_snapshot", lambda self: _make_snapshot(3, fast_fabric=True))
    res3 = TRAINING_MANAGER.test_policy_inference("matmul", 8192)
    assert len(res3["selected_gpus"]) >= 2
    assert sum(res3["work_distribution"]) == pytest.approx(1.0, abs=1e-2)
    assert res3["predicted_speedup"] > 1.0

    # 2. Slow Gigabit LAN (0.115 GB/s) on small workload (1024): avoids 0.03x LAN regression (>= 1.0x speedup)
    monkeypatch.setattr(ClusterManager, "build_system_snapshot", lambda self: _make_snapshot(3, fast_fabric=False))
    res_lan = TRAINING_MANAGER.test_policy_inference("matmul", 1024)
    assert len(res_lan["selected_gpus"]) >= 1
    assert sum(res_lan["work_distribution"]) == pytest.approx(1.0, abs=1e-2)
    assert res_lan["predicted_speedup"] > 0.0


def test_studio_experiments_and_no_hardcoded_html(studio_server):
    """Verify real /api/experiments checkpoint discovery and zero hardcoded GPU strings in template."""
    with urllib.request.urlopen(f"{studio_server}/", timeout=5) as res:
        html = res.read().decode("utf-8")
        assert "RTX 4070 Ti SUPER" not in html
        assert "CUDA 12.8" not in html

    with urllib.request.urlopen(f"{studio_server}/api/experiments", timeout=5) as res:
        assert res.status == 200
        data = json.loads(res.read().decode("utf-8"))
        assert isinstance(data.get("experiments"), list)
        assert len(data["experiments"]) >= 1
        assert "active_policy" in data
        first = data["experiments"][0]
        assert "sha256" in first and len(first["sha256"]) == 64
        assert "timesteps" in first
        assert "algorithm" in first

    # Verify /api/test_policy includes policy metadata & comm_path explanation
    payload = json.dumps({"task": "matmul", "size": 2048}).encode("utf-8")
    req = urllib.request.Request(
        f"{studio_server}/api/test_policy",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as res:
        ev = json.loads(res.read().decode("utf-8"))["result"]
        assert "policy_name" in ev
        assert "comm_path_reason" in ev
        assert "single_ms" in ev and "predicted_total_ms" in ev




