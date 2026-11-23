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
    """Verifies that connecting 2 nodes splits across 2 GPUs, and 3 nodes across 3 GPUs."""
    import numpy as np
    from gpuhive.core import DeviceState, DeviceClass, InterconnectMatrix, SystemSnapshot
    from gpuhive.webui.training_dashboard import TRAINING_MANAGER
    from gpuhive_runtime.cluster.manager import ClusterManager

    def _make_snapshot(num_devices: int):
        devs = [
            DeviceState(
                index=i,
                name="RTX 4070 Ti SUPER",
                uuid=f"GPU-{i}",
                device_class=DeviceClass.CONSUMER,
                node_id=i,
                local_index=0,
                sm_count=60,
                clock_mhz=2610.0,
                total_mem_bytes=16 * (1024**3),
                free_mem_bytes=15 * (1024**3),
                utilisation=0.0,
                available=True,
                h2d_gbps=12.0 if i == 0 else 1.0,
                d2h_gbps=12.0 if i == 0 else 1.0,
            )
            for i in range(num_devices)
        ]
        bw = np.zeros((num_devices, num_devices), dtype=float)
        lat = np.full((num_devices, num_devices), 150.0, dtype=float)
        p2p = np.zeros((num_devices, num_devices), dtype=bool)
        for i in range(num_devices):
            bw[i, i] = 0.0
            lat[i, i] = 0.0
        interconnect = InterconnectMatrix(device_ids=tuple(range(num_devices)), bandwidth=bw, latency_us=lat, p2p_capable=p2p)
        return SystemSnapshot(devices=devs, interconnect=interconnect)

    # 1. Simulate 2 nodes online: splits work across both GPUs
    monkeypatch.setattr(ClusterManager, "build_system_snapshot", lambda self: _make_snapshot(2))
    res2 = TRAINING_MANAGER.test_policy_inference("matmul", 2048)
    assert len(res2["selected_gpus"]) == 2
    assert sum(res2["work_distribution"]) == pytest.approx(1.0, abs=1e-2)
    assert all(w > 0.1 for w in res2["work_distribution"])
    assert res2["predicted_speedup"] > 0.0

    # 2. Simulate 3 nodes online: splits work across all 3 GPUs (weighting faster local GPU0 >= remote)
    monkeypatch.setattr(ClusterManager, "build_system_snapshot", lambda self: _make_snapshot(3))
    res3 = TRAINING_MANAGER.test_policy_inference("matmul", 2048)
    assert len(res3["selected_gpus"]) == 3
    assert sum(res3["work_distribution"]) == pytest.approx(1.0, abs=1e-2)
    assert all(w > 0.0 for w in res3["work_distribution"])
    assert res3["predicted_speedup"] > 0.0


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




