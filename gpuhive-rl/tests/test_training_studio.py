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

