"""
Unit and integration tests for GPUHive Explainable AI (XAI) runtime integration.
Covers:
- gph.explain(workload, inputs)
- gph.submit(workload, inputs, explain=True)
- gph.what_if(workload, inputs, state_overrides)
- Dashboard REST endpoints: /api/xai/explain, /api/xai/what_if
"""

import json
import threading
import urllib.request
from http.server import HTTPServer
import pytest
import numpy as np
import gpuhive_runtime as gph
from gpuhive_runtime.webui import GPUHiveDashboardHandler
from gpuhive.xai import XAIReport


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


def test_runtime_explain_matmul():
    M, K, N = 64, 64, 64
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)

    report = gph.explain("matmul", {"A": A, "B": B})
    assert isinstance(report, XAIReport)
    assert report.task_kind == "matmul"
    assert len(report.top_positive_drivers) > 0
    assert len(report.group_importances) > 0
    assert report.cost_physics is not None
    assert report.cost_physics.total_ms > 0
    assert report.counterfactuals is not None
    assert len(report.counterfactuals) > 0
    assert len(report.executive_summary) > 0
    assert len(report.summary()) > 0

    # Test dict conversion
    d = report.to_dict()
    assert d["task_kind"] == "matmul"
    assert "cost_physics" in d
    assert "counterfactuals" in d


def test_runtime_submit_with_explain():
    M, K, N = 64, 64, 64
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)
    expected = A @ B

    out, metrics = gph.submit("matmul", {"A": A, "B": B}, explain=True)
    assert np.allclose(out, expected, atol=1e-3)
    assert metrics["wall_time_ms"] > 0
    assert "xai" in metrics
    xai_dict = metrics["xai"]
    assert xai_dict["task_kind"] == "matmul"
    assert "cost_physics" in xai_dict
    assert "counterfactuals" in xai_dict


def test_runtime_what_if():
    M, K, N = 64, 64, 64
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)

    overrides = {
        "gpu_utilization": {0: 0.95},
        "free_vram_ratio": {0: 0.10},
    }
    base_rep, pert_rep, delta = gph.what_if("matmul", {"A": A, "B": B}, state_overrides=overrides)
    assert isinstance(base_rep, XAIReport)
    assert isinstance(pert_rep, XAIReport)
    assert "base_selected_gpus" in delta
    assert "perturbed_selected_gpus" in delta
    assert "base_predicted_ms" in delta
    assert "perturbed_predicted_ms" in delta
    assert "latency_delta_ms" in delta


def test_runtime_explain_other_workloads():
    # conv2d
    x = np.random.randn(2, 16, 16, 3).astype(np.float32)
    f = np.random.randn(3, 3, 3, 4).astype(np.float32)
    report_conv = gph.explain("conv2d", {"input": x, "filter": f})
    assert report_conv.task_kind == "conv2d"

    # stencil
    grid = np.random.randn(32, 32).astype(np.float32)
    report_st = gph.explain("stencil", {"input": grid, "iterations": 1})
    assert report_st.task_kind == "stencil"

    # reduce
    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    report_red = gph.explain("reduce", {"input": arr, "op": "sum"})
    assert report_red.task_kind == "reduce"


def test_dashboard_api_xai_explain(dashboard_server):
    url = f"{dashboard_server}/api/xai/explain"
    payload = {
        "workload": "matmul",
        "size": 128,
        "steps": 10
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["success"] is True
        assert "report" in data
        rep = data["report"]
        assert rep["task_kind"] == "matmul"
        assert "top_positive_drivers" in rep
        assert "group_importances" in rep
        assert "cost_physics" in rep
        assert "counterfactuals" in rep
        assert "summary_text" in data


def test_dashboard_api_xai_what_if(dashboard_server):
    url = f"{dashboard_server}/api/xai/what_if"
    payload = {
        "workload": "matmul",
        "size": 128,
        "overrides": {
            "gpu_utilization": {0: 0.90},
            "p2p_active": False
        }
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["success"] is True
        assert "base_report" in data
        assert "perturbed_report" in data
        assert "delta" in data
        assert "summary_text" in data
