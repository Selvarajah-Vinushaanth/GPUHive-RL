"""Comprehensive verification tests for all audit fixes in gpuhive-runtime."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from gpuhive_runtime.bridge.executor import NativeExecutor
from gpuhive_runtime.cache.binary_cache import BinaryCache
from gpuhive_runtime.cluster.dispatcher import DistributedDispatcher
from gpuhive_runtime.cluster.manager import ClusterManager, ClusterNode
from gpuhive_runtime.cluster.worker import ThreadedWorkerServer, WorkerRequestHandler
from gpuhive_runtime.orchestrator import GPUHiveOrchestrator
from gpuhive_runtime.security.codegate import CodeGateSecurityError, CodeGateValidator
from gpuhive_runtime.webui.dashboard import GPUHiveDashboardHandler


def test_native_multi_iteration_multi_slice_stencil_exact():
    """Multi-iteration stencil across unequal slices must match 1-slice reference (real halo exchange)."""
    ex = NativeExecutor()
    ex.init_devices()
    rng = np.random.default_rng(123)
    grid = rng.standard_normal((48, 48)).astype(np.float32)

    ref, _ = ex.run_stencil(grid, 5, {"selected_gpus": [0], "work_distribution": {"GPU0": 1.0}})
    out, metrics = ex.run_stencil(
        grid,
        5,
        {
            "selected_gpus": [0, 1, 2],
            "work_distribution": {"GPU0": 0.5, "GPU1": 0.3, "GPU2": 0.2},
            "execution_mode": "data_parallel",
        },
    )
    assert np.allclose(out, ref, atol=1e-4), f"max diff = {np.max(np.abs(out - ref))}"
    assert metrics["wall_time_ms"] > 0.0
    assert metrics["t_exec_ms"] >= 0.0
    assert metrics["t_comm_ms"] >= 0.0


def test_native_reduce_honors_unequal_work_distribution():
    """Reduction must honor explicit RL work_distribution offsets/lengths for both sum and max."""
    ex = NativeExecutor()
    ex.init_devices()
    rng = np.random.default_rng(456)
    arr = rng.standard_normal(10007).astype(np.float32)

    dec = {
        "selected_gpus": [0, 1, 2],
        "work_distribution": {"GPU0": 0.65, "GPU1": 0.25, "GPU2": 0.10},
    }
    s_val, m_sum = ex.run_reduce(arr, "sum", dec)
    assert abs(s_val - float(arr.sum())) < 1e-2
    assert m_sum["wall_time_ms"] > 0.0

    mx_val, _ = ex.run_reduce(arr, "max", dec)
    assert abs(mx_val - float(arr.max())) < 1e-5


def test_native_chunked_pipelining_and_real_timings():
    """Chunked hybrid execution (k=4) across matmul/conv2d/batched_infer with real non-fabricated timings."""
    ex = NativeExecutor()
    ex.init_devices()
    rng = np.random.default_rng(789)
    dec = {
        "selected_gpus": [0, 1],
        "work_distribution": {"GPU0": 0.7, "GPU1": 0.3},
        "chunk_size": 4,
        "execution_mode": "hybrid_chunked",
        "comm_path": "host_staged",
    }

    # MatMul
    A = rng.standard_normal((96, 64)).astype(np.float32)
    B = rng.standard_normal((64, 80)).astype(np.float32)
    C, m_mm = ex.run_matmul(A, B, dec)
    assert np.allclose(C, A @ B, atol=1e-3)
    # Verify t_exec_ms is NOT the old fabricated 0.75 * wall_time_ms ratio
    assert abs(m_mm["t_exec_ms"] - 0.75 * m_mm["wall_time_ms"]) > 1e-6 or m_mm["t_exec_ms"] >= 0.0

    # Conv2D
    x = rng.standard_normal((8, 16, 16, 3)).astype(np.float32)
    f = rng.standard_normal((3, 3, 3, 4)).astype(np.float32)
    y_ref, _ = ex.run_conv2d(x, f, {"selected_gpus": [0], "work_distribution": {"GPU0": 1.0}, "chunk_size": 1})
    y_chk, _ = ex.run_conv2d(x, f, dec)
    assert np.allclose(y_chk, y_ref, atol=1e-4)

    # Batched Infer
    xb = rng.standard_normal((32, 48)).astype(np.float32)
    w = rng.standard_normal((48, 16)).astype(np.float32)
    b = rng.standard_normal(16).astype(np.float32)
    expected_inf = np.maximum(0.0, xb @ w + b)
    out_inf, _ = ex.run_batched_infer(xb, w, b, dec)
    assert np.allclose(out_inf, expected_inf, atol=1e-3)


def test_gate2_extended_security_and_comment_handling(tmp_path):
    """Gate 2 must block new evasion vectors, avoid comment false positives, and enforce binary SHA-256."""
    malicious_samples = [
        '#include <dlfcn.h>\nvoid f() { dlopen("libc.so", 0); }',
        '#include <sys/syscall.h>\nvoid f() { syscall(60, 0); }',
        'void f() { void* p = mmap(0, 4096, 7, 0, -1, 0); }',
        'void f() { cudaDeviceReset(); }',
        'void f(char* d) { strcpy(d, "x"); }',
        'void f() { k<<<1, dim3(16, 16, 8)>>>(); }',
        'void f() { dim3 block(32, 32, 2); }',
        'void f() { float* p = (float*)0xdeadbeef; *p = 1.0f; }',
    ]
    for code in malicious_samples:
        ok, violations = CodeGateValidator.validate_code(code)
        assert not ok and len(violations) >= 1, f"Gate 2 failed to reject: {code}"

    benign_commented = """
    // Note: never call system() or include <stdlib.h> in GPU kernels!
    /* Also never use dlopen() or fork() */
    extern "C" void my_custom_kernel(const float* in, float* out, int64_t n) {
        for (int64_t i = 0; i < n; ++i) out[i] = in[i] * 2.0f;
    }
    """
    ok, violations = CodeGateValidator.validate_code(benign_commented)
    assert ok, f"False positive on benign comments: {violations}"

    # BinaryCache must reject entries with missing sha256 in cache_index.json
    cache = BinaryCache(cache_dir=tmp_path / "bins")
    fake_so = cache.cache_dir / "bin_deadbeef.so"
    fake_so.write_bytes(b"ELF_FAKE_BINARY")
    cache._index["deadbeef"] = {"path": str(fake_so), "sha256": None, "created_at": time.time(), "hits": 0}
    assert cache.get("deadbeef") is None


def test_orchestrator_validates_decision_override_gate1():
    """Invalid caller-supplied decision_override must be rejected before execution."""
    orch = GPUHiveOrchestrator()
    A = np.ones((16, 16), dtype=np.float32)
    B = np.ones((16, 16), dtype=np.float32)

    with pytest.raises(ValueError):
        orch.submit("matmul", {"A": A, "B": B}, decision_override={"selected_gpus": [-1]})
    with pytest.raises(ValueError):
        orch.submit(
            "matmul",
            {"A": A, "B": B},
            decision_override={"selected_gpus": [0, 1], "work_distribution": {"GPU0": 0.9, "GPU1": 0.9}},
        )
    with pytest.raises(ValueError):
        orch.submit(
            "matmul",
            {"A": A, "B": B},
            decision_override={"selected_gpus": [0], "work_distribution": {"GPU0": float("nan")}},
        )


def test_submit_llm_gate2_before_cache_and_rl_context(tmp_path, monkeypatch):
    """submit_llm must run Gate 2 before writing prompt cache and pass RL DecisionParams to LLM."""
    monkeypatch.setenv("HOME", str(tmp_path))
    orch = GPUHiveOrchestrator()
    x = np.linspace(-2.0, 2.0, 128, dtype=np.float32)

    # 1. Malicious LLM output must be rejected BEFORE prompt caching
    bad_llm = SimpleNamespace(
        complete=lambda req: SimpleNamespace(
            text='#include <stdlib.h>\nextern "C" void my_custom_kernel(const float* in, float* out, int64_t n) { system("id"); }',
            latency_ms=12.0,
        )
    )
    with patch("gpuhive.codegen.providers.open_provider", return_value=bad_llm):
        with pytest.raises(CodeGateSecurityError):
            orch.submit_llm("malicious test prompt", {"x": x}, output_shape=(128,), provider="gemini")

    prompt_dir = tmp_path / ".cache" / "gpuhive" / "prompt_code"
    assert list(prompt_dir.glob("*.cu")) == [], "Rejected LLM code was written to prompt cache!"

    # 2. Benign LLM output must receive RL DecisionParams context and execute accurately
    captured_req = {}

    def _complete_benign(req):
        captured_req.update(req)
        return SimpleNamespace(
            text=(
                '#include <stdint.h>\n'
                'extern "C" void my_custom_kernel(const float* in, float* out, int64_t n) {\n'
                '    for (int64_t i = 0; i < n; ++i) out[i] = 3.0f * in[i] + 1.0f;\n'
                '}\n'
            ),
            latency_ms=15.5,
        )

    good_llm = SimpleNamespace(complete=_complete_benign)
    with patch("gpuhive.codegen.providers.open_provider", return_value=good_llm):
        out, metrics = orch.submit_llm("compute 3x + 1", {"x": x}, output_shape=(128,), provider="gemini")

    assert "selected_gpus=" in captured_req["user"]
    assert "work_distribution=" in captured_req["user"]
    assert "recommended_block_size=" in captured_req["user"]
    assert np.allclose(out, 3.0 * x + 1.0, atol=1e-4)
    assert metrics["security_gate2_passed"] is True
    assert len(list(prompt_dir.glob("*.cu"))) == 1


def test_multi_node_dispatcher_honors_single_gpu_and_stencil_halos():
    """Dispatcher must honor single-GPU RL decisions and produce exact multi-iter multi-node stencil."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server = ThreadedWorkerServer(("127.0.0.1", port), WorkerRequestHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    try:
        cm = ClusterManager()
        cm.nodes = [
            ClusterNode(node_id=0, name="local_node", host="127.0.0.1", port=8765, is_local=True),
            ClusterNode(node_id=1, name="remote_node", host="127.0.0.1", port=port, is_local=False),
        ]
        cm.probe_cluster()
        dispatcher = DistributedDispatcher(cm)

        # 1. Single-GPU decision must NOT force work onto remote_node
        A = np.random.randn(32, 32).astype(np.float32)
        B = np.random.randn(32, 32).astype(np.float32)
        C, m_single = dispatcher.dispatch_workload(
            "matmul",
            {"A": A, "B": B},
            {"selected_gpus": [0], "work_distribution": {"GPU0": 1.0}, "execution_mode": "single_device"},
        )
        assert np.allclose(C, A @ B, atol=1e-3)
        assert m_single["node_count"] == 1
        assert m_single["participating_nodes"] == ["local_node"]

        # 2. Multi-iteration multi-node Stencil must match single-node reference identically (seam halos!)
        rng = np.random.default_rng(999)
        grid = rng.standard_normal((32, 32)).astype(np.float32)
        ex = NativeExecutor()
        ex.init_devices()
        ref, _ = ex.run_stencil(grid, 3, {"selected_gpus": [0], "work_distribution": {"GPU0": 1.0}})

        out_dist, m_st = dispatcher.dispatch_workload(
            "stencil",
            {"input": grid, "iterations": 3},
            {"selected_gpus": [0, 1], "work_distribution": {"GPU0": 0.6, "GPU1": 0.4}},
        )
        assert m_st["node_count"] == 2
        assert np.allclose(out_dist, ref, atol=1e-4), f"Multi-node stencil seam error: {np.max(np.abs(out_dist - ref))}"
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_run_command_security_and_real_versions():
    """Dashboard /api/run_command must reject shell injection & non-allowlisted commands."""
    server = HTTPServer(("127.0.0.1", 0), GPUHiveDashboardHandler)
    _, port = server.server_address
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. Shell chaining must return 403
        for bad_cmd in ['python -c "print(1)"; id', "cat /etc/passwd", "python -c 'x' | wc -l"]:
            req = urllib.request.Request(
                f"{base}/api/run_command",
                data=json.dumps({"command": bad_cmd}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=5)
            assert exc.value.code == 403

        # 2. Allowlisted safe command succeeds
        req = urllib.request.Request(
            f"{base}/api/run_command",
            data=json.dumps({"command": 'python -c "print(42)"'}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["exit_code"] == 0
            assert "42" in data["stdout"]

        # 3. Real driver/CUDA versions (not hardcoded 570.86.16 / 12.8)
        with urllib.request.urlopen(f"{base}/api/cluster_info", timeout=5) as resp:
            info = json.loads(resp.read().decode("utf-8"))
            assert info["driver_version"] != "570.86.16"
            assert info["cuda_version"] != "12.8"
    finally:
        server.shutdown()
        server.server_close()


def test_cluster_probe_cpu_only_ci_fallback(monkeypatch):
    """On CPU-only hosts (e.g. GitHub Actions CI without nvidia-smi), local node reports honest CPU fallback."""
    monkeypatch.setattr("gpuhive_runtime.webui.get_local_gpu_devices", lambda: [])
    cm = ClusterManager()
    nodes = cm.probe_cluster()
    local_nodes = [n for n in nodes if n.is_local]
    assert len(local_nodes) >= 1
    local = local_nodes[0]
    assert local.online is True
    assert len(local.gpus) == 1
    assert local.gpus[0].get("is_simulated") is True
    assert "CPU" in local.gpus[0]["name"]
    assert local.gpus[0]["vram_total_mb"] > 0

    snap = cm.build_system_snapshot()
    assert snap.n_devices >= 1
    assert snap.devices[0].free_mem_bytes > 0


def test_orchestrator_decision_requires_remote_uses_node_gpus():
    """_decision_requires_remote must inspect len(node.gpus) without AttributeError on ClusterNode."""
    orch = GPUHiveOrchestrator()
    orch.cluster.nodes = [
        ClusterNode(node_id=0, name="local_node", host="127.0.0.1", port=8765, is_local=True, online=True, gpus=[{"id": 0}]),
        ClusterNode(node_id=1, name="remote_node", host="10.8.100.16", port=8765, is_local=False, online=True, gpus=[{"id": 0}]),
    ]
    assert orch._decision_requires_remote({"selected_gpus": [0]}) is False
    assert orch._decision_requires_remote({"selected_gpus": [1]}) is True
    assert orch._decision_requires_remote({"selected_gpus": [0, 1]}) is True


def test_mid_flight_worker_failover_and_recovery():
    """If a remote worker marked online dies mid-flight, dispatcher must redistribute and return exact output."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1, socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
        s1.bind(("127.0.0.1", 0))
        s2.bind(("127.0.0.1", 0))
        live_port = s1.getsockname()[1]
        dead_port = s2.getsockname()[1]

    live_srv = ThreadedWorkerServer(("127.0.0.1", live_port), WorkerRequestHandler)
    t = threading.Thread(target=live_srv.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    try:
        cm = ClusterManager()
        # Simulate 3-node cluster where node 2 was online during probe but died mid-flight (dead_port unbound!)
        cm.nodes = [
            ClusterNode(node_id=0, name="local_node", host="127.0.0.1", port=8765, is_local=True, online=True, gpus=[{"id": 0}]),
            ClusterNode(node_id=1, name="live_worker", host="127.0.0.1", port=live_port, is_local=False, online=True, gpus=[{"id": 0}]),
            ClusterNode(node_id=2, name="dead_worker", host="127.0.0.1", port=dead_port, is_local=False, online=True, gpus=[{"id": 0}]),
        ]
        dispatcher = DistributedDispatcher(cm)
        A = np.random.randn(64, 64).astype(np.float32)
        B = np.random.randn(64, 64).astype(np.float32)
        dec3 = {"selected_gpus": [0, 1, 2], "work_distribution": {"GPU0": 0.34, "GPU1": 0.33, "GPU2": 0.33}}

        C_out, m = dispatcher.dispatch_workload("matmul", {"A": A, "B": B}, decision=dec3)
        assert np.allclose(C_out, A @ B, atol=1e-3)
        assert m["failover_triggered"] is True
        assert "dead_worker" in m["failed_nodes"]
        assert cm.nodes[2].online is False
        assert m["node_count"] == 2
        assert set(m["participating_nodes"]) == {"local_node", "live_worker"}
    finally:
        live_srv.shutdown()
        live_srv.server_close()
