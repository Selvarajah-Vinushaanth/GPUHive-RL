"""
Unit and integration tests for GPUHive RFC 9000 QUIC + TLS 1.3 distributed transport.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest

from gpuhive_runtime.cluster.manager import ClusterManager, ClusterNode
from gpuhive_runtime.cluster.dispatcher import DistributedDispatcher
from gpuhive_runtime.cluster.quic_transport import (
    RPCFrameCodec,
    ensure_quic_cert_files,
    is_quic_available,
    quic_request,
)
from gpuhive_runtime.cluster.worker import ThreadedWorkerServer, WorkerRequestHandler


pytestmark = pytest.mark.skipif(not is_quic_available(), reason="aioquic is required for QUIC transport tests")


def test_quic_cert_generation_and_frame_codec(tmp_path):
    cert_file, key_file = ensure_quic_cert_files(tmp_path / "tls")
    assert cert_file.endswith(".pem")
    assert key_file.endswith(".pem")

    payload = b"\x01\x02\x03\x04" * 4096
    meta = {"method": "POST", "path": "/api/execute", "headers": {"X-Test": "1"}}
    encoded = RPCFrameCodec.encode(meta, payload)
    buf = bytearray(encoded[:10])
    assert RPCFrameCodec.try_decode(buf) is None
    buf.extend(encoded[10:])
    dec_meta, dec_body = RPCFrameCodec.try_decode(buf)
    assert dec_meta == meta
    assert dec_body == payload


def test_three_node_quic_cluster_dispatch_and_multiplexing(monkeypatch):
    monkeypatch.setenv("GPUHIVE_TRANSPORT", "quic")

    srv1 = ThreadedWorkerServer(("127.0.0.1", 0), WorkerRequestHandler)
    srv2 = ThreadedWorkerServer(("127.0.0.1", 0), WorkerRequestHandler)
    p1 = srv1.server_address[1]
    p2 = srv2.server_address[1]
    t1 = threading.Thread(target=srv1.serve_forever, daemon=True)
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t1.start()
    t2.start()

    try:
        # 1. Verify direct multiplexed QUIC health + telemetry calls on the same connection
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(quic_request, "127.0.0.1", p1, "GET", "/api/health", timeout=5.0) for _ in range(6)]
            for f in futs:
                st, _h, body = f.result()
                assert st == 200
                assert b'"transport": "quic"' in body

        # 2. Verify 3-node ClusterManager telemetry probe over QUIC
        cm = ClusterManager.__new__(ClusterManager)
        cm.probe_ttl_s = 0.0
        cm._last_probe_ts = 0.0
        cm.nodes = [
            ClusterNode(node_id=0, name="gpuhive1", host="127.0.0.1", port=8765, is_local=True),
            ClusterNode(node_id=1, name="gpuhive2", host="127.0.0.1", port=p1, is_local=False),
            ClusterNode(node_id=2, name="gpuhive3", host="127.0.0.1", port=p2, is_local=False),
        ]
        cm.probe_cluster(force=True, timeout=5.0)
        assert all(n.online for n in cm.nodes)
        assert cm.nodes[1].transport == "quic"
        assert cm.nodes[2].transport == "quic"
        assert cm.nodes[1].url == f"quic://127.0.0.1:{p1}"

        # 3. Verify 3-node DistributedDispatcher GEMM execution over QUIC
        dispatcher = DistributedDispatcher(cm)
        A = np.random.randn(96, 64).astype(np.float32)
        B = np.random.randn(64, 48).astype(np.float32)
        decision = {
            "selected_gpus": [0, 1, 2],
            "work_distribution": {"GPU0": 0.34, "GPU1": 0.33, "GPU2": 0.33},
            "execution_mode": "data_parallel",
        }
        out, metrics = dispatcher.dispatch_workload("matmul", {"A": A, "B": B}, decision=decision)
        assert metrics["transport_protocol"] == "quic"
        assert set(metrics["participating_nodes"]) == {"gpuhive1", "gpuhive2", "gpuhive3"}
        np.testing.assert_allclose(out, A @ B, rtol=1e-3, atol=1e-3)
    finally:
        srv1.shutdown()
        srv1.server_close()
        srv2.shutdown()
        srv2.server_close()
