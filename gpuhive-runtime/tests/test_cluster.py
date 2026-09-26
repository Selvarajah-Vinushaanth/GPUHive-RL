"""
Unit tests for GPUHive Distributed Multi-Node Multi-GPU Cluster Architecture.
"""

import time
import socket
import threading
import numpy as np
import pytest

from gpuhive_runtime.cluster.protocol import TensorProtocol
from gpuhive_runtime.cluster.worker import ThreadedWorkerServer, WorkerRequestHandler
from gpuhive_runtime.cluster.manager import ClusterManager, ClusterNode
from gpuhive_runtime.cluster.dispatcher import DistributedDispatcher


def test_tensor_protocol_serialization():
    A = np.random.randn(64, 64).astype(np.float32)
    B = np.random.randn(64, 128).astype(np.float32)
    meta = {"workload": "matmul", "split_extent": 64, "valid": True}

    payload = TensorProtocol.serialize_tensors({"A": A, "B": B}, meta)
    assert isinstance(payload, bytes)
    assert len(payload) > 0

    recovered_tensors, recovered_meta = TensorProtocol.deserialize_tensors(payload)
    assert recovered_meta == meta
    assert "A" in recovered_tensors and "B" in recovered_tensors
    assert np.allclose(recovered_tensors["A"], A)
    assert np.allclose(recovered_tensors["B"], B)


def test_cluster_manager_discovery():
    cm = ClusterManager()
    assert len(cm.nodes) >= 1
    local_nodes = [n for n in cm.nodes if n.is_local]
    assert len(local_nodes) >= 1
    assert local_nodes[0].is_local is True

    nodes = cm.probe_cluster()
    assert len(nodes) >= 1
    online_local = [n for n in nodes if n.is_local and n.online]
    assert len(online_local) >= 1

    snap = cm.build_system_snapshot()
    assert snap.n_devices >= 1
    assert snap.devices[0].available is True



def test_multi_node_dispatcher_execution():
    """Spins up an ephemeral worker daemon on a dynamic port and executes a distributed GEMM across 2 nodes."""
    # Find a free port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        test_port = s.getsockname()[1]

    server = ThreadedWorkerServer(("127.0.0.1", test_port), WorkerRequestHandler)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    time.sleep(0.1)

    try:
        # Create a cluster manager with 2 nodes: Node 0 (Local) and Node 1 (Remote worker on test_port)
        cm = ClusterManager()
        cm.nodes = [
            ClusterNode(node_id=0, name="local_node", host="127.0.0.1", port=8765, is_local=True),
            ClusterNode(node_id=1, name="remote_node", host="127.0.0.1", port=test_port, is_local=False),
        ]

        # Probe to verify remote node is online
        cm.probe_cluster()
        assert cm.nodes[1].online is True
        assert cm.nodes[1].ping_ms < 100.0

        # Dispatch a GEMM workload across the 2 nodes
        dispatcher = DistributedDispatcher(cm)
        M, K, N = 128, 128, 128
        A = np.random.randn(M, K).astype(np.float32)
        B = np.random.randn(K, N).astype(np.float32)

        decision = {
            "work_distribution": {"GPU0": 0.5, "GPU1": 0.5},
            "selected_gpus": [0, 1],
            "execution_mode": "hybrid_chunked",
            "comm_path": "network_staged"
        }

        C_dist, metrics = dispatcher.dispatch_workload("matmul", {"A": A, "B": B}, decision)

        # Numerical correctness verification
        C_expected = A @ B
        assert C_dist.shape == (M, N)
        assert np.allclose(C_dist, C_expected, atol=1e-3)

        # Telemetry verification
        assert metrics["hardware_mode"] == "MULTI_NODE_DISTRIBUTED"
        assert metrics["node_count"] == 2
        assert "local_node" in metrics["participating_nodes"]
        assert "remote_node" in metrics["participating_nodes"]
        assert "local_node" in metrics["node_latencies_ms"]
        assert "remote_node" in metrics["node_latencies_ms"]

        # 2. Conv2d Distributed Execution
        batch, in_h, in_w, in_c = 4, 16, 16, 3
        k_h, k_w, out_c = 3, 3, 4
        x = np.random.randn(batch, in_h, in_w, in_c).astype(np.float32)
        f = np.random.randn(k_h, k_w, in_c, out_c).astype(np.float32)
        out_conv, m_conv = dispatcher.dispatch_workload("conv2d", {"input": x, "filter": f}, decision)
        assert out_conv.shape == (batch, in_h - k_h + 1, in_w - k_w + 1, out_c)
        assert m_conv["node_count"] == 2

        # 3. Stencil Distributed Execution
        grid = np.random.randn(32, 32).astype(np.float32)
        out_st, m_st = dispatcher.dispatch_workload("stencil", {"input": grid, "iterations": 1}, decision)
        assert out_st.shape == (32, 32)
        assert m_st["node_count"] == 2

        # 4. Reduce Distributed Execution (SUM and MAX)
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0], dtype=np.float32)
        out_sum, m_sum = dispatcher.dispatch_workload("reduce", {"input": arr, "op": "sum"}, decision)
        assert abs(out_sum - 25.0) < 1e-4
        assert m_sum["node_count"] == 2

        out_max, m_max = dispatcher.dispatch_workload("reduce", {"input": arr, "op": "max"}, decision)
        assert abs(out_max - 10.0) < 1e-4
        assert m_max["node_count"] == 2

        # 5. Batched Infer Distributed Execution
        x_inf = np.random.randn(16, 32).astype(np.float32)
        w_inf = np.random.randn(32, 8).astype(np.float32)
        b_inf = np.zeros(8, dtype=np.float32)
        out_inf, m_inf = dispatcher.dispatch_workload("batched_infer", {"input": x_inf, "weights": w_inf, "bias": b_inf}, decision)
        assert out_inf.shape == (16, 8)
        assert np.all(out_inf >= 0.0)
        assert m_inf["node_count"] == 2

    finally:
        server.shutdown()
        server.server_close()

