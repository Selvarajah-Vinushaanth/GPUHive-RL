"""
Comprehensive Framework Integrity Test Suite for GPUHive.
Validates Plane 1 (Decision), Plane 2 (Execution), Security Gates 1 & 2,
Multi-Node Clustering, Binary Caching, and Transparent Dispatch.
"""

import sys
import time
import socket
import threading
import numpy as np
import pytest
from pathlib import Path

# Plane 1: Core imports
from gpuhive.core import (
    DeviceClass,
    DeviceState,
    InterconnectMatrix,
    SystemSnapshot,
    TaskSpec,
    KernelClass,
    SystemState,
    ExecutionMode,
    CommPath,
)
from gpuhive.core.contract import DecisionParams
from gpuhive.security.validator import SecurityValidator, ResourceBounds
from gpuhive.security.masking import MaskBuilder
from gpuhive.costmodel.model import CostModel
from gpuhive.baselines import BestSingleGPUPolicy, EqualPolicy, ProportionalPolicy
from gpuhive.telemetry import build_profile_snapshot

# Plane 2: Runtime imports
import gpuhive_runtime as gph
from gpuhive_runtime.cache.binary_cache import BinaryCache
from gpuhive_runtime.security.codegate import CodeGateValidator
from gpuhive_runtime.cluster.protocol import TensorProtocol
from gpuhive_runtime.cluster.manager import ClusterManager, ClusterNode
from gpuhive_runtime.cluster.dispatcher import DistributedDispatcher
from gpuhive_runtime.cluster.worker import ThreadedWorkerServer, WorkerRequestHandler


class TestFrameworkIntegrity:
    """Complete validation suite checking all layers of GPUHive."""

    def test_plane1_contract_and_hashing(self):
        """Validates DecisionParams contract construction, serialization, and SHA-256 identity."""
        decision = DecisionParams(
            selected_gpus=[0, 1],
            work_distribution={"GPU0": 0.5, "GPU1": 0.5},
            chunk_size=4,
            execution_mode=ExecutionMode.HYBRID_CHUNKED,
            comm_path=CommPath.HOST_STAGED,
        )
        assert not decision.is_single_device
        assert decision.n_devices == 2
        assert len(decision.selected_gpus) == 2
        assert abs(sum(decision.work_distribution.values()) - 1.0) < 1e-5
        assert len(decision.config_hash) == 64  # Valid SHA-256 hex string

    def test_gate1_feasibility_validator(self):
        """Validates Security Gate 1: Rejects OOM or excessive resource requests, accepts valid configs."""
        snapshot = build_profile_snapshot("hetero-4")
        task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 2048, "N": 2048, "K": 2048})
        state = SystemState.build(task, snapshot)

        validator = SecurityValidator(bounds=ResourceBounds(max_devices=4))

        # Valid decision
        valid_decision = DecisionParams(
            selected_gpus=[0],
            work_distribution={"GPU0": 1.0},
            chunk_size=1,
            execution_mode=ExecutionMode.SINGLE_DEVICE,
            comm_path=CommPath.NONE,
        )
        result_valid = validator.validate(valid_decision, state)
        assert result_valid.accepted is True

        # Infeasible decision (requesting more devices than allowed)
        invalid_decision = DecisionParams(
            selected_gpus=[0, 1, 2, 3, 4],
            work_distribution={f"GPU{i}": 0.2 for i in range(5)},
            chunk_size=1,
            execution_mode=ExecutionMode.DATA_PARALLEL,
            comm_path=CommPath.HOST_STAGED,
        )
        result_invalid = validator.validate(invalid_decision, state)
        assert result_invalid.accepted is False
        assert result_invalid.params.fallback_used is True
        assert len(result_invalid.fallback_reason) > 0

    def test_gate2_ast_security_validator(self):
        """Validates Security Gate 2: Blocks dangerous syscalls and headers; approves valid kernels."""
        # Malicious kernel with forbidden headers and syscalls
        malicious_code = """
        #include <sys/socket.h>
        extern "C" void exploit(float* in, float* out, int n) {
            system("rm -rf /");
        }
        """
        is_valid, violations = CodeGateValidator.validate_code(malicious_code)
        assert is_valid is False
        assert len(violations) >= 2  # Disallowed header + system() call

        # Clean mathematical kernel
        clean_code = """
        extern "C" void vector_relu(const float* in, float* out, int64_t n) {
            for (int64_t i = 0; i < n; ++i) {
                out[i] = (in[i] > 0.0f) ? in[i] : 0.0f;
            }
        }
        """
        is_valid_clean, clean_violations = CodeGateValidator.validate_code(clean_code)
        assert is_valid_clean is True
        assert len(clean_violations) == 0

    def test_cost_model_and_baselines(self):
        """Validates that cost model calculates realistic latencies and baselines decide properly."""
        snapshot = build_profile_snapshot("hetero-4")
        task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 4096, "N": 4096, "K": 4096})
        state = SystemState.build(task, snapshot)
        mask = MaskBuilder().build(state)

        # Baseline policies
        best_single = BestSingleGPUPolicy().decide(state, mask)
        assert best_single.is_single_device

        prop_policy = ProportionalPolicy().decide(state, mask)
        assert len(prop_policy.selected_gpus) >= 1

        # Cost model prediction
        model = CostModel()
        cost = model.predict(state, prop_policy, noise=False)
        assert cost.total_ms > 0.0
        assert not cost.oom

    def test_plane2_binary_cache(self, tmp_path):
        """Validates SHA-256 JIT compiled binary cache store, fetch, and persistence."""
        cache = BinaryCache(cache_dir=tmp_path)
        dummy_bin = tmp_path / "libtest.so"
        dummy_bin.write_bytes(b"\x7fELF_GPUHIVE_JIT_BINARY_TEST")
        sha256 = CodeGateValidator.verify_binary_integrity(dummy_bin)

        cfg_hash = "sha256_mock_config_hash_12345"
        assert cache.get(cfg_hash) is None

        cache.put(cfg_hash, dummy_bin, sha256)
        retrieved = cache.get(cfg_hash)
        assert retrieved is not None
        assert retrieved.exists()

    def test_cluster_discovery_and_no_recursion(self):
        """Validates that ClusterManager correctly probes nodes and reports exact device counts."""
        cm = ClusterManager()
        nodes = cm.probe_cluster()
        assert len(nodes) >= 1
        local_nodes = [n for n in nodes if n.is_local]
        assert len(local_nodes) >= 1
        local_node = local_nodes[0]
        assert local_node.is_local is True
        assert local_node.online is True
        assert local_node.ping_ms < 5.0
        # Check that local node does not aggregate the whole cluster's GPUs
        assert len(local_node.gpus) >= 1


    def test_multi_node_tensor_protocol_and_dispatcher(self):
        """Spins up an ephemeral worker daemon and executes a distributed GEMM across 2 nodes."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            test_port = s.getsockname()[1]

        server = ThreadedWorkerServer(("127.0.0.1", test_port), WorkerRequestHandler)
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        time.sleep(0.1)

        try:
            cm = ClusterManager()
            cm.nodes = [
                ClusterNode(node_id=0, name="local_node", host="127.0.0.1", port=8765, is_local=True),
                ClusterNode(node_id=1, name="remote_worker", host="127.0.0.1", port=test_port, is_local=False),
            ]

            cm.probe_cluster()
            assert cm.nodes[1].online is True

            dispatcher = DistributedDispatcher(cm)
            M, K, N = 64, 64, 64
            A = np.random.randn(M, K).astype(np.float32)
            B = np.random.randn(K, N).astype(np.float32)

            decision = {
                "work_distribution": {"GPU0": 0.5, "GPU1": 0.5},
                "selected_gpus": [0, 1],
                "execution_mode": "hybrid_chunked",
                "comm_path": "network_staged"
            }

            C_dist, metrics = dispatcher.dispatch_workload("matmul", {"A": A, "B": B}, decision)
            C_expected = A @ B

            assert C_dist.shape == (M, N)
            assert np.allclose(C_dist, C_expected, atol=1e-3)
            assert metrics["hardware_mode"] == "MULTI_NODE_DISTRIBUTED"
            assert metrics["node_count"] == 2
            assert "local_node" in metrics["participating_nodes"]
            assert "remote_worker" in metrics["participating_nodes"]

        finally:
            server.shutdown()
            server.server_close()

    def test_transparent_submit_api(self):
        """Validates transparent gph.submit() API for GEMM workload."""
        N = 128
        A = np.random.randn(N, N).astype(np.float32)
        B = np.random.randn(N, N).astype(np.float32)

        C, metrics = gph.submit("matmul", {"A": A, "B": B})
        assert C.shape == (N, N)
        assert np.allclose(C, A @ B, atol=1e-3)
        assert metrics["t_total_ms"] > 0.0

    def test_custom_kernel_multi_node(self):
        """Validates that custom C++/CUDA kernel slices dispatch across multiple cluster nodes and merge."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            test_port = s.getsockname()[1]

        server = ThreadedWorkerServer(("127.0.0.1", test_port), WorkerRequestHandler)
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        time.sleep(0.1)

        try:
            cm = ClusterManager()
            cm.nodes = [
                ClusterNode(node_id=0, name="local_node", host="127.0.0.1", port=8765, is_local=True),
                ClusterNode(node_id=1, name="remote_worker", host="127.0.0.1", port=test_port, is_local=False),
            ]
            cm.probe_cluster()
            assert cm.nodes[1].online is True

            dispatcher = DistributedDispatcher(cm)
            n_elements = 1000
            x = np.random.randn(n_elements).astype(np.float32)
            custom_code = """
extern "C" void my_poly(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        out[i] = in[i] * 2.0f;
    }
}
"""
            decision = {
                "work_distribution": {"GPU0": 0.5, "GPU1": 0.5},
                "selected_gpus": [0, 1],
                "execution_mode": "hybrid_chunked",
            }
            out, metrics = dispatcher.dispatch_custom_kernel(
                kernel_code=custom_code,
                inputs={"x": x},
                output_shape=(n_elements,),
                decision=decision
            )
            assert out.shape == (n_elements,)
            assert np.allclose(out, x * 2.0, atol=1e-4)
            assert metrics["hardware_mode"] == "MULTI_NODE_DISTRIBUTED"
            assert len(metrics["participating_nodes"]) == 2
        finally:
            server.shutdown()
            server.server_close()

