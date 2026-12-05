#!/usr/bin/env python3
"""
GPUHive-RL Head-to-Head Transport Benchmark:
RFC 9000 QUIC (UDP + TLS 1.3 via aioquic) vs. Kernel TCP (HTTP/1.1 + TCP_NODELAY).

Spawns isolated OS worker processes (eliminating single-process Python GIL contention,
matching real multi-node deployment) to measure:
1. Pure RPC Transport Throughput & CPU-Cost Microbenchmark (4 KB -> 16 MB tensor slices)
   comparing Kernel TCP vs. Multiplexed QUIC + TLS 1.3.
2. Live 3-Node End-to-End DistributedDispatcher Workload Sweep across all 6 GPUHive workloads
   (`heavy_compute`, `conv2d`, `matmul`, `stencil`, `reduce`, `batched_infer`) across all 6
   scheduling strategies (`GPUHive RL`, `Best Single`, `Equal Split`, `Proportional`, `Regression`, `Dynamic`).
3. Supports `--live-cluster` to execute against the physical `cluster.yaml` 3-GPU fleet.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gpuhive-rl" / "src"))
sys.path.insert(0, str(REPO_ROOT / "gpuhive-runtime" / "src"))

from gpuhive_runtime.api.submit import get_default_orchestrator
from gpuhive_runtime.cluster.dispatcher import DistributedDispatcher
from gpuhive_runtime.cluster.manager import ClusterManager, ClusterNode
from gpuhive_runtime.cluster.quic_transport import quic_request
from gpuhive_runtime.webui.dashboard import _build_benchmark_workload, _evaluate_all_strategies


def _run_child_echo_server(port_file: str) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn
    import threading
    from gpuhive_runtime.cluster.quic_transport import QuicWorkerServer

    class _EchoTCPHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n) if n > 0 else b""
            head = (
                f"HTTP/1.1 200 OK\r\n"
                f"Content-Type: application/octet-stream\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            self.wfile.write(head + body)
            self.wfile.flush()

    class _FastTCPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    tcp_srv = _FastTCPServer(("127.0.0.1", 0), _EchoTCPHandler)
    tcp_port = tcp_srv.server_address[1]
    threading.Thread(target=tcp_srv.serve_forever, daemon=True).start()

    quic_srv = QuicWorkerServer("127.0.0.1", 0, lambda m, p, h, b: (200, {"Content-Type": "application/octet-stream"}, b))
    quic_port = quic_srv.start()

    Path(port_file).write_text(json.dumps({"tcp_port": tcp_port, "quic_port": quic_port}), encoding="utf-8")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


def _run_child_worker_daemon(port_file: str) -> None:
    from gpuhive_runtime.cluster.worker import ThreadedWorkerServer, WorkerRequestHandler

    srv = ThreadedWorkerServer(("127.0.0.1", 0), WorkerRequestHandler)
    port = srv.server_address[1]
    Path(port_file).write_text(json.dumps({"port": port}), encoding="utf-8")
    srv.serve_forever()


def _spawn_helper(mode: str, tmp_dir: Path, tag: str) -> tuple[subprocess.Popen, Dict[str, Any]]:
    port_file = tmp_dir / f"{tag}_{os.getpid()}.json"
    if port_file.exists():
        port_file.unlink()
    env = os.environ.copy()
    sep = os.pathsep
    env["PYTHONPATH"] = f"{REPO_ROOT / 'gpuhive-rl' / 'src'}{sep}{REPO_ROOT / 'gpuhive-runtime' / 'src'}"
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), f"--internal-{mode}", str(port_file)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if port_file.is_file() and port_file.stat().st_size > 0:
            try:
                info = json.loads(port_file.read_text(encoding="utf-8"))
                port_file.unlink(missing_ok=True)
                return proc, info
            except Exception:
                pass
        time.sleep(0.05)
    proc.kill()
    raise RuntimeError(f"Timed out waiting for child {mode} process")


def benchmark_raw_transport(tmp_dir: Path, repeats: int = 3) -> List[Dict[str, Any]]:
    proc, info = _spawn_helper("echo", tmp_dir, "echo")
    tcp_port = int(info["tcp_port"])
    quic_port = int(info["quic_port"])

    # Warm up QUIC TLS 1.3 handshake + session pool
    t_hs0 = time.perf_counter()
    quic_request("127.0.0.1", quic_port, "POST", "/echo", body=b"warmup", timeout=10.0)
    cold_hs_ms = (time.perf_counter() - t_hs0) * 1000.0
    print(f"  [QUIC Cold TLS 1.3 Handshake + 1st Stream]: {cold_hs_ms:.2f} ms")

    scales = [
        ("4 KB (Control RPC)", 4 * 1024),
        ("64 KB (Tiny Tensor)", 64 * 1024),
        ("256 KB (Small Tensor)", 256 * 1024),
        ("1 MB (512x512 FP32)", 1 * 1024 * 1024),
        ("4 MB (1024x1024 FP32)", 4 * 1024 * 1024),
        ("16 MB (2048x2048 FP32)", 16 * 1024 * 1024),
    ]

    rows: List[Dict[str, Any]] = []
    try:
        for label, nbytes in scales:
            payload = os.urandom(nbytes)
            roundtrip_mb = (2.0 * nbytes) / (1024.0 * 1024.0)

            tcp_times: List[float] = []
            tcp_cpu: List[float] = []
            for _ in range(repeats):
                c0 = time.process_time()
                t0 = time.perf_counter()
                conn = http.client.HTTPConnection("127.0.0.1", tcp_port, timeout=60.0)
                conn.connect()
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.putrequest("POST", "/echo")
                conn.putheader("Content-Length", str(len(payload)))
                conn.endheaders()
                conn.send(payload)
                resp = conn.getresponse()
                out = resp.read()
                conn.close()
                assert len(out) == nbytes
                tcp_times.append((time.perf_counter() - t0) * 1000.0)
                tcp_cpu.append((time.process_time() - c0) * 1000.0)

            quic_times: List[float] = []
            quic_cpu: List[float] = []
            for _ in range(repeats):
                c0 = time.process_time()
                t0 = time.perf_counter()
                st, _h, out = quic_request("127.0.0.1", quic_port, "POST", "/echo", body=payload, timeout=120.0)
                assert st == 200 and len(out) == nbytes
                quic_times.append((time.perf_counter() - t0) * 1000.0)
                quic_cpu.append((time.process_time() - c0) * 1000.0)

            tcp_med = statistics.median(tcp_times)
            quic_med = statistics.median(quic_times)
            tcp_bw = roundtrip_mb / (tcp_med / 1000.0)
            quic_bw = roundtrip_mb / (quic_med / 1000.0)
            delta_pct = ((quic_med - tcp_med) / max(tcp_med, 1e-6)) * 100.0

            row = {
                "scale": label,
                "payload_mb": round(nbytes / (1024 * 1024), 4),
                "roundtrip_mb": round(roundtrip_mb, 4),
                "tcp_median_ms": round(tcp_med, 3),
                "quic_median_ms": round(quic_med, 3),
                "tcp_throughput_mbps": round(tcp_bw, 2),
                "quic_throughput_mbps": round(quic_bw, 2),
                "tcp_client_cpu_ms": round(statistics.median(tcp_cpu), 3),
                "quic_client_cpu_ms": round(statistics.median(quic_cpu), 3),
                "quic_vs_tcp_delta_pct": round(delta_pct, 2),
                "cold_quic_handshake_ms": round(cold_hs_ms, 3),
            }
            rows.append(row)
            print(
                f"  [{label:23s}] TCP={tcp_med:8.2f} ms ({tcp_bw:7.1f} MB/s, CPU={row['tcp_client_cpu_ms']:5.1f}ms) | "
                f"QUIC={quic_med:8.2f} ms ({quic_bw:6.1f} MB/s, CPU={row['quic_client_cpu_ms']:6.1f}ms) | Δ={delta_pct:+.1f}%"
            )
    finally:
        proc.kill()
        proc.wait(timeout=3.0)

    return rows


def benchmark_3node_workloads(tmp_dir: Path, sizes: List[int], live_cluster: bool = False) -> Dict[str, Any]:
    workloads = ["heavy_compute", "conv2d", "matmul", "stencil", "reduce", "batched_infer"]
    procs: List[subprocess.Popen] = []

    if live_cluster:
        cm = ClusterManager()
        cm.probe_cluster(force=True)
    else:
        p_w1, info1 = _spawn_helper("worker", tmp_dir, "w1")
        p_w2, info2 = _spawn_helper("worker", tmp_dir, "w2")
        procs.extend([p_w1, p_w2])

        cm = ClusterManager.__new__(ClusterManager)
        cm.probe_ttl_s = 2.0
        cm._last_probe_ts = 0.0
        cm.nodes = [
            ClusterNode(node_id=0, name="gpuhive1", host="127.0.0.1", port=8765, is_local=True),
            ClusterNode(node_id=1, name="gpuhive2", host="127.0.0.1", port=int(info1["port"]), is_local=False),
            ClusterNode(node_id=2, name="gpuhive3", host="127.0.0.1", port=int(info2["port"]), is_local=False),
        ]

    orch = get_default_orchestrator()
    orch.cluster = cm
    orch.dispatcher = DistributedDispatcher(cm, orchestrator=orch)

    results: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"tcp": {}, "quic": {}}
    try:
        for proto in ("tcp", "quic"):
            os.environ["GPUHIVE_TRANSPORT"] = proto
            cm.invalidate_cache()
            cm.probe_cluster(force=True, timeout=5.0)
            print(f"\n=== Running 3-Node All-Strategy Sweep over {proto.upper()} ===")
            for wl in workloads:
                wl_rows: List[Dict[str, Any]] = []
                for sz in sizes:
                    inputs, label = _build_benchmark_workload(wl, sz)
                    eval_res = _evaluate_all_strategies(orch, wl, dict(inputs))
                    cards = {c["id"]: c for c in eval_res.get("cards", [])}
                    rl_ms = float(cards.get("gpuhive_rl", {}).get("ms") or eval_res.get("gpuhive_ms") or 0.0)
                    bs_ms = float(cards.get("single_gpu", {}).get("ms") or eval_res.get("single_gpu_ms") or 0.0)
                    eq_ms = float(cards.get("equal_split", {}).get("ms") or eval_res.get("equal_split_ms") or 0.0)
                    pr_ms = float(cards.get("proportional", {}).get("ms") or eq_ms)
                    rg_ms = float(cards.get("regression", {}).get("ms") or bs_ms)
                    dy_ms = float(cards.get("dynamic", {}).get("ms") or eq_ms)
                    eq_comm = float(cards.get("equal_split", {}).get("comm_ms") or 0.0)
                    rl_gpus = str(cards.get("gpuhive_rl", {}).get("selected_gpus", [0]))
                    winner = str(eval_res.get("winner_id", "gpuhive_rl"))
                    wl_rows.append({
                        "scale": sz,
                        "problem": label,
                        "rl_gpus": rl_gpus,
                        "gpuhive_rl_ms": round(rl_ms, 3),
                        "best_single_ms": round(bs_ms, 3),
                        "equal_split_ms": round(eq_ms, 3),
                        "equal_comm_ms": round(eq_comm, 3),
                        "proportional_ms": round(pr_ms, 3),
                        "regression_ms": round(rg_ms, 3),
                        "dynamic_ms": round(dy_ms, 3),
                        "winner": winner,
                        "transport": proto,
                    })
                    print(
                        f"  [{proto.upper():4s}] {wl:14s} sz={sz:4d} ({label:15s}) | "
                        f"RL={rl_ms:8.3f}ms ({rl_gpus}) | Single={bs_ms:8.3f}ms | Equal={eq_ms:9.3f}ms (comm={eq_comm:8.3f}ms)"
                    )
                results[proto][wl] = wl_rows
    finally:
        os.environ["GPUHIVE_TRANSPORT"] = "quic"
        for p in procs:
            p.kill()
            p.wait(timeout=3.0)

    return results


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--internal-echo":
        _run_child_echo_server(sys.argv[2])
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--internal-worker":
        _run_child_worker_daemon(sys.argv[2])
        return

    parser = argparse.ArgumentParser(description="Benchmark QUIC vs TCP in GPUHive-RL")
    parser.add_argument("--scales", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--live-cluster", action="store_true", help="Use cluster.yaml physical nodes")
    parser.add_argument("--out", type=str, default="", help="Optional path to save JSON benchmark results")
    args = parser.parse_args()

    import tempfile
    tmp_dir = Path(tempfile.mkdtemp(prefix="gpuhive_quic_bench_"))

    print("==========================================================================")
    print(" 1. Multi-Process RPC Microbenchmark: Kernel TCP vs. QUIC (RFC 9000/TLS)")
    print("==========================================================================")
    raw_rows = benchmark_raw_transport(tmp_dir=tmp_dir, repeats=3)

    print("\n==========================================================================")
    print(" 2. 3-Node All-Strategy Workload Sweep (6 Workloads × 6 Strategies)")
    print("==========================================================================")
    wl_results = benchmark_3node_workloads(tmp_dir=tmp_dir, sizes=args.scales, live_cluster=args.live_cluster)

    summary_geomeans: Dict[str, Any] = {}
    for wl in wl_results["tcp"]:
        tcp_eq = [max(0.001, r["equal_split_ms"]) for r in wl_results["tcp"][wl]]
        quic_eq = [max(0.001, r["equal_split_ms"]) for r in wl_results["quic"][wl]]
        tcp_rl = [max(0.001, r["gpuhive_rl_ms"]) for r in wl_results["tcp"][wl]]
        quic_rl = [max(0.001, r["gpuhive_rl_ms"]) for r in wl_results["quic"][wl]]
        g_tcp_eq = math.exp(sum(math.log(x) for x in tcp_eq) / len(tcp_eq))
        g_quic_eq = math.exp(sum(math.log(x) for x in quic_eq) / len(quic_eq))
        g_tcp_rl = math.exp(sum(math.log(x) for x in tcp_rl) / len(tcp_rl))
        g_quic_rl = math.exp(sum(math.log(x) for x in quic_rl) / len(quic_rl))
        summary_geomeans[wl] = {
            "tcp_equal_geomean_ms": round(g_tcp_eq, 3),
            "quic_equal_geomean_ms": round(g_quic_eq, 3),
            "equal_quic_vs_tcp_delta_pct": round(((g_quic_eq - g_tcp_eq) / g_tcp_eq) * 100.0, 2),
            "tcp_rl_geomean_ms": round(g_tcp_rl, 3),
            "quic_rl_geomean_ms": round(g_quic_rl, 3),
        }

    print("\n==========================================================================")
    print(" Summary Geometric-Mean Latency (Multi-Process 3-Node QUIC vs. TCP)")
    print("==========================================================================")
    for wl, stats in summary_geomeans.items():
        print(
            f"  {wl:15s}: Equal TCP={stats['tcp_equal_geomean_ms']:8.3f}ms -> QUIC={stats['quic_equal_geomean_ms']:9.3f}ms "
            f"(Δ={stats['equal_quic_vs_tcp_delta_pct']:+.1f}%) | RL={stats['quic_rl_geomean_ms']:8.3f}ms"
        )

    payload = {
        "raw_transport": raw_rows,
        "workloads_3node": wl_results,
        "summary_geomeans": summary_geomeans,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[+] Saved JSON benchmark results to {out_p}")


if __name__ == "__main__":
    main()
