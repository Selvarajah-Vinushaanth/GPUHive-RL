"""
GPUHive Distributed Worker Daemon: Runs on cluster worker nodes to execute remote GPU slices
over RFC 9000 QUIC (UDP + TLS 1.3) by default, with optional TCP HTTP/1.1 fallback.
"""

import json
import os
import shlex
import subprocess
import sys
import time
import socket
import logging
import traceback
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import numpy as np

from gpuhive_runtime.cluster.protocol import TensorProtocol
from gpuhive_runtime.cluster.quic_transport import QuicWorkerServer, is_quic_available
from gpuhive_runtime.config import get_active_transport

log = logging.getLogger("gpuhive.cluster.worker")


def _safe_log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except OSError:
        pass


ALLOWED_REMOTE_BINS = {"python", "python3", "pytest", "gpuhive", "nvidia-smi", "nvcc", "make"}
FORBIDDEN_SHELL_TOKENS = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r")


def _json_response(data: Dict[str, Any], status: int = 200) -> Tuple[int, Dict[str, str], bytes]:
    body = json.dumps(data).encode("utf-8")
    return status, {"Content-Type": "application/json"}, body


def _handle_exec_command_rpc(body: bytes) -> Tuple[int, Dict[str, str], bytes]:
    """Executes an allowlisted diagnostic CLI command locally on this worker node (no shell=True)."""
    raw_body = body if body else b"{}"
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return _json_response({"error": "Invalid JSON payload", "exit_code": 2}, status=400)

    raw_cmd = str(payload.get("command", "")).strip()
    if not raw_cmd:
        return _json_response({"error": "Empty command", "exit_code": 2}, status=400)

    if any(tok in raw_cmd for tok in FORBIDDEN_SHELL_TOKENS):
        return _json_response(
            {"command": raw_cmd, "error": "Shell operators and command chaining are disallowed.", "exit_code": 126},
            status=403,
        )

    try:
        argv = shlex.split(raw_cmd)
    except ValueError as e:
        return _json_response({"command": raw_cmd, "error": f"Invalid command syntax: {e}", "exit_code": 2}, status=400)

    if not argv:
        return _json_response({"error": "Empty command", "exit_code": 2}, status=400)

    exe = Path(argv[0]).name
    if exe not in ALLOWED_REMOTE_BINS:
        return _json_response(
            {
                "command": raw_cmd,
                "error": f"Command '{exe}' is not in the allowlist ({sorted(ALLOWED_REMOTE_BINS)}).",
                "exit_code": 126,
            },
            status=403,
        )

    repo_root = Path(__file__).resolve().parents[4]
    venv_bin = repo_root / ".venv" / "bin"
    env = os.environ.copy()
    path_sep = os.pathsep
    env["PYTHONPATH"] = f"{repo_root / 'gpuhive-runtime' / 'src'}{path_sep}{repo_root / 'gpuhive-rl' / 'src'}{path_sep}{env.get('PYTHONPATH', '')}"
    if venv_bin.exists():
        env["PATH"] = f"{venv_bin}{path_sep}{env.get('PATH', '')}"

    if exe in ("python", "python3"):
        if (venv_bin / "python").exists():
            argv[0] = str(venv_bin / "python")
        else:
            argv[0] = sys.executable
    elif exe == "pytest" and (venv_bin / "pytest").exists():
        argv[0] = str(venv_bin / "pytest")
    elif exe == "gpuhive" and (venv_bin / "gpuhive").exists():
        argv[0] = str(venv_bin / "gpuhive")

    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            argv,
            shell=False,
            cwd=str(repo_root) if repo_root.exists() else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return _json_response({
            "command": raw_cmd,
            "hostname": socket.gethostname(),
            "stdout": res.stdout,
            "stderr": res.stderr,
            "exit_code": res.returncode,
            "duration_ms": elapsed_ms,
        })
    except subprocess.TimeoutExpired:
        return _json_response(
            {"command": raw_cmd, "hostname": socket.gethostname(), "error": "Execution timed out (30s limit)", "exit_code": 124},
            status=500,
        )
    except Exception as e:
        return _json_response({"command": raw_cmd, "hostname": socket.gethostname(), "error": str(e), "exit_code": 1}, status=500)


def _handle_telemetry_rpc(proto_label: str) -> Tuple[int, Dict[str, str], bytes]:
    """Reads real local NVML GPU telemetry or reports actual runtime backend."""
    from gpuhive_runtime.webui import get_local_gpu_devices
    from gpuhive_runtime.api.submit import get_default_orchestrator

    devices = get_local_gpu_devices()
    try:
        backend = get_default_orchestrator().backend_name
    except Exception:
        backend = "CUDA_NCCL_NATIVE" if devices else "CPU_STREAM_SIMULATOR"
    info = {
        "status": "online",
        "backend": backend,
        "devices": devices,
        "hostname": socket.gethostname(),
        "transport": proto_label.lower(),
    }
    return _json_response(info)


def _handle_execute_rpc(body: bytes, proto_label: str) -> Tuple[int, Dict[str, str], bytes]:
    """Executes a workload slice on the local GPU and returns serialized result tensor."""
    from gpuhive_runtime.api.submit import get_default_orchestrator

    if not body:
        return _json_response({"error": "Empty payload"}, status=400)

    try:
        tensors, metadata = TensorProtocol.deserialize_tensors(body)
        workload = metadata.get("workload", "matmul")
        decision_override = metadata.get("decision", None)
        host = socket.gethostname()

        _safe_log(
            f"[+] [GPU Worker {host} | {proto_label}] >>> Received compute slice for workload '{workload}' ({len(body) / 1024:.1f} KB)..."
        )

        orch = get_default_orchestrator()
        orch._in_cluster_dispatch = True
        t0 = time.perf_counter()
        try:
            for param_k in ["op", "iterations", "kernel_name", "merge"]:
                if param_k in metadata and param_k not in tensors:
                    tensors[param_k] = metadata[param_k]

            # Coerce scalar/string parameters to native Python primitives
            if "op" in tensors:
                op_val = tensors["op"]
                if hasattr(op_val, "item"):
                    tensors["op"] = str(op_val.item())
                elif isinstance(op_val, np.ndarray):
                    tensors["op"] = str(op_val.tolist())
                else:
                    tensors["op"] = str(op_val)

            if "iterations" in tensors:
                it_val = tensors["iterations"]
                if hasattr(it_val, "item"):
                    tensors["iterations"] = int(it_val.item())
                else:
                    tensors["iterations"] = int(it_val)

            if workload == "custom":
                kernel_code = metadata.get("kernel_code", "")
                if not kernel_code and "__kernel_code__" in tensors:
                    kernel_code = bytes(tensors.pop("__kernel_code__")).decode("utf-8")
                elif "__kernel_code__" in tensors:
                    tensors.pop("__kernel_code__")

                first_arr = next(iter(tensors.values())) if tensors else None
                default_len = first_arr.shape[0] if first_arr is not None else 1024
                out_shape = tuple(metadata.get("output_shape", (default_len,)))
                res, metrics = orch.submit_custom(
                    kernel_code=kernel_code,
                    inputs=tensors,
                    output_shape=out_shape,
                    merge=metadata.get("merge", "CONCAT_DIM0"),
                    decision_override=decision_override,
                )
            else:
                res, metrics = orch.submit(workload, tensors, decision_override=decision_override)
        finally:
            orch._in_cluster_dispatch = False
        t_exec = (time.perf_counter() - t0) * 1000.0

        if hasattr(res, "detach"):
            res = res.detach().cpu().numpy()
        elif hasattr(res, "numpy"):
            res = res.numpy()
        elif not isinstance(res, np.ndarray):
            res = np.array(res)

        shape_desc = res.shape if res.shape else f"scalar={float(res):.4f}"
        _safe_log(
            f"[+] [GPU Worker {host} | {proto_label}] <<< Executed slice on local GPU in {t_exec:.2f} ms -> Returning {shape_desc} result."
        )

        metrics["worker_total_latency_ms"] = t_exec
        metrics["worker_host"] = host
        metrics["worker_transport"] = proto_label.lower()

        out_bytes = TensorProtocol.serialize_tensors({"output": res}, {"metrics": metrics})
        return 200, {"Content-Type": "application/octet-stream"}, out_bytes
    except Exception as exc:
        tb_str = traceback.format_exc()
        _safe_log(f"[-] [GPU Worker {socket.gethostname()} | {proto_label}] Error executing slice: {exc}\n{tb_str}")
        return _json_response({"error": str(exc), "traceback": tb_str}, status=500)


def dispatch_worker_rpc(
    method: str,
    path: str,
    headers: Dict[str, str],
    body: bytes,
    *,
    proto_label: str = "QUIC",
) -> Tuple[int, Dict[str, str], bytes]:
    """Unified endpoint router invoked by both QUIC (UDP + TLS 1.3) and TCP HTTP/1.1 servers."""
    m = method.upper()
    clean_path = path.split("?", 1)[0]
    if m == "GET":
        if clean_path in ("/health", "/api/health"):
            return _json_response(
                {"status": "ok", "role": "worker", "transport": proto_label.lower(), "timestamp": time.time()}
            )
        if clean_path in ("/telemetry", "/api/telemetry"):
            return _handle_telemetry_rpc(proto_label)
        return _json_response({"error": "Not Found"}, status=404)
    if m == "POST":
        if clean_path in ("/execute", "/api/execute"):
            return _handle_execute_rpc(body, proto_label)
        if clean_path in ("/exec_command", "/api/exec_command"):
            return _handle_exec_command_rpc(body)
        return _json_response({"error": "Not Found"}, status=404)
    return _json_response({"error": "Method Not Allowed"}, status=405)


class ThreadedWorkerServer(ThreadingMixIn, HTTPServer):
    """
    Hybrid Distributed Worker Server:
    - Starts an RFC 9000 QUIC + TLS 1.3 listener on UDP `(host, port)` when aioquic is available.
    - Also maintains TCP HTTP/1.1 listener on `(host, port)` for legacy HTTP probes or `GPUHIVE_TRANSPORT=tcp` comparisons.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], RequestHandlerClass: Any, bind_and_activate: bool = True):
        self._quic_server: Optional[QuicWorkerServer] = None
        super().__init__(server_address, RequestHandlerClass, bind_and_activate=bind_and_activate)

    def server_bind(self) -> None:
        super().server_bind()
        if is_quic_available() and os.getenv("GPUHIVE_DISABLE_QUIC_LISTENER", "0") != "1":
            host, bound_port = self.server_address[0], int(self.server_address[1])
            self._quic_server = QuicWorkerServer(
                host=host,
                port=bound_port,
                handler_fn=lambda m, p, h, b: dispatch_worker_rpc(m, p, h, b, proto_label="QUIC"),
            )
            self._quic_server.start()

    def shutdown(self) -> None:
        if self._quic_server is not None:
            try:
                self._quic_server.close()
            except Exception:
                pass
            self._quic_server = None
        super().shutdown()

    def server_close(self) -> None:
        if self._quic_server is not None:
            try:
                self._quic_server.close()
            except Exception:
                pass
            self._quic_server = None
        super().server_close()


class WorkerRequestHandler(BaseHTTPRequestHandler):
    """TCP HTTP/1.1 fallback handler delegating directly to `dispatch_worker_rpc`."""

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _dispatch(self, method: str) -> None:
        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len) if content_len > 0 else b""
        hdrs = {k: v for k, v in self.headers.items()}
        status, resp_headers, resp_body = dispatch_worker_rpc(method, self.path, hdrs, body, proto_label="TCP")
        reason = {200: "OK", 400: "Bad Request", 403: "Forbidden", 404: "Not Found", 405: "Method Not Allowed"}.get(status, "Error")
        ctype = resp_headers.get("Content-Type", "application/octet-stream")
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Length: {len(resp_body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        self.wfile.write(head + resp_body)
        self.wfile.flush()

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")


def run_worker_daemon(host: str = "0.0.0.0", port: int = 8765) -> None:
    """Starts the GPUHive Worker Daemon service."""
    server = ThreadedWorkerServer((host, port), WorkerRequestHandler)
    active = get_active_transport().upper()
    if server._quic_server is not None:
        print(f"[+] GPUHive Worker Daemon started on quic://{host}:{port} (Active Transport: {active} | RFC 9000 + TLS 1.3 over UDP)")
    else:
        print(f"[+] GPUHive Worker Daemon started on http://{host}:{port} (Active Transport: {active})")
    print("    - Ready to receive distributed GPU compute slices...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Stopping GPUHive Worker Daemon...")
        server.server_close()
