"""
GPUHive Distributed Worker Daemon: Runs on cluster worker nodes to execute remote GPU slices.
"""

import json
import os
import shlex
import subprocess
import time
import socket
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import numpy as np

from gpuhive_runtime.cluster.protocol import TensorProtocol

log = logging.getLogger("gpuhive.cluster.worker")


def _safe_log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except OSError:
        pass

ALLOWED_REMOTE_BINS = {"python", "python3", "pytest", "gpuhive", "nvidia-smi", "nvcc", "make"}
FORBIDDEN_SHELL_TOKENS = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r")


class ThreadedWorkerServer(ThreadingMixIn, HTTPServer):
    """Multi-threaded HTTP worker server."""
    daemon_threads = True
    allow_reuse_address = True


class WorkerRequestHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler for remote GPU task dispatching and telemetry."""

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:
        pass  # Suppress default stdout logging for high-throughput execution

    def do_GET(self) -> None:
        if self.path in ["/health", "/api/health"]:
            self._send_json({"status": "ok", "role": "worker", "timestamp": time.time()})
        elif self.path in ["/telemetry", "/api/telemetry"]:
            self._handle_telemetry()
        else:
            self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        if self.path in ["/execute", "/api/execute"]:
            self._handle_execute()
        elif self.path in ["/exec_command", "/api/exec_command"]:
            self._handle_exec_command()
        else:
            self.send_error(404, "Not Found")

    def _handle_exec_command(self) -> None:
        """Executes an allowlisted diagnostic CLI command locally on this worker node (no shell=True)."""
        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Invalid JSON payload", "exit_code": 2}, status=400)
            return

        raw_cmd = str(payload.get("command", "")).strip()
        if not raw_cmd:
            self._send_json({"error": "Empty command", "exit_code": 2}, status=400)
            return

        if any(tok in raw_cmd for tok in FORBIDDEN_SHELL_TOKENS):
            self._send_json(
                {"command": raw_cmd, "error": "Shell operators and command chaining are disallowed.", "exit_code": 126},
                status=403,
            )
            return

        try:
            argv = shlex.split(raw_cmd)
        except ValueError as e:
            self._send_json({"command": raw_cmd, "error": f"Invalid command syntax: {e}", "exit_code": 2}, status=400)
            return

        if not argv:
            self._send_json({"error": "Empty command", "exit_code": 2}, status=400)
            return

        exe = Path(argv[0]).name
        if exe not in ALLOWED_REMOTE_BINS:
            self._send_json(
                {
                    "command": raw_cmd,
                    "error": f"Command '{exe}' is not in the allowlist ({sorted(ALLOWED_REMOTE_BINS)}).",
                    "exit_code": 126,
                },
                status=403,
            )
            return

        repo_root = Path(__file__).resolve().parents[4]
        venv_bin = repo_root / ".venv" / "bin"
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_root / 'gpuhive-runtime' / 'src'}:{repo_root / 'gpuhive-rl' / 'src'}:{env.get('PYTHONPATH', '')}"
        if venv_bin.exists():
            env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"

        if exe in ("python", "python3") and (venv_bin / "python").exists():
            argv[0] = str(venv_bin / "python")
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
            self._send_json({
                "command": raw_cmd,
                "hostname": socket.gethostname(),
                "stdout": res.stdout,
                "stderr": res.stderr,
                "exit_code": res.returncode,
                "duration_ms": elapsed_ms,
            })
        except subprocess.TimeoutExpired:
            self._send_json({"command": raw_cmd, "hostname": socket.gethostname(), "error": "Execution timed out (30s limit)", "exit_code": 124}, status=500)
        except Exception as e:
            self._send_json({"command": raw_cmd, "hostname": socket.gethostname(), "error": str(e), "exit_code": 1}, status=500)

    def _send_json(self, data: Dict[str, Any], status: int = 200) -> None:
        resp = json.dumps(data).encode("utf-8")
        reason = "OK" if status == 200 else ("Bad Request" if status == 400 else ("Forbidden" if status == 403 else "Error"))
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(resp)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        self.wfile.write(head + resp)
        self.wfile.flush()

    def _handle_telemetry(self) -> None:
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
        }
        self._send_json(info)

    def _handle_execute(self) -> None:
        """Executes a workload slice on the local GPU and returns result tensor."""
        from gpuhive_runtime.api.submit import get_default_orchestrator

        content_len = int(self.headers.get("Content-Length", 0))
        if content_len == 0:
            self.send_error(400, "Empty payload")
            return

        body = self.rfile.read(content_len)
        try:
            tensors, metadata = TensorProtocol.deserialize_tensors(body)
            workload = metadata.get("workload", "matmul")
            decision_override = metadata.get("decision", None)
            host = socket.gethostname()

            _safe_log(f"[+] [GPU Worker {host}] >>> Received compute slice for workload '{workload}' ({content_len / 1024:.1f} KB)...")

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
                        decision_override=decision_override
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
            _safe_log(f"[+] [GPU Worker {host}] <<< Executed slice on local GPU in {t_exec:.2f} ms -> Returning {shape_desc} result.")

            metrics["worker_total_latency_ms"] = t_exec
            metrics["worker_host"] = host

            out_bytes = TensorProtocol.serialize_tensors({"output": res}, {"metrics": metrics})
            head = (
                f"HTTP/1.1 200 OK\r\n"
                f"Content-Type: application/octet-stream\r\n"
                f"Content-Length: {len(out_bytes)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            self.wfile.write(head + out_bytes)
            self.wfile.flush()
        except Exception as exc:
            import traceback
            tb_str = traceback.format_exc()
            _safe_log(f"[-] [GPU Worker {socket.gethostname()}] Error executing slice: {exc}\n{tb_str}")
            err_bytes = json.dumps({"error": str(exc), "traceback": tb_str}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_bytes)))
            self.end_headers()
            self.wfile.write(err_bytes)


def run_worker_daemon(host: str = "0.0.0.0", port: int = 8765) -> None:
    """Starts the GPUHive Worker Daemon service."""
    server = ThreadedWorkerServer((host, port), WorkerRequestHandler)
    print(f"[+] GPUHive Worker Daemon started on http://{host}:{port}")
    print(f"    - Ready to receive distributed GPU compute slices...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Stopping GPUHive Worker Daemon...")
        server.server_close()

