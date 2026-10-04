"""Manages background services for Training Studio (8081) and Inference Studio (8080)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Check if a network port is already open and bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


class BackgroundServerManager:
    """Launches and monitors the Training Studio and Inference Studio processes."""

    def __init__(self, workspace_root: Optional[str] = None):
        self.workspace = Path(workspace_root).resolve() if workspace_root else Path.cwd()
        self.training_proc: Optional[subprocess.Popen] = None
        self.inference_proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()

    def _get_python_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        rl_src = str(self.workspace / "gpuhive-rl" / "src")
        rt_src = str(self.workspace / "gpuhive-runtime" / "src")
        
        curr_pypath = env.get("PYTHONPATH", "")
        paths = [rl_src, rt_src]
        if curr_pypath:
            paths.append(curr_pypath)
        env["PYTHONPATH"] = os.pathsep.join(paths)
        return env

    def start_training_studio(self, port: int = 8081) -> bool:
        """Start the RL Training Studio in the background if not already running."""
        with self.lock:
            if is_port_in_use(port):
                return True

            if getattr(sys, "frozen", False):
                cmd = [sys.executable, "--run-service", "training", "--port", str(port)]
            else:
                training_script = self.workspace / "gpuhive-rl" / "src" / "gpuhive" / "webui" / "training_dashboard.py"
                if not training_script.is_file():
                    alt = Path(__file__).parent.parent / "engine" / "gpuhive-rl" / "src" / "gpuhive" / "webui" / "training_dashboard.py"
                    if alt.is_file():
                        training_script = alt
                    else:
                        return False
                cmd = [sys.executable, str(training_script), "--port", str(port)]

            self.training_proc = subprocess.Popen(
                cmd,
                cwd=str(self.workspace),
                env=self._get_python_env(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            # Wait up to 3s for port to open
            for _ in range(15):
                time.sleep(0.2)
                if is_port_in_use(port):
                    return True
            return False

    def start_inference_studio(self, port: int = 8080) -> bool:
        """Start the Inference Runtime Studio in the background if not already running."""
        with self.lock:
            if is_port_in_use(port):
                return True

            if getattr(sys, "frozen", False):
                cmd = [sys.executable, "--run-service", "inference", "--port", str(port)]
            else:
                cmd = [
                    sys.executable,
                    "-m", "gpuhive_runtime.webui",
                    "--port", str(port)
                ]

            self.inference_proc = subprocess.Popen(
                cmd,
                cwd=str(self.workspace),
                env=self._get_python_env(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            # Wait up to 3s for port to open
            for _ in range(15):
                time.sleep(0.2)
                if is_port_in_use(port):
                    return True
            return False

    def get_services_status(self) -> Dict[str, Any]:
        """Check status of both studios."""
        training_online = is_port_in_use(8081)
        inference_online = is_port_in_use(8080)
        return {
            "training_studio": {
                "port": 8081,
                "online": training_online,
                "url": "http://127.0.0.1:8081",
            },
            "inference_studio": {
                "port": 8080,
                "online": inference_online,
                "url": "http://127.0.0.1:8080",
            },
        }

    def shutdown_all(self):
        """Cleanly terminate all spawned subprocesses."""
        with self.lock:
            for proc in [self.training_proc, self.inference_proc]:
                if proc and proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
            self.training_proc = None
            self.inference_proc = None

