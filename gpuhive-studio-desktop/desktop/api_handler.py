"""HTTP and JSON-RPC API request handler for the GPUHive Studio Desktop application."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from .file_dialogs import select_directory, select_file, save_file_dialog
from .system_probes import probe_system_environment, probe_local_gpus, probe_cluster_fleet
from .server_manager import BackgroundServerManager


class StudioAPIHandler(SimpleHTTPRequestHandler):
    """Serves the Studio Desktop static UI and handles native desktop backend APIs."""

    workspace_root: str = str(Path.cwd())
    static_dir: str = str(Path(__file__).parent.parent / "static")
    templates_dir: str = str(Path(__file__).parent.parent / "templates")
    config_file: str = str(Path(__file__).parent.parent / "studio_config.json")
    server_mgr: Optional[BackgroundServerManager] = None

    def __init__(self, *args, **kwargs):
        app_root = Path(__file__).parent.parent
        super().__init__(*args, directory=str(app_root), **kwargs)

    def _send_json(self, data: Any, status: int = HTTPStatus.OK):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw)
        except Exception:
            return {}

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            index_path = Path(self.templates_dir) / "index.html"
            if index_path.is_file():
                content = index_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

        if path == "/api/status":
            env_info = probe_system_environment(self.workspace_root)
            gpus = probe_local_gpus()
            cluster = probe_cluster_fleet(self.workspace_root)
            services = self.server_mgr.get_services_status() if self.server_mgr else {}
            
            cfg = {}
            if Path(self.config_file).is_file():
                try:
                    with open(self.config_file, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                except Exception:
                    pass

            return self._send_json({
                "environment": env_info,
                "gpus": gpus,
                "cluster": cluster,
                "services": services,
                "config": cfg,
            })

        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._read_json_body()

        if path == "/api/dialog/select-directory":
            title = body.get("title", "Select GPUHive Directory")
            initial_dir = body.get("initial_dir", self.workspace_root)
            chosen = select_directory(title=title, initial_dir=initial_dir)
            return self._send_json({
                "selected": chosen,
                "valid": bool(chosen and Path(chosen).is_dir())
            })

        if path == "/api/dialog/select-file":
            title = body.get("title", "Select File")
            initial_dir = body.get("initial_dir", self.workspace_root)
            raw_filters = body.get("filters", [])
            filters = [tuple(f) for f in raw_filters] if raw_filters else None
            chosen = select_file(title=title, initial_dir=initial_dir, file_types=filters)
            return self._send_json({
                "selected": chosen,
                "valid": bool(chosen and Path(chosen).is_file())
            })

        if path == "/api/dialog/save-file":
            title = body.get("title", "Save Policy Artefact")
            default_name = body.get("default_name", "policy_exported.npz")
            initial_dir = body.get("initial_dir", self.workspace_root)
            chosen = save_file_dialog(title=title, default_name=default_name, initial_dir=initial_dir)
            return self._send_json({
                "selected": chosen,
                "valid": bool(chosen)
            })

        if path == "/api/probe/cluster":
            fleet = probe_cluster_fleet(self.workspace_root)
            return self._send_json(fleet)

        if path == "/api/workspace/set":
            new_ws = body.get("workspace_root")
            if new_ws and Path(new_ws).is_dir():
                self.__class__.workspace_root = str(Path(new_ws).resolve())
                if self.server_mgr:
                    self.server_mgr.workspace = Path(self.workspace_root)
                cfg = {}
                if Path(self.config_file).is_file():
                    try:
                        with open(self.config_file, "r", encoding="utf-8") as f:
                            cfg = json.load(f)
                    except Exception:
                        pass
                cfg["workspace_root"] = self.workspace_root
                cfg["skip_wizard"] = body.get("skip_wizard", cfg.get("skip_wizard", False))
                with open(self.config_file, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2)
                return self._send_json({"success": True, "workspace_root": self.workspace_root})
            return self._send_json({"success": False, "error": "Invalid directory path"}, status=400)

        if path == "/api/config/save":
            cfg = {}
            if Path(self.config_file).is_file():
                try:
                    with open(self.config_file, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                except Exception:
                    pass
            for k, v in body.items():
                cfg[k] = v
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
            return self._send_json({"success": True, "config": cfg})

        if path == "/api/services/launch":
            start_training = body.get("training", True)
            start_inference = body.get("inference", True)
            
            res_training = False
            res_inference = False
            if self.server_mgr:
                if start_training:
                    res_training = self.server_mgr.start_training_studio(8081)
                if start_inference:
                    res_inference = self.server_mgr.start_inference_studio(8080)

            return self._send_json({
                "training_started": res_training,
                "inference_started": res_inference,
                "status": self.server_mgr.get_services_status() if self.server_mgr else {}
            })

        if path == "/api/sandbox/simulate":
            workload = body.get("workload", "gemm")
            matrix_size = int(body.get("size", 4096))
            nodes_count = int(body.get("nodes", 3))

            single_gpu_ms = round((matrix_size / 1024) ** 3 * 1.8, 2)
            
            if nodes_count == 3:
                shares = [0.40, 0.30, 0.30]
                parallel_exec_ms = round(single_gpu_ms * 0.40, 2)
                comm_overhead_ms = 4.2
                total_ms = round(parallel_exec_ms + comm_overhead_ms, 2)
                speedup = round(single_gpu_ms / max(0.1, total_ms), 2)
            elif nodes_count == 2:
                shares = [0.55, 0.45]
                parallel_exec_ms = round(single_gpu_ms * 0.55, 2)
                comm_overhead_ms = 3.5
                total_ms = round(parallel_exec_ms + comm_overhead_ms, 2)
                speedup = round(single_gpu_ms / max(0.1, total_ms), 2)
            else:
                shares = [1.0]
                total_ms = single_gpu_ms
                speedup = 1.00

            return self._send_json({
                "workload": workload,
                "size": matrix_size,
                "nodes": nodes_count,
                "single_gpu_latency_ms": single_gpu_ms,
                "multi_gpu_latency_ms": total_ms,
                "speedup": speedup,
                "shares": shares,
                "co_allocation_degree": nodes_count,
                "device_allocations": [
                    {"node": f"gpuhive{i+1}", "share_pct": round(s * 100, 1), "rows": int(matrix_size * s)}
                    for i, s in enumerate(shares)
                ]
            })

        if path == "/api/policy/export":
            source_policy = body.get("source_policy")
            target_path = body.get("target_path")
            if not target_path:
                return self._send_json({"success": False, "error": "Target path required"}, status=400)
            
            src = Path(source_policy) if source_policy else Path(self.workspace_root) / "gpuhive-rl" / "artifacts" / "policies" / "policy_studio_latest.npz"
            if not src.is_file():
                src = Path(self.workspace_root) / "artifacts" / "policies" / "policy_latest.npz"

            if src.is_file():
                dest = Path(target_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                return self._send_json({
                    "success": True,
                    "exported_to": str(dest.resolve()),
                    "size_kb": round(dest.stat().st_size / 1024, 1)
                })
            return self._send_json({"success": False, "error": f"Source policy not found at {src}"}, status=404)

        return self._send_json({"error": "Not Found"}, status=404)
