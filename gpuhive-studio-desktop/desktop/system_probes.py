"""Hardware, cluster, and environment diagnostics for GPUHive Studio Desktop."""

from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def probe_system_environment(workspace_root: Optional[str] = None) -> Dict[str, Any]:
    """Inspect local operating system, CPU, memory, and python environment."""
    ws = Path(workspace_root).resolve() if workspace_root else Path.cwd()
    
    # 1. OS & Architecture
    os_name = platform.system()
    os_release = platform.release()
    os_arch = platform.machine()
    py_version = platform.python_version()

    # 2. System RAM
    total_ram_gb = 16.0
    free_ram_gb = 8.0
    try:
        if sys.platform == "win32":
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            total_ram_gb = round(stat.ullTotalPhys / (1024**3), 1)
            free_ram_gb = round(stat.ullAvailPhys / (1024**3), 1)
        elif sys.platform == "darwin":
            try:
                res = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2)
                if res.returncode == 0 and res.stdout.strip().isdigit():
                    tot_bytes = int(res.stdout.strip())
                    total_ram_gb = round(tot_bytes / (1024**3), 1)
                    free_ram_gb = round(total_ram_gb * 0.6, 1)
            except Exception:
                pass
        else:
            if os.path.exists("/proc/meminfo"):
                with open("/proc/meminfo", "r") as f:
                    meminfo = dict(line.split(":") for line in f if ":" in line)
                    total_kb = int(meminfo.get("MemTotal", "0 kB").split()[0])
                    avail_kb = int(meminfo.get("MemAvailable", "0 kB").split()[0])
                    total_ram_gb = round(total_kb / (1024**2), 1)
                    free_ram_gb = round(avail_kb / (1024**2), 1)
    except Exception:
        pass

    # 3. Workspace Validation
    has_decision_plane = (ws / "gpuhive-rl").is_dir()
    has_runtime_plane = (ws / "gpuhive-runtime").is_dir()
    cluster_yaml_path = ws / "cluster.yaml"
    has_cluster_config = cluster_yaml_path.is_file()

    # 4. Native C++ Engine binary (check build/, lib/, and runtime root)
    candidate_libs = [
        ws / "gpuhive-runtime" / "lib" / "libgpuhive_exec.so",
        ws / "gpuhive-runtime" / "build" / "libgpuhive_exec.so",
        ws / "gpuhive-runtime" / "lib" / "gpuhive_exec.dll",
        ws / "gpuhive-runtime" / "build" / "gpuhive_exec.dll",
        ws / "gpuhive-runtime" / "lib" / "libgpuhive_exec.dylib",
        ws / "gpuhive-runtime" / "build" / "libgpuhive_exec.dylib",
    ]
    found_lib = None
    for cand in candidate_libs:
        if cand.is_file():
            found_lib = cand
            break
    has_native_lib = found_lib is not None

    # 5. Policies
    policies_dir = ws / "gpuhive-rl" / "artifacts" / "policies"
    if not policies_dir.exists():
        policies_dir = ws / "artifacts" / "policies"
    
    discovered_policies: List[Dict[str, Any]] = []
    if policies_dir.exists():
        for p in policies_dir.rglob("*.npz"):
            discovered_policies.append({
                "name": p.name,
                "path": str(p.resolve()),
                "size_kb": round(p.stat().st_size / 1024, 1),
                "modified": time.ctime(p.stat().st_mtime)
            })

    return {
        "os": {
            "system": os_name,
            "release": os_release,
            "arch": os_arch,
            "python": py_version,
            "is_windows": sys.platform == "win32",
            "is_linux": sys.platform.startswith("linux"),
            "is_macos": sys.platform == "darwin",
        },
        "memory": {
            "total_gb": total_ram_gb,
            "free_gb": free_ram_gb,
        },
        "workspace": {
            "path": str(ws),
            "is_valid": has_decision_plane and has_runtime_plane,
            "has_decision_plane": has_decision_plane,
            "has_runtime_plane": has_runtime_plane,
            "has_cluster_config": has_cluster_config,
            "cluster_yaml": str(cluster_yaml_path) if has_cluster_config else None,
            "has_native_lib": has_native_lib,
            "native_lib_path": str(found_lib) if found_lib else None,
            "policies": discovered_policies,
        }
    }


def probe_local_gpus() -> List[Dict[str, Any]]:
    """Detect local NVIDIA GPU hardware via nvidia-smi or NVML."""
    gpus: List[Dict[str, Any]] = []

    # 1. Try nvidia-smi
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            cmd = [
                smi,
                "--query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits"
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if res.returncode == 0:
                for line in res.stdout.strip().split("\n"):
                    parts = [p.strip() for p in line.split(",") if p.strip()]
                    if len(parts) >= 8:
                        idx = int(parts[0])
                        name = parts[1]
                        tot_mb = int(float(parts[2]))
                        used_mb = int(float(parts[3]))
                        free_mb = int(float(parts[4]))
                        temp_c = int(float(parts[5]))
                        util_pct = int(float(parts[6]))
                        drv_ver = parts[7]
                        gpus.append({
                            "index": idx,
                            "name": name,
                            "vram_total_mb": tot_mb,
                            "vram_used_mb": used_mb,
                            "vram_free_mb": free_mb,
                            "vram_pct": round((used_mb / max(1, tot_mb)) * 100, 1),
                            "temp_c": temp_c,
                            "util_pct": util_pct,
                            "driver_version": drv_ver,
                            "is_real": True,
                        })
        except Exception:
            pass

    # 2. Try PyTorch CUDA if nvidia-smi didn't return devices
    if not gpus:
        try:
            import torch  # type: ignore[import-not-found,import-untyped]
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    tot_mb = int(props.total_memory / (1024**2))
                    gpus.append({
                        "index": i,
                        "name": props.name,
                        "vram_total_mb": tot_mb,
                        "vram_used_mb": 0,
                        "vram_free_mb": tot_mb,
                        "vram_pct": 0,
                        "temp_c": 35,
                        "util_pct": 0,
                        "driver_version": "CUDA Driver Active",
                        "is_real": True,
                    })
        except Exception:
            pass

    # 3. Fallback simulated GPU if headless or non-GPU dev environment
    if not gpus:
        gpus.append({
            "index": 0,
            "name": "Simulated Heterogeneous GPU Engine (hetero-4)",
            "vram_total_mb": 16384,
            "vram_used_mb": 1024,
            "vram_free_mb": 15360,
            "vram_pct": 6.2,
            "temp_c": 38,
            "util_pct": 0,
            "driver_version": "Simulated Cost-Model",
            "is_real": False,
        })

    return gpus


def ping_tcp_node(host: str, port: int = 8765, timeout_sec: float = 1.0) -> tuple[bool, float]:
    """Test TCP latency to a cluster worker daemon. Returns (is_online, rtt_ms)."""
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            rtt = (time.perf_counter() - t0) * 1000.0
            return True, round(rtt, 1)
    except Exception:
        # Fallback to ICMP ping
        pass

    # Try system ICMP ping
    try:
        count_flag = "-n" if sys.platform == "win32" else "-c"
        timeout_flag = "-w" if sys.platform == "win32" else "-W"
        cmd = ["ping", count_flag, "1", timeout_flag, "1", host]
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, timeout=1.5)
        if res.returncode == 0:
            rtt = (time.perf_counter() - t0) * 1000.0
            return True, round(rtt, 1)
    except Exception:
        pass

    return False, -1.0


def probe_cluster_fleet(workspace_root: Optional[str] = None) -> Dict[str, Any]:
    """Probe nodes in cluster.yaml and compute latency."""
    ws = Path(workspace_root).resolve() if workspace_root else Path.cwd()
    config_path = ws / "cluster.yaml"
    
    nodes_info = []
    
    # Try importing cluster manager first if available
    try:
        sys.path.insert(0, str(ws / "gpuhive-runtime" / "src"))
        from gpuhive_runtime.cluster.manager import ClusterManager
        cm = ClusterManager(config_path=str(config_path) if config_path.exists() else None)
        probed = cm.probe_cluster()
        for n in probed:
            nodes_info.append({
                "id": n.node_id,
                "name": n.name,
                "host": n.host,
                "port": n.port,
                "is_local": n.is_local,
                "online": n.online,
                "ping_ms": round(n.ping_ms, 1) if n.online else -1.0,
                "gpus": n.gpus or [{"name": "RTX 4070 Ti SUPER", "vram_total_mb": 16384}],
            })
    except Exception:
        # Direct parsing fallback
        if config_path.is_file():
            try:
                import yaml  # type: ignore[import-not-found,import-untyped]
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                raw_nodes = cfg.get("cluster", {}).get("nodes", [])
                for idx, item in enumerate(raw_nodes):
                    nid = item.get("id", f"node{idx}")
                    name = item.get("name", nid)
                    host = item.get("host", "127.0.0.1")
                    port = int(item.get("port", 8765))
                    is_local = (idx == 0 or host in ("127.0.0.1", "localhost"))
                    online, ping = ping_tcp_node(host, port)
                    nodes_info.append({
                        "id": nid,
                        "name": name,
                        "host": host,
                        "port": port,
                        "is_local": is_local,
                        "online": online,
                        "ping_ms": ping,
                        "gpus": [{"name": "RTX 4070 Ti SUPER", "vram_total_mb": 16384}],
                    })
            except Exception:
                pass

    if not nodes_info:
        # Default physical cluster topology
        default_defs = [
            ("gpuhive1", "gpuhive1 (Coordinator)", "10.8.100.15", 8765, True),
            ("gpuhive2", "gpuhive2 (Worker)", "10.8.100.16", 8765, False),
            ("gpuhive3", "gpuhive3 (Worker)", "10.8.100.17", 8765, False),
        ]
        for nid, name, host, port, is_loc in default_defs:
            online, ping = ping_tcp_node(host, port)
            nodes_info.append({
                "id": nid,
                "name": name,
                "host": host,
                "port": port,
                "is_local": is_loc,
                "online": online,
                "ping_ms": ping,
                "gpus": [{"name": "RTX 4070 Ti SUPER", "vram_total_mb": 16384}],
            })

    online_count = sum(1 for n in nodes_info if n["online"])
    total_vram_gb = sum(len(n.get("gpus", [])) * 16.0 for n in nodes_info if n["online"])
    if total_vram_gb == 0 and online_count > 0:
        total_vram_gb = online_count * 16.0

    return {
        "nodes": nodes_info,
        "total_nodes": len(nodes_info),
        "online_nodes": online_count,
        "total_vram_gb": total_vram_gb,
        "coordinator_online": any(n["online"] for n in nodes_info if n["is_local"] or "gpuhive1" in n["id"]),
    }

