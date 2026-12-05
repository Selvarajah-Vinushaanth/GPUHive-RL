"""
GPUHive Cluster Manager: Discovers network nodes, queries remote NVML telemetry, and models multi-node topology.
"""

from __future__ import annotations

import os
import time
import json
import socket
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np


@dataclass
class ClusterNode:
    """Represents a physical machine node in the GPU fleet."""
    node_id: int
    name: str
    host: str
    port: int = 8765
    is_local: bool = False
    gpus: List[Dict[str, Any]] = field(default_factory=list)
    ping_ms: float = 0.0
    # Effective cross-node transfer bandwidth in GB/s (~0.115 GB/s for 1 GbE LAN)
    network_gbps: float = field(default_factory=lambda: float(os.environ.get("GPUHIVE_NET_GBPS", "0.115")))
    online: bool = False
    last_seen: float = 0.0
    transport: str = "quic"

    @property
    def url(self) -> str:
        from gpuhive_runtime.config import get_active_transport
        scheme = "quic" if get_active_transport() == "quic" else "http"
        return f"{scheme}://{self.host}:{self.port}"


class ClusterManager:
    """Discovers, monitors, and constructs the unified multi-node topology graph."""

    def __init__(self, config_path: Optional[str | Path] = None, probe_ttl_s: float = 2.0):
        self.nodes: List[ClusterNode] = []
        self.probe_ttl_s: float = float(probe_ttl_s)
        self._last_probe_ts: float = 0.0
        self._load_config(config_path)

    def invalidate_cache(self) -> None:
        """Forces the next probe_cluster() call to query all nodes immediately."""
        self._last_probe_ts = 0.0

    @classmethod
    def _is_host_local(cls, host: str) -> bool:
        """Determines if the given host address corresponds to the local machine."""
        if host in ["127.0.0.1", "localhost", "0.0.0.0", "::1"]:
            return True
        try:
            h_clean = host.strip().lower()
            my_hostname = socket.gethostname().lower()
            if h_clean == my_hostname or h_clean.split(".")[0] == my_hostname.split(".")[0]:
                return True
            local_ips = {"127.0.0.1", "0.0.0.0"}
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect(("8.8.8.8", 80))
                local_ips.add(s.getsockname()[0])
                s.close()
            except Exception:
                pass
            try:
                for info in socket.getaddrinfo(my_hostname, None):
                    local_ips.add(info[4][0])
            except Exception:
                pass
            return h_clean in local_ips
        except Exception:
            return False

    def _load_config(self, config_path: Optional[str | Path] = None) -> None:
        """Loads cluster nodes from YAML, environment variable GPUHIVE_NODES, or default localhost."""
        from gpuhive_runtime.config import settings

        # 1. Check environment variable GPUHIVE_NODES or settings.nodes
        env_nodes = os.environ.get("GPUHIVE_NODES", settings.nodes)
        if env_nodes:
            parts = [p.strip() for p in env_nodes.split(",") if p.strip()]
            parsed_hosts = []
            for p in parts:
                if ":" in p:
                    h, port_str = p.split(":", 1)
                    parsed_hosts.append((h, int(port_str)))
                else:
                    parsed_hosts.append((p, settings.worker_port))
            has_local = any(self._is_host_local(h) for h, _ in parsed_hosts)
            for idx, (h, port) in enumerate(parsed_hosts):
                is_loc = self._is_host_local(h) if has_local else (idx == 0)
                self.nodes.append(
                    ClusterNode(node_id=idx, name=f"gpuhive{idx+1}", host=h, port=port, is_local=is_loc)
                )
            return

        # 2. Check cluster.yaml file (or path configured in settings / GPUHIVE_CLUSTER_CONFIG)
        repo_root = None
        cur = Path(__file__).resolve()
        for parent in cur.parents:
            if (parent / "gpuhive-runtime").exists() or (parent / "gpuhive-rl").exists():
                repo_root = parent
                break

        cfg_from_settings = Path(settings.cluster_config) if settings.cluster_config else None
        paths_to_check = [
            Path(config_path) if config_path else None,
            cfg_from_settings if (cfg_from_settings and cfg_from_settings.is_absolute()) else None,
            (repo_root / cfg_from_settings) if (repo_root and cfg_from_settings) else None,
            Path.cwd() / "cluster.yaml",
            Path("cluster.yaml"),
            (repo_root / "cluster.yaml") if repo_root else None,
            Path.home() / "fyp-ag" / "cluster.yaml",
            Path("/home/cse_g1/fyp-ag/cluster.yaml"),
            # Fallback check for cluster.yaml.example if present in user workspace
            (repo_root / "cluster.yaml.example") if repo_root else None,
            Path.cwd() / "cluster.yaml.example",
        ]
        found_cfg = None
        for p in paths_to_check:
            if p and p.exists() and p.is_file():
                found_cfg = p
                break

        if found_cfg:
            try:
                text = found_cfg.read_text()
                data = self._parse_yaml_or_json(text)
                parsed_nodes = data.get("nodes", [])
                if parsed_nodes:
                    has_local = any(self._is_host_local(str(n.get("host", ""))) for n in parsed_nodes)
                    for idx, n in enumerate(parsed_nodes):
                        h = str(n.get("host", "127.0.0.1"))
                        if has_local:
                            is_loc = self._is_host_local(h)
                        else:
                            is_loc = bool(n.get("is_local", idx == 0))
                        self.nodes.append(
                            ClusterNode(
                                node_id=int(n.get("id", idx)),
                                name=str(n.get("name", f"gpuhive{idx+1}")),
                                host=h,
                                port=int(n.get("port", 8765)),
                                is_local=is_loc,
                            )
                        )
                    return
            except Exception as e:
                pass

        # 3. Default: single local node
        self.nodes = [
            ClusterNode(node_id=0, name="local_node", host="127.0.0.1", port=8765, is_local=True)
        ]

    @staticmethod
    def _parse_yaml_or_json(text: str) -> Dict[str, Any]:
        """Parses YAML or JSON, falling back to a lightweight built-in YAML parser if PyYAML is not installed."""
        try:
            import yaml
            return yaml.safe_load(text) or {}
        except Exception:
            pass

        try:
            return json.loads(text)
        except Exception:
            pass

        # Zero-dependency parser for standard cluster.yaml structure
        nodes = []
        cur_node = None
        in_nodes = False
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("nodes:"):
                in_nodes = True
                continue
            if in_nodes:
                if not raw_line.startswith(" ") and not raw_line.startswith("\t") and ":" in line:
                    in_nodes = False
                    continue
                if line.startswith("- "):
                    if cur_node is not None:
                        nodes.append(cur_node)
                    cur_node = {}
                    line = line[2:].strip()
                if ":" in line and cur_node is not None:
                    k, v = line.split(":", 1)
                    k = k.strip()
                    v = v.split("#")[0].strip().strip('"').strip("'")
                    if v.lower() == "true":
                        val = True
                    elif v.lower() == "false":
                        val = False
                    elif v.isdigit():
                        val = int(v)
                    else:
                        try:
                            val = float(v)
                        except ValueError:
                            val = v
                    cur_node[k] = val
        if cur_node is not None:
            nodes.append(cur_node)
        return {"nodes": nodes}

    def is_multi_node(self) -> bool:
        """Returns True if there is more than 1 registered cluster node."""
        return len(self.nodes) > 1

    def probe_cluster(self, timeout: float = 2.0, *, force: bool = False) -> List[ClusterNode]:
        """Probes all cluster nodes concurrently, measures network ping, and gathers live GPU telemetry.

        Uses a short TTL cache (``probe_ttl_s``) to avoid paying repeated ~35 ms HTTP probe RTTs
        within bursts of submissions; pass ``force=True`` or call ``invalidate_cache()`` on failover.
        """
        from concurrent.futures import ThreadPoolExecutor

        now = time.time()
        if (
            not force
            and self.probe_ttl_s > 0.0
            and self._last_probe_ts > 0.0
            and (now - self._last_probe_ts) < self.probe_ttl_s
            and any(n.online for n in self.nodes)
        ):
            return self.nodes

        def _host_cpu_fallback_device() -> Dict[str, Any]:
            """Honest local CPU simulator device descriptor using real host RAM when no GPU is present."""
            total_mb = 4096
            free_mb = 2048
            try:
                meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
                vals = {}
                for line in meminfo.splitlines():
                    if ":" in line:
                        k, rest = line.split(":", 1)
                        parts = rest.strip().split()
                        if parts and parts[0].isdigit():
                            vals[k] = int(parts[0]) // 1024  # KiB -> MiB
                if "MemTotal" in vals:
                    total_mb = max(256, vals["MemTotal"])
                if "MemAvailable" in vals:
                    free_mb = max(128, min(total_mb, vals["MemAvailable"]))
                elif "MemFree" in vals:
                    free_mb = max(128, min(total_mb, vals["MemFree"]))
            except Exception:
                pass
            used_mb = max(0, total_mb - free_mb)
            return {
                "id": 0,
                "name": "CPU Stream Simulator (No NVIDIA GPU)",
                "vram_total_mb": total_mb,
                "vram_used_mb": used_mb,
                "vram_free_mb": free_mb,
                "vram_pct": int(round((used_mb / max(1, total_mb)) * 100)),
                "utilization_pct": 0,
                "temperature_c": 0,
                "is_simulated": True,
            }

        def _probe_node(node: ClusterNode):
            if node.is_local:
                # Local telemetry via direct local GPU inspection (avoids recursive probe & duplicate GPUs)
                try:
                    from gpuhive_runtime.webui import get_local_gpu_devices

                    local_devs = get_local_gpu_devices()
                    node.gpus = local_devs if local_devs else [_host_cpu_fallback_device()]
                    node.online = True
                    node.ping_ms = 0.05
                    node.last_seen = time.time()
                except Exception:
                    node.gpus = [_host_cpu_fallback_device()]
                    node.online = True
                    node.ping_ms = 0.05
                    node.last_seen = time.time()
            else:
                from gpuhive_runtime.config import get_active_transport
                transport = get_active_transport()
                t0 = time.perf_counter()
                if transport == "quic":
                    from gpuhive_runtime.cluster.quic_transport import quic_request
                    probe_timeout = min(float(timeout), 0.75)
                    try:
                        status, _hdrs, body = quic_request(
                            host=node.host,
                            port=node.port,
                            method="GET",
                            path="/api/telemetry",
                            headers={"User-Agent": "GPUHive-Coordinator/QUIC"},
                            timeout=probe_timeout,
                        )
                        if status == 200:
                            data = json.loads(body.decode("utf-8"))
                            node.gpus = data.get("devices", [])
                            node.transport = str(data.get("transport", "quic"))
                            node.online = True
                            node.ping_ms = (time.perf_counter() - t0) * 1000.0
                            node.last_seen = time.time()
                        else:
                            node.online = False
                            node.ping_ms = 999.0
                    except Exception:
                        node.online = False
                        node.ping_ms = 999.0
                else:
                    # Remote query with TCP_NODELAY to avoid Linux Nagle/Delayed-ACK ~35 ms stalls
                    import http.client
                    conn = None
                    try:
                        conn = http.client.HTTPConnection(node.host, node.port, timeout=timeout)
                        conn.connect()
                        if conn.sock is not None:
                            try:
                                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                            except OSError:
                                pass
                        conn.request("GET", "/api/telemetry", headers={"User-Agent": "GPUHive-Coordinator/TCP", "Connection": "close"})
                        resp = conn.getresponse()
                        if resp.status == 200:
                            data = json.loads(resp.read().decode("utf-8"))
                            node.gpus = data.get("devices", [])
                            node.transport = str(data.get("transport", "tcp"))
                            node.online = True
                            node.ping_ms = (time.perf_counter() - t0) * 1000.0
                            node.last_seen = time.time()
                        else:
                            node.online = False
                            node.ping_ms = 999.0
                    except Exception:
                        node.online = False
                        node.ping_ms = 999.0
                    finally:
                        if conn is not None:
                            try:
                                conn.close()
                            except Exception:
                                pass

        if self.nodes:
            with ThreadPoolExecutor(max_workers=max(1, len(self.nodes))) as executor:
                list(executor.map(_probe_node, self.nodes))

        self._last_probe_ts = time.time()
        return self.nodes

    def build_system_snapshot(self, *, force_probe: bool = False) -> Any:
        """
        Assembles a unified SystemSnapshot across all available cluster nodes for Plane 1 RL scheduler.
        """
        from gpuhive.core import DeviceState, SystemSnapshot, InterconnectMatrix, DeviceClass
        from gpuhive.telemetry.monitor import NVMLMonitor

        self.probe_cluster(force=force_probe)
        devices: List[DeviceState] = []
        global_idx = 0

        for node in self.nodes:
            if not node.online:
                continue
            for local_i, gpu in enumerate(node.gpus):
                # Construct DeviceState representation using real profile specs where matched
                gpu_name = gpu.get("name", "NVIDIA GPU")
                profile = NVMLMonitor._match_profile(gpu_name)
                profile_vram_mb = int(getattr(profile, "total_mem_bytes", 16 * (1024**3)) // (1024 * 1024)) if profile else 16384
                vram_total = int(gpu.get("vram_total_mb", profile_vram_mb)) * (1024 * 1024)
                vram_free = int(gpu.get("vram_free_mb", int(vram_total / (1024 * 1024)))) * (1024 * 1024)
                util = float(gpu.get("utilization_pct", 0)) / 100.0
                temp = float(gpu.get("temperature_c", 35))

                dev = DeviceState(
                    index=global_idx,
                    name=gpu_name,
                    uuid=gpu.get("uuid", f"GPU-{node.name}-{local_i}"),
                    device_class=profile.device_class if profile else NVMLMonitor._infer_class(gpu_name),
                    node_id=node.node_id,
                    local_index=local_i,
                    sm_count=int(gpu.get("sm_count", profile.sm_count if profile else 64)),
                    clock_mhz=float(gpu.get("clock_mhz", profile.clock_mhz if profile else 2000.0)),
                    total_mem_bytes=vram_total,
                    free_mem_bytes=vram_free,
                    utilisation=util,
                    temperature_c=temp,
                    peak_tflops=float(gpu.get("peak_tflops", profile.peak_tflops_fp32 if profile else 35.0)),
                    mem_bandwidth_gbps=float(gpu.get("mem_bandwidth_gbps", profile.mem_bandwidth_gbps if profile else 500.0)),
                    throughput_hint=profile.throughput_table() if profile else {},
                    available=True,
                    h2d_gbps=12.0 if node.is_local else node.network_gbps,
                    d2h_gbps=12.0 if node.is_local else node.network_gbps,
                )
                devices.append(dev)
                global_idx += 1

        if not devices:
            # Fallback to single virtual device
            devices.append(
                DeviceState(
                    index=0,
                    name="Default GPU",
                    node_id=0,
                    local_index=0,
                    total_mem_bytes=16 * (1024**3),
                    free_mem_bytes=15 * (1024**3),
                    available=True,
                )
            )

        n = len(devices)
        bw = np.zeros((n, n), dtype=float)
        lat = np.full((n, n), 120.0, dtype=float)  # 120 us network latency default
        p2p = np.zeros((n, n), dtype=bool)

        for i in range(n):
            for j in range(n):
                if i == j:
                    bw[i, j] = 0.0
                    lat[i, j] = 0.0
                    p2p[i, j] = False
                elif devices[i].node_id == devices[j].node_id:
                    # Same physical node: PCIe or NVLink
                    bw[i, j] = 24.0
                    lat[i, j] = 6.0
                    p2p[i, j] = True
                else:
                    # Different physical nodes: real effective network fabric bandwidth (GB/s)
                    bw[i, j] = min(devices[i].h2d_gbps, devices[j].h2d_gbps)
                    lat[i, j] = 2500.0 if bw[i, j] <= 0.5 else 250.0
                    p2p[i, j] = False

        interconnect = InterconnectMatrix(
            device_ids=tuple(range(n)),
            bandwidth=bw,
            latency_us=lat,
            p2p_capable=p2p
        )

        try:
            host_mem_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError, AttributeError):
            host_mem_bytes = 0
            try:
                with open("/proc/meminfo", "r", encoding="utf-8") as mf:
                    for line in mf:
                        if line.startswith("MemTotal:"):
                            host_mem_bytes = int(line.split()[1]) * 1024
                            break
            except Exception:
                host_mem_bytes = 0

        return SystemSnapshot(
            devices=devices,
            interconnect=interconnect,
            timestamp=time.time(),
            host_mem_bytes=host_mem_bytes,
            nodes=max(1, len({d.node_id for d in devices})),
            source="multi_node_cluster",
        )

