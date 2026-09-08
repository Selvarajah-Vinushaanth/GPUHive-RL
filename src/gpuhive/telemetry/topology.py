"""Measuring the interconnect, rather than assuming it (Sec. 3.9.1).

The proposal is explicit that "peer-to-peer availability is recorded and the
pairwise bandwidth matrix measured rather than assumed".  That matters because
Li et al. [6] show achievable bandwidth is non-uniform even inside one box, and
the whole point of letting the agent choose *which* devices participate is that a
badly connected pair costs more than its throughput is worth.

Two entry points:

* :func:`measure_interconnect` -- run real timed transfers between every ordered
  pair.  Requires CUDA; used on the server.
* :func:`estimate_interconnect` -- derive a matrix from ``nvidia-smi topo -m``
  and NVML peer queries when timed transfers are not possible, or from the
  simulator's profile links.  Explicitly marked as estimated so results never
  silently report an assumed number as a measured one.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from gpuhive.core import InterconnectMatrix, get_logger

log = get_logger("gpuhive.telemetry.topology")

#: Bandwidth attributed to each link class when only the topology is known.
#: These are conservative published figures, not measurements, and any matrix
#: built from them carries ``measured=False``.
_LINK_BANDWIDTH_GBPS = {
    "NV18": 450.0, "NV12": 300.0, "NV8": 200.0, "NV6": 150.0,
    "NV4": 100.0, "NV2": 50.0, "NV1": 25.0,
    "PIX": 12.0,     # same PCIe switch
    "PXB": 10.0,     # multiple switches
    "PHB": 8.0,      # through the host bridge
    "NODE": 6.0,     # same NUMA node, different bridges
    "SYS": 4.0,      # across NUMA / QPI
    "X": 0.0,        # self
}

_LINK_LATENCY_US = {
    "NV18": 1.5, "NV12": 1.5, "NV8": 1.8, "NV6": 2.0, "NV4": 2.2, "NV2": 2.5, "NV1": 3.0,
    "PIX": 6.0, "PXB": 8.0, "PHB": 10.0, "NODE": 14.0, "SYS": 20.0, "X": 0.0,
}


@dataclass
class TopologyProbe:
    """Result of probing the machine's interconnect.

    ``measured`` distinguishes a matrix produced by timed transfers from one
    inferred from ``nvidia-smi topo -m``.  Evaluation output labels the two
    differently, because a reported bandwidth that was never measured is not
    evidence.
    """

    matrix: InterconnectMatrix
    host_h2d_gbps: dict[int, float]
    host_d2h_gbps: dict[int, float]
    measured: bool
    method: str
    raw: dict | None = None

    def to_dict(self) -> dict:
        return {
            "matrix": self.matrix.to_dict(),
            "host_h2d_gbps": {str(k): v for k, v in self.host_h2d_gbps.items()},
            "host_d2h_gbps": {str(k): v for k, v in self.host_d2h_gbps.items()},
            "measured": self.measured,
            "method": self.method,
            "raw": self.raw,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "TopologyProbe":
        payload = json.loads(Path(path).read_text())
        return cls(
            matrix=InterconnectMatrix.from_dict(payload["matrix"]),
            host_h2d_gbps={int(k): float(v) for k, v in payload["host_h2d_gbps"].items()},
            host_d2h_gbps={int(k): float(v) for k, v in payload["host_d2h_gbps"].items()},
            measured=bool(payload["measured"]),
            method=payload.get("method", "unknown"),
            raw=payload.get("raw"),
        )


def _parse_nvidia_smi_topo(text: str) -> tuple[list[int], list[list[str]]]:
    """Parse the matrix printed by ``nvidia-smi topo -m``."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header_idx = next(
        (i for i, ln in enumerate(lines) if re.match(r"^\s*GPU\d+\s", ln)), None
    )
    if header_idx is None:
        raise ValueError("no GPU rows in nvidia-smi topo output")
    rows: list[list[str]] = []
    ids: list[int] = []
    for line in lines[header_idx:]:
        match = re.match(r"^\s*GPU(\d+)\s+(.*)$", line)
        if not match:
            break
        ids.append(int(match.group(1)))
        tokens = match.group(2).split()
        entries = [t for t in tokens if t in _LINK_BANDWIDTH_GBPS or t.startswith("NV")]
        rows.append(entries[: len(ids) + 32])
    n = len(ids)
    trimmed = [r[:n] for r in rows]
    if any(len(r) != n for r in trimmed):
        raise ValueError(f"ragged topology matrix: {[len(r) for r in trimmed]}")
    return ids, trimmed


def estimate_interconnect(
    device_ids: Sequence[int], *, default_gbps: float = 8.0
) -> InterconnectMatrix:
    """Best-effort matrix from ``nvidia-smi topo -m``, or a uniform fallback.

    Never claims to be measured.  Prefer :func:`measure_interconnect` on any
    machine where the evaluation will actually be run.
    """
    ids = [int(d) for d in device_ids]
    n = len(ids)
    if n == 1:
        return InterconnectMatrix(device_ids=tuple(ids), bandwidth=np.zeros((1, 1)))

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "topo", "-m"],
                capture_output=True, text=True, timeout=20, check=True,
            ).stdout
            topo_ids, rows = _parse_nvidia_smi_topo(out)
            pos = {gid: i for i, gid in enumerate(topo_ids)}
            bw = np.zeros((n, n))
            lat = np.zeros((n, n))
            for i, a in enumerate(ids):
                for j, b in enumerate(ids):
                    if a == b:
                        continue
                    token = rows[pos[a]][pos[b]] if a in pos and b in pos else "SYS"
                    key = token if token in _LINK_BANDWIDTH_GBPS else (
                        "NV1" if token.startswith("NV") else "SYS"
                    )
                    bw[i, j] = _LINK_BANDWIDTH_GBPS[key]
                    lat[i, j] = _LINK_LATENCY_US[key]
            log.info("interconnect estimated from nvidia-smi topo -m (not measured)")
            return InterconnectMatrix(
                device_ids=tuple(ids), bandwidth=bw, latency_us=lat
            )
        except Exception as exc:
            log.debug("nvidia-smi topo parse failed (%s); using uniform estimate", exc)

    return InterconnectMatrix.uniform(ids, default_gbps)


def measure_interconnect(
    device_ids: Sequence[int],
    *,
    payload_mb: int = 128,
    repeats: int = 5,
    backend=None,
) -> TopologyProbe:
    """Time real transfers between every ordered device pair.

    Requires a CUDA-capable execution backend; on a host without one this raises
    and the caller should fall back to :func:`estimate_interconnect`.  The probe
    also measures host-to-device and device-to-host bandwidth per device, which
    is the ``beta_0i`` term of Eq. (1) and is what decides whether recruiting a
    fourth device is worth its input transfer.
    """
    ids = [int(d) for d in device_ids]
    if backend is None:
        from gpuhive.exec import open_backend

        backend = open_backend("cuda")
    if not getattr(backend, "supports_transfer_probe", False):
        raise RuntimeError(
            f"backend {backend.name!r} cannot time device transfers; "
            "use estimate_interconnect() instead"
        )

    n = len(ids)
    bw = np.zeros((n, n))
    lat = np.zeros((n, n))
    p2p = np.zeros((n, n), dtype=bool)
    nbytes = int(payload_mb) * (1 << 20)

    h2d: dict[int, float] = {}
    d2h: dict[int, float] = {}
    for i, dev in enumerate(ids):
        h2d[dev] = backend.measure_host_bandwidth(dev, nbytes, repeats, direction="h2d")
        d2h[dev] = backend.measure_host_bandwidth(dev, nbytes, repeats, direction="d2h")

    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if a == b:
                continue
            can = backend.can_access_peer(a, b)
            p2p[i, j] = can
            gbps, latency = backend.measure_peer_bandwidth(a, b, nbytes, repeats)
            bw[i, j] = gbps
            lat[i, j] = latency
            log.debug("GPU%d -> GPU%d: %.1f GB/s (p2p=%s)", a, b, gbps, can)

    matrix = InterconnectMatrix(
        device_ids=tuple(ids), bandwidth=bw, latency_us=lat, p2p_capable=p2p
    )
    return TopologyProbe(
        matrix=matrix,
        host_h2d_gbps=h2d,
        host_d2h_gbps=d2h,
        measured=True,
        method=f"timed-transfer/{payload_mb}MB x{repeats}",
    )


def probe_or_estimate(
    device_ids: Sequence[int], *, payload_mb: int = 128, repeats: int = 5
) -> TopologyProbe:
    """Measure if possible, estimate if not, and say which happened."""
    try:
        return measure_interconnect(device_ids, payload_mb=payload_mb, repeats=repeats)
    except Exception as exc:
        log.warning("interconnect not measured (%s); estimating from topology", exc)
        matrix = estimate_interconnect(device_ids)
        return TopologyProbe(
            matrix=matrix,
            host_h2d_gbps={int(d): 12.0 for d in device_ids},
            host_d2h_gbps={int(d): 12.0 for d in device_ids},
            measured=False,
            method="nvidia-smi-topo-or-uniform",
        )
