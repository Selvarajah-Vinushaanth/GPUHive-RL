"""Decision logging -- workflow step 12.

    "Measured times, transfer volumes, idle times and any failures are recorded
    by updating the throughput history immediately, and available for periodic
    offline retraining without ever exploring on the user's critical path."

Two consumers, and keeping them in one log rather than two is deliberate:

* the **throughput history** that feeds back into the state as
  ``theta_hat_i(kernel)``, updated immediately so the next decision benefits;
* the **retraining corpus**, so the policy can track drift in the workload mix
  without an exploring policy ever running in production.

Because the log contains the decision, the state and the outcome, it is also a
replay format: a decision can be re-validated, re-executed or re-scored offline,
which is what makes a production incident diagnosable rather than merely
reported.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Deque, Iterable, Iterator, Mapping

import numpy as np

from gpuhive.core import DecisionParams, ExecutionMetrics, SystemState, get_logger

log = get_logger("gpuhive.runtime.log")


@dataclass
class LoggedDecision:
    """One task's full record: what was seen, decided, and measured."""

    timestamp: float
    task: str
    kernel_class: str
    work: float
    data_bytes: int
    params: dict
    metrics: dict
    validated: bool
    fallback_reason: str
    cache_hit: bool
    codegen_fell_back: bool
    policy_version: str
    machine: str
    device_state: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LoggedDecision":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


class DecisionLog:
    """Bounded in-memory log with optional append-only persistence.

    Bounded because a long-running service must not grow without limit, and
    append-only on disk because the file is evidence: rewriting it would make a
    post-hoc analysis unfalsifiable.
    """

    def __init__(
        self,
        capacity: int = 10_000,
        path: str | Path | None = None,
        *,
        history_halflife: int = 32,
    ):
        self.capacity = int(capacity)
        self.path = Path(path) if path else None
        self._entries: Deque[LoggedDecision] = deque(maxlen=self.capacity)
        self._lock = threading.Lock()
        self._handle = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self.path, "a", buffering=1)
        # Exponential moving average of achieved throughput, per
        # (device, kernel class).  Exponential rather than a plain mean because
        # the quantity genuinely drifts -- a driver update or a co-tenant changes
        # it -- and an all-time average would take as long to forget a stale
        # value as it took to learn it.
        self.alpha = 2.0 / (max(1, int(history_halflife)) + 1)
        self._throughput: dict[tuple[int, str], float] = {}
        self._counts: dict[tuple[int, str], int] = defaultdict(int)

    # ------------------------------------------------------------- recording
    def record(
        self,
        state: SystemState,
        params: DecisionParams,
        metrics: ExecutionMetrics,
        *,
        validated: bool = True,
        fallback_reason: str = "",
        codegen_fell_back: bool = False,
        machine: str = "",
    ) -> LoggedDecision:
        entry = LoggedDecision(
            timestamp=time.time(),
            task=state.task.name,
            kernel_class=state.task.kernel_class.value,
            work=float(state.task.work),
            data_bytes=int(state.task.data_bytes),
            params=params.to_dict(),
            metrics=metrics.to_dict(),
            validated=validated,
            fallback_reason=fallback_reason,
            cache_hit=bool(metrics.cache_hit),
            codegen_fell_back=bool(codegen_fell_back),
            policy_version=params.policy_version,
            machine=machine,
            device_state=[
                {
                    "index": d.index, "utilisation": d.utilisation,
                    "free_mem_bytes": d.free_mem_bytes,
                    "temperature_c": d.temperature_c,
                }
                for d in state.devices
            ],
        )
        with self._lock:
            self._entries.append(entry)
            if self._handle is not None:
                self._handle.write(json.dumps(entry.to_dict()) + "\n")
        self._update_throughput(state, params, metrics)
        return entry

    def _update_throughput(
        self, state: SystemState, params: DecisionParams, metrics: ExecutionMetrics
    ) -> None:
        """Immediate feedback into ``theta_hat_i(kernel)`` (workflow step 12).

        Only single-device executions update the estimate.  In a multi-device run
        each device's busy time includes its share of transfer and synchronisation,
        so dividing its assigned work by that time would systematically
        *understate* its throughput -- and the understatement would be larger for
        devices given smaller shares, which is exactly the wrong bias.
        """
        if metrics.failed or not params.is_single_device:
            return
        if metrics.compute_ms <= 0 and metrics.total_ms <= 0:
            return
        elapsed_s = (metrics.compute_ms or metrics.total_ms) / 1000.0
        achieved = state.task.work / max(1e-9, elapsed_s)
        key = (params.selected_gpus[0], state.task.kernel_class.value)
        previous = self._throughput.get(key)
        self._throughput[key] = (
            achieved if previous is None
            else (1 - self.alpha) * previous + self.alpha * achieved
        )
        self._counts[key] += 1

    # ------------------------------------------------------------- accessors
    def throughput_table(self) -> dict[str, dict[str, float]]:
        """In the form ``GPUMonitor.apply_characterisation`` expects."""
        table: dict[str, dict[str, float]] = defaultdict(dict)
        for (device, kernel_class), value in self._throughput.items():
            table[str(device)][kernel_class] = value
        for entry in table.values():
            if entry:
                entry.setdefault("default", float(np.mean(list(entry.values()))))
        return dict(table)

    def confidence(self, device: int, kernel_class: str) -> float:
        """How much history backs this estimate, in [0, 1].

        Fed into the state as ``history_conf`` so the policy can be more
        conservative on a task region it has never seen -- which is what makes
        "the framework has no experience here" an input to the decision rather
        than an invisible source of error.
        """
        count = self._counts.get((device, kernel_class), 0)
        return float(min(1.0, count / 16.0))

    def mean_confidence(self, kernel_class: str) -> float:
        counts = [
            self.confidence(d, k) for (d, k) in self._counts if k == kernel_class
        ]
        return float(np.mean(counts)) if counts else 0.0

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[LoggedDecision]:
        return iter(list(self._entries))

    def recent(self, n: int = 50) -> list[LoggedDecision]:
        return list(self._entries)[-n:]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"entries": [e.to_dict() for e in self._entries],
             "throughput": {f"{d}|{k}": v for (d, k), v in self._throughput.items()}},
            indent=1,
        ))
        return path

    @classmethod
    def load(cls, path: str | Path, **kwargs) -> "DecisionLog":
        payload = json.loads(Path(path).read_text())
        out = cls(**kwargs)
        for row in payload.get("entries", []):
            out._entries.append(LoggedDecision.from_dict(row))
        for key, value in payload.get("throughput", {}).items():
            device, kernel_class = key.split("|", 1)
            out._throughput[(int(device), kernel_class)] = float(value)
        return out

    def retraining_corpus(self) -> list[dict]:
        """Records shaped for offline retraining (Sec. 3.4.2)."""
        return [
            {
                "task": e.task, "kernel_class": e.kernel_class,
                "params": e.params, "metrics": e.metrics,
                "device_state": e.device_state, "timestamp": e.timestamp,
            }
            for e in self._entries if not e.metrics.get("failed")
        ]

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
