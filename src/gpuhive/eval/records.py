"""Storage for evaluation results.

One flat record per (policy, task, condition, repetition).  Flat on purpose: the
analysis needs to group by any subset of those keys -- by policy for the headline
table, by workload class for the per-class breakdown, by size regime for the
crossover analysis, by load level for the adaptation claim -- and a nested
structure would privilege one grouping over the others.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from gpuhive.core import DecisionParams, ExecutionMetrics, get_logger

log = get_logger("gpuhive.eval.records")


@dataclass
class ExecutionRecord:
    """One measured execution under one policy."""

    policy: str
    task: str
    kernel_class: str
    size_regime: str
    machine: str
    backend: str
    load_level: float
    repetition: int

    total_ms: float
    baseline_single_ms: float
    speedup: float
    utilisation: float
    load_imbalance: float
    idle_ms: float
    comm_fraction: float
    n_devices: int
    selected_gpus: list[int]
    shares: list[float]
    execution_mode: str
    comm_path: str
    chunk_size: int

    decision_ms: float = 0.0
    codegen_ms: float = 0.0
    validation_ms: float = 0.0
    cache_hit: bool = False
    fallback_used: bool = False
    validated: bool = True
    failed: bool = False
    oom: bool = False
    correct: bool | None = None
    error: str = ""
    config_hash: str = ""
    measured: bool = False
    #: Filled in by the optimality study.
    optimum_ms: float = float("nan")
    seed: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def optimality_gap(self) -> float:
        """Fraction slower than the measured optimum; NaN when unknown."""
        if not np.isfinite(self.optimum_ms) or self.optimum_ms <= 0 or self.failed:
            return float("nan")
        return float(self.total_ms / self.optimum_ms - 1.0)

    @property
    def is_single_device(self) -> bool:
        return self.n_devices == 1

    @classmethod
    def build(
        cls,
        *,
        policy: str,
        task,
        params: DecisionParams,
        metrics: ExecutionMetrics,
        machine: str,
        load_level: float,
        repetition: int,
        size_regime: str = "",
        validated: bool = True,
        measured: bool = False,
        seed: int = 0,
    ) -> "ExecutionRecord":
        return cls(
            policy=policy,
            task=task.name,
            kernel_class=task.kind.value,
            size_regime=size_regime,
            machine=machine,
            backend=metrics.backend,
            load_level=float(load_level),
            repetition=int(repetition),
            total_ms=float(metrics.total_ms),
            baseline_single_ms=float(metrics.baseline_single_ms),
            speedup=float(metrics.speedup),
            utilisation=float(metrics.utilisation),
            load_imbalance=float(metrics.load_imbalance),
            idle_ms=float(metrics.idle_ms),
            comm_fraction=float(metrics.comm_fraction),
            n_devices=params.n_devices,
            selected_gpus=list(params.selected_gpus),
            shares=[round(float(s), 5) for s in params.shares],
            execution_mode=params.execution_mode.value,
            comm_path=params.comm_path.value,
            chunk_size=params.chunk_size,
            decision_ms=float(params.decision_latency_ms),
            codegen_ms=float(metrics.codegen_ms),
            validation_ms=float(metrics.validation_ms),
            cache_hit=bool(metrics.cache_hit),
            fallback_used=bool(params.fallback_used or metrics.fallback_used),
            validated=bool(validated),
            failed=bool(metrics.failed),
            oom=bool(metrics.oom),
            correct=metrics.correct,
            error=metrics.error,
            config_hash=params.config_hash,
            measured=bool(measured),
            seed=int(seed),
        )

    def to_dict(self) -> dict:
        out = asdict(self)
        out["optimality_gap"] = self.optimality_gap
        return out


class ResultSet:
    """A collection of records with the grouping and filtering the analysis needs."""

    def __init__(self, records: Iterable[ExecutionRecord] = ()):
        self.records: list[ExecutionRecord] = list(records)
        self.metadata: dict[str, Any] = {}

    # ------------------------------------------------------------ container
    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[ExecutionRecord]:
        return iter(self.records)

    def add(self, record: ExecutionRecord) -> None:
        self.records.append(record)

    def extend(self, records: Iterable[ExecutionRecord]) -> None:
        self.records.extend(records)

    # ------------------------------------------------------------- querying
    def filter(self, **criteria) -> "ResultSet":
        """Select records matching every criterion.

        A criterion may be a value or a callable predicate, so both
        ``filter(policy="rl")`` and ``filter(total_ms=lambda v: v < 10)`` work.
        """
        def matches(record: ExecutionRecord) -> bool:
            for key, wanted in criteria.items():
                value = getattr(record, key, None)
                if callable(wanted):
                    if not wanted(value):
                        return False
                elif isinstance(wanted, (list, tuple, set)):
                    if value not in wanted:
                        return False
                elif value != wanted:
                    return False
            return True

        out = ResultSet(r for r in self.records if matches(r))
        out.metadata = dict(self.metadata)
        return out

    def group_by(self, *keys: str) -> dict[tuple, "ResultSet"]:
        groups: dict[tuple, list[ExecutionRecord]] = {}
        for record in self.records:
            key = tuple(getattr(record, k, None) for k in keys)
            groups.setdefault(key, []).append(record)
        return {k: ResultSet(v) for k, v in groups.items()}

    def values(self, field_name: str, *, finite_only: bool = True) -> np.ndarray:
        raw = [getattr(r, field_name, float("nan")) for r in self.records]
        if field_name == "optimality_gap":
            raw = [r.optimality_gap for r in self.records]
        arr = np.asarray(raw, dtype=float)
        return arr[np.isfinite(arr)] if finite_only else arr

    @property
    def policies(self) -> list[str]:
        return sorted({r.policy for r in self.records})

    @property
    def tasks(self) -> list[str]:
        return sorted({r.task for r in self.records})

    @property
    def kernel_classes(self) -> list[str]:
        return sorted({r.kernel_class for r in self.records})

    def successful(self) -> "ResultSet":
        return self.filter(failed=False)

    def paired(self, policy_a: str, policy_b: str, field_name: str = "total_ms"):
        """Values for two policies aligned on (task, load, repetition, seed).

        Alignment is what makes the paired test valid.  Comparing unaligned
        samples would fold the between-task variance -- which is orders of
        magnitude larger than the between-policy effect -- into the comparison
        and would make almost nothing significant.
        """
        def key(record: ExecutionRecord):
            return (record.task, record.load_level, record.repetition, record.seed)

        index_a = {key(r): r for r in self.records if r.policy == policy_a}
        index_b = {key(r): r for r in self.records if r.policy == policy_b}
        shared = sorted(set(index_a) & set(index_b))
        a, b = [], []
        for k in shared:
            ra, rb = index_a[k], index_b[k]
            va = ra.optimality_gap if field_name == "optimality_gap" else getattr(ra, field_name)
            vb = rb.optimality_gap if field_name == "optimality_gap" else getattr(rb, field_name)
            if np.isfinite(va) and np.isfinite(vb):
                a.append(float(va))
                b.append(float(vb))
        return np.asarray(a), np.asarray(b)

    # -------------------------------------------------------- serialisation
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": {**self.metadata, "saved_at": time.time(), "n": len(self.records)},
            "records": [r.to_dict() for r in self.records],
        }
        path.write_text(json.dumps(payload, indent=1))
        log.info("wrote %d records to %s", len(self.records), path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ResultSet":
        payload = json.loads(Path(path).read_text())
        known = {f for f in ExecutionRecord.__dataclass_fields__}
        out = cls(
            ExecutionRecord(**{k: v for k, v in row.items() if k in known})
            for row in payload["records"]
        )
        out.metadata = payload.get("metadata", {})
        return out

    def to_csv(self, path: str | Path) -> Path:
        """CSV export, for the thesis's own plotting."""
        import csv

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.records:
            path.write_text("")
            return path
        rows = [r.to_dict() for r in self.records]
        for row in rows:
            row["selected_gpus"] = " ".join(str(g) for g in row["selected_gpus"])
            row["shares"] = " ".join(f"{s:.5f}" for s in row["shares"])
            row.pop("extra", None)
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path
