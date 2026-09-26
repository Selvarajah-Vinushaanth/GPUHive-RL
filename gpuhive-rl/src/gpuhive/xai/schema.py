"""Data structures and schemas for GPUHive Explainable AI (XAI)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


class SemanticGroup(str, Enum):
    TASK_COMPLEXITY = "task_complexity"
    DEVICE_CAPACITY = "device_capacity"
    LIVE_OCCUPANCY = "live_occupancy"
    INTERCONNECT_TOPOLOGY = "interconnect_topology"
    GLOBAL_HETEROGENEITY = "global_heterogeneity"

    @classmethod
    def display_name(cls, group: str | SemanticGroup) -> str:
        names = {
            cls.TASK_COMPLEXITY: "Task Complexity & Arithmetic Intensity",
            cls.DEVICE_CAPACITY: "Device Hardware Capacity & VRAM",
            cls.LIVE_OCCUPANCY: "Live Device Load & Occupancy",
            cls.INTERCONNECT_TOPOLOGY: "Interconnect & P2P Topology",
            cls.GLOBAL_HETEROGENEITY: "Fleet Heterogeneity & Global Context",
        }
        g = cls(group) if isinstance(group, str) else group
        return names.get(g, str(group))


@dataclass
class FeatureAttribution:
    """Attribution score for an individual input state dimension."""

    name: str
    group: SemanticGroup
    score: float
    value: float
    raw_index: int
    direction: str = "neutral"  # "pro_split", "pro_single", "pro_gpu_i", etc.

    @property
    def abs_score(self) -> float:
        return abs(self.score)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "group": self.group.value if isinstance(self.group, SemanticGroup) else str(self.group),
            "group_display": SemanticGroup.display_name(self.group),
            "score": round(self.score, 6),
            "abs_score": round(self.abs_score, 6),
            "value": round(float(self.value), 4),
            "raw_index": self.raw_index,
            "direction": self.direction,
        }


@dataclass
class GroupAttribution:
    """Aggregated attribution across a semantic feature cluster."""

    group: SemanticGroup
    score: float
    relative_pct: float
    top_features: List[FeatureAttribution] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group": self.group.value if isinstance(self.group, SemanticGroup) else str(self.group),
            "display_name": SemanticGroup.display_name(self.group),
            "score": round(self.score, 6),
            "relative_pct": round(self.relative_pct, 2),
            "top_features": [f.to_dict() for f in self.top_features],
        }


@dataclass
class CostBreakdownXAI:
    """Analytical Equation (1) cost model breakdown and overlap metrics."""

    total_ms: float
    compute_ms: float
    h2d_ms: float
    d2h_ms: float
    merge_ms: float
    sync_ms: float
    overlap_gain_ms: float
    idle_ms: float
    best_single_gpu_id: int
    best_single_gpu_ms: float
    predicted_speedup: float
    critical_device_id: int
    bottleneck_term: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_ms": round(self.total_ms, 3),
            "compute_ms": round(self.compute_ms, 3),
            "h2d_ms": round(self.h2d_ms, 3),
            "d2h_ms": round(self.d2h_ms, 3),
            "merge_ms": round(self.merge_ms, 3),
            "sync_ms": round(self.sync_ms, 3),
            "overlap_gain_ms": round(self.overlap_gain_ms, 3),
            "idle_ms": round(self.idle_ms, 3),
            "best_single_gpu_id": self.best_single_gpu_id,
            "best_single_gpu_ms": round(self.best_single_gpu_ms, 3),
            "predicted_speedup": round(self.predicted_speedup, 2),
            "critical_device_id": self.critical_device_id,
            "bottleneck_term": self.bottleneck_term,
        }


@dataclass
class CounterfactualAlternative:
    """Comparison against an alternative hypothetical configuration or baseline."""

    name: str
    description: str
    predicted_ms: float
    speedup_vs_chosen: float  # < 1.0 means chosen is faster
    selected_gpus: List[int]
    work_distribution: List[float]
    chunk_size: int
    comm_path: str
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "predicted_ms": round(self.predicted_ms, 3),
            "speedup_vs_chosen": round(self.speedup_vs_chosen, 2),
            "selected_gpus": self.selected_gpus,
            "work_distribution": [round(float(w), 3) for w in self.work_distribution],
            "chunk_size": self.chunk_size,
            "comm_path": self.comm_path,
            "rationale": self.rationale,
        }


@dataclass
class XAIReport:
    """Complete Explainable AI diagnosis report for a scheduling decision."""

    task_name: str
    task_kind: str
    decision_summary: Dict[str, Any]
    executive_summary: str
    top_positive_drivers: List[FeatureAttribution]
    top_negative_drivers: List[FeatureAttribution]
    group_importances: List[GroupAttribution]
    cost_physics: CostBreakdownXAI
    counterfactuals: List[CounterfactualAlternative]
    gate1_audit: Dict[str, Any]

    @property
    def selected_gpus(self) -> List[int]:
        return self.decision_summary.get("selected_gpus", [])

    @property
    def work_distribution(self) -> List[float]:
        wd = self.decision_summary.get("work_distribution", [])
        if isinstance(wd, dict):
            return [float(v) for v in wd.values()]
        if isinstance(wd, (list, tuple, np.ndarray)):
            return [float(v) for v in wd]
        return []

    @property
    def chunk_size(self) -> int:
        return self.decision_summary.get("chunk_size", 1)

    @property
    def comm_path(self) -> str:
        cp = self.decision_summary.get("comm_path", "none")
        return cp.value if hasattr(cp, "value") else str(cp)

    def summary(self, color: bool = True) -> str:
        """Render a clean, formatted ASCII/ANSI diagnostic summary."""
        c_cyan = "\033[36m" if color else ""
        c_green = "\033[32m" if color else ""
        c_yellow = "\033[33m" if color else ""
        c_bold = "\033[1m" if color else ""
        c_reset = "\033[0m" if color else ""

        wd_repr = [round(float(w), 3) for w in self.work_distribution]
        lines = [
            f"{c_bold}=================================================================={c_reset}",
            f"{c_bold}{c_cyan} GPUHive Explainable AI (XAI) Decision Diagnostic{c_reset}",
            f"{c_bold}=================================================================={c_reset}",
            f"{c_bold}Task:{c_reset} {self.task_name} ({self.task_kind})",
            f"{c_bold}Chosen Action:{c_reset} GPUs={self.selected_gpus}, Split={wd_repr}, Chunk(k)={self.chunk_size}, Comm={self.comm_path}",
            "",
            f"{c_bold}[1] Executive Rationale:{c_reset}",
            f"  {self.executive_summary}",
            "",
            f"{c_bold}[2] Primary Driving Factors (Gradient Saliency):{c_reset}",
        ]

        for i, f in enumerate(self.top_positive_drivers[:4], 1):
            bar = "█" * int(min(20, max(1, f.abs_score * 40)))
            lines.append(f"  {i}. {f.name:<32} {c_green}+{f.score:+.4f}{c_reset} [{bar}] ({f.group.value})")

        if self.top_negative_drivers:
            lines.append(f"\n  Counter-influencing features:")
            for i, f in enumerate(self.top_negative_drivers[:3], 1):
                bar = "░" * int(min(20, max(1, f.abs_score * 40)))
                lines.append(f"  {i}. {f.name:<32} {c_yellow}{f.score:+.4f}{c_reset} [{bar}] ({f.group.value})")

        lines += [
            "",
            f"{c_bold}[3] Cost-Model Physics Decomposition (Eq. 1):{c_reset}",
            f"  - Total Predicted Time    : {self.cost_physics.total_ms:.3f} ms",
            f"  - Compute / H2D / D2H     : {self.cost_physics.compute_ms:.2f} ms / {self.cost_physics.h2d_ms:.2f} ms / {self.cost_physics.d2h_ms:.2f} ms",
            f"  - Merge / Sync Overheads  : {self.cost_physics.merge_ms:.2f} ms / {self.cost_physics.sync_ms:.2f} ms",
            f"  - Pipelining Overlap Gain : {c_green}{self.cost_physics.overlap_gain_ms:.2f} ms saved{c_reset} (k={self.chunk_size})",
            f"  - Workload Imbalance Idle : {self.cost_physics.idle_ms:.2f} ms",
            f"  - Best Single GPU (GPU{self.cost_physics.best_single_gpu_id}) : {self.cost_physics.best_single_gpu_ms:.2f} ms -> {c_bold}{c_green}{self.cost_physics.predicted_speedup:.2f}x speedup{c_reset}",
            f"  - Bottleneck Driver       : {self.cost_physics.bottleneck_term} on GPU{self.cost_physics.critical_device_id}",
            "",
            f"{c_bold}[4] Counterfactuals vs Alternative Baselines:{c_reset}",
        ]

        for cf in self.counterfactuals[:4]:
            speedup_badge = f"{cf.speedup_vs_chosen:.2f}x slower" if cf.speedup_vs_chosen > 1.0 else "chosen is faster"
            lines.append(f"  * {cf.name:<22} : {cf.predicted_ms:6.2f} ms ({speedup_badge}) - {cf.rationale}")

        if self.gate1_audit.get("reasons"):
            lines += [
                "",
                f"{c_bold}[5] Gate 1 Feasibility Mask Audit:{c_reset}",
            ]
            for dev_k, reason in self.gate1_audit["reasons"].items():
                lines.append(f"  - {dev_k}: {reason}")

        lines.append(f"{c_bold}=================================================================={c_reset}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "task_kind": self.task_kind,
            "decision_summary": self.decision_summary,
            "executive_summary": self.executive_summary,
            "top_positive_drivers": [f.to_dict() for f in self.top_positive_drivers],
            "top_negative_drivers": [f.to_dict() for f in self.top_negative_drivers],
            "group_importances": [g.to_dict() for g in self.group_importances],
            "cost_physics": self.cost_physics.to_dict(),
            "counterfactuals": [cf.to_dict() for cf in self.counterfactuals],
            "gate1_audit": self.gate1_audit,
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), indent=indent)
