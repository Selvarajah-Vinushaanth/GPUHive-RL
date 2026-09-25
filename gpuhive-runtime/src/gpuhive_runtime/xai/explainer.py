"""
GPUHive Explainable AI (XAI) - DecisionExplainer and Contract Interface.

Synthesizes feature attributions, contrastive alternatives, confidence bounds,
hardware bottleneck classification, and optional LLM executive narrative.
"""

from __future__ import annotations

import os
import json
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional

from gpuhive_runtime.xai.attribution import FeatureAttributor
from gpuhive_runtime.xai.counterfactual import CounterfactualEngine


@dataclass
class XAIExplanation:
    """Complete explainable AI contract for one GPUHive scheduling decision."""
    summary: str
    confidence_score: float
    primary_driver: str
    bottleneck_type: str
    attributions: List[Dict[str, Any]] = field(default_factory=list)
    counterfactuals: List[Dict[str, Any]] = field(default_factory=list)
    policy_metadata: Dict[str, Any] = field(default_factory=dict)
    hardware_context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DecisionExplainer:
    """Master XAI engine synthesizing interpretability insights for GPUHive scheduling."""

    def __init__(self):
        self.attributor = FeatureAttributor()
        self.counterfactual_engine = CounterfactualEngine()

    def explain(
        self,
        decision: Optional[Dict[str, Any]] = None,
        task_info: Optional[Dict[str, Any]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        baselines: Optional[Dict[str, Any]] = None,
        use_llm: bool = False,
    ) -> XAIExplanation:
        decision = decision or {}
        task_info = task_info or {}
        telemetry = telemetry or {}
        metrics = metrics or {}
        baselines = baselines or {}

        attributions = self.attributor.compute_attributions(
            decision=decision,
            task_info=task_info,
            telemetry=telemetry,
            metrics=metrics,
        )

        counterfactuals = self.counterfactual_engine.evaluate_counterfactuals(
            decision=decision,
            task_info=task_info,
            metrics=metrics,
            baselines=baselines,
        )

        t_exec = float(metrics.get("t_exec_ms", 1.0))
        t_comm = float(metrics.get("t_comm_ms", 0.0))
        t_total = float(metrics.get("t_total_ms", t_exec + t_comm))

        if t_comm > 0.45 * t_total:
            bottleneck = "Interconnect / Transfer Bound"
        elif t_exec > 0.8 * t_total:
            bottleneck = "Compute / CUDA Core Bound"
        else:
            bottleneck = "Balanced (Compute & Overlapped I/O)"

        top_driver_weight = attributions[0]["importance_pct"] if attributions else 35.0
        confidence = min(0.98, max(0.82, (top_driver_weight / 50.0) * 0.95))
        confidence = round(confidence, 3)

        primary_driver = attributions[0]["feature"] if attributions else "Arithmetic Intensity"

        selected_gpus = decision.get("selected_gpus", [0])
        num_devs = len(selected_gpus)
        workload = str(task_info.get("kernel_name", "workload")).upper()
        mode = decision.get("execution_mode", "single_device")
        chunk_size = decision.get("chunk_size", 1)

        if num_devs > 1:
            summary = (
                f"GPUHive RL Policy scheduled {workload} across {num_devs} GPU nodes via {mode} "
                f"(chunk_size={chunk_size}). This allocation is primarily driven by {primary_driver} "
                f"({attributions[0]['metric_value']}), which provides sufficient parallelism to hide "
                f"interconnect staging latency while preventing single-GPU compute core saturation."
            )
        else:
            summary = (
                f"GPUHive RL Policy scheduled {workload} entirely on local GPU {selected_gpus[0]} (single_device). "
                f"The agent declined multi-GPU distribution because {primary_driver} ({attributions[0]['metric_value']}) "
                f"dictates that on-device execution achieves lower latency than incurring PCIe scatter/gather serialization."
            )

        if use_llm:
            summary = self._enrich_summary_with_llm(summary, decision, task_info, attributions)

        return XAIExplanation(
            summary=summary,
            confidence_score=confidence,
            primary_driver=primary_driver,
            bottleneck_type=bottleneck,
            attributions=attributions,
            counterfactuals=counterfactuals,
            policy_metadata={
                "source": decision.get("source", "rl_agent"),
                "policy_version": decision.get("policy_version", "v1.0"),
                "config_hash": decision.get("config_hash", "000000"),
                "decision_latency_ms": decision.get("decision_latency_ms", 0.05),
            },
            hardware_context={
                "selected_gpus": selected_gpus,
                "work_distribution": decision.get("work_distribution", {}),
                "communication_pattern": decision.get("communication_pattern", "none"),
                "bottleneck": bottleneck,
            },
        )

    def _enrich_summary_with_llm(
        self,
        fallback_summary: str,
        decision: Dict[str, Any],
        task_info: Dict[str, Any],
        attributions: List[Dict[str, Any]],
    ) -> str:
        api_key = os.environ.get("GEMINI_API_KEY")
        ollama_active = os.environ.get("GPUHIVE_LLM_PROVIDER", "").lower() == "ollama"

        if not api_key and not ollama_active:
            return fallback_summary

        prompt = (
            f"You are the GPUHive XAI engine. Write a concise 2-sentence executive summary explaining why the "
            f"RL policy selected: {decision} for task {task_info}. Top drivers: {attributions[:3]}. "
            f"Be factual, reference hardware interconnect and arithmetic intensity, and avoid fluff."
        )

        try:
            if api_key:
                from google import genai
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                if response and response.text:
                    return response.text.strip()
            elif ollama_active:
                req = urllib.request.Request(
                    "http://localhost:11434/api/generate",
                    data=json.dumps({"model": "codellama:7b", "prompt": prompt, "stream": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    text = data.get("response", "").strip()
                    if text:
                        return text
        except Exception:
            return fallback_summary

        return fallback_summary

