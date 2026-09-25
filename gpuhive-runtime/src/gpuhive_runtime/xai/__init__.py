"""
GPUHive Explainable AI (XAI) Package.

Exposes:
- FeatureAttributor: Shapley-style physics feature attribution.
- CounterfactualEngine: Contrastive analysis and what-if simulation.
- DecisionExplainer: Master explainability orchestrator.
- XAIExplanation: Complete interpretability contract dataclass.
"""

from gpuhive_runtime.xai.attribution import FeatureAttributor
from gpuhive_runtime.xai.counterfactual import CounterfactualEngine
from gpuhive_runtime.xai.explainer import DecisionExplainer, XAIExplanation

__all__ = [
    "FeatureAttributor",
    "CounterfactualEngine",
    "DecisionExplainer",
    "XAIExplanation",
]

