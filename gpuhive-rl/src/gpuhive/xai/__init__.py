"""GPUHive Explainable AI (XAI) package.

Provides feature attribution via Integrated Gradients, Equation (1) cost model physics decomposition,
counterfactual baseline reasoning, and 'What-If' state perturbation simulation.
"""

from gpuhive.xai.schema import (
    SemanticGroup,
    FeatureAttribution,
    GroupAttribution,
    CostBreakdownXAI,
    CounterfactualAlternative,
    XAIReport,
)
from gpuhive.xai.semantic_mapper import StateSemanticMapper, FeatureMeta
from gpuhive.xai.attribution import FeatureAttributor
from gpuhive.xai.cost_explainer import CostExplainer
from gpuhive.xai.counterfactual import CounterfactualEngine
from gpuhive.xai.engine import XAIEngine

_DEFAULT_XAI_ENGINE = None


def get_xai_engine() -> XAIEngine:
    """Returns the singleton XAIEngine instance."""
    global _DEFAULT_XAI_ENGINE
    if _DEFAULT_XAI_ENGINE is None:
        _DEFAULT_XAI_ENGINE = XAIEngine()
    return _DEFAULT_XAI_ENGINE


def explain_decision(
    state,
    params,
    policy_network=None,
    mask=None,
    method: str = "integrated_gradients",
    steps: int = 20,
) -> XAIReport:
    """Convenience helper to explain a decision parameter object against a system state."""
    engine = get_xai_engine()
    return engine.explain(
        state=state,
        params=params,
        policy_network=policy_network,
        mask=mask,
        method=method,
        steps=steps,
    )


__all__ = [
    "SemanticGroup",
    "FeatureAttribution",
    "GroupAttribution",
    "CostBreakdownXAI",
    "CounterfactualAlternative",
    "XAIReport",
    "StateSemanticMapper",
    "FeatureMeta",
    "FeatureAttributor",
    "CostExplainer",
    "CounterfactualEngine",
    "XAIEngine",
    "get_xai_engine",
    "explain_decision",
]
