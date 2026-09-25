"""
Programmer-facing transparent submission API.
"""

from typing import Dict, Any, Tuple, Optional
from gpuhive_runtime.orchestrator import GPUHiveOrchestrator

_DEFAULT_ORCHESTRATOR: Optional[GPUHiveOrchestrator] = None

def get_default_orchestrator() -> GPUHiveOrchestrator:
    global _DEFAULT_ORCHESTRATOR
    if _DEFAULT_ORCHESTRATOR is None:
        _DEFAULT_ORCHESTRATOR = GPUHiveOrchestrator()
    return _DEFAULT_ORCHESTRATOR

def submit(
    workload: str,
    inputs: Dict[str, Any],
    decision_override: Optional[Dict[str, Any]] = None
) -> Tuple[Any, Dict[str, Any]]:
    """
    Submits a compute task to the GPUHive runtime.
    The runtime automatically chooses GPUs, work ratios, chunk size,
    execution mode, and communication strategy transparently.

    Example:
    >>> import numpy as np
    >>> import gpuhive_runtime as gph
    >>> A = np.random.randn(512, 512).astype(np.float32)
    >>> B = np.random.randn(512, 512).astype(np.float32)
    >>> C, metrics = gph.submit("matmul", {"A": A, "B": B})
    """
    orch = get_default_orchestrator()
    return orch.submit(workload, inputs, decision_override=decision_override)

def submit_custom(
    kernel_code: str,
    inputs: Dict[str, Any],
    output_shape: Tuple[int, ...],
    merge: str = "CONCAT_DIM0",
    decision_override: Optional[Dict[str, Any]] = None
) -> Tuple[Any, Dict[str, Any]]:
    """
    Submits an arbitrary custom user-defined CUDA or C++ kernel.
    The kernel is validated by Gate 2, synthesized into a multi-GPU wrapper,
    JIT-compiled, cached, and dispatched.
    """
    orch = get_default_orchestrator()
    return orch.submit_custom(
        kernel_code=kernel_code,
        inputs=inputs,
        output_shape=output_shape,
        merge=merge,
        decision_override=decision_override
    )

def submit_llm(
    prompt: str,
    inputs: Dict[str, Any],
    output_shape: Tuple[int, ...],
    merge: str = "CONCAT_DIM0",
    provider: str = "gemini",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    decision_override: Optional[Dict[str, Any]] = None
) -> Tuple[Any, Dict[str, Any]]:
    """
    Submits a task by describing the desired mathematical computation in natural language.
    GPUHive queries the selected LLM provider (Gemini / Ollama / OpenAI) to write the CUDA kernel,
    validates the output through Gate 2 AST security, compiles, caches, and executes across GPUs.
    """
    orch = get_default_orchestrator()
    return orch.submit_llm(
        prompt=prompt,
        inputs=inputs,
        output_shape=output_shape,
        merge=merge,
        provider=provider,
        api_key=api_key,
        model=model,
        decision_override=decision_override
    )


def explain(
    metrics: Dict[str, Any],
    use_llm: bool = False
) -> Any:
    """
    Synthesizes Explainable AI (XAI) feature attributions, contrastive reasoning,
    and bottleneck analysis for a completed GPUHive execution metrics dictionary.
    """
    from gpuhive_runtime.xai.explainer import DecisionExplainer
    explainer = DecisionExplainer()
    decision = metrics.get("decision", {})
    task_info = metrics.get("task_info", {})
    telemetry = metrics.get("telemetry", {})
    baselines = metrics.get("baselines", {})
    return explainer.explain(
        decision=decision,
        task_info=task_info,
        telemetry=telemetry,
        metrics=metrics,
        baselines=baselines,
        use_llm=use_llm
    )


def simulate_whatif(
    workload: str = "matmul",
    size: int = 1024,
    target_gpus: int = 2,
    interconnect: str = "nvlink"
) -> Dict[str, Any]:
    """
    Simulates hypothetical execution scenarios across varying GPU counts,
    cluster interconnect topologies (NVLink / PCIe / RPC), and tensor sizes.
    """
    from gpuhive_runtime.xai.counterfactual import CounterfactualEngine
    return CounterfactualEngine.simulate_whatif(
        workload=workload,
        size=size,
        target_gpus=target_gpus,
        interconnect=interconnect
    )
