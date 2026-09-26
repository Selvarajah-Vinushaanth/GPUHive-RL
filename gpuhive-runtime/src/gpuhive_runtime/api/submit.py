"""
Programmer-facing transparent submission and explainability API.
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
    decision_override: Optional[Dict[str, Any]] = None,
    explain: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Submits a compute task to the GPUHive runtime.
    The runtime automatically chooses GPUs, work ratios, chunk size,
    execution mode, and communication strategy transparently.

    Args:
        workload: Workload name ("gemm", "conv2d", "stencil", "reduce", "batched_infer", "custom").
        inputs: Mapping of input tensors (NumPy or PyTorch).
        decision_override: Optional manual decision dict overriding RL policy.
        explain: If True, attaches a full Explainable AI diagnostic report under metrics["xai"].

    Example:
    >>> import numpy as np
    >>> import gpuhive_runtime as gph
    >>> A = np.random.randn(512, 512).astype(np.float32)
    >>> B = np.random.randn(512, 512).astype(np.float32)
    >>> C, metrics = gph.submit("matmul", {"A": A, "B": B}, explain=True)
    """
    orch = get_default_orchestrator()
    return orch.submit(workload, inputs, decision_override=decision_override, explain=explain)


def explain(
    workload: str,
    inputs: Dict[str, Any],
    steps: int = 20,
) -> Any:
    """
    Explains why the GPUHive runtime makes its scheduling decisions for a given workload.
    Returns a rich XAIReport with Integrated Gradients attribution, Equation (1) cost model
    physics decomposition, and counterfactual baseline comparisons.

    Example:
    >>> import numpy as np
    >>> import gpuhive_runtime as gph
    >>> A = np.random.randn(1024, 1024).astype(np.float32)
    >>> B = np.random.randn(1024, 1024).astype(np.float32)
    >>> report = gph.explain("matmul", {"A": A, "B": B})
    >>> print(report.summary())
    """
    orch = get_default_orchestrator()
    return orch.explain(workload, inputs, steps=steps)


def what_if(
    workload: str,
    inputs: Dict[str, Any],
    state_overrides: Dict[str, Any],
) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Executes a hypothetical 'What-If' counterfactual simulation.
    Perturbs state parameters (e.g., GPU utilization, memory headroom, P2P connectivity)
    and evaluates how the RL policy and cost model dynamically adapt.

    Returns:
        (base_report, perturbed_report, delta_summary)

    Example:
    >>> base_rep, pert_rep, delta = gph.what_if("matmul", {"A": A, "B": B}, {"gpu_utilization": {0: 0.90}})
    """
    orch = get_default_orchestrator()
    return orch.what_if(workload, inputs, state_overrides=state_overrides)


def submit_custom(
    kernel_code: str,
    inputs: Dict[str, Any],
    output_shape: Tuple[int, ...],
    merge: str = "CONCAT_DIM0",
    decision_override: Optional[Dict[str, Any]] = None,
    explain: bool = False,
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
        decision_override=decision_override,
        explain=explain,
    )


def submit_llm(
    prompt: str,
    inputs: Dict[str, Any],
    output_shape: Tuple[int, ...],
    merge: str = "CONCAT_DIM0",
    provider: str = "gemini",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    decision_override: Optional[Dict[str, Any]] = None,
    explain: bool = False,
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
        decision_override=decision_override,
        explain=explain,
    )
