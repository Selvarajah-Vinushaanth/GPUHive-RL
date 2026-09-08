"""gpuhive.codegen -- the code-generation plane (Sec. 3.3, components 6 and 7).

    "A code-specialized LLM generates the multi-GPU CUDA code from the validated
    configuration, kernel signature, data types, and merge semantics. ... The
    generated code is compiled and checked for build, memory, bounds, and
    numerical correctness. Valid binaries are cached using the execution
    configuration as the key, allowing repeated configurations to bypass code
    generation. A generic CUDA template is used if generation or compilation
    fails."

Four pieces:

* :mod:`gpuhive.codegen.prompt` -- turns a validated decision plus a kernel
  signature into a prompt.  The contract is the *only* input; the generator never
  sees the policy, the reward, or the state.
* :mod:`gpuhive.codegen.providers` -- Gemini, an OpenAI-compatible endpoint (for
  a self-hosted Llama), Anthropic, and the deterministic template generator.
* :mod:`gpuhive.codegen.templates` -- the hand-written generic templates.  These
  are not a placeholder for the LLM: they are the *deterministic fallback* of
  Sec. 3.4.2, the thing that guarantees a task executes correctly when the LLM
  endpoint is unreachable, and the reference against which generated code is
  compared.
* :mod:`gpuhive.codegen.cache` -- compile, seal, and reuse, with the SHA-256
  re-verification of Gate 2b on every hit.

The design commitment that makes an LLM affordable in a runtime at all is that
generation is **keyed on the configuration, not invoked per task** (Sec. 3.1).
The cache-hit rate is therefore a first-class metric, tracked during training as
a convergence diagnostic and at inference as the code-generation overhead.
"""

from gpuhive.codegen.artefact import CompiledArtefact, GenerationRecord
from gpuhive.codegen.prompt import PromptBuilder, build_prompt
from gpuhive.codegen.templates import (
    TemplateGenerator,
    render_orchestration,
    template_covers,
)
from gpuhive.codegen.providers import (
    LLMProvider,
    TemplateProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
    AnthropicProvider,
    EchoProvider,
    open_provider,
    provider_status,
)
from gpuhive.codegen.compiler import Compiler, CompileResult, nvcc_available
from gpuhive.codegen.cache import CodeCache, CacheStats
from gpuhive.codegen.pipeline import CodeGenerationPlane, GenerationOutcome

__all__ = [
    "CompiledArtefact",
    "GenerationRecord",
    "PromptBuilder",
    "build_prompt",
    "TemplateGenerator",
    "render_orchestration",
    "template_covers",
    "LLMProvider",
    "TemplateProvider",
    "GeminiProvider",
    "OpenAICompatibleProvider",
    "AnthropicProvider",
    "EchoProvider",
    "open_provider",
    "provider_status",
    "Compiler",
    "CompileResult",
    "nvcc_available",
    "CodeCache",
    "CacheStats",
    "CodeGenerationPlane",
    "GenerationOutcome",
]
