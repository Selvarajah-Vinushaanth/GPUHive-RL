"""LLM providers behind one interface.

The proposal names "Gemini or Llama" and describes the layer as swappable: "the
target LLM, the prompt template or the compilation toolchain can each be swapped
without retraining the agent" (Sec. 3.1).  This module is that swap point.

Every provider is optional at import time.  A missing API key or an unreachable
endpoint is a *recoverable* condition -- the framework falls back to the
deterministic template and records that it did.  Nothing here raises into a
training loop.

Note on cost and latency.  An LLM call costs seconds; a task costs milliseconds.
That ratio is exactly why generation is keyed on the configuration and cached
(Sec. 3.4.2), and why the cache-hit rate is tracked as a headline metric rather
than an implementation detail.
"""

from __future__ import annotations

import abc
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from gpuhive.core import get_logger
from gpuhive.core.errors import CodeGenerationError

log = get_logger("gpuhive.codegen.providers")

#: Wall-clock ceiling on one generation.  Past this the fallback is faster than
#: waiting, and a runtime that blocks indefinitely on a remote endpoint is not a
#: runtime.
DEFAULT_TIMEOUT_S = 90.0


@dataclass
class Completion:
    """What a provider returned."""

    text: str
    model: str
    provider: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    raw: dict = field(default_factory=dict)


def extract_code(text: str) -> str:
    """Pull CUDA source out of a completion.

    Models emit fenced blocks even when told not to, and sometimes a sentence
    before the fence.  Stripping is done here rather than by prompt discipline
    alone because a stray sentence in a .cu file is a compile error, and a
    compile error attributed to the model when it was really a formatting artefact
    would corrupt the RQ1 measurement.
    """
    fences = re.findall(r"```(?:cuda|cpp|c\+\+|c)?\s*\n(.*?)```", text, re.DOTALL)
    if fences:
        return "\n\n".join(block.strip() for block in fences).strip()
    # No fence: drop any leading prose before the first plausible C++ token.
    match = re.search(r"^\s*(#include|extern\s+\"C\"|__global__|//|/\*|template|static)",
                      text, re.MULTILINE)
    return text[match.start():].strip() if match else text.strip()


class LLMProvider(abc.ABC):
    """One code-generating backend."""

    name: str = "abstract"
    model: str = ""
    #: Whether this provider needs the network.  Reported by ``provider_status``
    #: so a run can say up front that it will be using the fallback.
    remote: bool = True

    @abc.abstractmethod
    def complete(self, prompt: dict[str, str], **kwargs: Any) -> Completion:
        """Generate once.  Raises :class:`CodeGenerationError` on failure."""

    def available(self) -> tuple[bool, str]:
        """Whether this provider can be used, and why not if not."""
        return True, ""

    def __repr__(self) -> str:
        return f"<{type(self).__name__} model={self.model!r}>"


class TemplateProvider(LLMProvider):
    """Not an LLM: renders the deterministic template.

    The default provider, and the one every result falls back to.  Having it
    implement the same interface means the pipeline has exactly one code path,
    so the fallback is exercised on every run rather than only when something
    breaks -- which is the only way a fallback stays working.
    """

    name = "template"
    model = "deterministic-template"
    remote = False

    def complete(self, prompt: dict[str, str], **kwargs: Any) -> Completion:
        spec = kwargs.get("spec")
        params = kwargs.get("params")
        if spec is None or params is None:
            raise CodeGenerationError(
                "template provider needs spec and params", stage="generate"
            )
        from gpuhive.codegen.templates import render_orchestration

        started = time.perf_counter()
        source = render_orchestration(spec, params)
        return Completion(
            text=source,
            model=self.model,
            provider=self.name,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            finish_reason="template",
        )


class EchoProvider(LLMProvider):
    """Returns a canned response.  For tests of the pipeline, not of a model."""

    name = "echo"
    model = "echo"
    remote = False

    def __init__(self, response: str = "", fail: bool = False):
        self.response = response
        self.fail = fail

    def complete(self, prompt: dict[str, str], **kwargs: Any) -> Completion:
        if self.fail:
            raise CodeGenerationError("echo provider configured to fail", stage="generate")
        text = self.response
        if not text:
            from gpuhive.codegen.templates import render_orchestration

            spec, params = kwargs.get("spec"), kwargs.get("params")
            text = render_orchestration(spec, params) if spec and params else "// empty"
        return Completion(text=text, model=self.model, provider=self.name)


class _HttpProvider(LLMProvider):
    """Shared plumbing for the HTTP-based providers."""

    env_key: str = ""
    default_model: str = ""
    default_base: str = ""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_tokens: int | None = None,
        temperature: float = 0.1,
    ):
        self.model = model or os.environ.get(
            f"GPUHIVE_{self.name.upper()}_MODEL", self.default_model
        )
        self.api_key = api_key or os.environ.get(self.env_key, "")
        self.base_url = (base_url or os.environ.get(
            f"GPUHIVE_{self.name.upper()}_BASE_URL", self.default_base
        )).rstrip("/")
        self.timeout = float(timeout)
        # A reasoning model spends output tokens on reasoning, so a limit that
        # comfortably fits 226 lines of CUDA can still truncate the code. The
        # default is generous and the environment can raise it further.
        self.max_tokens = int(
            max_tokens if max_tokens is not None
            else os.environ.get("GPUHIVE_LLM_MAX_TOKENS", 32768)
        )
        # Low but non-zero: code generation benefits from a little diversity when
        # a first attempt fails to compile and is retried with the compiler log.
        self.temperature = float(temperature)

    def available(self) -> tuple[bool, str]:
        try:
            import requests  # noqa: F401
        except ImportError:
            return False, "the `requests` package is not installed"
        if self.env_key and not self.api_key:
            return False, f"${self.env_key} is not set"
        return True, ""

    def _post(self, url: str, payload: dict, headers: dict) -> dict:
        import requests

        started = time.perf_counter()
        try:
            response = requests.post(
                url, json=payload, headers=headers, timeout=self.timeout
            )
        except Exception as exc:
            raise CodeGenerationError(
                f"{self.name} request failed: {exc}", stage="generate"
            ) from exc
        elapsed = (time.perf_counter() - started) * 1000.0
        if response.status_code >= 400:
            raise CodeGenerationError(
                f"{self.name} returned HTTP {response.status_code}: "
                f"{response.text[:400]}",
                stage="generate",
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise CodeGenerationError(
                f"{self.name} returned non-JSON: {response.text[:200]}", stage="generate"
            ) from exc
        body["_latency_ms"] = elapsed
        return body


class GeminiProvider(_HttpProvider):
    """Google Gemini, named in the proposal as a candidate generator."""

    name = "gemini"
    env_key = "GEMINI_API_KEY"
    default_model = "gemini-2.5-flash"
    default_base = "https://generativelanguage.googleapis.com/v1beta"

    def complete(self, prompt: dict[str, str], **kwargs: Any) -> Completion:
        ok, why = self.available()
        if not ok:
            raise CodeGenerationError(why, stage="generate")
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": prompt.get("system", "")}]},
            "contents": [{"role": "user", "parts": [{"text": prompt.get("user", "")}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        body = self._post(url, payload, {"Content-Type": "application/json"})
        try:
            candidate = body["candidates"][0]
            text = "".join(p.get("text", "") for p in candidate["content"]["parts"])
        except (KeyError, IndexError) as exc:
            raise CodeGenerationError(
                f"unexpected Gemini response shape: {json.dumps(body)[:300]}",
                stage="generate",
            ) from exc
        usage = body.get("usageMetadata", {})
        return Completion(
            text=text, model=self.model, provider=self.name,
            latency_ms=body.get("_latency_ms", 0.0),
            prompt_tokens=usage.get("promptTokenCount", 0),
            completion_tokens=usage.get("candidatesTokenCount", 0),
            finish_reason=candidate.get("finishReason", ""),
        )


class OpenAICompatibleProvider(_HttpProvider):
    """Any ``/v1/chat/completions`` endpoint.

    This is the path for a **self-hosted Llama** -- vLLM, llama.cpp's server,
    Ollama and TGI all speak this protocol.  It is the option that keeps the
    code-generation plane on departmental hardware with no per-call cost and no
    data leaving the machine, which matters when the prompt contains a
    researcher's kernel source.
    """

    name = "openai"
    env_key = "OPENAI_API_KEY"
    default_model = "gpt-4o-mini"
    default_base = "https://api.openai.com/v1"

    def available(self) -> tuple[bool, str]:
        try:
            import requests
        except ImportError:
            return False, "the `requests` package is not installed"
        # A local endpoint needs no key, so only require one for a remote host.
        local = any(h in self.base_url for h in ("localhost", "127.0.0.1", "0.0.0.0"))
        if not local and not self.api_key:
            return False, f"${self.env_key} is not set (and the base URL is not local)"
        if local:
            # For a self-hosted server, having no key proves nothing about
            # whether anything is listening.  Probe briefly rather than
            # reporting "ready" for an endpoint that is not running -- a status
            # line that is wrong is worse than one that is slow.
            try:
                requests.get(f"{self.base_url}/models", timeout=1.5)
            except Exception as exc:
                return False, f"nothing responding at {self.base_url} ({type(exc).__name__})"
        return True, ""

    def complete(self, prompt: dict[str, str], **kwargs: Any) -> Completion:
        ok, why = self.available()
        if not ok:
            raise CodeGenerationError(why, stage="generate")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt.get("system", "")},
                {"role": "user", "content": prompt.get("user", "")},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body = self._post(f"{self.base_url}/chat/completions", payload, headers)
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise CodeGenerationError(
                f"unexpected response shape: {json.dumps(body)[:300]}", stage="generate"
            ) from exc
        usage = body.get("usage", {})
        return Completion(
            text=text, model=self.model, provider=self.name,
            latency_ms=body.get("_latency_ms", 0.0),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            finish_reason=choice.get("finish_reason", ""),
        )


class AnthropicProvider(_HttpProvider):
    """Anthropic Claude."""

    name = "anthropic"
    env_key = "ANTHROPIC_API_KEY"
    default_model = "claude-sonnet-5"
    default_base = "https://api.anthropic.com/v1"

    def complete(self, prompt: dict[str, str], **kwargs: Any) -> Completion:
        ok, why = self.available()
        if not ok:
            raise CodeGenerationError(why, stage="generate")
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": self.model,
            "system": prompt.get("system", ""),
            "messages": [{"role": "user", "content": prompt.get("user", "")}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        body = self._post(f"{self.base_url}/messages", payload, headers)
        try:
            text = "".join(
                block.get("text", "") for block in body["content"]
                if block.get("type") == "text"
            )
        except KeyError as exc:
            raise CodeGenerationError(
                f"unexpected response shape: {json.dumps(body)[:300]}", stage="generate"
            ) from exc
        usage = body.get("usage", {})
        return Completion(
            text=text, model=self.model, provider=self.name,
            latency_ms=body.get("_latency_ms", 0.0),
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            finish_reason=body.get("stop_reason", ""),
        )


_PROVIDERS: dict[str, type[LLMProvider]] = {
    "template": TemplateProvider,
    "echo": EchoProvider,
    "gemini": GeminiProvider,
    "openai": OpenAICompatibleProvider,
    "llama": OpenAICompatibleProvider,      # a self-hosted Llama speaks this
    "vllm": OpenAICompatibleProvider,
    "ollama": OpenAICompatibleProvider,
    "anthropic": AnthropicProvider,
}


def open_provider(spec: str | None = None, **kwargs: Any) -> LLMProvider:
    """Instantiate a provider by name.

    Defaults to ``$GPUHIVE_LLM_PROVIDER`` and then to ``template``.  The default
    is the template on purpose: a fresh checkout must run end to end with no API
    key, no network and no configuration, and a result produced that way is
    honestly labelled as template-generated rather than silently attributed to an
    LLM.
    """
    spec = (spec or os.environ.get("GPUHIVE_LLM_PROVIDER", "template")).lower()
    # Self-hosted defaults.  The proposal names Llama as a candidate generator;
    # served through vLLM or Ollama it speaks the OpenAI protocol, needs no API
    # key, costs nothing per call, and keeps the programmer's kernel source on
    # departmental hardware.
    if spec == "ollama":
        kwargs.setdefault("base_url", os.environ.get(
            "GPUHIVE_OLLAMA_BASE_URL", "http://localhost:11434/v1"))
        kwargs.setdefault("model", os.environ.get(
            "GPUHIVE_OLLAMA_MODEL", "qwen2.5-coder:7b"))
    if spec in ("vllm", "llama"):
        kwargs.setdefault("base_url", os.environ.get(
            "GPUHIVE_VLLM_BASE_URL", "http://localhost:8000/v1"))
        kwargs.setdefault("model", os.environ.get(
            "GPUHIVE_VLLM_MODEL", "meta-llama/CodeLlama-13b-Instruct-hf"))
    # Hosted providers retire model names on their own schedule, and a name
    # compiled into this file goes stale without any local change. The class
    # default stays as documentation of what was current; the environment
    # overrides it so a retirement is a one-line fix and not a code edit.
    for hosted, var in (("gemini", "GPUHIVE_GEMINI_MODEL"),
                        ("openai", "GPUHIVE_OPENAI_MODEL"),
                        ("anthropic", "GPUHIVE_ANTHROPIC_MODEL")):
        if spec == hosted and os.environ.get(var):
            kwargs.setdefault("model", os.environ[var])
    if spec not in _PROVIDERS:
        raise KeyError(f"unknown provider {spec!r}; have {sorted(_PROVIDERS)}")
    cls = _PROVIDERS[spec]
    if cls in (TemplateProvider, EchoProvider):
        return cls()
    return cls(**kwargs)


def provider_status() -> dict[str, str]:
    """Which providers are usable here -- printed by ``gpuhive doctor``."""
    out: dict[str, str] = {}
    for name in ("template", "gemini", "openai", "anthropic", "vllm", "ollama"):
        try:
            provider = open_provider(name)
        except Exception as exc:
            out[name] = f"unavailable: {exc}"
            continue
        ok, why = provider.available()
        out[name] = (
            f"ready (model={provider.model})" if ok else f"unavailable: {why}"
        )
    return out
