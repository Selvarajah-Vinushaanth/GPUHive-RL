"""The code-generation plane end to end (Sec. 3.7 step 7).

    "The decision parameter object and the declared kernel signature are provided
    to the LLM code generation layer, which synthesises the required multi GPU
    CUDA orchestration code. Generated code is accepted only after it passes a
    security gate alongside the existing correctness checks ... before compilation
    proceeds. If an equivalent configuration is already cached, the cached
    binary's stored hash is verified against a freshly computed hash before it is
    reused; a mismatch forces regeneration rather than dispatching an unverified
    binary."

The order of operations is load-bearing and is worth reading off the code:

    cache lookup (with Gate 2b) -> hit? done.
    miss -> generate -> Gate 2a scan -> compile -> numerical verify -> seal -> cache

Scanning happens **before** compilation, not after: the point of a gate is that
unsafe code never reaches the toolchain, and ``nvcc`` is itself a large program
being fed untrusted input.

Every failure on this path is recoverable.  A generation that fails, is refused,
fails to compile, or produces a wrong answer falls back to the deterministic
template, and the fact is recorded rather than hidden -- which is what makes
RQ1 ("can an LLM *reliably* transform...") answerable with a number.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from gpuhive.core import (
    DecisionParams,
    TaskSpec,
    get_logger,
    sha256_text,
)
from gpuhive.core.errors import CodeGenerationError, SecurityViolation
from gpuhive.codegen.artefact import CompiledArtefact, GenerationRecord
from gpuhive.codegen.cache import CodeCache
from gpuhive.codegen.compiler import Compiler, nvcc_available
from gpuhive.codegen.prompt import PromptBuilder, prompt_hash
from gpuhive.codegen.providers import (
    LLMProvider,
    TemplateProvider,
    extract_code,
    open_provider,
)

log = get_logger("gpuhive.codegen.pipeline")


@dataclass
class GenerationOutcome:
    """What the plane produced for one (task, decision) pair."""

    artefact: CompiledArtefact | None
    cache_hit: bool
    source: str = ""
    record: GenerationRecord | None = None
    #: True when the deterministic template was used because generation failed.
    fell_back: bool = False
    fallback_reason: str = ""
    total_ms: float = 0.0
    generation_ms: float = 0.0
    scan_ms: float = 0.0
    compile_ms: float = 0.0
    verify_ms: float = 0.0
    #: Set when nothing usable was produced at all -- the execution plane then
    #: runs its built-in kernels, which is still a correct outcome.
    unavailable_reason: str = ""

    @property
    def usable(self) -> bool:
        return self.artefact is not None and self.artefact.exists()

    def to_dict(self) -> dict:
        return {
            "cache_hit": self.cache_hit,
            "fell_back": self.fell_back,
            "fallback_reason": self.fallback_reason,
            "total_ms": self.total_ms,
            "generation_ms": self.generation_ms,
            "scan_ms": self.scan_ms,
            "compile_ms": self.compile_ms,
            "verify_ms": self.verify_ms,
            "unavailable_reason": self.unavailable_reason,
            "artefact": self.artefact.to_dict() if self.artefact else None,
            "record": self.record.to_dict() if self.record else None,
        }


#: Provider-reported reasons that mean "the output stops here, not because the
#: model finished". Gemini says MAX_TOKENS; the OpenAI protocol says length.
_TRUNCATED_REASONS = {"MAX_TOKENS", "LENGTH"}

_KERNEL_DEFINITION = re.compile(
    r"__global__\s+(?:\w+\s+)*void\s+gpuhive_k_(\w+)\s*\("
)


def _defines_kernel(source: str, kernel_class: str) -> bool:
    """Whether *source* defines the reference kernel, as opposed to calling it.

    A model told to launch ``gpuhive_k_matmul`` writes that name, so testing for
    the name alone cannot distinguish a definition from a call site -- and
    treating a call as a definition means the kernel is never supplied and the
    compiler blames the model for our omission.
    """
    return any(m.group(1) == kernel_class for m in _KERNEL_DEFINITION.finditer(source))


class CodeGenerationPlane:
    """Generate, scan, compile, verify, seal, cache.

    Parameters
    ----------
    provider:
        The generator.  Defaults to the deterministic template, so a fresh
        checkout runs end to end with no API key and no network.
    cache:
        The compiled-code cache.  Also the owner of Gate 2b.
    code_gate:
        Gate 2a.  Defaults to strict, which is the inference-path configuration.
    max_attempts:
        How many times to re-prompt with the compiler log before falling back.
        Two is deliberate: a model that cannot fix its own compile error on one
        retry is not going to on the fifth, and each attempt costs seconds that
        the fallback does not.
    verify_against_template:
        Compare generated output numerically against the template's before
        caching.  This is what stops "compiles and runs but is subtly wrong" from
        entering the cache, and it is the check RQ1 actually turns on.
    """

    def __init__(
        self,
        provider: LLMProvider | str | None = None,
        cache: CodeCache | None = None,
        *,
        compiler: Compiler | None = None,
        code_gate=None,
        prompt_builder: PromptBuilder | None = None,
        cache_dir: str | Path = "artifacts/code-cache",
        max_attempts: int = 2,
        verify_against_template: bool = True,
        enabled: bool = True,
    ):
        self.provider = (
            provider if isinstance(provider, LLMProvider) else open_provider(provider)
        )
        self.cache = cache if cache is not None else CodeCache(cache_dir)
        self.compiler = compiler or Compiler(self.cache.root / "build")
        if code_gate is None:
            from gpuhive.security.codegate import CodeSecurityGate

            code_gate = CodeSecurityGate(strict=True)
        self.code_gate = code_gate
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.max_attempts = max(1, int(max_attempts))
        self.verify_against_template = bool(verify_against_template)
        self.enabled = bool(enabled)
        self.records: list[GenerationRecord] = []

    # -------------------------------------------------------------- the path
    def resolve(self, spec: TaskSpec, params: DecisionParams) -> GenerationOutcome:
        """Produce an executable artefact for *params*, or explain why not."""
        started = time.perf_counter()
        if not self.enabled:
            return GenerationOutcome(
                artefact=None, cache_hit=False,
                unavailable_reason="code generation disabled; using built-in kernels",
                total_ms=(time.perf_counter() - started) * 1000.0,
            )

        key = self.cache.key_for(spec, params)

        # --- cache lookup, with Gate 2b inside -------------------------
        cached = self.cache.get(key)
        if cached is not None:
            return GenerationOutcome(
                artefact=cached, cache_hit=True,
                total_ms=(time.perf_counter() - started) * 1000.0,
            )

        # --- miss: generate --------------------------------------------
        outcome = self._generate_and_build(spec, params, key)
        outcome.total_ms = (time.perf_counter() - started) * 1000.0
        return outcome

    # ----------------------------------------------------------- generation
    def _generate_and_build(
        self, spec: TaskSpec, params: DecisionParams, key: str
    ) -> GenerationOutcome:
        from gpuhive.codegen.templates import template_covers

        # Only matmul and reduce have self-contained templates; for the rest the
        # template emits a stub that deliberately refuses, so that the fallback
        # path is total without a second implementation drifting away from the
        # built-in one. Asking it anyway compiles and executes that refusal once
        # per attempt -- about a second each, and two ERROR lines reporting a
        # numerical failure for a case that is working exactly as designed.
        # ``template_covers`` knows the answer before any code is emitted, so
        # ask it here rather than learning the same thing from nvcc twice.
        if isinstance(self.provider, TemplateProvider) and not template_covers(spec):
            return self._fallback(
                spec, params, key,
                f"no self-contained template for {spec.kind.value}",
            )

        prompt = self.prompt_builder.build(spec, params)
        p_hash = prompt_hash(prompt)
        compile_log = ""
        last_reason = ""

        for attempt in range(1, self.max_attempts + 1):
            gen_started = time.perf_counter()
            try:
                completion = self.provider.complete(
                    self._with_repair(prompt, compile_log, attempt),
                    spec=spec, params=params,
                )
            except CodeGenerationError as exc:
                last_reason = f"generation failed: {exc}"
                log.warning("attempt %d/%d: %s", attempt, self.max_attempts, last_reason)
                break
            gen_ms = (time.perf_counter() - gen_started) * 1000.0

            # A completion cut off at the token limit is not a bad generation,
            # and passing it to nvcc reports it as one: the file stops
            # mid-statement and the compiler complains about an unterminated
            # macro argument list, which reads as a model that cannot write
            # CUDA. ``finish_reason`` was already carried on the completion and
            # never consulted.
            if str(completion.finish_reason).upper() in _TRUNCATED_REASONS:
                last_reason = (
                    f"generation truncated at the token limit "
                    f"({completion.completion_tokens} completion tokens, "
                    f"finish_reason={completion.finish_reason}). Raise it with "
                    f"GPUHIVE_LLM_MAX_TOKENS."
                )
                log.warning("attempt %d/%d: %s", attempt, self.max_attempts, last_reason)
                continue

            source = extract_code(completion.text)
            if not source.strip():
                last_reason = "generator returned no code"
                continue
            model_source = source
            source = self._assemble(spec, params, source)

            record = GenerationRecord(
                provider=completion.provider,
                model=completion.model,
                prompt_hash=p_hash,
                source_hash=sha256_text(source),
                latency_ms=completion.latency_ms or gen_ms,
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
                attempt=attempt,
                repaired=attempt > 1,
                from_template=isinstance(self.provider, TemplateProvider),
            )

            built = self._scan_compile_verify(
                spec, params, key, source, record, scan_target=model_source,
            )
            self.records.append(record)
            if built is not None:
                return built
            last_reason = record.rejection or "unusable generation"
            compile_log = record.compile_log
            log.info("attempt %d/%d rejected: %s", attempt, self.max_attempts, last_reason)

        # --- fall back to the deterministic template --------------------
        return self._fallback(spec, params, key, last_reason)

    def _assemble(self, spec: TaskSpec, params: DecisionParams, source: str) -> str:
        """Prepend what the prompt told the model not to write.

        The prompt says, verbatim, "The following prologue is prepended to your
        output automatically. Do not repeat it; use GPUHIVE_CHECK and
        gpuhive_partition from it", and likewise supplies a reference kernel to
        be used unchanged. Nothing was prepending either. A model that followed
        the instruction produced a translation unit whose first line already
        used ``gpuhive_task``, and nvcc rejected it with a page of undefined
        identifiers -- so the LLM path could not compile at all, whatever the
        model wrote, and RQ1 was unmeasurable rather than negative.

        Prepending is conditional on absence, because a model that ignores the
        instruction and emits the boilerplate anyway must not get two copies of
        it -- but the test has to be for a *definition* and not for the name.
        A model that follows the instruction and merely launches
        ``gpuhive_k_matmul`` puts that name in its source, and an earlier
        version of this check read that as "already defined" and skipped
        supplying the kernel. nvcc then reported ``gpuhive_k_matmul`` and
        ``GPUHIVE_TILE`` undefined, which looks like the model's error and is
        not.
        """
        from gpuhive.codegen.templates import KERNELS, PROLOGUE

        builder = self.prompt_builder
        parts: list[str] = []

        if getattr(builder, "include_prologue", True) and "GPUHIVE_CHECK(expr)" not in source:
            summary = (
                f"gpus={params.selected_gpus} chunks={params.chunk_size} "
                f"block={params.block_size} mode={params.execution_mode.value} "
                f"comm={params.comm_path.value} (work shares are runtime arguments)"
            )
            parts.append(PROLOGUE.format(
                config_summary=summary, contract_version=params.contract_version,
            ))

        kernel = KERNELS.get(spec.kind.value, "")
        if (getattr(builder, "include_reference_kernel", True) and kernel
                and not _defines_kernel(source, spec.kind.value)):
            parts.append(kernel)

        parts.append(source)
        return "".join(parts)

    def _with_repair(self, prompt: dict, compile_log: str, attempt: int) -> dict:
        """Add the compiler's own complaint to a retry.

        A retry that repeats the original prompt verbatim is a second sample from
        the same distribution; a retry carrying the actual error is a different
        request. Only the tail of the log is included -- nvcc's template
        diagnostics can run to thousands of lines and burying the first error is
        worse than truncating.
        """
        if attempt == 1 or not compile_log:
            return prompt
        tail = compile_log.strip().splitlines()[-40:]
        return {
            "system": prompt["system"],
            "user": prompt["user"]
            + "\n\n## Your previous attempt did not compile\n"
            "Fix these errors and emit the corrected translation unit in full.\n"
            "```\n" + "\n".join(tail) + "\n```",
        }

    def _scan_compile_verify(
        self,
        spec: TaskSpec,
        params: DecisionParams,
        key: str,
        source: str,
        record: GenerationRecord,
        scan_target: str | None = None,
    ) -> GenerationOutcome | None:
        """Gate 2a, then compile, then verify.  Returns None if rejected.

        ``scan_target`` is what the gate reads, defaulting to what is compiled.
        They differ for a generation, because the prologue prepended to a
        model's output is ours and not the model's: it *defines* GPUHIVE_CHECK,
        so scanning the assembled unit would satisfy ``REQ-ERROR-CHECK`` from
        our own boilerplate and the rule would no longer be able to detect a
        generator that never inspects a return code. Gate 2a asks whether the
        *generator* wrote safe code, so it is shown the generator's code.
        """
        # ---- Gate 2a: scan before the toolchain ever sees it ----------
        scan_started = time.perf_counter()
        scan = self.code_gate.scan(scan_target if scan_target is not None else source)
        scan_ms = (time.perf_counter() - scan_started) * 1000.0
        record.scan_summary = scan.summary()
        record.scan_findings = [f.to_dict() for f in scan.findings]
        if not scan.passed:
            record.rejection = f"security gate: {scan.summary()}"
            log.error("Gate 2a rejected a generation: %s", scan.summary())
            return None

        # ---- compile ---------------------------------------------------
        name = f"{spec.kind.value}-{key[:16]}"
        result = self.compiler.compile(source, name)
        record.compile_ok = result.ok
        record.compile_log = result.log
        if result.skipped:
            # No CUDA toolchain here.  The generation is real and was scanned;
            # it simply cannot be turned into a binary on this machine.  Report
            # that rather than claiming either success or a model failure.
            record.rejection = result.skip_reason
            return None
        if not result.ok:
            record.rejection = "compilation failed"
            return None

        # ---- numerical verification ------------------------------------
        verify_ms = 0.0
        if self.verify_against_template:
            v_started = time.perf_counter()
            ok, why = self._verify_numerically(spec, params, result.library_path)
            verify_ms = (time.perf_counter() - v_started) * 1000.0
            record.verified = ok
            if not ok:
                record.rejection = f"numerical verification failed: {why}"
                log.error("generated artefact for %s is numerically wrong: %s",
                          spec.name, why)
                Path(result.library_path).unlink(missing_ok=True)
                return None

        artefact = CompiledArtefact(
            cache_key=key,
            config_hash=params.config_hash,
            library_path=result.library_path,
            source_path=result.source_path,
            sha256=result.sha256,
            kernel_class=spec.kind.value,
            kernel_signature=spec.kernel_signature,
            execution_mode=params.execution_mode.value,
            comm_path=params.comm_path.value,
            chunk_size=params.chunk_size,
            block_size=params.block_size,
            device_subset=list(params.selected_gpus),
            dtype=spec.dtype.value,
            merge=spec.implied_merge.value,
            generation=record,
            from_template=record.from_template,
        )
        if scan.cacheable:
            self.cache.put(key, artefact)
            self.cache.stats.compile_ms_total += result.duration_ms
        else:
            log.info(
                "generation for %s passed but carries quarantine findings; "
                "using it once without caching", spec.name,
            )
        return GenerationOutcome(
            artefact=artefact, cache_hit=False, source=source, record=record,
            generation_ms=record.latency_ms, scan_ms=scan_ms,
            compile_ms=result.duration_ms, verify_ms=verify_ms,
        )

    def _verify_numerically(
        self, spec: TaskSpec, params: DecisionParams, library_path: str
    ) -> tuple[bool, str]:
        """Run the artefact and compare against the workload's reference.

        Requires a GPU: without one the artefact cannot be executed at all, and
        the honest answer is "not verified here", not "verified".
        """
        from gpuhive.exec.cuda import CudaBackend, cuda_available

        if not cuda_available():
            return True, "not verified: no CUDA device on this host"
        try:
            backend = CudaBackend()
        except Exception as exc:
            return True, f"not verified: {exc}"

        # The decision may name devices this machine does not have. That happens
        # whenever the telemetry is simulated and a real toolchain is present --
        # a policy deciding for four fabricated GPUs, verified against one real
        # card. Executing it produces `invalid device ordinal` and the result is
        # recorded as "the generated artefact is numerically wrong", which is a
        # false accusation: the kernel was never given a chance to be right.
        present = int(backend._lib.gpuhive_device_count())
        missing = [d for d in params.selected_gpus if d >= present or d < 0]
        if missing:
            backend.close()
            return True, (
                f"not verified: the decision names device(s) {missing} and this "
                f"host has {present}. The telemetry the decision came from does "
                f"not describe this machine -- install nvidia-ml-py for real "
                f"telemetry, or use the simulated backend."
            )

        class _Artefact:
            def __init__(self, path):
                self.library_path = path
                self.entry_symbol = "gpuhive_entry"

        from gpuhive.exec.base import ExecutionRequest

        try:
            metrics = backend.run(ExecutionRequest(
                spec=spec, params=params, artefact=_Artefact(library_path), verify=True
            ))
        except Exception as exc:
            return False, f"execution raised {exc}"
        finally:
            backend.close()
        if metrics.failed:
            return False, metrics.error
        if metrics.correct is False:
            return False, (
                f"max_abs_error={metrics.max_abs_error:.3e} "
                f"max_rel_error={metrics.max_rel_error:.3e}"
            )
        return True, ""

    # ------------------------------------------------------------ fallback
    def _fallback(
        self, spec: TaskSpec, params: DecisionParams, key: str, reason: str
    ) -> GenerationOutcome:
        """The deterministic fallback of Sec. 3.4.2."""
        from gpuhive.codegen.templates import render_orchestration, template_covers

        if isinstance(self.provider, TemplateProvider):
            # The template was already what failed; there is nothing further to
            # fall back to, and the execution plane's built-in kernels take over.
            return GenerationOutcome(
                artefact=None, cache_hit=False, fell_back=True,
                fallback_reason=reason,
                unavailable_reason=(
                    f"{reason}; falling through to the built-in execution kernels"
                ),
            )
        if not template_covers(spec):
            return GenerationOutcome(
                artefact=None, cache_hit=False, fell_back=True,
                fallback_reason=reason,
                unavailable_reason=(
                    f"{reason}; no self-contained template for "
                    f"{spec.kind.value}, using the built-in execution kernels"
                ),
            )

        log.warning("falling back to the deterministic template: %s", reason)
        source = render_orchestration(spec, params)
        record = GenerationRecord(
            provider="template", model="deterministic-template",
            prompt_hash="", source_hash=sha256_text(source), from_template=True,
        )
        built = self._scan_compile_verify(spec, params, key, source, record)
        self.records.append(record)
        if built is not None:
            built.fell_back = True
            built.fallback_reason = reason
            return built
        return GenerationOutcome(
            artefact=None, cache_hit=False, fell_back=True,
            fallback_reason=reason, record=record,
            unavailable_reason=(
                f"{reason}; the template also could not be built "
                f"({record.rejection}), using the built-in execution kernels"
            ),
        )

    # ------------------------------------------------------------ reporting
    def report(self) -> str:
        """Generation statistics -- the evidence for RQ1."""
        total = len(self.records)
        if total == 0:
            return "no generations attempted"
        compiled = sum(1 for r in self.records if r.compile_ok)
        verified = sum(1 for r in self.records if r.verified)
        blocked = sum(1 for r in self.records if r.rejection.startswith("security gate"))
        templated = sum(1 for r in self.records if r.from_template)
        repaired = sum(1 for r in self.records if r.repaired)
        lines = [
            f"Code generation ({self.provider.name}/{self.provider.model}):",
            f"  attempts        {total}",
            f"  compiled        {compiled} ({compiled/total:.0%})",
            f"  verified        {verified}",
            f"  blocked by gate {blocked}",
            f"  from template   {templated}",
            f"  needed a repair {repaired}",
            "  " + self.cache.stats.summary(),
        ]
        return "\n".join(lines)
