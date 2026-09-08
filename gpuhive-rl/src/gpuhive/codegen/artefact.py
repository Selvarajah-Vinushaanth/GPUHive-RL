"""What the code-generation plane produces and hands to the execution plane.

The only interface between the two planes is a *compiled, validated binary*
(Sec. 3.1).  :class:`CompiledArtefact` is that binary plus the provenance needed
to verify it, attribute it, and decide whether it may be reused.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Mapping

from gpuhive.core import CONTRACT_VERSION, DecisionParams


@dataclass
class GenerationRecord:
    """How one piece of source came to exist.

    Kept separate from the artefact because a generation can fail, be rejected
    by Gate 2a, or fail to compile, and each of those is worth counting even
    though no artefact results.  The evaluation reports generation success rate
    and rejection reasons from these records.
    """

    provider: str
    model: str
    prompt_hash: str
    source_hash: str
    generated_at: float = field(default_factory=time.time)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempt: int = 1
    repaired: bool = False
    from_template: bool = False
    scan_summary: str = ""
    scan_findings: list[dict] = field(default_factory=list)
    compile_ok: bool | None = None
    compile_log: str = ""
    verified: bool | None = None
    rejection: str = ""

    @property
    def succeeded(self) -> bool:
        return bool(self.compile_ok) and self.verified is not False and not self.rejection

    def to_dict(self) -> dict:
        out = asdict(self)
        out["succeeded"] = self.succeeded
        return out


@dataclass
class CompiledArtefact:
    """A compiled, sealed, reusable binary.

    ``config_hash`` ties it to the decision it implements and ``cache_key`` to
    the class of decisions it can serve.  The two differ on purpose: the shares
    are runtime arguments to the generated code, so one binary serves every
    split ratio of the same shape, and the cache key omits the exact ratios while
    the config hash does not.
    """

    cache_key: str
    config_hash: str
    library_path: str
    source_path: str
    entry_symbol: str = "gpuhive_entry"
    sha256: str = ""
    kernel_class: str = ""
    kernel_signature: str = ""
    execution_mode: str = ""
    comm_path: str = ""
    chunk_size: int = 1
    block_size: int = 256
    device_subset: list[int] = field(default_factory=list)
    dtype: str = "fp32"
    merge: str = "concat"
    contract_version: str = CONTRACT_VERSION
    created_at: float = field(default_factory=time.time)
    last_used_at: float = 0.0
    use_count: int = 0
    generation: GenerationRecord | None = None
    #: True when this artefact came from the deterministic template rather than
    #: from an LLM.  Reported separately so a result is never attributed to code
    #: generation that a template actually produced.
    from_template: bool = False

    @property
    def path(self) -> Path:
        return Path(self.library_path)

    def exists(self) -> bool:
        return self.path.is_file()

    def touch(self) -> None:
        self.last_used_at = time.time()
        self.use_count += 1

    def to_dict(self) -> dict:
        out = asdict(self)
        if self.generation is not None:
            out["generation"] = self.generation.to_dict()
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CompiledArtefact":
        payload = dict(payload)
        gen = payload.pop("generation", None)
        known = {f for f in cls.__dataclass_fields__}
        artefact = cls(**{k: v for k, v in payload.items() if k in known})
        if gen:
            artefact.generation = GenerationRecord(
                **{k: v for k, v in gen.items()
                   if k in GenerationRecord.__dataclass_fields__}
            )
        return artefact

    def matches(self, params: DecisionParams) -> bool:
        """Whether this artefact can serve *params*.

        Shares are deliberately not compared: they are passed to the generated
        code at call time.  Everything that changes the *shape* of the emitted
        code is compared.
        """
        return (
            self.contract_version == params.contract_version
            and self.execution_mode == params.execution_mode.value
            and self.comm_path == params.comm_path.value
            and self.chunk_size == params.chunk_size
            and self.block_size == params.block_size
            and sorted(self.device_subset) == sorted(params.selected_gpus)
        )
