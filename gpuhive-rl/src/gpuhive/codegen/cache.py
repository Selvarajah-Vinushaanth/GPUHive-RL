"""The compiled-code cache, with Gate 2b on every hit (Sec. 3.4.2, Fig. 4).

    "On a cache hit -- expected to be the common case once the cache has warmed
    up -- the cached binary is dispatched immediately and the LLM is never
    invoked, so the added latency over the original two plane design is
    negligible."

and, from Sec. 3.6.1:

    "before a cache hit is dispatched to the execution layer, the stored hash is
    recomputed and compared, so a binary that has been modified after caching --
    whether through corruption or tampering -- is rejected and regenerated rather
    than executed."

Those two sentences are in tension: the first wants the hit to be nearly free,
the second wants a hash recomputed over the binary every time.  The resolution
implemented here is to actually do the hash, and measure it.  For a
few-hundred-kilobyte artefact SHA-256 costs tens of microseconds against a
generation cost of seconds, so the check is real and the claim that hits are
cheap survives.  ``CacheStats.mean_verify_ms`` reports the price so it never has
to be asserted.

The index itself is sealed too.  An attacker who can rewrite the index can point
a cache key at a different binary without touching either file, so the index is
hashed exactly as the artefacts are.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from gpuhive.core import (
    CONTRACT_VERSION,
    DecisionParams,
    TaskSpec,
    cache_key as compute_cache_key,
    get_logger,
    sha256_file,
)
from gpuhive.core.errors import IntegrityError
from gpuhive.codegen.artefact import CompiledArtefact

log = get_logger("gpuhive.codegen.cache")

INDEX_NAME = "index.json"


@dataclass
class CacheStats:
    """Cache behaviour over a run.

    ``hit_rate`` over training is the convergence diagnostic Sec. 3.4.1 asks for:
    "early episodes pay generation cost often, later ones rarely, which is itself
    tracked as a diagnostic of training progress".
    """

    hits: int = 0
    misses: int = 0
    stores: int = 0
    integrity_rejections: int = 0
    evictions: int = 0
    verify_ms_total: float = 0.0
    verify_count: int = 0
    generation_ms_total: float = 0.0
    compile_ms_total: float = 0.0

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0

    @property
    def mean_verify_ms(self) -> float:
        return self.verify_ms_total / self.verify_count if self.verify_count else 0.0

    @property
    def amortised_generation_ms(self) -> float:
        """Generation + compilation cost divided over every lookup it served.

        The number that answers "does putting an LLM in the runtime path
        reintroduce per-task latency?".
        """
        total = self.generation_ms_total + self.compile_ms_total
        return total / self.lookups if self.lookups else 0.0

    def to_dict(self) -> dict:
        return {
            "hits": self.hits, "misses": self.misses, "stores": self.stores,
            "lookups": self.lookups, "hit_rate": self.hit_rate,
            "integrity_rejections": self.integrity_rejections,
            "evictions": self.evictions,
            "mean_verify_ms": self.mean_verify_ms,
            "generation_ms_total": self.generation_ms_total,
            "compile_ms_total": self.compile_ms_total,
            "amortised_generation_ms": self.amortised_generation_ms,
        }

    def summary(self) -> str:
        return (
            f"cache: {self.hits}/{self.lookups} hits ({self.hit_rate:.1%}), "
            f"{self.stores} stored, {self.integrity_rejections} rejected on integrity, "
            f"verify {self.mean_verify_ms:.3f} ms mean, "
            f"generation amortised to {self.amortised_generation_ms:.2f} ms/task"
        )


class CodeCache:
    """Content-addressed store of compiled orchestration artefacts.

    Parameters
    ----------
    root:
        Directory holding artefacts and the sealed index.
    max_entries:
        Least-recently-used eviction bound.  The cache is keyed on
        (kernel class, mode, comm path, chunk, block, device subset, dtype,
        merge, coarse share bucket), so its natural size is bounded by the
        configuration space the policy actually visits -- a few hundred entries
        in practice.  The bound exists so a badly-behaved policy that emits a
        never-repeating configuration cannot fill the disk.
    verify_on_hit:
        Recompute the SHA-256 before dispatching. Defaults to true and should
        stay true: turning it off removes Gate 2b.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        max_entries: int = 2048,
        verify_on_hit: bool = True,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_entries = int(max_entries)
        self.verify_on_hit = bool(verify_on_hit)
        self.stats = CacheStats()
        self._entries: dict[str, CompiledArtefact] = {}
        self._load_index()

    # ------------------------------------------------------------------ keys
    @staticmethod
    def key_for(spec: TaskSpec, params: DecisionParams) -> str:
        """The cache key of Sec. 3.4.2.

        Note what is *absent*: the exact share vector.  Shares are runtime
        arguments to the generated code, so one artefact serves every ratio of
        the same shape.  A coarse 5% bucketing of the shares is included because
        a device given a zero share is dropped from the emitted launch sequence
        entirely, which is a different code shape.
        """
        return compute_cache_key(
            kernel_class=spec.kind.value,
            kernel_signature=spec.kernel_signature,
            execution_mode=params.execution_mode.value,
            comm_path=params.comm_path.value,
            chunk_size=params.chunk_size,
            block_size=params.block_size,
            device_subset=params.selected_gpus,
            dtype=spec.dtype.value,
            merge=spec.implied_merge.value,
            share_bucket=params.share_bucket,
            contract_version=params.contract_version,
        )

    # ---------------------------------------------------------------- lookup
    def get(self, key: str) -> CompiledArtefact | None:
        """Look up *key*, verifying integrity before returning a hit.

        A hit whose artefact fails verification is counted as an integrity
        rejection, evicted, and reported as a **miss** -- the caller regenerates
        rather than being handed an unverified binary, which is exactly the
        behaviour Sec. 3.7 step 7 specifies.
        """
        artefact = self._entries.get(key)
        if artefact is None:
            self.stats.misses += 1
            return None
        if not artefact.exists():
            log.warning("cache entry %s lost its artefact; evicting", key[:12])
            self._evict(key)
            self.stats.misses += 1
            return None

        if self.verify_on_hit:
            started = time.perf_counter()
            actual = sha256_file(artefact.path)
            elapsed = (time.perf_counter() - started) * 1000.0
            self.stats.verify_ms_total += elapsed
            self.stats.verify_count += 1
            if actual != artefact.sha256:
                self.stats.integrity_rejections += 1
                log.error(
                    "Gate 2b: cached artefact %s hash mismatch "
                    "(stored %s..., recomputed %s...); regenerating",
                    artefact.path.name, artefact.sha256[:12], actual[:12],
                )
                self._quarantine(key, artefact)
                self.stats.misses += 1
                return None
            from gpuhive.security.integrity import verify_artefact

            try:
                verify_artefact(artefact.library_path, expected_sha256=artefact.sha256)
            except IntegrityError as exc:
                self.stats.integrity_rejections += 1
                log.error("Gate 2b: %s", exc)
                self._quarantine(key, artefact)
                self.stats.misses += 1
                return None

        if artefact.contract_version != CONTRACT_VERSION:
            log.info(
                "cache entry %s was built under contract %s, current is %s; "
                "evicting rather than reinterpreting",
                key[:12], artefact.contract_version, CONTRACT_VERSION,
            )
            self._evict(key)
            self.stats.misses += 1
            return None

        artefact.touch()
        self.stats.hits += 1
        self._save_index()
        return artefact

    def lookup(self, spec: TaskSpec, params: DecisionParams) -> CompiledArtefact | None:
        return self.get(self.key_for(spec, params))

    # ----------------------------------------------------------------- store
    def put(
        self,
        key: str,
        artefact: CompiledArtefact,
        *,
        seal: bool = True,
    ) -> CompiledArtefact:
        """Store an artefact, sealing it so future hits can be verified."""
        if not artefact.exists():
            raise FileNotFoundError(f"cannot cache missing artefact {artefact.library_path}")
        if not artefact.sha256:
            artefact.sha256 = sha256_file(artefact.path)
        artefact.cache_key = key
        if seal:
            from gpuhive.security.integrity import seal_artefact

            seal_artefact(
                artefact.library_path,
                kind="binary",
                config_hash=artefact.config_hash,
                cache_key=key,
                producer=(
                    artefact.generation.provider if artefact.generation else "unknown"
                ),
                scan_summary=(
                    artefact.generation.scan_summary if artefact.generation else ""
                ),
            )
        self._entries[key] = artefact
        self.stats.stores += 1
        if artefact.generation is not None:
            self.stats.generation_ms_total += artefact.generation.latency_ms
        self._enforce_bound()
        self._save_index()
        log.info(
            "cached %s (%s, %s)", key[:12], artefact.kernel_class,
            "template" if artefact.from_template else
            (artefact.generation.provider if artefact.generation else "unknown"),
        )
        return artefact

    # -------------------------------------------------------------- eviction
    def _evict(self, key: str) -> None:
        artefact = self._entries.pop(key, None)
        if artefact is None:
            return
        self.stats.evictions += 1
        for path in (Path(artefact.library_path), Path(artefact.source_path),
                     Path(artefact.library_path + ".seal.json")):
            try:
                path.unlink(missing_ok=True)
            except OSError:  # pragma: no cover
                pass
        self._save_index()

    def _quarantine(self, key: str, artefact: CompiledArtefact) -> None:
        """Move a failed artefact aside rather than deleting it.

        A binary that failed its hash check is evidence: it should be available
        for inspection, not silently removed. It is moved out of the cache
        directory so it can never be dispatched again.
        """
        quarantine = self.root / "quarantine"
        quarantine.mkdir(exist_ok=True)
        try:
            target = quarantine / f"{key[:16]}-{int(time.time())}.so"
            shutil.move(artefact.library_path, target)
            (quarantine / f"{target.name}.reason.txt").write_text(
                f"integrity check failed at {time.ctime()}\n"
                f"stored sha256: {artefact.sha256}\n"
                f"cache key: {key}\n"
                f"config hash: {artefact.config_hash}\n"
            )
            log.warning("quarantined %s -> %s", artefact.library_path, target)
        except OSError as exc:  # pragma: no cover
            log.error("could not quarantine %s: %s", artefact.library_path, exc)
        self._entries.pop(key, None)
        self.stats.evictions += 1
        self._save_index()

    def _enforce_bound(self) -> None:
        while len(self._entries) > self.max_entries:
            oldest = min(
                self._entries.items(),
                key=lambda kv: (kv[1].last_used_at or kv[1].created_at),
            )[0]
            log.debug("evicting %s to stay within %d entries", oldest[:12], self.max_entries)
            self._evict(oldest)

    # ----------------------------------------------------------------- index
    @property
    def index_path(self) -> Path:
        return self.root / INDEX_NAME

    def _load_index(self) -> None:
        if not self.index_path.is_file():
            return
        try:
            from gpuhive.security.integrity import verify_artefact

            verify_artefact(self.index_path, require_seal=False)
            payload = json.loads(self.index_path.read_text())
        except (IntegrityError, ValueError, OSError) as exc:
            log.error(
                "cache index at %s is unusable (%s); starting with an empty cache "
                "rather than trusting it", self.index_path, exc,
            )
            return
        if payload.get("contract_version") != CONTRACT_VERSION:
            log.info(
                "cache index was written under contract %s, current is %s; discarding",
                payload.get("contract_version"), CONTRACT_VERSION,
            )
            return
        for key, entry in payload.get("entries", {}).items():
            try:
                self._entries[key] = CompiledArtefact.from_dict(entry)
            except Exception as exc:  # pragma: no cover
                log.warning("skipping malformed cache entry %s: %s", key[:12], exc)
        log.debug("loaded %d cache entries", len(self._entries))

    def _save_index(self) -> None:
        payload = {
            "contract_version": CONTRACT_VERSION,
            "written_at": time.time(),
            "entries": {k: a.to_dict() for k, a in self._entries.items()},
        }
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1))
        os.replace(tmp, self.index_path)
        try:
            from gpuhive.security.integrity import seal_artefact

            seal_artefact(self.index_path, kind="index", producer="gpuhive-codegen")
        except Exception as exc:  # pragma: no cover
            log.debug("could not seal cache index: %s", exc)

    # ------------------------------------------------------------ inspection
    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[CompiledArtefact]:
        return iter(self._entries.values())

    def entries(self) -> dict[str, CompiledArtefact]:
        return dict(self._entries)

    def clear(self) -> None:
        for key in list(self._entries):
            self._evict(key)

    def report(self) -> str:
        lines = [self.stats.summary(), f"  {len(self._entries)} entries in {self.root}"]
        by_provider: dict[str, int] = {}
        for artefact in self._entries.values():
            provider = (
                "template" if artefact.from_template
                else (artefact.generation.provider if artefact.generation else "unknown")
            )
            by_provider[provider] = by_provider.get(provider, 0) + 1
        for provider, count in sorted(by_provider.items()):
            lines.append(f"    {provider:<16} {count}")
        return "\n".join(lines)
