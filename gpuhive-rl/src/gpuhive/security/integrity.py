"""Gate 2b: artefact integrity (Sec. 3.6.1; Fig. 4's purple arrow).

    "Cached compiled binaries are keyed not only on the configuration but on a
    SHA-256 hash computed over the binary at the time it was validated and
    cached; before a cache hit is dispatched to the execution layer, the stored
    hash is recomputed and compared, so a binary that has been modified after
    caching -- whether through corruption or tampering -- is rejected and
    regenerated rather than executed.  The trained policy artefact is hashed and
    version-checked in the same way before it is loaded for inference."

Two artefact kinds share one mechanism: compiled binaries and serialised
policies.  Both are files produced by one process and consumed later by another,
which is exactly the window in which corruption or tampering can occur, and both
are dispatched without further inspection once accepted -- so the hash check is
the last thing standing between the file on disk and the GPU.

The record is stored *beside* the artefact rather than inside it, so verification
never has to parse the artefact to check it.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Mapping

from gpuhive.core import get_logger, sha256_file, sha256_obj
from gpuhive.core.errors import IntegrityError
from gpuhive.core.version import CONTRACT_VERSION

log = get_logger("gpuhive.security.integrity")

#: Suffix of the sidecar record written next to every sealed artefact.
SEAL_SUFFIX = ".seal.json"

#: Bumped if the seal format changes.
SEAL_FORMAT = "1"


@dataclass
class IntegrityRecord:
    """The seal written beside an artefact when it is accepted.

    ``metadata_hash`` covers the record's own descriptive fields, so an attacker
    cannot swap in a different artefact *and* rewrite the seal to match without
    the mismatch being visible to anything holding the expected metadata (the
    cache index, which is itself sealed).
    """

    path: str
    sha256: str
    size_bytes: int
    sealed_at: float
    kind: str = "binary"            # "binary" | "policy" | "source" | "index"
    config_hash: str = ""
    cache_key: str = ""
    contract_version: str = CONTRACT_VERSION
    format_version: str = SEAL_FORMAT
    producer: str = ""
    scan_summary: str = ""
    metadata_hash: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def _metadata(self) -> dict:
        return {
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "kind": self.kind,
            "config_hash": self.config_hash,
            "cache_key": self.cache_key,
            "contract_version": self.contract_version,
            "format_version": self.format_version,
            "producer": self.producer,
        }

    def finalise(self) -> "IntegrityRecord":
        self.metadata_hash = sha256_obj(self._metadata())
        return self

    def metadata_intact(self) -> bool:
        return bool(self.metadata_hash) and self.metadata_hash == sha256_obj(self._metadata())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "IntegrityRecord":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


def _seal_path(artefact: str | Path) -> Path:
    return Path(str(artefact) + SEAL_SUFFIX)


def seal_artefact(
    path: str | Path,
    *,
    kind: str = "binary",
    config_hash: str = "",
    cache_key: str = "",
    producer: str = "",
    scan_summary: str = "",
    extra: Mapping[str, Any] | None = None,
) -> IntegrityRecord:
    """Hash *path* and write its seal.  Call this the moment an artefact is accepted."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"cannot seal missing artefact {path}")
    record = IntegrityRecord(
        path=str(path),
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        sealed_at=time.time(),
        kind=kind,
        config_hash=config_hash,
        cache_key=cache_key,
        producer=producer,
        scan_summary=scan_summary,
        extra=dict(extra or {}),
    ).finalise()
    _seal_path(path).write_text(json.dumps(record.to_dict(), indent=2))
    log.debug("sealed %s (%s...)", path.name, record.sha256[:12])
    return record


def verify_artefact(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_config_hash: str | None = None,
    require_seal: bool = True,
) -> IntegrityRecord:
    """Recompute the hash and compare.  Raises :class:`IntegrityError` on mismatch.

    This is the call on the hot path of a cache hit.  It reads the artefact once
    -- for a few-hundred-kilobyte cubin that is tens of microseconds, which is
    the price of not dispatching an unverified binary.
    """
    path = Path(path)
    if not path.is_file():
        raise IntegrityError(str(path), expected_sha256 or "?", "<missing>",
                             reason="artefact file is missing")

    seal_file = _seal_path(path)
    record: IntegrityRecord | None = None
    if seal_file.is_file():
        try:
            record = IntegrityRecord.from_dict(json.loads(seal_file.read_text()))
        except Exception as exc:
            raise IntegrityError(str(path), expected_sha256 or "?", str(exc),
                                 reason="seal is unreadable")
    elif require_seal:
        raise IntegrityError(str(path), expected_sha256 or "?", "<none>",
                             reason="no integrity seal")

    actual = sha256_file(path)

    if record is not None:
        if not record.metadata_intact():
            raise IntegrityError(str(path), record.metadata_hash, "<recomputed>",
                                 reason="seal metadata was altered")
        if record.contract_version != CONTRACT_VERSION:
            raise IntegrityError(
                str(path), CONTRACT_VERSION, record.contract_version,
                reason="artefact was sealed under a different contract version",
            )
        if record.sha256 != actual:
            raise IntegrityError(str(path), record.sha256, actual,
                                 reason="content hash mismatch")
        if record.size_bytes != path.stat().st_size:
            raise IntegrityError(
                str(path), f"{record.size_bytes} bytes",
                f"{path.stat().st_size} bytes", reason="size mismatch",
            )
    if expected_sha256 and expected_sha256 != actual:
        raise IntegrityError(str(path), expected_sha256, actual,
                             reason="content hash differs from the expected value")
    if (
        expected_config_hash
        and record is not None
        and record.config_hash
        and record.config_hash != expected_config_hash
    ):
        raise IntegrityError(str(path), expected_config_hash, record.config_hash,
                             reason="artefact implements a different configuration")

    return record or IntegrityRecord(
        path=str(path),
        sha256=actual,
        size_bytes=path.stat().st_size,
        sealed_at=0.0,
        kind="unsealed",
    )


class ArtefactIntegrity:
    """Seal-and-verify helper with counters, for the reliability metric.

    The evaluation reports "number of execution failures, memory errors, and
    fallback activations" (Table 4) and "security validation coverage".  Counting
    verifications here rather than at each call site means the numbers cannot
    diverge from what actually happened.
    """

    def __init__(self, *, require_seal: bool = True):
        self.require_seal = bool(require_seal)
        self.verified = 0
        self.rejected = 0
        self.sealed = 0
        self.rejections: list[str] = []

    def seal(self, path: str | Path, **kwargs) -> IntegrityRecord:
        record = seal_artefact(path, **kwargs)
        self.sealed += 1
        return record

    def verify(self, path: str | Path, **kwargs) -> IntegrityRecord | None:
        """Verify, counting the outcome.  Returns ``None`` on rejection."""
        kwargs.setdefault("require_seal", self.require_seal)
        try:
            record = verify_artefact(path, **kwargs)
            self.verified += 1
            return record
        except IntegrityError as exc:
            self.rejected += 1
            self.rejections.append(str(exc))
            log.error("Gate 2b rejected %s: %s", path, exc)
            return None

    def verify_or_raise(self, path: str | Path, **kwargs) -> IntegrityRecord:
        record = self.verify(path, **kwargs)
        if record is None:
            raise IntegrityError(str(path), "sealed", "mismatch",
                                 reason="verification failed")
        return record

    @property
    def stats(self) -> dict:
        total = self.verified + self.rejected
        return {
            "sealed": self.sealed,
            "verified": self.verified,
            "rejected": self.rejected,
            "rejection_rate": (self.rejected / total) if total else 0.0,
        }
