"""Canonical serialisation and SHA-256 helpers.

Two independent uses, both load-bearing for the security argument of Sec. 3.6.1:

1. ``config_hash`` -- a stable fingerprint of a decision-parameter object, so a
   configuration can be recognised as "the same one" across processes and runs.
2. ``sha256_file`` -- the integrity hash recomputed over a cached binary *before
   every reuse*, so a binary modified after caching is rejected rather than
   dispatched.

Canonicalisation matters: the same logical configuration must hash identically
regardless of dict ordering or float formatting, or the cache degenerates into a
miss-everything cache and the integrity check becomes meaningless.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

#: Floats are rounded to this many decimals before hashing.  Work shares are
#: sampled from a continuous Dirichlet head, so without quantisation two
#: physically identical configurations would never share a cache entry.
FLOAT_PRECISION = 6

_CHUNK = 1 << 20


def _canonicalise(obj: Any) -> Any:
    """Recursively convert *obj* into a deterministic JSON-safe structure."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"non-finite float {obj!r} cannot be canonicalised")
        rounded = round(obj, FLOAT_PRECISION)
        # -0.0 and 0.0 must hash identically.
        return rounded + 0.0
    if isinstance(obj, (list, tuple)):
        return [_canonicalise(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_canonicalise(v) for v in obj)
    if isinstance(obj, dict):
        return {str(k): _canonicalise(obj[k]) for k in sorted(obj, key=str)}
    if hasattr(obj, "to_dict"):
        return _canonicalise(obj.to_dict())
    if hasattr(obj, "value") and hasattr(obj, "name"):  # Enum
        return _canonicalise(obj.value)
    raise TypeError(f"cannot canonicalise {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Serialise *obj* to the one JSON string that represents it."""
    return json.dumps(
        _canonicalise(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_obj(obj: Any) -> str:
    """SHA-256 over the canonical JSON of *obj*."""
    return sha256_text(canonical_json(obj))


def sha256_file(path: str | Path) -> str:
    """Streaming SHA-256 of a file, for artefacts too large to hold in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(_CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def config_hash(payload: dict) -> str:
    """Fingerprint of a decision-parameter object.

    ``config_hash`` and ``fallback_used`` are excluded so that the hash is a
    function of the *decision*, not of the record that carries it.
    """
    filtered = {k: v for k, v in payload.items() if k not in ("config_hash", "fallback_used")}
    return sha256_obj(filtered)


def cache_key(
    *,
    kernel_class: str,
    kernel_signature: str,
    execution_mode: str,
    comm_path: str,
    chunk_size: int,
    block_size: int,
    device_subset: tuple[int, ...] | list[int],
    dtype: str,
    merge: str,
    share_bucket: tuple[int, ...] | list[int],
    contract_version: str,
) -> str:
    """Key under which a compiled artefact is stored (Sec. 3.4.2).

    Deliberately *not* keyed on the exact float shares: generated orchestration
    code takes the shares as runtime arguments, so two tasks differing only in
    their split ratios can share one binary.  ``share_bucket`` carries a coarse
    quantisation of the shares anyway, because a very different balance can push
    the generator towards a different code shape (e.g. a device receiving a zero
    share is dropped from the generated launch sequence entirely).
    """
    return sha256_obj(
        {
            "kernel_class": kernel_class,
            "kernel_signature": kernel_signature,
            "execution_mode": execution_mode,
            "comm_path": comm_path,
            "chunk_size": int(chunk_size),
            "block_size": int(block_size),
            "device_subset": sorted(int(d) for d in device_subset),
            "dtype": dtype,
            "merge": merge,
            "share_bucket": [int(b) for b in share_bucket],
            "contract_version": contract_version,
        }
    )
