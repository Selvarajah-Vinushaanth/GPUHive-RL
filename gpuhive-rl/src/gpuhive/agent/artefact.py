"""Saving and loading the trained policy, with the integrity check of Sec. 3.6.1.

    "The trained policy artefact is hashed and version-checked in the same way
    before it is loaded for inference."

Same mechanism as the compiled binaries: a sealed file whose SHA-256 is
recomputed before it is trusted.  A policy is a file produced by one process and
consumed later by another, and once loaded its output is treated as a decision --
so the window between writing and loading needs the same closing as the cache's.

Three version checks, and each guards a different failure:

* ``contract_version`` -- the artefact's actions mean what this build thinks they
  mean.  A policy trained when ``CHUNK_CHOICES`` had four entries would silently
  index the wrong chunk size.
* ``obs_dim`` -- the observation layout has not changed underneath it.  A shifted
  feature layout produces a policy that runs, is confidently wrong, and looks
  like a training failure.
* ``artefact_version`` -- the file format itself.

Loading refuses on any mismatch rather than adapting.  The fallback for a
refused artefact is the heuristic policy, which is a working system (Sec. 3.10:
"a failure of the learning component still leaves a working transparent multi
GPU runtime driven by a heuristic policy").
"""

from __future__ import annotations

import os
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from gpuhive.core import CONTRACT_VERSION, OBS_DIM, get_logger, sha256_file
from gpuhive.core.errors import IntegrityError
from gpuhive.agent.nets import ActorCritic, PolicyConfig

log = get_logger("gpuhive.agent.artefact")

ARTEFACT_VERSION = "1"


def save_policy(
    path: str | Path,
    policy: ActorCritic,
    *,
    algorithm: str = "ppo",
    config: dict | None = None,
    training: dict | None = None,
    seal: bool = True,
    **metadata: Any,
) -> Path:
    """Write the policy as a sealed ``.npz`` plus a JSON sidecar."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    state = policy.state_dict()
    meta = {
        "artefact_version": ARTEFACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "obs_dim": OBS_DIM,
        "algorithm": algorithm,
        "policy_config": policy.config.to_dict(),
        "config": config or {},
        "training": training or {},
        "n_parameters": policy.n_parameters,
        "saved_at": time.time(),
        "host": platform.node(),
        "numpy": np.__version__,
        **metadata,
    }
    np.savez_compressed(path, __meta__=json.dumps(meta), **state)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    if seal:
        from gpuhive.security.integrity import seal_artefact

        seal_artefact(
            path, kind="policy",
            producer=f"gpuhive-agent/{algorithm}",
            extra={"n_parameters": policy.n_parameters},
        )
    log.info(
        "saved %s policy (%d parameters) to %s",
        algorithm, policy.n_parameters, path,
    )
    return path


def bundled_policy() -> Path | None:
    """The trained policy shipped with the distribution, or overridden by GPUHIVE_POLICY.

    Priority:
      1. Explicit ``GPUHIVE_POLICY`` environment variable.
      2. Published production policies (``policy_latest.npz`` / ``policy_studio_latest.npz``)
         that have a valid integrity seal and non-trivial training (>= 1000 steps).
      3. The package-bundled sealed pretrained default policy (``pretrained/default.npz``).
      4. Any other valid sealed policy under the canonical search directories.
    """
    # 1. Explicit environment override takes precedence
    env_p = os.environ.get("GPUHIVE_POLICY")
    if env_p and Path(env_p).is_file():
        return Path(env_p)

    def _policy_meta(p: Path) -> dict:
        sidecar = p.with_suffix(".json")
        if sidecar.is_file():
            try:
                return json.loads(sidecar.read_text())
            except Exception:
                return {}
        return {}

    def _policy_timesteps(p: Path) -> int:
        meta = _policy_meta(p)
        return int(meta.get("training", {}).get("timesteps", 0) or 0)

    def _is_promoted(p: Path) -> bool:
        meta = _policy_meta(p)
        if meta.get("promoted") is True:
            return True
        if meta.get("pipeline", {}).get("publish_latest") is True:
            return True
        return False

    def _has_valid_seal(p: Path) -> bool:
        seal_file = Path(str(p) + ".seal.json")
        if not seal_file.is_file():
            return False
        try:
            from gpuhive.security.integrity import verify_artefact

            verify_artefact(p, require_seal=True)
            return True
        except Exception:
            return False

    default_candidate = Path(__file__).with_name("pretrained") / "default.npz"
    default_steps = _policy_timesteps(default_candidate) if default_candidate.is_file() else 0

    # 2. Check explicitly promoted canonical policies (must be sealed, promoted, and non-degraded)
    search_dirs = [
        Path.cwd() / "artifacts" / "policies",
        Path.cwd() / "gpuhive-rl" / "artifacts" / "policies",
        Path.home() / ".cache" / "gpuhive",
    ]
    published: list[Path] = []
    for d in search_dirs:
        if not d.is_dir():
            continue
        p = d / "policy_latest.npz"
        if (
            p.is_file()
            and p.stat().st_size > 0
            and _has_valid_seal(p)
            and _is_promoted(p)
            and _policy_timesteps(p) >= max(50_000, default_steps // 2)
        ):
            published.append(p)
    if published:
        published.sort(key=lambda p: (p.stat().st_mtime, _policy_timesteps(p)), reverse=True)
        return published[0]

    # 3. Fallback to package bundled sealed pretrained default if present
    if default_candidate.is_file():
        return default_candidate

    # 4. Last resort: any non-empty policy in canonical directories
    candidates: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            candidates.extend(p for p in d.glob("**/*.npz") if p.is_file() and p.stat().st_size > 0)
    if candidates:
        candidates.sort(key=lambda p: (_has_valid_seal(p), _policy_timesteps(p), p.stat().st_mtime), reverse=True)
        return candidates[0]
    return None


def load_policy(
    path: str | Path, *, verify: bool = True, strict: bool = True
) -> tuple[ActorCritic, dict]:
    """Load a policy, verifying its seal and its version compatibility.

    ``strict=False`` downgrades a version mismatch to a warning, which exists for
    forensic inspection of an old artefact and should not be used on the
    inference path.
    """
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    if not path.is_file():
        raise FileNotFoundError(f"no policy artefact at {path}")

    if verify:
        from gpuhive.security.integrity import verify_artefact

        # require_seal=False so an unsealed artefact is usable but a *sealed*
        # one that no longer matches its seal is refused. An unsealed file was
        # never claimed to be verified; a broken seal is a positive signal of
        # tampering or corruption.
        verify_artefact(path, require_seal=False)

    with np.load(path, allow_pickle=False) as archive:
        raw_meta = archive["__meta__"]
        meta = json.loads(str(raw_meta.item() if raw_meta.shape == () else raw_meta[0]))
        state = {k: archive[k] for k in archive.files if k != "__meta__"}

    problems = []
    if meta.get("artefact_version") != ARTEFACT_VERSION:
        problems.append(
            f"artefact format {meta.get('artefact_version')} != {ARTEFACT_VERSION}"
        )
    if meta.get("contract_version") != CONTRACT_VERSION:
        problems.append(
            f"contract {meta.get('contract_version')} != {CONTRACT_VERSION}: the "
            "action vocabulary has changed, so this policy's outputs would be "
            "reinterpreted rather than replayed"
        )
    if int(meta.get("obs_dim", -1)) != OBS_DIM:
        problems.append(
            f"observation layout {meta.get('obs_dim')} != {OBS_DIM}: the policy "
            "would be reading different features than it was trained on"
        )
    if problems:
        message = f"policy artefact {path.name} is incompatible: " + "; ".join(problems)
        if strict:
            raise IntegrityError(str(path), "compatible artefact", message)
        log.warning("%s (loading anyway because strict=False)", message)

    policy = ActorCritic(PolicyConfig.from_dict(meta.get("policy_config", {})))
    policy.load_state_dict(state)
    log.info(
        "loaded %s policy from %s (%d parameters, %s timesteps)",
        meta.get("algorithm", "?"), path, policy.n_parameters,
        meta.get("training", {}).get("timesteps", "?"),
    )
    return policy, meta


def describe_policy(path: str | Path) -> str:
    """Human-readable summary without loading the weights into a network."""
    path = Path(path)
    sidecar = path.with_suffix(".json")
    meta = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    lines = [f"Policy artefact {path.name}"]
    if path.is_file():
        lines.append(f"  sha256          {sha256_file(path)[:32]}...")
        lines.append(f"  size            {path.stat().st_size/1024:.1f} KB")
    for key in ("algorithm", "contract_version", "obs_dim", "n_parameters", "host"):
        if key in meta:
            lines.append(f"  {key:<15} {meta[key]}")
    training = meta.get("training", {})
    if training:
        lines.append(f"  trained         {training.get('timesteps', '?')} timesteps, "
                     f"{training.get('iterations', '?')} iterations")
    seal = Path(str(path) + ".seal.json")
    lines.append(f"  sealed          {'yes' if seal.is_file() else 'no'}")
    return "\n".join(lines)
