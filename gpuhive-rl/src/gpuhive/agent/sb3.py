"""Stable-Baselines3 adapter (Sec. 3.9.1).

    "PPO and TD3 from Stable-Baselines3 or RLlib"

The framework's own PPO exists because the decision plane must install with NumPy
alone (see the package README). This module is the other half of that sentence:
on a machine where torch and SB3 *are* available, the same environment can be
driven by a widely-used implementation.

That matters for a specific reason. A result produced only by an implementation
we wrote ourselves invites the obvious question — is the gain real, or is it an
artefact of our optimiser? Running the same environment under SB3's PPO and
getting the same answer is the cheapest available response, and it is why this
adapter reports the two side by side rather than replacing one with the other.

## What the adapter has to do

SB3's policies do not support the compound masked action space of Sec. 3.5.3
natively — a Dirichlet head over a variable subset is not one of its
distributions. Rather than pretend otherwise, the adapter flattens the action
into a Box and lets :meth:`SB3Wrapper.step` decode it under the mask, exactly as
the native environment does.

Be clear about what that costs: the SB3 policy samples a Gaussian and the
environment projects it onto the simplex, so the log-probability SB3 optimises is
not the log-probability of the action that ran. That is a real approximation, and
it is the same one TD3 makes (see :mod:`gpuhive.agent.alternatives`). It means
the SB3 comparison is a *sanity check on the environment and the reward*, not a
like-for-like comparison of optimisers. The native PPO, which represents the
action space exactly, is the one to report.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from gpuhive.core import (
    BLOCK_CHOICES, CHUNK_CHOICES, CommPath, ExecutionMode, MAX_DEVICES, OBS_DIM,
    get_logger,
)
from gpuhive.env import EnvConfig, SchedulingEnv

log = get_logger("gpuhive.agent.sb3")

#: Flattened action layout: participation logits, allocation logits, then four
#: scalars for chunk / block / mode / comm.
FLAT_ACTION_DIM = 2 * MAX_DEVICES + 4


def sb3_available() -> tuple[bool, str]:
    """Whether SB3 and torch can be imported here."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False, "torch is not installed (pip install torch)"
    try:
        import stable_baselines3  # noqa: F401
    except ImportError:
        return False, "stable-baselines3 is not installed (pip install stable-baselines3)"
    return True, ""


class SB3Wrapper:
    """Presents :class:`SchedulingEnv` with flat Box spaces.

    The feasibility mask is *not* discarded -- it is applied inside
    :meth:`step` when the flat action is decoded, so SB3 can never cause an
    infeasible configuration to reach the execution layer. What it loses is the
    ability to *sample* under the mask, which is why the native implementation
    exists.
    """

    def __init__(self, config: EnvConfig | None = None, tasks: Sequence[Any] | None = None,
                 env: SchedulingEnv | None = None):
        ok, why = sb3_available()
        if not ok:
            raise ImportError(f"the SB3 adapter needs its dependencies: {why}")
        import gymnasium as gym
        from gymnasium import spaces

        self.env = env or SchedulingEnv(config or EnvConfig(), tasks=tasks)
        # Observation includes the masks, so a custom feature extractor can use
        # them even though the action head cannot.
        self.observation_space = spaces.Box(
            -10.0, 10.0,
            (OBS_DIM + 2 * MAX_DEVICES + len(CHUNK_CHOICES) + len(BLOCK_CHOICES)
             + len(ExecutionMode) + len(CommPath),),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(-1.0, 1.0, (FLAT_ACTION_DIM,), dtype=np.float32)
        self.metadata = {"render_modes": []}
        self.render_mode = None
        self.spec = None
        self.reward_range = (-float("inf"), float("inf"))

    # --------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._flatten(obs), info

    def step(self, action):
        decoded = self._decode(np.asarray(action, dtype=float))
        obs, reward, terminated, truncated, info = self.env.step(decoded)
        return self._flatten(obs), reward, terminated, truncated, info

    def close(self):
        self.env.close()

    def render(self):
        self.env.render()

    # -------------------------------------------------------------- encoding
    @staticmethod
    def _flatten(obs: dict) -> np.ndarray:
        parts = [np.asarray(obs["obs"], dtype=np.float32)]
        for key, width in (
            ("device_mask", MAX_DEVICES), ("solo_mask", MAX_DEVICES),
            ("chunk_mask", len(CHUNK_CHOICES)), ("block_mask", len(BLOCK_CHOICES)),
            ("mode_mask", len(ExecutionMode)), ("comm_mask", len(CommPath)),
        ):
            row = np.zeros(width, dtype=np.float32)
            value = np.asarray(obs[key]).reshape(-1)
            row[: min(width, value.size)] = value[:width]
            parts.append(row)
        return np.concatenate(parts)

    @staticmethod
    def _decode(action: np.ndarray) -> dict:
        """Flat Box -> the environment's action dict.

        The environment then applies the mask, so an out-of-range choice is
        projected onto the nearest feasible one rather than executed.
        """
        action = action.reshape(-1)
        if action.size < FLAT_ACTION_DIM:
            action = np.pad(action, (0, FLAT_ACTION_DIM - action.size))
        tail = action[2 * MAX_DEVICES:]

        def index(value: float, n: int) -> int:
            return int(np.clip(round((value + 1.0) * 0.5 * (n - 1)), 0, n - 1))

        return {
            "participation": (action[:MAX_DEVICES] > 0.0).astype(np.int8),
            # exp of a bounded logit: positive, and spread enough that the
            # Dirichlet-equivalent shares are not all identical.
            "alpha": np.exp(np.clip(action[MAX_DEVICES:2 * MAX_DEVICES] * 3.0, -6, 6)),
            "chunk": index(tail[0], len(CHUNK_CHOICES)),
            "block": index(tail[1], len(BLOCK_CHOICES)),
            "mode": index(tail[2], len(ExecutionMode)),
            "comm": index(tail[3], len(CommPath)),
        }


def train_with_sb3(
    total_timesteps: int = 200_000,
    *,
    algorithm: str = "PPO",
    config: EnvConfig | None = None,
    n_envs: int = 8,
    seed: int = 0,
    **kwargs: Any,
):
    """Train the same environment with Stable-Baselines3.

    Returns the fitted SB3 model.  Its decisions can be evaluated through the
    normal harness by wrapping it in a :class:`~gpuhive.agent.policy.Policy`
    that calls ``model.predict`` and decodes with :meth:`SB3Wrapper._decode`.
    """
    ok, why = sb3_available()
    if not ok:
        raise ImportError(f"the SB3 adapter needs its dependencies: {why}")

    import stable_baselines3 as sb3
    from stable_baselines3.common.vec_env import DummyVecEnv

    from gpuhive_workloads import training_tasks

    base = config or EnvConfig(total_steps=total_timesteps)
    tasks = training_tasks(base.classes or None)

    def make(rank: int):
        from dataclasses import replace

        def factory():
            return SB3Wrapper(
                replace(base, seed=base.seed + 1000 * rank,
                        total_steps=max(1, base.total_steps // n_envs)),
                tasks=tasks,
            )

        return factory

    vec = DummyVecEnv([make(i) for i in range(n_envs)])
    cls = getattr(sb3, algorithm.upper(), None)
    if cls is None:
        raise KeyError(f"stable-baselines3 has no algorithm {algorithm!r}")
    model = cls("MlpPolicy", vec, seed=seed, verbose=1, **kwargs)
    log.info(
        "training with SB3 %s for %d timesteps. Note the action-space "
        "approximation documented in this module: use the native PPO for the "
        "reported result and this for cross-checking.",
        algorithm.upper(), total_timesteps,
    )
    model.learn(total_timesteps=total_timesteps)
    return model
