"""Running several environments in lockstep.

PPO needs a batch of trajectories per update, and one environment produces one
step at a time.  The cost-model backend is CPU-bound and cheap enough that a
synchronous vector is the right shape: it avoids the process-boundary cost of a
subprocess vector for an environment whose step is measured in microseconds.

Each sub-environment gets its own seed *and its own machine snapshot*, so a batch
spans different background-load conditions rather than repeating one.  That is
what makes the gradient reflect the distribution the policy will meet rather than
one draw from it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Sequence

import numpy as np

from gpuhive.core import get_logger
from gpuhive.env.scheduling_env import EnvConfig, SchedulingEnv

log = get_logger("gpuhive.env.vector")


class SyncVectorEnv:
    """A batch of :class:`SchedulingEnv` stepped together."""

    def __init__(
        self,
        n_envs: int = 8,
        config: EnvConfig | None = None,
        factory: Callable[[int], SchedulingEnv] | None = None,
        tasks: Sequence[Any] | None = None,
    ):
        self.n_envs = max(1, int(n_envs))
        base = config or EnvConfig()
        # `total_steps` is the budget for the *run*, but each sub-environment
        # advances its own curriculum counter by one per step.  Without dividing
        # it here, an 8-way vector would only ever reach an eighth of the way
        # through the curriculum and the agent would never see the small tasks
        # or the background load that the later stages exist to introduce -- the
        # run would look healthy and would have trained on a third of the
        # intended distribution.
        per_env_steps = max(1, base.total_steps // self.n_envs)
        if factory is None:
            def factory(i: int) -> SchedulingEnv:
                return SchedulingEnv(
                    replace(base, seed=base.seed + 1000 * i, total_steps=per_env_steps),
                    tasks=tasks,
                )
        self.envs = [factory(i) for i in range(self.n_envs)]
        self.config = base
        self._returns = np.zeros(self.n_envs)
        self.episode_returns: list[float] = []
        self.episode_lengths: list[int] = []
        self._lengths = np.zeros(self.n_envs, dtype=int)

    def reset(self, seed: int | None = None):
        observations, infos = [], []
        for i, env in enumerate(self.envs):
            obs, info = env.reset(seed=None if seed is None else seed + 1000 * i)
            observations.append(obs)
            infos.append(info)
        self._returns[:] = 0.0
        self._lengths[:] = 0
        return self._stack(observations), infos

    def step(self, actions: Sequence[Any]):
        observations, rewards, terminated, truncated, infos = [], [], [], [], []
        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, term, trunc, info = env.step(action)
            self._returns[i] += reward
            self._lengths[i] += 1
            if term or trunc:
                self.episode_returns.append(float(self._returns[i]))
                self.episode_lengths.append(int(self._lengths[i]))
                self._returns[i] = 0.0
                self._lengths[i] = 0
                obs, _ = env.reset()
            observations.append(obs)
            rewards.append(reward)
            terminated.append(term)
            truncated.append(trunc)
            infos.append(info)
        return (
            self._stack(observations),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terminated, dtype=bool),
            np.asarray(truncated, dtype=bool),
            infos,
        )

    @staticmethod
    def _stack(observations: Sequence[dict]) -> dict:
        keys = observations[0].keys()
        return {k: np.stack([o[k] for o in observations]) for k in keys}

    def states(self):
        return [env.state for env in self.envs]

    def masks(self):
        return [env.mask for env in self.envs]

    def tasks(self):
        return [env.task for env in self.envs]

    def recent_return(self, window: int = 50) -> float:
        if not self.episode_returns:
            return float("nan")
        return float(np.mean(self.episode_returns[-window:]))

    def close(self):
        for env in self.envs:
            env.close()
