"""Rollout storage and GAE.

The advantage estimator is where the short-horizon structure of this problem
(Sec. 2.6) shows up concretely.  With ``gamma`` near zero the return collapses to
the immediate reward and GAE degenerates to ``r - V(s)``, which is the contextual
bandit formulation the proposal keeps as a comparison point.  The same code
implements both, so switching between them is a hyperparameter and not a
different algorithm with its own bugs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass
class RolloutBuffer:
    """Fixed-size storage for one PPO iteration."""

    n_steps: int
    n_envs: int
    obs_dim: int
    max_devices: int
    n_chunk: int
    n_block: int
    n_mode: int
    n_comm: int

    def __post_init__(self) -> None:
        s, e = self.n_steps, self.n_envs
        self.obs = np.zeros((s, e, self.obs_dim), dtype=np.float32)
        self.device_mask = np.zeros((s, e, self.max_devices), dtype=bool)
        self.solo_mask = np.zeros((s, e, self.max_devices), dtype=bool)
        self.chunk_mask = np.zeros((s, e, self.n_chunk), dtype=bool)
        self.block_mask = np.zeros((s, e, self.n_block), dtype=bool)
        self.mode_mask = np.zeros((s, e, self.n_mode), dtype=bool)
        self.comm_mask = np.zeros((s, e, self.n_comm), dtype=bool)

        self.participation = np.zeros((s, e, self.max_devices), dtype=np.int8)
        self.shares = np.zeros((s, e, self.max_devices), dtype=np.float64)
        self.chunk = np.zeros((s, e), dtype=np.int64)
        self.block = np.zeros((s, e), dtype=np.int64)
        self.mode = np.zeros((s, e), dtype=np.int64)
        self.comm = np.zeros((s, e), dtype=np.int64)

        self.log_probs = np.zeros((s, e), dtype=np.float64)
        self.values = np.zeros((s, e), dtype=np.float64)
        self.rewards = np.zeros((s, e), dtype=np.float64)
        self.dones = np.zeros((s, e), dtype=bool)

        self.advantages = np.zeros((s, e), dtype=np.float64)
        self.returns = np.zeros((s, e), dtype=np.float64)
        self.ptr = 0

    def add(self, obs: dict, action, reward, done) -> None:
        i = self.ptr
        self.obs[i] = obs["obs"]
        self.device_mask[i] = _fit(obs["device_mask"], self.max_devices)
        self.solo_mask[i] = _fit(obs["solo_mask"], self.max_devices)
        self.chunk_mask[i] = _fit(obs["chunk_mask"], self.n_chunk)
        self.block_mask[i] = _fit(obs["block_mask"], self.n_block)
        self.mode_mask[i] = _fit(obs["mode_mask"], self.n_mode)
        self.comm_mask[i] = _fit(obs["comm_mask"], self.n_comm)

        self.participation[i] = action.participation
        self.shares[i] = action.shares
        self.chunk[i] = action.chunk
        self.block[i] = action.block
        self.mode[i] = action.mode
        self.comm[i] = action.comm
        self.log_probs[i] = action.log_prob
        self.values[i] = action.value
        self.rewards[i] = reward
        self.dones[i] = done
        self.ptr += 1

    @property
    def full(self) -> bool:
        return self.ptr >= self.n_steps

    def reset(self) -> None:
        self.ptr = 0

    def compute_gae(
        self, last_values: np.ndarray, gamma: float = 0.8, lam: float = 0.95
    ) -> None:
        """Generalised advantage estimation.

        ``gamma`` defaults to 0.8, inside the [0.5, 0.9] band Sec. 3.5.1 argues
        for: the reward is observed as soon as the task completes, and one
        decision affects the next only through the device state it leaves behind.
        """
        advantage = np.zeros(self.n_envs)
        for t in reversed(range(self.n_steps)):
            next_values = last_values if t == self.n_steps - 1 else self.values[t + 1]
            not_done = 1.0 - self.dones[t].astype(np.float64)
            delta = self.rewards[t] + gamma * next_values * not_done - self.values[t]
            advantage = delta + gamma * lam * not_done * advantage
            self.advantages[t] = advantage
        self.returns[:] = self.advantages + self.values

    def batches(self, batch_size: int, rng: np.random.Generator):
        """Yield shuffled minibatches of flattened transitions."""
        total = self.n_steps * self.n_envs
        order = rng.permutation(total)
        flat = {
            "obs": self.obs.reshape(total, -1),
            "device_mask": self.device_mask.reshape(total, -1),
            "solo_mask": self.solo_mask.reshape(total, -1),
            "chunk_mask": self.chunk_mask.reshape(total, -1),
            "block_mask": self.block_mask.reshape(total, -1),
            "mode_mask": self.mode_mask.reshape(total, -1),
            "comm_mask": self.comm_mask.reshape(total, -1),
            "participation": self.participation.reshape(total, -1),
            "shares": self.shares.reshape(total, -1),
            "chunk": self.chunk.reshape(total),
            "block": self.block.reshape(total),
            "mode": self.mode.reshape(total),
            "comm": self.comm.reshape(total),
            "log_probs": self.log_probs.reshape(total),
            "values": self.values.reshape(total),
            "advantages": self.advantages.reshape(total),
            "returns": self.returns.reshape(total),
        }
        for start in range(0, total, batch_size):
            index = order[start:start + batch_size]
            yield {k: v[index] for k, v in flat.items()}


def _fit(array, width: int) -> np.ndarray:
    """Pad or truncate a mask row to the buffer's fixed width."""
    arr = np.asarray(array).reshape(-1).astype(bool)
    out = np.zeros(width, dtype=bool)
    out[: min(width, arr.size)] = arr[:width]
    return out
