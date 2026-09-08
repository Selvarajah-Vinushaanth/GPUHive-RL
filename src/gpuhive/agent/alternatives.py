"""The algorithm comparison points of Sec. 3.9.3.

    "compare PPO with TD3 and with the gamma = 0 contextual-bandit formulation."

Both exist because the proposal makes specific claims about them.

**The contextual bandit (gamma = 0).**  Sec. 2.6 argues the problem sits "between
a contextual bandit and a full MDP", because "the reward for a configuration is
observed as soon as the task completes, and the next task's optimal configuration
depends on the previous one only through the device state it leaves behind".
If the bandit matches PPO, the sequential structure contributes nothing and the
simpler formulation should be preferred -- a result worth having.  Implemented as
PPO with ``gamma = 0`` and ``lambda = 0`` rather than as a separate algorithm, so
that any difference is attributable to the discount and not to a second
implementation.

**TD3.**  The precedent in Sec. 2.7 is Koo and Lim, who use TD3 for a
structurally similar continuous partitioning-ratio problem.  The interesting
question is whether a deterministic actor-critic is even applicable here: TD3
needs a continuous action space, and the compound action of Sec. 3.5.3 is mostly
*discrete* -- a device subset, a chunk count, a mode, a path.  The implementation
below is honest about the consequence: it relaxes the discrete components into
continuous scores and rounds them, which is exactly the coarsening Sec. 2.6
criticises DQN for in the other direction.  Reporting how much that costs is the
point of including it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

import numpy as np

from gpuhive.agent.autodiff import Tensor, where
from gpuhive.agent.nets import ActorCritic, Linear, PolicyConfig
from gpuhive.agent.optim import Adam
from gpuhive.agent.ppo import PPOAgent, PPOConfig, TrainingStats
from gpuhive.core import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    ExecutionMode,
    MAX_DEVICES,
    OBS_DIM,
    get_logger,
)

log = get_logger("gpuhive.agent.alternatives")


class BanditAgent(PPOAgent):
    """The gamma = 0 formulation.

    Identical machinery to :class:`PPOAgent` with the discount and the GAE
    trace set to zero, so the advantage reduces to ``r - V(s)`` and the critic
    becomes a one-step reward predictor.  Sharing the implementation is the whole
    point: a difference in results is then attributable to the discount alone.
    """

    def __init__(self, config: PPOConfig | None = None, **kwargs):
        config = config or PPOConfig()
        if config.gamma != 0.0 or config.gae_lambda != 0.0:
            config = replace(config, gamma=0.0, gae_lambda=0.0)
        super().__init__(config=config, **kwargs)

    def save(self, path, **metadata):
        return super().save(path, algorithm_note="contextual-bandit (gamma=0)", **metadata)


# ---------------------------------------------------------------------------
# TD3
# ---------------------------------------------------------------------------

@dataclass
class TD3Config:
    """TD3 hyperparameters, following Fujimoto et al. [29]."""

    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    gamma: float = 0.80
    tau: float = 0.005
    #: Gaussian exploration noise added to the (continuous) action.
    exploration_noise: float = 0.15
    #: Smoothing noise on the target action, clipped -- the "target policy
    #: smoothing" that gives TD3 its middle initial.
    policy_noise: float = 0.10
    noise_clip: float = 0.25
    #: Delay between critic and actor updates, the other half of TD3.
    policy_delay: int = 2
    batch_size: int = 128
    buffer_size: int = 100_000
    warmup_steps: int = 1_000
    seed: int = 0

    def to_dict(self) -> dict:
        from dataclasses import asdict

        return asdict(self)


#: Continuous action width: participation scores + allocation logits + four
#: relaxed discrete scores.
TD3_ACTION_DIM = 2 * MAX_DEVICES + 4


class _MLP:
    """Plain MLP used for TD3's actor and critics."""

    def __init__(self, sizes: Sequence[int], *, out_gain: float = 0.01, seed: int = 0,
                 name: str = ""):
        rng = np.random.default_rng(seed)
        self.layers = [
            Linear(sizes[i], sizes[i + 1],
                   gain=(np.sqrt(2) if i < len(sizes) - 2 else out_gain),
                   rng=rng, name=f"{name}{i}")
            for i in range(len(sizes) - 1)
        ]

    def __call__(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = x.relu()
        return x

    def parameters(self) -> list[Tensor]:
        out: list[Tensor] = []
        for layer in self.layers:
            out.extend(layer.parameters())
        return out

    def copy_from(self, other: "_MLP", tau: float = 1.0) -> None:
        for target, source in zip(self.parameters(), other.parameters()):
            target.data[...] = tau * source.data + (1.0 - tau) * target.data


class TD3Agent:
    """Twin-delayed deterministic policy gradient over the relaxed action space.

    The relaxation is stated plainly rather than hidden: participation becomes a
    continuous score thresholded at zero, the allocation is a softmax of
    continuous logits, and chunk/block/mode/comm become continuous scores mapped
    onto their index ranges and rounded.  That rounding is a real loss of
    fidelity, and quantifying it against PPO -- which represents the discrete
    components natively -- is what this comparison is for.
    """

    def __init__(self, config: TD3Config | None = None, obs_dim: int = OBS_DIM,
                 hidden: Sequence[int] = (128, 128)):
        self.config = config or TD3Config()
        cfg = self.config
        sizes_actor = [obs_dim, *hidden, TD3_ACTION_DIM]
        sizes_critic = [obs_dim + TD3_ACTION_DIM, *hidden, 1]

        self.actor = _MLP(sizes_actor, seed=cfg.seed, name="actor")
        self.actor_target = _MLP(sizes_actor, seed=cfg.seed, name="actor_t")
        self.critic1 = _MLP(sizes_critic, out_gain=1.0, seed=cfg.seed + 1, name="q1")
        self.critic2 = _MLP(sizes_critic, out_gain=1.0, seed=cfg.seed + 2, name="q2")
        self.critic1_target = _MLP(sizes_critic, out_gain=1.0, seed=cfg.seed + 1, name="q1t")
        self.critic2_target = _MLP(sizes_critic, out_gain=1.0, seed=cfg.seed + 2, name="q2t")
        self.actor_target.copy_from(self.actor)
        self.critic1_target.copy_from(self.critic1)
        self.critic2_target.copy_from(self.critic2)

        self.actor_optimizer = Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_optimizer = Adam(
            self.critic1.parameters() + self.critic2.parameters(), lr=cfg.lr_critic
        )
        self.rng = np.random.default_rng(cfg.seed)
        self.obs_dim = obs_dim
        self._buffer: dict[str, np.ndarray] = {
            "obs": np.zeros((cfg.buffer_size, obs_dim), dtype=np.float32),
            "action": np.zeros((cfg.buffer_size, TD3_ACTION_DIM), dtype=np.float32),
            "reward": np.zeros(cfg.buffer_size, dtype=np.float32),
            "next_obs": np.zeros((cfg.buffer_size, obs_dim), dtype=np.float32),
            "done": np.zeros(cfg.buffer_size, dtype=bool),
        }
        self._size = 0
        self._ptr = 0
        self.updates = 0
        self.timesteps = 0
        self.history: list[TrainingStats] = []

    # -------------------------------------------------------------- acting
    def act(self, obs: np.ndarray, *, deterministic: bool = False) -> np.ndarray:
        action = np.tanh(self.actor(Tensor(np.atleast_2d(obs))).data)
        if not deterministic:
            action = action + self.rng.normal(0.0, self.config.exploration_noise, action.shape)
        return np.clip(action, -1.0, 1.0)

    @staticmethod
    def to_env_action(action: np.ndarray) -> dict:
        """Map the continuous vector onto the environment's action dict."""
        action = np.asarray(action, dtype=float).reshape(-1)
        participation = (action[:MAX_DEVICES] > 0.0).astype(np.int8)
        logits = action[MAX_DEVICES:2 * MAX_DEVICES] * 3.0
        alpha = np.exp(logits - logits.max())
        tail = action[2 * MAX_DEVICES:]

        def index(value: float, n: int) -> int:
            return int(np.clip(round((value + 1.0) * 0.5 * (n - 1)), 0, n - 1))

        return {
            "participation": participation,
            "alpha": alpha,
            "chunk": index(tail[0], len(CHUNK_CHOICES)),
            "block": index(tail[1], len(BLOCK_CHOICES)),
            "mode": index(tail[2], len(ExecutionMode)),
            "comm": index(tail[3], len(CommPath)),
        }

    # -------------------------------------------------------------- storage
    def store(self, obs, action, reward, next_obs, done) -> None:
        cfg = self.config
        i = self._ptr
        self._buffer["obs"][i] = obs
        self._buffer["action"][i] = action
        self._buffer["reward"][i] = reward
        self._buffer["next_obs"][i] = next_obs
        self._buffer["done"][i] = done
        self._ptr = (self._ptr + 1) % cfg.buffer_size
        self._size = min(self._size + 1, cfg.buffer_size)

    def _sample(self, batch_size: int) -> dict[str, np.ndarray]:
        index = self.rng.integers(0, self._size, size=min(batch_size, self._size))
        return {k: v[index] for k, v in self._buffer.items()}

    # --------------------------------------------------------------- update
    def update(self) -> dict[str, float]:
        cfg = self.config
        if self._size < max(cfg.batch_size, cfg.warmup_steps):
            return {}
        batch = self._sample(cfg.batch_size)
        obs = batch["obs"].astype(np.float64)
        next_obs = batch["next_obs"].astype(np.float64)
        action = batch["action"].astype(np.float64)
        reward = batch["reward"].astype(np.float64)
        not_done = (~batch["done"]).astype(np.float64)

        # Target action with clipped smoothing noise.
        next_action = np.tanh(self.actor_target(Tensor(next_obs)).data)
        noise = np.clip(
            self.rng.normal(0.0, cfg.policy_noise, next_action.shape),
            -cfg.noise_clip, cfg.noise_clip,
        )
        next_action = np.clip(next_action + noise, -1.0, 1.0)

        target_input = Tensor(np.concatenate([next_obs, next_action], axis=1))
        q1_next = self.critic1_target(target_input).data.reshape(-1)
        q2_next = self.critic2_target(target_input).data.reshape(-1)
        # The twin minimum: the fix for the overestimation bias that DDPG has.
        target_q = reward + cfg.gamma * not_done * np.minimum(q1_next, q2_next)

        critic_input = Tensor(np.concatenate([obs, action], axis=1))
        q1 = self.critic1(critic_input).reshape(len(reward))
        q2 = self.critic2(critic_input).reshape(len(reward))
        target = Tensor(target_q)
        critic_loss = ((q1 - target) ** 2).mean() + ((q2 - target) ** 2).mean()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        out = {"critic_loss": float(critic_loss.data)}
        self.updates += 1
        if self.updates % cfg.policy_delay == 0:
            actor_action = self.actor(Tensor(obs)).tanh()
            from gpuhive.agent.autodiff import concat

            actor_loss = -self.critic1(
                concat([Tensor(obs), actor_action], axis=1)
            ).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            out["actor_loss"] = float(actor_loss.data)

            self.actor_target.copy_from(self.actor, cfg.tau)
            self.critic1_target.copy_from(self.critic1, cfg.tau)
            self.critic2_target.copy_from(self.critic2, cfg.tau)
        return out

    # ---------------------------------------------------------------- learn
    def learn(self, env, total_timesteps: int, *, log_every: int = 1000) -> list[TrainingStats]:
        obs, _ = env.reset(seed=self.config.seed)
        n_envs = getattr(env, "n_envs", 1)
        rewards_window: list[float] = []

        while self.timesteps < total_timesteps:
            flat_obs = obs["obs"]
            if self.timesteps < self.config.warmup_steps:
                actions = self.rng.uniform(-1.0, 1.0, (n_envs, TD3_ACTION_DIM))
            else:
                actions = np.stack([self.act(flat_obs[i]).reshape(-1) for i in range(n_envs)])
            env_actions = [self.to_env_action(a) for a in actions]
            next_obs, reward, terminated, truncated, _ = env.step(env_actions)
            done = np.logical_or(terminated, truncated)
            for i in range(n_envs):
                self.store(flat_obs[i], actions[i], reward[i], next_obs["obs"][i], done[i])
            rewards_window.extend(reward.tolist())
            obs = next_obs
            self.timesteps += n_envs
            self.update()

            if log_every and self.timesteps % log_every < n_envs:
                stats = TrainingStats(
                    iteration=self.updates, timesteps=self.timesteps,
                    mean_reward=float(np.mean(rewards_window[-500:])) if rewards_window else 0.0,
                )
                self.history.append(stats)
                log.info(
                    "td3 steps %d reward %+.3f buffer %d",
                    self.timesteps, stats.mean_reward, self._size,
                )
        return self.history
