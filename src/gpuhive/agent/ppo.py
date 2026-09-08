"""PPO -- the algorithm the proposal selects (Sec. 3.5.5).

    "The proposed framework uses Proximal Policy Optimization (PPO) to train the
    scheduling policy."

and the reason, from Sec. 2.6:

    "Value based methods such as DQN handle small discrete action sets and would
    require discretising the allocation ratios, either coarsening the decision or
    exploding the action count. Policy gradient methods handle structured and
    continuous actions directly."

The clipped surrogate objective is standard; what is specific here is that the
policy is a *product* of six masked distributions, so a single importance ratio
covers the whole compound action.  That is the right formulation given the
compound action is emitted jointly (gap G3) -- treating the heads as separate
policies would let the participation head be updated as though the allocation
head had not changed, which is exactly the staged decision the proposal argues
against.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from gpuhive.agent.autodiff import Tensor
from gpuhive.agent.buffer import RolloutBuffer
from gpuhive.agent.distributions import JointAction
from gpuhive.agent.nets import ActorCritic, PolicyConfig
from gpuhive.agent.optim import Adam, linear_schedule
from gpuhive.core import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    ExecutionMode,
    MAX_DEVICES,
    OBS_DIM,
    get_logger,
)

log = get_logger("gpuhive.agent.ppo")

#: Bound on |log(pi_new / pi_old)| before exponentiating.  See the comment at
#: the use site: this is a numerical guard on the Dirichlet head, not a
#: modification of the PPO objective.
LOG_RATIO_CLIP = 10.0


@dataclass
class PPOConfig:
    """Hyperparameters, with the non-obvious choices justified in place."""

    #: Steps collected per environment per iteration.
    n_steps: int = 64
    n_envs: int = 8
    epochs: int = 6
    batch_size: int = 128
    lr: float = 3e-4
    lr_final: float = 5e-5
    #: Short horizon, per Sec. 3.5.1.  gamma = 0 gives the contextual bandit
    #: formulation the proposal retains as a comparison point.
    gamma: float = 0.80
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_final: float = 0.05
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    #: Stop an epoch early when the policy has moved too far.  Cheap insurance
    #: against the instability the risk register calls out, and it costs nothing
    #: when training is behaving.
    #:
    #: The usual 0.015-0.03 is calibrated for a *single* Gaussian head.  The
    #: policy here is a product of six distributions, one of them an
    #: eight-dimensional Dirichlet, so the joint KL is legitimately an order of
    #: magnitude larger for the same per-head movement.  Left at 0.03 the
    #: early stop fires after the first epoch of every iteration and PPO
    #: silently degenerates into single-epoch policy gradient -- which still
    #: learns, just slowly enough that it looks like a hyperparameter problem
    #: rather than a threshold problem.
    target_kl: float = 0.25
    normalise_advantages: bool = True
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "PPOConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


@dataclass
class TrainingStats:
    """One iteration's diagnostics."""

    iteration: int = 0
    timesteps: int = 0
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    approx_kl: float = 0.0
    clip_fraction: float = 0.0
    grad_norm: float = 0.0
    explained_variance: float = 0.0
    #: Fraction of samples whose log-ratio hit LOG_RATIO_CLIP.  Should be
    #: ~0; a persistently non-zero value means the policy is being updated
    #: on samples whose probability changed by more than e^10, which is a
    #: signal that the learning rate or the clip range is wrong.
    ratio_saturation: float = 0.0
    mean_reward: float = 0.0
    mean_episode_return: float = float("nan")
    mean_speedup: float = 0.0
    single_device_rate: float = 0.0
    fallback_rate: float = 0.0
    failure_rate: float = 0.0
    cache_hit_rate: float = 0.0
    mean_devices: float = 0.0
    stage: str = ""
    wall_seconds: float = 0.0
    early_stopped_at: int = -1

    def to_dict(self) -> dict:
        return asdict(self)

    def line(self) -> str:
        return (
            f"it {self.iteration:>4} steps {self.timesteps:>8} "
            f"R {self.mean_reward:+7.3f} ep {self.mean_episode_return:+8.2f} "
            f"speedup {self.mean_speedup:5.2f}x dev {self.mean_devices:4.2f} "
            f"single {self.single_device_rate:4.0%} "
            f"kl {self.approx_kl:6.4f} clip {self.clip_fraction:4.0%} "
            f"ent {self.entropy:+6.3f} ev {self.explained_variance:+5.2f} "
            f"[{self.stage}]"
        )


class PPOAgent:
    """Trains an :class:`ActorCritic` against a vectorised environment."""

    def __init__(
        self,
        config: PPOConfig | None = None,
        policy_config: PolicyConfig | None = None,
        policy: ActorCritic | None = None,
    ):
        self.config = config or PPOConfig()
        self.policy = policy or ActorCritic(policy_config, seed=self.config.seed)
        self.optimizer = Adam(
            self.policy.parameters(), lr=self.config.lr,
            max_grad_norm=self.config.max_grad_norm,
        )
        self.rng = np.random.default_rng(self.config.seed)
        self.timesteps = 0
        self.iterations = 0
        self.history: list[TrainingStats] = []

    # ------------------------------------------------------------------ act
    def act(self, obs: dict, *, deterministic: bool = False) -> JointAction:
        return self.policy.act(
            obs["obs"], _mask_dict(obs), self.rng, deterministic=deterministic
        )

    # ---------------------------------------------------------------- train
    def learn(
        self,
        env,
        total_timesteps: int,
        *,
        callback: Callable[[TrainingStats], bool | None] | None = None,
        log_every: int = 1,
    ) -> list[TrainingStats]:
        """Run PPO until *total_timesteps* environment steps have been taken."""
        cfg = self.config
        n_envs = getattr(env, "n_envs", 1)
        buffer = RolloutBuffer(
            n_steps=cfg.n_steps, n_envs=n_envs, obs_dim=OBS_DIM,
            max_devices=MAX_DEVICES, n_chunk=len(CHUNK_CHOICES),
            n_block=len(BLOCK_CHOICES), n_mode=len(ExecutionMode),
            n_comm=len(CommPath),
        )
        obs, _ = env.reset(seed=cfg.seed)
        start_timesteps = self.timesteps

        while self.timesteps - start_timesteps < total_timesteps:
            iteration_started = time.perf_counter()
            buffer.reset()
            episode_metrics: list[dict] = []

            # ---- collect ------------------------------------------------
            for _ in range(cfg.n_steps):
                action = self.act(obs)
                actions = [action.at(i) for i in range(n_envs)]
                next_obs, rewards, terminated, truncated, infos = env.step(actions)
                done = np.logical_or(terminated, truncated)
                buffer.add(obs, action, rewards, done)
                episode_metrics.extend(infos if isinstance(infos, list) else [infos])
                obs = next_obs
                self.timesteps += n_envs

            last_values = self.policy.value(obs["obs"])
            buffer.compute_gae(last_values, gamma=cfg.gamma, lam=cfg.gae_lambda)

            # ---- update -------------------------------------------------
            progress = min(1.0, (self.timesteps - start_timesteps) / max(1, total_timesteps))
            self.optimizer.set_lr(linear_schedule(cfg.lr, cfg.lr_final, progress))
            clip = linear_schedule(cfg.clip_range, cfg.clip_range_final, progress)
            stats = self._update(buffer, clip)

            # ---- diagnostics --------------------------------------------
            self.iterations += 1
            stats.iteration = self.iterations
            stats.timesteps = self.timesteps
            stats.mean_reward = float(buffer.rewards.mean())
            stats.wall_seconds = time.perf_counter() - iteration_started
            stats.mean_episode_return = getattr(env, "recent_return", lambda: float("nan"))()
            _summarise_episodes(stats, episode_metrics)
            self.history.append(stats)

            if log_every and self.iterations % log_every == 0:
                log.info("%s", stats.line())
            if callback is not None and callback(stats) is False:
                log.info("callback requested early stop at iteration %d", self.iterations)
                break
        return self.history

    def _update(self, buffer: RolloutBuffer, clip_range: float) -> TrainingStats:
        cfg = self.config
        stats = TrainingStats()
        policy_losses, value_losses, entropies, kls, clip_fracs = [], [], [], [], []
        grad_norms: list[float] = []
        saturated: list[float] = []

        for epoch in range(cfg.epochs):
            epoch_kl = []
            for batch in buffer.batches(cfg.batch_size, self.rng):
                advantages = batch["advantages"]
                if cfg.normalise_advantages and advantages.size > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                masks = {
                    "device_mask": batch["device_mask"],
                    "solo_mask": batch["solo_mask"],
                    "chunk_mask": batch["chunk_mask"],
                    "block_mask": batch["block_mask"],
                    "mode_mask": batch["mode_mask"],
                    "comm_mask": batch["comm_mask"],
                }
                dists = self.policy.forward(batch["obs"], masks)
                log_prob = self.policy.log_prob(
                    dists, batch["participation"], batch["shares"],
                    batch["chunk"], batch["block"], batch["mode"], batch["comm"],
                )
                entropy = self.policy.entropy(dists)

                # Clipped surrogate over the joint action.
                #
                # The log-ratio is bounded before exponentiating.  The Dirichlet
                # head makes this necessary rather than merely tidy: a share
                # near the simplex boundary has a log-density that moves by many
                # nats under an ordinary concentration update, so an unbounded
                # ratio reaches e^50 and, on a negative advantage, contributes a
                # gradient many orders of magnitude larger than every other
                # sample in the batch combined.  Bounding it changes nothing in
                # the normal regime -- a ratio outside +-e^10 is already far
                # outside the clip range and its surrogate value is pinned --
                # while keeping one boundary sample from dominating the update.
                log_ratio_t = (log_prob - Tensor(batch["log_probs"])).clip(
                    -LOG_RATIO_CLIP, LOG_RATIO_CLIP
                )
                ratio = log_ratio_t.exp()
                adv = Tensor(advantages)
                unclipped = ratio * adv
                clipped = ratio.clip(1.0 - clip_range, 1.0 + clip_range) * adv
                # elementwise minimum, expressed with the ops available
                take_clipped = clipped.data < unclipped.data
                from gpuhive.agent.autodiff import where as _where

                policy_loss = -_where(take_clipped, clipped, unclipped).mean()

                # Value loss, clipped the same way, which keeps a single bad
                # batch from moving the critic far enough to destabilise the
                # advantage estimates for several iterations afterwards.
                value = dists["value"]
                old_value = Tensor(batch["values"])
                value_clipped = old_value + (value - old_value).clip(-clip_range, clip_range)
                returns = Tensor(batch["returns"])
                loss_unclipped = (value - returns) ** 2
                loss_clipped = (value_clipped - returns) ** 2
                take = loss_clipped.data > loss_unclipped.data
                value_loss = _where(take, loss_clipped, loss_unclipped).mean() * 0.5

                loss = policy_loss + value_loss * cfg.value_coef - entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                grad_norms.append(self.optimizer.step())

                with np.errstate(over="ignore"):
                    log_ratio = np.clip(
                        log_prob.data - batch["log_probs"], -LOG_RATIO_CLIP, LOG_RATIO_CLIP
                    )
                    saturated.append(float(np.mean(
                        np.abs(log_prob.data - batch["log_probs"]) >= LOG_RATIO_CLIP
                    )))
                    # Schulman's low-variance KL estimator; the naive
                    # -mean(log_ratio) is unbiased but noisy enough that an
                    # early-stop threshold on it fires at random.
                    approx_kl = float(np.mean(np.exp(log_ratio) - 1.0 - log_ratio))
                policy_losses.append(float(policy_loss.data))
                value_losses.append(float(value_loss.data))
                entropies.append(float(entropy.data.mean()))
                kls.append(approx_kl)
                epoch_kl.append(approx_kl)
                clip_fracs.append(
                    float(np.mean(np.abs(np.exp(log_ratio) - 1.0) > clip_range))
                )

            if cfg.target_kl > 0 and epoch_kl and np.mean(epoch_kl) > cfg.target_kl:
                stats.early_stopped_at = epoch
                log.debug(
                    "stopping update at epoch %d/%d: KL %.4f above target %.4f",
                    epoch + 1, cfg.epochs, float(np.mean(epoch_kl)), cfg.target_kl,
                )
                break

        stats.policy_loss = float(np.mean(policy_losses)) if policy_losses else 0.0
        stats.value_loss = float(np.mean(value_losses)) if value_losses else 0.0
        stats.entropy = float(np.mean(entropies)) if entropies else 0.0
        stats.approx_kl = float(np.mean(kls)) if kls else 0.0
        stats.clip_fraction = float(np.mean(clip_fracs)) if clip_fracs else 0.0
        stats.grad_norm = float(np.mean(grad_norms)) if grad_norms else 0.0
        stats.ratio_saturation = float(np.mean(saturated)) if saturated else 0.0
        stats.explained_variance = _explained_variance(
            buffer.values.reshape(-1), buffer.returns.reshape(-1)
        )
        return stats

    # ------------------------------------------------------------ artefacts
    def save(self, path: str | Path, **metadata) -> Path:
        from gpuhive.agent.artefact import save_policy

        return save_policy(
            path, self.policy,
            algorithm="ppo",
            config=self.config.to_dict(),
            training={"timesteps": self.timesteps, "iterations": self.iterations},
            **metadata,
        )

    @classmethod
    def load(cls, path: str | Path, **kwargs) -> "PPOAgent":
        from gpuhive.agent.artefact import load_policy

        policy, meta = load_policy(path)
        config = PPOConfig.from_dict(meta.get("config", {}))
        agent = cls(config=config, policy=policy, **kwargs)
        agent.timesteps = int(meta.get("training", {}).get("timesteps", 0))
        agent.iterations = int(meta.get("training", {}).get("iterations", 0))
        return agent


def _mask_dict(obs: dict) -> dict[str, np.ndarray]:
    return {
        key: obs[key]
        for key in ("device_mask", "solo_mask", "chunk_mask",
                    "block_mask", "mode_mask", "comm_mask")
        if key in obs
    }


def _explained_variance(predicted: np.ndarray, actual: np.ndarray) -> float:
    """1 - Var(actual - predicted) / Var(actual).

    Reported because it is the clearest single signal of whether the critic is
    learning anything: a value stuck near zero means the advantages are noise and
    the policy gradient is doing nothing useful, which is diagnosable from this
    number long before it shows in the reward curve.
    """
    variance = float(np.var(actual))
    if variance < 1e-12:
        return 0.0
    return float(1.0 - np.var(actual - predicted) / variance)


def _summarise_episodes(stats: TrainingStats, infos: Sequence[dict]) -> None:
    """Pull the reported quantities of Table 4 out of the step infos."""
    if not infos:
        return
    speedups, devices, singles, fallbacks, failures, hits, stages = [], [], [], [], [], [], []
    for info in infos:
        metrics = info.get("metrics", {})
        params = info.get("params", {})
        if not metrics.get("failed"):
            speedups.append(float(metrics.get("speedup", 0.0)))
        n = len(params.get("selected_gpus", []) or [1])
        devices.append(n)
        singles.append(1.0 if n == 1 else 0.0)
        fallbacks.append(1.0 if params.get("fallback_used") else 0.0)
        failures.append(1.0 if metrics.get("failed") else 0.0)
        hits.append(1.0 if info.get("cache_hit") else 0.0)
        stages.append(info.get("stage", ""))
    stats.mean_speedup = float(np.mean(speedups)) if speedups else 0.0
    stats.mean_devices = float(np.mean(devices))
    stats.single_device_rate = float(np.mean(singles))
    stats.fallback_rate = float(np.mean(fallbacks))
    stats.failure_rate = float(np.mean(failures))
    stats.cache_hit_rate = float(np.mean(hits))
    stats.stage = stages[-1] if stages else ""
