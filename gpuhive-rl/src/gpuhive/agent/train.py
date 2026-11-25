"""The three-stage training pipeline of Sec. 3.4.1.

    "Training proceeds in three stages for sample efficiency. First a behaviour
    cloning warm start on capability proportional splitting, so the agent begins
    from a reasonable rather than random policy. Then large scale pretraining
    inside the calibrated cost model, which evaluates a configuration
    analytically in microseconds and permits millions of steps. Finally fine
    tuning against real execution on the target machine, which is affordable here
    because a single task completes in milliseconds to seconds."

Implemented as three configurable stages rather than one script, because the
schedule has to survive the hardware situation actually changing: today the
departmental server has one GPU, later it has two.  Stages 1 and 2 are unaffected
by that -- they run on any machine, including one with no GPU at all -- and only
stage 3 needs the hardware.  So the policy can be trained now and fine-tuned when
the second card arrives, without redoing anything.

Each stage writes a sealed artefact.  That is not just checkpointing: it means
the pretrained policy is a *deliverable* independent of whether fine-tuning
succeeds, which is the "each milestone yields a defensible artefact on its own"
argument of Sec. 3.10.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from gpuhive.agent.nets import ActorCritic, PolicyConfig
from gpuhive.agent.ppo import PPOAgent, PPOConfig, TrainingStats
from gpuhive.agent.warmstart import CloningStats, clone_policy
from gpuhive.core import get_logger
from gpuhive.env import EnvConfig, RewardConfig, SyncVectorEnv

log = get_logger("gpuhive.agent.train")


@dataclass
class PipelineConfig:
    """Everything that defines a training run."""

    #: Where artefacts and logs go.
    out_dir: str = "artifacts/policies"
    run_name: str = "rl-split"
    seed: int = 0

    # ---- stage 1: behaviour cloning ---------------------------------
    clone: bool = True
    clone_samples: int = 4096
    clone_epochs: int = 15
    #: Entropy bonus during cloning, so the warm start stays explorable.
    clone_entropy_coef: float = 0.02

    # ---- stage 2: cost-model pretraining ----------------------------
    pretrain_steps: int = 200_000
    pretrain_machine: str = "hetero-4"
    pretrain_machines: tuple[str, ...] = ()
    pretrain_envs: int = 8
    #: Domain randomisation over the cost-model constants, per the risk register.
    domain_randomise: bool = True

    # ---- stage 3: hardware fine-tuning ------------------------------
    finetune_steps: int = 0
    finetune_machine: str = "auto"
    finetune_backend: str = "auto"
    finetune_envs: int = 1
    #: Lower learning rate: fine-tuning has orders of magnitude fewer samples
    #: than pretraining, and the pretrained policy is a good starting point that
    #: a full-size step would destroy before the data could rebuild it.
    finetune_lr: float = 5e-5

    # ---- shared -----------------------------------------------------
    ppo: PPOConfig = field(default_factory=PPOConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    classes: tuple[str, ...] = ()
    ablate: tuple[str, ...] = ()
    episode_length: int = 32
    algorithm: str = "ppo"          # "ppo" | "bandit" | "td3"
    eval_every: int = 0
    verify: bool = False
    #: Only copy the finished artefact to canonical policy_latest paths when True.
    #: Kept False by default so unit/smoke tests in temp dirs never overwrite
    #: production policies.
    publish_latest: bool = False

    def to_dict(self) -> dict:
        out = asdict(self)
        out["ppo"] = self.ppo.to_dict()
        out["reward"] = self.reward.to_dict()
        out["policy"] = self.policy.to_dict()
        out["classes"] = list(self.classes)
        out["ablate"] = list(self.ablate)
        out["pretrain_machines"] = list(self.pretrain_machines)
        return out

    @classmethod
    def from_dict(cls, payload: dict) -> "PipelineConfig":
        payload = dict(payload)
        if "ppo" in payload:
            payload["ppo"] = PPOConfig.from_dict(payload["ppo"])
        if "reward" in payload:
            payload["reward"] = RewardConfig(**payload["reward"])
        if "policy" in payload:
            payload["policy"] = PolicyConfig.from_dict(payload["policy"])
        for key in ("classes", "ablate", "pretrain_machines"):
            if key in payload:
                payload[key] = tuple(payload[key])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


@dataclass
class StageResult:
    """What one stage produced."""

    name: str
    steps: int
    wall_seconds: float
    artefact: str = ""
    final_reward: float = float("nan")
    final_speedup: float = float("nan")
    single_device_rate: float = float("nan")
    history: list[dict] = field(default_factory=list)
    skipped: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class TrainingPipeline:
    """Runs stages 1-3 and writes a sealed artefact after each."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.out_dir = Path(self.config.out_dir) / self.config.run_name
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.policy: ActorCritic | None = None
        self.agent: PPOAgent | None = None
        self.results: list[StageResult] = []

    # ------------------------------------------------------------------ run
    def run(self, *, progress: Callable[[str], None] | None = None) -> list[StageResult]:
        cfg = self.config
        (self.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

        self.policy = ActorCritic(cfg.policy, seed=cfg.seed)
        log.info(
            "training %s: %d-parameter policy, algorithm=%s, out=%s",
            cfg.run_name, self.policy.n_parameters, cfg.algorithm, self.out_dir,
        )

        self.results.append(self._stage_clone(progress))
        self.results.append(self._stage_pretrain(progress))
        self.results.append(self._stage_finetune(progress))

        # Canonical discovery: only publish when explicitly enabled (not during temp-dir tests)
        if cfg.publish_latest:
            try:
                import os
                import shutil
                final_artefact = None
                for res in reversed(self.results):
                    if res.artefact and Path(res.artefact).is_file():
                        final_artefact = Path(res.artefact)
                        break
                if final_artefact is not None:
                    os.environ["GPUHIVE_POLICY"] = str(final_artefact)
                    seal_src = Path(str(final_artefact) + ".seal.json")
                    json_src = final_artefact.with_suffix(".json")
                    for dest_dir in [
                        Path.cwd() / "artifacts" / "policies",
                        Path.cwd() / "gpuhive-rl" / "artifacts" / "policies",
                        Path.home() / ".cache" / "gpuhive",
                    ]:
                        dest_dir.mkdir(parents=True, exist_ok=True)
                        for base_name in ("policy_latest", "policy_studio_latest"):
                            dest_npz = dest_dir / f"{base_name}.npz"
                            shutil.copy2(final_artefact, dest_npz)
                            if json_src.is_file():
                                shutil.copy2(json_src, dest_dir / f"{base_name}.json")
                            if seal_src.is_file():
                                shutil.copy2(seal_src, Path(str(dest_npz) + ".seal.json"))
            except Exception as e:
                log.warning("could not update canonical latest policy: %s", e)

        summary = {
            "config": cfg.to_dict(),
            "stages": [r.to_dict() for r in self.results],
            "finished_at": time.time(),
        }
        (self.out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
        log.info("training complete:\n%s", self.summary())
        return self.results

    # -------------------------------------------------------------- stage 1
    def _stage_clone(self, progress) -> StageResult:
        cfg = self.config
        if not cfg.clone:
            return StageResult("behaviour-cloning", 0, 0.0, skipped="disabled")

        started = time.perf_counter()
        from gpuhive.agent.warmstart import NearOptimalTeacher

        env = self._make_env(
            machine=cfg.pretrain_machine, backend="simulated",
            n_envs=min(8, max(4, cfg.pretrain_envs)), total_steps=cfg.clone_samples,
            machines=cfg.pretrain_machines,
        )
        try:
            self.policy, history = clone_policy(
                env, teacher=NearOptimalTeacher(),
                n_samples=cfg.clone_samples, epochs=cfg.clone_epochs,
                seed=cfg.seed, policy=self.policy, progress=progress,
                entropy_coef=cfg.clone_entropy_coef,
            )
        finally:
            env.close()

        artefact = self._save("stage1-cloned", algorithm="behaviour-cloning")
        return StageResult(
            name="behaviour-cloning",
            steps=cfg.clone_samples,
            wall_seconds=time.perf_counter() - started,
            artefact=str(artefact),
            history=[asdict(h) for h in history],
        )

    # -------------------------------------------------------------- stage 2
    def _stage_pretrain(self, progress) -> StageResult:
        cfg = self.config
        if cfg.pretrain_steps <= 0:
            return StageResult("cost-model-pretraining", 0, 0.0, skipped="zero steps")

        started = time.perf_counter()
        env = self._make_env(
            machine=cfg.pretrain_machine, backend="simulated",
            n_envs=cfg.pretrain_envs, total_steps=cfg.pretrain_steps,
            domain_randomise=cfg.domain_randomise,
            machines=cfg.pretrain_machines,
        )
        try:
            self.agent = self._make_agent(cfg.ppo)
            history = self.agent.learn(
                env, cfg.pretrain_steps,
                callback=self._callback(progress, "pretrain"),
            )
        finally:
            env.close()

        artefact = self._save("stage2-pretrained", algorithm=cfg.algorithm)
        return StageResult(
            name="cost-model-pretraining",
            steps=self.agent.timesteps if self.agent else 0,
            wall_seconds=time.perf_counter() - started,
            artefact=str(artefact),
            final_reward=history[-1].mean_reward if history else float("nan"),
            final_speedup=history[-1].mean_speedup if history else float("nan"),
            single_device_rate=history[-1].single_device_rate if history else float("nan"),
            history=[h.to_dict() for h in history],
        )

    # -------------------------------------------------------------- stage 3
    def _stage_finetune(self, progress) -> StageResult:
        cfg = self.config
        if cfg.finetune_steps <= 0:
            return StageResult("hardware-finetuning", 0, 0.0, skipped="zero steps")

        from gpuhive.exec import cuda_available
        from gpuhive.exec.cuda import cuda_unavailable_reason

        backend = cfg.finetune_backend
        if backend in ("auto", "cuda") and not cuda_available():
            reason = cuda_unavailable_reason()
            if backend == "cuda":
                # An explicit request for hardware must not be silently
                # satisfied by the model: a fine-tuning stage that never touched
                # a GPU would invalidate the claim the stage exists to support.
                return StageResult(
                    "hardware-finetuning", 0, 0.0,
                    skipped=f"CUDA required but unavailable: {reason}",
                )
            log.warning(
                "fine-tuning requested but no GPU is available (%s); running "
                "against the CPU multi-device backend instead, which exercises "
                "the partitioning and merge paths on real data but is NOT a "
                "hardware measurement", reason,
            )
            backend = "cpu"

        started = time.perf_counter()
        env = self._make_env(
            machine=cfg.finetune_machine, backend=backend,
            n_envs=cfg.finetune_envs, total_steps=cfg.finetune_steps,
            verify=cfg.verify,
        )
        try:
            finetune_ppo = replace(
                cfg.ppo, lr=cfg.finetune_lr, lr_final=cfg.finetune_lr * 0.2,
                n_envs=cfg.finetune_envs,
            )
            if self.agent is None:
                self.agent = self._make_agent(finetune_ppo)
            else:
                self.agent.config = finetune_ppo
                self.agent.optimizer.set_lr(cfg.finetune_lr)
            history = self.agent.learn(
                env, cfg.finetune_steps,
                callback=self._callback(progress, "finetune"),
            )
        finally:
            env.close()

        artefact = self._save("stage3-finetuned", algorithm=cfg.algorithm)
        # The deployable artefact is a copy under a stable name, so a downstream
        # command never has to know which stage happened to run last.
        final = self._save("policy", algorithm=cfg.algorithm)
        return StageResult(
            name="hardware-finetuning",
            steps=len(history) * finetune_ppo.n_steps * cfg.finetune_envs,
            wall_seconds=time.perf_counter() - started,
            artefact=str(final),
            final_reward=history[-1].mean_reward if history else float("nan"),
            final_speedup=history[-1].mean_speedup if history else float("nan"),
            single_device_rate=history[-1].single_device_rate if history else float("nan"),
            history=[h.to_dict() for h in history],
        )

    # ------------------------------------------------------------ internals
    def _make_env(
        self, *, machine: str, backend: str, n_envs: int, total_steps: int,
        domain_randomise: bool = False, verify: bool = False,
        machines: tuple[str, ...] = (),
    ) -> SyncVectorEnv:
        cfg = self.config
        env_config = EnvConfig(
            machine=machine, machines=machines if backend == "simulated" else (),
            backend=backend, seed=cfg.seed,
            reward=cfg.reward, ablate=cfg.ablate, verify=verify,
            total_steps=max(1, int(total_steps)), episode_length=cfg.episode_length,
            domain_randomise=domain_randomise, classes=cfg.classes,
        )
        from gpuhive_workloads import training_tasks

        tasks = training_tasks(cfg.classes or None)
        return SyncVectorEnv(n_envs=n_envs, config=env_config, tasks=tasks)

    def _make_agent(self, ppo_config: PPOConfig) -> PPOAgent:
        cfg = self.config
        if cfg.algorithm == "bandit":
            from gpuhive.agent.alternatives import BanditAgent

            return BanditAgent(config=ppo_config, policy=self.policy)
        if cfg.algorithm == "td3":
            raise NotImplementedError(
                "TD3 does not share the PPO pipeline: its action space is the "
                "relaxed continuous one, so it is trained through "
                "TD3Agent.learn() directly. See gpuhive.agent.alternatives."
            )
        return PPOAgent(config=ppo_config, policy=self.policy)

    def _callback(self, progress, stage: str):
        cfg = self.config

        def callback(stats: TrainingStats):
            if progress:
                progress(f"[{stage}] {stats.line()}")
            if cfg.eval_every and stats.iteration % cfg.eval_every == 0:
                self._save(f"{stage}-it{stats.iteration}", algorithm=cfg.algorithm)
            return None

        return callback

    def _save(self, name: str, *, algorithm: str) -> Path:
        from gpuhive.agent.artefact import save_policy

        policy = self.agent.policy if self.agent is not None else self.policy
        return save_policy(
            self.out_dir / name, policy,
            algorithm=algorithm,
            config=self.config.ppo.to_dict(),
            promoted=bool(self.config.publish_latest),
            training={
                "timesteps": self.agent.timesteps if self.agent else 0,
                "iterations": self.agent.iterations if self.agent else 0,
                "run_name": self.config.run_name,
                "stage": name,
            },
            pipeline=self.config.to_dict(),
        )

    def summary(self) -> str:
        lines = [f"Training run '{self.config.run_name}'"]
        for result in self.results:
            if result.skipped:
                lines.append(f"  {result.name:<24} skipped: {result.skipped}")
                continue
            lines.append(
                f"  {result.name:<24} {result.steps:>8} steps in "
                f"{result.wall_seconds:6.1f}s  reward {result.final_reward:+7.3f}  "
                f"speedup {result.final_speedup:5.2f}x  "
                f"single {result.single_device_rate:5.1%}"
            )
            lines.append(f"    -> {result.artefact}")
        return "\n".join(lines)


def train(config: PipelineConfig | None = None, **kwargs) -> TrainingPipeline:
    """Convenience entry point used by ``gpuhive train``."""
    if config is None:
        config = PipelineConfig(**kwargs)
    pipeline = TrainingPipeline(config)
    pipeline.run()
    return pipeline
