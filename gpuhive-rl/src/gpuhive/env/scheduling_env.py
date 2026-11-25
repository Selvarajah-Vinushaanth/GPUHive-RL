"""The Gymnasium environment.  One step = one submitted task (Sec. 3.5.1).

The action space is the compound action of Sec. 3.5.3 exposed as a Gymnasium
``Dict``, and the environment publishes the feasibility mask in the observation
so a masked policy can be trained with any standard library.  That last point
matters: Sec. 3.5.3 requires infeasible actions to be *unreachable* rather than
merely penalised, and an environment that only rejects them afterwards cannot
deliver that.

The environment can drive either backend, which is what makes the three-stage
training schedule of Sec. 3.4.1 a configuration change:

    cost model  -> millions of pretraining steps on a CPU
    hardware    -> thousands of fine-tuning steps on the real machine

Both produce the same :class:`~gpuhive.core.metrics.ExecutionMetrics`, so the
reward function, the logging and the evaluation harness are shared and no result
depends on which backend produced it except through the ``backend`` field, which
is always recorded.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces

    _HAS_GYM = True
except ImportError:  # pragma: no cover - gymnasium is a soft dependency
    gym = None
    spaces = None
    _HAS_GYM = False

from gpuhive.core import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    DecisionParams,
    ExecutionMetrics,
    ExecutionMode,
    FeasibilityMask,
    MAX_DEVICES,
    OBS_DIM,
    SystemState,
    TaskSpec,
    get_logger,
)
from gpuhive.env.curriculum import Curriculum, DEFAULT_CURRICULUM
from gpuhive.env.reward import RewardConfig, RewardFunction

log = get_logger("gpuhive.env")

_BASE = object if not _HAS_GYM else gym.Env


@dataclass
class EnvConfig:
    """Everything that shapes an environment instance."""

    machine: str = "hetero-4"
    #: Optional pool of machine presets sampled per episode for multi-topology generalisation.
    machines: tuple[str, ...] = ()
    backend: str = "simulated"
    #: Episode length in tasks.  Short because the horizon genuinely is short
    #: (Sec. 2.6): the only thing carried between steps is the device state.
    episode_length: int = 32
    seed: int = 0
    reward: RewardConfig = field(default_factory=RewardConfig)
    #: State-feature ablations: {"occupancy", "interconnect", "history", "topology"}.
    ablate: tuple[str, ...] = ()
    #: Verify numerical correctness on every step.  Off during pretraining
    #: (it dominates the step cost) and on during integration testing.
    verify: bool = False
    curriculum: bool = True
    total_steps: int = 100_000
    #: Randomise cost-model constants per episode -- the domain randomisation
    #: the risk register prescribes so the pretrained policy cannot depend on
    #: their exact values.
    domain_randomise: bool = False
    randomisation_strength: float = 0.30
    classes: tuple[str, ...] = ()
    #: Cap on participants, used by the "evaluate with two and four devices"
    #: transfer experiment.
    max_participants: int | None = None
    #: Simulate the code cache so the agent experiences generation cost.
    simulate_cache: bool = False


@dataclass
class StepInfo:
    """The ``info`` dict of one step, as a typed record."""

    task: str
    kernel_class: str
    params: dict
    metrics: dict
    reward_terms: dict
    stage: str
    mask: dict
    validated: bool
    fallback_reason: str = ""
    decision_ms: float = 0.0
    cache_hit: bool = False

    def to_dict(self) -> dict:
        return {
            "task": self.task, "kernel_class": self.kernel_class,
            "params": self.params, "metrics": self.metrics,
            "reward_terms": self.reward_terms, "stage": self.stage,
            "mask": self.mask, "validated": self.validated,
            "fallback_reason": self.fallback_reason,
            "decision_ms": self.decision_ms, "cache_hit": self.cache_hit,
        }


class SchedulingEnv(_BASE):
    """Multi-GPU scheduling as an MDP.

    Observation
        ``{"obs": (OBS_DIM,) float32, "device_mask": (8,), "solo_mask": (8,),
        "chunk_mask": (5,), "block_mask": (5,), "mode_mask": (3,),
        "comm_mask": (5,), "max_participants": ()}``

        The masks are part of the observation rather than hidden state because
        the policy must sample under them.

    Action
        ``{"participation": (8,) binary, "alpha": (8,) positive,
        "chunk": Discrete(5), "block": Discrete(5), "mode": Discrete(3),
        "comm": Discrete(5)}``

        ``alpha`` is the Dirichlet concentration vector of gap G3; the
        environment normalises the sampled shares over the participating subset,
        so a policy may equivalently pass shares directly.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        config: EnvConfig | None = None,
        tasks: Sequence[TaskSpec] | None = None,
        *,
        monitor=None,
        backend=None,
        cost_model=None,
        validator=None,
        code_plane=None,
    ):
        self.config = config or EnvConfig()
        cfg = self.config

        from gpuhive.telemetry import open_monitor

        self.monitor = monitor or open_monitor(cfg.machine, seed=cfg.seed)
        self._snapshot = self.monitor.snapshot(force=True)
        self.n_devices = self._snapshot.n_devices

        if cost_model is None:
            from gpuhive.costmodel import CostModel

            cost_model = CostModel(rng=np.random.default_rng(cfg.seed + 977))
        self.cost_model = cost_model
        self._base_cost_params = cost_model.params

        if backend is None:
            from gpuhive.exec import open_backend

            backend = open_backend(
                cfg.backend, self._snapshot,
                **({"cost_model": cost_model} if cfg.backend == "simulated" else {}),
            )
        self.backend = backend

        if validator is None:
            from gpuhive.security import SecurityValidator

            validator = SecurityValidator(monitor=self.monitor, cost_model=cost_model)
        self.validator = validator
        self.code_plane = code_plane

        from gpuhive.security import MaskBuilder

        self._mask_builder = MaskBuilder(max_participants=cfg.max_participants)
        self.reward_fn = RewardFunction(cfg.reward)

        if tasks is None:
            from gpuhive_workloads import training_tasks

            tasks = training_tasks(cfg.classes or None)
        self.curriculum = Curriculum(
            tasks, DEFAULT_CURRICULUM, total_steps=cfg.total_steps,
            seed=cfg.seed, enabled=cfg.curriculum,
        )

        self.rng = np.random.default_rng(cfg.seed)
        self._step_in_episode = 0
        self._episode_return = 0.0
        self.total_steps = 0
        self.history: list[StepInfo] = []
        self._seen_configs: set[str] = set()

        self._task: TaskSpec | None = None
        self._state: SystemState | None = None
        self._mask: FeasibilityMask | None = None

        if _HAS_GYM:
            self.observation_space = spaces.Dict({
                "obs": spaces.Box(-10.0, 10.0, (OBS_DIM,), dtype=np.float32),
                "device_mask": spaces.MultiBinary(MAX_DEVICES),
                "solo_mask": spaces.MultiBinary(MAX_DEVICES),
                "chunk_mask": spaces.MultiBinary(len(CHUNK_CHOICES)),
                "block_mask": spaces.MultiBinary(len(BLOCK_CHOICES)),
                "mode_mask": spaces.MultiBinary(len(ExecutionMode)),
                "comm_mask": spaces.MultiBinary(len(CommPath)),
                "max_participants": spaces.Box(0, MAX_DEVICES, (1,), dtype=np.float32),
            })
            self.action_space = spaces.Dict({
                "participation": spaces.MultiBinary(MAX_DEVICES),
                "alpha": spaces.Box(1e-3, 1e3, (MAX_DEVICES,), dtype=np.float32),
                "chunk": spaces.Discrete(len(CHUNK_CHOICES)),
                "block": spaces.Discrete(len(BLOCK_CHOICES)),
                "mode": spaces.Discrete(len(ExecutionMode)),
                "comm": spaces.Discrete(len(CommPath)),
            })

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.curriculum.rng = np.random.default_rng(seed)
        self._step_in_episode = 0
        self._episode_return = 0.0
        if self.config.machines and self.config.backend == "simulated":
            from gpuhive.telemetry import open_monitor

            chosen_preset = str(self.config.machines[int(self.rng.integers(0, len(self.config.machines)))])
            self.monitor = open_monitor(chosen_preset, seed=int(self.rng.integers(0, 1_000_000)))
            self._snapshot = self.monitor.snapshot(force=True)
            self.n_devices = self._snapshot.n_devices
            self.backend.set_snapshot(self._snapshot)
            if self.validator is not None and getattr(self.validator, "monitor", None) is not None:
                self.validator.monitor = self.monitor
        if self.config.domain_randomise:
            self.cost_model.params = self._base_cost_params.randomised(
                self.rng, self.config.randomisation_strength
            )
        self._advance_world()
        return self._observation(), {"stage": self.curriculum.stage.name}

    def step(self, action):
        if self._state is None or self._mask is None:
            raise RuntimeError("call reset() before step()")

        decision_started = time.perf_counter()
        params = self.decode_action(action)
        params.decision_latency_ms = (time.perf_counter() - decision_started) * 1000.0

        # ---- Gate 1 ---------------------------------------------------
        result = self.validator.validate(params, self._state, substitute=True)
        executed = result.params

        # ---- code-generation plane (optional on this path) ------------
        artefact = None
        cache_hit = False
        if self.code_plane is not None:
            outcome = self.code_plane.resolve(self._task, executed)
            artefact = outcome.artefact
            cache_hit = outcome.cache_hit
        elif self.config.simulate_cache:
            # Model the cache without generating anything, so pretraining can
            # experience the cost of a never-repeating configuration.
            key = executed.config_hash
            cache_hit = key in self._seen_configs
            self._seen_configs.add(key)
        else:
            cache_hit = True

        # ---- execution -------------------------------------------------
        metrics = self._execute(executed, artefact, cache_hit)
        terms = self.reward_fn.compute(metrics, n_devices=executed.n_devices)
        reward = terms.total
        self._episode_return += reward

        info = StepInfo(
            task=self._task.name,
            kernel_class=self._task.kind.value,
            params=executed.to_dict(),
            metrics=metrics.to_dict(),
            reward_terms=terms.to_dict(),
            stage=self.curriculum.stage.name,
            mask=self._mask.to_dict(),
            validated=result.accepted,
            fallback_reason=result.fallback_reason,
            decision_ms=params.decision_latency_ms,
            cache_hit=cache_hit,
        )
        self.history.append(info)
        if len(self.history) > 20000:
            del self.history[:10000]

        self._step_in_episode += 1
        self.total_steps += 1
        self.curriculum.advance()

        terminated = False
        truncated = self._step_in_episode >= self.config.episode_length
        if not truncated:
            self._advance_world()

        return self._observation(), float(reward), terminated, truncated, info.to_dict()

    # ---------------------------------------------------------------- action
    def decode_action(self, action: Any) -> DecisionParams:
        """Turn a raw action into a well-formed decision, under the mask.

        Masking is applied here, once, so that every policy -- learned, heuristic
        or random -- is subject to the same feasibility boundary and a comparison
        between them is not confounded by one of them proposing configurations
        the others could not.
        """
        mask = self._mask
        ids = list(mask.device_ids)

        if isinstance(action, DecisionParams):
            return action
        if not isinstance(action, dict):
            action = self._array_to_dict(np.asarray(action, dtype=np.float64))

        participation = np.asarray(
            action.get("participation", np.ones(MAX_DEVICES)), dtype=float
        ).reshape(-1)[: len(ids)]
        alpha = np.asarray(
            action.get("alpha", np.ones(MAX_DEVICES)), dtype=float
        ).reshape(-1)[: len(ids)]
        alpha = np.clip(np.nan_to_num(alpha, nan=1.0), 1e-6, None)

        allowed = np.asarray(mask.device_allowed, dtype=bool)
        chosen = (participation > 0.5) & allowed
        if not chosen.any():
            # Nothing selected: fall back to the highest-weighted device that is
            # allowed to run the whole task alone.  This is the single-device
            # outcome, which is a legitimate decision, not an error.
            solo = np.asarray(mask.solo_allowed, dtype=bool)
            pool = solo if solo.any() else allowed
            scores = np.where(pool, alpha, -np.inf)
            chosen = np.zeros_like(allowed)
            chosen[int(np.argmax(scores))] = True

        selected = [ids[i] for i in range(len(ids)) if chosen[i]]
        if len(selected) > mask.max_participants:
            order = np.argsort(-np.where(chosen, alpha, -np.inf))
            keep = set(int(i) for i in order[: mask.max_participants])
            selected = [ids[i] for i in range(len(ids)) if chosen[i] and i in keep]

        shares = np.array([alpha[ids.index(g)] for g in selected], dtype=float)
        if shares.sum() <= 0:
            shares = np.ones_like(shares)
        shares = shares / shares.sum()

        if len(selected) == 1:
            solo = list(mask.solo_allowed)
            pos = ids.index(selected[0])
            if not solo[pos]:
                # This device cannot hold the whole task; prefer one that can.
                alternatives = mask.allowed_solo
                if alternatives:
                    selected = [alternatives[0]]
                    shares = np.array([1.0])
            return DecisionParams.single_device(
                selected[0],
                block_size=self._pick(BLOCK_CHOICES, action.get("block", 2),
                                      mask.block_allowed),
                source="rl",
            )

        chunk = self._pick(CHUNK_CHOICES, action.get("chunk", 0), mask.chunk_allowed)
        block = self._pick(BLOCK_CHOICES, action.get("block", 2), mask.block_allowed)
        mode = self._pick_enum(ExecutionMode, action.get("mode", 1), mask.mode_allowed,
                               exclude=ExecutionMode.SINGLE_DEVICE)
        comm = self._pick_comm(action.get("comm", 4), selected)
        if mode is ExecutionMode.DATA_PARALLEL:
            chunk = 1
        elif chunk < 2:
            chunk = 2
        return DecisionParams.from_arrays(
            selected, shares, chunk_size=chunk, block_size=block,
            execution_mode=mode, comm_path=comm, source="rl",
        )

    @staticmethod
    def _pick(choices: Sequence[int], index: Any, allowed: np.ndarray) -> int:
        allowed = np.asarray(allowed, dtype=bool)
        index = int(np.asarray(index).reshape(-1)[0]) if not np.isscalar(index) else int(index)
        index = max(0, min(len(choices) - 1, index))
        if allowed[index]:
            return int(choices[index])
        # Nearest allowed choice, so a masked selection degrades to something
        # adjacent rather than to an arbitrary default.
        order = np.argsort(np.abs(np.arange(len(choices)) - index))
        for candidate in order:
            if allowed[candidate]:
                return int(choices[candidate])
        return int(choices[0])

    @staticmethod
    def _pick_enum(enum_cls, index: Any, allowed: np.ndarray, exclude=None):
        members = list(enum_cls)
        allowed = np.asarray(allowed, dtype=bool).copy()
        if exclude is not None:
            allowed[members.index(exclude)] = False
        index = int(np.asarray(index).reshape(-1)[0]) if not np.isscalar(index) else int(index)
        index = max(0, min(len(members) - 1, index))
        if allowed[index]:
            return members[index]
        order = np.argsort(np.abs(np.arange(len(members)) - index))
        for candidate in order:
            if allowed[candidate]:
                return members[candidate]
        return members[index]

    def _pick_comm(self, index: Any, selected: Sequence[int]) -> CommPath:
        """Choose a comm path that is actually available for *this* subset.

        The mask offers any path some admissible pair supports, because the
        subset is not known when the mask is built.  Here it is, so the choice is
        narrowed to what this subset can really do -- and host staging is always
        in that set, so the narrowing can never come up empty.
        """
        same_node = self._state.snapshot.same_node(selected)
        supported = self._state.interconnect.supported_paths(selected, same_node)
        supported = [p for p in supported if p is not CommPath.NONE] or [CommPath.HOST_STAGED]
        members = list(CommPath)
        index = int(np.asarray(index).reshape(-1)[0]) if not np.isscalar(index) else int(index)
        index = max(0, min(len(members) - 1, index))
        wanted = members[index]
        if wanted in supported:
            return wanted
        order = sorted(supported, key=lambda p: abs(members.index(p) - index))
        return order[0]

    @staticmethod
    def _array_to_dict(vector: np.ndarray) -> dict:
        """Interpret a flat action vector, for libraries that need a Box space.

        Layout: ``[participation(8) | alpha(8) | chunk | block | mode | comm]``.
        """
        vector = vector.reshape(-1)
        need = 2 * MAX_DEVICES + 4
        if vector.size < need:
            vector = np.pad(vector, (0, need - vector.size))
        return {
            "participation": vector[:MAX_DEVICES],
            "alpha": np.exp(np.clip(vector[MAX_DEVICES:2 * MAX_DEVICES], -6, 6)),
            "chunk": int(round(vector[2 * MAX_DEVICES])),
            "block": int(round(vector[2 * MAX_DEVICES + 1])),
            "mode": int(round(vector[2 * MAX_DEVICES + 2])),
            "comm": int(round(vector[2 * MAX_DEVICES + 3])),
        }

    # ------------------------------------------------------------- internals
    def _advance_world(self) -> None:
        """Draw the next task and evolve the machine."""
        cfg = self.config
        self._task = self.curriculum.sample_task()
        conditions = self.curriculum.sample_conditions(self.n_devices)

        from gpuhive.telemetry import SimulatedMonitor

        if isinstance(self.monitor, SimulatedMonitor):
            self.monitor.set_load(conditions["load"])
            self.monitor.set_free_fraction(conditions["free_fraction"])
            if conditions["volatility"] > 0:
                self.monitor.load_volatility = conditions["volatility"]
                self.monitor.advance()
        snapshot = self.monitor.snapshot(force=True)
        self._snapshot = snapshot
        self.backend.set_snapshot(snapshot)

        self._state = SystemState.build(self._task, snapshot, ablate=cfg.ablate)
        self._mask = self._mask_builder.build(self._state)

    def _execute(self, params: DecisionParams, artefact, cache_hit: bool) -> ExecutionMetrics:
        from gpuhive.exec.base import ExecutionRequest

        try:
            return self.backend.run(ExecutionRequest(
                spec=self._task, params=params, artefact=artefact,
                verify=self.config.verify, seed=self.config.seed,
                options={"state": self._state, "snapshot": self._snapshot,
                         "cache_hit": cache_hit},
            ))
        except Exception as exc:  # an environment must not die on a bad action
            log.error("execution raised for %s under %s: %s", self._task.name, params, exc)
            return ExecutionMetrics.failure(
                str(exc), selected_gpus=list(params.selected_gpus),
                backend=getattr(self.backend, "name", "unknown"),
                task_name=self._task.name,
            )

    def _observation(self) -> dict:
        mask = self._mask
        dev_m = np.zeros(MAX_DEVICES, dtype=np.int8)
        solo_m = np.zeros(MAX_DEVICES, dtype=np.int8)
        n = min(MAX_DEVICES, mask.device_allowed.size)
        dev_m[:n] = mask.device_allowed[:n].astype(np.int8)
        solo_m[:n] = mask.solo_allowed[:n].astype(np.int8)
        return {
            "obs": self._state.observe(),
            "device_mask": dev_m,
            "solo_mask": solo_m,
            "chunk_mask": mask.chunk_allowed.astype(np.int8),
            "block_mask": mask.block_allowed.astype(np.int8),
            "mode_mask": mask.mode_allowed.astype(np.int8),
            "comm_mask": mask.comm_allowed.astype(np.int8),
            "max_participants": np.array([mask.max_participants], dtype=np.float32),
        }

    # --------------------------------------------------------------- extras
    @property
    def state(self) -> SystemState:
        return self._state

    @property
    def task(self) -> TaskSpec:
        return self._task

    @property
    def mask(self) -> FeasibilityMask:
        return self._mask

    def evaluate_params(self, params: DecisionParams) -> tuple[float, ExecutionMetrics]:
        """Run *params* on the current state without advancing the environment.

        This is how every baseline policy is measured through the same execution
        path as the learned one, and how the exhaustive-search optimum is
        evaluated at the same state the agent saw.
        """
        result = self.validator.validate(params, self._state, substitute=True)
        metrics = self._execute(result.params, None, True)
        terms = self.reward_fn.compute(metrics, n_devices=result.params.n_devices)
        return terms.total, metrics

    def render(self):  # pragma: no cover - human diagnostics only
        if self._state is None:
            print("environment not reset")
            return
        print(f"task {self._task.name}  stage {self.curriculum.stage.name}")
        for dev in self._state.devices:
            print(f"  GPU{dev.index} {dev.name[:24]:<24} util={dev.utilisation:.2f} "
                  f"free={dev.free_mem_bytes/1e9:5.1f}GB "
                  f"theta={dev.effective_throughput(self._task.kind)/1e12:6.2f}T")

    def close(self):
        try:
            self.backend.close()
        except Exception:  # pragma: no cover
            pass
