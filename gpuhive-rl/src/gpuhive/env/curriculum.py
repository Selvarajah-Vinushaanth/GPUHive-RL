"""The training curriculum (Sec. 3.4.1).

    "A curriculum begins with large tasks on idle devices, where the reward
    signal is cleanest, and progressively introduces small tasks and background
    load."

The reasoning is worth restating because it determines the stage order.  On a
large task on idle devices, the difference between a good and a bad split is tens
of milliseconds against a background of hundreds -- easily above the measurement
noise, so the gradient is informative from the first episode.  On a small task
the entire decision is worth microseconds and the noise floor swallows it, so an
agent that starts there learns nothing and an agent that arrives there with a
working notion of throughput learns the crossover quickly.  Background load is
introduced last because it is the hardest signal: it changes the right answer
from step to step, and an agent that has not yet learned the static answer cannot
tell load-induced variation from its own bad decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from gpuhive.core import TaskSpec, get_logger

log = get_logger("gpuhive.env.curriculum")


@dataclass
class CurriculumStage:
    """One phase of training.

    Attributes
    ----------
    regimes:
        Task size regimes drawn from in this stage.
    load_range:
        Background utilisation sampled uniformly from this range, per device.
    load_volatility:
        Step-to-step drift of the background load process.  Zero means the load
        is fixed within an episode.
    free_mem_range:
        Free-memory fraction, so the agent meets memory pressure before it meets
        it in production.
    fraction:
        Share of the total step budget spent in this stage.
    """

    name: str
    regimes: tuple[str, ...]
    load_range: tuple[float, float] = (0.0, 0.0)
    load_volatility: float = 0.0
    free_mem_range: tuple[float, float] = (0.85, 0.95)
    fraction: float = 0.25
    description: str = ""


DEFAULT_CURRICULUM: tuple[CurriculumStage, ...] = (
    CurriculumStage(
        name="large-idle",
        regimes=("huge", "large"),
        load_range=(0.0, 0.0),
        free_mem_range=(0.88, 0.95),
        fraction=0.20,
        description=(
            "Large tasks on idle devices. The gap between a good and a bad split "
            "is far above the noise floor, so the throughput signal is learnable "
            "before anything else is introduced."
        ),
    ),
    CurriculumStage(
        name="mixed-idle",
        regimes=("huge", "large", "medium"),
        load_range=(0.0, 0.15),
        free_mem_range=(0.80, 0.95),
        fraction=0.20,
        description=(
            "Medium tasks enter, where the merge and transfer terms start to "
            "matter relative to compute and the optimal participant count drops "
            "below 'all of them'."
        ),
    ),
    CurriculumStage(
        name="all-sizes",
        regimes=("huge", "large", "medium", "small", "tiny"),
        load_range=(0.0, 0.30),
        load_volatility=0.03,
        free_mem_range=(0.65, 0.95),
        fraction=0.25,
        description=(
            "Small and tiny tasks enter. This is where the single-device "
            "crossover is learned: below some size every split loses, and the "
            "regression penalty is what teaches it."
        ),
    ),
    CurriculumStage(
        name="loaded",
        regimes=("huge", "large", "medium", "small", "tiny"),
        load_range=(0.0, 0.85),
        load_volatility=0.10,
        free_mem_range=(0.35, 0.95),
        fraction=0.35,
        description=(
            "Heavy and volatile background load, plus memory pressure. This is "
            "the stage that separates a learned policy from any static ratio "
            "(supposition ii) -- and the only stage in which live telemetry in "
            "the state can possibly pay for itself."
        ),
    ),
)


class Curriculum:
    """Schedules stages over a step budget and samples tasks from them."""

    def __init__(
        self,
        tasks: Sequence[TaskSpec],
        stages: Sequence[CurriculumStage] = DEFAULT_CURRICULUM,
        total_steps: int = 100_000,
        *,
        seed: int = 0,
        enabled: bool = True,
    ):
        if not tasks:
            raise ValueError("curriculum needs at least one task")
        self.tasks = list(tasks)
        self.stages = list(stages)
        self.total_steps = max(1, int(total_steps))
        self.rng = np.random.default_rng(seed)
        self.enabled = bool(enabled)
        self._by_regime = self._bucket()
        self._boundaries = self._schedule()
        self.step_count = 0

    # ------------------------------------------------------------- internals
    def _bucket(self) -> dict[str, list[TaskSpec]]:
        from gpuhive_workloads.suite import WORKLOAD_SUITE

        label_to_regime: dict[tuple[str, str], str] = {}
        for kind, points in WORKLOAD_SUITE.items():
            for point in points:
                label_to_regime[(kind, point.label)] = point.regime

        buckets: dict[str, list[TaskSpec]] = {}
        for task in self.tasks:
            label = task.name.split("/")[-1]
            regime = label_to_regime.get((task.kind.value, label), "medium")
            buckets.setdefault(regime, []).append(task)
        return buckets

    def _schedule(self) -> list[tuple[int, CurriculumStage]]:
        total_fraction = sum(s.fraction for s in self.stages) or 1.0
        boundaries: list[tuple[int, CurriculumStage]] = []
        cursor = 0
        for stage in self.stages:
            cursor += int(self.total_steps * stage.fraction / total_fraction)
            boundaries.append((cursor, stage))
        if boundaries:
            boundaries[-1] = (self.total_steps + 1, boundaries[-1][1])
        return boundaries

    # ------------------------------------------------------------------ API
    @property
    def stage(self) -> CurriculumStage:
        """The stage the current step falls in."""
        if not self.enabled:
            return self.stages[-1]
        for boundary, stage in self._boundaries:
            if self.step_count < boundary:
                return stage
        return self.stages[-1]

    def advance(self, steps: int = 1) -> None:
        self.step_count += int(steps)

    def sample_task(self) -> TaskSpec:
        """Draw a task from the regimes the current stage allows."""
        stage = self.stage
        pool: list[TaskSpec] = []
        for regime in stage.regimes:
            pool.extend(self._by_regime.get(regime, []))
        if not pool:
            pool = self.tasks
        return pool[int(self.rng.integers(0, len(pool)))]

    def sample_conditions(self, n_devices: int) -> dict:
        """Draw a background-load and free-memory condition for this stage."""
        stage = self.stage
        lo, hi = stage.load_range
        load = self.rng.uniform(lo, hi, size=n_devices) if hi > lo else np.zeros(n_devices)
        flo, fhi = stage.free_mem_range
        free = self.rng.uniform(flo, fhi, size=n_devices)
        # Occasionally load exactly one device heavily.  A uniformly-loaded
        # machine is still a machine with one right answer that a static ratio
        # could express; a machine with one busy device is not, and that is the
        # case supposition (ii) is about.
        if hi > 0.3 and self.rng.random() < 0.35:
            victim = int(self.rng.integers(0, n_devices))
            load[victim] = float(self.rng.uniform(0.5, 0.95))
        # Also expose asymmetric single-device VRAM contention (e.g. a co-resident
        # LLM engine holding >85% of GPU0 memory while peer GPUs remain free).
        if (fhi - flo) > 0.12 and n_devices >= 2 and self.rng.random() < 0.18:
            mem_victim = int(self.rng.integers(0, n_devices))
            free[mem_victim] = float(self.rng.uniform(0.02, 0.16))
        return {
            "load": load,
            "free_fraction": free,
            "volatility": stage.load_volatility,
            "stage": stage.name,
        }

    def progress(self) -> float:
        return min(1.0, self.step_count / self.total_steps)

    def summary(self) -> str:
        lines = [f"Curriculum over {self.total_steps} steps:"]
        prev = 0
        for boundary, stage in self._boundaries:
            end = min(boundary, self.total_steps)
            lines.append(
                f"  {prev:>7}-{end:<7} {stage.name:<12} "
                f"regimes={','.join(stage.regimes)} "
                f"load={stage.load_range[0]:.2f}-{stage.load_range[1]:.2f}"
            )
            prev = end
        counts = {k: len(v) for k, v in sorted(self._by_regime.items())}
        lines.append(f"  tasks by regime: {counts}")
        return "\n".join(lines)
