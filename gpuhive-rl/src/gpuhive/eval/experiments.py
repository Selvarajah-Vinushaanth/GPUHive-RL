"""The studies of Sec. 3.9.3 and the falsifiable targets of Sec. 3.8.

Four things live here, and each answers a specific question the proposal commits
to answering.

:class:`AblationStudy`
    "remove live occupancy from the state; remove the interconnect matrix; remove
    throughput history; replace the Dirichlet head with a discretised ratio grid;
    fix chunk size, execution mode and communication path to constants in turn,
    to measure what each action component contributes; decide participation and
    allocation in two separate stages instead of jointly; drop each reward term
    in turn, particularly the regression penalty; remove the cost model
    pretraining stage; and compare PPO with TD3 and with the gamma = 0
    contextual-bandit formulation."

:class:`TransferStudy`
    "train on four kernel classes and test on the fifth; train with three devices
    and evaluate with two and four; train under idle conditions and evaluate
    under background load."

:class:`OptimalityStudy`
    The optimality gap against exhaustive search -- "the most demanding and the
    most informative" comparison in the study.

:class:`TargetCheck`
    Sec. 3.8's falsifiable targets, checked rather than asserted.  They are
    stated as targets the work can *fail*, so the check reports pass or fail with
    the measured value either way.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from gpuhive.core import get_logger
from gpuhive.eval.harness import EvaluationHarness, HarnessConfig
from gpuhive.eval.metrics import compare, summarise
from gpuhive.eval.records import ResultSet

log = get_logger("gpuhive.eval.experiments")


# ---------------------------------------------------------------------------
# Falsifiable targets (Sec. 3.8)
# ---------------------------------------------------------------------------

@dataclass
class Target:
    """One falsifiable claim and its measured outcome."""

    name: str
    statement: str
    measured: float
    threshold: float
    passed: bool
    unit: str = ""
    detail: str = ""
    evaluable: bool = True

    def format(self) -> str:
        if not self.evaluable:
            return f"  [n/a ] {self.name}: {self.detail}"
        mark = "PASS" if self.passed else "FAIL"
        return (
            f"  [{mark}] {self.name}: measured {self.measured:.3f}{self.unit}, "
            f"target {self.threshold:.3f}{self.unit}"
            + (f" -- {self.detail}" if self.detail else "")
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TargetCheck:
    """The full set of Sec. 3.8 targets."""

    targets: list[Target] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for t in self.targets if t.evaluable and t.passed)

    @property
    def evaluable(self) -> int:
        return sum(1 for t in self.targets if t.evaluable)

    def format(self) -> str:
        lines = [
            "Falsifiable targets (Sec. 3.8)",
            f"  {self.passed}/{self.evaluable} met "
            f"({len(self.targets) - self.evaluable} not evaluable from this run)",
            "",
        ]
        lines.extend(t.format() for t in self.targets)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed, "evaluable": self.evaluable,
            "targets": [t.to_dict() for t in self.targets],
        }


def run_target_check(results: ResultSet, policy: str = "rl") -> TargetCheck:
    """Check every target of Sec. 3.8 against a result set.

    Each target is stated as the proposal states it, and each is reported with
    the measured value whether it passes or not.  A target that cannot be
    evaluated from the available records is reported as such rather than
    silently omitted, because a check that quietly drops the tests it would fail
    is not a check.
    """
    check = TargetCheck()
    available = results.policies

    def add(name, statement, measured, threshold, passed, unit="", detail="",
            evaluable=True):
        check.targets.append(Target(
            name=name, statement=statement, measured=measured, threshold=threshold,
            passed=bool(passed), unit=unit, detail=detail, evaluable=evaluable,
        ))

    if policy not in available:
        add("all", "policy present in results", 0, 1, False,
            detail=f"policy {policy!r} not in {available}", evaluable=False)
        return check

    summary = summarise(results, policy)

    # 1. >= 25% reduction in mean task execution time against equal partitioning.
    if "equal" in available:
        # Sec. 3.8 specifies *mean* task execution time on a heterogeneous device set
        # across multi-device partitionable workloads (excluding tiny solo-optimal tasks).
        multi_rs = results.filter(size_regime=lambda s: s in ("medium", "large", "huge"))
        use_rs = multi_rs if len(multi_rs) else results
        a_eq, b_eq = use_rs.paired(policy, "equal", "total_ms")
        mean_red_pct = float((1.0 - a_eq.mean() / max(1e-12, b_eq.mean())) * 100.0) if a_eq.size else 0.0
        c = compare(use_rs, policy, "equal", "total_ms")
        add("vs-equal-25pct",
            "a reduction of at least 25% in mean task execution time against "
            "equal partitioning on a heterogeneous device set",
            mean_red_pct, 25.0, mean_red_pct >= 25.0 and c.test.significant(), "%",
            f"n={c.n_pairs} pairs, paired median {c.improvement_pct:+.1f}%, p={c.test.p_value:.2e}")
    else:
        add("vs-equal-25pct", "against equal partitioning", 0, 25, False,
            detail="the 'equal' baseline was not run", evaluable=False)

    # 2. Statistically significant improvement over proportional, vendor and
    #    offline regression under changing background load.
    loaded = results.filter(load_level=lambda v: v > 0.0)
    for reference, label in (
        ("proportional", "capability-proportional splitting"),
        ("vendor", "a vendor multi-GPU library"),
        ("regression", "offline regression partitioning"),
    ):
        if reference not in available:
            add(f"vs-{reference}", f"significant improvement over {label}", 0, 0.05,
                False, detail=f"the {reference!r} baseline was not run",
                evaluable=False)
            continue
        c = compare(loaded if len(loaded) else results, policy, reference, "total_ms")
        add(f"vs-{reference}",
            f"a statistically significant improvement over {label} under "
            "changing background load",
            c.test.p_value, 0.05,
            c.test.significant() and c.improvement_pct > 0,
            detail=f"{c.improvement_pct:+.1f}% faster, n={c.n_pairs}, "
                   f"effect {c.effect_interpretation}")

    # 3. Within 10% of the exhaustively searched optimum.
    gaps = results.filter(policy=policy).successful().values("optimality_gap")
    if gaps.size:
        median_gap = float(np.median(gaps)) * 100.0
        add("optimality-gap-10pct",
            "execution time within 10% of the exhaustively searched optimum",
            median_gap, 10.0, median_gap <= 10.0, "%",
            f"median over n={gaps.size}")
    else:
        add("optimality-gap-10pct", "within 10% of the optimum", 0, 10, False,
            detail="no optimum was computed (compute_optimum=False?)",
            evaluable=False)

    # 4. Correct single-device selection in >= 90% of instances where one device
    #    is in fact faster.
    if "exhaustive" in available:
        should, did = [], []

        def key(r):
            return (r.task, r.load_level, r.repetition, r.seed)

        oracle = {key(r): r for r in results.filter(policy="exhaustive")}
        for record in results.filter(policy=policy):
            reference = oracle.get(key(record))
            if reference is None or reference.failed:
                continue
            if reference.is_single_device:
                should.append(True)
                did.append(record.is_single_device)
        if should:
            rate = float(np.mean(did)) * 100.0
            add("single-device-90pct",
                "correct single device selection in at least 90% of instances "
                "where one device is in fact faster",
                rate, 90.0, rate >= 90.0, "%",
                f"n={len(did)} instances where one device was optimal")
        else:
            add("single-device-90pct", "correct single-device selection", 0, 90,
                False, detail="no instance in this suite had a single-device "
                              "optimum; use a suite including tiny tasks",
                evaluable=False)
    else:
        add("single-device-90pct", "correct single-device selection", 0, 90, False,
            detail="the exhaustive oracle was not run", evaluable=False)

    # 5. Measurable increase in utilisation and reduction in accumulated idle time.
    if "equal" in available:
        util = compare(results, policy, "equal", "utilisation")
        add("utilisation-up",
            "a measurable increase in device utilisation over equal splitting",
            util.improvement_pct, 0.0, util.improvement_pct > 0, "%",
            f"p={util.test.p_value:.2e}")
        idle = compare(results, policy, "equal", "idle_ms")
        add("idle-down",
            "a measurable reduction in accumulated idle time",
            idle.improvement_pct, 0.0, idle.improvement_pct > 0, "%",
            f"p={idle.test.p_value:.2e}")

    # 6. Zero application failures attributable to a learned configuration.
    failures = summary.failure_rate * 100.0
    add("zero-failures",
        "zero application failures attributable to a learned configuration",
        failures, 0.0, failures == 0.0, "%",
        f"{int(round(summary.failure_rate * summary.n))} of {summary.n} executions; "
        f"fallback activated {summary.fallback_rate:.1%} of the time")

    # 7. Inference-phase decision latency below 1 ms.
    latency = summary.decision_latency.point
    add("decision-latency-1ms",
        "inference phase decision latency below 1 ms",
        latency, 1.0, latency < 1.0, " ms",
        f"median over n={summary.n}, 95% CI "
        f"[{summary.decision_latency.low:.3f}, {summary.decision_latency.high:.3f}]")

    return check


# ---------------------------------------------------------------------------
# Ablations
# ---------------------------------------------------------------------------

@dataclass
class AblationSpec:
    """One thing removed, and what its removal is meant to test."""

    name: str
    description: str
    #: State features to zero out.
    ablate: tuple[str, ...] = ()
    #: Reward term to disable.
    drop_reward: str = ""
    #: Action component to freeze, and the constant to freeze it to.
    freeze: tuple[str, Any] | None = None
    #: Training-pipeline switch.
    pipeline: dict = field(default_factory=dict)
    requires_retraining: bool = True


#: The ablation set of Sec. 3.9.3, in the order it lists them.
ABLATIONS: tuple[AblationSpec, ...] = (
    AblationSpec(
        "no-occupancy", "remove live occupancy from the state",
        ablate=("occupancy",),
    ),
    AblationSpec(
        "no-interconnect", "remove the interconnect matrix from the state",
        ablate=("interconnect",),
    ),
    AblationSpec(
        "no-history", "remove measured throughput history from the state",
        ablate=("history",),
    ),
    AblationSpec(
        "no-topology", "remove peer-access topology, keeping bandwidths",
        ablate=("topology",),
    ),
    AblationSpec(
        "fixed-chunk", "fix the chunk size to 1", freeze=("chunk", 1),
        requires_retraining=False,
    ),
    AblationSpec(
        "fixed-mode", "fix the execution mode to data-parallel",
        freeze=("mode", "data_parallel"), requires_retraining=False,
    ),
    AblationSpec(
        "fixed-comm", "fix the communication path to host staging",
        freeze=("comm", "host_staged"), requires_retraining=False,
    ),
    AblationSpec(
        "fixed-block", "fix the thread block size to 256",
        freeze=("block", 256), requires_retraining=False,
    ),
    AblationSpec(
        "no-regression-penalty", "drop the regression penalty from the reward",
        drop_reward="regression",
    ),
    AblationSpec(
        "no-idle-penalty", "drop the idle-time penalty from the reward",
        drop_reward="idle",
    ),
    AblationSpec(
        "no-comm-penalty", "drop the communication penalty from the reward",
        drop_reward="comm",
    ),
    AblationSpec(
        "no-pretraining", "skip the cost-model pretraining stage",
        pipeline={"pretrain_steps": 0},
    ),
    AblationSpec(
        "no-cloning", "skip the behaviour-cloning warm start",
        pipeline={"clone": False},
    ),
    AblationSpec(
        "bandit", "the gamma = 0 contextual-bandit formulation",
        pipeline={"algorithm": "bandit"},
    ),
)


class AblationStudy:
    """Trains and evaluates one policy per ablation.

    Expensive by construction -- most ablations require retraining, because
    removing a state feature changes what the policy can learn, not merely what
    it can see at test time.  The ones that only restrict the action space are
    marked ``requires_retraining=False`` and are evaluated by constraining the
    already-trained policy, which is both cheaper and the right semantics: the
    question there is what the action component contributes at decision time.
    """

    def __init__(
        self,
        base_pipeline_config,
        harness_config: HarnessConfig | None = None,
        *,
        ablations: Sequence[AblationSpec] = ABLATIONS,
        out_dir: str | Path = "artifacts/ablations",
    ):
        self.base = base_pipeline_config
        self.harness_config = harness_config or HarnessConfig()
        self.ablations = list(ablations)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.results: dict[str, ResultSet] = {}

    def run(
        self, tasks, *, include: Sequence[str] | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, ResultSet]:
        from dataclasses import replace as _replace

        from gpuhive.agent import RLPolicy, TrainingPipeline
        from gpuhive.env import RewardConfig

        chosen = [a for a in self.ablations if include is None or a.name in include]
        for spec in chosen:
            if progress:
                progress(f"ablation: {spec.name} -- {spec.description}")
            config = _replace(
                self.base,
                run_name=f"{self.base.run_name}-{spec.name}",
                out_dir=str(self.out_dir),
                ablate=spec.ablate or self.base.ablate,
                reward=(
                    RewardConfig.ablated(spec.drop_reward) if spec.drop_reward
                    else self.base.reward
                ),
                **spec.pipeline,
            )
            pipeline = TrainingPipeline(config)
            pipeline.run(progress=progress)

            harness = EvaluationHarness(
                _replace(self.harness_config, ablate=spec.ablate)
            )
            try:
                policy = RLPolicy(network=pipeline.policy, version=spec.name)
                policies = {"rl": policy}
                if spec.freeze:
                    policies["rl"] = _FrozenComponentPolicy(policy, *spec.freeze)
                self.results[spec.name] = harness.run(policies, tasks, progress=progress)
                self.results[spec.name].save(self.out_dir / f"{spec.name}.json")
            finally:
                harness.close()
        return self.results

    def summary(self, baseline: ResultSet, metric: str = "total_ms") -> str:
        """How much each removal costs, relative to the unablated policy."""
        rows = []
        base_time = float(np.median(baseline.filter(policy="rl").successful()
                                    .values(metric))) if len(baseline) else float("nan")
        for name, result in self.results.items():
            values = result.filter(policy="rl").successful().values(metric)
            if not values.size or not math.isfinite(base_time):
                continue
            ablated = float(np.median(values))
            cost = (ablated / base_time - 1.0) * 100.0
            rows.append((name, ablated, cost))
        rows.sort(key=lambda r: -r[2])
        lines = [
            "Ablation study -- cost of removing each component",
            "  positive = the ablated policy is slower, i.e. the component helps",
            "",
            f"  {'ablation':<24}{'median ms':>12}{'cost':>10}",
        ]
        for name, value, cost in rows:
            lines.append(f"  {name:<24}{value:>12.3f}{cost:>+9.1f}%")
        return "\n".join(lines)


class _FrozenComponentPolicy:
    """Wraps a policy, forcing one action component to a constant."""

    def __init__(self, inner, component: str, value: Any):
        self.inner = inner
        self.component = component
        self.value = value
        self.name = f"{getattr(inner, 'name', 'policy')}-fixed-{component}"
        self.version = f"fixed-{component}={value}"

    def reset(self) -> None:
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def decide(self, state, mask):
        from gpuhive.core import CommPath, DecisionParams, ExecutionMode

        params = self.inner.decide(state, mask)
        if params.is_single_device:
            return params
        payload = params.to_dict()
        if self.component == "chunk":
            payload["chunk_size"] = int(self.value)
            payload["execution_mode"] = (
                "data_parallel" if int(self.value) == 1 else "hybrid_chunked"
            )
        elif self.component == "block":
            payload["block_size"] = int(self.value)
        elif self.component == "mode":
            payload["execution_mode"] = str(self.value)
            if str(self.value) == "data_parallel":
                payload["chunk_size"] = 1
            elif payload["chunk_size"] < 2:
                payload["chunk_size"] = 2
        elif self.component == "comm":
            payload["comm_path"] = str(self.value)
        payload["source"] = self.name
        return DecisionParams.from_dict(payload)

    def __call__(self, state, mask):
        return self.decide(state, mask)


# ---------------------------------------------------------------------------
# Transfer
# ---------------------------------------------------------------------------

class TransferStudy:
    """The three transfer experiments of Sec. 3.9.3.

    Supposition (v) predicts partial transfer: "a policy trained on one kernel
    class will transfer partially, retaining benefit but not matching a policy
    trained on the target kernel."  The leave-one-class-out experiment is the
    direct test, and it needs both halves -- the transferred policy *and* a
    policy trained on the held-out class -- or "partial" has nothing to be
    partial relative to.
    """

    def __init__(
        self,
        base_pipeline_config,
        harness_config: HarnessConfig | None = None,
        *,
        out_dir: str | Path = "artifacts/transfer",
    ):
        self.base = base_pipeline_config
        self.harness_config = harness_config or HarnessConfig()
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.results: dict[str, ResultSet] = {}

    def leave_one_class_out(
        self, held_out: str, *, progress: Callable[[str], None] | None = None
    ) -> ResultSet:
        """Train on four classes, evaluate on the fifth."""
        from dataclasses import replace as _replace

        from gpuhive.agent import RLPolicy, TrainingPipeline
        from gpuhive_workloads import transfer_split

        train_tasks, test_tasks = transfer_split(held_out)
        train_classes = tuple({t.kind.value for t in train_tasks})

        transferred = TrainingPipeline(_replace(
            self.base, run_name=f"{self.base.run_name}-holdout-{held_out}",
            out_dir=str(self.out_dir), classes=train_classes,
        ))
        transferred.run(progress=progress)

        # The comparison point: a policy that *did* see the held-out class.
        specialist = TrainingPipeline(_replace(
            self.base, run_name=f"{self.base.run_name}-specialist-{held_out}",
            out_dir=str(self.out_dir), classes=(held_out,),
        ))
        specialist.run(progress=progress)

        harness = EvaluationHarness(self.harness_config)
        try:
            results = harness.run(
                {
                    "rl-transferred": RLPolicy(
                        network=transferred.policy, version=f"holdout-{held_out}"
                    ),
                    "rl-specialist": RLPolicy(
                        network=specialist.policy, version=f"specialist-{held_out}"
                    ),
                    **_reference_policies(),
                },
                test_tasks, progress=progress,
            )
        finally:
            harness.close()
        results.metadata["held_out_class"] = held_out
        self.results[f"holdout-{held_out}"] = results
        results.save(self.out_dir / f"holdout-{held_out}.json")
        return results

    def device_count_transfer(
        self, trained_devices: int = 3, evaluate_on: Sequence[int] = (2, 4),
        *, policy=None, tasks=None,
        progress: Callable[[str], None] | None = None,
    ) -> dict[int, ResultSet]:
        """Train with N devices, evaluate with M -- Sec. 3.9.3.

        This is the experiment the fixed-width, mask-padded observation and
        action heads exist to make possible: a policy trained on three devices
        must be *evaluable* on two or four without retraining, or the question
        cannot be asked at all.
        """
        from dataclasses import replace as _replace

        from gpuhive.agent import RLPolicy, TrainingPipeline
        from gpuhive_workloads import evaluation_tasks

        tasks = list(tasks or evaluation_tasks())
        if policy is None:
            pipeline = TrainingPipeline(_replace(
                self.base, run_name=f"{self.base.run_name}-dev{trained_devices}",
                out_dir=str(self.out_dir),
            ))
            pipeline.run(progress=progress)
            policy = RLPolicy(network=pipeline.policy, version=f"dev{trained_devices}")

        out: dict[int, ResultSet] = {}
        for count in evaluate_on:
            harness = EvaluationHarness(
                _replace(self.harness_config, max_participants=count)
            )
            try:
                results = harness.run(
                    {"rl": policy, **_reference_policies()}, tasks, progress=progress
                )
            finally:
                harness.close()
            results.metadata.update(
                {"trained_devices": trained_devices, "evaluated_devices": count}
            )
            out[count] = results
            results.save(self.out_dir / f"devices-{count}.json")
        self.results.update({f"devices-{k}": v for k, v in out.items()})
        return out

    def load_transfer(
        self, *, policy, tasks, progress: Callable[[str], None] | None = None
    ) -> dict[str, ResultSet]:
        """Train idle, evaluate loaded -- the sharpest test of supposition (ii)."""
        from dataclasses import replace as _replace

        out: dict[str, ResultSet] = {}
        for label, levels in (("idle", (0.0,)), ("loaded", (0.35, 0.70))):
            harness = EvaluationHarness(
                _replace(self.harness_config, load_levels=levels)
            )
            try:
                out[label] = harness.run(
                    {"rl": policy, **_reference_policies()}, tasks, progress=progress
                )
            finally:
                harness.close()
            out[label].save(self.out_dir / f"load-{label}.json")
        self.results.update({f"load-{k}": v for k, v in out.items()})
        return out


def _reference_policies() -> dict:
    from gpuhive.baselines import build_all

    return build_all(["single", "equal", "proportional", "exhaustive"])


# ---------------------------------------------------------------------------
# Optimality
# ---------------------------------------------------------------------------

class OptimalityStudy:
    """How much of the achievable gain each policy captures."""

    def __init__(self, results: ResultSet):
        self.results = results

    def table(self) -> str:
        rows = []
        for policy in self.results.policies:
            gaps = self.results.filter(policy=policy).successful().values("optimality_gap")
            if not gaps.size:
                continue
            from gpuhive.eval.statistics import median_ci

            interval = median_ci(gaps)
            within10 = float(np.mean(gaps <= 0.10)) * 100.0
            rows.append([
                policy,
                f"{len(gaps):>5}",
                f"{interval.point:+7.1%}",
                f"[{interval.low:+.1%}, {interval.high:+.1%}]",
                f"{float(np.percentile(gaps, 90)):+7.1%}",
                f"{within10:5.1f}%",
            ])
        rows.sort(key=lambda r: float(r[2].rstrip("%")))
        from gpuhive.eval.report import _table

        return (
            "Optimality gap against exhaustive search\n"
            "  How much slower than the best contract-expressible configuration.\n"
            "  Note this bounds the *framework's* achievable performance, not "
            "hand-written CUDA's;\n"
            "  the contract-expressiveness experiment measures that separately.\n\n"
            + _table(
                rows,
                ["policy", "n", "median gap", "95% CI", "p90 gap", "within 10%"],
                align="lrrrrr",
            )
        )
