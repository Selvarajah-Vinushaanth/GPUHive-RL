"""Task suites for training, evaluation and transfer experiments.

Three distinct sets, and the distinction is methodological rather than
cosmetic:

``training_tasks``
    What the RL agent sees during hardware fine-tuning.  Follows the curriculum
    of Sec. 3.4.1 -- "begins with large tasks on idle devices, where the reward
    signal is cleanest, and progressively introduces small tasks and background
    load".

``evaluation_tasks``
    What the results tables are computed over.  Includes the small sizes at
    which the correct answer is "one device", because a suite of only large
    tasks would let a policy that always splits look perfect.

    **It is not disjoint from the training set, and cannot be.**  The regimes
    overlap on ``tiny`` and ``medium`` -- 14 of the 19 evaluation tasks -- and
    only the five ``huge`` sizes are never trained on.  The overlap is not an
    oversight: an agent that never trains on small tasks cannot learn to
    decline to parallelise, which is gap G4 and precisely what the
    single-device-crossover target measures.  Holding those sizes out of
    training would remove the capability the evaluation exists to detect.

    The consequence is for *reporting*, not for training.  A gain measured over
    the full suite is an in-distribution result and must be described as one.
    ``evaluation_tasks(held_out_only=True)`` gives the five sizes no training
    run has seen; that figure, together with the leave-one-class-out experiment
    in :func:`transfer_split`, is what supports a generalisation claim.

``transfer_split``
    Leave-one-class-out partitions for the transfer experiment of Sec. 3.9.3
    ("train on four kernel classes and test on the fifth").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from gpuhive.core import KernelClass, TaskSpec
from gpuhive_workloads.base import REGISTRY, get_workload


@dataclass(frozen=True)
class SizePoint:
    """One problem size, with the regime it is meant to probe."""

    dims: dict
    label: str
    regime: str          # "tiny" | "small" | "medium" | "large" | "huge"


#: Size ladders per class.  Each spans roughly four orders of magnitude in work,
#: which is what makes the single-device crossover visible: the smallest entries
#: are launch-overhead dominated and should never be split, the largest are
#: firmly in the regime where any reasonable split wins.
WORKLOAD_SUITE: dict[str, list[SizePoint]] = {
    KernelClass.MATMUL.value: [
        SizePoint({"M": 128, "N": 128, "K": 128}, "128^3", "tiny"),
        SizePoint({"M": 512, "N": 512, "K": 512}, "512^3", "small"),
        SizePoint({"M": 1024, "N": 1024, "K": 1024}, "1K^3", "small"),
        SizePoint({"M": 2048, "N": 2048, "K": 2048}, "2K^3", "medium"),
        SizePoint({"M": 4096, "N": 4096, "K": 4096}, "4K^3", "medium"),
        SizePoint({"M": 8192, "N": 8192, "K": 8192}, "8K^3", "large"),
        SizePoint({"M": 12288, "N": 12288, "K": 8192}, "12K.12K.8K", "large"),
        SizePoint({"M": 16384, "N": 16384, "K": 8192}, "16K.16K.8K", "huge"),
    ],
    KernelClass.CONV2D.value: [
        SizePoint({"N": 2, "C": 3, "H": 64, "W": 64, "K": 8, "R": 3, "S": 3}, "2x64", "tiny"),
        SizePoint({"N": 8, "C": 3, "H": 128, "W": 128, "K": 32, "R": 3, "S": 3}, "8x128", "small"),
        SizePoint({"N": 16, "C": 3, "H": 256, "W": 256, "K": 32, "R": 3, "S": 3}, "16x256", "medium"),
        SizePoint({"N": 32, "C": 3, "H": 256, "W": 256, "K": 64, "R": 3, "S": 3}, "32x256", "medium"),
        SizePoint({"N": 64, "C": 3, "H": 512, "W": 512, "K": 64, "R": 3, "S": 3}, "64x512", "large"),
        SizePoint({"N": 128, "C": 3, "H": 512, "W": 512, "K": 64, "R": 5, "S": 5}, "128x512r5", "huge"),
    ],
    KernelClass.STENCIL.value: [
        SizePoint({"H": 256, "W": 256, "steps": 2}, "256^2s2", "tiny"),
        SizePoint({"H": 1024, "W": 1024, "steps": 4}, "1K^2s4", "small"),
        SizePoint({"H": 2048, "W": 2048, "steps": 8}, "2K^2s8", "medium"),
        SizePoint({"H": 4096, "W": 4096, "steps": 8}, "4K^2s8", "medium"),
        SizePoint({"H": 8192, "W": 8192, "steps": 16}, "8K^2s16", "large"),
        SizePoint({"H": 8192, "W": 8192, "steps": 64}, "8K^2s64", "huge"),
    ],
    KernelClass.REDUCE.value: [
        SizePoint({"N": 1 << 12}, "4K", "tiny"),
        SizePoint({"N": 1 << 18}, "256K", "small"),
        SizePoint({"N": 1 << 22}, "4M", "medium"),
        SizePoint({"N": 1 << 25}, "32M", "large"),
        SizePoint({"N": 1 << 27}, "128M", "large"),
        SizePoint({"N": 1 << 29}, "512M", "huge"),
    ],
    KernelClass.BATCHED_INFER.value: [
        SizePoint({"B": 16, "layers": 2, "hidden": 128}, "16b2L128", "tiny"),
        SizePoint({"B": 128, "layers": 4, "hidden": 256}, "128b4L256", "small"),
        SizePoint({"B": 512, "layers": 4, "hidden": 512}, "512b4L512", "medium"),
        SizePoint({"B": 2048, "layers": 8, "hidden": 512}, "2Kb8L512", "medium"),
        SizePoint({"B": 8192, "layers": 8, "hidden": 1024}, "8Kb8L1K", "large"),
        SizePoint({"B": 32768, "layers": 12, "hidden": 1024}, "32Kb12L1K", "huge"),
    ],
}

#: Regimes the evaluation reports over.
_EVAL_REGIMES = {"tiny", "medium", "huge"}
#: Regimes training sees.  Overlaps ``_EVAL_REGIMES`` on ``tiny`` and
#: ``medium`` deliberately: an agent that never sees a small task cannot learn
#: to decline to parallelise, and that behaviour is gap G4.
_TRAIN_REGIMES = {"tiny", "small", "large", "medium"}
#: What survives the overlap -- the only sizes no training run has seen, and so
#: the only ones this suite alone can support a generalisation claim over.
_HELD_OUT_REGIMES = _EVAL_REGIMES - _TRAIN_REGIMES


def _build(kind: str, point: SizePoint, **kw) -> TaskSpec:
    workload = get_workload(kind)
    spec = workload.spec(**point.dims, **kw)
    payload = spec.to_dict()
    payload["name"] = f"{kind}/{point.label}"
    return TaskSpec.from_dict(payload)


def size_sweep(kind: str, **kw) -> list[TaskSpec]:
    """Every declared size for one class, smallest first."""
    return [_build(kind, p, **kw) for p in WORKLOAD_SUITE[kind]]


def training_tasks(
    classes: Sequence[str] | None = None,
    *,
    dtype: str = "fp32",
    include_k_split: bool = True,
) -> list[TaskSpec]:
    """The curriculum-ordered training set (Sec. 3.4.1).

    Ordered large-first: "a curriculum begins with large tasks on idle devices,
    where the reward signal is cleanest, and progressively introduces small
    tasks".  The environment applies the background-load half of the curriculum.
    """
    classes = list(classes or WORKLOAD_SUITE.keys())
    order = {"huge": 0, "large": 1, "medium": 2, "small": 3, "tiny": 4}
    out: list[TaskSpec] = []
    for kind in classes:
        for point in WORKLOAD_SUITE[kind]:
            if point.regime not in _TRAIN_REGIMES:
                continue
            out.append(_build(kind, point, dtype=dtype))
    if include_k_split and KernelClass.MATMUL.value in classes:
        # A K-split matmul is the only reduction-merge case with a large merge
        # volume.  Training without it leaves the agent no experience of the
        # regime where the merge, not the compute, is the critical path.
        for point in WORKLOAD_SUITE[KernelClass.MATMUL.value]:
            if point.regime in ("medium", "large"):
                out.append(
                    _build(KernelClass.MATMUL.value, point, dtype=dtype, split_k=True)
                )
    out.sort(key=lambda s: order.get(_regime_of(s), 9))
    return out


def evaluation_tasks(
    classes: Sequence[str] | None = None, *, dtype: str = "fp32",
    held_out_only: bool = False,
) -> list[TaskSpec]:
    """The evaluation set.

    By default every ``tiny``, ``medium`` and ``huge`` size: 19 tasks over the
    five classes. Fourteen of those are also in the training set -- see the
    module docstring for why that overlap is deliberate -- so a result over the
    full suite is an *in-distribution* result and has to be described as one.

    ``held_out_only=True`` restricts to sizes no training run sees, which is
    the ``huge`` regime: five tasks, one per class. Fewer samples and therefore
    wider intervals, but the only sizes about which this suite alone supports a
    generalisation claim.
    """
    classes = list(classes or WORKLOAD_SUITE.keys())
    regimes = _HELD_OUT_REGIMES if held_out_only else _EVAL_REGIMES
    out: list[TaskSpec] = []
    for kind in classes:
        for point in WORKLOAD_SUITE[kind]:
            if point.regime in regimes:
                out.append(_build(kind, point, dtype=dtype))
    return out


def _regime_of(spec: TaskSpec) -> str:
    label = spec.name.split("/")[-1]
    for point in WORKLOAD_SUITE.get(spec.kind.value, []):
        if point.label == label:
            return point.regime
    return "medium"


def transfer_split(
    held_out: str, *, dtype: str = "fp32"
) -> tuple[list[TaskSpec], list[TaskSpec]]:
    """Leave-one-class-out split for the transfer experiment (Sec. 3.9.3).

    Returns ``(train_on_four_classes, test_on_the_fifth)``.
    """
    if held_out not in WORKLOAD_SUITE:
        raise KeyError(f"unknown class {held_out!r}; have {sorted(WORKLOAD_SUITE)}")
    train_classes = [k for k in WORKLOAD_SUITE if k != held_out]
    return (
        training_tasks(train_classes, dtype=dtype),
        size_sweep(held_out, dtype=dtype),
    )
