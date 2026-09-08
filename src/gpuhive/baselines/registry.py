"""Constructing the baseline set for an evaluation run.

One place that knows how to build every comparison policy, so a results table
cannot silently omit one or build it with different settings than the last run.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from gpuhive.agent.policy import Policy
from gpuhive.baselines.dynamic import DynamicPolicy
from gpuhive.baselines.exhaustive import AnalyticalPolicy, ExhaustivePolicy
from gpuhive.baselines.regression import ProfileTable, RegressionPolicy
from gpuhive.baselines.simple import (
    BestSingleGPUPolicy,
    EqualPolicy,
    HeuristicPolicy,
    ProportionalPolicy,
    RandomPolicy,
)
from gpuhive.baselines.vendor import VendorLibraryPolicy

#: Name -> factory.  The first seven are the baselines of Sec. 3.9.3 in order.
BASELINES: dict[str, Callable[..., Policy]] = {
    "single": BestSingleGPUPolicy,
    "equal": EqualPolicy,
    "proportional": lambda **kw: ProportionalPolicy(metric="spec", **kw),
    "proportional-measured": lambda **kw: ProportionalPolicy(metric="measured", **kw),
    "vendor": VendorLibraryPolicy,
    "regression": RegressionPolicy,
    "dynamic": DynamicPolicy,
    "exhaustive": ExhaustivePolicy,
    # Not in the seven, but load-bearing for interpretation.
    "analytical": AnalyticalPolicy,
    "heuristic": HeuristicPolicy,
    "random": RandomPolicy,
}

#: The set reported in the headline comparison table.
HEADLINE = (
    "single", "equal", "proportional", "vendor",
    "regression", "dynamic", "exhaustive",
)


def baseline_names(include_extras: bool = True) -> list[str]:
    return list(BASELINES) if include_extras else list(HEADLINE)


def build_baseline(name: str, **kwargs: Any) -> Policy:
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; have {sorted(BASELINES)}")
    return BASELINES[name](**kwargs)


def build_all(
    names: Sequence[str] | None = None,
    *,
    cost_model=None,
    profile: ProfileTable | None = None,
    exhaustive_share_steps: int = 20,
    dynamic_sweep: bool = False,
) -> dict[str, Policy]:
    """Instantiate the comparison set with consistent settings.

    ``dynamic_sweep`` builds one dynamic policy per chunk size so the harness can
    report that baseline at its best setting rather than at an arbitrary one --
    the proposal's criticism of dynamic scheduling is that the chunk size is
    untuned in practice, not that it is untunable, so comparing against a
    deliberately bad setting would be unfair.
    """
    names = list(names or HEADLINE)
    out: dict[str, Policy] = {}
    for name in names:
        if name == "exhaustive":
            out[name] = ExhaustivePolicy(
                cost_model=cost_model, share_steps=exhaustive_share_steps
            )
        elif name == "regression":
            out[name] = RegressionPolicy(profile=profile)
        elif name == "heuristic":
            out[name] = HeuristicPolicy(cost_model=cost_model)
        elif name == "dynamic" and dynamic_sweep:
            for policy in DynamicPolicy.sweep():
                out[f"dynamic-k{policy.chunk_size}"] = policy
        else:
            out[name] = build_baseline(name)
    return out
