"""gpuhive.baselines -- the seven comparison policies of Sec. 3.9.3.

    "Every policy drives the same execution layer through the same decision
    parameter contract, on the same machine and workloads. This is a
    methodological benefit of the layered architecture: no comparison is
    confounded by differences in implementation quality of the execution path."

That is the reason these are here rather than being third-party artefacts.  Each
is implemented as a :class:`~gpuhive.agent.policy.Policy`, which means it emits a
decision-parameter object and nothing else -- the same object the learned policy
emits, validated by the same gate, executed by the same layer, measured by the
same harness.

The seven, in the order Sec. 3.9.3 lists them:

1. :class:`BestSingleGPUPolicy` -- reference performance, and the speedup
   denominator.
2. :class:`EqualPolicy` -- the practical default, and the strawman Figure 2 is
   about.
3. :class:`ProportionalPolicy` -- capability-proportional splitting.
4. :class:`VendorLibraryPolicy` -- a faithful model of a vendor multi-GPU
   library's fixed internal policy.
5. :class:`RegressionPolicy` -- offline profile-driven partitioning, in the
   tradition of Qilin.
6. :class:`DynamicPolicy` -- chunked self-scheduling with work stealing.
7. :class:`ExhaustivePolicy` -- the measured optimum on small instances.

Plus :class:`HeuristicPolicy`, the deterministic fallback the runtime uses when
the learned policy is missing or fails, and :class:`RandomPolicy`, which
establishes the noise floor: any policy that does not beat random has not
learned anything.
"""

from gpuhive.baselines.simple import (
    BestSingleGPUPolicy,
    EqualPolicy,
    ProportionalPolicy,
    RandomPolicy,
    HeuristicPolicy,
)
from gpuhive.baselines.vendor import VendorLibraryPolicy
from gpuhive.baselines.regression import RegressionPolicy, ProfileTable
from gpuhive.baselines.dynamic import DynamicPolicy
from gpuhive.baselines.exhaustive import ExhaustivePolicy, AnalyticalPolicy
from gpuhive.baselines.registry import (
    BASELINES,
    build_baseline,
    build_all,
    baseline_names,
)

__all__ = [
    "BestSingleGPUPolicy",
    "EqualPolicy",
    "ProportionalPolicy",
    "VendorLibraryPolicy",
    "RegressionPolicy",
    "ProfileTable",
    "DynamicPolicy",
    "ExhaustivePolicy",
    "AnalyticalPolicy",
    "HeuristicPolicy",
    "RandomPolicy",
    "BASELINES",
    "build_baseline",
    "build_all",
    "baseline_names",
]
