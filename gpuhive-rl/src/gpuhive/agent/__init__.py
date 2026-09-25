"""gpuhive.agent -- the decision plane (Sec. 3.5, milestone M5/M7).

The RL agent "never issues a CUDA call and never writes source code. It consumes
an observation of the task and the machine and emits a declarative decision
parameter object" (Sec. 3.1).  Everything in this package respects that: nothing
here imports CUDA, and the only thing it produces is a
:class:`~gpuhive.core.contract.DecisionParams`.

Contents:

* :mod:`~gpuhive.agent.autodiff` -- a minimal reverse-mode autodiff, so the
  decision plane installs with NumPy alone.
* :mod:`~gpuhive.agent.distributions` -- the Dirichlet allocation head and the
  masked participation / chunk / block / mode / comm heads of Sec. 3.5.3.
* :mod:`~gpuhive.agent.nets` -- the actor-critic sized to the sub-millisecond
  inference budget of Sec. 3.4.2.
* :mod:`~gpuhive.agent.ppo` -- PPO, the algorithm Sec. 3.5.5 selects.
* :mod:`~gpuhive.agent.alternatives` -- TD3 and the gamma=0 contextual bandit,
  the comparison points Sec. 3.9.3 requires.
* :mod:`~gpuhive.agent.warmstart` -- behaviour cloning on capability-proportional
  splitting, stage one of the three-stage schedule.
* :mod:`~gpuhive.agent.train` -- the three-stage pipeline itself.
* :mod:`~gpuhive.agent.policy` -- the ``(state, mask) -> DecisionParams``
  interface every policy, learned or not, implements.
* :mod:`~gpuhive.agent.artefact` -- sealed, version-checked policy files.
"""

from gpuhive.agent.autodiff import Tensor, check_gradients
from gpuhive.agent.distributions import (
    Dirichlet,
    JointAction,
    MaskedBernoulli,
    MaskedCategorical,
)
from gpuhive.agent.nets import ActorCritic, PolicyConfig
from gpuhive.agent.optim import Adam
from gpuhive.agent.buffer import RolloutBuffer
from gpuhive.agent.ppo import PPOAgent, PPOConfig, TrainingStats
from gpuhive.agent.policy import Policy, RLPolicy, decode
from gpuhive.agent.artefact import (
    bundled_policy,
    describe_policy,
    load_policy,
    save_policy,
)
from gpuhive.agent.warmstart import BehaviourCloner, clone_policy
from gpuhive.agent.alternatives import BanditAgent, TD3Agent
from gpuhive.agent.train import TrainingPipeline, PipelineConfig, train
from gpuhive.agent.xai import (
    DecisionExplainer,
    DecisionExplanation,
    FactorAttribution,
)

__all__ = [
    "Tensor",
    "check_gradients",
    "Dirichlet",
    "JointAction",
    "MaskedBernoulli",
    "MaskedCategorical",
    "ActorCritic",
    "PolicyConfig",
    "Adam",
    "RolloutBuffer",
    "PPOAgent",
    "PPOConfig",
    "TrainingStats",
    "Policy",
    "RLPolicy",
    "decode",
    "save_policy",
    "bundled_policy",
    "load_policy",
    "describe_policy",
    "BehaviourCloner",
    "clone_policy",
    "BanditAgent",
    "TD3Agent",
    "TrainingPipeline",
    "PipelineConfig",
    "train",
    "DecisionExplainer",
    "DecisionExplanation",
    "FactorAttribution",
]

