"""gpuhive.env -- the Gymnasium environment (milestone M4).

    "Training environment exposed through Gymnasium; PPO and TD3 from
    Stable-Baselines3 or RLlib" (Sec. 3.9.1).

One environment **step is one submitted task** (Sec. 3.5.1).  The episode
structure follows from that: the reward is observed as soon as the task
completes, and one decision affects the next only through the device state it
leaves behind, which places the problem "between a contextual bandit and a full
MDP" (Sec. 2.6).  The environment therefore supports both readings -- a short
episode with ``gamma`` in [0.5, 0.9], and the degenerate ``gamma = 0`` bandit
formulation kept as a comparison point.

Two backends behind the same environment:

* the calibrated cost model, for the millions of pretraining steps;
* real execution, for hardware fine-tuning.

Swapping between them changes one constructor argument, which is what makes the
three-stage training schedule of Sec. 3.4.1 a configuration rather than a
rewrite.
"""

from gpuhive.env.curriculum import Curriculum, CurriculumStage, DEFAULT_CURRICULUM
from gpuhive.env.reward import RewardFunction, RewardConfig
from gpuhive.env.scheduling_env import SchedulingEnv, EnvConfig, StepInfo
from gpuhive.env.vector import SyncVectorEnv

__all__ = [
    "SchedulingEnv",
    "EnvConfig",
    "StepInfo",
    "RewardFunction",
    "RewardConfig",
    "Curriculum",
    "CurriculumStage",
    "DEFAULT_CURRICULUM",
    "SyncVectorEnv",
]
