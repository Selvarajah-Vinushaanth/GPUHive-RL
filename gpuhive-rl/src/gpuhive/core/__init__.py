"""gpuhive.core -- shared vocabulary of the RL-Split framework.

This package defines the *only* things every other plane is allowed to know
about each other:

  * :mod:`gpuhive.core.task`     -- what the application declares (TaskSpec) and
                                    what the extractor derives (TaskDescriptor).
  * :mod:`gpuhive.core.device`   -- live device / interconnect telemetry schema.
  * :mod:`gpuhive.core.contract` -- the declarative decision-parameter contract
                                    emitted by the decision plane (Fig. 7 of the
                                    proposal).
  * :mod:`gpuhive.core.state`    -- the assembled MDP state (Sec. 3.5.2).
  * :mod:`gpuhive.core.metrics`  -- the measured outcome of one execution.

Nothing in this package imports CUDA, torch, or an LLM client.  It is pure data
plus validation, so it can be imported by the agent, the code-generation plane,
the execution plane and the evaluation harness alike.
"""

from gpuhive.core.version import __version__, CONTRACT_VERSION
from gpuhive.core.enums import (
    DType,
    Merge,
    KernelClass,
    ExecutionMode,
    CommPath,
    DeviceClass,
    CHUNK_CHOICES,
    BLOCK_CHOICES,
    MAX_DEVICES,
)
from gpuhive.core.task import TaskSpec, TaskDescriptor
from gpuhive.core.device import DeviceState, InterconnectMatrix, SystemSnapshot
from gpuhive.core.contract import DecisionParams, FeasibilityMask
from gpuhive.core.state import SystemState, encode_observation, OBS_DIM
from gpuhive.core.metrics import ExecutionMetrics, RewardTerms
from gpuhive.core.hashing import (
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_text,
    sha256_obj,
    config_hash,
    cache_key,
)
from gpuhive.core.errors import (
    GPUHiveError,
    ContractViolation,
    InfeasibleConfiguration,
    IntegrityError,
    CodeGenerationError,
    ExecutionError,
    SecurityViolation,
)
from gpuhive.core.logging import get_logger, configure_logging

__all__ = [
    "__version__",
    "CONTRACT_VERSION",
    "DType",
    "Merge",
    "KernelClass",
    "ExecutionMode",
    "CommPath",
    "DeviceClass",
    "CHUNK_CHOICES",
    "BLOCK_CHOICES",
    "MAX_DEVICES",
    "TaskSpec",
    "TaskDescriptor",
    "DeviceState",
    "InterconnectMatrix",
    "SystemSnapshot",
    "DecisionParams",
    "FeasibilityMask",
    "SystemState",
    "encode_observation",
    "OBS_DIM",
    "ExecutionMetrics",
    "RewardTerms",
    "canonical_json",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
    "sha256_obj",
    "config_hash",
    "cache_key",
    "GPUHiveError",
    "ContractViolation",
    "InfeasibleConfiguration",
    "IntegrityError",
    "CodeGenerationError",
    "ExecutionError",
    "SecurityViolation",
    "get_logger",
    "configure_logging",
]
