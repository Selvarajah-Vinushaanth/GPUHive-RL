"""
GPUHive Runtime Abstraction Layer.
"""

from gpuhive_runtime.api.submit import submit, submit_custom, submit_llm, explain, simulate_whatif
from gpuhive_runtime.orchestrator import GPUHiveOrchestrator
from gpuhive_runtime.security.codegate import CodeGateValidator, CodeGateSecurityError
from gpuhive_runtime.cache.binary_cache import BinaryCache
from gpuhive_runtime.bridge.executor import NativeExecutor
from gpuhive_runtime.bridge.tensor_adapter import TensorAdapter, is_torch_tensor

import sys
from gpuhive_runtime.config import settings, get_config, load_dotenv
from gpuhive_runtime.webui import dashboard as _webui_dashboard

# Register module alias so any legacy imports resolve to canonical webui.dashboard without file duplication
sys.modules["gpuhive_runtime.dashboard"] = _webui_dashboard

__version__ = "0.1.0"
__all__ = [
    "submit",
    "submit_custom",
    "submit_llm",
    "explain",
    "simulate_whatif",
    "GPUHiveOrchestrator",
    "CodeGateValidator",
    "CodeGateSecurityError",
    "BinaryCache",
    "NativeExecutor",
    "TensorAdapter",
    "is_torch_tensor",
    "settings",
    "get_config",
    "load_dotenv",
]

