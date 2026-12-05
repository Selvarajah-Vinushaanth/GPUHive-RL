"""
GPUHive Unified Configuration & Environment Management.

Provides centralized, zero-dependency configuration management:
1. Automatically loads environment variables from `.env` files (repo root or CWD).
2. Strongly-typed `GPUHiveSettings` exposing all cluster, network, hardware,
   security, LLM synthesis, and policy parameters.
3. Every configuration option can be overridden simply via environment variables
   or `.env` definitions.
"""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, Any


def load_dotenv(dotenv_path: Optional[str | Path] = None, override: bool = False) -> bool:
    """
    Zero-dependency loader for .env files.
    Searches current working directory, repository root, and user home directory.
    """
    candidates = []
    if dotenv_path:
        candidates.append(Path(dotenv_path).expanduser().resolve())
    else:
        candidates.append(Path.cwd() / ".env")
        # Search parent directories up to 5 levels for .env (e.g. repo root)
        curr = Path.cwd().resolve()
        for _ in range(5):
            p = curr / ".env"
            if p not in candidates:
                candidates.append(p)
            if (curr / ".git").exists():
                break
            if curr.parent == curr:
                break
            curr = curr.parent

        # File-based repo root search relative to this module
        file_repo = Path(__file__).resolve().parent.parent.parent.parent / ".env"
        if file_repo not in candidates:
            candidates.append(file_repo)

        # Home directory fallback
        candidates.append(Path.home() / ".gpuhive" / ".env")

    found_path = None
    for p in candidates:
        if p.is_file():
            found_path = p
            break

    if not found_path:
        return False

    try:
        with open(found_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()

                # Remove enclosing quotes if present
                if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                    val = val[1:-1]

                # Replace escaped newlines
                val = val.replace("\\n", "\n")

                if override or key not in os.environ:
                    os.environ[key] = val
        return True
    except Exception:
        return False


# Auto-load .env on import
load_dotenv()


@dataclass
class GPUHiveSettings:
    """
    Centralized settings for the entire GPUHive ecosystem.
    Values dynamically reflect environment variables and can be reloaded on demand.
    """
    # Cluster & Networking
    cluster_config: str = field(default_factory=lambda: os.getenv("GPUHIVE_CLUSTER_CONFIG", "cluster.yaml"))
    nodes: str = field(default_factory=lambda: os.getenv("GPUHIVE_NODES", ""))
    node_id: int = field(default_factory=lambda: int(os.getenv("GPUHIVE_NODE_ID", "0")))
    worker_port: int = field(default_factory=lambda: int(os.getenv("GPUHIVE_WORKER_PORT", os.getenv("GPUHIVE_PORT", "8765"))))
    coordinator_port: int = field(default_factory=lambda: int(os.getenv("GPUHIVE_COORDINATOR_PORT", os.getenv("GPUHIVE_DASHBOARD_PORT", "8080"))))
    host: str = field(default_factory=lambda: os.getenv("GPUHIVE_HOST", "0.0.0.0"))
    transport: str = field(default_factory=lambda: os.getenv("GPUHIVE_TRANSPORT", "quic").strip().lower())

    # Execution & Hardware
    backend: str = field(default_factory=lambda: os.getenv("GPUHIVE_BACKEND", "auto").lower())
    force_simulation: bool = field(default_factory=lambda: os.getenv("GPUHIVE_FORCE_SIMULATION", "false").lower() in ("1", "true", "yes"))
    nvcc_path: str = field(default_factory=lambda: os.getenv("GPUHIVE_NVCC", "nvcc"))
    exec_lib_path: Optional[str] = field(default_factory=lambda: os.getenv("GPUHIVE_EXEC_LIB"))
    cache_dir: Path = field(default_factory=lambda: Path(os.getenv("GPUHIVE_CACHE_DIR", str(Path.home() / ".cache" / "gpuhive"))))

    # Reinforcement Learning Plane
    policy_path: Optional[str] = field(default_factory=lambda: os.getenv("GPUHIVE_POLICY", os.getenv("GPUHIVE_POLICY_ARTEFACT")))

    # Security Gates
    security_mode: str = field(default_factory=lambda: os.getenv("GPUHIVE_SECURITY_MODE", "strict").lower())
    gate1_enabled: bool = field(default_factory=lambda: os.getenv("GPUHIVE_GATE1_ENABLED", "true").lower() in ("1", "true", "yes"))
    gate2_enabled: bool = field(default_factory=lambda: os.getenv("GPUHIVE_GATE2_ENABLED", "true").lower() in ("1", "true", "yes"))

    # LLM Code Synthesis
    llm_provider: str = field(default_factory=lambda: os.getenv("GPUHIVE_LLM_PROVIDER", "template").lower())
    gemini_api_key: Optional[str] = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))
    openai_api_key: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    anthropic_api_key: Optional[str] = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    ollama_url: str = field(default_factory=lambda: os.getenv("GPUHIVE_OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("GPUHIVE_OLLAMA_MODEL", "qwen2.5-coder:7b"))

    # Logging & Debug
    log_level: str = field(default_factory=lambda: os.getenv("GPUHIVE_LOG_LEVEL", "INFO").upper())
    debug: bool = field(default_factory=lambda: os.getenv("GPUHIVE_DEBUG", "false").lower() in ("1", "true", "yes"))

    def reload(self) -> GPUHiveSettings:
        """Reload all configuration settings from the current environment."""
        load_dotenv(override=False)
        self.cluster_config = os.getenv("GPUHIVE_CLUSTER_CONFIG", "cluster.yaml")
        self.nodes = os.getenv("GPUHIVE_NODES", "")
        self.node_id = int(os.getenv("GPUHIVE_NODE_ID", "0"))
        self.worker_port = int(os.getenv("GPUHIVE_WORKER_PORT", os.getenv("GPUHIVE_PORT", "8765")))
        self.coordinator_port = int(os.getenv("GPUHIVE_COORDINATOR_PORT", os.getenv("GPUHIVE_DASHBOARD_PORT", "8080")))
        self.host = os.getenv("GPUHIVE_HOST", "0.0.0.0")
        self.transport = os.getenv("GPUHIVE_TRANSPORT", "quic").strip().lower()

        self.backend = os.getenv("GPUHIVE_BACKEND", "auto").lower()
        self.force_simulation = os.getenv("GPUHIVE_FORCE_SIMULATION", "false").lower() in ("1", "true", "yes")
        self.nvcc_path = os.getenv("GPUHIVE_NVCC", "nvcc")
        self.exec_lib_path = os.getenv("GPUHIVE_EXEC_LIB")
        self.cache_dir = Path(os.getenv("GPUHIVE_CACHE_DIR", str(Path.home() / ".cache" / "gpuhive")))

        self.policy_path = os.getenv("GPUHIVE_POLICY", os.getenv("GPUHIVE_POLICY_ARTEFACT"))

        self.security_mode = os.getenv("GPUHIVE_SECURITY_MODE", "strict").lower()
        self.gate1_enabled = os.getenv("GPUHIVE_GATE1_ENABLED", "true").lower() in ("1", "true", "yes")
        self.gate2_enabled = os.getenv("GPUHIVE_GATE2_ENABLED", "true").lower() in ("1", "true", "yes")

        self.llm_provider = os.getenv("GPUHIVE_LLM_PROVIDER", "template").lower()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        self.ollama_url = os.getenv("GPUHIVE_OLLAMA_URL", "http://localhost:11434")
        self.ollama_model = os.getenv("GPUHIVE_OLLAMA_MODEL", "qwen2.5-coder:7b")

        self.log_level = os.getenv("GPUHIVE_LOG_LEVEL", "INFO").upper()
        self.debug = os.getenv("GPUHIVE_DEBUG", "false").lower() in ("1", "true", "yes")
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Export settings as a dictionary (masking secret keys)."""
        d = {
            "cluster_config": self.cluster_config,
            "nodes": self.nodes,
            "node_id": self.node_id,
            "worker_port": self.worker_port,
            "coordinator_port": self.coordinator_port,
            "host": self.host,
            "transport": self.transport,
            "backend": self.backend,
            "force_simulation": self.force_simulation,
            "nvcc_path": self.nvcc_path,
            "exec_lib_path": self.exec_lib_path,
            "cache_dir": str(self.cache_dir),
            "policy_path": self.policy_path,
            "security_mode": self.security_mode,
            "gate1_enabled": self.gate1_enabled,
            "gate2_enabled": self.gate2_enabled,
            "llm_provider": self.llm_provider,
            "has_gemini_key": bool(self.gemini_api_key),
            "has_openai_key": bool(self.openai_api_key),
            "has_anthropic_key": bool(self.anthropic_api_key),
            "ollama_url": self.ollama_url,
            "ollama_model": self.ollama_model,
            "log_level": self.log_level,
            "debug": self.debug,
        }
        return d

    def summary(self) -> str:
        """Returns a formatted configuration summary string."""
        lines = [
            "==================================================",
            "             GPUHive Configuration               ",
            "==================================================",
            f" Cluster Config File : {self.cluster_config}",
            f" Node ID Override    : {self.node_id}",
            f" Worker Port         : {self.worker_port}",
            f" Coordinator Port    : {self.coordinator_port}",
            f" Host Bind           : {self.host}",
            f" Cluster Transport   : {self.transport.upper()}",
            f" Execution Backend   : {self.backend}",
            f" Force Simulation    : {self.force_simulation}",
            f" Security Mode       : {self.security_mode}",
            f" Gate 1 (Masking)    : {'Enabled' if self.gate1_enabled else 'Disabled'}",
            f" Gate 2 (AST Shield) : {'Enabled' if self.gate2_enabled else 'Disabled'}",
            f" LLM Provider        : {self.llm_provider}",
            f" Log Level           : {self.log_level}",
            f" Cache Directory     : {self.cache_dir}",
            "==================================================",
        ]
        return "\n".join(lines)


# Singleton instance
settings = GPUHiveSettings()


def get_config() -> GPUHiveSettings:
    """Returns the global GPUHiveSettings singleton."""
    return settings


def get_active_transport() -> str:
    """
    Resolve active network RPC transport ('quic' or 'tcp').
    Defaults to 'quic' (RFC 9000 over UDP + TLS 1.3); honors live GPUHIVE_TRANSPORT overrides.
    """
    mode = os.getenv("GPUHIVE_TRANSPORT", settings.transport).strip().lower()
    if mode in ("tcp", "http", "http1"):
        return "tcp"
    from gpuhive_runtime.cluster.quic_transport import is_quic_available
    if not is_quic_available():
        raise RuntimeError(
            "QUIC transport is configured (GPUHIVE_TRANSPORT=quic) but 'aioquic' is not installed. "
            "Install it via `pip install aioquic` or set GPUHIVE_TRANSPORT=tcp."
        )
    return "quic"

