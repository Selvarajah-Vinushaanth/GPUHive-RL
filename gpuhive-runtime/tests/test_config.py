"""
Unit tests for GPUHive Unified Configuration & Environment Management.
"""

import os
import tempfile
from pathlib import Path
import pytest

from gpuhive_runtime.config import GPUHiveSettings, load_dotenv, get_config
import gpuhive_runtime.dashboard as legacy_dashboard
import gpuhive_runtime.webui.dashboard as canonical_dashboard
import gpuhive_runtime.webui as webui_pkg


def test_default_settings():
    """Verify settings defaults are populated correctly."""
    cfg = GPUHiveSettings()
    assert cfg.cluster_config == "cluster.yaml"
    assert cfg.worker_port == 8765
    assert cfg.coordinator_port == 8080
    assert cfg.host == "0.0.0.0"
    assert cfg.security_mode == "strict"
    assert cfg.gate1_enabled is True
    assert cfg.gate2_enabled is True
    assert cfg.log_level == "INFO"
    assert isinstance(cfg.to_dict(), dict)
    assert "GPUHive Configuration" in cfg.summary()


def test_environment_variable_overrides(monkeypatch):
    """Verify any setting can be cleanly overridden via environment variables."""
    monkeypatch.setenv("GPUHIVE_WORKER_PORT", "9999")
    monkeypatch.setenv("GPUHIVE_COORDINATOR_PORT", "8888")
    monkeypatch.setenv("GPUHIVE_HOST", "127.0.0.1")
    monkeypatch.setenv("GPUHIVE_SECURITY_MODE", "audit")
    monkeypatch.setenv("GPUHIVE_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("GPUHIVE_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("GPUHIVE_FORCE_SIMULATION", "true")

    cfg = GPUHiveSettings().reload()
    assert cfg.worker_port == 9999
    assert cfg.coordinator_port == 8888
    assert cfg.host == "127.0.0.1"
    assert cfg.security_mode == "audit"
    assert cfg.log_level == "DEBUG"
    assert cfg.llm_provider == "ollama"
    assert cfg.force_simulation is True


def test_load_dotenv_custom_path(monkeypatch):
    """Verify zero-dependency .env parser loads and strips correctly."""
    env_content = """
    # Sample comment
    TEST_GPUHIVE_CUSTOM_VAR=hello_world
    TEST_GPUHIVE_QUOTED_VAR="quoted_value"
    TEST_GPUHIVE_SINGLE_QUOTE='single_quoted'
    TEST_GPUHIVE_PORT_OVERRIDE=7777
    """
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(env_content)
        temp_env_path = f.name

    try:
        # Clear if present
        monkeypatch.delenv("TEST_GPUHIVE_CUSTOM_VAR", raising=False)
        monkeypatch.delenv("TEST_GPUHIVE_PORT_OVERRIDE", raising=False)

        success = load_dotenv(temp_env_path, override=True)
        assert success is True
        assert os.environ.get("TEST_GPUHIVE_CUSTOM_VAR") == "hello_world"
        assert os.environ.get("TEST_GPUHIVE_QUOTED_VAR") == "quoted_value"
        assert os.environ.get("TEST_GPUHIVE_SINGLE_QUOTE") == "single_quoted"
        assert os.environ.get("TEST_GPUHIVE_PORT_OVERRIDE") == "7777"
    finally:
        os.remove(temp_env_path)


def test_webui_package_parity_and_shim():
    """Verify backward compatibility between legacy dashboard.py and webui/dashboard.py."""
    assert legacy_dashboard.run_dashboard_server is canonical_dashboard.run_dashboard_server
    assert legacy_dashboard.GPUHiveDashboardHandler is canonical_dashboard.GPUHiveDashboardHandler
    assert legacy_dashboard.get_local_gpu_devices is canonical_dashboard.get_local_gpu_devices
    assert webui_pkg.run_dashboard_server is canonical_dashboard.run_dashboard_server

    # Check template existence and content
    html = canonical_dashboard.get_dashboard_html()
    assert "GPUHive Operations Studio" in html
    assert canonical_dashboard.STATIC_ROOT.exists()
    assert (canonical_dashboard.STATIC_ROOT / "css" / "dashboard.css").exists()
    assert (canonical_dashboard.STATIC_ROOT / "js" / "dashboard.js").exists()

