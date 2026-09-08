"""Uniform logging so that every plane's output is attributable to a plane."""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False

_LEVELS = {
    "critical": logging.CRITICAL,
    "error": logging.ERROR,
    "warning": logging.WARNING,
    "info": logging.INFO,
    "debug": logging.DEBUG,
}


class _PlaneFormatter(logging.Formatter):
    """Prefix every record with the plane it came from."""

    _PLANES = {
        "gpuhive.agent": "decision",
        "gpuhive.env": "decision",
        "gpuhive.baselines": "decision",
        "gpuhive.codegen": "codegen ",
        "gpuhive.security": "security",
        "gpuhive.exec": "execute ",
        "gpuhive.telemetry": "telemtry",
        "gpuhive.costmodel": "costmdl ",
        "gpuhive.runtime": "runtime ",
        "gpuhive.eval": "eval    ",
    }

    def format(self, record: logging.LogRecord) -> str:
        plane = "gpuhive "
        for prefix, name in self._PLANES.items():
            if record.name.startswith(prefix):
                plane = name
                break
        record.plane = plane
        return super().format(record)


def configure_logging(level: str | int | None = None, stream=None) -> None:
    """Install the framework's handler on the ``gpuhive`` logger.

    Idempotent.  The level defaults to ``$GPUHIVE_LOG_LEVEL`` and then to INFO.
    """
    global _CONFIGURED
    if level is None:
        level = os.environ.get("GPUHIVE_LOG_LEVEL", "info")
    if isinstance(level, str):
        level = _LEVELS.get(level.lower(), logging.INFO)

    root = logging.getLogger("gpuhive")
    root.setLevel(level)
    if not _CONFIGURED:
        handler = logging.StreamHandler(stream or sys.stderr)
        handler.setFormatter(
            _PlaneFormatter("%(asctime)s %(plane)s %(levelname)-7s %(message)s", "%H:%M:%S")
        )
        root.addHandler(handler)
        root.propagate = False
        _CONFIGURED = True
    else:
        for handler in root.handlers:
            handler.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger, configuring the framework handler once."""
    configure_logging()
    return logging.getLogger(name if name.startswith("gpuhive") else f"gpuhive.{name}")
