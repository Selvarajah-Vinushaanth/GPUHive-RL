"""Unified structured console logging for GPUHive Runtime."""

from __future__ import annotations

import logging
import os
import sys

_LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARN": logging.WARNING,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "QUIET": logging.WARNING,
}


def get_runtime_logger(plane: str = "runtime") -> logging.Logger:
    """Return a formatted logger matching gpuhive-rl's HH:MM:SS <plane> LEVEL output."""
    name = f"gpuhive.rt.{plane}"
    logger = logging.getLogger(name)
    lvl_name = os.environ.get("GPUHIVE_LOG_LEVEL", "INFO").upper()
    logger.setLevel(_LEVEL_MAP.get(lvl_name, logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        fmt = f"%(asctime)s {plane:<8s} %(levelname)-7s %(message)s"
        handler.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.propagate = False
    return logger
