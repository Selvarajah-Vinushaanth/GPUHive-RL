#!/usr/bin/env python3
"""
GPUHive Example 5: Interactive Visual Operations Dashboard & Shell Console
Launches the web operations dashboard providing real-time cluster telemetry,
Plane 1 RL scheduling inspection, Gate 2 security tracking, interactive LLM
CUDA code generation, and an interactive shell terminal.
"""

import sys
import argparse
from pathlib import Path

# Automatically inject repo src paths for seamless execution anywhere
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "gpuhive-runtime" / "src"))
sys.path.insert(0, str(_ROOT / "gpuhive-rl" / "src"))

from gpuhive_runtime.dashboard import run_dashboard_server
from gpuhive_runtime.webui import run_dashboard_server


def main():
    parser = argparse.ArgumentParser(description="GPUHive Visual Operations Dashboard & Workstation")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Port to serve dashboard (default: 8080)")
    args = parser.parse_args()

    run_dashboard_server(host=args.host, port=args.port)

if __name__ == "__main__":
    main()

