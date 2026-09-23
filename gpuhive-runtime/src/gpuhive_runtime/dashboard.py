"""
GPUHive Visual Operations Studio - Backward Compatibility Shim.

This module re-exports all dashboard components from the canonical package:
`gpuhive_runtime.webui.dashboard`.
"""

from gpuhive_runtime.webui.dashboard import (
    main,
    run_dashboard_server,
    get_dashboard_html,
    get_local_gpu_devices,
    GPUHiveDashboardHandler,
    ThreadedHTTPServer,
)

__all__ = [
    "main",
    "run_dashboard_server",
    "get_dashboard_html",
    "get_local_gpu_devices",
    "GPUHiveDashboardHandler",
    "ThreadedHTTPServer",
]

if __name__ == "__main__":
    main()
