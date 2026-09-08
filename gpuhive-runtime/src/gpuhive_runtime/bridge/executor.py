"""
GPUHive C-FFI Bridge to libgpuhive_exec.so.

Provides high-performance zero-copy ctypes bindings to the native C++/CUDA execution engine.
"""

import ctypes
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np


class DevicePartitionC(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int),
        ("work_share", ctypes.c_double),
        ("row_offset", ctypes.c_int64),
        ("num_rows", ctypes.c_int64),
        ("stream_id", ctypes.c_int),
    ]


class TaskConfigC(ctypes.Structure):
    _fields_ = [
        ("kernel_class", ctypes.c_int),
        ("execution_mode", ctypes.c_int),
        ("comm_path", ctypes.c_int),
        ("chunk_size", ctypes.c_int),
        ("num_devices", ctypes.c_int),
        ("devices", DevicePartitionC * 8),
        ("config_hash", ctypes.c_char * 65),
    ]


class TelemetryMetricsC(ctypes.Structure):
    _fields_ = [
        ("total_wall_time_ms", ctypes.c_double),
        ("t_exec_ms", ctypes.c_double),
        ("t_comm_ms", ctypes.c_double),
        ("t_idle_ms", ctypes.c_double),
        ("peak_vram_mb", ctypes.c_double),
        ("checksum", ctypes.c_uint64),
        ("status_code", ctypes.c_int),
    ]


class NativeExecutor:
    """Zero-copy ctypes driver wrapping libgpuhive_exec.so."""

    def __init__(self, lib_path: Optional[Path] = None):
        if lib_path is None:
            # Search in common locations
            candidates = [
                Path(__file__).resolve().parent.parent.parent.parent / "lib" / "libgpuhive_exec.so",
                Path(__file__).resolve().parent.parent.parent / "lib" / "libgpuhive_exec.so",
                Path("/usr/local/lib/libgpuhive_exec.so"),
            ]
            found = None
            for c in candidates:
                if c.exists():
                    found = c
                    break
            if not found:
                raise FileNotFoundError(
                    f"libgpuhive_exec.so not found! Please compile using `make -C csrc` or `./scripts/build_runtime.sh`."
                )
            self.lib_path = found
        else:
            self.lib_path = Path(lib_path)

        self._lib = ctypes.CDLL(str(self.lib_path))
        self._setup_function_signatures()

    def _setup_function_signatures(self):
        # gpuhive_init_devices(int*)
        self._lib.gpuhive_init_devices.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self._lib.gpuhive_init_devices.restype = ctypes.c_int

        # gpuhive_get_backend_name()
        self._lib.gpuhive_get_backend_name.argtypes = []
        self._lib.gpuhive_get_backend_name.restype = ctypes.c_char_p

        # gpuhive_cleanup()
        self._lib.gpuhive_cleanup.argtypes = []
        self._lib.gpuhive_cleanup.restype = ctypes.c_int

        # gpuhive_execute_matmul
        self._lib.gpuhive_execute_matmul.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(TaskConfigC),
            ctypes.POINTER(TelemetryMetricsC)
        ]
        self._lib.gpuhive_execute_matmul.restype = ctypes.c_int

        # gpuhive_execute_conv2d
        self._lib.gpuhive_execute_conv2d.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(TaskConfigC),
            ctypes.POINTER(TelemetryMetricsC)
        ]
        self._lib.gpuhive_execute_conv2d.restype = ctypes.c_int

        # gpuhive_execute_stencil
        self._lib.gpuhive_execute_stencil.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(TaskConfigC),
            ctypes.POINTER(TelemetryMetricsC)
        ]
        self._lib.gpuhive_execute_stencil.restype = ctypes.c_int

        # gpuhive_execute_reduce
        self._lib.gpuhive_execute_reduce.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64, ctypes.c_int,
            ctypes.POINTER(TaskConfigC),
            ctypes.POINTER(TelemetryMetricsC)
        ]
        self._lib.gpuhive_execute_reduce.restype = ctypes.c_int

        # gpuhive_execute_batched_infer
        self._lib.gpuhive_execute_batched_infer.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(TaskConfigC),
            ctypes.POINTER(TelemetryMetricsC)
        ]
        self._lib.gpuhive_execute_batched_infer.restype = ctypes.c_int

    def init_devices(self) -> Tuple[int, str]:
        count = ctypes.c_int(0)
        self._lib.gpuhive_init_devices(ctypes.byref(count))
        backend_name = self._lib.gpuhive_get_backend_name().decode("utf-8")
        return count.value, backend_name

    def build_config(self, decision: Dict[str, Any], total_rows: int) -> TaskConfigC:
        cfg = TaskConfigC()
        cfg.kernel_class = 0
        cfg.execution_mode = 1 if len(decision.get("selected_gpus", [0])) > 1 else 0
        cfg.comm_path = 1
        cfg.chunk_size = int(decision.get("chunk_size", 1))

        work_dist = decision.get("work_distribution", {})
        dev_list = decision.get("selected_gpus", [0])
        cfg.num_devices = len(dev_list)

        cur_offset = 0
        for i, gpu_id in enumerate(dev_list):
            share = work_dist.get(f"GPU{gpu_id}", 1.0 / len(dev_list))
            rows = int(round(total_rows * share))
            if i == len(dev_list) - 1:
                rows = total_rows - cur_offset

            cfg.devices[i].device_id = int(gpu_id)
            cfg.devices[i].work_share = float(share)
            cfg.devices[i].row_offset = cur_offset
            cfg.devices[i].num_rows = rows
            cfg.devices[i].stream_id = i
            cur_offset += rows

        chash = decision.get("config_hash", "000000").encode("utf-8")[:64]
        cfg.config_hash = chash
        return cfg

    def run_matmul(
        self,
        A: np.ndarray,
        B: np.ndarray,
        decision: Dict[str, Any]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        M, K = A.shape
        _, N = B.shape
        C = np.zeros((M, N), dtype=np.float32)

        cfg = self.build_config(decision, total_rows=M)
        metrics = TelemetryMetricsC()

        ptr_A = A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ptr_B = B.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ptr_C = C.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self._lib.gpuhive_execute_matmul(
            ptr_A, ptr_B, ptr_C, M, N, K,
            ctypes.byref(cfg), ctypes.byref(metrics)
        )
        if rc != 0:
            raise RuntimeError(f"gpuhive_execute_matmul failed with return code {rc}")

        return C, {
            "wall_time_ms": metrics.total_wall_time_ms,
            "t_exec_ms": metrics.t_exec_ms,
            "t_comm_ms": metrics.t_comm_ms,
            "t_idle_ms": metrics.t_idle_ms,
            "peak_vram_mb": metrics.peak_vram_mb,
            "checksum": metrics.checksum,
        }

    def cleanup(self):
        self._lib.gpuhive_cleanup()
