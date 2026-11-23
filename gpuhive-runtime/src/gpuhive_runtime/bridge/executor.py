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

        dev_list = list(decision.get("selected_gpus", [0]))[:8]
        if not dev_list:
            dev_list = [0]

        mode_str = str(decision.get("execution_mode", "")).lower()
        mode_map = {
            "single_device": 0,
            "single_gpu": 0,
            "data_parallel": 1,
            "pipeline_parallel": 2,
            "hybrid_chunked": 3,
        }
        if mode_str in mode_map:
            cfg.execution_mode = mode_map[mode_str]
        else:
            cfg.execution_mode = 1 if len(dev_list) > 1 else 0

        comm_str = str(decision.get("comm_path", "")).lower()
        comm_map = {
            "host_staged": 0,
            "pcie_p2p": 1,
            "nvlink_p2p": 1,
            "nccl_collective": 2,
            "nccl_ring": 2,
            "none": 3,
        }
        if comm_str in comm_map:
            cfg.comm_path = comm_map[comm_str]
        else:
            cfg.comm_path = 3 if len(dev_list) <= 1 else 0

        cfg.chunk_size = max(1, int(decision.get("chunk_size", 1)))
        cfg.num_devices = len(dev_list)

        work_dist = decision.get("work_distribution", {}) or {}
        raw_shares = []
        for gpu_id in dev_list:
            val = None
            for key in (f"GPU{gpu_id}", f"gpu_{gpu_id}", str(gpu_id), gpu_id):
                if key in work_dist:
                    val = float(work_dist[key])
                    break
            raw_shares.append(max(0.0, val) if val is not None else (1.0 / len(dev_list)))

        share_sum = sum(raw_shares)
        if share_sum <= 0.0:
            shares = [1.0 / len(dev_list)] * len(dev_list)
        else:
            shares = [s / share_sum for s in raw_shares]

        # Exact non-negative floor + largest-remainder row partition (guaranteed sum == total_rows)
        exact = [total_rows * s for s in shares]
        counts = [int(np.floor(x)) for x in exact]
        remainder = int(total_rows) - sum(counts)
        if remainder > 0:
            order = sorted(range(len(dev_list)), key=lambda idx: exact[idx] - counts[idx], reverse=True)
            for idx in order[:remainder]:
                counts[idx] += 1

        cur_offset = 0
        for i, gpu_id in enumerate(dev_list):
            rows = counts[i]
            cfg.devices[i].device_id = int(gpu_id)
            cfg.devices[i].work_share = float(shares[i])
            cfg.devices[i].row_offset = cur_offset
            cfg.devices[i].num_rows = rows
            cfg.devices[i].stream_id = i
            cur_offset += rows

        chash = str(decision.get("config_hash", "000000")).encode("utf-8")[:64]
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

    def run_conv2d(
        self,
        input_tensor: np.ndarray,
        filter_tensor: np.ndarray,
        decision: Dict[str, Any]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        input_tensor = np.ascontiguousarray(input_tensor, dtype=np.float32)
        filter_tensor = np.ascontiguousarray(filter_tensor, dtype=np.float32)
        batch, in_h, in_w, in_c = input_tensor.shape
        k_h, k_w, _, out_c = filter_tensor.shape
        out_h = in_h - k_h + 1
        out_w = in_w - k_w + 1
        output_tensor = np.zeros((batch, out_h, out_w, out_c), dtype=np.float32)

        cfg = self.build_config(decision, total_rows=batch)
        cfg.kernel_class = 1
        metrics = TelemetryMetricsC()

        ptr_in = input_tensor.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ptr_f = filter_tensor.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ptr_out = output_tensor.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self._lib.gpuhive_execute_conv2d(
            ptr_in, ptr_f, ptr_out,
            batch, in_h, in_w, in_c, out_c, k_h, k_w,
            ctypes.byref(cfg), ctypes.byref(metrics)
        )
        if rc != 0:
            raise RuntimeError(f"gpuhive_execute_conv2d failed with return code {rc}")

        return output_tensor, {
            "wall_time_ms": metrics.total_wall_time_ms,
            "t_exec_ms": metrics.t_exec_ms,
            "t_comm_ms": metrics.t_comm_ms,
            "t_idle_ms": metrics.t_idle_ms,
            "peak_vram_mb": metrics.peak_vram_mb,
            "checksum": metrics.checksum,
        }

    def run_stencil(
        self,
        input_grid: np.ndarray,
        iterations: int,
        decision: Dict[str, Any]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        input_grid = np.ascontiguousarray(input_grid, dtype=np.float32)
        dim_y, dim_x = input_grid.shape
        output_grid = np.zeros_like(input_grid)

        cfg = self.build_config(decision, total_rows=dim_y)
        cfg.kernel_class = 2
        metrics = TelemetryMetricsC()

        ptr_in = input_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ptr_out = output_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self._lib.gpuhive_execute_stencil(
            ptr_in, ptr_out, dim_x, dim_y, iterations,
            ctypes.byref(cfg), ctypes.byref(metrics)
        )
        if rc != 0:
            raise RuntimeError(f"gpuhive_execute_stencil failed with return code {rc}")

        return output_grid, {
            "wall_time_ms": metrics.total_wall_time_ms,
            "t_exec_ms": metrics.t_exec_ms,
            "t_comm_ms": metrics.t_comm_ms,
            "t_idle_ms": metrics.t_idle_ms,
            "peak_vram_mb": metrics.peak_vram_mb,
            "checksum": metrics.checksum,
        }

    def run_reduce(
        self,
        input_array: np.ndarray,
        op: str,
        decision: Dict[str, Any]
    ) -> Tuple[float, Dict[str, Any]]:
        input_array = np.ascontiguousarray(input_array, dtype=np.float32).ravel()
        total_elements = input_array.size
        if hasattr(op, "item"):
            op = str(op.item())
        elif isinstance(op, np.ndarray):
            op = str(op.tolist())
        else:
            op = str(op)
        reduce_op = 0 if op.lower() in ["sum", "add"] else 1
        output_val = ctypes.c_float(0.0)

        cfg = self.build_config(decision, total_rows=total_elements)
        cfg.kernel_class = 3
        metrics = TelemetryMetricsC()

        ptr_in = input_array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self._lib.gpuhive_execute_reduce(
            ptr_in, ctypes.byref(output_val), total_elements, reduce_op,
            ctypes.byref(cfg), ctypes.byref(metrics)
        )
        if rc != 0:
            raise RuntimeError(f"gpuhive_execute_reduce failed with return code {rc}")

        return float(output_val.value), {
            "wall_time_ms": metrics.total_wall_time_ms,
            "t_exec_ms": metrics.t_exec_ms,
            "t_comm_ms": metrics.t_comm_ms,
            "t_idle_ms": metrics.t_idle_ms,
            "peak_vram_mb": metrics.peak_vram_mb,
            "checksum": metrics.checksum,
        }

    def run_batched_infer(
        self,
        input_batch: np.ndarray,
        weights: np.ndarray,
        bias: Optional[np.ndarray],
        decision: Dict[str, Any]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        input_batch = np.ascontiguousarray(input_batch, dtype=np.float32)
        weights = np.ascontiguousarray(weights, dtype=np.float32)
        batch_size, in_dim = input_batch.shape
        _, out_dim = weights.shape
        output_batch = np.zeros((batch_size, out_dim), dtype=np.float32)

        cfg = self.build_config(decision, total_rows=batch_size)
        cfg.kernel_class = 4
        metrics = TelemetryMetricsC()

        ptr_in = input_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ptr_w = weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ptr_out = output_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if bias is not None:
            bias = np.ascontiguousarray(bias, dtype=np.float32)
            ptr_b = bias.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            ptr_b = None

        rc = self._lib.gpuhive_execute_batched_infer(
            ptr_in, ptr_w, ptr_b, ptr_out, batch_size, in_dim, out_dim,
            ctypes.byref(cfg), ctypes.byref(metrics)
        )
        if rc != 0:
            raise RuntimeError(f"gpuhive_execute_batched_infer failed with return code {rc}")

        return output_batch, {
            "wall_time_ms": metrics.total_wall_time_ms,
            "t_exec_ms": metrics.t_exec_ms,
            "t_comm_ms": metrics.t_comm_ms,
            "t_idle_ms": metrics.t_idle_ms,
            "peak_vram_mb": metrics.peak_vram_mb,
            "checksum": metrics.checksum,
        }

    def cleanup(self):
        self._lib.gpuhive_cleanup()
