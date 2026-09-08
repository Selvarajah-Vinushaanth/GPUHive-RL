"""The real execution backend: ctypes binding to ``libgpuhive_exec.so``.

The library is built from ``cpp/`` with ``make -C cpp`` and located by, in order:
``$GPUHIVE_EXEC_LIB``, ``cpp/build/`` relative to the repository root, and the
system loader path.  When it is absent or CUDA reports no devices, the backend
declares itself unavailable with a specific reason rather than failing obscurely
inside a training run.

Two design points worth stating:

* **The library is loaded, never re-verified here.**  Gate 2b has already
  recomputed and compared the SHA-256 of any generated artefact.  Verifying again
  in a second language would mean two implementations of one check that can
  disagree, and the one that is easier to get wrong is the one in the hot path.

* **Timing comes from CUDA events, not from Python.**  A ``time.perf_counter``
  around an asynchronous launch measures the enqueue.  The per-device times this
  backend reports are event-timed on each device's own stream, which is what
  makes load imbalance and idle time measurable at all.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import (
    POINTER, byref, c_char, c_char_p, c_double, c_int, c_int64, c_void_p,
)
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from gpuhive.core import (
    CommPath,
    DecisionParams,
    DType,
    ExecutionMetrics,
    ExecutionMode,
    KernelClass,
    Merge,
    SystemSnapshot,
    TaskSpec,
    get_logger,
)
from gpuhive.core.errors import ExecutionError
from gpuhive.exec.base import ExecutionBackend, ExecutionRequest, register_backend
from gpuhive.exec.verify import ResultVerifier

log = get_logger("gpuhive.exec.cuda")

#: ABI version this module knows how to call.  A library reporting anything else
#: is refused rather than called into with differently-shaped structs.
REQUIRED_ABI = 1

MAX_DEV = 8

_STATUS = {
    0: "ok", 1: "cuda error", 2: "out of memory", 3: "invalid argument",
    4: "unsupported", 5: "nccl error", 6: "compile/load error",
}

_KERNEL_CLASS_CODE = {
    KernelClass.MATMUL: 0, KernelClass.CONV2D: 1, KernelClass.STENCIL: 2,
    KernelClass.REDUCE: 3, KernelClass.BATCHED_INFER: 4, KernelClass.CUSTOM: 5,
}
_DTYPE_CODE = {
    DType.FP16: 0, DType.BF16: 1, DType.FP32: 2,
    DType.FP64: 3, DType.INT8: 4, DType.INT32: 5,
}
_MERGE_CODE = {
    Merge.CONCAT: 0, Merge.SUM: 1, Merge.MAX: 2,
    Merge.MIN: 3, Merge.MEAN: 4, Merge.CUSTOM: 5,
}
_MODE_CODE = {
    ExecutionMode.SINGLE_DEVICE: 0, ExecutionMode.DATA_PARALLEL: 1,
    ExecutionMode.HYBRID_CHUNKED: 2,
}
_COMM_CODE = {
    CommPath.NONE: 0, CommPath.NVLINK_P2P: 1, CommPath.PCIE_P2P: 2,
    CommPath.NCCL_COLLECTIVE: 3, CommPath.HOST_STAGED: 4,
}

#: Dim slot order per class -- must match ``gpuhive_dim_names`` in the C API.
_DIM_ORDER = {
    KernelClass.MATMUL: ("M", "N", "K"),
    KernelClass.CONV2D: ("N", "C", "H", "W", "K", "R", "S"),
    KernelClass.STENCIL: ("H", "W", "steps"),
    KernelClass.REDUCE: ("N",),
    KernelClass.BATCHED_INFER: ("B", "layers", "hidden"),
    KernelClass.CUSTOM: ("N",),
}


class _Task(ctypes.Structure):
    _fields_ = [
        ("kernel_class", c_int), ("dtype", c_int), ("merge", c_int),
        ("dims", c_int64 * 8), ("halo", c_int64), ("iterations", c_int64),
        ("split_extent", c_int64), ("split_axis", c_int),
    ]


class _Config(ctypes.Structure):
    _fields_ = [
        ("n_devices", c_int), ("devices", c_int * MAX_DEV),
        ("shares", c_double * MAX_DEV), ("chunk_size", c_int),
        ("block_size", c_int), ("execution_mode", c_int), ("comm_path", c_int),
    ]


class _Metrics(ctypes.Structure):
    _fields_ = [
        ("total_ms", c_double), ("compute_ms", c_double), ("h2d_ms", c_double),
        ("d2h_ms", c_double), ("comm_ms", c_double), ("merge_ms", c_double),
        ("sync_ms", c_double), ("launch_overhead_ms", c_double),
        ("per_device_ms", c_double * MAX_DEV),
        ("per_device_bytes", c_int64 * MAX_DEV),
        ("bytes_h2d", c_int64), ("bytes_d2h", c_int64), ("bytes_p2p", c_int64),
        ("oom", c_int), ("failed", c_int),
    ]


_lib: ctypes.CDLL | None = None
_load_error: str = ""
_load_attempted = False


def _candidate_paths() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("GPUHIVE_EXEC_LIB")
    if env:
        out.append(Path(env))
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "cpp" / "build" / "libgpuhive_exec.so"
        if candidate.exists():
            out.append(candidate)
            break

    # A library this installation built for itself, from the sources shipped in
    # the wheel. Checked before the bare filename so an installed user needs no
    # source checkout, no Makefile and no environment variable.
    try:
        from gpuhive.exec.builder import built_library

        cached = built_library()
        if cached is not None:
            out.append(cached)
    except Exception:  # pragma: no cover - never worth failing the load for
        pass

    out.append(Path("libgpuhive_exec.so"))
    return out


def _bind(lib: ctypes.CDLL) -> None:
    """Declare every signature.  ctypes defaults to int returns otherwise, which
    silently truncates pointers on 64-bit and is a classic source of crashes."""
    lib.gpuhive_last_error.restype = c_char_p
    lib.gpuhive_abi_version.restype = c_int
    lib.gpuhive_has_nccl.restype = c_int
    lib.gpuhive_device_count.restype = c_int
    lib.gpuhive_dim_names.restype = c_char_p
    lib.gpuhive_dim_names.argtypes = [c_int]
    lib.gpuhive_init.restype = c_int
    lib.gpuhive_shutdown.restype = None

    lib.gpuhive_device_info.restype = c_int
    lib.gpuhive_device_info.argtypes = [
        c_int, POINTER(c_char), c_int, POINTER(c_int), POINTER(c_int),
        POINTER(c_int64), POINTER(c_int64), POINTER(c_int), POINTER(c_int),
    ]
    lib.gpuhive_can_access_peer.restype = c_int
    lib.gpuhive_can_access_peer.argtypes = [c_int, c_int]
    lib.gpuhive_enable_peer_access.restype = c_int
    lib.gpuhive_enable_peer_access.argtypes = [POINTER(c_int), c_int]

    lib.gpuhive_measure_host_bandwidth.restype = c_int
    lib.gpuhive_measure_host_bandwidth.argtypes = [
        c_int, c_int64, c_int, c_int, POINTER(c_double)
    ]
    lib.gpuhive_measure_peer_bandwidth.restype = c_int
    lib.gpuhive_measure_peer_bandwidth.argtypes = [
        c_int, c_int, c_int64, c_int, POINTER(c_double), POINTER(c_double)
    ]
    lib.gpuhive_measure_overheads.restype = c_int
    lib.gpuhive_measure_overheads.argtypes = [
        c_int, c_int, POINTER(c_double), POINTER(c_double)
    ]

    lib.gpuhive_execute.restype = c_int
    lib.gpuhive_execute.argtypes = [
        POINTER(_Task), POINTER(_Config), POINTER(c_void_p), c_int,
        c_void_p, c_int64, POINTER(_Metrics),
    ]
    lib.gpuhive_execute_generated.restype = c_int
    lib.gpuhive_execute_generated.argtypes = [
        c_char_p, c_char_p, POINTER(_Task), POINTER(_Config),
        POINTER(c_void_p), c_int, c_void_p, c_int64, POINTER(_Metrics),
    ]


def _try_paths(tried: list[str]) -> ctypes.CDLL | None:
    """Load the first candidate that is present, exports the ABI, and matches it."""
    global _lib
    for path in _candidate_paths():
        try:
            lib = ctypes.CDLL(str(path))
        except OSError as exc:
            tried.append(f"{path}: {exc}")
            continue
        try:
            _bind(lib)
            abi = lib.gpuhive_abi_version()
        except AttributeError as exc:
            tried.append(f"{path}: missing symbol {exc}")
            continue
        if abi != REQUIRED_ABI:
            tried.append(f"{path}: ABI {abi}, need {REQUIRED_ABI}")
            continue
        _lib = lib
        log.info("loaded execution library %s (ABI %d, NCCL=%s)",
                 path, abi, bool(lib.gpuhive_has_nccl()))
        return _lib
    return None


def _load() -> ctypes.CDLL | None:
    global _lib, _load_error, _load_attempted
    if _load_attempted:
        return _lib
    _load_attempted = True
    if os.environ.get("GPUHIVE_FORCE_SIMULATION", "").lower() in ("1", "true", "yes"):
        _load_error = "GPUHIVE_FORCE_SIMULATION is set"
        return None
    tried = []
    for attempt in range(2):
        if attempt == 1:
            # Nothing on disk worked. If there is a toolchain, build the layer
            # from the sources in this wheel -- once, cached -- rather than
            # telling a user to fetch a repository and run make. A user
            # installed a framework; compiling its own accelerator is the
            # framework's business.
            from gpuhive.exec.builder import autobuild

            if autobuild() is None:
                break
        lib = _try_paths(tried)
        if lib is not None:
            return lib

    from gpuhive.exec.builder import nvcc_path

    hint = (
        "no CUDA toolkit found, so the execution layer could not be built; "
        "install one (or set GPUHIVE_NVCC) and it will build itself on first "
        "use. Until then the cost-model backend runs everything -- correct "
        "results, predicted timings"
        if nvcc_path() is None else
        "the execution layer could not be built or loaded; run "
        "`gpuhive build-cuda -v` to see why"
    )
    _load_error = (
        f"{hint}. Tried: "
        + "; ".join(tried)
    )
    return None


def cuda_available() -> bool:
    """Whether real GPU execution is possible here."""
    lib = _load()
    if lib is None:
        return False
    try:
        return lib.gpuhive_device_count() > 0
    except Exception:  # pragma: no cover
        return False


def cuda_unavailable_reason() -> str:
    lib = _load()
    if lib is None:
        return _load_error
    if lib.gpuhive_device_count() <= 0:
        return "execution library loaded but reports zero CUDA devices"
    return ""


@register_backend("cuda")
class CudaBackend(ExecutionBackend):
    """Real multi-GPU execution through the compiled CUDA layer."""

    measured = True
    supports_transfer_probe = True
    supports_overhead_probe = True
    supports_generated_code = True

    def __init__(self, snapshot: SystemSnapshot | None = None, **kwargs: Any):
        super().__init__(snapshot)
        self._lib = _load()
        if self._lib is None:
            raise ExecutionError(_load_error)
        if self._lib.gpuhive_device_count() <= 0:
            raise ExecutionError("no CUDA devices visible to the execution library")
        status = self._lib.gpuhive_init()
        if status != 0:
            raise ExecutionError(f"gpuhive_init: {self._error()}")
        self._verifier = ResultVerifier()
        self._buffers: dict[tuple, Any] = {}
        self._references: dict[tuple, np.ndarray] = {}
        self._baselines: dict[str, float] = {}
        #: Configurations already executed once and discarded, so that a timing
        #: never includes CUDA module loading or a first allocation.
        self._warmed: set[tuple] = set()
        self.has_nccl = bool(self._lib.gpuhive_has_nccl())
        if snapshot is not None:
            self._check_snapshot_is_this_machine(snapshot)

    def _check_snapshot_is_this_machine(self, snapshot: SystemSnapshot) -> None:
        """Refuse telemetry that does not describe the hardware we will run on.

        Real execution against a simulated device list is not a degraded mode,
        it is nonsense: the policy decides for devices that do not exist and the
        driver rejects the ordinal. It happens easily -- a user who pip-installs
        without ``nvidia-ml-py`` gets simulated telemetry, and if the execution
        library is nonetheless findable the backend goes real. The four
        fabricated GPUs then drive one actual card.

        Caught here rather than at the first launch because the message can be
        useful here. At launch it is ``invalid device ordinal``, which says
        nothing about the cause.
        """
        real = int(self._lib.gpuhive_device_count())
        if snapshot.source != "nvml":
            raise ExecutionError(
                f"the CUDA backend runs on real devices, but this telemetry is "
                f"'{snapshot.source}' and describes {snapshot.n_devices} "
                f"device(s) while {real} are present. Decisions made from it "
                f"would name devices that do not exist.\n"
                f"  For real telemetry:  pip install nvidia-ml-py\n"
                f"  To keep the simulated machine, use the simulated backend, "
                f"which reports predicted timings and says so."
            )
        if snapshot.n_devices != real:
            raise ExecutionError(
                f"telemetry reports {snapshot.n_devices} device(s) and the "
                f"execution library sees {real}. A stale snapshot cannot be "
                f"used to decide on this machine."
            )

    def set_snapshot(self, snapshot: SystemSnapshot) -> None:
        """Replace the snapshot, checking it describes this machine.

        The evaluation harness swaps snapshots between conditions, so the check
        cannot live only in the constructor.
        """
        self._check_snapshot_is_this_machine(snapshot)
        super().set_snapshot(snapshot)

    # ---------------------------------------------------------------- helpers
    def _warmup_count(self, requested: int, key: tuple) -> int:
        """Discarded executions before timing this configuration.

        A caller's explicit request wins; otherwise a configuration seen for the
        first time is warmed once. The default matters because ``_baseline``
        issues its probe asking for none, so honouring only the request would
        warm the measured run and leave its baseline cold -- moving the bias
        rather than removing it.
        """
        first_time = key not in self._warmed
        self._warmed.add(key)
        return max(int(requested), 1 if first_time else 0)

    def _error(self) -> str:
        raw = self._lib.gpuhive_last_error()
        return raw.decode("utf-8", "replace") if raw else "unknown error"

    @staticmethod
    def _task_struct(spec: TaskSpec) -> _Task:
        task = _Task()
        task.kernel_class = _KERNEL_CLASS_CODE[spec.kind]
        task.dtype = _DTYPE_CODE[spec.dtype]
        task.merge = _MERGE_CODE[spec.implied_merge]
        # Explicit for the five declared classes because the C ABI's
        # gpuhive_dim_names() must agree; derived from the workload otherwise,
        # so a new class needs no entry here.
        order = _DIM_ORDER.get(spec.kind)
        if order is None:
            from gpuhive_workloads import get_workload

            order = tuple(getattr(get_workload(spec.kind), "dim_names", ()) or
                          tuple(spec.dims))
        for i, name in enumerate(order[:8]):
            task.dims[i] = int(spec.dims.get(name, 0))
        task.halo = int(spec.halo)
        task.iterations = int(spec.iterations)
        task.split_extent = int(spec.split_extent)
        task.split_axis = int(spec.divisible_dim)
        return task

    @staticmethod
    def _config_struct(params: DecisionParams) -> _Config:
        cfg = _Config()
        cfg.n_devices = params.n_devices
        shares = params.shares
        for i, (dev, share) in enumerate(zip(params.selected_gpus, shares)):
            cfg.devices[i] = int(dev)
            cfg.shares[i] = float(share)
        cfg.chunk_size = int(params.chunk_size)
        cfg.block_size = int(params.block_size)
        cfg.execution_mode = _MODE_CODE[params.execution_mode]
        cfg.comm_path = _COMM_CODE[params.comm_path]
        return cfg

    def _prepare(self, spec: TaskSpec, seed: int, supplied: Any = None):
        from gpuhive_workloads import get_workload

        from gpuhive.exec.base import coerce_buffers

        workload = get_workload(spec.kind)

        # Caller-supplied inputs bypass the cache and its key entirely: the key
        # is (task, dtype, dims, seed), which says nothing about the contents,
        # so a second call with different arrays would be served the first
        # call's data and quietly compute the wrong thing.
        own = coerce_buffers(spec, supplied, workload)
        if own is not None:
            return workload, own, None

        key = (spec.name, spec.dtype.value, tuple(sorted(spec.dims.items())), seed)
        if key not in self._buffers:
            if len(self._buffers) > 4:
                self._buffers.clear()
                self._references.clear()
            self._buffers[key] = workload.make_buffers(spec, np.random.default_rng(seed))
        return workload, self._buffers[key], key

    @staticmethod
    def _input_order(spec: TaskSpec, buffers: Any = None) -> tuple[str, ...]:
        """Order the C layer expects host pointers in.

        The five declared classes are listed explicitly because their order is
        fixed by the C ABI -- ``expected_inputs`` and the ``run_*`` functions in
        exec_runtime.cu agree with this table, and deriving it would make an
        agreement that must hold depend on a dict's insertion order.

        A class outside that set falls back to the order the workload's own
        buffers declare, so a user-contributed workload needs no edit here.
        Generated code is the only thing that can execute such a class anyway,
        and it is written against the same declaration.
        """
        known = {
            KernelClass.MATMUL: ("A", "B"),
            KernelClass.CONV2D: ("x", "w"),
            KernelClass.STENCIL: ("u",),
            KernelClass.REDUCE: ("x",),
            KernelClass.BATCHED_INFER: ("x", "w"),
        }
        if spec.kind in known:
            return known[spec.kind]
        return tuple(buffers.inputs) if buffers is not None else tuple()

    # -------------------------------------------------------------------- run
    def run(self, request: ExecutionRequest) -> ExecutionMetrics:
        spec, params = request.spec, request.params
        workload, buffers, key = self._prepare(spec, request.seed, request.buffers)

        names = self._input_order(spec, buffers)
        if not names:
            raise ExecutionError(f"no CUDA input layout declared for {spec.kind.value}")
        # The C layer reads fp32 host buffers; a non-fp32 task is widened here
        # rather than in the kernel, so the dtype axis of the study stays a
        # property of the *device-side* computation.
        arrays = [np.ascontiguousarray(buffers.inputs[n], dtype=np.float32) for n in names]
        ptr_array = (c_void_p * len(arrays))(
            *[a.ctypes.data_as(c_void_p) for a in arrays]
        )

        out_dtype = np.float64 if spec.kind is KernelClass.REDUCE else np.float32
        output = np.zeros(buffers.output_shape, dtype=out_dtype)

        task = self._task_struct(spec)
        cfg = self._config_struct(params)
        used_generated = bool(
            request.artefact is not None
            and getattr(request.artefact, "library_path", None)
        )

        def _one() -> tuple[int, _Metrics]:
            m = _Metrics()
            if used_generated:
                st = self._lib.gpuhive_execute_generated(
                    str(request.artefact.library_path).encode(),
                    str(getattr(request.artefact, "entry_symbol", "gpuhive_entry")).encode(),
                    byref(task), byref(cfg), ptr_array, len(arrays),
                    output.ctypes.data_as(c_void_p), c_int64(output.nbytes),
                    byref(m),
                )
            else:
                st = self._lib.gpuhive_execute(
                    byref(task), byref(cfg), ptr_array, len(arrays),
                    output.ctypes.data_as(c_void_p), c_int64(output.nbytes),
                    byref(m),
                )
            return st, m

        # ``warmup`` and ``repeats`` were declared on ExecutionRequest and
        # ignored here, while the CPU backend honoured both. The consequence was
        # not a missing feature but a biased measurement: the first execution of
        # a task absorbs CUDA module loading and its first allocation, and the
        # baseline -- run immediately afterwards by ``_baseline`` -- did not. A
        # single-device configuration compared against a single-device baseline
        # therefore reported about 0.87x instead of 1.00x, a systematic penalty
        # against whatever was being measured, on real hardware only.
        # One discarded execution the first time a configuration is seen, on
        # top of whatever the caller asked for. Honouring only ``request.warmup``
        # would not remove the bias, because ``_baseline`` issues its probe with
        # the default of zero -- so the measured run would warm up and its
        # baseline would not, moving the error rather than removing it. Keyed
        # per configuration, this is one extra execution per shape per session.
        warm_key = (spec.name, params.config_hash, used_generated)
        for _ in range(self._warmup_count(request.warmup, warm_key)):
            warm_status, _discarded = _one()
            if warm_status != 0:
                break

        samples: list[tuple[float, _Metrics]] = []
        status = 0
        for _ in range(max(1, request.repeats)):
            status, m = _one()
            if status != 0:
                break
            samples.append((float(m.total_ms), m))

        # The median sample, keeping *that* run's whole metrics vector, so the
        # total, the per-device times and the byte counts describe one
        # consistent execution rather than a mixture of several.
        if samples:
            samples.sort(key=lambda s: s[0])
            metrics_struct = samples[len(samples) // 2][1]
        else:
            metrics_struct = _Metrics()

        if status != 0:
            return ExecutionMetrics.failure(
                f"{_STATUS.get(status, status)}: {self._error()}",
                oom=(status == 2),
                selected_gpus=list(params.selected_gpus),
                backend=self.name,
                config_hash=params.config_hash,
                policy_source=params.source,
                task_name=spec.name,
            )

        n = params.n_devices
        metrics = ExecutionMetrics(
            total_ms=float(metrics_struct.total_ms),
            compute_ms=float(metrics_struct.compute_ms),
            h2d_ms=float(metrics_struct.h2d_ms),
            d2h_ms=float(metrics_struct.d2h_ms),
            comm_ms=float(metrics_struct.comm_ms),
            merge_ms=float(metrics_struct.merge_ms),
            sync_ms=float(metrics_struct.sync_ms),
            launch_overhead_ms=float(metrics_struct.launch_overhead_ms),
            per_device_ms=[float(metrics_struct.per_device_ms[i]) for i in range(n)],
            per_device_bytes=[int(metrics_struct.per_device_bytes[i]) for i in range(n)],
            selected_gpus=list(params.selected_gpus),
            bytes_h2d=int(metrics_struct.bytes_h2d),
            bytes_d2h=int(metrics_struct.bytes_d2h),
            bytes_p2p=int(metrics_struct.bytes_p2p),
            baseline_single_ms=self._baseline(spec, request.seed),
            # Whether the *artefact was reused*, which only the
            # code-generation plane knows; it passes the answer in options. This
            # was set to `used_generated` -- "generated code ran" -- so a first
            # generation reported `cache hit` while its own note said "generated
            # in 2148 ms" and the plane's report said `0/1 hits`. Three
            # statements about one execution, one of them wrong, and the wrong
            # one is the figure RQ1's amortisation argument rests on. Whether
            # generated code ran at all is a different question and is answered
            # in `extra["generated_code"]`.
            cache_hit=bool(request.options.get("cache_hit", True)),
            fallback_used=params.fallback_used,
            oom=bool(metrics_struct.oom),
            backend=self.name,
            config_hash=params.config_hash,
            policy_source=params.source,
            task_name=spec.name,
            extra={"generated_code": used_generated, "nccl": self.has_nccl},
        )

        if request.return_output:
            # The C layer wrote straight into this array, so it is already the
            # answer -- no copy, no recomputation.
            metrics.output = output

        if request.verify:
            if key is None:
                # Caller's data: nothing about it is captured by the cache key,
                # so its reference cannot be cached either.
                reference = workload.reference(spec, buffers)
            else:
                if key not in self._references:
                    self._references[key] = workload.reference(spec, buffers)
                reference = self._references[key]
            outcome = self._verifier.check(spec, output, reference)
            metrics.correct = outcome.correct
            metrics.max_abs_error = outcome.max_abs_error
            metrics.max_rel_error = outcome.max_rel_error
            metrics.extra["verification"] = outcome.to_dict()
            if not outcome.correct:
                log.error("GPU execution of %s under %s: %s",
                          spec.name, params, outcome.summary())
        return metrics

    def _baseline(self, spec: TaskSpec, seed: int) -> float:
        """Measured best-single-GPU time, cached per task.

        Every visible device is tried, not just the nominally fastest, because
        on a bandwidth-bound kernel the nominal ranking is wrong -- which is the
        premise of the study, so assuming it here would beg the question.
        """
        if spec.name in self._baselines:
            return self._baselines[spec.name]
        # Claim the entry *before* measuring. Every ``run`` asks for the
        # baseline as it builds its metrics, including the single-device runs
        # issued below, so an unclaimed entry makes run -> _baseline -> run
        # recurse until the interpreter stack gives out -- and each frame holds
        # that call's output array, so the process is killed for memory long
        # before a RecursionError would be raised. The reference runs below do
        # not use their own baseline, so the placeholder costs nothing.
        self._baselines[spec.name] = 0.0
        best = float("inf")
        for dev in range(self._lib.gpuhive_device_count()):
            candidate = DecisionParams.single_device(dev, source="reference")
            try:
                m = self.run(ExecutionRequest(spec=spec, params=candidate,
                                              verify=False, seed=seed))
            except Exception as exc:
                # Narrow enough to keep a genuinely unusable device from
                # aborting the sweep, wide enough that a bug here is visible:
                # the previous bare ``continue`` silently absorbed the
                # RecursionError this method used to cause.
                log.warning("baseline probe for %s on GPU%d failed: %s",
                            spec.name, dev, exc)
                continue
            if not m.failed and m.total_ms < best:
                best = m.total_ms
        self._baselines[spec.name] = 0.0 if best == float("inf") else best
        return self._baselines[spec.name]

    # ----------------------------------------------------------------- probes
    def measure_host_bandwidth(
        self, device: int, nbytes: int, repeats: int, *, direction: str = "h2d"
    ) -> float:
        out = c_double(0.0)
        status = self._lib.gpuhive_measure_host_bandwidth(
            c_int(device), c_int64(nbytes), c_int(repeats),
            c_int(1 if direction == "h2d" else 0), byref(out),
        )
        if status != 0:
            raise ExecutionError(f"host bandwidth probe: {self._error()}")
        return float(out.value)

    def measure_peer_bandwidth(
        self, src: int, dst: int, nbytes: int, repeats: int
    ) -> tuple[float, float]:
        gbps = c_double(0.0)
        latency = c_double(0.0)
        status = self._lib.gpuhive_measure_peer_bandwidth(
            c_int(src), c_int(dst), c_int64(nbytes), c_int(repeats),
            byref(gbps), byref(latency),
        )
        if status != 0:
            # No peer path is a *measurement*, not an error: it means the merge
            # over this pair must be host-staged, and the matrix records zero.
            log.debug("peer probe %d->%d unavailable: %s", src, dst, self._error())
            return 0.0, 0.0
        return float(gbps.value), float(latency.value)

    def can_access_peer(self, src: int, dst: int) -> bool:
        return bool(self._lib.gpuhive_can_access_peer(c_int(src), c_int(dst)))

    def measure_overheads(self, device: int, repeats: int) -> tuple[float, float]:
        launch = c_double(0.0)
        sync = c_double(0.0)
        status = self._lib.gpuhive_measure_overheads(
            c_int(device), c_int(repeats), byref(launch), byref(sync)
        )
        if status != 0:
            raise ExecutionError(f"overhead probe: {self._error()}")
        return float(launch.value), float(sync.value)

    def device_report(self) -> list[dict]:
        """What the library sees -- used by ``gpuhive doctor``."""
        out = []
        name = ctypes.create_string_buffer(128)
        for i in range(self._lib.gpuhive_device_count()):
            sm, clk, maj, minr = c_int(), c_int(), c_int(), c_int()
            total, free = c_int64(), c_int64()
            self._lib.gpuhive_device_info(
                c_int(i), name, c_int(128), byref(sm), byref(clk),
                byref(total), byref(free), byref(maj), byref(minr),
            )
            out.append({
                "index": i, "name": name.value.decode("utf-8", "replace"),
                "sm_count": sm.value, "clock_mhz": clk.value,
                "total_mem_bytes": total.value, "free_mem_bytes": free.value,
                "compute_capability": (maj.value, minr.value),
            })
        return out

    def close(self) -> None:
        self._buffers.clear()
        self._references.clear()
        self._warmed.clear()
        if self._lib is not None:
            self._lib.gpuhive_shutdown()
