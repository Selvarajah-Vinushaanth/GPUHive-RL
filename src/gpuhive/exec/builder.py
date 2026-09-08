"""Build the CUDA execution layer on demand, from sources shipped in the wheel.

The compiled layer cannot travel as a wheel: it is machine code for particular
GPU architectures. The alternative was to tell a user to clone the repository
and run ``make``, which is not a thing a library asks of anyone -- they
installed a framework, not a build system.

So the ``.cu`` source travels instead, and this builds it the first time a GPU
path is needed: once, into a cache directory, keyed on the toolchain and the
source so a changed compiler or a changed source does not silently reuse a
stale binary. Subsequent runs load the cached library and compile nothing.

Only the local architecture is targeted, not the six the repository's Makefile
covers. That is the difference between a few seconds and a minute, and a user
building for their own machine has no use for the other five.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from gpuhive.core import get_logger
from gpuhive.core.hashing import sha256_text

log = get_logger("gpuhive.exec.builder")

#: Set to skip building entirely and stay on the cost-model backend.
DISABLE_ENV = "GPUHIVE_NO_AUTOBUILD"


def source_dir() -> Path:
    """Where the shipped CUDA sources live."""
    return Path(__file__).with_name("cuda_src")


def cache_dir() -> Path:
    """Where a built library is kept.

    Under the user's cache rather than beside the installed package: a
    site-packages directory may be read-only, and on a shared machine it may
    belong to someone else.
    """
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "gpuhive"


def nvcc_path() -> str | None:
    return shutil.which(os.environ.get("GPUHIVE_NVCC", "nvcc"))


def local_arch() -> str | None:
    """Compute capability of the installed GPU, as ``sm_89``.

    Read from the driver rather than guessed. Without it the build falls back to
    a spread of architectures, which works and takes longer.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        return None
    caps = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if not caps:
        return None
    # The lowest capability present, so one binary serves every device here.
    try:
        lowest = min(caps, key=lambda c: tuple(int(p) for p in c.split(".")))
        major, minor = lowest.split(".")
        return f"sm_{major}{minor}"
    except Exception:
        return None


def _fingerprint(nvcc: str, arch: str | None) -> str:
    """Identity of a build: toolchain, architecture, and the source itself.

    Keyed on the source so that an upgraded package does not load the library
    built from the previous one -- a stale binary with a matching ABI version is
    exactly the failure this is cheap to prevent and expensive to diagnose.
    """
    try:
        version = subprocess.run([nvcc, "--version"], capture_output=True,
                                 text=True, timeout=10).stdout
    except Exception:
        version = nvcc
    source = (source_dir() / "exec_runtime.cu").read_text()
    return sha256_text(f"{version}\n{arch}\n{source}")[:16]


def built_library(nvcc: str | None = None) -> Path | None:
    """The cached library for this toolchain and source, if it exists."""
    nvcc = nvcc or nvcc_path()
    if nvcc is None:
        return None
    path = cache_dir() / f"libgpuhive_exec-{_fingerprint(nvcc, local_arch())}.so"
    return path if path.is_file() else None


def build(*, force: bool = False, verbose: bool = False) -> Path:
    """Compile the execution layer and return the library path.

    Raises with the compiler's own message on failure, rather than reporting
    that "compilation failed" and leaving the reason in a log nobody reads.
    """
    nvcc = nvcc_path()
    if nvcc is None:
        raise RuntimeError(
            "nvcc not found. Install the CUDA toolkit, or set GPUHIVE_NVCC to "
            "its path. Without it the framework runs against the cost model, "
            "which is correct but does not measure hardware."
        )

    arch = local_arch()
    target = cache_dir() / f"libgpuhive_exec-{_fingerprint(nvcc, arch)}.so"
    if target.is_file() and not force:
        return target

    src = source_dir() / "exec_runtime.cu"
    if not src.is_file():
        raise RuntimeError(
            f"CUDA sources are missing from this installation ({src}). "
            "Reinstall gpuhive, or build from a source checkout with "
            "`make -C cpp`."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    gencode = ([f"-arch={arch}"] if arch else
               [flag for cc in ("70", "75", "80", "86", "89", "90")
                for flag in ("-gencode", f"arch=compute_{cc},code=sm_{cc}")])

    command = [
        nvcc, "-O3", "-std=c++17",
        "--compiler-options", "-fPIC",
        "-DGPUHIVE_WITH_DLOPEN",
        "-I", str(source_dir()),
        *gencode,
        "-shared", "-o", str(target), str(src),
        "-lcudart", "-ldl",
    ]
    log.info("building the CUDA execution layer for %s (once; ~10 s)",
             arch or "six architectures")
    if verbose:
        print(" ".join(command))

    proc = subprocess.run(command, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0 or not target.is_file():
        target.unlink(missing_ok=True)
        tail = "\n".join(((proc.stdout or "") + (proc.stderr or ""))
                         .strip().splitlines()[:20])
        raise RuntimeError(f"nvcc failed:\n{tail}\n\ncommand: {' '.join(command)}")

    log.info("built %s", target)
    return target


def autobuild() -> Path | None:
    """Build if it is possible and wanted, returning the library or ``None``.

    Never raises: this runs on the load path, where the contract is that a
    missing execution layer degrades to the cost model rather than failing. A
    build that cannot happen is logged once and the caller carries on.
    """
    if os.environ.get(DISABLE_ENV, "").lower() in ("1", "true", "yes"):
        return None
    nvcc = nvcc_path()
    if nvcc is None:
        return None
    cached = built_library(nvcc)
    if cached is not None:
        return cached
    try:
        return build()
    except Exception as exc:
        log.warning("could not build the CUDA execution layer: %s", exc)
        return None
