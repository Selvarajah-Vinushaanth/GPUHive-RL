"""Compiling generated CUDA into a loadable artefact.

Everything here is deliberately conservative, because the input is untrusted code
that has just passed a *pattern* gate:

* compilation runs with a wall-clock timeout, so a pathological generation cannot
  wedge the runtime;
* it runs in a scratch directory that is removed afterwards, so a generation that
  writes a file writes it somewhere disposable;
* the compiler log is captured in full and attached to the generation record, so
  "the LLM produced code that does not compile" is a measurement with evidence
  rather than an anecdote.

``nvcc_available()`` lets every caller degrade rather than fail: on a machine
without CUDA the pipeline still generates and *scans* code, and reports that
compilation was skipped.  That keeps the code-generation and security planes
developable on the laptop, which is the whole reason the schedule works.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from gpuhive.core import get_logger, sha256_file
from gpuhive.core.errors import CodeGenerationError

log = get_logger("gpuhive.codegen.compiler")

#: Ceiling on one nvcc invocation.  Generous, because a six-architecture fat
#: binary genuinely takes a while, but finite.
DEFAULT_TIMEOUT_S = 300.0

#: Architectures the cache's artefacts target.  Matches cpp/Makefile so a
#: generated artefact runs everywhere the built-in layer does.
DEFAULT_GENCODE = (
    "-gencode", "arch=compute_70,code=sm_70",
    "-gencode", "arch=compute_75,code=sm_75",
    "-gencode", "arch=compute_80,code=sm_80",
    "-gencode", "arch=compute_86,code=sm_86",
    "-gencode", "arch=compute_89,code=sm_89",
    "-gencode", "arch=compute_90,code=sm_90",
)


def nvcc_available() -> bool:
    return shutil.which(os.environ.get("GPUHIVE_NVCC", "nvcc")) is not None


def nvcc_version() -> str:
    if not nvcc_available():
        return ""
    try:
        out = subprocess.run(
            [os.environ.get("GPUHIVE_NVCC", "nvcc"), "--version"],
            capture_output=True, text=True, timeout=20,
        ).stdout
        for line in out.splitlines():
            if "release" in line:
                return line.strip()
    except Exception:  # pragma: no cover
        pass
    return "unknown"


@dataclass
class CompileResult:
    """Outcome of one compilation."""

    ok: bool
    library_path: str = ""
    source_path: str = ""
    sha256: str = ""
    log: str = ""
    command: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    skipped: bool = False
    skip_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "ok": self.ok, "library_path": self.library_path,
            "source_path": self.source_path, "sha256": self.sha256,
            "log": self.log[-4000:], "duration_ms": self.duration_ms,
            "skipped": self.skipped, "skip_reason": self.skip_reason,
        }


class Compiler:
    """Wraps ``nvcc``.

    Parameters
    ----------
    output_dir:
        Where compiled artefacts land.  The cache owns this directory.
    gencode:
        Target architectures.  Narrowing it to the machine's own architecture
        roughly halves compile time and is the right choice for a single-machine
        deployment; the default targets everything so an artefact compiled on one
        node of a small cluster runs on the others.
    extra_flags:
        Appended verbatim.  Used by tests to force a failure.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        gencode: Sequence[str] = DEFAULT_GENCODE,
        timeout: float = DEFAULT_TIMEOUT_S,
        optimisation: str = "-O3",
        extra_flags: Sequence[str] = (),
        include_dirs: Sequence[str] = (),
    ):
        # Resolved, not merely stored: nvcc is invoked from a scratch cwd (see
        # ``compile``) so that a generation which writes stray files writes them
        # somewhere disposable. Every path handed to it therefore has to be
        # absolute, and the default cache directory is the relative
        # "artifacts/code-cache". Left relative, nvcc looks for the source under
        # the scratch directory, fails to find it, and reports a compile error
        # that has nothing to do with the code.
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gencode = list(gencode)
        self.timeout = float(timeout)
        self.optimisation = optimisation
        self.extra_flags = list(extra_flags)
        self.include_dirs = [str(Path(p).resolve()) for p in include_dirs]
        self.nvcc = os.environ.get("GPUHIVE_NVCC", "nvcc")

    def compile(self, source: str, name: str) -> CompileResult:
        """Compile *source* into ``<output_dir>/<name>.so``."""
        source_path = self.output_dir / f"{name}.cu"
        library_path = self.output_dir / f"{name}.so"
        source_path.write_text(source)

        if not nvcc_available():
            return CompileResult(
                ok=False, source_path=str(source_path), skipped=True,
                skip_reason=(
                    "nvcc not found on PATH; source was generated and scanned but "
                    "not compiled. Set GPUHIVE_NVCC or install the CUDA toolkit."
                ),
            )

        command = [
            self.nvcc, self.optimisation, "-std=c++17",
            "--compiler-options", "-fPIC",
            "-shared", "-o", str(library_path), str(source_path),
        ]
        command.extend(self.gencode)
        for directory in self.include_dirs:
            command.extend(["-I", directory])
        command.extend(self.extra_flags)
        command.append("-lcudart")

        started = time.perf_counter()
        # A scratch cwd so a generation that writes a file writes it somewhere
        # disposable rather than into the project or the cache directory.
        with tempfile.TemporaryDirectory(prefix="gpuhive-nvcc-") as scratch:
            try:
                proc = subprocess.run(
                    command, capture_output=True, text=True,
                    timeout=self.timeout, cwd=scratch,
                )
                log_text = (proc.stdout or "") + (proc.stderr or "")
                ok = proc.returncode == 0 and library_path.is_file()
            except subprocess.TimeoutExpired:
                log_text = f"nvcc exceeded the {self.timeout:.0f}s timeout"
                ok = False
            except Exception as exc:  # pragma: no cover
                log_text = f"nvcc invocation failed: {exc}"
                ok = False
        duration = (time.perf_counter() - started) * 1000.0

        if not ok:
            library_path.unlink(missing_ok=True)
            # The compiler's own message, not just the fact of failure. It is
            # captured either way and reaches the repair prompt, but a human
            # reading the log had no way to see why nvcc refused -- which makes
            # a toolchain problem indistinguishable from a bad generation.
            # Truncated because nvcc's template diagnostics run to thousands of
            # lines and burying the first error is worse than cutting the tail.
            head = "\n".join((log_text or "<no output>").strip().splitlines()[:12])
            log.warning("compilation of %s failed after %.0f ms:\n%s\n(full command: %s)",
                        name, duration, head, " ".join(command))
            return CompileResult(
                ok=False, source_path=str(source_path), log=log_text,
                command=command, duration_ms=duration,
            )

        return CompileResult(
            ok=True,
            library_path=str(library_path),
            source_path=str(source_path),
            sha256=sha256_file(library_path),
            log=log_text,
            command=command,
            duration_ms=duration,
        )

    def syntax_check(self, source: str, name: str) -> CompileResult:
        """Compile to object only.

        Used when a full link is unnecessary -- notably in CI, where the point is
        that generated code *parses and type-checks*, not that it links against a
        driver that is not installed.
        """
        source_path = self.output_dir / f"{name}.check.cu"
        source_path.write_text(source)
        if not nvcc_available():
            return CompileResult(
                ok=False, source_path=str(source_path), skipped=True,
                skip_reason="nvcc not found on PATH",
            )
        command = [
            self.nvcc, "-std=c++17", "-c", "-o", os.devnull, str(source_path)
        ] + self.gencode
        started = time.perf_counter()
        try:
            proc = subprocess.run(command, capture_output=True, text=True,
                                  timeout=self.timeout)
            return CompileResult(
                ok=proc.returncode == 0, source_path=str(source_path),
                log=(proc.stdout or "") + (proc.stderr or ""), command=command,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
        except Exception as exc:
            return CompileResult(
                ok=False, source_path=str(source_path), log=str(exc),
                command=command,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
