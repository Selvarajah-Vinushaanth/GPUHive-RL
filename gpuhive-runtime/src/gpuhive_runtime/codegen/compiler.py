"""
GPUHive JIT Compiler for synthesized orchestration modules.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

from gpuhive_runtime.security.codegate import CodeGateValidator, CodeGateSecurityError
from gpuhive_runtime.log import get_runtime_logger

_log = get_runtime_logger("codegen")


class JITCompileError(RuntimeError):
    pass


class JITCompiler:
    """Compiles synthesized CUDA / C++ modules into shared objects (.so)."""

    def __init__(self, build_dir: Path = None):
        if build_dir is None:
            self.build_dir = Path.home() / ".cache" / "gpuhive" / "jit_builds"
        else:
            self.build_dir = Path(build_dir)
        self.build_dir.mkdir(parents=True, exist_ok=True)

    def compile_source(self, source_code: str, module_name: str) -> Tuple[Path, str]:
        """
        Validates through Gate 2, then compiles source code into a shared library.
        Returns (output_so_path, sha256_checksum).
        """
        # Step 1: Security Gate 2 validation
        is_valid, violations = CodeGateValidator.validate_code(source_code)
        if not is_valid:
            raise CodeGateSecurityError(f"Security Gate 2 rejected synthesized code: {violations}")

        import uuid
        tmp_id = uuid.uuid4().hex[:8]
        src_path = self.build_dir / f"{module_name}_{tmp_id}.cpp"
        so_path = self.build_dir / f"{module_name}.so"
        tmp_so_path = self.build_dir / f"{module_name}_{tmp_id}.tmp.so"

        src_path.write_text(source_code)

        # Step 2: Determine compiler (nvcc if available and CUDA code present, else g++)
        nvcc_bin = shutil.which("nvcc")
        if not nvcc_bin:
            for candidate in ["/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"]:
                if Path(candidate).exists():
                    nvcc_bin = candidate
                    break
        has_nvcc = nvcc_bin is not None

        # Check if source truly requires nvcc (raw kernel launch or CUDA device functions)
        requires_nvcc = (
            ("<<<" in source_code)
            or ("__global__" in source_code)
            or ("__device__" in source_code and "#define __device__" not in source_code)
            or ("cudaMalloc" in source_code and "__has_include" not in source_code)
        )

        cmd = []
        if has_nvcc and requires_nvcc:
            _log.info("[Plane 2 | JIT] Compiling %s with nvcc -> %s", module_name, so_path.name)
            cmd = [
                str(nvcc_bin), "-O3", "--shared", "-Xcompiler", "-fPIC",
                "-std=c++17", "-x", "cu", str(src_path), "-o", str(tmp_so_path)
            ]
        else:
            _log.info("[Plane 2 | JIT] Compiling %s with g++ -O3 -> %s", module_name, so_path.name)
            cmd = [
                "g++", "-O3", "-shared", "-fPIC",
                "-std=c++17", "-pthread", str(src_path), "-o", str(tmp_so_path)
            ]

        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        except subprocess.CalledProcessError as e:
            # If nvcc failed or is missing CUDA headers on CPU machine, fallback to stub g++
            _log.warning("[Plane 2 | JIT] Primary compile failed (%s), falling back to g++ CPU stub", cmd[0])
            fallback_cmd = [
                "g++", "-O3", "-shared", "-fPIC", "-std=c++17",
                "-D__host__=", "-D__device__=",
                str(src_path), "-o", str(tmp_so_path)
            ]
            try:
                res2 = subprocess.run(fallback_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
            except subprocess.CalledProcessError as e2:
                if tmp_so_path.exists():
                    tmp_so_path.unlink(missing_ok=True)
                src_path.unlink(missing_ok=True)
                raise JITCompileError(f"Compilation failed:\n{e.stderr}\nFallback failed:\n{e2.stderr}")

        # Atomic rename to prevent race conditions during concurrent loads
        os.replace(tmp_so_path, so_path)
        try:
            src_path.unlink(missing_ok=True)
        except Exception:
            pass

        # Step 3: Compute SHA-256 seal of binary
        digest = CodeGateValidator.verify_binary_integrity(so_path)
        return so_path, digest
