"""
GPUHive Security Gate 2: Code Security & Integrity Validator.

Enforces:
1. Static analysis of synthesized or user-supplied CUDA / C++ orchestration code.
2. Rejection of dangerous syscalls (system, fork, popen, exec, socket, fopen, etc.).
3. Rejection of forbidden system headers.
4. Thread block bounds validation (max threads per block <= 1024).
5. SHA-256 integrity verification of compiled binaries.
"""

import re
import hashlib
from pathlib import Path
from typing import Tuple, List, Optional


class CodeGateSecurityError(RuntimeError):
    """Raised when generated or cached code violates Gate 2 security policies."""
    pass


class CodeGateValidator:
    """Security Gate 2: AST, pattern, and binary integrity verifier."""

    # Disallowed headers that could perform arbitrary system I/O or networking
    FORBIDDEN_HEADERS = [
        "sys/socket.h", "netinet/in.h", "arpa/inet.h", "unistd.h",
        "sys/types.h", "sys/stat.h", "fcntl.h", "cstdlib", "stdlib.h",
        "stdio.h", "fstream", "iostream"
    ]

    # Disallowed function calls and system hooks
    FORBIDDEN_PATTERNS = [
        r"\bsystem\s*\(",
        r"\bfork\s*\(",
        r"\bpopen\s*\(",
        r"\bexec[lv][ep]?\s*\(",
        r"\bsocket\s*\(",
        r"\bconnect\s*\(",
        r"\bbind\s*\(",
        r"\bfopen\s*\(",
        r"\bremove\s*\(",
        r"\bunlink\s*\(",
        r"\bchmod\s*\(",
        r"\basm\b",
        r"\b__asm__\b",
        r"\bmprotect\s*\(",
    ]

    @classmethod
    def validate_code(cls, source_code: str) -> Tuple[bool, List[str]]:
        """
        Statically inspects source code for malicious constructs or out-of-bounds parameters.
        Returns (is_valid, violation_messages).
        """
        violations = []

        # Check forbidden headers
        for header in cls.FORBIDDEN_HEADERS:
            pattern = rf'#\s*include\s*[<"]{re.escape(header)}[>"]'
            if re.search(pattern, source_code):
                violations.append(f"Forbidden header include detected: <{header}>")

        # Check forbidden function calls
        for pat in cls.FORBIDDEN_PATTERNS:
            match = re.search(pat, source_code)
            if match:
                violations.append(f"Forbidden operation/syscall detected matching pattern: {pat}")

        # Check block dimension limits if explicit <<<grid, block>>> launch syntax exists
        dim_matches = re.finditer(r"<<<[^,]+,\s*(?:dim3\s*\(\s*(\d+)\s*,\s*(\d+)|(\d+))\s*>>>", source_code)
        for m in dim_matches:
            if m.group(1) and m.group(2):
                threads = int(m.group(1)) * int(m.group(2))
            elif m.group(3):
                threads = int(m.group(3))
            else:
                threads = 1
            if threads > 1024:
                violations.append(f"CUDA block size exceeds hardware limit of 1024 threads: {threads} threads requested")

        return len(violations) == 0, violations

    @classmethod
    def verify_binary_integrity(cls, binary_path: Path, expected_sha256: Optional[str] = None) -> str:
        """
        Computes SHA-256 checksum of a compiled binary.
        If expected_sha256 is provided, verifies that it matches exactly.
        """
        if not binary_path.exists():
            raise CodeGateSecurityError(f"Binary file does not exist: {binary_path}")

        hasher = hashlib.sha256()
        with open(binary_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()

        if expected_sha256 and digest.lower() != expected_sha256.lower():
            raise CodeGateSecurityError(
                f"Binary integrity check failed for {binary_path}! "
                f"Expected: {expected_sha256}, Actual: {digest}"
            )

        return digest
