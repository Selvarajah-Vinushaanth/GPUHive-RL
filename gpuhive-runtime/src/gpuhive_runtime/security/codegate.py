"""
GPUHive Security Gate 2: Code Security & Integrity Validator.

Enforces:
1. Static analysis of synthesized or user-supplied CUDA / C++ orchestration code
   (with comment/string stripping to prevent both false positives and comment-based evasions).
2. Rejection of dangerous syscalls (system, fork, popen, exec, dlopen, syscall, socket, fopen, etc.).
3. Rejection of forbidden system headers.
4. Thread block bounds validation (1D/2D/3D dim3 and <<<grid, block>>> <= 1024 threads).
5. SHA-256 integrity verification of compiled binaries.
"""

import re
import hashlib
from pathlib import Path
from typing import Tuple, List, Optional


class CodeGateSecurityError(RuntimeError):
    """Raised when generated or cached code violates Gate 2 security policies."""
    pass


def _strip_comments_and_strings(source: str) -> str:
    """Remove C/C++ comments and string/char literals while preserving line structure."""
    out: List[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Block comment
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            out.append(" ")
            continue
        # Preserve #include lines verbatim so header inspection works on original tokens
        if ch == "#" and (not out or out[-1] == "\n"):
            line_end = source.find("\n", i)
            if line_end == -1:
                line_end = n
            line = source[i:line_end]
            if re.match(r"#\s*include\b", line):
                # Strip trailing comments on the #include line only
                line_no_cmt = re.sub(r"//.*$", "", line)
                line_no_cmt = re.sub(r"/\*.*?\*/", "", line_no_cmt)
                out.append(line_no_cmt)
                i = line_end
                continue
        # String literal
        if ch == '"':
            out.append('""')
            i += 1
            while i < n and source[i] != '"':
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            if i < n:
                i += 1
            continue
        # Char literal
        if ch == "'":
            out.append("''")
            i += 1
            while i < n and source[i] != "'":
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            if i < n:
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


class CodeGateValidator:
    """Security Gate 2: static security, bounds, and binary integrity verifier."""

    # Disallowed headers that could perform arbitrary system I/O, networking, or process control
    FORBIDDEN_HEADERS = [
        "sys/socket.h", "netinet/in.h", "arpa/inet.h", "netdb.h",
        "unistd.h", "sys/types.h", "sys/stat.h", "fcntl.h",
        "cstdlib", "stdlib.h", "stdio.h", "cstdio",
        "fstream", "iostream", "filesystem",
        "dlfcn.h", "sys/mman.h", "sys/syscall.h", "spawn.h",
        "sys/ptrace.h", "sys/wait.h", "signal.h", "csignal",
        "process.h", "windows.h",
    ]

    # Disallowed function calls, syscalls, unsafe C string ops, and device resets
    FORBIDDEN_PATTERNS = [
        r"\bsystem\s*\(",
        r"\bfork\s*\(",
        r"\bvfork\s*\(",
        r"\bpopen\s*\(",
        r"\bexec[lv][ep]?\s*\(",
        r"\bposix_spawn[p]?\s*\(",
        r"\bsyscall\s*\(",
        r"\bdlopen\s*\(",
        r"\bdlsym\s*\(",
        r"\bmmap\s*\(",
        r"\bmprotect\s*\(",
        r"\bsocket\s*\(",
        r"\bconnect\s*\(",
        r"\bbind\s*\(",
        r"\blisten\s*\(",
        r"\baccept\s*\(",
        r"\bfopen\s*\(",
        r"\bfreopen\s*\(",
        r"\bopen\s*\(",
        r"\bopenat\s*\(",
        r"\bremove\s*\(",
        r"\bunlink\s*\(",
        r"\brename\s*\(",
        r"\bchmod\s*\(",
        r"\bchown\s*\(",
        r"\bsetenv\s*\(",
        r"\bputenv\s*\(",
        r"\bunsetenv\s*\(",
        r"\bgetenv\s*\(",
        r"\bstrcpy\s*\(",
        r"\bstrcat\s*\(",
        r"\bsprintf\s*\(",
        r"\bgets\s*\(",
        r"\bifstream\b",
        r"\bofstream\b",
        r"\bfstream\b",
        r"\bcudaDeviceReset\s*\(",
        r"\basm\b",
        r"\b__asm__\b",
        r"reinterpret_cast\s*<[^>]*\*>\s*\(\s*0x[0-9a-fA-F]+",
        r"\(\s*(?:const\s+)?(?:void|float|double|int|char|uint\d+_t)\s*\*\s*\)\s*0x[0-9a-fA-F]+",
    ]

    MAX_SOURCE_LINES = 5000

    @classmethod
    def validate_code(cls, source_code: str) -> Tuple[bool, List[str]]:
        """
        Statically inspects source code for malicious constructs or out-of-bounds parameters.
        Returns (is_valid, violation_messages).
        """
        violations: List[str] = []
        if not isinstance(source_code, str) or not source_code.strip():
            return False, ["Empty or non-string source code"]

        if source_code.count("\n") > cls.MAX_SOURCE_LINES:
            violations.append(f"Source exceeds maximum allowed line count ({cls.MAX_SOURCE_LINES})")

        cleaned = _strip_comments_and_strings(source_code)

        # 1. Check forbidden headers (against cleaned code so commented #includes don't false-positive)
        for header in cls.FORBIDDEN_HEADERS:
            pattern = rf'#\s*include\s*[<"]{re.escape(header)}[>"]'
            if re.search(pattern, cleaned):
                violations.append(f"Forbidden header include detected: <{header}>")

        # 2. Check forbidden function calls / syscalls
        for pat in cls.FORBIDDEN_PATTERNS:
            if re.search(pat, cleaned):
                violations.append(f"Forbidden operation/syscall detected matching pattern: {pat}")

        # 3. Check 1D / 2D / 3D block dimension limits in <<<grid, block>>> launches
        dim_matches = re.finditer(
            r"<<<[^,]+,\s*(?:dim3\s*\(\s*(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\s*\)|(\d+))",
            cleaned,
        )
        for m in dim_matches:
            if m.group(1):
                x = int(m.group(1))
                y = int(m.group(2)) if m.group(2) else 1
                z = int(m.group(3)) if m.group(3) else 1
                threads = x * y * z
            elif m.group(4):
                threads = int(m.group(4))
            else:
                threads = 1
            if threads > 1024:
                violations.append(
                    f"CUDA block size exceeds hardware limit of 1024 threads: {threads} threads requested"
                )

        # Also catch explicit `dim3 block(x, y, z)` declarations exceeding 1024 threads
        var_dim_matches = re.finditer(
            r"\bdim3\s+\w*block\w*\s*\(\s*(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\s*\)",
            cleaned,
            flags=re.IGNORECASE,
        )
        for m in var_dim_matches:
            x = int(m.group(1))
            y = int(m.group(2)) if m.group(2) else 1
            z = int(m.group(3)) if m.group(3) else 1
            threads = x * y * z
            if threads > 1024:
                violations.append(
                    f"CUDA dim3 block declaration exceeds hardware limit of 1024 threads: {threads} threads"
                )

        return len(violations) == 0, violations

    @classmethod
    def verify_binary_integrity(
        cls,
        binary_path: Path,
        expected_sha256: Optional[str] = None,
        *,
        require_expected: bool = False,
    ) -> str:
        """
        Computes SHA-256 checksum of a compiled binary.
        If expected_sha256 is provided (or require_expected=True), verifies an exact match.
        """
        if not binary_path.exists():
            raise CodeGateSecurityError(f"Binary file does not exist: {binary_path}")

        if require_expected and (not expected_sha256 or len(expected_sha256) != 64):
            raise CodeGateSecurityError(
                f"Binary integrity check failed for {binary_path}: missing or malformed expected SHA-256 digest"
            )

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
