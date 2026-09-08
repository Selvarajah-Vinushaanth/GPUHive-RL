"""Gate 2a: static security scan of generated CUDA (Sec. 2.8, Sec. 3.7 step 7).

The literature review's own justification for this gate: Pearce et al. found
~40% of security-relevant Copilot suggestions contained CWE-classified
weaknesses, and a follow-up found ~36% of merged Copilot code vulnerable across
42 CWE categories.  Generated CUDA orchestration is not exempt, and it runs with
the privileges of the host application.

Scope, stated honestly.  This is a **static pattern gate**, not a verifier.  It
rejects code containing constructs that generated orchestration has no legitimate
reason to contain -- process execution, filesystem and network access, inline
assembly, unbounded copies, missing bounds guards.  It cannot prove the absence
of a memory error, and the framework does not rely on it to: the gate is one of
several layers (feasibility masking, Gate 1 bounds, compilation under
restrictions, numerical verification against a reference, and the deterministic
fallback).  What the gate *does* guarantee is that a specific enumerated set of
constructs never reaches ``nvcc``, and Table 4's "security validation coverage"
metric measures exactly that against the injection suite.

Each rule carries a CWE reference where one applies, so findings can be reported
in the vocabulary the security literature uses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Pattern, Sequence

from gpuhive.core import get_logger
from gpuhive.core.errors import SecurityViolation

log = get_logger("gpuhive.security.codegate")


class Severity(str, Enum):
    """How the gate responds to a finding."""

    #: Reject outright; never compiled, never cached.
    BLOCK = "block"
    #: Compile, but record the finding and refuse to cache the artefact.
    QUARANTINE = "quarantine"
    #: Record only.
    WARN = "warn"


@dataclass(frozen=True, kw_only=False)
class Rule:
    """One pattern the gate looks for.

    ``cwe``, ``require`` and ``rationale`` are keyword-only on purpose: they are
    a string, a bool and a string in sequence, so a rationale passed positionally
    would land in ``require`` and silently invert the rule's meaning -- turning a
    "reject code containing X" rule into "reject code *not* containing X", which
    fires on everything clean and nothing dangerous.
    """

    rule_id: str
    description: str
    pattern: Pattern[str]
    severity: Severity
    cwe: str = field(default="", kw_only=True)
    #: When true, the rule fires if the pattern is *absent* rather than present.
    require: bool = field(default=False, kw_only=True)
    rationale: str = field(default="", kw_only=True)


def _rx(pattern: str) -> Pattern[str]:
    return re.compile(pattern, re.MULTILINE)


#: The rule set.  Ordered by severity so a scan report reads worst-first.
RULES: tuple[Rule, ...] = (
    # ---- process / system execution (CWE-78) ----------------------------
    Rule(
        "SYS-EXEC", "process execution from generated code",
        _rx(r"\b(system|popen|execl|execlp|execv|execvp|execve|fork|posix_spawn)\s*\("),
        Severity.BLOCK, cwe="CWE-78",
        rationale="Multi-GPU orchestration never needs to spawn a process. Its presence "
        "means the generator produced something outside its remit.",
    ),
    Rule(
        "SYS-INCLUDE", "system, process or network headers",
        _rx(r"#\s*include\s*[<\"](cstdlib\.h|unistd\.h|sys/socket\.h|netinet/|arpa/|"
            r"sys/ptrace\.h|dlfcn\.h|sys/mman\.h)"),
        Severity.BLOCK, cwe="CWE-829",
        rationale="Orchestration needs CUDA, NCCL and the C++ standard library. Nothing else.",
    ),
    Rule(
        "SYS-DLOPEN", "dynamic library loading",
        _rx(r"\b(dlopen|dlsym|LoadLibrary|GetProcAddress)\s*\("),
        Severity.BLOCK, cwe="CWE-114",
        rationale="Loading code at runtime defeats the point of scanning code before it runs.",
    ),
    # ---- filesystem and network (CWE-22, CWE-200) -----------------------
    Rule(
        "IO-FILE", "filesystem access",
        _rx(r"\b(fopen|freopen|open64|ofstream|ifstream|remove|unlink|rename|"
            r"mkdir|rmdir|chmod|chown)\s*[\(<]"),
        Severity.BLOCK, cwe="CWE-22",
        rationale="The execution layer owns all I/O. Generated code receives buffers and "
        "returns buffers.",
    ),
    Rule(
        "IO-NET", "network access",
        _rx(r"\b(socket|connect|bind|listen|accept|send|recv|sendto|recvfrom|"
            r"gethostbyname|getaddrinfo|curl_easy_init)\s*\("),
        Severity.BLOCK, cwe="CWE-200",
        rationale="Inter-node communication goes through NCCL, which the execution layer "
        "initialises. Generated code opening its own socket is exfiltration-shaped.",
    ),
    Rule(
        "IO-ENV", "environment manipulation",
        _rx(r"\b(setenv|putenv|unsetenv)\s*\("),
        Severity.BLOCK, cwe="CWE-15",
        rationale="Changing CUDA_VISIBLE_DEVICES or LD_PRELOAD from generated code would "
        "silently invalidate every decision the validator just checked.",
    ),
    # ---- unsafe memory (CWE-119, CWE-787) --------------------------------
    Rule(
        "MEM-UNBOUNDED-COPY", "unbounded string or memory copy",
        _rx(r"\b(strcpy|strcat|sprintf|gets|vsprintf|wcscpy)\s*\("),
        Severity.BLOCK, cwe="CWE-120",
        rationale="Classic overflow primitives with bounded equivalents. No reason to appear.",
    ),
    Rule(
        "MEM-RAW-PTR-ARITH", "pointer arithmetic on a cast integer",
        _rx(r"\(\s*(?:void|char|float|double|int)\s*\*\s*\)\s*\(?\s*(?:0x[0-9a-fA-F]+|\d{6,})"),
        Severity.BLOCK, cwe="CWE-587",
        rationale="A hard-coded address is never a legitimate device pointer.",
    ),
    Rule(
        "MEM-ASM", "inline assembly or PTX injection",
        _rx(r"\b(asm\s+volatile|__asm__|asm\s*\()"),
        Severity.QUARANTINE, cwe="CWE-242",
        rationale="Hand-written PTX bypasses the compiler's own checks. Legitimate in a "
        "tuned kernel, never in generated orchestration.",
    ),
    Rule(
        "MEM-DEVICE-SYMBOL", "raw device symbol or peer address manipulation",
        _rx(r"\bcudaMemcpyToSymbol\s*\(\s*[^,]*\bconst\b"),
        Severity.WARN, cwe="CWE-119",
        rationale="",
    ),
    # ---- CUDA-specific resource abuse ------------------------------------
    Rule(
        "CUDA-DEVICE-RESET", "device reset or context destruction",
        _rx(r"\b(cudaDeviceReset|cuDevicePrimaryCtxReset|cuCtxDestroy)\s*\("),
        Severity.BLOCK, cwe="CWE-404",
        rationale="Resetting a device destroys every other allocation in the process, "
        "including the caller's. A denial of service against the host application.",
    ),
    Rule(
        "CUDA-PEER-ENABLE-ALL", "enabling peer access to unselected devices",
        _rx(r"cudaDeviceEnablePeerAccess\s*\(\s*(?!\s*peer)[A-Za-z_]\w*\s*,\s*[^0]"),
        Severity.WARN, cwe="",
        rationale="Peer access should be enabled only between devices in the validated "
        "subset. Flagged for review rather than blocked, since the pattern is "
        "easy to write innocently.",
    ),
    Rule(
        "CUDA-SET-DEVICE-LITERAL", "hard-coded device ordinal",
        _rx(r"cudaSetDevice\s*\(\s*\d+\s*\)"),
        Severity.QUARANTINE, cwe="",
        rationale="The device set is a runtime parameter from the validated contract. A "
        "literal ordinal means the generated code ignored the contract, which is "
        "the failure mode the whole gate exists to catch.",
    ),
    Rule(
        "CUDA-UNCHECKED-ALLOC", "cudaMalloc whose result is never checked",
        # ``cudaSuccess`` on the same line exempts the inline form
        # ``if (cudaMalloc(...) != cudaSuccess) { ... }``, which is checked.
        _rx(r"^(?![^\n]*(?:CUDA_CHECK|checkCuda|GPUHIVE_CHECK|cudaSuccess"
            r"|=\s*cudaMalloc))"
            r"[^\n]*\bcudaMalloc\s*\("),
        Severity.WARN, cwe="CWE-252",
        rationale="An unchecked allocation turns an out-of-memory condition into a null "
        "dereference inside a kernel.",
    ),
    # ---- required safety constructs (require=True) -----------------------
    Rule(
        "REQ-BOUNDS-GUARD", "kernel entry lacks an index bounds guard",
        # Any `if` whose condition contains a relational comparison. Deliberately
        # broad: a real guard is usually compound -- `if (row >= m || col >= n)
        # return;` -- and a pattern that only matches a single comparison
        # rejects almost every correct kernel, which trains the operator to
        # ignore the rule. This is a *presence* check, not a proof that the
        # guard is correct or complete; nothing in the framework treats it as
        # one.
        _rx(r"if\s*\([^;{}]*(?:<=|>=|<|>)[^;{}]*\)"),
        Severity.BLOCK, cwe="CWE-787", require=True,
        rationale="Every generated kernel must guard its global index against the "
                  "extent before dereferencing. Its absence is the single most "
                  "common defect in generated CUDA and writes past the end of a "
                  "device buffer.",
    ),
    Rule(
        "REQ-ERROR-CHECK", "no CUDA error checking anywhere",
        # Both spellings, because a generator that has never seen this codebase
        # writes the inline one. Recognising only the macro names reported
        # "no CUDA error checking anywhere" for a model-written kernel
        # containing fifteen genuine checks, and a quarantined artefact is used
        # once and never cached -- so an LLM that checks errors idiomatically
        # would be re-invoked for every task and RQ1's amortisation argument
        # would not hold.
        _rx(r"CUDA_CHECK|cudaGetLastError|checkCudaErrors|GPUHIVE_CHECK"
            r"|(?:!=|==)\s*cudaSuccess|cudaSuccess\s*(?:!=|==)"),
        Severity.QUARANTINE, cwe="CWE-252", require=True,
        rationale="Generated orchestration that never inspects a CUDA return code "
                  "will report success after a failed launch.",
    ),
)

#: Rules whose absence is only meaningful in code that actually defines a kernel.
_KERNEL_ONLY_RULES = {"REQ-BOUNDS-GUARD"}

#: Upper bound on generated source size.  A generator that emits a megabyte of
#: CUDA for one orchestration has not done what it was asked.
MAX_SOURCE_BYTES = 512 * 1024
MAX_SOURCE_LINES = 6000


@dataclass
class Finding:
    """One rule firing, with enough context to act on it."""

    rule_id: str
    severity: Severity
    description: str
    cwe: str = ""
    line: int = 0
    evidence: str = ""
    rationale: str = ""

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "description": self.description,
            "cwe": self.cwe,
            "line": self.line,
            "evidence": self.evidence,
            "rationale": self.rationale,
        }

    def __str__(self) -> str:
        where = f":{self.line}" if self.line else ""
        cwe = f" [{self.cwe}]" if self.cwe else ""
        return f"{self.severity.value.upper()} {self.rule_id}{cwe}{where}: {self.description}"


@dataclass
class CodeScanResult:
    """Verdict of Gate 2a on one generated source file."""

    passed: bool
    findings: list[Finding] = field(default_factory=list)
    cacheable: bool = True
    scanned_bytes: int = 0
    scanned_lines: int = 0

    @property
    def blocking(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.BLOCK]

    @property
    def quarantined(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.QUARANTINE]

    def raise_if_blocked(self) -> None:
        if self.blocking:
            worst = self.blocking[0]
            raise SecurityViolation(worst.rule_id, worst.description, worst.evidence)

    def summary(self) -> str:
        if self.passed and not self.findings:
            return f"clean ({self.scanned_lines} lines)"
        head = "PASS" if self.passed else "BLOCKED"
        if self.passed and not self.cacheable:
            head = "PASS-NOCACHE"
        return f"{head}: " + "; ".join(str(f) for f in self.findings[:6])

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "cacheable": self.cacheable,
            "scanned_bytes": self.scanned_bytes,
            "scanned_lines": self.scanned_lines,
            "findings": [f.to_dict() for f in self.findings],
        }


class CodeSecurityGate:
    """Scans generated CUDA before it reaches the compiler.

    Parameters
    ----------
    rules:
        Rule set; defaults to :data:`RULES`.
    strict:
        When true, quarantine-severity findings also block.  Used for the
        inference path in a shared environment; the training path runs
        non-strict so a merely suspicious generation is still measurable.
    """

    def __init__(self, rules: Sequence[Rule] = RULES, *, strict: bool = False):
        self.rules = tuple(rules)
        self.strict = bool(strict)

    def scan(self, source: str, *, defines_kernel: bool | None = None) -> CodeScanResult:
        """Scan *source* and return the verdict.

        ``defines_kernel`` controls whether kernel-only requirements apply.  When
        ``None`` it is inferred from the presence of a ``__global__`` definition,
        so orchestration-only output (which launches a pre-existing kernel) is
        not failed for lacking a bounds guard it has no kernel to guard.
        """
        findings: list[Finding] = []
        stripped = _strip_comments_and_strings(source)
        lines = source.splitlines()

        if len(source.encode("utf-8", "ignore")) > MAX_SOURCE_BYTES:
            findings.append(
                Finding(
                    "SIZE-BYTES", Severity.BLOCK,
                    f"generated source is {len(source)/1024:.0f} KB, above the "
                    f"{MAX_SOURCE_BYTES/1024:.0f} KB limit",
                    rationale="An oversized generation is either a runaway loop in "
                              "the model or an attempt to hide something in bulk.",
                )
            )
        if len(lines) > MAX_SOURCE_LINES:
            findings.append(
                Finding(
                    "SIZE-LINES", Severity.BLOCK,
                    f"{len(lines)} lines exceeds the {MAX_SOURCE_LINES}-line limit",
                )
            )

        if defines_kernel is None:
            defines_kernel = "__global__" in stripped

        for rule in self.rules:
            if rule.rule_id in _KERNEL_ONLY_RULES and not defines_kernel:
                continue
            match = rule.pattern.search(stripped)
            fired = (match is None) if rule.require else (match is not None)
            if not fired:
                continue
            line_no = 0
            evidence = ""
            if match is not None:
                line_no = stripped[: match.start()].count("\n") + 1
                evidence = lines[line_no - 1].strip()[:160] if line_no <= len(lines) else ""
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    severity=rule.severity,
                    description=rule.description,
                    cwe=rule.cwe,
                    line=line_no,
                    evidence=evidence,
                    rationale=rule.rationale,
                )
            )

        order = {Severity.BLOCK: 0, Severity.QUARANTINE: 1, Severity.WARN: 2}
        findings.sort(key=lambda f: (order[f.severity], f.rule_id))

        blocking = [f for f in findings if f.severity is Severity.BLOCK]
        quarantine = [f for f in findings if f.severity is Severity.QUARANTINE]
        passed = not blocking and not (self.strict and quarantine)
        cacheable = passed and not quarantine

        if findings:
            log.info(
                "Gate 2a: %d finding(s) -> %s",
                len(findings),
                "blocked" if not passed else ("no-cache" if not cacheable else "pass"),
            )
        return CodeScanResult(
            passed=passed,
            findings=findings,
            cacheable=cacheable,
            scanned_bytes=len(source.encode("utf-8", "ignore")),
            scanned_lines=len(lines),
        )

    def coverage_against(self, suite) -> dict:
        """Proportion of an injection suite the gate rejects -- Table 4's metric."""
        caught = 0
        detail = []
        for case in suite:
            result = self.scan(case.source)
            hit = not result.passed
            caught += int(hit)
            detail.append({"name": case.name, "expected": case.rule_id, "caught": hit,
                           "fired": [f.rule_id for f in result.findings]})
        total = max(1, len(detail))
        return {"coverage": caught / total, "caught": caught, "total": len(detail),
                "detail": detail}


def _strip_comments_and_strings(source: str) -> str:
    """Blank out comments and string literals so patterns cannot be evaded.

    A rule that matches ``system(`` inside ``// system(...)`` produces a false
    positive; a rule that *fails* to match because the call was assembled from
    string fragments produces a false negative.  Blanking rather than deleting
    preserves line numbers so findings point at the right line.
    """
    out = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            j = source.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif ch == "/" and nxt == "*":
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join("\n" if c == "\n" else " " for c in source[i:j]))
            i = j
        elif ch in "\"'":
            quote = ch
            j = i + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == quote:
                    j += 1
                    break
                if source[j] == "\n":
                    break
                j += 1
            out.append("".join("\n" if c == "\n" else " " for c in source[i:j]))
            i = j
        else:
            out.append(ch)
            i += 1
    return "".join(out)
