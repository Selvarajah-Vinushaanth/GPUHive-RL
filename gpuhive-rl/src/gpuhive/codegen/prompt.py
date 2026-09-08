"""Turning a validated decision into a prompt.

The input to code generation is exactly the decision-parameter contract plus the
task's declared kernel signature and merge semantics -- nothing else.  That is
Sec. 3.1's separation stated operationally: "The code generation layer is a pure
function from (configuration, kernel signature) to source code, so the target
LLM, the prompt template or the compilation toolchain can each be swapped without
retraining the agent."

The prompt is built to be *checkable*.  It states the exact entry-point signature,
the exact struct layouts, and the exact partitioning semantics, so that a
generation that ignores them fails to compile rather than producing something
that runs and is wrong.  It also states the security rules the output will be
scanned against, which reduces the rejection rate without weakening the gate --
the gate still runs, and its verdict, not the prompt, is what decides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gpuhive.core import (
    CommPath,
    DecisionParams,
    ExecutionMode,
    KernelClass,
    Merge,
    TaskSpec,
    sha256_text,
)
from gpuhive.codegen.templates import KERNELS, PROLOGUE

SYSTEM_PROMPT = """\
You are a CUDA code generator inside a multi-GPU runtime. You receive one \
validated scheduling decision and emit one CUDA translation unit that carries it \
out exactly.

Absolute rules:
1. Emit ONLY CUDA C++ source. No prose, no markdown fences, no explanation.
2. Implement the decision as given. Never choose devices, shares, chunk counts, \
execution modes or communication paths yourself -- they arrive in gpuhive_config \
and have already been validated against live device state.
3. Every kernel must guard its global index against the extent before \
dereferencing any pointer.
4. Check every CUDA API call with the provided GPUHIVE_CHECK macro.
5. Do not call system(), fopen(), socket(), dlopen(), setenv(), \
cudaDeviceReset(), or any process, filesystem or network API. Do not hard-code \
a device ordinal. The output is scanned and anything containing these is \
rejected before it is compiled.
6. Free every allocation before returning, on the success path and on the \
failure path.
"""


@dataclass
class PromptBuilder:
    """Builds the generation prompt for one (task, decision) pair."""

    include_reference_kernel: bool = True
    include_prologue: bool = True

    def build(self, spec: TaskSpec, params: DecisionParams) -> dict[str, str]:
        """Return ``{"system": ..., "user": ...}``."""
        return {"system": SYSTEM_PROMPT, "user": self._user(spec, params)}

    # ------------------------------------------------------------- sections
    def _user(self, spec: TaskSpec, params: DecisionParams) -> str:
        parts = [
            self._decision_section(params),
            self._task_section(spec),
            self._partition_section(spec, params),
            self._merge_section(spec, params),
            self._comm_section(params),
            self._interface_section(),
        ]
        if self.include_prologue:
            parts.append(
                "The following prologue is prepended to your output automatically. "
                "Do not repeat it; use GPUHIVE_CHECK and gpuhive_partition from it.\n"
                "\n"
                "It is also the ONLY support code available. There are no RAII "
                "wrappers, no stream or event guards, no device-buffer class and "
                "no resource-manager type -- if you use a helper beyond what is "
                "shown below, define it yourself in your output. Referring to one "
                "that does not exist is the most common way a generation fails to "
                "compile, and the compiler reports it as an undefined identifier "
                "rather than as a missing definition.\n"
                "```cuda\n"
                + PROLOGUE.format(config_summary="<injected>", contract_version="<injected>")
                + "\n```"
            )
        if self.include_reference_kernel and spec.kind.value in KERNELS:
            parts.append(
                "A correct single-device kernel for this class is given below. "
                "Use it unchanged; your task is the ORCHESTRATION around it, not "
                "the arithmetic.\n```cuda\n" + KERNELS[spec.kind.value] + "\n```"
            )
        if spec.kernel_source:
            parts.append(
                "The programmer supplied this kernel. Launch it; do not rewrite "
                "its body.\n```cuda\n" + spec.kernel_source + "\n```"
            )
        parts.append(
            "Emit the complete definition of `gpuhive_entry` (and any device "
            "kernels it needs that are not already given). Output raw CUDA only."
        )
        return "\n\n".join(parts)

    def _decision_section(self, params: DecisionParams) -> str:
        shares = ", ".join(
            f"GPU{g}={params.share_of(g):.4f}" for g in params.selected_gpus
        )
        return (
            "## The decision to implement\n"
            f"- participating devices: {params.selected_gpus}\n"
            f"- work shares: {shares}\n"
            f"- execution mode: {params.execution_mode.value}\n"
            f"- chunk count per device: {params.chunk_size}\n"
            f"- thread block size: {params.block_size}\n"
            f"- communication path: {params.comm_path.value}\n"
            f"- contract version: {params.contract_version}\n"
            "These are inputs, not suggestions. The shares arrive at runtime in "
            "`cfg->shares`; do not embed the numeric values above as literals, "
            "because one compiled artefact serves every split ratio of this shape."
        )

    def _task_section(self, spec: TaskSpec) -> str:
        dims = ", ".join(f"{k}={v}" for k, v in spec.dims.items())
        return (
            "## The task\n"
            f"- kernel class: {spec.kind.value}\n"
            f"- extents: {dims}\n"
            f"- element type: {spec.dtype.value} (host buffers arrive as fp32)\n"
            f"- divisible axis: {spec.split_axis or 'none (indivisible)'}\n"
            f"- units along that axis: {spec.split_extent}\n"
            f"- halo: {spec.halo} row(s) each side\n"
            f"- kernel body repetitions: {spec.iterations}\n"
            f"- kernel signature: {spec.kernel_signature}"
        )

    def _partition_section(self, spec: TaskSpec, params: DecisionParams) -> str:
        ranges = (
            params.partition(spec.split_extent)
            if spec.divisible and params.n_devices > 1
            else [(0, spec.split_extent)]
        )
        shown = ", ".join(
            f"GPU{g}:[{lo},{hi})" for g, (lo, hi) in zip(params.selected_gpus, ranges)
        )
        note = ""
        if spec.kind is KernelClass.MATMUL and spec.split_axis == "K":
            note = (
                "\nThis is a K-split: every device computes a FULL-SIZE M x N "
                "partial over its slab of the inner dimension, and every device "
                "therefore needs its own full-size output buffer."
            )
        elif spec.halo:
            note = (
                f"\nEach device additionally needs {spec.halo} boundary row(s) on "
                "each side from its neighbours, and must exchange them once per "
                "step over the chosen communication path."
            )
        return (
            "## Partitioning\n"
            "Call `gpuhive_partition(cfg->shares, cfg->n_devices, "
            "task->split_extent, begins, ends)` to obtain the ranges. Do not "
            "compute them yourself -- the host side slices the same arrays with "
            "the identical rule and a one-element disagreement is a silent wrong "
            "answer.\n"
            f"For this decision it yields: {shown}." + note
        )

    def _merge_section(self, spec: TaskSpec, params: DecisionParams) -> str:
        merge = spec.implied_merge
        if merge.is_reduction:
            how = (
                f"Reduction ({merge.value}). Every device produces a full-size "
                "partial; combine them into a single result."
            )
        else:
            how = (
                "Concatenation. Each device owns a disjoint slice of the output; "
                "over the host-staged path each device should copy its own slice "
                "directly to host memory on its own stream, concurrently, rather "
                "than gathering onto one device first."
            )
        return f"## Merge semantics\n{how}"

    def _comm_section(self, params: DecisionParams) -> str:
        detail = {
            CommPath.NONE: "Single device: no inter-device communication at all.",
            CommPath.NVLINK_P2P: (
                "Peer-to-peer over NVLink. Call cudaDeviceEnablePeerAccess only "
                "between the devices in cfg->devices, and use cudaMemcpyPeer."
            ),
            CommPath.PCIE_P2P: (
                "Peer-to-peer over PCIe. Same API as NVLink; expect lower "
                "bandwidth, so prefer fewer, larger transfers."
            ),
            CommPath.NCCL_COLLECTIVE: (
                "NCCL collective. Build one communicator over exactly "
                "cfg->devices with ncclCommInitAll and use ncclAllReduce or "
                "ncclAllGather according to the merge semantics."
            ),
            CommPath.HOST_STAGED: (
                "Staged through host memory. No peer access, no NCCL: every "
                "transfer goes device -> host -> device or device -> host."
            ),
        }[params.comm_path]
        return f"## Communication\n{detail}"

    def _interface_section(self) -> str:
        return (
            "## Required entry point\n"
            "```c\n"
            "extern \"C\" int gpuhive_entry(const gpuhive_task* task,\n"
            "                             const gpuhive_config* cfg,\n"
            "                             void* const* inputs, int n_inputs,\n"
            "                             void* output, int64_t output_bytes,\n"
            "                             gpuhive_metrics* out);\n"
            "```\n"
            "Return 0 on success, non-zero on failure.\n"
            "\n"
            "Fill `out->per_device_ms` with CUDA-event-timed milliseconds per "
            "participating device (host clocks around asynchronous launches "
            "measure the enqueue, not the work), and `out->bytes_h2d` / "
            "`out->bytes_d2h` / `out->bytes_p2p` with the volumes actually "
            "moved.\n"
            "\n"
            "Fill the phase breakdown as well: `out->compute_ms`, "
            "`out->h2d_ms`, `out->d2h_ms`, `out->merge_ms`, `out->comm_ms` and "
            "`out->total_ms`. Leaving these zero is not neutral -- the runtime "
            "reports whatever is in them, so an unfilled field appears as a "
            "phase that took no time, the breakdown stops summing to the total, "
            "and the cost model cannot be calibrated against the execution. "
            "Charge a concatenating merge to `d2h_ms`, since disjoint bands are "
            "copied and nothing is combined; charge a reducing merge, which does "
            "arithmetic on full-size partials, to `merge_ms`."
        )


def build_prompt(spec: TaskSpec, params: DecisionParams, **kwargs) -> dict[str, str]:
    return PromptBuilder(**kwargs).build(spec, params)


def prompt_hash(prompt: dict[str, str]) -> str:
    """Fingerprint of a prompt, recorded so a generation can be reproduced."""
    return sha256_text(prompt.get("system", "") + "\n---\n" + prompt.get("user", ""))
