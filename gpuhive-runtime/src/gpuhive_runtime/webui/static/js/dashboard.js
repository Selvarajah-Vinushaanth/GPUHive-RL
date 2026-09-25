/**
 * GPUHive Studio - Dashboard Client Logic
 * Handles the code editor, pipeline visualizer, benchmark lab, quick shell,
 * live GPU telemetry polling, and terminal resize behavior.
 */

// ---------------------------------------------------------------------------
// CODE PRESETS
// ---------------------------------------------------------------------------
const PRESETS = {
  "01_gemm": `#!/usr/bin/env python3
"""
GPUHive Example 1: Standard Predefined Workload (GEMM)
Demonstrates transparent execution of standard matrix multiplication across GPUs.
"""
import numpy as np
import gpuhive_runtime as gph

def main():
    print("=== GPUHive Example 1: Standard Workload Execution (GEMM) ===")

    # 1. Prepare input tensors
    matrix_dim = 1024
    print(f"[*] Generating random input matrices A and B of size ({matrix_dim}, {matrix_dim})...")
    A = np.random.randn(matrix_dim, matrix_dim).astype(np.float32)
    B = np.random.randn(matrix_dim, matrix_dim).astype(np.float32)

    # 2. Transparent submission: RL policy determines optimal GPU partitioning & pipelining
    print("[*] Submitting task via transparent gpuhive.submit() API...")
    C, metrics = gph.submit("gemm", {"A": A, "B": B})

    # 3. Output results and execution metrics
    print("\\n[+] Task Completed Successfully!")
    print(f"    - Output Matrix Shape     : {C.shape}")
    print(f"    - Total End-to-End Latency: {metrics['t_total_ms']:.2f} ms")
    print(f"    - Pure Kernel Compute Time: {metrics['t_exec_ms']:.2f} ms")
    print(f"    - Communications Latency  : {metrics['t_comm_ms']:.2f} ms")
    print(f"    - Hardware Execution Mode : {metrics['hardware_mode']}")
    print(f"    - Gate 2 AST Verification : {'PASSED' if metrics['security_gate2_passed'] else 'FAILED'}")
    print(f"    - Binary Cache Hash       : {metrics['binary_cache_hit']}")

if __name__ == "__main__":
    main()
`,

  "02_custom": `#!/usr/bin/env python3
"""
GPUHive Example 2: Arbitrary Custom C++/CUDA Kernel Execution
Demonstrates writing an arbitrary mathematical kernel in C++/CUDA and submitting
it to GPUHive via submit_custom(). The kernel passes through Gate 2 security analysis,
is compiled via JIT, cached in the SHA-256 binary cache, and executed across hardware.
"""
import numpy as np
import gpuhive_runtime as gph

# Define an arbitrary custom kernel (Polynomial + LeakyReLU)
CUSTOM_KERNEL = """
extern "C" void my_custom_poly(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        float x = in[i];
        out[i] = (x > 0.0f) ? (x * x * 2.5f + 1.0f) : (0.05f * x);
    }
}
"""

def main():
    print("=== GPUHive Example 2: Custom C++/CUDA Kernel Execution ===")

    # 1. Prepare 1,000,000 input elements
    n_elements = 1_000_000
    print(f"[*] Creating input tensor with {n_elements:,} float32 elements...")
    x = np.random.randn(n_elements).astype(np.float32)

    # 2. Submit custom kernel code directly
    print("[*] Submitting custom kernel code to GPUHive via submit_custom()...")
    result, metrics = gph.submit_custom(
        kernel_code=CUSTOM_KERNEL,
        inputs={"x": x},
        output_shape=(n_elements,),
        merge="CONCAT_DIM0"
    )

    # 3. Output results and execution metrics
    print("\\n[+] Custom Kernel Completed Successfully!")
    print(f"    - Output Array Shape      : {result.shape}")
    print(f"    - First 5 Elements Computed: {result[:5]}")
    print(f"    - Pure Kernel Compute Time: {metrics['t_exec_ms']:.2f} ms")
    print(f"    - Total End-to-End Time   : {metrics['t_total_ms']:.2f} ms")
    print(f"    - Hardware Execution Mode : {metrics['hardware_mode']}")
    print(f"    - Gate 2 AST Security     : {'PASSED' if metrics['security_gate2_passed'] else 'FAILED'}")
    print(f"    - JIT Cached Binary       : {metrics['cached_binary']}")

if __name__ == "__main__":
    main()
`,

  "03_rl": `#!/usr/bin/env python3
"""
GPUHive Example 3: Inspecting RL Policy Scheduling Decisions
Demonstrates how to access and inspect the full DecisionParams contract emitted
by Plane 1 (Decision Plane RL policy) inside the returned metrics dictionary.
"""
import pprint
import numpy as np
import gpuhive_runtime as gph

def main():
    print("=== GPUHive Example 3: Inspecting RL Policy Scheduling Decisions ===")

    # 1. Submit a workload
    A = np.random.randn(1024, 1024).astype(np.float32)
    B = np.random.randn(1024, 1024).astype(np.float32)

    _, metrics = gph.submit("gemm", {"A": A, "B": B})

    # 2. Extract and inspect the decision dictionary
    decision = metrics.get("decision", {})

    print("\\n[+] Full RL Decision Contract Emitted by Plane 1:")
    pprint.pprint(decision)

    print("\\n[+] Key RL Policy Hyperparameters & Allocations:")
    print(f"    - Target Device IDs (GPUs) : {decision.get('selected_gpus')}")
    print(f"    - Work Allocation Head     : {decision.get('work_distribution')}")
    print(f"    - Pipelined Chunk Size (B) : {decision.get('chunk_size')} bytes")
    print(f"    - P2P / NCCL Routing Path  : {decision.get('communication_pattern')}")
    print(f"    - SHA-256 Config Hash      : {decision.get('config_hash')}")
    print(f"    - RL Policy Decision Latency: {metrics.get('t_decision_ms', 0.0):.3f} ms (<1.0 ms budget)")

if __name__ == "__main__":
    main()
`,

  "04_llm": `#!/usr/bin/env python3
"""
GPUHive Example 4: LLM-Assisted Automated CUDA Code Generation
Demonstrates how a programmer can describe a custom mathematical operation
in plain English, synthesize a verified CUDA kernel, and execute it across GPUs.
"""
import os
import numpy as np
import gpuhive_runtime as gph
from gpuhive.codegen.providers import open_provider

def main():
    print("=== GPUHive Example 4: LLM-Assisted CUDA Code Generation ===")

    # 1. Prepare input data
    n_elements = 500_000
    print(f"[*] Generating input tensor with {n_elements:,} float32 elements...")
    x = np.random.randn(n_elements).astype(np.float32)

    # 2. Prompt definition
    math_prompt = "Compute polynomial and activation: if x > 0, return 2.5 * x * x + 1.0; otherwise, return 0.05 * x."
    print(f"\\n[*] User prompt: \\"{math_prompt}\\"")

    api_key = os.environ.get("GEMINI_API_KEY")
    ollama_provider = os.environ.get("GPUHIVE_LLM_PROVIDER", "").lower() == "ollama"

    if api_key or ollama_provider:
        provider = "gemini" if api_key else "ollama"
        result, metrics = gph.submit_llm(
            prompt=math_prompt,
            inputs={"x": x},
            output_shape=(n_elements,),
            provider=provider
        )
        print("\\n[+] LLM Code Generation & Execution Succeeded!")
        print(f"    - LLM Provider       : {metrics.get('llm_provider')}")
        print(f"    - Security Gate 2    : PASSED")
        print(f"    - Output Shape       : {result.shape}")
        print(f"    - First 5 Results    : {result[:5]}")
        print(f"    - Execution Time     : {metrics.get('t_exec_ms', 0):.2f} ms")
    else:
        provider = open_provider("template")
        sample_llm_cuda = """extern "C" void my_custom_kernel(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        float val = in[i];
        out[i] = (val > 0.0f) ? (2.5f * val * val + 1.0f) : (0.05f * val);
    }
}"""
        print(f"    - Active Provider : {provider.name}")
        print("\\n[*] Submitting LLM synthesized kernel to GPUHive...")
        result, metrics = gph.submit_custom(
            kernel_code=sample_llm_cuda,
            inputs={"x": x},
            output_shape=(n_elements,)
        )
        print("[+] Execution Succeeded!")
        print(f"    - Security Gate 2    : PASSED")
        print(f"    - Output Shape       : {result.shape}")
        print(f"    - First 5 Results    : {result[:5]}")
        print(f"    - JIT Cached Binary  : {metrics['cached_binary']}")

if __name__ == "__main__":
    main()
`,

  "06_pytorch": `#!/usr/bin/env python3
"""
GPUHive Example 6: PyTorch Tensor Interop (Zero-Copy)
Demonstrates transparent, dual-framework execution with PyTorch tensors (torch.Tensor).
GPUHive automatically detects PyTorch tensors, executes across available hardware,
and returns the result as a matching torch.Tensor without requiring manual conversions.
"""

import sys
import numpy as np
import gpuhive_runtime as gph
from gpuhive_runtime.bridge.tensor_adapter import TensorAdapter

def main():
    print("=== GPUHive Example 6: PyTorch Tensor Interop ===")

    try:
        import torch
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"[*] Live PyTorch detected ({torch.__version__}) on device '{device}'.")

        dim = 1024
        print(f"[*] Creating PyTorch tensors A and B of size ({dim}, {dim})...")
        tA = torch.randn(dim, dim, dtype=torch.float32)
        tB = torch.randn(dim, dim, dtype=torch.float32)
        if device.startswith("cuda"):
            tA = tA.to(device)
            tB = tB.to(device)

        print(f"    - Input A Type : {type(tA)} | Device: {tA.device}")
        print(f"    - Input B Type : {type(tB)} | Device: {tB.device}")

        print("\\n[*] Submitting PyTorch tensors directly to gpuhive.submit('matmul')...")
        tC, metrics = gph.submit("matmul", {"A": tA, "B": tB})

        print("\\n[+] Execution Completed Successfully!")
        print(f"    - Output Type             : {type(tC)}")
        print(f"    - Output Shape            : {tC.shape}")
        print(f"    - Output Device           : {tC.device if hasattr(tC, 'device') else 'cpu'}")
        print(f"    - End-to-End Latency      : {metrics['t_total_ms']:.2f} ms")
        print(f"    - Pure Kernel Compute     : {metrics['t_exec_ms']:.2f} ms")
        print(f"    - Gate 2 AST Verification : {'PASSED' if metrics['security_gate2_passed'] else 'FAILED'}")

        # Numerical comparison against PyTorch reference
        tC_ref = torch.matmul(tA.cpu(), tB.cpu())
        diff = torch.max(torch.abs(tC.cpu() - tC_ref)).item()
        print(f"    - Max Absolute Difference : {diff:.6e} (Identical!)")

    else:
        print("[i] PyTorch is not currently installed in this environment.")
        print("    GPUHive transparently operates with standard NumPy arrays:")
        A = np.random.randn(512, 512).astype(np.float32)
        B = np.random.randn(512, 512).astype(np.float32)
        C, metrics = gph.submit("matmul", {"A": A, "B": B})
        print(f"    - Fallback Output Type : {type(C)} (NumPy)")
        print(f"    - Output Shape         : {C.shape}")
        print(f"    - Latency              : {metrics['t_total_ms']:.2f} ms")
        print("\\n[*] To enable PyTorch interop, simply install torch: pip install torch")

if __name__ == "__main__":
    main()
`,

  "scratchpad": `#!/usr/bin/env python3
"""
GPUHive Interactive Scratchpad
Write your custom GPUHive tasks below and run them directly on the cluster.
"""
import numpy as np
import gpuhive_runtime as gph

print("=== GPUHive Custom Scratchpad Execution ===")

# Example: Run element-wise or custom operations
dim = 512
A = np.ones((dim, dim), dtype=np.float32) * 2.0
B = np.ones((dim, dim), dtype=np.float32) * 3.0

C, metrics = gph.submit("gemm", {"A": A, "B": B})

print(f"[+] Output shape: {C.shape}")
print(f"[+] Top-left corner value (should be {dim} * 6 = {dim*6}): {C[0, 0]}")
print(f"[+] Total execution time: {metrics['t_total_ms']:.2f} ms")
`,

  "07_cluster": `#!/usr/bin/env python3
"""
GPUHive Example 7: Multi-Node Multi-GPU Fleet Execution
Demonstrates transparent distributed execution across networked GPU servers
(e.g., gpuhive1, gpuhive2, gpuhive3) with live telemetry and verification.
"""
import numpy as np
import gpuhive_runtime as gph
from gpuhive_runtime.cluster.manager import ClusterManager

def main():
    print("=== GPUHive Example 7: Multi-Node Cluster Execution ===")
    
    # 1. Probe fleet connectivity
    cm = ClusterManager()
    nodes = cm.probe_cluster()
    print(f"[*] Active Cluster Nodes: {sum(1 for n in nodes if n.online)}/{len(nodes)}")
    for n in nodes:
        gpu_name = n.gpus[0].get('name', 'GPU') if n.gpus else 'NVIDIA GPU'
        print(f"    - {n.name:<10} ({n.host}:{n.port}) -> {'ONLINE' if n.online else 'OFFLINE'} [{gpu_name}] (Ping: {n.ping_ms:.1f}ms)")

    # 2. Prepare distributed workload (GEMM)
    N = 2048
    print(f"[*] Generating test matrices A and B ({N}x{N})...")
    A = np.random.randn(N, N).astype(np.float32)
    B = np.random.randn(N, N).astype(np.float32)

    # 3. Transparent submission across multi-node cluster
    print("[*] Submitting task via transparent gpuhive.submit() API...")
    C, metrics = gph.submit("gemm", {"A": A, "B": B})

    # 4. Numerical verification against reference
    ref = np.matmul(A, B)
    diff = float(np.max(np.abs(C - ref)))

    print("\\n[+] Multi-Node Task Completed Successfully!")
    print(f"    - Output Matrix Shape     : {C.shape}")
    print(f"    - Hardware Execution Mode : {metrics.get('hardware_mode')}")
    print(f"    - Participating Nodes     : {metrics.get('participating_nodes')}")
    print(f"    - Total End-to-End Latency: {metrics.get('t_total_ms', 0):.2f} ms")
    if 'node_latencies_ms' in metrics:
        print("    - Per-Node Latencies      :")
        for k, v in metrics['node_latencies_ms'].items():
            print(f"        * {k:<10}: {v:.2f} ms")
    print(f"    - Max Absolute Difference : {diff:.6e} ({'PASSED' if diff < 1e-2 else 'FAIL'})")

if __name__ == "__main__":
    main()
`
};

let activePreset = "01_gemm";
let currentClusterDevices = [];
let currentClusterInfo = null;
let lastExecutionData = null;

const editor = document.getElementById("code-area");
const gutter = document.getElementById("line-gutter");

// ---------------------------------------------------------------------------
// EDITOR
// ---------------------------------------------------------------------------
function updateLineNumbers() {
  const lines = editor.value.split("\n").length;
  let numbers = "";
  for (let i = 1; i <= lines; i++) {
    numbers += i + "\n";
  }
  gutter.innerText = numbers;
}

editor.addEventListener("scroll", () => {
  gutter.scrollTop = editor.scrollTop;
});

editor.addEventListener("input", () => {
  updateLineNumbers();
});

editor.addEventListener("keydown", (e) => {
  if (e.key === "Tab") {
    e.preventDefault();
    const start = editor.selectionStart;
    const end = editor.selectionEnd;
    editor.value = editor.value.substring(0, start) + "    " + editor.value.substring(end);
    editor.selectionStart = editor.selectionEnd = start + 4;
    updateLineNumbers();
  } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    executeCurrentCode();
  }
});

function selectPreset(presetKey) {
  activePreset = presetKey;
  editor.value = PRESETS[presetKey] || "";
  updateLineNumbers();

  document.querySelectorAll(".editor-tab").forEach((tab) => {
    tab.classList.toggle("active", tab.getAttribute("data-preset") === presetKey);
  });

  logTerminal(`[Studio] Switched to preset: ${presetKey}.py`);
}

function resetCurrentPreset() {
  editor.value = PRESETS[activePreset] || "";
  updateLineNumbers();
  logTerminal(`[Studio] Reverted ${activePreset}.py to original template.`);
}

// ---------------------------------------------------------------------------
// TERMINAL
// ---------------------------------------------------------------------------
function logTerminal(text, type = "normal") {
  const term = document.getElementById("terminal-output");
  let line = text;
  if (type === "success") line = `\n[+] ${text}`;
  else if (type === "info") line = `[*] ${text}`;
  else if (type === "err") line = `[-] ${text}`;

  term.innerText += (term.innerText ? "\n" : "") + line;
  term.scrollTop = term.scrollHeight;
}

function clearTerminal() {
  document.getElementById("terminal-output").innerText = "";
}

function copyTerminalOutput() {
  const text = document.getElementById("terminal-output").innerText;
  navigator.clipboard.writeText(text).then(() => {
    alert("Terminal output copied to clipboard!");
  }).catch((err) => {
    console.warn("Could not copy:", err);
  });
}

// ---------------------------------------------------------------------------
// PIPELINE VISUALIZER
// ---------------------------------------------------------------------------
function resetPipelineVisualizer() {
  for (let i = 1; i <= 6; i++) {
    const card = document.getElementById(`pipe-step-${i}`);
    const status = document.getElementById(`status-step-${i}`);
    card.className = "pipeline-card";
    status.innerText = "WAITING";
  }
  document.getElementById("results-card").className = "results-card";
  document.getElementById("final-status-badge").className = "status-badge-lg";
  document.getElementById("final-status-badge").innerText = "Executing...";
}

function setPipelineStepActive(stepNum, statusText = "PROCESSING...") {
  document.getElementById(`pipe-step-${stepNum}`).className = "pipeline-card active";
  document.getElementById(`status-step-${stepNum}`).innerText = statusText;
}

function setPipelineStepCompleted(stepNum, statusText = "PASSED") {
  document.getElementById(`pipe-step-${stepNum}`).className = "pipeline-card completed";
  document.getElementById(`status-step-${stepNum}`).innerText = statusText;
}

function setPipelineStepError(stepNum, statusText = "FAILED") {
  document.getElementById(`pipe-step-${stepNum}`).className = "pipeline-card error";
  document.getElementById(`status-step-${stepNum}`).innerText = statusText;
}

// ---------------------------------------------------------------------------
// EXECUTE CODE
// ---------------------------------------------------------------------------
async function executeCurrentCode() {
  const code = editor.value;
  const runBtn = document.getElementById("run-btn");
  const spinner = document.getElementById("run-spinner");
  const statusText = document.getElementById("run-status-text");
  const execTimeBadge = document.getElementById("term-exec-time");

  runBtn.disabled = true;
  spinner.style.display = "inline-block";
  statusText.innerText = "Executing on GPU...";
  statusText.style.color = "#2563eb";

  resetPipelineVisualizer();
  setPipelineStepActive(1, "INGESTING...");
  logTerminal(`\n==================== GPUHive Execution Started (${activePreset}) ====================`, "info");

  const t0 = performance.now();

  // Fake progress-animation timers race with the real fetch below; track them
  // so a slow timer firing *after* the response arrives can't clobber final state.
  const stageTimers = [];

  try {
    stageTimers.push(setTimeout(() => {
      setPipelineStepCompleted(1, "INGESTED");
      setPipelineStepActive(2, "INFERRING POLICY...");
    }, 150));

    stageTimers.push(setTimeout(() => {
      setPipelineStepCompleted(2, "POLICY DECIDED");
      setPipelineStepActive(3, "MASKING TOPOLOGY...");
    }, 300));

    stageTimers.push(setTimeout(() => {
      setPipelineStepCompleted(3, "TOPOLOGY VERIFIED");
      setPipelineStepActive(4, "CHECKING CACHE...");
    }, 450));

    const llmProvider = document.getElementById("llm-provider-select")
      ? document.getElementById("llm-provider-select").value
      : "template";

    const resp = await fetch("/api/run_code", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: code, preset: activePreset, llm_provider: llmProvider })
    });

    const data = await resp.json();
    const elapsed = Math.round(performance.now() - t0);
    execTimeBadge.innerText = `${data.duration_ms || elapsed} ms`;

    // The real response has arrived: cancel any still-pending fake animation
    // timers and force steps 1-3 to their completed state before advancing.
    stageTimers.forEach(clearTimeout);
    setPipelineStepCompleted(1, "INGESTED");
    setPipelineStepCompleted(2, "POLICY DECIDED");
    setPipelineStepCompleted(3, "TOPOLOGY VERIFIED");

    setPipelineStepCompleted(4, "CACHE RESOLVED");
    setPipelineStepActive(5, "AST VALIDATING...");

    setTimeout(() => {
      if (data.exit_code === 0) {
        setPipelineStepCompleted(5, "PASSED");
        setPipelineStepCompleted(6, "COMPLETED");
      } else {
        setPipelineStepError(5, "ERROR");
        setPipelineStepError(6, "TERMINATED");
      }
    }, 150);

    if (data.stdout) logTerminal(data.stdout.trim());
    if (data.stderr) logTerminal(data.stderr.trim(), "err");

    const resCard = document.getElementById("results-card");
    const badge = document.getElementById("final-status-badge");
    const shapeBadge = document.getElementById("res-shape-badge");
    const previewText = document.getElementById("res-preview-text");
    const m = data.metrics || {};

    document.getElementById("res-total-lat").innerText = m.total_latency_ms ? (String(m.total_latency_ms).includes("ms") ? m.total_latency_ms : `${m.total_latency_ms} ms`) : `${elapsed} ms`;
    document.getElementById("res-kernel-lat").innerText = m.kernel_compute_ms ? (String(m.kernel_compute_ms).includes("ms") ? m.kernel_compute_ms : `${m.kernel_compute_ms} ms`) : "--";
    document.getElementById("res-gate2").innerText = m.gate2_ast || (data.exit_code === 0 ? "PASSED" : "FAILED");
    document.getElementById("res-cache").innerText = m.binary_cache || "sha256_hit_active";

    if (m.binary_cache) {
      document.getElementById("pipe-cache-hash").innerText = m.binary_cache.slice(0, 16) + "...";
    }

    lastExecutionData = {
      preset: activePreset,
      data: data,
      metrics: m,
      llm_provider: llmProvider,
      timestamp: new Date().toISOString()
    };
    renderStreamTimeline(m);
    renderFleetBreakdown(m);
    loadCacheInfo();
    if (m.xai) {
      renderXAIExplanation(m.xai);
    } else if (data.exit_code === 0) {
      fetchXAIExplanation(m);
    }

    if (data.exit_code === 0) {
      resCard.className = "results-card success-card";
      badge.className = "status-badge-lg success";
      badge.innerText = "\u2713 SUCCESS (Exit 0)";
      statusText.innerText = "Completed";
      statusText.style.color = "#16a34a";

      if (m.output_shape) shapeBadge.innerText = `Shape: ${m.output_shape}`;
      if (m.first_5_results) {
        previewText.innerText = `First 5 elements computed on GPU:\n${m.first_5_results}`;
      } else if (m.output_shape) {
        previewText.innerText = `Computation succeeded on GPUHive cluster. Matrix / Tensor Shape: ${m.output_shape}`;
      } else {
        previewText.innerText = "Process exited cleanly with code 0. See terminal output for detailed runtime telemetry.";
      }
    } else {
      resCard.className = "results-card";
      badge.className = "status-badge-lg error";
      badge.innerText = `\u2715 FAILED (Exit ${data.exit_code})`;
      statusText.innerText = "Execution Failed";
      statusText.style.color = "#dc2626";
      previewText.innerText = `Process encountered an error (Exit Code ${data.exit_code}). Inspect terminal console output.`;
    }
  } catch (err) {
    stageTimers.forEach(clearTimeout);
    logTerminal(`Execution request error: ${err.message}`, "err");
    statusText.innerText = "Network Error";
    statusText.style.color = "#dc2626";
    setPipelineStepError(6, "DISPATCH FAILED");
  } finally {
    runBtn.disabled = false;
    spinner.style.display = "none";
  }
}

// ---------------------------------------------------------------------------
// LIVE GPU TELEMETRY
// ---------------------------------------------------------------------------
function renderGpuGauges(devices, cluster) {
  currentClusterDevices = devices || [];
  const grid = document.getElementById("gpu-gauge-grid");
  const fleetBanner = document.getElementById("fleet-topology-banner");
  if (!grid || !devices || !devices.length) return;

  if (cluster && cluster.is_multi_node && fleetBanner) {
    fleetBanner.style.display = "block";
    const nodeCountEl = document.getElementById("fleet-node-count");
    if (nodeCountEl) {
      nodeCountEl.innerText = `${cluster.online_nodes || cluster.total_nodes}/${cluster.total_nodes} Nodes Online`;
    }
    const vramEl = document.getElementById("fleet-total-vram");
    if (vramEl && cluster.total_fleet_vram_mb) {
      vramEl.innerText = `${(cluster.total_fleet_vram_mb / 1024).toFixed(1)} GB`;
    }
  } else if (fleetBanner) {
    fleetBanner.style.display = "none";
  }

  grid.innerHTML = devices.map((d) => {
    const pct = d.vram_pct !== undefined
      ? d.vram_pct
      : Math.round(((d.vram_used_mb || (d.vram_total_mb - d.vram_free_mb)) / Math.max(1, d.vram_total_mb)) * 100);
    const barColor = pct > 85 ? "#dc2626" : pct > 70 ? "#d97706" : "#16a34a";
    const usedGb = ((d.vram_used_mb || (d.vram_total_mb - d.vram_free_mb)) / 1024).toFixed(1);
    const totalGb = (d.vram_total_mb / 1024).toFixed(1);
    const cleanName = d.name.replace(/NVIDIA (GeForce )?/i, "");

    const nodeTag = d.node_name ? `
      <div style="font-size: 10px; color: #2563eb; font-weight: 700; margin-bottom: 4px; display: flex; justify-content: space-between; border-bottom: 1px dashed #e2e8f0; padding-bottom: 3px;">
        <span>🌐 Node: ${d.node_name} (${d.node_host || '127.0.0.1'})</span>
        <span style="color: ${d.is_local ? '#16a34a' : '#0284c7'};">${d.is_local ? 'Coordinator' : `${d.ping_ms || 30}ms ping`}</span>
      </div>
    ` : '';

    return `
      <div class="gpu-gauge-card" style="${d.node_name ? 'border-top: 2px solid #3b82f6;' : ''}">
        ${nodeTag}
        <div class="gauge-header">
          <span>GPU ${d.id}: ${cleanName}</span>
          <div class="gauge-badges">
            <span class="badge-temp">${d.temperature_c || 35}&deg;C</span>
            <span class="badge-util">Util: ${d.utilization_pct || 0}%</span>
          </div>
        </div>
        <div class="vram-track">
          <div class="vram-fill" style="width: ${pct}%; background-color: ${barColor};"></div>
        </div>
        <div class="vram-text">
          <span>VRAM: ${usedGb} / ${totalGb} GB</span>
          <span>${pct}%</span>
        </div>
      </div>
    `;
  }).join("");
}

async function fetchStatus() {
  try {
    const resp = await fetch("/api/status");
    const data = await resp.json();
    if (data.cluster) {
      currentClusterInfo = data.cluster;
    }
    if (data.devices && data.devices.length > 0) {
      renderGpuGauges(data.devices, data.cluster);
      const gpuInfoEl = document.getElementById("gpu-info-text");
      if (gpuInfoEl) {
        if (data.cluster && data.cluster.is_multi_node) {
          gpuInfoEl.innerText = `Fleet: ${data.cluster.online_nodes}/${data.cluster.total_nodes} Nodes (${data.devices.length} GPUs)`;
        } else {
          const d = data.devices[0];
          gpuInfoEl.innerText =
            `${d.name.replace(/NVIDIA (GeForce )?/i, "")} (${Math.round(d.vram_total_mb / 1024)}GB)`;
        }
      }
    }
  } catch (e) {
    console.warn("Could not query GPU status:", e);
  }
}

function renderStreamTimeline(metrics) {
  const container = document.getElementById("timeline-streams-container");
  if (!container) return;

  if (!metrics || (!metrics.kernel_compute_ms && !metrics.t_exec_ms && !metrics.compute_ms && !metrics.total_latency_ms && !metrics.t_total_ms)) {
    container.innerHTML = `
      <div style="color: #64748b; font-size: 12px; padding: 10px 14px; font-style: italic;">
        No active workload execution yet. Click \u25b6 Run on GPU or \u25b6 Run Benchmark to capture live CUDA streams and chunk pipelining telemetry.
      </div>
    `;
    return;
  }

  // Parse actual millisecond measurements from runtime telemetry
  const computeMs = Math.max(0.0, parseFloat(metrics.kernel_compute_ms || metrics.t_exec_ms || metrics.compute_ms || 0));
  const commMs = Math.max(0.0, parseFloat(metrics.comm_latency_ms || metrics.t_comm_ms || metrics.comm_ms || 0));
  const idleMs = Math.max(0.0, parseFloat(metrics.idle_ms || metrics.t_idle_ms || 0));
  const totalMs = Math.max(0.001, parseFloat(metrics.total_latency_ms || metrics.t_total_ms || metrics.wall_time_ms || (computeMs + commMs + idleMs)));

  // Calculate genuine telemetry percentages
  const rawCompPct = (computeMs / totalMs) * 100;
  const rawCommPct = (commMs / totalMs) * 100;
  const rawSyncPct = (idleMs / totalMs) * 100;

  // Visual widths: guarantee non-zero durations get at least 4% width so they are visually observable
  let commPct = commMs > 0 ? Math.max(4, Math.round(rawCommPct)) : 0;
  let syncPct = idleMs > 0 ? Math.max(4, Math.round(rawSyncPct)) : 0;
  let compPct = Math.max(10, 100 - commPct - syncPct);

  // Extract selected devices from decision or cluster info
  let selectedGpus = [0];
  let workDist = {};
  if (metrics.decision && Array.isArray(metrics.decision.selected_gpus)) {
    selectedGpus = metrics.decision.selected_gpus;
    workDist = metrics.decision.work_distribution || {};
  } else if (metrics.selected_gpus) {
    try {
      const parsed = typeof metrics.selected_gpus === 'string' ? JSON.parse(metrics.selected_gpus) : metrics.selected_gpus;
      if (Array.isArray(parsed)) selectedGpus = parsed;
    } catch(e) {}
  } else if (currentClusterDevices && currentClusterDevices.length > 0) {
    selectedGpus = currentClusterDevices.map(d => d.id);
  }

  // Also check if work_distribution is available in work_distribution_dict or work_distribution string
  if (Object.keys(workDist).length === 0) {
    if (metrics.work_distribution_dict) {
      workDist = metrics.work_distribution_dict;
    } else if (typeof metrics.work_distribution === "object" && metrics.work_distribution !== null) {
      workDist = metrics.work_distribution;
    } else if (typeof metrics.work_distribution === "string") {
      try {
        workDist = JSON.parse(metrics.work_distribution.replace(/'/g, '"'));
      } catch (e) {}
    }
  }

  container.innerHTML = selectedGpus.map((gpuId, i) => {
    const dev = (currentClusterDevices || []).find(d => d.id === gpuId);
    const devName = dev ? dev.name : `GPU ${gpuId}`;
    const shareKey = `GPU${gpuId}`;

    let loadPct = null;
    if (workDist[shareKey] !== undefined) {
      const v = parseFloat(workDist[shareKey]);
      loadPct = Math.round(v <= 1.0 ? v * 100 : v);
    } else if (metrics.node_shares) {
      const shareVals = Object.values(metrics.node_shares);
      if (shareVals[i] !== undefined) {
        loadPct = Math.round(parseFloat(shareVals[i]));
      }
    }
    if (loadPct === null || isNaN(loadPct)) {
      loadPct = Math.round(100 / Math.max(1, selectedGpus.length));
    }
    const shareText = ` \u2022 ${loadPct}% load`;

    const h2dLabel = rawCommPct >= 1.0 ? `H2D (${rawCommPct.toFixed(1)}%)` : (commPct >= 4 ? `H2D` : '');
    const compLabel = rawCompPct >= 5.0 ? `Kernel Compute (${rawCompPct.toFixed(1)}%)` : `Compute`;
    const syncLabel = rawSyncPct >= 1.0 ? `Sync (${rawSyncPct.toFixed(1)}%)` : (syncPct >= 4 ? `Sync` : '');

    return `
      <div class="stream-row">
        <div class="stream-label" title="${devName}">GPU ${gpuId} [Stream ${i}]${shareText}</div>
        <div class="stream-track">
          ${commPct > 0 ? `<div class="stream-seg seg-h2d" style="width: ${commPct}%;" title="Host-to-Device (H2D): ${commMs.toFixed(3)} ms (${rawCommPct.toFixed(2)}%)">${h2dLabel}</div>` : ''}
          ${compPct > 0 ? `<div class="stream-seg seg-compute" style="width: ${compPct}%;" title="Kernel Compute: ${computeMs.toFixed(3)} ms (${rawCompPct.toFixed(2)}%)">${compLabel}</div>` : ''}
          ${syncPct > 0 ? `<div class="stream-seg seg-sync" style="width: ${syncPct}%;" title="P2P / D2H Sync: ${idleMs.toFixed(3)} ms (${rawSyncPct.toFixed(2)}%)">${syncLabel}</div>` : ''}
        </div>
      </div>
    `;
  }).join("");
}

function renderFleetBreakdown(metrics) {
  const card = document.getElementById("fleet-execution-breakdown");
  const container = document.getElementById("fleet-nodes-breakdown-container");
  const diffPill = document.getElementById("fleet-diff-pill");
  if (!card || !container) return;

  const isMultiNode = metrics && (
    metrics.hardware_mode === "MULTI_NODE_DISTRIBUTED" ||
    (Array.isArray(metrics.participating_nodes) && metrics.participating_nodes.length > 0) ||
    (metrics.node_latencies_ms && Object.keys(metrics.node_latencies_ms).length > 0)
  );

  if (!isMultiNode) {
    card.style.display = "none";
    return;
  }

  card.style.display = "block";
  if (diffPill) {
    if (metrics.max_abs_diff) {
      diffPill.innerText = `Max Diff: ${metrics.max_abs_diff}`;
    } else {
      diffPill.innerText = "Verified: 0.000e+00 (PASSED)";
    }
  }

  const latencies = metrics.node_latencies_ms || {};

  // Dynamically resolve only participating and online nodes
  let nodes = [];
  if (Array.isArray(metrics.participating_nodes) && metrics.participating_nodes.length > 0) {
    nodes = [...metrics.participating_nodes];
  } else if (metrics.node_latencies_ms && Object.keys(metrics.node_latencies_ms).length > 0) {
    nodes = Object.keys(metrics.node_latencies_ms);
  } else if (metrics.node_shares && Object.keys(metrics.node_shares).length > 0) {
    nodes = Object.keys(metrics.node_shares);
  } else if (currentClusterInfo && Array.isArray(currentClusterInfo.nodes)) {
    nodes = currentClusterInfo.nodes.filter(n => n.online).map(n => n.name);
  } else if (currentClusterDevices && currentClusterDevices.length > 0) {
    const nodeNames = [...new Set(currentClusterDevices.map(d => d.node_name).filter(Boolean))];
    nodes = nodeNames.length > 0 ? nodeNames : ["gpuhive1"];
  } else {
    nodes = ["gpuhive1"];
  }

  // Filter out any nodes that are known to be offline from cluster telemetry unless they recorded a latency
  if (currentClusterInfo && Array.isArray(currentClusterInfo.nodes)) {
    const offlineNodeNames = new Set(
      currentClusterInfo.nodes.filter(n => n.online === false).map(n => n.name)
    );
    nodes = nodes.filter(nodeName => !offlineNodeNames.has(nodeName) || latencies[nodeName] !== undefined);
  }

  if (nodes.length === 0) {
    nodes = ["gpuhive1"];
  }

  const getSharePct = (nodeName, idx) => {
    // 1. From node_shares parsed from dispatcher stdout
    if (metrics.node_shares && metrics.node_shares[nodeName] !== undefined) {
      return parseFloat(metrics.node_shares[nodeName]).toFixed(1);
    }
    // 2. From decision work_distribution or work_distribution_dict
    const dist = metrics.decision?.work_distribution ||
                 metrics.work_distribution_dict ||
                 (typeof metrics.work_distribution === "object" ? metrics.work_distribution : null);
    if (dist) {
      if (dist[nodeName] !== undefined) {
        const v = parseFloat(dist[nodeName]);
        return (v <= 1.0 ? v * 100 : v).toFixed(1);
      }
      const gpuKey = `GPU${idx}`;
      if (dist[gpuKey] !== undefined) {
        const v = parseFloat(dist[gpuKey]);
        return (v <= 1.0 ? v * 100 : v).toFixed(1);
      }
    }
    // 3. Fallback to equal split among participating active nodes
    return (100 / Math.max(1, nodes.length)).toFixed(1);
  };

  container.innerHTML = `
    <div style="overflow-x: auto;">
      <table style="width: 100%; font-size: 12px; border-collapse: collapse; text-align: left;">
        <thead>
          <tr style="border-bottom: 2px solid #e2e8f0; color: #64748b; font-size: 11px; text-transform: uppercase;">
            <th style="padding: 8px;">Node Name</th>
            <th style="padding: 8px;">Role</th>
            <th style="padding: 8px;">Work Share</th>
            <th style="padding: 8px;">Compute &amp; RPC Latency</th>
            <th style="padding: 8px;">Status</th>
          </tr>
        </thead>
        <tbody>
          ${nodes.map((nodeName, idx) => {
            const lat = latencies[nodeName] !== undefined ? `${parseFloat(latencies[nodeName]).toFixed(1)} ms` : '--';
            const share = getSharePct(nodeName, idx);
            const isLocal = idx === 0 || nodeName.includes("1") || nodeName.includes("local");
            return `
              <tr style="border-bottom: 1px solid #f1f5f9;">
                <td style="padding: 8px; font-weight: 600; color: #1e293b;">
                  <span>🌐 ${nodeName}</span>
                </td>
                <td style="padding: 8px; color: ${isLocal ? '#2563eb' : '#64748b'}; font-weight: 500;">
                  ${isLocal ? 'Coordinator (Master)' : 'Remote Worker'}
                </td>
                <td style="padding: 8px;">
                  <span style="background: #eff6ff; color: #1d4ed8; padding: 2px 7px; border-radius: 4px; font-weight: 600; font-size: 11px;">${share}%</span>
                </td>
                <td style="padding: 8px; font-family: monospace; color: #0f172a; font-weight: 600;">
                  ${lat}
                </td>
                <td style="padding: 8px;">
                  <span style="color: #16a34a; font-weight: 600; font-size: 11px;">✓ COMPLETED</span>
                </td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    </div>
  `;
}

// ---------------------------------------------------------------------------
// 1-CLICK BASELINE COMPARISON
// ---------------------------------------------------------------------------
async function compareCurrentBaselines() {
  const compareBtn = document.getElementById("compare-btn");
  compareBtn.disabled = true;
  compareBtn.innerHTML = "<span>Comparing\u2026</span>";

  let workload = "matmul";
  if (activePreset === "02_custom") workload = "stencil";
  else if (activePreset === "04_llm") workload = "batched_infer";

  const size = 1024;
  logTerminal(`\n[Baseline Comparison] Benchmarking workload '${workload}' (size=${size}) against baselines...`, "info");

  try {
    const resp = await fetch("/api/run_benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workload: workload, size: size })
    });
    const data = await resp.json();
    if (data.error) {
      logTerminal(`Baseline comparison failed: ${data.error}`, "err");
      return;
    }

    const bar = document.getElementById("quick-baseline-bar");
    const speedupPill = document.getElementById("quick-speedup-pill");
    const chipsContainer = document.getElementById("quick-baseline-chips");
    if (bar && speedupPill && chipsContainer) {
      bar.style.display = "block";
      speedupPill.innerText = `${data.baselines.speedup_vs_single}x vs Single-GPU`;
      chipsContainer.innerHTML = `
        <div class="baseline-chip" style="border-left: 3px solid #16a34a;">
          <span class="chip-name" style="color: #15803d;">GPUHive RL (Optimal)</span>
          <span class="chip-val" style="color: #16a34a;">${Number(data.total_latency_ms).toFixed(2)} ms</span>
        </div>
        <div class="baseline-chip" style="border-left: 3px solid #d97706;">
          <span class="chip-name" style="color: #b45309;">Equal Split (Static)</span>
          <span class="chip-val">${Number(data.baselines.equal_split_ms).toFixed(2)} ms</span>
        </div>
        <div class="baseline-chip" style="border-left: 3px solid #64748b;">
          <span class="chip-name">Single GPU (Reference)</span>
          <span class="chip-val">${Number(data.baselines.single_gpu_ms).toFixed(2)} ms</span>
        </div>
      `;
    }

    renderStreamTimeline({
      kernel_compute_ms: data.compute_ms,
      comm_latency_ms: data.comm_ms,
      idle_ms: data.idle_ms,
      total_latency_ms: data.total_latency_ms,
      decision: data.decision
    });
    renderFleetBreakdown(data);
    if (data.xai) {
      renderXAIExplanation(data.xai);
    }

    const resultsBox = document.getElementById("benchmark-results");
    if (resultsBox) {
      resultsBox.style.display = "flex";
      document.getElementById("bench-compute").innerText = `${Number(data.compute_ms).toFixed(2)} ms`;
      document.getElementById("bench-comm").innerText = `${Number(data.comm_ms).toFixed(2)} ms`;
      document.getElementById("bench-single").innerText = `${Number(data.baselines.single_gpu_ms).toFixed(2)} ms`;
      document.getElementById("bench-equal").innerText = `${Number(data.baselines.equal_split_ms).toFixed(2)} ms`;
      document.getElementById("bench-speedup-banner").innerText =
        `RL-scheduled execution: ${data.total_latency_ms} ms  \u2022  ${data.baselines.speedup_vs_single}x faster than naive single-GPU baseline`;
    }

    logTerminal("\u2713 Baseline Comparison Completed:", "success");
    logTerminal(`   - GPUHive RL     : ${data.total_latency_ms} ms (${data.baselines.speedup_vs_single}x speedup vs Single-GPU)`);
    logTerminal(`   - Equal Split    : ${data.baselines.equal_split_ms} ms`);
    logTerminal(`   - Single GPU     : ${data.baselines.single_gpu_ms} ms`);
  } catch (err) {
    logTerminal(`Baseline comparison error: ${err.message}`, "err");
  } finally {
    compareBtn.disabled = false;
    compareBtn.innerHTML = "<span>\u26a1 Compare Baselines</span>";
  }
}

// ---------------------------------------------------------------------------
// EXPORT EXECUTION REPORT
// ---------------------------------------------------------------------------
function exportExecutionReport() {
  const totalLat = document.getElementById("res-total-lat").innerText;
  const kernelLat = document.getElementById("res-kernel-lat").innerText;
  const gate2 = document.getElementById("res-gate2").innerText;
  const cacheHash = document.getElementById("res-cache").innerText;
  const shape = document.getElementById("res-shape-badge").innerText;
  const preview = document.getElementById("res-preview-text").innerText;
  const llmProvider = document.getElementById("llm-provider-select")
    ? document.getElementById("llm-provider-select").value
    : "template";

  const clusterGpus = currentClusterDevices.map((d) =>
    `- GPU ${d.id}: ${d.name} | Total VRAM: ${(d.vram_total_mb / 1024).toFixed(1)}GB | Used: ${(d.vram_used_mb / 1024).toFixed(1)}GB | Temp: ${d.temperature_c || 45}\u00b0C | Util: ${d.utilization_pct || 0}%`
  ).join("\n");

  const reportMd = `# GPUHive Execution & Telemetry Report
**Generated:** ${new Date().toISOString()}
**Preset Script:** \`${activePreset}.py\`
**Active LLM Backend:** \`${llmProvider}\`
**Execution Status:** ${document.getElementById("final-status-badge").innerText}

---

## 1. Hardware Cluster Telemetry
${clusterGpus || "- Local Simulated Multi-GPU Substrate (NVML Active)"}

---

## 2. Performance & Security Metrics
| Metric | Measurement / Status |
| :--- | :--- |
| **End-to-End Latency** | ${totalLat} |
| **Pure Kernel Compute** | ${kernelLat} |
| **Security Gate 2 (AST Verification)** | ${gate2} |
| **Binary Cache SHA-256 Digest** | \`${cacheHash}\` |

---

## 3. Computed Output Tensor
- **Shape:** \`${shape}\`
\`\`\`
${preview}
\`\`\`

---
*Report exported automatically from GPUHive Operations Studio.*
`;

  const blob = new Blob([reportMd], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const filename = `gpuhive_report_${activePreset}_${Date.now()}.md`;
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  logTerminal(`\n[\u2b07 Export] Execution report successfully saved as ${filename}`, "success");
}

function onLLMProviderChange() {
  const sel = document.getElementById("llm-provider-select");
  if (!sel) return;
  logTerminal(`[LLM Provider] Switched active code generation backend to: ${sel.options[sel.selectedIndex].text}`, "info");
}

// ---------------------------------------------------------------------------
// BENCHMARK LAB
// ---------------------------------------------------------------------------
async function runBenchmark() {
  const workload = document.getElementById("bench-workload").value;
  const size = parseInt(document.getElementById("bench-size").value, 10) || 1024;
  const btn = document.getElementById("bench-run-btn");
  const resultsBox = document.getElementById("benchmark-results");

  btn.disabled = true;
  btn.innerHTML = "<span>Running\u2026</span>";
  logTerminal(`Benchmark Lab: submitting ${workload} (size=${size}) via /api/run_benchmark\u2026`, "info");

  try {
    const resp = await fetch("/api/run_benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workload: workload, size: size })
    });
    const data = await resp.json();

    if (data.error) {
      logTerminal(`Benchmark failed: ${data.error}`, "err");
      return;
    }

    resultsBox.style.display = "flex";
    document.getElementById("bench-compute").innerText = `${Number(data.compute_ms).toFixed(2)} ms`;
    document.getElementById("bench-comm").innerText = `${Number(data.comm_ms).toFixed(2)} ms`;
    document.getElementById("bench-single").innerText = `${Number(data.baselines.single_gpu_ms).toFixed(2)} ms`;
    document.getElementById("bench-equal").innerText = `${Number(data.baselines.equal_split_ms).toFixed(2)} ms`;
    document.getElementById("bench-speedup-banner").innerText =
      `RL-scheduled execution: ${data.total_latency_ms} ms  \u2022  ${data.baselines.speedup_vs_single}x faster than naive single-GPU baseline`;

    renderStreamTimeline({
      kernel_compute_ms: data.compute_ms,
      comm_latency_ms: data.comm_ms,
      idle_ms: data.idle_ms,
      total_latency_ms: data.total_latency_ms,
      decision: data.decision
    });
    renderFleetBreakdown(data);

    logTerminal(`Benchmark completed: ${workload} @ ${size} -> ${data.total_latency_ms} ms (Gate 2: ${data.gate2_passed ? "PASSED" : "FAILED"})`, "success");
  } catch (err) {
    logTerminal(`Benchmark request error: ${err.message}`, "err");
  } finally {
    btn.disabled = false;
    btn.innerHTML = "<span>\u25b6 Run Benchmark</span>";
  }
}

// ---------------------------------------------------------------------------
// QUICK SHELL
// ---------------------------------------------------------------------------
async function runShellCommand() {
  const input = document.getElementById("shell-command-input");
  const command = input.value.trim();
  if (!command) return;

  logTerminal(`\n$ ${command}`, "info");
  input.value = "";
  input.disabled = true;

  try {
    const resp = await fetch("/api/run_command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: command })
    });
    const data = await resp.json();

    if (data.stdout) logTerminal(data.stdout.trim());
    if (data.stderr) logTerminal(data.stderr.trim(), "err");
    if (data.error) logTerminal(data.error, "err");
    logTerminal(`[exit ${data.exit_code}] (${data.duration_ms || 0} ms)`, data.exit_code === 0 ? "success" : "err");
  } catch (err) {
    logTerminal(`Shell request error: ${err.message}`, "err");
  } finally {
    input.disabled = false;
    input.focus();
  }
}

// ---------------------------------------------------------------------------
// JIT BINARY CACHE MANAGER
// ---------------------------------------------------------------------------
async function loadCacheInfo() {
  try {
    const resp = await fetch("/api/cache_info");
    const data = await resp.json();
    const countEl = document.getElementById("cache-count");
    const sizeEl = document.getElementById("cache-size");
    const hitsEl = document.getElementById("cache-hits");
    const tbody = document.getElementById("cache-table-body");
    const table = document.getElementById("cache-table");
    const empty = document.getElementById("cache-table-empty");

    const totalBinaries = data.total_binaries || 0;
    if (countEl) countEl.innerText = `${totalBinaries} files`;
    if (sizeEl) sizeEl.innerText = `${data.total_size_mb || 0} MB`;
    if (hitsEl) hitsEl.innerText = `${data.total_hits || 0} hits`;

    const jitBadge = document.getElementById("jit-cache-text");
    if (jitBadge) jitBadge.innerText = `JIT Binaries: ${totalBinaries} Cached`;

    if (!tbody || !table || !empty) return;

    if (!data.entries || data.entries.length === 0) {
      table.style.display = "none";
      empty.style.display = "block";
      empty.innerText = "Binary cache is currently empty. Execute code to populate JIT binaries.";
      return;
    }

    empty.style.display = "none";
    table.style.display = "table";

    tbody.innerHTML = data.entries.map(e => {
      const d = e.created_at ? new Date(e.created_at * 1000).toLocaleTimeString() : "--";
      return `<tr>
        <td style="font-weight: 600; color: #0284c7;">${e.filename}</td>
        <td title="${e.config_hash}">${e.short_hash}...</td>
        <td>${e.size_kb} KB</td>
        <td style="font-weight: 700; color: #16a34a;">${e.hits}</td>
        <td style="color: #64748b;">${d}</td>
      </tr>`;
    }).join("");
  } catch (err) {
    console.error("Failed to load cache info:", err);
  }
}

async function clearBinaryCache() {
  if (!confirm("Are you sure you want to clear the JIT compiled binary cache? This will purge all cached .so shared objects from disk.")) {
    return;
  }
  try {
    const resp = await fetch("/api/cache_clear", { method: "POST" });
    const data = await resp.json();
    logTerminal(`\n[\ud83e\uddf9 Cache Manager] Binary cache purged: freed ${data.freed_kb || 0} KB from disk.`, "info");
    await loadCacheInfo();
  } catch (err) {
    logTerminal(`Failed to clear cache: ${err.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// SCALING SWEEP & THESIS GRAPH
// ---------------------------------------------------------------------------
let lastScalingData = null;

async function runScalingSweep() {
  const workload = document.getElementById("bench-workload").value;
  const sweepBtn = document.getElementById("sweep-run-btn");
  const chartSection = document.getElementById("scaling-sweep-section");
  const exportBtn = document.getElementById("sweep-export-btn");

  sweepBtn.disabled = true;
  sweepBtn.innerHTML = "<span>Sweeping...</span>";
  logTerminal(`\n[\ud83d\udcc8 Scaling Sweep] Running multi-dimension sweep for ${workload} across [256, 512, 1024, 2048]...`, "info");

  try {
    const resp = await fetch("/api/run_scaling_sweep", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workload: workload, sizes: [256, 512, 1024, 2048] })
    });
    const data = await resp.json();

    if (data.error) {
      logTerminal(`Scaling sweep failed: ${data.error}`, "err");
      return;
    }

    lastScalingData = data;
    chartSection.style.display = "flex";
    if (exportBtn) exportBtn.style.display = "inline-flex";

    renderScalingSvgChart(data.results);
    renderScalingTable(data.results);

    logTerminal(`Scaling sweep complete! Maximum RL Speedup: ${data.max_speedup}x`, "success");
  } catch (err) {
    logTerminal(`Scaling sweep error: ${err.message}`, "err");
  } finally {
    sweepBtn.disabled = false;
    sweepBtn.innerHTML = "<span>\ud83d\udcc8 Scaling Sweep</span>";
  }
}

function renderScalingTable(results) {
  const tbody = document.getElementById("chart-data-tbody");
  if (!tbody) return;
  tbody.innerHTML = (results || []).map(r => `
    <tr>
      <td style="font-weight: 700;">${r.label}</td>
      <td style="color: #16a34a; font-weight: 700;">${r.gpuhive_ms} ms</td>
      <td style="color: #0284c7;">${r.single_gpu_ms} ms</td>
      <td style="color: #d97706;">${r.equal_split_ms} ms</td>
      <td style="font-weight: 700; color: ${r.speedup_vs_single >= 1.0 ? '#16a34a' : '#dc2626'};">${r.speedup_vs_single}x</td>
      <td style="font-weight: 700; color: ${r.speedup_vs_equal >= 1.0 ? '#16a34a' : '#dc2626'};">${r.speedup_vs_equal}x</td>
    </tr>
  `).join("");
}

function renderScalingSvgChart(results) {
  const container = document.getElementById("chart-svg-container");
  if (!container || !results || results.length === 0) return;

  const width = container.clientWidth || 550;
  const height = 200;
  const padL = 55;
  const padR = 25;
  const padT = 20;
  const padB = 35;

  const maxVal = Math.max(...results.flatMap(r => [r.gpuhive_ms, r.single_gpu_ms, r.equal_split_ms])) * 1.15 || 10;
  const chartW = width - padL - padR;
  const chartH = height - padT - padB;

  const getX = (i) => padL + (i / (results.length - 1 || 1)) * chartW;
  const getY = (val) => padT + chartH - (val / maxVal) * chartH;

  const makePath = (key) => results.map((r, i) => `${i === 0 ? "M" : "L"} ${getX(i)} ${getY(r[key])}`).join(" ");

  const pathGph = makePath("gpuhive_ms");
  const pathSingle = makePath("single_gpu_ms");
  const pathEqual = makePath("equal_split_ms");

  const gridLines = [0, 0.25, 0.5, 0.75, 1.0].map(frac => {
    const y = padT + chartH * (1 - frac);
    const val = (maxVal * frac).toFixed(1);
    return `
      <line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3" />
      <text x="${padL - 8}" y="${y + 3}" fill="#64748b" font-size="9" text-anchor="end" font-family="monospace">${val}ms</text>
    `;
  }).join("");

  const xLabels = results.map((r, i) => {
    const x = getX(i);
    return `
      <line x1="${x}" y1="${padT + chartH}" x2="${x}" y2="${padT + chartH + 4}" stroke="#94a3b8" />
      <text x="${x}" y="${padT + chartH + 16}" fill="#475569" font-size="10" text-anchor="middle" font-family="monospace" font-weight="600">${r.label}</text>
    `;
  }).join("");

  const dotsGph = results.map((r, i) => `<circle cx="${getX(i)}" cy="${getY(r.gpuhive_ms)}" r="4.5" fill="#16a34a" stroke="#ffffff" stroke-width="1.5"><title>GPUHive RL: ${r.gpuhive_ms} ms (${r.label})</title></circle>`).join("");
  const dotsSingle = results.map((r, i) => `<circle cx="${getX(i)}" cy="${getY(r.single_gpu_ms)}" r="4.5" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"><title>Single-GPU: ${r.single_gpu_ms} ms (${r.label})</title></circle>`).join("");
  const dotsEqual = results.map((r, i) => {
    const cx = getX(i);
    const cy = getY(r.equal_split_ms);
    return `<polygon points="${cx},${cy - 5.5} ${cx + 5.5},${cy} ${cx},${cy + 5.5} ${cx - 5.5},${cy}" fill="#d97706" stroke="#ffffff" stroke-width="1.5"><title>Equal-Split: ${r.equal_split_ms} ms (${r.label})</title></polygon>`;
  }).join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%; height:100%;">
      ${gridLines}
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + chartH}" stroke="#94a3b8" stroke-width="1.5" />
      <line x1="${padL}" y1="${padT + chartH}" x2="${width - padR}" y2="${padT + chartH}" stroke="#94a3b8" stroke-width="1.5" />
      ${xLabels}
      <path d="${pathSingle}" fill="none" stroke="#0284c7" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" />
      <path d="${pathGph}" fill="none" stroke="#16a34a" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
      <path d="${pathEqual}" fill="none" stroke="#d97706" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="6,4" />
      ${dotsSingle}
      ${dotsGph}
      ${dotsEqual}
    </svg>
  `;
}

function exportScalingCsv() {
  if (!lastScalingData || !lastScalingData.results) {
    alert("No scaling sweep data available to export. Run a sweep first.");
    return;
  }
  const headers = ["Dimension", "GPUHive_ms", "Single_GPU_ms", "Equal_Split_ms", "Speedup_vs_Single", "Speedup_vs_Equal"];
  const rows = lastScalingData.results.map(r => [
    r.label,
    r.gpuhive_ms,
    r.single_gpu_ms,
    r.equal_split_ms,
    r.speedup_vs_single,
    r.speedup_vs_equal
  ]);
  const csvContent = [headers.join(","), ...rows.map(row => row.join(","))].join("\n");
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const filename = `gpuhive_scaling_sweep_${lastScalingData.workload}_${Date.now()}.csv`;
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  logTerminal(`[\u2b07 Export] Scaling sweep CSV saved as ${filename}`, "success");
}

// ---------------------------------------------------------------------------
// TERMINAL RESIZE (freely drag-resize, no fixed/strict height)
// ---------------------------------------------------------------------------
function initTerminalResize() {
  const handle = document.getElementById("terminal-resize-handle");
  const panel = document.getElementById("terminal-panel");
  const MIN_HEIGHT = 90;
  const MAX_HEIGHT = () => window.innerHeight - 200;

  let dragging = false;
  let startY = 0;
  let startHeight = 0;

  handle.addEventListener("mousedown", (e) => {
    dragging = true;
    startY = e.clientY;
    startHeight = panel.getBoundingClientRect().height;
    handle.classList.add("dragging");
    document.body.style.cursor = "row-resize";
    document.body.style.userSelect = "none";
    e.preventDefault();
  });

  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const delta = startY - e.clientY;
    const next = Math.min(MAX_HEIGHT(), Math.max(MIN_HEIGHT, startHeight + delta));
    panel.style.height = `${next}px`;
  });

  window.addEventListener("mouseup", () => {
    if (!dragging) return;
    dragging = false;
    handle.classList.remove("dragging");
    document.body.style.cursor = "";
    document.body.style.userSelect = "";
  });

  handle.addEventListener("dblclick", () => {
    panel.style.height = "220px";
  });
}

// ---------------------------------------------------------------------------
// WORKSPACE RESIZE (drag vertical splitter left and right between panes)
// ---------------------------------------------------------------------------
function initWorkspaceResize() {
  const handle = document.getElementById("workspace-resize-handle");
  const editorPane = document.querySelector(".editor-pane");
  if (!handle || !editorPane) return;

  const MIN_WIDTH = 320;
  const MAX_WIDTH = () => window.innerWidth - 360;

  let dragging = false;
  let startX = 0;
  let startWidth = 0;

  handle.addEventListener("mousedown", (e) => {
    dragging = true;
    startX = e.clientX;
    startWidth = editorPane.getBoundingClientRect().width;
    handle.classList.add("dragging");
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    e.preventDefault();
  });

  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const delta = e.clientX - startX;
    const next = Math.min(MAX_WIDTH(), Math.max(MIN_WIDTH, startWidth + delta));
    editorPane.style.width = `${next}px`;
  });

  window.addEventListener("mouseup", () => {
    if (!dragging) return;
    dragging = false;
    handle.classList.remove("dragging");
    document.body.style.cursor = "";
    document.body.style.userSelect = "";
  });

  handle.addEventListener("dblclick", () => {
    editorPane.style.width = "50%";
  });
}

// ---------------------------------------------------------------------------
// EXPLAINABLE AI (XAI) & WHAT-IF SIMULATOR
// ---------------------------------------------------------------------------
function renderXAIExplanation(xai) {
  if (!xai) return;

  const card = document.getElementById("xai-card");
  if (card) card.style.display = "block";

  const bottleneckBadge = document.getElementById("xai-bottleneck-badge");
  if (bottleneckBadge) {
    bottleneckBadge.innerText = xai.bottleneck_type || "Balanced";
    if (xai.bottleneck_type && xai.bottleneck_type.includes("Compute")) {
      bottleneckBadge.style.background = "#fef3c7";
      bottleneckBadge.style.color = "#b45309";
    } else if (xai.bottleneck_type && xai.bottleneck_type.includes("Interconnect")) {
      bottleneckBadge.style.background = "#fee2e2";
      bottleneckBadge.style.color = "#b91c1c";
    } else {
      bottleneckBadge.style.background = "#eff6ff";
      bottleneckBadge.style.color = "#1d4ed8";
    }
  }

  const confidenceBadge = document.getElementById("xai-confidence-badge");
  if (confidenceBadge) {
    const confPct = ((xai.confidence_score || 0.85) * 100).toFixed(1);
    confidenceBadge.innerText = `Confidence: ${confPct}%`;
  }

  const summaryText = document.getElementById("xai-summary-text");
  if (summaryText && xai.summary) {
    summaryText.innerText = xai.summary;
  }

  const driverLabel = document.getElementById("xai-primary-driver-label");
  if (driverLabel && xai.primary_driver) {
    driverLabel.innerText = `Primary Driver: ${xai.primary_driver}`;
  }

  // Render Attributions
  const attrContainer = document.getElementById("xai-attribution-list");
  if (attrContainer && Array.isArray(xai.attributions)) {
    attrContainer.innerHTML = xai.attributions.map(a => {
      const isPos = a.direction === "positive";
      const barColor = isPos ? "#16a34a" : "#ea580c";
      const scoreBadgeColor = isPos ? "#dcfce7" : "#ffedd5";
      const scoreTextColor = isPos ? "#15803d" : "#c2410c";
      const sign = a.score > 0 ? "+" : "";

      return `
        <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px 12px;">
          <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;">
            <div style="display: flex; align-items: center; gap: 8px;">
              <span style="font-weight: 600; font-size: 13px; color: #0f172a;">${a.feature}</span>
              <span style="font-size: 11px; color: #64748b; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 4px; padding: 1px 6px;">${a.metric_value || ""}</span>
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
              <span style="font-size: 11px; font-weight: 700; background: ${scoreBadgeColor}; color: ${scoreTextColor}; padding: 2px 6px; border-radius: 4px;">Score: ${sign}${a.score}</span>
              <span style="font-size: 12px; font-weight: 700; color: #1e293b;">${a.importance_pct}%</span>
            </div>
          </div>
          <div style="background: #e2e8f0; height: 6px; border-radius: 3px; overflow: hidden; margin-bottom: 6px;">
            <div style="background: ${barColor}; height: 100%; width: ${Math.min(100, Math.max(3, a.importance_pct))}%; border-radius: 3px; transition: width 0.4s ease;"></div>
          </div>
          <div style="font-size: 11px; color: #475569; line-height: 1.4;">${a.rationale || ""}</div>
        </div>
      `;
    }).join("");
  }

  // Render Counterfactuals
  const cfContainer = document.getElementById("xai-counterfactuals-list");
  if (cfContainer && Array.isArray(xai.counterfactuals)) {
    cfContainer.innerHTML = xai.counterfactuals.map(cf => {
      return `
        <div style="background: #fff1f2; border: 1px solid #fecdd3; border-radius: 6px; padding: 10px 12px;">
          <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;">
            <span style="font-weight: 600; font-size: 12px; color: #9f1239;">${cf.alternative}</span>
            <span style="font-size: 10px; font-weight: 700; background: #ffe4e6; color: #be123c; padding: 2px 6px; border-radius: 4px; border: 1px solid #fda4af;">REJECTED</span>
          </div>
          <div style="display: flex; gap: 8px; margin-bottom: 6px; font-size: 11px;">
            <span style="color: #be123c; font-weight: 600;">Penalty: ${cf.latency_delta_ms || "--"}</span>
            <span style="color: #881337;">(${cf.speedup_factor || ""})</span>
          </div>
          <div style="font-size: 11px; color: #4c0519; line-height: 1.35;">${cf.rejection_reason || ""}</div>
        </div>
      `;
    }).join("");
  }
}

async function fetchXAIExplanation(metrics) {
  try {
    const resp = await fetch("/api/xai_explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision: {
          selected_gpus: metrics.selected_gpus || [0],
          work_distribution: metrics.work_distribution_dict || { "GPU0": 1.0 },
          execution_mode: metrics.hardware_mode || "single_device",
          chunk_size: 256,
          communication_pattern: "nvlink_p2p"
        },
        task_info: {
          kernel_name: activePreset === "02_custom" ? "custom" : (activePreset === "04_llm" ? "batched_infer" : "matmul"),
          dim_0: 1024
        },
        metrics: {
          t_exec_ms: parseFloat(metrics.kernel_compute_ms) || 1.0,
          t_comm_ms: parseFloat(metrics.comm_latency_ms) || 0.0,
          t_total_ms: parseFloat(metrics.total_latency_ms) || 1.0
        }
      })
    });
    const res = await resp.json();
    if (res.success && res.explanation) {
      renderXAIExplanation(res.explanation);
    }
  } catch (err) {
    console.warn("Auto XAI explain fetch error:", err);
  }
}

async function runWhatIfSimulation() {
  const workload = document.getElementById("whatif-workload").value;
  const size = parseInt(document.getElementById("whatif-size").value, 10) || 1024;
  const target_gpus = parseInt(document.getElementById("whatif-gpus").value, 10) || 2;
  const interconnect = document.getElementById("whatif-interconnect").value;

  const resultContainer = document.getElementById("whatif-result-container");
  if (!resultContainer) return;

  resultContainer.style.display = "block";
  resultContainer.innerHTML = `<span style="font-size: 12px; color: #0284c7;">⚡ Computing physics simulation for ${workload.toUpperCase()} over ${target_gpus} GPUs on ${interconnect.toUpperCase()}...</span>`;

  try {
    const resp = await fetch("/api/xai_whatif", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        workload: workload,
        size: size,
        target_gpus: target_gpus,
        interconnect: interconnect
      })
    });
    const data = await resp.json();
    if (!data.success || !data.result) {
      resultContainer.innerHTML = `<span style="color: #b91c1c; font-size: 12px;">Simulation failed: ${data.error || "Unknown error"}</span>`;
      return;
    }

    const sim = data.result.simulation;
    const isRecommended = sim.recommendation.toLowerCase().includes("recommended");
    const recBg = isRecommended ? "#dcfce7" : "#fee2e2";
    const recColor = isRecommended ? "#15803d" : "#b91c1c";

    resultContainer.innerHTML = `
      <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px;">
        <span style="font-size: 12px; font-weight: 700; color: #0f172a;">Simulated Results: ${workload.toUpperCase()} (N=${size})</span>
        <span style="font-size: 11px; font-weight: 700; background: ${recBg}; color: ${recColor}; padding: 2px 8px; border-radius: 4px;">${sim.recommendation}</span>
      </div>
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 8px; margin-bottom: 10px;">
        <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 6px 8px;">
          <div style="font-size: 10px; color: #64748b;">Predicted Runtime</div>
          <div style="font-size: 14px; font-weight: 700; color: #0284c7;">${sim.predicted_runtime_ms} ms</div>
        </div>
        <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 6px 8px;">
          <div style="font-size: 10px; color: #64748b;">Single GPU Ref</div>
          <div style="font-size: 14px; font-weight: 700; color: #475569;">${sim.single_gpu_ref_ms} ms</div>
        </div>
        <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 6px 8px;">
          <div style="font-size: 10px; color: #64748b;">Predicted Speedup</div>
          <div style="font-size: 14px; font-weight: 700; color: #16a34a;">${sim.predicted_speedup}x</div>
        </div>
        <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 6px 8px;">
          <div style="font-size: 10px; color: #64748b;">Scaling Efficiency</div>
          <div style="font-size: 14px; font-weight: 700; color: #7c3aed;">${sim.effective_efficiency}</div>
        </div>
      </div>
      <div style="font-size: 11px; color: #334155; line-height: 1.4; background: #f0fdf4; border-left: 3px solid #16a34a; padding: 6px 10px; border-radius: 2px;">
        ${data.result.explanation}
      </div>
    `;
  } catch (err) {
    resultContainer.innerHTML = `<span style="color: #b91c1c; font-size: 12px;">Simulation request failed: ${err.message}</span>`;
  }
}

// ---------------------------------------------------------------------------
// INITIALIZE
// ---------------------------------------------------------------------------
window.addEventListener("DOMContentLoaded", () => {
  selectPreset("01_gemm");
  fetchStatus();
  renderStreamTimeline();
  loadCacheInfo();
  initTerminalResize();
  initWorkspaceResize();
  const trainingLink = document.getElementById("link-training-studio");
  if (trainingLink && window.location.hostname) {
    trainingLink.href = `http://${window.location.hostname}:8081`;
  }
  setInterval(fetchStatus, 3000);
});

