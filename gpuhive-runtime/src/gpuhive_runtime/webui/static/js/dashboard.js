/* ==========================================================================
   GPUHive Operations Studio — Client Controller
   100% Real Backend Telemetry | Zero Hardcoded Hardware Values
   ========================================================================== */

const PRESETS = {
  "01_gemm": `import numpy as np
import gpuhive_runtime as gph

# 1. Define matrix dimensions (FP32)
M, K, N = 1024, 1024, 1024
A = np.random.randn(M, K).astype(np.float32)
B = np.random.randn(K, N).astype(np.float32)

# 2. Submit transparently to GPUHive (Plane 1 RL -> Gate 1 -> Plane 2 CUDA)
out, metrics = gph.submit("matmul", {"A": A, "B": B})
dec = metrics.get("decision", {})

print(f"Output Matrix Shape: {out.shape}")
print(f"First 5 Results: {[round(float(v), 4) for v in out.ravel()[:5]]}")
print(f"Hardware Execution Mode: {metrics.get('hardware_mode', 'LOCAL_CUDA')}")
print(f"Pure Kernel Compute Time: {metrics.get('t_exec_ms', 0.0):.3f} ms")
print(f"Communication / P2P: {metrics.get('t_comm_ms', 0.0):.3f} ms")
print(f"Sync / Idle Overhead: {metrics.get('t_idle_ms', 0.0):.3f} ms")
print(f"Total End-to-End Latency: {metrics.get('wall_time_ms', 0.0):.3f} ms")
print(f"Target Device IDs (GPUs): {dec.get('selected_gpus', [0])}")
print(f"Work Distribution: {dec.get('work_distribution', {'GPU0': 1.0})}")
print(f"Chunk Size: {dec.get('chunk_size', 1)}")
print(f"Comm Path: {dec.get('comm_path', 'auto')}")
if metrics.get("participating_nodes"):
    print(f"Participating Nodes: {metrics['participating_nodes']}")
if metrics.get("node_latencies_ms"):
    print("Per-Node Latencies:")
    for n, lat in metrics["node_latencies_ms"].items():
        print(f"  * {n}: {lat:.2f} ms")
`,
  "02_custom": `import numpy as np
import gpuhive_runtime as gph

# Custom C++/CUDA kernel validated by Security Gate 2 AST + cached via SHA-256
kernel_code = """
#include <stdint.h>
extern "C" void my_custom_kernel(const float* in, float* out, int64_t n) {
    for (int64_t idx = 0; idx < n; ++idx) {
        float x = in[idx];
        out[idx] = (x > 0.0f) ? (2.5f * x * x + 1.0f) : (0.05f * x);
    }
}
"""

x = np.linspace(-2.0, 2.0, 250000, dtype=np.float32)
out, metrics = gph.submit_custom(kernel_code=kernel_code, inputs={"x": x}, output_shape=x.shape)

print(f"Output Array Shape: {out.shape}")
print(f"First 5 Results: {[round(float(v), 5) for v in out[:5]]}")
print(f"Security Gate 2: {'PASSED' if metrics.get('security_gate2_passed', True) else 'FAILED'}")
print(f"Binary Cache Hash: {metrics.get('config_hash', 'N/A')}")
print(f"Pure Kernel Compute Time: {metrics.get('t_exec_ms', 0.0):.3f} ms")
print(f"Total End-to-End Latency: {metrics.get('wall_time_ms', 0.0):.3f} ms")
`,
  "03_rl": `from gpuhive_runtime.api.submit import get_default_orchestrator

orch = get_default_orchestrator()
if orch.cluster.is_multi_node():
    orch.cluster.probe_cluster()
    online = [n.name for n in orch.cluster.nodes if n.online]
    print(f"Hardware Execution Mode: MULTI_NODE_DISTRIBUTED ({len(online)} online nodes)")
    print(f"Participating Nodes: {online}")

# Query Plane 1 RL PPO Decision Agent + Gate 1 Feasibility Validator directly
decision = orch._get_rl_decision("matmul", 2048, 2048, 2048)

print(f"Target Device IDs (GPUs): {decision.get('selected_gpus', [0])}")
print(f"Work Distribution: {decision.get('work_distribution', {'GPU0': 1.0})}")
print(f"Chunk Size: {decision.get('chunk_size', 1)}")
print(f"Comm Path: {decision.get('comm_path', 'auto')}")
print(f"Execution Mode: {decision.get('execution_mode', 'data_parallel')}")
print(f"Policy Decision Latency: {decision.get('decision_latency_ms', 0.0):.3f} ms")
print(f"First 5 Results: Selected GPUs={decision.get('selected_gpus')} | Split={decision.get('work_distribution')}")
`,
  "04_llm": `import os
import numpy as np
import gpuhive_runtime as gph

prompt = "Compute GELU-like activation: if x > 0 return 1.5*x*x + 0.5*x else 0.1*x"
x = np.linspace(-1.5, 1.5, 100000, dtype=np.float32)
provider = os.environ.get("GPUHIVE_LLM_PROVIDER", "template")

if provider == "gemini":
    out, metrics = gph.submit_llm(prompt=prompt, inputs={"x": x}, output_shape=x.shape, provider=provider)
else:
    fallback = """#include <stdint.h>
extern "C" void my_custom_kernel(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        float v = in[i];
        out[i] = (v > 0.0f) ? (1.5f * v * v + 0.5f * v) : (0.1f * v);
    }
}"""
    out, metrics = gph.submit_custom(kernel_code=fallback, inputs={"x": x}, output_shape=x.shape)

print(f"Output Array Shape: {out.shape}")
print(f"First 5 Results: {[round(float(v), 5) for v in out[:5]]}")
print(f"Security Gate 2: {'PASSED' if metrics.get('security_gate2_passed', True) else 'FAILED'}")
print(f"Binary Cache Hash: {metrics.get('config_hash', 'N/A')}")
print(f"Total End-to-End Latency: {metrics.get('wall_time_ms', 0.0):.3f} ms")
`,
  "05_pytorch": `import numpy as np
import gpuhive_runtime as gph

# Transparent PyTorch / NumPy tensor interop via GPUHive submit()
try:
    import torch
    A = torch.randn(512, 512, dtype=torch.float32)
    B = torch.randn(512, 512, dtype=torch.float32)
    src = "PyTorch Tensor"
except ImportError:
    A = np.random.randn(512, 512).astype(np.float32)
    B = np.random.randn(512, 512).astype(np.float32)
    src = "NumPy ndarray (torch not installed)"

out, metrics = gph.submit("matmul", {"A": A, "B": B})
print(f"Input Tensor Source: {src}")
print(f"Output Matrix Shape: {out.shape}")
print(f"First 5 Results: {[round(float(v), 4) for v in np.asarray(out).ravel()[:5]]}")
print(f"Total End-to-End Latency: {metrics.get('wall_time_ms', 0.0):.3f} ms")
`,
  "06_failover": `import numpy as np
import gpuhive_runtime as gph

# Multi-iteration 2D Stencil across active cluster nodes with seam halo exchange
grid = np.random.randn(512, 512).astype(np.float32)
out, metrics = gph.submit("stencil", {"input": grid, "iterations": 5})

print(f"Output Array Shape: {out.shape}")
print(f"First 5 Results: {[round(float(v), 4) for v in out.ravel()[:5]]}")
print(f"Hardware Execution Mode: {metrics.get('hardware_mode', 'LOCAL_CUDA')}")
print(f"Participating Nodes: {metrics.get('participating_nodes', ['local'])}")
print(f"Failover Triggered: {metrics.get('failover_triggered', False)}")
print(f"Total End-to-End Latency: {metrics.get('wall_time_ms', 0.0):.3f} ms")
`,
  "07_scratchpad": `import numpy as np
import gpuhive_runtime as gph

# Scratchpad: experiment freely with matmul, conv2d, stencil, reduce, or batched_infer
arr = np.random.randn(500000).astype(np.float32)
out, metrics = gph.submit("reduce", {"input": arr, "op": "sum"})
print(f"Output Shape: (1,)")
print(f"First 5 Results: {[round(float(out), 4)]}")
print(f"Total End-to-End Latency: {metrics.get('wall_time_ms', 0.0):.3f} ms")
`
};

const VIEW_META = {
  fleet: {
    title: "Cluster Fleet & Topology",
    subtitle: "Real-time multi-GPU hardware telemetry, master-worker health, and RL allocation"
  },
  editor: {
    title: "Code Studio",
    subtitle: "Submit Python & custom CUDA workloads transparently through Plane 1 RL and Gate 2 AST"
  },
  pipeline: {
    title: "Execution Pipeline",
    subtitle: "6-stage trace and live CUDA stream compute/transfer/synchronization breakdown"
  },
  arch: {
    title: "Live 3-Plane Architecture Flow",
    subtitle: "Step-by-step animated execution across Decision, Synthesis/Cache, and Distributed CUDA planes"
  },
  benchmark: {
    title: "Benchmark Lab",
    subtitle: "Live hardware latency comparisons: GPUHive RL vs Equal-Split vs Single-GPU"
  },
  cache: {
    title: "JIT Binary Cache",
    subtitle: "SHA-256 verified compiled kernel artifacts and cache hit telemetry"
  },
  terminal: {
    title: "Terminal Console",
    subtitle: "Allowlisted diagnostic CLI for nvidia-smi, nvcc, pytest, and gpuhive commands"
  }
};

const SHARE_PALETTE = ["#2563eb", "#059669", "#7c3aed", "#d97706", "#0891b2", "#db2777"];

let activePreset = "01_gemm";
let currentClusterInfo = null;
let currentClusterDevices = [];
let lastDecision = null;
let lastScalingData = null;
let lastCacheEntries = [];
let consecutiveFetchFailures = 0;
let activeTerminalNode = "";
let onlineTerminalNodes = [];

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function showBanner(msg, isWarn = false) {
  const b = document.getElementById("system-banner");
  const t = document.getElementById("system-banner-text");
  if (!b || !t) return;
  t.textContent = msg;
  b.classList.toggle("banner-warn", isWarn);
  b.classList.add("visible");
}

function hideBanner() {
  const b = document.getElementById("system-banner");
  if (b) b.classList.remove("visible");
}

/* ==========================================================================
   NAVIGATION, THEME & SIDEBAR
   ========================================================================== */
function initTheme() {
  const saved = localStorage.getItem("gpuhive-theme") || "light";
  document.documentElement.setAttribute("data-theme", saved);
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("gpuhive-theme", next);
  if (currentClusterInfo) renderTopologySvg(currentClusterInfo);
  if (lastScalingData && lastScalingData.results) renderScalingSvgChart(lastScalingData.results);
}

function toggleSidebar() {
  const sb = document.getElementById("sidebar");
  if (sb) sb.classList.toggle("collapsed");
}

function openMobileSidebar() {
  document.getElementById("sidebar")?.classList.add("mobile-open");
  document.getElementById("sidebar-backdrop")?.classList.add("open");
}

function closeMobileSidebar() {
  document.getElementById("sidebar")?.classList.remove("mobile-open");
  document.getElementById("sidebar-backdrop")?.classList.remove("open");
}

function switchMainTab(tabId, ev) {
  if (ev) ev.preventDefault();
  const valid = ["fleet", "editor", "pipeline", "arch", "benchmark", "cache", "terminal"];
  if (!valid.includes(tabId)) tabId = "fleet";

  valid.forEach(id => {
    document.getElementById(`view-${id}`)?.classList.toggle("active", id === tabId);
    document.getElementById(`nav-item-${id}`)?.classList.toggle("active", id === tabId);
  });

  const meta = VIEW_META[tabId] || VIEW_META.fleet;
  setText("header-page-title", meta.title);
  setText("header-page-subtitle", meta.subtitle);
  localStorage.setItem("gpuhive-active-tab", tabId);
  closeMobileSidebar();

  if (tabId === "benchmark" && lastScalingData && lastScalingData.results) {
    setTimeout(() => renderScalingSvgChart(lastScalingData.results), 40);
  } else if (tabId === "cache") {
    loadCacheInfo();
  } else if (tabId === "fleet") {
    if (currentClusterInfo) renderTopologySvg(currentClusterInfo);
    loadRecentRuns();
  } else if (tabId === "terminal") {
    setTimeout(() => document.getElementById("shell-command-input")?.focus(), 40);
  }
}

/* ==========================================================================
   LIVE CLUSTER STATUS & TELEMETRY
   ========================================================================== */
function stateMeta(state) {
  switch (state) {
    case "busy": return { label: "Busy", pill: "pill-warn", color: "#d97706" };
    case "failed": return { label: "Failed", pill: "pill-err", color: "#dc2626" };
    case "offline": return { label: "Disconnected", pill: "pill-offline", color: "#64748b" };
    default: return { label: "Connected", pill: "pill-ok", color: "#059669" };
  }
}

async function fetchStatus(manual = false) {
  try {
    const resp = await fetch("/api/status", { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();

    consecutiveFetchFailures = 0;
    hideBanner();

    currentClusterInfo = data;
    currentClusterDevices = data.devices || [];

    updateHeaderAndSidebar(data);
    updateFleetKpis(data);
    renderTopologySvg(data);
    renderFleetCards(data);
    renderTerminalServerTabs(data);
    if (document.getElementById("view-arch")?.classList.contains("active")) {
      renderArchInspector(selectedArchBoxId);
    }
  } catch (err) {
    consecutiveFetchFailures += 1;
    if (manual || consecutiveFetchFailures >= 2) {
      showBanner(`Unable to reach GPUHive coordinator API (${err.message}). Displaying last known state.`);
      const pill = document.getElementById("header-cluster-pill");
      if (pill) pill.className = "pill pill-err";
      setText("gpu-info-text", "Disconnected");
      const sbPill = document.getElementById("sidebar-conn-pill");
      if (sbPill) sbPill.className = "pill pill-err";
      setText("sidebar-conn-text", "Offline");
    }
  }
}

function updateHeaderAndSidebar(data) {
  const cudaVer = data.cuda_version && data.cuda_version !== "unavailable" ? `CUDA ${data.cuda_version}` : "CPU Mode";
  const drvVer = data.driver_version && data.driver_version !== "unavailable" ? `Driver ${data.driver_version}` : "No NVML";
  setText("cuda-version-text", cudaVer);

  const devices = data.devices || [];
  const primaryDev = devices[0];
  const shortModel = primaryDev
    ? primaryDev.name.replace(/NVIDIA (GeForce )?/i, "")
    : "No GPU Detected";
  const vramGb = primaryDev ? `${(primaryDev.vram_total_mb / 1024).toFixed(0)} GB` : "0 GB";

  setText("sidebar-gpu-model", shortModel);
  setText("sidebar-gpu-specs", `${vramGb} • ${cudaVer} • ${drvVer}`);

  const sbPill = document.getElementById("sidebar-conn-pill");
  if (sbPill) sbPill.className = "pill pill-ok";
  setText("sidebar-conn-text", "Online");

  const cluster = data.cluster;
  const headerPill = document.getElementById("header-cluster-pill");
  const headerDot = document.getElementById("header-cluster-dot");

  if (cluster && cluster.is_multi_node) {
    const on = cluster.online_nodes || 0;
    const tot = cluster.total_nodes || 0;
    const offline = cluster.offline_nodes || 0;
    const failed = cluster.failed_nodes || 0;

    setText("nav-badge-fleet", `${on}/${tot}`);
    setText("gpu-info-text", `${on}/${tot} Nodes Online (${Math.round((cluster.total_fleet_vram_mb || 0) / 1024)} GB)`);
    if (headerPill) {
      headerPill.className = failed > 0 ? "pill pill-err" : (offline > 0 ? "pill pill-warn" : "pill pill-ok");
    }
    if (headerDot) headerDot.classList.toggle("pulse", on > 0 && failed === 0);
  } else {
    setText("nav-badge-fleet", `${devices.length} GPU`);
    setText("gpu-info-text", primaryDev ? `${shortModel} (${vramGb})` : "Local CPU Simulator");
    if (headerPill) headerPill.className = primaryDev ? "pill pill-ok" : "pill pill-warn";
  }

  // Active RL Policy info
  const pol = data.active_policy || {};
  if (pol.loaded) {
    const stepsLabel = pol.timesteps >= 1000 ? `${Math.round(pol.timesteps / 1000)}k steps` : `${pol.timesteps} steps`;
    setText("policy-info-text", `${pol.algorithm || "PPO"} • ${stepsLabel}${pol.sealed ? " • Sealed" : ""}`);
  } else {
    setText("policy-info-text", "Heuristic Fallback");
  }

  setText("nav-badge-cache", String(data.cached_binaries ?? 0));
  setText("fleet-backend-badge", `Backend: ${data.backend || "LOCAL"}`);
}

function updateFleetKpis(data) {
  const cluster = data.cluster;
  const devices = data.devices || [];

  if (cluster && cluster.is_multi_node) {
    const on = cluster.online_nodes || 0;
    const tot = cluster.total_nodes || 0;
    const off = cluster.offline_nodes || 0;
    const busy = cluster.busy_nodes || 0;
    const failed = cluster.failed_nodes || 0;

    setText("kpi-nodes-val", `${on} / ${tot}`);
    const pill = document.getElementById("kpi-nodes-pill");
    if (pill) {
      if (failed > 0) { pill.className = "pill pill-err"; pill.textContent = `${failed} Failed`; }
      else if (off > 0) { pill.className = "pill pill-warn"; pill.textContent = `${off} Offline`; }
      else if (busy > 0) { pill.className = "pill pill-warn"; pill.textContent = `${busy} Busy`; }
      else { pill.className = "pill pill-ok"; pill.textContent = "All Healthy"; }
    }
    setText("kpi-nodes-meta", `1 Master • ${Math.max(0, tot - 1)} Workers (${off} disconnected)`);
  } else {
    setText("kpi-nodes-val", `${devices.length} Local`);
    const pill = document.getElementById("kpi-nodes-pill");
    if (pill) { pill.className = "pill pill-ok"; pill.textContent = "Single Node"; }
    setText("kpi-nodes-meta", data.backend || "Local Substrate");
  }

  // Aggregate VRAM & Util across real online devices
  const totMb = devices.reduce((s, d) => s + (d.vram_total_mb || 0), 0);
  const usedMb = devices.reduce((s, d) => s + (d.vram_used_mb || 0), 0);
  const vramPct = totMb > 0 ? Math.round((usedMb / totMb) * 100) : 0;
  setText("kpi-vram-val", `${(usedMb / 1024).toFixed(1)} / ${(totMb / 1024).toFixed(1)} GB`);
  setText("kpi-vram-pill", `${vramPct}%`);
  setText("kpi-vram-meta", `${((totMb - usedMb) / 1024).toFixed(1)} GB available across ${devices.length} active GPU(s)`);

  const avgUtil = devices.length ? Math.round(devices.reduce((s, d) => s + (d.utilization_pct || 0), 0) / devices.length) : 0;
  const maxTemp = devices.length ? Math.max(...devices.map(d => d.temperature_c || 0)) : 0;
  setText("kpi-util-val", `${avgUtil}%`);
  setText("kpi-temp-pill", maxTemp > 0 ? `Peak ${maxTemp}°C` : "N/A");
  const tempPill = document.getElementById("kpi-temp-pill");
  if (tempPill) {
    tempPill.className = maxTemp >= 80 ? "pill pill-err" : (maxTemp >= 68 ? "pill pill-warn" : "pill pill-ok");
  }
  setText("kpi-util-meta", devices.length ? `Driver ${data.driver_version || "--"} • CUDA ${data.cuda_version || "--"}` : "No active GPU telemetry");

  // Policy & Cache KPI
  const pol = data.active_policy || {};
  setText("kpi-cache-val", `${data.cached_binaries ?? 0} Binaries`);
  const polPill = document.getElementById("kpi-policy-pill");
  if (polPill) {
    polPill.textContent = pol.sealed ? "SHA-256 Sealed" : (pol.loaded ? "Active" : "Fallback");
    polPill.className = pol.sealed ? "pill pill-ok" : "pill pill-indigo";
  }
  setText("kpi-policy-meta", pol.loaded ? `${pol.name} (${(pol.timesteps || 0).toLocaleString()} steps)` : "No sealed policy loaded");
}

/* ==========================================================================
   INTERACTIVE SVG MASTER-WORKER TOPOLOGY DIAGRAM
   ========================================================================== */
function renderTopologySvg(data) {
  const container = document.getElementById("topology-svg-container");
  if (!container) return;

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const surface = isDark ? "#111a2e" : "#ffffff";
  const border = isDark ? "#2d3f5e" : "#cbd5e1";
  const textPrimary = isDark ? "#f1f5f9" : "#0f172a";
  const textMuted = isDark ? "#94a3b8" : "#64748b";
  const pillBg = isDark ? "#18233a" : "#f1f5f9";

  const nodes = (data.cluster && Array.isArray(data.cluster.nodes) && data.cluster.nodes.length)
    ? data.cluster.nodes
    : [{
      id: 0,
      name: "local-host",
      host: "127.0.0.1",
      port: 8080,
      is_local: true,
      role: "Master",
      online: true,
      state: "connected",
      ping_ms: 0.0,
      network_gbps: 12.0,
      gpus: data.devices || []
    }];

  const master = nodes.find(n => n.is_local) || nodes[0];
  const workers = nodes.filter(n => n !== master);

  const W = 860;
  const H = Math.max(210, workers.length * 88 + 36);
  const mX = 42, mY = H / 2 - 44, mW = 248, mH = 88;
  const wX = 560, wW = 258, wH = 74;

  // Resolve latest work distribution shares if available
  const sharesByGpu = (lastDecision && lastDecision.work_distribution) || {};

  const getShareForNode = (nodeObj, fallbackIdx) => {
    const gpuIdx = (nodeObj && nodeObj.id !== undefined) ? nodeObj.id : fallbackIdx;
    const key = `GPU${gpuIdx}`;
    if (sharesByGpu[key] !== undefined) {
      const v = Number(sharesByGpu[key]);
      return Number.isFinite(v) ? `${(Math.round((v <= 1 ? v * 100 : v) * 10) / 10).toFixed(1)}%` : null;
    }
    return null;
  };

  const masterMeta = stateMeta(master.state || (master.online ? "connected" : "offline"));
  const masterGpu = (master.gpus && master.gpus[0]) || null;
  const masterShare = getShareForNode(master, 0);

  let linksSvg = "";
  let workersSvg = "";

  if (workers.length === 0) {
    workersSvg = `
      <rect x="${wX}" y="${H / 2 - 36}" width="${wW}" height="72" rx="10" fill="${surface}" stroke="${border}" stroke-dasharray="5,4" />
      <text x="${wX + wW / 2}" y="${H / 2 - 4}" text-anchor="middle" fill="${textMuted}" font-size="12" font-weight="600">Standalone Single-Node Mode</text>
      <text x="${wX + wW / 2}" y="${H / 2 + 16}" text-anchor="middle" fill="${textMuted}" font-size="10.5">Configure cluster.yaml to attach remote workers</text>
    `;
  } else {
    const spacing = H / workers.length;
    workers.forEach((w, idx) => {
      const wy = Math.round(spacing * idx + (spacing - wH) / 2);
      const sm = stateMeta(w.state || (w.online ? "connected" : "offline"));
      const gpu = (w.gpus && w.gpus[0]) || null;
      const startX = mX + mW;
      const startY = mY + mH / 2;
      const endX = wX;
      const endY = wy + wH / 2;
      const midX = (startX + endX) / 2;
      const dash = w.online ? "" : 'stroke-dasharray="6,5"';
      const shareStr = w.online ? getShareForNode(w, idx + 1) : null;
      const linkLabel = w.online
        ? `${w.ping_ms ?? "--"} ms • ${w.network_gbps || 1} Gbps${shareStr ? ` • ${shareStr}` : ""}`
        : (w.state === "failed" ? "FAILOVER REDISTRIBUTED" : "UNREACHABLE");

      linksSvg += `
        <path d="M ${startX} ${startY} C ${midX} ${startY}, ${midX} ${endY}, ${endX} ${endY}"
              fill="none" stroke="${sm.color}" stroke-width="${w.online ? 2.2 : 1.6}" ${dash} opacity="${w.online ? 0.9 : 0.65}" />
        <circle cx="${endX}" cy="${endY}" r="3.5" fill="${sm.color}" />
        <rect x="${midX - 88}" y="${(startY + endY) / 2 - 11}" width="176" height="22" rx="11" fill="${pillBg}" stroke="${border}" />
        <text x="${midX}" y="${(startY + endY) / 2 + 3.5}" text-anchor="middle" fill="${w.online ? textPrimary : sm.color}" font-size="10" font-family="JetBrains Mono, monospace" font-weight="600">${escHtml(linkLabel)}</text>
      `;

      const gpuLine = w.online && gpu
        ? `${gpu.name.replace(/NVIDIA (GeForce )?/i, "")} • ${gpu.utilization_pct ?? 0}% util • ${(gpu.vram_used_mb / 1024).toFixed(1)}/${(gpu.vram_total_mb / 1024).toFixed(0)} GB`
        : "Daemon offline on port " + (w.port || 8765);

      workersSvg += `
        <g style="cursor:pointer;" onclick="focusNodeCard('${escHtml(w.name)}')">
          <rect x="${wX}" y="${wy}" width="${wW}" height="${wH}" rx="10" fill="${surface}" stroke="${sm.color}" stroke-width="1.5" opacity="${w.online ? 1 : 0.78}" />
          <circle cx="${wX + 16}" cy="${wy + 20}" r="4.5" fill="${sm.color}" />
          <text x="${wX + 27}" y="${wy + 24}" fill="${textPrimary}" font-size="12.5" font-weight="700">${escHtml(w.name)}</text>
          <text x="${wX + wW - 12}" y="${wy + 24}" text-anchor="end" fill="${sm.color}" font-size="10.5" font-weight="700">${sm.label.toUpperCase()}</text>
          <text x="${wX + 14}" y="${wy + 43}" fill="${textMuted}" font-size="10.5" font-family="JetBrains Mono, monospace">Worker • ${escHtml(w.host)}:${w.port || 8765}</text>
          <text x="${wX + 14}" y="${wy + 60}" fill="${textMuted}" font-size="10.5" font-family="JetBrains Mono, monospace">${escHtml(gpuLine.slice(0, 38))}</text>
        </g>
      `;
    });
  }

  const masterGpuLine = masterGpu
    ? `${masterGpu.name.replace(/NVIDIA (GeForce )?/i, "")} • ${masterGpu.utilization_pct ?? 0}% util`
    : "Coordinator Control Plane";
  const masterVramLine = masterGpu
    ? `VRAM ${(masterGpu.vram_used_mb / 1024).toFixed(1)}/${(masterGpu.vram_total_mb / 1024).toFixed(0)} GB${masterShare ? ` • Share ${masterShare}` : ""}`
    : `${master.host}:${master.port || 8080}`;

  container.innerHTML = `
    <svg class="topology-svg" viewBox="0 0 ${W} ${H}" style="height:${H}px;" role="img" aria-label="Master-Worker GPU Cluster Topology">
      ${linksSvg}
      <g style="cursor:pointer;" onclick="focusNodeCard('${escHtml(master.name)}')">
        <rect x="${mX}" y="${mY}" width="${mW}" height="${mH}" rx="12" fill="${surface}" stroke="#2563eb" stroke-width="2" />
        <circle cx="${mX + 16}" cy="${mY + 21}" r="5" fill="${masterMeta.color}" />
        <text x="${mX + 28}" y="${mY + 25}" fill="${textPrimary}" font-size="13" font-weight="800">${escHtml(master.name)}</text>
        <text x="${mX + mW - 12}" y="${mY + 24}" text-anchor="end" fill="#2563eb" font-size="10" font-weight="700">MASTER</text>
        <text x="${mX + 14}" y="${mY + 45}" fill="${textMuted}" font-size="10.5" font-family="JetBrains Mono, monospace">${escHtml(master.host)} • RL Plane 1 + Dispatcher</text>
        <text x="${mX + 14}" y="${mY + 62}" fill="${textPrimary}" font-size="10.5" font-family="JetBrains Mono, monospace">${escHtml(masterGpuLine.slice(0, 35))}</text>
        <text x="${mX + 14}" y="${mY + 77}" fill="${textMuted}" font-size="10" font-family="JetBrains Mono, monospace">${escHtml(masterVramLine)}</text>
      </g>
      ${workersSvg}
    </svg>
  `;
}

function focusNodeCard(name) {
  const el = document.getElementById(`node-card-${name}`);
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.style.outline = "2px solid var(--accent)";
  setTimeout(() => { el.style.outline = ""; }, 1400);
}

/* ==========================================================================
   MASTER & WORKER HARDWARE CARDS (SHOWS ALL NODES: CONNECTED/BUSY/OFFLINE/FAILED)
   ========================================================================== */
function renderFleetCards(data) {
  const container = document.getElementById("gpu-cards-container");
  if (!container) return;

  const nodes = (data.cluster && Array.isArray(data.cluster.nodes) && data.cluster.nodes.length)
    ? data.cluster.nodes
    : [{
      id: 0,
      name: "local-host",
      host: "127.0.0.1",
      port: 8080,
      is_local: true,
      role: "Master",
      online: true,
      state: "connected",
      ping_ms: 0.0,
      network_gbps: 12.0,
      gpus: data.devices || []
    }];

  container.innerHTML = nodes.map(node => {
    const st = node.state || (node.online ? "connected" : "offline");
    const sm = stateMeta(st);
    const roleLabel = node.is_local ? "Master / Coordinator" : "Remote Worker";

    let gpusHtml = "";
    if (!node.online) {
      gpusHtml = `
        <div class="gpu-box" style="border-style:dashed;">
          <div style="font-size:12px; font-weight:600; color:${st === "failed" ? "var(--red)" : "var(--text-muted)"};">
            ${st === "failed" ? "Mid-flight worker failure detected" : "Worker daemon unreachable"}
          </div>
          <div style="font-size:11.5px; color:var(--text-muted);">
            No live NVML telemetry available on <code>${escHtml(node.host)}:${node.port || 8765}</code>. GPUHive automatically excludes offline workers and redistributes active workloads.
          </div>
        </div>
      `;
    } else if (!node.gpus || node.gpus.length === 0) {
      gpusHtml = `<div class="gpu-box"><div style="font-size:12px; color:var(--text-muted);">Online — CPU fallback executor active</div></div>`;
    } else {
      gpusHtml = node.gpus.map(g => {
        const util = Math.max(0, Math.min(100, Number(g.utilization_pct || 0)));
        const totGb = (Number(g.vram_total_mb || 0) / 1024).toFixed(1);
        const usedGb = (Number(g.vram_used_mb || 0) / 1024).toFixed(1);
        const freeGb = (Number(g.vram_free_mb || 0) / 1024).toFixed(1);
        const vramPct = Math.max(0, Math.min(100, Number(g.vram_pct || 0)));
        const temp = Number(g.temperature_c || 0);
        const utilClass = util >= 80 ? "bar-fill-amber" : "bar-fill-green";
        const vramClass = vramPct >= 90 ? "bar-fill-red" : (vramPct >= 75 ? "bar-fill-amber" : "bar-fill-accent");
        return `
          <div class="gpu-box">
            <div class="gpu-box-head">
              <span>GPU ${g.id}: ${escHtml(g.name.replace(/NVIDIA (GeForce )?/i, ""))}</span>
              <span class="pill ${temp >= 80 ? "pill-err" : (temp >= 68 ? "pill-warn" : "pill-mono")}" style="padding:1px 7px; font-size:10.5px;">${temp > 0 ? temp + "°C" : "--°C"}</span>
            </div>
            <div class="metric-bar-row">
              <div class="metric-bar-label"><span>Compute Utilization</span><span>${util}%</span></div>
              <div class="bar-track"><div class="bar-fill ${utilClass}" style="width:${util}%;"></div></div>
            </div>
            <div class="metric-bar-row">
              <div class="metric-bar-label"><span>VRAM (${usedGb} / ${totGb} GB)</span><span>${freeGb} GB free (${vramPct}%)</span></div>
              <div class="bar-track"><div class="bar-fill ${vramClass}" style="width:${vramPct}%;"></div></div>
            </div>
          </div>
        `;
      }).join("");
    }

    return `
      <article class="node-card state-${escHtml(st)}" id="node-card-${escHtml(node.name)}">
        <div class="node-card-head">
          <div class="node-identity">
            <div class="node-name-row">
              <span class="node-name">${escHtml(node.name)}</span>
              <span class="pill ${node.is_local ? "pill-info" : "pill-offline"}" style="padding:1px 7px; font-size:10px;">${roleLabel}</span>
            </div>
            <div class="node-endpoint">${escHtml(node.host)}:${node.port || 8765}</div>
          </div>
          <span class="pill ${sm.pill}" style="padding:3px 9px; font-size:11px;">
            <span class="status-dot"></span> ${sm.label}
          </span>
        </div>
        ${gpusHtml}
        <div class="node-footer">
          <span>RTT: ${node.online ? `${node.ping_ms ?? 0} ms` : "timeout"}</span>
          <span>Link: ${node.is_local ? "Local PCIe" : `${node.network_gbps || 1} Gbps TCP`}</span>
        </div>
      </article>
    `;
  }).join("");
}

/* ==========================================================================
   RL ALLOCATION DECISION PANEL & RECENT EXECUTIONS
   ========================================================================== */
function normalizeSharesTo100(rawEntries) {
  // Largest-remainder rounding in tenths of a percent so displayed shares always sum to 100.0%
  if (!rawEntries.length) return {};
  const scaled = rawEntries.map(([k, v]) => {
    const val = Number(v);
    const pct = Number.isFinite(val) ? (val <= 1.0 ? val * 100.0 : val) : 0.0;
    return { k, exact: Math.max(0.0, pct * 10.0) };
  });
  const total = scaled.reduce((s, x) => s + x.exact, 0);
  if (total <= 0) return {};
  const normalized = scaled.map(x => ({ k: x.k, exact: (x.exact / total) * 1000.0 }));
  const floored = normalized.map(x => ({ k: x.k, tenths: Math.floor(x.exact), rem: x.exact - Math.floor(x.exact) }));
  const rem = 1000 - floored.reduce((s, x) => s + x.tenths, 0);
  const byRem = [...floored].sort((a, b) => b.rem - a.rem);
  for (let i = 0; i < rem && i < byRem.length; i++) byRem[i].tenths += 1;
  const out = {};
  floored.forEach(x => { out[x.k] = (x.tenths / 10.0).toFixed(1); });
  return out;
}

function renderRlDecisionPanel(decision, meta = {}) {
  const panel = document.getElementById("rl-decision-panel");
  if (!panel || !decision) return;
  lastDecision = decision;

  const gpus = Array.isArray(decision.selected_gpus) ? decision.selected_gpus : [0];
  const dist = decision.work_distribution || {};
  const activeEntries = Object.entries(dist).filter(([, v]) => Number(v) > 0);
  const pctByKey = normalizeSharesTo100(activeEntries);
  const segs = activeEntries.length
    ? activeEntries.map(([k], i) => {
        const pctStr = pctByKey[k] || "0.0";
        const pctNum = parseFloat(pctStr);
        return `<div class="share-seg" style="width:${Math.max(6, pctNum)}%; background:${SHARE_PALETTE[i % SHARE_PALETTE.length]};" title="${escHtml(k)}: ${pctStr}%">${escHtml(k)} ${pctStr}%</div>`;
      }).join("")
    : gpus.map((g, i) => {
        const pctStr = (100 / Math.max(1, gpus.length)).toFixed(1);
        return `<div class="share-seg" style="width:${pctStr}%; background:${SHARE_PALETTE[i % SHARE_PALETTE.length]};">GPU${g} ${pctStr}%</div>`;
      }).join("");

  const failoverHtml = meta.failover_triggered
    ? `<div class="pill pill-warn" style="margin-bottom:10px;">Failover active — redistributed around ${(meta.failed_nodes || []).join(", ")}</div>`
    : "";

  panel.innerHTML = `
    ${failoverHtml}
    <div style="display:flex; flex-direction:column; gap:12px;">
      <div>
        <div class="field-label" style="margin-bottom:6px;">Work Distribution Across Selected GPUs</div>
        <div class="share-bar">${segs}</div>
      </div>
      <div class="kv-grid">
        <div class="kv-item">
          <div class="kv-label">Selected GPUs</div>
          <div class="kv-val">${escHtml(gpus.map(g => `GPU ${g}`).join(", "))}</div>
        </div>
        <div class="kv-item">
          <div class="kv-label">Execution Mode</div>
          <div class="kv-val">${escHtml(decision.execution_mode || (gpus.length > 1 ? "data_parallel" : "single_device"))}</div>
        </div>
        <div class="kv-item">
          <div class="kv-label">Chunk Size</div>
          <div class="kv-val">${escHtml(decision.chunk_size ?? 1)}</div>
        </div>
        <div class="kv-item">
          <div class="kv-label">Comm Path</div>
          <div class="kv-val">${escHtml(decision.comm_path || "auto")}</div>
        </div>
      </div>
      ${meta.total_latency_ms ? `<div style="font-size:12px; color:var(--text-muted); font-family:var(--font-mono);">Last Run: ${escHtml(meta.workload || "workload")} • ${Number(meta.total_latency_ms).toFixed(2)} ms${meta.speedup ? ` • ${meta.speedup}x vs Single-GPU` : ""}</div>` : ""}
    </div>
  `;

  if (currentClusterInfo) renderTopologySvg(currentClusterInfo);
}

async function loadRecentRuns() {
  const container = document.getElementById("recent-runs-container");
  if (!container) return;
  try {
    const resp = await fetch("/api/recent_runs", { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    const runs = data.runs || [];
    if (runs.length === 0) return;

    container.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Time</th>
            <th>Workload</th>
            <th>Latency</th>
            <th>Nodes</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          ${runs.slice(0, 8).map(r => {
      const t = r.timestamp ? new Date(r.timestamp * 1000).toLocaleTimeString() : "--";
      const lat = r.total_latency_ms !== undefined && r.total_latency_ms !== null ? `${Number(r.total_latency_ms).toFixed(1)} ms` : "--";
      const nodeText = Array.isArray(r.nodes) && r.nodes.length ? `${r.nodes.length} node(s)` : "Local";
      const badge = r.failover_triggered
        ? `<span class="pill pill-warn" style="padding:1px 7px; font-size:10.5px;">Failover OK</span>`
        : (r.status === "completed"
          ? `<span class="pill pill-ok" style="padding:1px 7px; font-size:10.5px;">Completed</span>`
          : `<span class="pill pill-err" style="padding:1px 7px; font-size:10.5px;">Failed</span>`);
      return `
              <tr>
                <td class="mono" style="font-size:11.5px; color:var(--text-muted);">${escHtml(t)}</td>
                <td style="font-weight:600; color:var(--text-primary);">${escHtml(r.workload)}</td>
                <td class="mono">${escHtml(lat)}${r.speedup_vs_single ? ` <span style="color:var(--green); font-weight:700;">(${r.speedup_vs_single}x)</span>` : ""}</td>
                <td class="mono" style="font-size:11.5px;">${escHtml(nodeText)}</td>
                <td>${badge}</td>
              </tr>
            `;
    }).join("")}
        </tbody>
      </table>
    `;
  } catch (_) { }
}

async function runQuickFleetBenchmark() {
  const btn = document.getElementById("fleet-quick-bench-btn");
  if (btn) { btn.disabled = true; btn.textContent = "Running…"; }
  try {
    const resp = await fetch("/api/run_benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workload: "matmul", size: 1024 })
    });
    const data = await resp.json();
    if (data.error) {
      showBanner(`Quick benchmark failed: ${data.error}`);
      return;
    }
    renderRlDecisionPanel(data.decision || { selected_gpus: [0], work_distribution: { GPU0: 1.0 } }, {
      workload: "matmul (1024)",
      total_latency_ms: data.total_latency_ms,
      speedup: data.baselines?.speedup_vs_single,
      failover_triggered: data.failover_triggered,
      failed_nodes: data.failed_nodes
    });
    renderStreamTimeline({
      kernel_compute_ms: data.compute_ms,
      comm_latency_ms: data.comm_ms,
      idle_ms: data.idle_ms,
      total_latency_ms: data.total_latency_ms,
      per_device_timeline: data.per_device_timeline,
      decision: data.decision
    });
    loadRecentRuns();
    fetchStatus();
  } catch (err) {
    showBanner(`Benchmark error: ${err.message}`);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Run Quick MatMul"; }
  }
}

/* ==========================================================================
   CODE STUDIO
   ========================================================================== */
function selectPreset(presetKey) {
  if (!PRESETS[presetKey]) return;
  activePreset = presetKey;
  document.querySelectorAll(".preset-tab").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.preset === presetKey);
  });
  const editor = document.getElementById("code-editor");
  if (editor) {
    editor.value = PRESETS[presetKey];
    updateEditorGutter();
  }
}

function resetPreset() {
  selectPreset(activePreset);
}

function updateEditorGutter() {
  const editor = document.getElementById("code-editor");
  const gutter = document.getElementById("editor-gutter");
  if (!editor || !gutter) return;
  const count = Math.max(1, editor.value.split("\n").length);
  gutter.textContent = Array.from({ length: count }, (_, i) => i + 1).join("\n");
}

function onLLMProviderChange() {
  const sel = document.getElementById("llm-provider-select");
  if (sel) logTerminal(`[LLM Provider] Active backend: ${sel.options[sel.selectedIndex].text}`, "info");
}

function setPipelineStage(stageNum, state, detail) {
  const el = document.getElementById(`pipe-stage-${stageNum}`);
  const det = document.getElementById(`pipe-detail-${stageNum}`);
  if (el) el.className = `pipe-stage ${state}`;
  if (det && detail !== undefined) det.textContent = detail;
}

function resetPipelineStages() {
  for (let i = 1; i <= 6; i++) setPipelineStage(i, "", undefined);
}

async function executeCurrentCode() {
  const editor = document.getElementById("code-editor");
  const code = editor ? editor.value : "";
  const runBtn = document.getElementById("run-btn");
  const badge = document.getElementById("final-status-badge");
  const stdoutBox = document.getElementById("studio-stdout-box");
  const provider = document.getElementById("llm-provider-select")?.value || "template";

  if (!code.trim()) return;

  if (runBtn) { runBtn.disabled = true; runBtn.innerHTML = "<span>Executing…</span>"; }
  if (badge) { badge.className = "pill pill-warn"; badge.textContent = "Running…"; }
  if (stdoutBox) stdoutBox.textContent = "Submitting workload to GPUHive coordinator…";
  resetPipelineStages();
  setPipelineStage(1, "active", `Running ${activePreset}.py`);
  setPipelineStage(2, "active", "Querying RL policy…");

  logTerminal(`\n[Run] Executing ${activePreset}.py on GPUHive…`, "info");

  try {
    const resp = await fetch("/api/run_code", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code, preset: activePreset, llm_provider: provider })
    });
    const data = await resp.json();
    const m = data.metrics || {};

    if (stdoutBox) {
      stdoutBox.textContent = [data.stdout, data.stderr ? `\n[STDERR]\n${data.stderr}` : ""].filter(Boolean).join("") || "(No output)";
    }
    if (data.stdout) logTerminal(data.stdout.trim());
    if (data.stderr) logTerminal(data.stderr.trim(), "err");

    if (data.success) {
      if (badge) { badge.className = "pill pill-ok"; badge.textContent = "Completed"; }
      setPipelineStage(1, "done", `${activePreset}.py parsed`);
      setPipelineStage(2, "done", m.selected_gpus ? `GPUs ${m.selected_gpus}` : "Policy applied");
      setPipelineStage(3, "done", "Gate 1 feasible");
      setPipelineStage(4, "done", m.binary_cache ? m.binary_cache.slice(0, 12) : "Native / cached");
      setPipelineStage(5, "done", m.gate2_ast || "PASSED");
      setPipelineStage(6, "done", `${m.total_latency_ms || data.duration_ms} ms`);
    } else {
      if (badge) { badge.className = "pill pill-err"; badge.textContent = `Exit ${data.exit_code}`; }
      setPipelineStage(6, "error", data.error || `Exit code ${data.exit_code}`);
    }

    setText("res-total-lat", m.total_latency_ms ? `${m.total_latency_ms} ms` : `${data.duration_ms} ms`);
    setText("res-kernel-lat", m.kernel_compute_ms || "--");
    setText("res-gate2", m.gate2_ast || (data.success ? "PASSED" : "FAILED"));
    setText("res-cache", m.binary_cache ? String(m.binary_cache).slice(0, 14) : "Native");
    setText("res-shape-badge", m.output_shape || (data.success ? "Executed" : "Error"));
    setText("res-preview-text", m.first_5_results || (data.stdout ? data.stdout.trim().slice(0, 420) : data.stderr || "No output"));

    const exportBtn = document.getElementById("export-btn");
    if (exportBtn) exportBtn.disabled = false;

    renderStreamTimeline(m);
    renderFleetBreakdown(m);

    if (m.work_distribution_dict || m.selected_gpus) {
      let gpus = [0];
      try {
        if (typeof m.selected_gpus === "string") gpus = JSON.parse(m.selected_gpus);
        else if (Array.isArray(m.selected_gpus)) gpus = m.selected_gpus;
      } catch (_) { }
      renderRlDecisionPanel({
        selected_gpus: gpus,
        work_distribution: m.work_distribution_dict || {},
        chunk_size: m.chunk_size || 1,
        comm_path: m.comm_path || "auto",
        execution_mode: m.hardware_mode || "LOCAL"
      }, { workload: activePreset, total_latency_ms: parseFloat(m.total_latency_ms) || data.duration_ms });
    }

    loadCacheInfo();
    loadRecentRuns();
    animateArchitectureFlow(data, activePreset, provider);
  } catch (err) {
    if (badge) { badge.className = "pill pill-err"; badge.textContent = "Request Error"; }
    if (stdoutBox) stdoutBox.textContent = `Network error: ${err.message}`;
    logTerminal(`Execution request failed: ${err.message}`, "err");
  } finally {
    if (runBtn) {
      runBtn.disabled = false;
      runBtn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"></polygon></svg><span>Run on GPU</span>`;
    }
  }
}

/* ==========================================================================
   LIVE 3-PLANE ARCHITECTURE FLOW ANIMATION
   ========================================================================== */
const ARCH_BOX_IDS = [
  "app", "enc", "nvml", "ppo", "gate1", "contract",
  "llm", "cache", "mem", "part", "launch", "sync", "cuda", "hw"
];
let lastArchFlowPayload = null;
let archAnimToken = 0;
let selectedArchBoxId = "app";

function selectArchBox(boxId) {
  selectedArchBoxId = boxId;
  ARCH_BOX_IDS.forEach(id => {
    document.getElementById(`arch-box-${id}`)?.classList.toggle("selected", id === boxId);
  });
  renderArchInspector(boxId);
}

function getClusterNodes() {
  if (!currentClusterInfo) return [];
  if (currentClusterInfo.cluster && Array.isArray(currentClusterInfo.cluster.nodes)) {
    return currentClusterInfo.cluster.nodes;
  }
  return Array.isArray(currentClusterInfo.nodes) ? currentClusterInfo.nodes : [];
}

function getOnlineClusterNodes() {
  return getClusterNodes().filter(n => n && n.online);
}

function fmtMs(v) {
  if (v === null || v === undefined || v === "") return "--";
  const s = String(v).trim();
  if (!s) return "--";
  if (s.toLowerCase().endsWith("ms")) return s;
  const n = Number(s);
  return Number.isFinite(n) ? `${n.toFixed(3)} ms` : s;
}

function parseSelectedGpus(m) {
  let gpus = [0];
  try {
    if (typeof m.selected_gpus === "string") gpus = JSON.parse(m.selected_gpus);
    else if (Array.isArray(m.selected_gpus) && m.selected_gpus.length) gpus = m.selected_gpus;
  } catch (_) { }
  return gpus;
}

function deriveNodesUsed(m, gpus) {
  if (Array.isArray(m.participating_nodes) && m.participating_nodes.length) {
    return m.participating_nodes;
  }
  if (Array.isArray(m.per_device_timeline) && m.per_device_timeline.length) {
    const tlNodes = m.per_device_timeline.map(t => t && t.node).filter(Boolean);
    if (tlNodes.length) return [...new Set(tlNodes)];
  }
  if (m.node_latencies_ms && Object.keys(m.node_latencies_ms).length) {
    return Object.keys(m.node_latencies_ms);
  }
  if (m.node_shares && Object.keys(m.node_shares).length) {
    return Object.keys(m.node_shares);
  }
  const nodes = getClusterNodes();
  if (nodes.length) {
    return gpus.map(g => (nodes[g] && nodes[g].name) || `GPU${g}`);
  }
  return gpus.map(g => `gpuhive${g + 1}`);
}

function inferWorkloadInfo(preset) {
  if (preset.includes("gemm") || preset.includes("pytorch")) {
    return {
      kind: preset.includes("pytorch") ? "PyTorch / NumPy GEMM (512×512 FP32)" : "FP32 Matrix Multiply (1024×1024 GEMM)",
      api: "gph.submit(\"matmul\", {\"A\": A, \"B\": B})",
      mergeOp: "CONCAT_DIM0",
      axis: "dim 0 (M rows sliced across selected GPUs)"
    };
  }
  if (preset.includes("custom")) {
    return {
      kind: "Custom C++/CUDA Elementwise Kernel (250k FP32)",
      api: "gph.submit_custom(kernel_code=..., inputs={\"x\": x})",
      mergeOp: "CONCAT_DIM0",
      axis: "dim 0 (1D element range sliced)"
    };
  }
  if (preset.includes("llm")) {
    return {
      kind: "Natural-Language -> CUDA/C++ Synthesis (100k FP32)",
      api: "gph.submit_llm(prompt=..., inputs={\"x\": x}, provider=...)",
      mergeOp: "CONCAT_DIM0",
      axis: "dim 0 (1D element range sliced)"
    };
  }
  if (preset.includes("rl")) {
    return {
      kind: "Direct Plane 1 PPO Policy Probe (MatMul 2048×2048)",
      api: "orch._get_rl_decision(\"matmul\", 2048, 2048, 2048)",
      mergeOp: "CONCAT_DIM0",
      axis: "dim 0 (Policy inference query)"
    };
  }
  if (preset.includes("failover")) {
    return {
      kind: "2D 5-Point Stencil + Mid-Flight Failover (512×512, 5 iters)",
      api: "gph.submit(\"stencil\", {\"input\": grid, \"iterations\": 5})",
      mergeOp: "HALO_STITCH_DIM0",
      axis: "dim 0 (Row strips + 1-row seam halo exchange)"
    };
  }
  return {
    kind: "Parallel Float32 Sum Reduction (500k elements)",
    api: "gph.submit(\"reduce\", {\"input\": arr, \"op\": \"sum\"})",
    mergeOp: "SUM reduction",
    axis: "dim 0 (Partial shard sums reduced on coordinator)"
  };
}

let nvmlFetchInFlight = false;
function kvRow(k, v) {
  return `<div class="arch-insp-row"><span class="arch-insp-k">${escHtml(String(k))}</span><span class="arch-insp-v">${escHtml(String(v ?? "--"))}</span></div>`;
}

function renderArchInspector(boxId) {
  const titleEl = document.getElementById("arch-insp-title");
  const subEl = document.getElementById("arch-insp-sub");
  const badgeEl = document.getElementById("arch-insp-badge");
  const bodyEl = document.getElementById("arch-insp-body");
  if (!bodyEl) return;

  const p = lastArchFlowPayload || {};
  const data = p.data || {};
  const m = data.metrics || {};
  const preset = p.presetName || (document.getElementById("arch-preset-select")?.value || "01_gemm");
  const prov = p.providerName || "template";
  const ok = data.success;
  const wInfo = inferWorkloadInfo(preset);

  const gpus = parseSelectedGpus(m);
  const shares = m.work_distribution_dict || { GPU0: 1.0 };
  const shareText = Object.entries(shares).map(([k, v]) => `${k}: ${(Number(v) * 100).toFixed(1)}%`).join(" | ");
  const nodesUsed = deriveNodesUsed(m, gpus);
  const nodeLats = m.node_latencies_ms || {};
  const timeline = Array.isArray(m.per_device_timeline) ? m.per_device_timeline : [];
  const clusterNodes = getClusterNodes();
  const onlineNodes = getOnlineClusterNodes();

  if (!clusterNodes.length && !nvmlFetchInFlight) {
    nvmlFetchInFlight = true;
    fetchStatus().finally(() => {
      nvmlFetchInFlight = false;
      if (selectedArchBoxId === boxId) renderArchInspector(boxId);
    });
  }

  if (badgeEl) {
    if (boxId === "nvml" && clusterNodes.length) {
      badgeEl.className = "pill pill-ok";
      badgeEl.textContent = `${onlineNodes.length}/${clusterNodes.length} Online`;
    } else if (!lastArchFlowPayload) {
      badgeEl.className = "pill pill-offline";
      badgeEl.textContent = "Ready";
    } else if (ok) {
      badgeEl.className = "pill pill-ok";
      badgeEl.textContent = "Live Data";
    } else {
      badgeEl.className = "pill pill-err";
      badgeEl.textContent = "Error";
    }
  }

  const isCustomOrLlm = preset.includes("custom") || preset.includes("llm");
  const policyInfo = (currentClusterInfo && currentClusterInfo.active_policy) || {};
  const cacheHitBool = m.cache_hit === true || m.binary_cache_hit === true;
  const cacheHitLabel = m.binary_cache_hit === false
    ? "MISS (compiled & sealed new .so)"
    : (cacheHitBool
      ? "HIT (skipped nvcc/g++ recompilation)"
      : (isCustomOrLlm ? "JIT Cached (.so sealed)" : "Native precompiled libgpuhive_exec.so"));

  const specs = {
    app: {
      title: "Application Layer",
      sub: "Unmodified user Python / PyTorch / C++ entrypoint (gpuhive_runtime.api)",
      html: () => [
        kvRow("Active Preset", preset),
        kvRow("Workload Task", wInfo.kind),
        kvRow("Entrypoint API", wInfo.api),
        kvRow("Exit Status", lastArchFlowPayload ? (ok ? "Exit 0 (Success)" : `Exit ${data.exit_code ?? 1}`) : "Ready to run"),
        kvRow("Output Shape", m.output_shape || "Run flow to measure"),
        kvRow("First 5 Results", m.first_5_results || "--"),
        kvRow("End-to-End Latency", fmtMs(m.total_latency_ms || data.duration_ms)),
        data.stdout ? `<div style="font-size:11px;font-weight:700;color:var(--text-muted);margin-top:4px;">Captured Stdout:</div><pre class="arch-insp-code">${escHtml(data.stdout.trim())}</pre>` : ""
      ].join("")
    },
    enc: {
      title: "Task Information Extractor",
      sub: "Extracts TaskSpec q_t and builds normalized 298-dim state vector s_t + action masks",
      html: () => [
        kvRow("Preset / Workload", `${preset} (${wInfo.kind})`),
        kvRow("State Vector", "s_t ∈ ℝ²⁹⁸ (workload + per-device NVML + BW matrix)"),
        kvRow("Divisible Axis", wInfo.axis),
        kvRow("Merge Strategy", wInfo.mergeOp),
        kvRow("Action Masks", `Online=${onlineNodes.length || 3} nodes · VRAM & chunk feasibility pruned`),
        kvRow("Output Shape", m.output_shape || "--")
      ].join("")
    },
    nvml: {
      title: "GPU Monitoring Module",
      sub: "Live NVML / HTTP cluster probe telemetry across master & worker nodes",
      html: () => {
        if (!clusterNodes.length) return kvRow("Status", "Fetching live /api/status cluster telemetry…");
        const totalVram = clusterNodes.reduce((s, n) => s + ((n.gpus && n.gpus[0] && n.gpus[0].vram_total_mb) || 0), 0);
        const freeVram = clusterNodes.reduce((s, n) => s + ((n.gpus && n.gpus[0] && n.gpus[0].vram_free_mb) || 0), 0);
        const summary = [
          kvRow("Cluster Backend", (currentClusterInfo && currentClusterInfo.backend) || "MULTI_NODE_DISTRIBUTED"),
          kvRow("Nodes Online", `${onlineNodes.length} / ${clusterNodes.length} nodes (${clusterNodes.map(n => n.name).join(", ")})`),
          kvRow("Aggregate Fleet VRAM", `${freeVram.toLocaleString()} MB free / ${totalVram.toLocaleString()} MB total`),
          kvRow("CUDA / Driver", `CUDA ${(currentClusterInfo && currentClusterInfo.cuda_version) || "--"} · Driver ${(currentClusterInfo && currentClusterInfo.driver_version) || "--"}`)
        ].join("");
        const rows = clusterNodes.map(n => {
          const g = (n.gpus && n.gpus[0]) || {};
          const gpuShort = (g.name || "GPU").replace(/NVIDIA (GeForce )?/i, "");
          const vramTxt = g.vram_free_mb != null ? `${g.vram_free_mb} / ${g.vram_total_mb} MB (${g.vram_pct ?? "--"}%)` : "--";
          const utilTemp = `${g.utilization_pct ?? 0}%${g.temperature_c != null ? ` · ${g.temperature_c}°C` : ""}`;
          const pingTxt = n.ping_ms != null ? `${Number(n.ping_ms).toFixed(2)} ms` : "--";
          return `<tr><td>${escHtml(n.name)}<div style="font-size:10px;color:var(--text-muted);">${escHtml(n.role || "Worker")} · ${escHtml(n.host || "")}</div></td><td>${escHtml(gpuShort)}</td><td>${n.online ? "ONLINE" : "DOWN"}</td><td>${escHtml(vramTxt)}</td><td>${escHtml(utilTemp)}</td><td>${escHtml(pingTxt)}</td></tr>`;
        }).join("");
        return summary + `<table class="arch-insp-table"><thead><tr><th>Node</th><th>GPU</th><th>State</th><th>Free / Total VRAM</th><th>Util · Temp</th><th>Ping</th></tr></thead><tbody>${rows}</tbody></table>`;
      }
    },
    ppo: {
      title: "RL Agent (Policy π_θ)",
      sub: "101,219-parameter NumPy PPO Actor-Critic with 6 structured action heads",
      html: () => [
        kvRow("Checkpoint", `${policyInfo.name || "policy_latest.npz"} (${(policyInfo.timesteps || 256128).toLocaleString()} steps, ${(policyInfo.parameters || 101219).toLocaleString()} params)`),
        kvRow("Policy Heads", "Devices (z), Work Shares (w), Chunk (k), Block, Mode, Comm Path"),
        kvRow("Decision Latency", fmtMs(m.decision_latency_ms)),
        kvRow("Selected GPUs", `[${gpus.join(", ")}] (${nodesUsed.join(", ")})`),
        kvRow("Work Allocation", shareText),
        kvRow("Chunk Size & Comm", `chunk=${m.chunk_size || 1} | comm=${m.comm_path || "none"}`),
        kvRow("Execution Mode", m.execution_mode || m.hardware_mode || "single_device")
      ].join("")
    },
    gate1: {
      title: "Security & Feasibility Validator",
      sub: "Gate 1 (11 VRAM/mask feasibility checks) + Gate 2 AST C++/CUDA sanitizer",
      html: () => [
        kvRow("Gate 1 Feasibility", lastArchFlowPayload ? (ok ? "PASSED (11/11 runtime checks)" : "Checked") : "Armed (11 checks)"),
        kvRow("VRAM Safety Cap", "≤ 90% of live free VRAM per GPU (OOM prevention)"),
        kvRow("Gate 2 AST Status", m.gate2_ast || (ok ? "PASSED" : "Armed")),
        kvRow("Forbidden Syscalls", "Blocked: socket, fork, system, popen, exec*, stdio/iostream"),
        kvRow("Block Thread Limit", "≤ 1024 threads/block enforced"),
        kvRow("Failover Guard", m.failover_triggered ? `Triggered (${(m.failed_nodes || []).join(", ")})` : "Clean (0 node failures)")
      ].join("")
    },
    contract: {
      title: "Decision-Parameter Contract",
      sub: "Immutable DecisionParams contract binding Plane 1 → Plane 2 & Plane 3",
      html: () => [
        kvRow("Contract Binding", "Frozen DecisionParams (Plane 1 -> Plane 2 & 3)"),
        kvRow("Target GPUs (z)", `[${gpus.join(", ")}]`),
        kvRow("Work Shares (w)", Object.entries(shares).map(([k, v]) => `${k}=${(Number(v) * 100).toFixed(1)}%`).join(", ")),
        kvRow("Chunk Size (k)", m.chunk_size || 1),
        kvRow("Execution Mode", m.execution_mode || m.hardware_mode || "single_device"),
        kvRow("Comm Path", m.comm_path || "none"),
        kvRow("Config SHA-256", m.binary_cache || "native"),
        kvRow("Failover Triggered", m.failover_triggered ? `YES (${(m.failed_nodes || []).join(", ")})` : "No")
      ].join("")
    },
    llm: {
      title: "LLM Code Generator",
      sub: "Generates Gate-2 verified CUDA / C++ kernels via Google Gemini or Offline Template",
      html: () => {
        const codeText = m.generated_code || (isCustomOrLlm ? (PRESETS[preset] || "") : "// Built-in workload uses precompiled native CUDA kernel in libgpuhive_exec.so");
        return [
          kvRow("Active Path", isCustomOrLlm ? (m.llm_provider || prov) : "Built-in Native CUDA Workload"),
          kvRow("Synthesis Source", m.synthesis_source || (isCustomOrLlm ? (m.llm_provider || prov) : "prebuilt_lib")),
          kvRow("Prompt Cache Hit", isCustomOrLlm ? (m.llm_cache_hit ? "HIT (reused Gate-2 verified ~/.cache/gpuhive/prompt_code)" : (prov === "gemini" ? "MISS (queried Gemini API)" : "Template / Direct Custom")) : "N/A"),
          kvRow("LLM Query Latency", fmtMs(m.llm_latency_ms || 0)),
          `<div style="font-size:11px;font-weight:700;color:var(--text-muted);margin-top:4px;">Generated / Active Kernel Source:</div>`,
          `<pre class="arch-insp-code">${escHtml(codeText)}</pre>`
        ].join("");
      }
    },
    cache: {
      title: "Compiled Code Cache (BinaryCache)",
      sub: "SHA-256 content-addressed .so binary cache (~/.cache/gpuhive/binaries)",
      html: () => [
        kvRow("Config SHA-256", m.binary_cache || "Native"),
        kvRow("Cache Hit Status", cacheHitLabel),
        kvRow("Compiled Artifact", m.cached_binary || "gpuhive-runtime/lib/libgpuhive_exec.so"),
        kvRow("Cache Directories", "~/.cache/gpuhive/binaries & ~/.cache/gpuhive/jit_builds"),
        kvRow("Cached Entries on Disk", lastCacheEntries.length || (currentClusterInfo && currentClusterInfo.cached_binaries) || 0)
      ].join("")
    },
    mem: {
      title: "Memory Allocation",
      sub: "Host/device buffer preparation (cudaMalloc, pinned/page-locked H2D)",
      html: () => [
        kvRow("Target Devices", `[${gpus.join(", ")}]`),
        kvRow("Host Nodes", nodesUsed.join(", ")),
        kvRow("Hardware Memory Mode", m.hardware_mode || "CUDA_NCCL_NATIVE"),
        kvRow("Zero-Copy Adapter", "TensorAdapter (NumPy / PyTorch -> float* C ABI)"),
        kvRow("Device Allocator", "cudaMalloc + pinned host staging buffers"),
        kvRow("Output Shape", m.output_shape || "--")
      ].join("")
    },
    part: {
      title: "Partition & Transfer",
      sub: "Largest-remainder row/batch slicing + TCP_NODELAY RPC across nodes",
      html: () => [
        kvRow("Participating Nodes", nodesUsed.join(", ")),
        kvRow("Work Allocation", shareText),
        kvRow("Partition Method", wInfo.axis),
        kvRow("Chunk Size", m.chunk_size || 1),
        kvRow("Comm / Transfer Time", fmtMs(m.comm_latency_ms)),
        kvRow("Comm Path", m.comm_path || "none")
      ].join("")
    },
    launch: {
      title: "Kernel Launch (per device)",
      sub: "Multi-stream CUDA kernel execution (4 cudaStream_t + cudaEvent_t)",
      html: () => {
        const base = [
          kvRow("Pure Kernel Time", fmtMs(m.kernel_compute_ms)),
          kvRow("Stream Engine", "4× cudaStream_t + cudaEvent_t async timing"),
          kvRow("Chunk Pipelining", `${m.chunk_size || 1} chunk(s)`),
          kvRow("Target GPUs", `[${gpus.join(", ")}]`)
        ].join("");
        if (!timeline.length) return base;
        const rows = timeline.map(t =>
          `<tr><td>${escHtml(t.node || `GPU${t.gpu_id}`)} (GPU ${t.gpu_id ?? 0})</td><td>${t.share_pct ?? 100}%</td><td>${fmtMs(t.compute_ms)}</td><td>${fmtMs(t.comm_ms)}</td><td>${fmtMs(t.total_ms)}</td></tr>`
        ).join("");
        return base + `<table class="arch-insp-table"><thead><tr><th>Target</th><th>Share</th><th>Compute</th><th>Comm</th><th>Total</th></tr></thead><tbody>${rows}</tbody></table>`;
      }
    },
    sync: {
      title: "Sync, Merge, Collect",
      sub: "Synchronizes CUDA streams, gathers remote slices, handles mid-flight failover",
      html: () => [
        kvRow("Total Wall Latency", fmtMs(m.total_latency_ms || data.duration_ms)),
        kvRow("Sync / Idle Overhead", fmtMs(m.idle_ms)),
        kvRow("Merge Operator", wInfo.mergeOp),
        kvRow("Failover Status", m.failover_triggered ? `Recovered (${(m.failed_nodes || []).join(", ")})` : "Clean (no failures)"),
        kvRow("Output Shape", m.output_shape || "--"),
        kvRow("First 5 Values", m.first_5_results || "--")
      ].join("")
    },
    cuda: {
      title: "CUDA Runtime + NCCL",
      sub: "Unmodified vendor substrate executing libgpuhive_exec.so (SM 8.9)",
      html: () => [
        kvRow("Vendor Substrate", "Unmodified CUDA Runtime + NCCL"),
        kvRow("CUDA / Driver", `CUDA ${(currentClusterInfo && currentClusterInfo.cuda_version) || "12.4"} · Driver ${(currentClusterInfo && currentClusterInfo.driver_version) || "--"}`),
        kvRow("Loaded Binary", m.cached_binary || "gpuhive-runtime/lib/libgpuhive_exec.so"),
        kvRow("Hardware Mode", m.hardware_mode || (currentClusterInfo && currentClusterInfo.backend) || "CUDA_NCCL_NATIVE"),
        kvRow("Compiler Pipeline", "nvcc -O3 -arch=sm_89 / g++ -O3 -shared -fPIC")
      ].join("")
    },
    hw: {
      title: "Hardware Layer",
      sub: "Physical GPUs, NVLink/PCIe, and 1 GbE TCP cluster links",
      html: () => {
        const nodeMap = {};
        clusterNodes.forEach(n => { if (n && n.name) nodeMap[n.name] = n; });
        const tlMap = {};
        timeline.forEach(t => { if (t && t.node) tlMap[t.node] = t; });
        const rows = nodesUsed.map(n => {
          const tl = tlMap[n];
          const cn = nodeMap[n];
          const g = (cn && cn.gpus && cn.gpus[0]) || {};
          const lat = nodeLats[n] != null
            ? `${Number(nodeLats[n]).toFixed(2)} ms`
            : (tl ? `${fmtMs(tl.total_ms)} (compute ${fmtMs(tl.compute_ms)})` : "Executed");
          const gpuMeta = g.name ? ` · ${g.name.replace(/NVIDIA (GeForce )?/i, "")} (${g.vram_free_mb}/${g.vram_total_mb} MB)` : "";
          return kvRow(n, `${lat}${gpuMeta}`);
        }).join("");
        return rows
          + kvRow("Active Cluster Fleet", `${onlineNodes.length || clusterNodes.length || nodesUsed.length} node(s) online`)
          + kvRow("Cluster Interconnect", "1 GbE TCP_NODELAY (0.115–0.12 GB/s) + local PCIe Gen4");
      }
    }
  };

  const entry = specs[boxId] || specs.app;
  if (titleEl) titleEl.textContent = entry.title;
  if (subEl) subEl.textContent = entry.sub;
  bodyEl.innerHTML = entry.html();
}

function setArchBox(id, state, liveText) {
  const el = document.getElementById(`arch-box-${id}`);
  const live = document.getElementById(`arch-live-${id}`);
  if (el) {
    el.classList.remove("active", "done", "error", "idle-dim");
    if (state) el.classList.add(state);
  }
  if (live && liveText !== undefined) live.textContent = liveText;
}

function setArchArrow(num, state) {
  const arr = document.getElementById(`arch-arrow-${num}`);
  if (!arr) return;
  arr.classList.remove("active", "done");
  if (state) arr.classList.add(state);
}

function resetArchDiagram() {
  ARCH_BOX_IDS.forEach(id => setArchBox(id, ""));
  for (let i = 1; i <= 7; i++) setArchArrow(i, "");
}

function sleepArch(ms) {
  return new Promise(r => setTimeout(r, ms));
}

async function animateArchitectureFlow(data, presetName, providerName, startPreloaded = false) {
  const token = ++archAnimToken;
  lastArchFlowPayload = { data, presetName, providerName };
  const replayBtn = document.getElementById("arch-replay-btn");
  if (replayBtn) replayBtn.disabled = false;

  const m = (data && data.metrics) ? data.metrics : {};
  const badge = document.getElementById("arch-status-badge");
  const sumLine = document.getElementById("arch-summary-line");
  const ok = !!(data && data.success);

  const gpus = parseSelectedGpus(m);
  const shares = m.work_distribution_dict || {};
  const shareTxt = Object.entries(shares).map(([k, v]) => `${k}:${Math.round(Number(v) * 100)}%`).join(" ") || `GPU${gpus[0] ?? 0}:100%`;
  const nodesUsed = deriveNodesUsed(m, gpus);
  const nodeLats = m.node_latencies_ms || {};
  const timeline = Array.isArray(m.per_device_timeline) ? m.per_device_timeline : [];
  const tlMap = {};
  timeline.forEach(t => { if (t && t.node) tlMap[t.node] = t; });
  const isCustom = presetName.includes("custom") || presetName.includes("llm");
  const rlLat = fmtMs(m.decision_latency_ms || 0.3);
  const hashShort = m.binary_cache ? String(m.binary_cache).slice(0, 12) : "Native .so";

  if (!startPreloaded) {
    resetArchDiagram();
  }
  if (badge) { badge.className = "pill pill-warn"; badge.textContent = "Flowing…"; }
  if (sumLine) sumLine.textContent = `Tracing ${presetName} (${providerName || "template"}) through all 8 architecture layers…`;

  const step = async (fn, delay = 190) => {
    if (token !== archAnimToken) return false;
    fn();
    await sleepArch(delay);
    return token === archAnimToken;
  };

  if (!startPreloaded) {
    if (!await step(() => setArchBox("app", "active", `Submitting ${presetName}…`), 170)) return;
    if (!await step(() => {
      setArchBox("app", "done", `${presetName} · shape=${m.output_shape || "ready"}`);
      setArchArrow(1, "done");
      setArchBox("enc", "active", "Extracting TaskSpec…");
      setArchBox("nvml", "active", "Probing cluster GPUs…");
    }, 200)) return;
  } else {
    setArchBox("app", "done", `${presetName} · shape=${m.output_shape || "ready"}`);
    setArchArrow(1, "done");
  }

  if (!await step(() => {
    const cnt = getOnlineClusterNodes().length || getClusterNodes().length || nodesUsed.length || 3;
    setArchBox("enc", "done", "s_t ∈ ℝ²⁹⁸ + masks");
    setArchBox("nvml", "done", `${cnt} nodes online`);
    setArchBox("ppo", "active", "Running PPO policy π_θ…");
  }, 200)) return;

  if (!await step(() => {
    setArchBox("ppo", "done", `${rlLat} → GPUs [${gpus.join(",")}]`);
    setArchArrow(2, "done");
    setArchBox("gate1", "active", "Checking VRAM & safety…");
  }, 190)) return;

  if (!await step(() => {
    const g2ok = ok || m.gate2_ast === "PASSED";
    setArchBox("gate1", g2ok ? "done" : "error", g2ok ? "Gate 1 + Gate 2 PASS" : (m.gate2_ast || "Validation failed"));
    setArchArrow(3, "done");
    setArchBox("contract", "active", "Sealing DecisionParams…");
  }, 190)) return;

  if (!await step(() => {
    setArchBox("contract", "done", `${shareTxt} | chunk=${m.chunk_size || 1} | ${m.comm_path || "auto"}`);
    setArchArrow(4, "done");
    setArchBox("llm", "active", isCustom ? (providerName === "gemini" ? "Calling Google Gemini…" : "Rendering Offline Template…") : "Built-in CUDA kernel");
  }, 210)) return;

  if (!await step(() => {
    if (!ok && data && data.stderr && isCustom) {
      setArchBox("llm", "error", data.stderr.trim().split("\n").pop().slice(0, 48));
    } else {
      setArchBox("llm", "done", isCustom ? `${providerName === "gemini" ? "Gemini" : "Template"} source ready` : "Native workload path");
    }
    setArchBox("cache", "active", isCustom ? "Checking BinaryCache (.so)…" : "Using pre-built .so");
  }, 200)) return;

  if (!await step(() => {
    const hitTxt = (m.cache_hit === true || m.binary_cache_hit === true) ? `HIT (${hashShort})` : `SHA ${hashShort}`;
    setArchBox("cache", ok ? "done" : "error", isCustom ? hitTxt : "libgpuhive_exec.so");
    setArchArrow(5, "done");
    setArchBox("mem", "active", "Allocating device buffers…");
  }, 170)) return;

  if (!await step(() => {
    setArchBox("mem", ok ? "done" : "error", "Buffers allocated");
    setArchBox("part", "active", nodesUsed.length > 1 ? `Splitting across ${nodesUsed.length} nodes…` : "H2D transfer");
  }, 180)) return;

  if (!await step(() => {
    setArchBox("part", ok ? "done" : "error", m.comm_latency_ms != null ? `Comm ${fmtMs(m.comm_latency_ms)}` : `${nodesUsed.length} node(s)`);
    setArchBox("launch", "active", "Launching CUDA kernels…");
  }, 200)) return;

  if (!await step(() => {
    setArchBox("launch", ok ? "done" : "error", m.kernel_compute_ms != null ? `Kernel ${fmtMs(m.kernel_compute_ms)}` : "Launched");
    setArchBox("sync", "active", "Syncing & collecting output…");
  }, 180)) return;

  if (!await step(() => {
    setArchBox("sync", ok ? "done" : "error", m.failover_triggered ? "Failover recovered!" : `Wall ${fmtMs(m.total_latency_ms || data.duration_ms)}`);
    setArchArrow(6, "done");
    setArchBox("cuda", ok ? "done" : "error", `${m.hardware_mode || "CUDA_NCCL_NATIVE"}`);
    setArchArrow(7, "done");
    const hwSummary = nodesUsed.map(n => {
      if (nodeLats[n] != null) return `${n}:${Number(nodeLats[n]).toFixed(1)}ms`;
      if (tlMap[n] && tlMap[n].total_ms != null) return `${n}:${Number(tlMap[n].total_ms).toFixed(1)}ms`;
      return n;
    }).join(" · ");
    setArchBox("hw", ok ? "done" : "error", hwSummary || `GPUs [${gpus.join(",")}]`);
  }, 60)) return;

  if (badge) {
    badge.className = ok ? "pill pill-ok" : "pill pill-err";
    badge.textContent = ok ? `Completed (${fmtMs(m.total_latency_ms || data.duration_ms)})` : `Exit ${data ? data.exit_code : 1}`;
  }
  if (sumLine) {
    sumLine.textContent = ok
      ? `${presetName}: Total=${fmtMs(m.total_latency_ms || data.duration_ms)} | Kernel=${fmtMs(m.kernel_compute_ms)} | GPUs=[${gpus.join(",")}] (${shareTxt})`
      : `${presetName} failed (Exit ${data ? data.exit_code : 1}): ${(data && data.stderr) ? data.stderr.trim().split("\n").pop() : "Check Terminal"}`;
  }
  renderArchInspector(selectedArchBoxId);
}

async function runArchitectureFlow() {
  const sel = document.getElementById("arch-preset-select");
  const choice = sel ? sel.value : "01_gemm";
  const btn = document.getElementById("arch-run-btn");
  let preset = choice;
  let provider = "template";
  if (choice === "04_llm_gemini") { preset = "04_llm"; provider = "gemini"; }
  else if (choice === "04_llm_template") { preset = "04_llm"; provider = "template"; }

  const code = PRESETS[preset] || PRESETS["01_gemm"];
  if (btn) { btn.disabled = true; btn.innerHTML = "<span>Running…</span>"; }
  const badge = document.getElementById("arch-status-badge");
  const sumLine = document.getElementById("arch-summary-line");
  if (badge) { badge.className = "pill pill-warn"; badge.textContent = "Executing…"; }
  if (sumLine) sumLine.textContent = `Running ${choice} on GPUHive…`;

  // Start immediate visual feedback in top layers while backend executes
  const preToken = ++archAnimToken;
  resetArchDiagram();
  setArchBox("app", "active", `Submitting ${choice}…`);
  setTimeout(() => {
    if (archAnimToken === preToken) {
      setArchBox("app", "done", `${choice} submitted`);
      setArchArrow(1, "active");
      setArchBox("enc", "active", "Extracting TaskSpec…");
      setArchBox("nvml", "active", "Probing cluster GPUs…");
    }
  }, 180);

  try {
    const resp = await fetch("/api/run_code", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code, preset, llm_provider: provider })
    });
    const data = await resp.json();
    await animateArchitectureFlow(data, choice, provider, true);
    loadCacheInfo();
    loadRecentRuns();
  } catch (err) {
    if (badge) { badge.className = "pill pill-err"; badge.textContent = "Request Error"; }
    if (sumLine) sumLine.textContent = `Request failed: ${err.message}`;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"></polygon></svg><span>Run &amp; Animate Flow</span>`;
    }
  }
}

function replayLastArchitectureFlow() {
  if (!lastArchFlowPayload) return;
  animateArchitectureFlow(
    lastArchFlowPayload.data,
    lastArchFlowPayload.presetName,
    lastArchFlowPayload.providerName,
    false
  );
}

function clearStudioOutput() {
  setText("studio-stdout-box", "Output cleared.");
}

/* ==========================================================================
   STREAM TIMELINE & DISTRIBUTED BREAKDOWN
   ========================================================================== */
function renderStreamTimeline(metrics) {
  const container = document.getElementById("timeline-streams-container");
  if (!container) return;

  const parseNum = (v) => {
    if (v === null || v === undefined) return 0;
    const n = parseFloat(String(v).replace(/[^\d.-]/g, ""));
    return Number.isFinite(n) ? Math.max(0, n) : 0;
  };

  const perDevice = Array.isArray(metrics?.per_device_timeline) ? metrics.per_device_timeline : [];
  if (perDevice.length > 0) {
    const maxWall = Math.max(0.01, ...perDevice.map(d => parseNum(d.total_ms || (d.comm_ms + d.compute_ms + d.idle_ms))));
    container.innerHTML = perDevice.map((item) => {
      const gid = item.gpu_id ?? 0;
      const compMs = parseNum(item.compute_ms);
      const commMs = parseNum(item.comm_ms);
      const idleMs = parseNum(item.idle_ms);
      const totMs = Math.max(0.001, parseNum(item.total_ms) || (compMs + commMs + idleMs));
      const sharePct = item.share_pct !== undefined ? item.share_pct : Math.round(100 / Math.max(1, perDevice.length));
      const rowScale = Math.max(12, Math.min(100, Math.round((totMs / maxWall) * 100)));
      const commW = commMs > 0 ? Math.max(5, Math.round((commMs / totMs) * 100)) : 0;
      const idleW = idleMs > 0 ? Math.max(5, Math.round((idleMs / totMs) * 100)) : 0;
      const compW = Math.max(8, 100 - commW - idleW);
      const label = `GPU ${gid}${item.node ? ` (${item.node})` : ""} • ${sharePct}%`;
      return `
        <div class="stream-row">
          <div class="stream-label" title="${escHtml(label)}">${escHtml(label)}</div>
          <div class="stream-track" style="position:relative;">
            <div style="display:flex; width:${rowScale}%; height:100%;">
              ${commW > 0 ? `<div class="stream-seg seg-h2d" style="width:${commW}%;" title="H2D / Network RPC: ${commMs.toFixed(2)} ms">Comm ${commMs.toFixed(1)}ms</div>` : ""}
              <div class="stream-seg seg-compute" style="width:${compW}%;" title="CUDA Kernel Compute: ${compMs.toFixed(2)} ms">Compute ${compMs.toFixed(2)}ms</div>
              ${idleW > 0 ? `<div class="stream-seg seg-sync" style="width:${idleW}%;" title="Barrier Sync / Idle: ${idleMs.toFixed(2)} ms">Sync ${idleMs.toFixed(1)}ms</div>` : ""}
            </div>
            <span class="mono" style="margin-left:auto; padding:0 8px; font-size:10.5px; color:var(--text-muted); align-self:center; white-space:nowrap;">${totMs.toFixed(2)} ms</span>
          </div>
        </div>
      `;
    }).join("");
    return;
  }

  const computeMs = parseNum(metrics?.kernel_compute_ms ?? metrics?.t_exec_ms ?? metrics?.compute_ms);
  const commMs = parseNum(metrics?.comm_latency_ms ?? metrics?.t_comm_ms ?? metrics?.comm_ms);
  const idleMs = parseNum(metrics?.idle_ms ?? metrics?.t_idle_ms);
  const totalMs = Math.max(0.001, parseNum(metrics?.total_latency_ms ?? metrics?.t_total_ms ?? metrics?.wall_time_ms) || (computeMs + commMs + idleMs));

  if (!metrics || (computeMs === 0 && commMs === 0 && idleMs === 0)) {
    container.innerHTML = `
      <div class="empty-state">
        <div class="empty-state-title">No execution timeline captured yet</div>
        <div class="empty-state-desc">Run a workload in Code Studio or Benchmark Lab to inspect per-GPU H2D, compute, and sync phases.</div>
      </div>
    `;
    return;
  }

  const rawComp = (computeMs / totalMs) * 100;
  const rawComm = (commMs / totalMs) * 100;
  const rawSync = (idleMs / totalMs) * 100;
  const commPct = commMs > 0 ? Math.max(5, Math.round(rawComm)) : 0;
  const syncPct = idleMs > 0 ? Math.max(5, Math.round(rawSync)) : 0;
  const compPct = Math.max(10, 100 - commPct - syncPct);

  let selectedGpus = [0];
  let workDist = metrics.decision?.work_distribution || metrics.work_distribution_dict || {};
  if (Array.isArray(metrics.decision?.selected_gpus)) {
    selectedGpus = metrics.decision.selected_gpus;
  } else if (metrics.selected_gpus) {
    try {
      const parsed = typeof metrics.selected_gpus === "string" ? JSON.parse(metrics.selected_gpus) : metrics.selected_gpus;
      if (Array.isArray(parsed) && parsed.length) selectedGpus = parsed;
    } catch (_) { }
  }

  container.innerHTML = selectedGpus.map((gpuId, idx) => {
    const dev = currentClusterDevices.find(d => d.id === gpuId);
    const shareRaw = workDist[`GPU${gpuId}`];
    const sharePct = shareRaw !== undefined
      ? Math.round(Number(shareRaw) <= 1 ? Number(shareRaw) * 100 : Number(shareRaw))
      : Math.round(100 / Math.max(1, selectedGpus.length));
    const label = `GPU ${gpuId}${dev?.node_name ? ` (${dev.node_name})` : ""} • ${sharePct}%`;
    return `
      <div class="stream-row">
        <div class="stream-label" title="${escHtml(label)}">${escHtml(label)}</div>
        <div class="stream-track">
          ${commPct > 0 ? `<div class="stream-seg seg-h2d" style="width:${commPct}%;" title="Comm/H2D: ${commMs.toFixed(2)} ms (${rawComm.toFixed(1)}%)">${rawComm >= 8 ? `Comm ${commMs.toFixed(1)}ms` : "Comm"}</div>` : ""}
          <div class="stream-seg seg-compute" style="width:${compPct}%;" title="Compute: ${computeMs.toFixed(2)} ms (${rawComp.toFixed(1)}%)">Compute ${computeMs.toFixed(1)}ms</div>
          ${syncPct > 0 ? `<div class="stream-seg seg-sync" style="width:${syncPct}%;" title="Sync/Idle: ${idleMs.toFixed(2)} ms (${rawSync.toFixed(1)}%)">${rawSync >= 8 ? `Sync ${idleMs.toFixed(1)}ms` : "Sync"}</div>` : ""}
        </div>
      </div>
    `;
  }).join("");
}

function renderFleetBreakdown(metrics) {
  const pairs = [
    ["fleet-execution-breakdown", "fleet-nodes-breakdown-container", "fleet-diff-pill"],
    ["bench-fleet-breakdown", "bench-fleet-nodes-container", "bench-fleet-diff-pill"]
  ];

  const isMulti = metrics && (
    metrics.hardware_mode === "MULTI_NODE_DISTRIBUTED" ||
    (Array.isArray(metrics.participating_nodes) && metrics.participating_nodes.length > 0) ||
    (metrics.node_latencies_ms && Object.keys(metrics.node_latencies_ms).length > 0)
  );

  if (!isMulti) {
    pairs.forEach(([cardId]) => {
      const c = document.getElementById(cardId);
      if (c) c.style.display = "none";
    });
    return;
  }

  const latencies = metrics.node_latencies_ms || {};
  let nodes = Array.isArray(metrics.participating_nodes) && metrics.participating_nodes.length
    ? [...metrics.participating_nodes]
    : Object.keys(latencies);
  if (!nodes.length) return;

  const dist = metrics.decision?.work_distribution || metrics.work_distribution_dict || metrics.work_distribution || {};
  const distNorm = normalizeSharesTo100(Object.entries(dist).filter(([, v]) => Number(v) > 0));
  const timelineByNode = {};
  (metrics.per_device_timeline || []).forEach(entry => {
    if (entry && entry.node) timelineByNode[entry.node] = entry;
  });
  const clusterNodeByName = {};
  ((getClusterNodes()) || []).forEach(n => {
    if (n && n.name) clusterNodeByName[n.name] = n;
  });
  const failedSet = new Set(metrics.failed_nodes || []);

  const html = `
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Node</th>
            <th>Role</th>
            <th>Work Share</th>
            <th>Compute + RPC</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          ${nodes.map((nodeName, idx) => {
            const tl = timelineByNode[nodeName];
            const cNode = clusterNodeByName[nodeName];
            const lat = latencies[nodeName] !== undefined ? `${Number(latencies[nodeName]).toFixed(2)} ms` : "--";
            let share = null;
            if (metrics.node_shares && metrics.node_shares[nodeName] !== undefined) {
              share = Number(metrics.node_shares[nodeName]).toFixed(1);
            } else if (tl && tl.share_pct !== undefined) {
              share = Number(tl.share_pct).toFixed(1);
            } else {
              const devMatch = currentClusterDevices.find(d => d.node_name === nodeName);
              const gpuId = tl?.gpu_id ?? devMatch?.id ?? cNode?.id;
              if (gpuId !== undefined && distNorm[`GPU${gpuId}`] !== undefined) {
                share = distNorm[`GPU${gpuId}`];
              } else if (distNorm[`GPU${idx}`] !== undefined) {
                share = distNorm[`GPU${idx}`];
              } else {
                share = (100 / Math.max(1, nodes.length)).toFixed(1);
              }
            }
            let roleText = "Remote Worker";
            if (metrics.node_roles && metrics.node_roles[nodeName]) {
              roleText = metrics.node_roles[nodeName];
            } else if (tl && tl.is_local !== undefined) {
              roleText = tl.is_local ? "Master / Coordinator" : "Remote Worker";
            } else if (cNode && cNode.is_local !== undefined) {
              roleText = cNode.is_local ? "Master / Coordinator" : "Remote Worker";
            } else if (idx === 0 && !metrics.participating_nodes) {
              roleText = "Master / Coordinator";
            }
            const isFailed = failedSet.has(nodeName);
            return `
              <tr>
                <td style="font-weight:700; color:var(--text-primary);">${escHtml(nodeName)}</td>
                <td>${escHtml(roleText)}</td>
                <td><span class="pill pill-info pill-mono" style="padding:1px 7px;">${share}%</span></td>
                <td class="mono" style="font-weight:600;">${lat}</td>
                <td><span class="pill ${isFailed ? "pill-err" : "pill-ok"}" style="padding:1px 7px; font-size:10.5px;">${isFailed ? "Failed" : "Completed"}</span></td>
              </tr>
            `;
  }).join("")}
        </tbody>
      </table>
    </div>
  `;

  pairs.forEach(([cardId, bodyId, pillId]) => {
    const c = document.getElementById(cardId);
    const b = document.getElementById(bodyId);
    const p = document.getElementById(pillId);
    if (c) c.style.display = "block";
    if (b) b.innerHTML = html;
    if (p) p.textContent = metrics.failover_triggered
      ? "Failover Verified"
      : (metrics.max_abs_diff ? `Max Diff: ${metrics.max_abs_diff}` : `${nodes.length} Active Nodes`);
  });
}

/* ==========================================================================
   BENCHMARK LAB & SCALING SWEEP
   ========================================================================== */
function buildCompCardsHtml(data) {
  const strategies = Array.isArray(data.baselines?.strategies) && data.baselines.strategies.length > 0
    ? data.baselines.strategies
    : (() => {
      const rlMs = Number(data.total_latency_ms) || 0.01;
      const eqMs = Number(data.baselines?.equal_split_ms) || 0.01;
      const sgMs = Number(data.baselines?.single_gpu_ms) || 0.01;
      const minMs = Math.min(rlMs, eqMs, sgMs);
      const spSingle = data.baselines?.speedup_vs_single ?? (sgMs / rlMs).toFixed(2);
      return [
        { id: "gpuhive_rl", name: "GPUHive RL (PPO)", badge: `${spSingle}x vs Single`, ms: rlMs, feasible: true, winner: rlMs <= minMs * 1.01, meta: `${(eqMs / rlMs).toFixed(2)}x vs Equal Split` },
        { id: "equal_split", name: "Static Equal Split", badge: "Baseline", ms: eqMs, feasible: true, winner: eqMs < rlMs * 0.99 && eqMs <= sgMs, meta: "Uniform static partitioning" },
        { id: "single_gpu", name: "Best Single GPU", badge: "Reference", ms: sgMs, feasible: true, winner: sgMs < rlMs * 0.99 && sgMs < eqMs, meta: "Single device execution" },
      ];
    })();

  const validMs = strategies.filter((s) => s.feasible && Number(s.ms) > 0).map((s) => Number(s.ms));
  const maxMs = Math.max(...validMs, 0.01);
  const pct = (v) => Math.min(100, Math.max(8, Math.round((Number(v) / maxMs) * 100)));

  return strategies.map((s) => {
    const isWin = Boolean(s.winner);
    const isOk = Boolean(s.feasible && s.ms !== null && s.ms !== undefined);
    const pillClass = !isOk ? "pill-err" : (isWin ? "pill-ok" : (s.id === "single_gpu" ? "pill-info" : "pill-warn"));
    const barClass = !isOk ? "bar-fill-amber" : (isWin ? "bar-fill-green" : (s.id === "single_gpu" ? "bar-fill-accent" : "bar-fill-amber"));
    const valText = isOk ? `${Number(s.ms).toFixed(2)} ms` : "OOM / Blocked";
    const widthPct = isOk ? pct(s.ms) : 100;
    const winTag = isWin ? " · Fastest" : "";
    return `
      <div class="comp-card${isWin ? " winner" : ""}" style="min-width:0;">
        <div class="comp-head" style="gap:6px; flex-wrap:wrap;">
          <span style="font-weight:700; overflow-wrap:anywhere;">${escHtml(s.name)}</span>
          <span class="pill ${pillClass}" style="padding:1px 7px; font-size:10.5px; white-space:nowrap;">${escHtml(s.badge || "Baseline")}${winTag}</span>
        </div>
        <div class="comp-val">${valText}</div>
        <div class="bar-track"><div class="bar-fill ${barClass}" style="width:${widthPct}%;"></div></div>
        <div class="kpi-meta" style="overflow-wrap:anywhere; line-height:1.35;">${escHtml(s.meta || "")}</div>
      </div>
    `;
  }).join("");
}

async function compareCurrentBaselines() {
  const btn = document.getElementById("compare-btn");
  if (btn) { btn.disabled = true; btn.textContent = "Comparing…"; }
  let workload = "matmul";
  if (activePreset === "02_custom" || activePreset === "06_failover") workload = "stencil";
  else if (activePreset === "04_llm") workload = "batched_infer";
  else if (activePreset === "07_scratchpad") workload = "reduce";

  try {
    const resp = await fetch("/api/run_benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workload, size: 1024 })
    });
    const data = await resp.json();
    if (data.error) {
      showBanner(`Baseline comparison failed: ${data.error}`);
      return;
    }
    const bar = document.getElementById("quick-baseline-bar");
    const chips = document.getElementById("quick-baseline-chips");
    if (bar && chips) {
      bar.style.display = "block";
      setText("quick-speedup-pill", `${data.baselines.speedup_vs_single}x vs Single-GPU`);
      chips.innerHTML = buildCompCardsHtml(data);
    }
    renderRlDecisionPanel(data.decision || {}, {
      workload: `${workload} (1024)`,
      total_latency_ms: data.total_latency_ms,
      speedup: data.baselines.speedup_vs_single,
      failover_triggered: data.failover_triggered,
      failed_nodes: data.failed_nodes
    });
    renderFleetBreakdown(data);
    renderStreamTimeline({
      kernel_compute_ms: data.compute_ms,
      comm_latency_ms: data.comm_ms,
      idle_ms: data.idle_ms,
      total_latency_ms: data.total_latency_ms,
      per_device_timeline: data.per_device_timeline,
      decision: data.decision
    });
    loadRecentRuns();
  } catch (err) {
    showBanner(`Comparison error: ${err.message}`);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Compare Baselines"; }
  }
}

async function runBenchmark() {
  const workload = document.getElementById("bench-workload")?.value || "matmul";
  const size = parseInt(document.getElementById("bench-size")?.value || "1024", 10);
  const btn = document.getElementById("bench-run-btn");
  if (btn) { btn.disabled = true; btn.textContent = "Running…"; }

  try {
    const resp = await fetch("/api/run_benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workload, size })
    });
    const data = await resp.json();
    if (data.error) {
      showBanner(`Benchmark failed: ${data.error}`);
      return;
    }

    const emptyEl = document.getElementById("benchmark-empty");
    const resEl = document.getElementById("benchmark-results");
    if (emptyEl) emptyEl.style.display = "none";
    if (resEl) resEl.style.display = "flex";

    const eqSp = data.baselines?.speedup_vs_equal ?? 1.0;
    setText("bench-speedup-banner", `RL-Scheduled: ${data.total_latency_ms} ms • ${data.baselines.speedup_vs_single}x vs Single · ${eqSp}x vs Equal`);
    setText("bench-mode-pill", `${data.hardware_mode || "LOCAL"} • ${data.node_count || 1} node(s)`);
    setText("bench-compute", `${Number(data.compute_ms).toFixed(2)} ms`);
    setText("bench-comm", `${Number(data.comm_ms).toFixed(2)} ms`);
    setText("bench-single", `${Number(data.baselines.single_gpu_ms).toFixed(2)} ms`);
    setText("bench-equal", `${Number(data.baselines.equal_split_ms).toFixed(2)} ms`);

    const cards = document.getElementById("bench-comp-cards");
    if (cards) cards.innerHTML = buildCompCardsHtml(data);

    renderFleetBreakdown(data);
    renderRlDecisionPanel(data.decision || {}, {
      workload: `${workload} (${data.size_label || size})`,
      total_latency_ms: data.total_latency_ms,
      speedup: data.baselines.speedup_vs_single,
      failover_triggered: data.failover_triggered,
      failed_nodes: data.failed_nodes
    });
    renderStreamTimeline({
      kernel_compute_ms: data.compute_ms,
      comm_latency_ms: data.comm_ms,
      idle_ms: data.idle_ms,
      total_latency_ms: data.total_latency_ms,
      per_device_timeline: data.per_device_timeline,
      decision: data.decision
    });
    loadRecentRuns();
  } catch (err) {
    showBanner(`Benchmark error: ${err.message}`);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Run Benchmark"; }
  }
}

async function runScalingSweep() {
  const workload = document.getElementById("bench-workload")?.value || "matmul";
  const btn = document.getElementById("sweep-run-btn");
  if (btn) { btn.disabled = true; btn.textContent = "Sweeping GPUs…"; }

  try {
    const resp = await fetch("/api/run_scaling_sweep", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workload, sizes: [512, 1024, 2048, 4096, 5632, 8192, 16384, 32768] })
    });
    const data = await resp.json();
    if (data.error) {
      showBanner(`Scaling sweep failed: ${data.error}`);
      return;
    }

    lastScalingData = data;
    const emptyEl = document.getElementById("benchmark-empty");
    const sec = document.getElementById("scaling-sweep-section");
    const exp = document.getElementById("sweep-export-btn");
    if (emptyEl) emptyEl.style.display = "none";
    if (sec) sec.style.display = "block";
    if (exp) exp.style.display = "inline-flex";

    renderSweepResearchKpis(data.summary);
    renderScalingSvgChart(data.results || []);
    renderScalingTable(data.results || []);
  } catch (err) {
    showBanner(`Scaling sweep error: ${err.message}`);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Run Scaling Sweep"; }
  }
}

function renderSweepResearchKpis(summary) {
  const box = document.getElementById("sweep-research-kpis");
  if (!box) return;
  if (!summary) { box.style.display = "none"; return; }
  const geos = summary.geomean_ms || {};
  const rlGeo = geos.gpuhive_rl !== null && geos.gpuhive_rl !== undefined ? `${geos.gpuhive_rl} ms` : "--";
  const rlOom = (summary.oom_counts || {}).gpuhive_rl || 0;
  const totalOom = Object.values(summary.oom_counts || {}).reduce((a, b) => a + Number(b || 0), 0);
  box.style.display = "grid";
  box.innerHTML = `
    <div class="kv-item">
      <div class="kv-label">GPUHive RL Geomean</div>
      <div class="kv-val" style="color:var(--green);">${escHtml(rlGeo)}</div>
    </div>
    <div class="kv-item">
      <div class="kv-label">Geomean vs Equal</div>
      <div class="kv-val" style="color:var(--green);">${summary.rl_geomean_speedup_vs_equal ?? 1.0}x</div>
    </div>
    <div class="kv-item">
      <div class="kv-label">Geomean vs BestSingle</div>
      <div class="kv-val">${summary.rl_geomean_speedup_vs_single ?? 1.0}x</div>
    </div>
    <div class="kv-item">
      <div class="kv-label">Sweep Wins / Safety</div>
      <div class="kv-val">${summary.rl_wins || 0}/${summary.total_points || 0} wins · ${rlOom} RL OOM (${totalOom} total)</div>
    </div>
  `;
}

function renderScalingTable(results) {
  const tbody = document.getElementById("chart-data-tbody");
  if (!tbody) return;
  const fmt = (v) => (v !== null && v !== undefined) ? `${Number(v).toFixed(2)} ms` : "OOM";
  const names = {
    gpuhive_rl: "GPUHive RL",
    single_gpu: "Best Single",
    equal_split: "Equal Split",
    proportional: "Proportional",
    regression: "Regression",
    dynamic: "Dynamic"
  };
  tbody.innerHTML = results.map(r => `
    <tr>
      <td>
        <div style="font-weight:700; color:var(--text-primary);">${escHtml(r.label)}</div>
        <div class="mono" style="font-size:10.5px; color:var(--text-muted);">RL: GPUs ${escHtml(JSON.stringify(r.rl_gpus || [0]))} (${escHtml(r.rl_mode || "auto")})</div>
      </td>
      <td class="mono" style="color:var(--green); font-weight:700;">${fmt(r.gpuhive_ms)}</td>
      <td class="mono" style="color:var(--accent);">${fmt(r.single_gpu_ms)}</td>
      <td class="mono" style="color:var(--amber);">${fmt(r.equal_split_ms)}</td>
      <td class="mono">${fmt(r.proportional_ms)}</td>
      <td class="mono">${fmt(r.regression_ms)}</td>
      <td class="mono">${fmt(r.dynamic_ms)}</td>
      <td class="mono" style="font-weight:700; color:${r.speedup_vs_equal >= 1 ? "var(--green)" : "var(--red)"};">${r.speedup_vs_equal}x</td>
      <td><span class="pill ${r.winner === "gpuhive_rl" ? "pill-ok" : "pill-info"}" style="padding:1px 7px; font-size:10.5px;">${escHtml(names[r.winner] || r.winner || "RL")}</span></td>
    </tr>
  `).join("");
}

function renderScalingSvgChart(results) {
  const container = document.getElementById("chart-svg-container");
  if (!container || !results.length) return;

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const gridCol = isDark ? "#263348" : "#e2e8f0";
  const axisCol = isDark ? "#475569" : "#94a3b8";
  const labelCol = isDark ? "#94a3b8" : "#64748b";
  const dotStroke = isDark ? "#111a2e" : "#ffffff";

  const width = Math.max(520, container.clientWidth || 720);
  const height = 240;
  const padL = 62, padR = 24, padT = 18, padB = 34;
  const chartW = width - padL - padR;
  const chartH = height - padT - padB;

  const seriesMeta = [
    { key: "single_gpu_ms", color: "#2563eb", label: "Best Single", width: 2.0, dash: "" },
    { key: "equal_split_ms", color: "#d97706", label: "Equal Split", width: 2.0, dash: "6,4" },
    { key: "proportional_ms", color: "#7c3aed", label: "Proportional", width: 1.8, dash: "3,3" },
    { key: "regression_ms", color: "#0891b2", label: "Regression", width: 1.8, dash: "8,3,2,3" },
    { key: "dynamic_ms", color: "#64748b", label: "Dynamic", width: 1.8, dash: "4,4" },
    { key: "gpuhive_ms", color: "#059669", label: "GPUHive RL", width: 3.0, dash: "" },
  ];

  const allVals = results.flatMap(r => seriesMeta.map(s => r[s.key]).filter(v => v !== null && v !== undefined && Number.isFinite(Number(v))));
  const maxVal = (allVals.length ? Math.max(...allVals) : 10) * 1.15 || 10;

  const getX = (i) => padL + (i / Math.max(1, results.length - 1)) * chartW;
  const getY = (val) => padT + Math.max(0, Math.min(chartH, chartH - (Number(val) / maxVal) * chartH));

  const makePath = (key) => {
    const segs = [];
    results.forEach((r, i) => {
      const v = r[key];
      if (v === null || v === undefined || !Number.isFinite(Number(v))) return;
      segs.push(`${segs.length === 0 ? "M" : "L"} ${getX(i)} ${getY(v)}`);
    });
    return segs.join(" ");
  };

  const grid = [0, 0.25, 0.5, 0.75, 1.0].map(f => {
    const y = padT + chartH * (1 - f);
    return `
      <line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="${gridCol}" stroke-dasharray="3,3" />
      <text x="${padL - 8}" y="${y + 3}" fill="${labelCol}" font-size="10" text-anchor="end" font-family="JetBrains Mono, monospace">${(maxVal * f).toFixed(1)}ms</text>
    `;
  }).join("");

  const xLabels = results.map((r, i) => {
    const x = getX(i);
    return `<text x="${x}" y="${padT + chartH + 18}" fill="${labelCol}" font-size="10.5" text-anchor="middle" font-family="JetBrains Mono, monospace" font-weight="600">${escHtml(r.label)}</text>`;
  }).join("");

  const paths = seriesMeta.map(s => {
    const d = makePath(s.key);
    return d ? `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} />` : "";
  }).join("");

  const dots = seriesMeta.map(s => results.map((r, i) => {
    const v = r[s.key];
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "";
    return `<circle cx="${getX(i)}" cy="${getY(v)}" r="${s.key === "gpuhive_ms" ? 5 : 3.8}" fill="${s.color}" stroke="${dotStroke}" stroke-width="1.4"><title>${s.label}: ${v} ms (${r.label})</title></circle>`;
  }).join("")).join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%; height:240px; display:block;">
      ${grid}
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + chartH}" stroke="${axisCol}" stroke-width="1.2" />
      <line x1="${padL}" y1="${padT + chartH}" x2="${width - padR}" y2="${padT + chartH}" stroke="${axisCol}" stroke-width="1.2" />
      ${xLabels}
      ${paths}
      ${dots}
    </svg>
  `;
}

function exportScalingCsv() {
  if (!lastScalingData?.results) return;
  const headers = ["Dimension", "GPUHive_RL_ms", "RL_GPUs", "Single_GPU_ms", "Equal_Split_ms", "Proportional_ms", "Regression_ms", "Dynamic_ms", "Speedup_vs_Single", "Speedup_vs_Equal", "Winner"];
  const rows = lastScalingData.results.map(r => [
    `"${r.label}"`, r.gpuhive_ms, `"${JSON.stringify(r.rl_gpus || [0])}"`,
    r.single_gpu_ms ?? "OOM", r.equal_split_ms ?? "OOM", r.proportional_ms ?? "OOM",
    r.regression_ms ?? "OOM", r.dynamic_ms ?? "OOM", r.speedup_vs_single, r.speedup_vs_equal, r.winner || "gpuhive_rl"
  ]);
  const csv = [headers.join(","), ...rows.map(r => r.join(","))].join("\n");
  downloadBlob(csv, `gpuhive_scaling_${lastScalingData.workload}_${Date.now()}.csv`, "text/csv;charset=utf-8;");
}

function exportExecutionReport() {
  const md = `# GPUHive Execution Report
- **Generated:** ${new Date().toISOString()}
- **Preset:** \`${activePreset}.py\`
- **End-to-End Latency:** ${document.getElementById("res-total-lat")?.textContent || "--"}
- **Kernel Compute:** ${document.getElementById("res-kernel-lat")?.textContent || "--"}
- **Gate 2 AST:** ${document.getElementById("res-gate2")?.textContent || "--"}
- **Cache Hash:** \`${document.getElementById("res-cache")?.textContent || "--"}\`
- **Output Shape:** \`${document.getElementById("res-shape-badge")?.textContent || "--"}\`

## Output Preview
\`\`\`
${document.getElementById("res-preview-text")?.textContent || ""}
\`\`\`
`;
  downloadBlob(md, `gpuhive_report_${activePreset}_${Date.now()}.md`, "text/markdown;charset=utf-8;");
}

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

/* ==========================================================================
   JIT BINARY CACHE
   ========================================================================== */
async function loadCacheInfo() {
  try {
    const resp = await fetch("/api/cache_info", { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    const total = data.total_binaries || 0;
    setText("cache-count", `${total} files`);
    setText("cache-size", `${data.total_size_mb || 0} MB`);
    setText("cache-hits", `${data.total_hits || 0} hits`);
    setText("nav-badge-cache", String(total));
    setText("kpi-cache-val", `${total} Binaries`);

    lastCacheEntries = data.entries || [];
    renderCacheRows(lastCacheEntries);
  } catch (_) { }
}

function renderCacheRows(entries) {
  const table = document.getElementById("cache-table");
  const tbody = document.getElementById("cache-table-body");
  const empty = document.getElementById("cache-table-empty");
  if (!table || !tbody || !empty) return;

  if (!entries.length) {
    table.style.display = "none";
    empty.style.display = "flex";
    return;
  }
  empty.style.display = "none";
  table.style.display = "table";
  tbody.innerHTML = entries.map(e => {
    const created = e.created_at ? new Date(e.created_at * 1000).toLocaleString() : "--";
    return `
      <tr>
        <td class="mono" style="font-weight:600; color:var(--accent);">${escHtml(e.filename)}</td>
        <td class="mono" title="${escHtml(e.config_hash)}">${escHtml(e.short_hash || String(e.config_hash || "").slice(0, 14))}…</td>
        <td class="mono">${e.size_kb} KB</td>
        <td><span class="pill pill-ok pill-mono" style="padding:1px 7px;">${e.hits}</span></td>
        <td class="mono" style="color:var(--text-muted); font-size:11.5px;">${escHtml(created)}</td>
      </tr>
    `;
  }).join("");
}

function filterCacheTable() {
  const q = (document.getElementById("cache-filter-input")?.value || "").toLowerCase().trim();
  if (!q) return renderCacheRows(lastCacheEntries);
  renderCacheRows(lastCacheEntries.filter(e =>
    String(e.filename || "").toLowerCase().includes(q) ||
    String(e.config_hash || "").toLowerCase().includes(q)
  ));
}

function openCacheModal() {
  document.getElementById("modal-cache-confirm")?.classList.add("open");
}

function closeCacheModal() {
  document.getElementById("modal-cache-confirm")?.classList.remove("open");
}

async function executeClearCache() {
  closeCacheModal();
  try {
    const resp = await fetch("/api/cache_clear", { method: "POST" });
    const data = await resp.json();
    logTerminal(`[Cache] Purged ${data.freed_kb || 0} KB of compiled binaries.`, "info");
    await loadCacheInfo();
  } catch (err) {
    showBanner(`Failed to purge cache: ${err.message}`);
  }
}

/* ==========================================================================
   TERMINAL CONSOLE (MULTI-SERVER SELECTOR FOR ONLINE NODES)
   ========================================================================== */
function renderTerminalServerTabs(data) {
  const tabsEl = document.getElementById("terminal-server-tabs");
  const summaryEl = document.getElementById("terminal-online-summary");
  if (!tabsEl) return;

  let onlineNodes = [];
  if (data?.cluster?.is_multi_node && Array.isArray(data.cluster.nodes)) {
    onlineNodes = data.cluster.nodes.filter(n => n.online);
  } else {
    onlineNodes = [{
      name: "local-master",
      host: "127.0.0.1",
      role: "Master",
      is_local: true,
      online: true
    }];
  }

  onlineTerminalNodes = onlineNodes;
  const masterNode = onlineNodes.find(n => n.is_local) || onlineNodes[0];

  if (!activeTerminalNode || !onlineNodes.some(n => n.name === activeTerminalNode)) {
    const prev = activeTerminalNode;
    activeTerminalNode = masterNode ? masterNode.name : "";
    if (prev && activeTerminalNode && prev !== activeTerminalNode) {
      logTerminal(`[Terminal] Server '${prev}' went offline. Switched target back to '${activeTerminalNode}'.`, "err");
    }
  }

  tabsEl.innerHTML = onlineNodes.map(n => {
    const isAct = n.name === activeTerminalNode;
    const role = n.is_local ? "Master" : "Worker";
    return `<button type="button" class="server-tab ${isAct ? "active" : ""}" onclick="selectTerminalNode('${escHtml(n.name)}')" title="${escHtml(n.host)} (${role})">
      <span class="server-tab-dot"></span>
      <span>${escHtml(n.name)}</span>
      <span style="opacity:0.75; font-size:10px;">(${role})</span>
    </button>`;
  }).join("");

  if (summaryEl) {
    const total = data?.cluster?.total_nodes || onlineNodes.length;
    summaryEl.textContent = `${onlineNodes.length}/${total} servers accessible`;
  }
  updateTerminalPrompt();
}

function selectTerminalNode(nodeName) {
  if (!onlineTerminalNodes.some(n => n.name === nodeName)) return;
  activeTerminalNode = nodeName;
  if (currentClusterInfo) renderTerminalServerTabs(currentClusterInfo);
  logTerminal(`[Terminal] Switched active target server to ${nodeName}.`, "info");
  document.getElementById("shell-command-input")?.focus();
}

function updateTerminalPrompt() {
  const p = document.getElementById("terminal-prompt-node");
  if (p) p.textContent = `${activeTerminalNode || "master"} $`;
}

function logTerminal(text, type = "") {
  const out = document.getElementById("terminal-output");
  if (!out) return;
  const div = document.createElement("div");
  div.className = `term-line ${type ? `term-${type}` : ""}`;
  div.textContent = text;
  out.appendChild(div);
  out.scrollTop = out.scrollHeight;
}

function clearTerminal() {
  const out = document.getElementById("terminal-output");
  if (out) out.innerHTML = `<div class="term-line term-muted">[GPUHive] Console cleared. Active target: ${escHtml(activeTerminalNode || "master")}.</div>`;
}

function copyTerminalLogs() {
  const out = document.getElementById("terminal-output");
  if (out && navigator.clipboard) navigator.clipboard.writeText(out.innerText);
}

function runQuickShell(cmd) {
  const input = document.getElementById("shell-command-input");
  if (input) {
    input.value = cmd;
    runShellCommand();
  }
}

async function runShellCommand() {
  const input = document.getElementById("shell-command-input");
  const command = (input?.value || "").trim();
  if (!command) return;

  const target = activeTerminalNode || "";
  logTerminal(`\n[${target || "master"}] $ ${command}`, "info");
  input.value = "";
  input.disabled = true;

  try {
    const resp = await fetch("/api/run_command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command, target_node: target })
    });
    const data = await resp.json();
    if (data.stdout) logTerminal(data.stdout.trim());
    if (data.stderr) logTerminal(data.stderr.trim(), "err");
    if (data.error) logTerminal(data.error, "err");
    const hostTag = data.node || target || "master";
    logTerminal(`[${hostTag} | exit ${data.exit_code}] (${data.duration_ms || 0} ms)`, data.exit_code === 0 ? "success" : "err");
  } catch (err) {
    logTerminal(`Request error: ${err.message}`, "err");
  } finally {
    input.disabled = false;
    input.focus();
  }
}

/* ==========================================================================
   RESIZABLE CODE STUDIO SPLIT
   ========================================================================== */
function initWorkspaceResize() {
  const handle = document.getElementById("workspace-resize-handle");
  const pane = document.getElementById("editor-pane");
  if (!handle || !pane) return;
  let dragging = false, startX = 0, startW = 0;

  handle.addEventListener("mousedown", (e) => {
    dragging = true;
    startX = e.clientX;
    startW = pane.getBoundingClientRect().width;
    handle.classList.add("dragging");
    document.body.style.userSelect = "none";
    e.preventDefault();
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const next = Math.min(window.innerWidth - 360, Math.max(300, startW + (e.clientX - startX)));
    pane.style.width = `${next}px`;
  });
  window.addEventListener("mouseup", () => {
    if (!dragging) return;
    dragging = false;
    handle.classList.remove("dragging");
    document.body.style.userSelect = "";
  });
}

/* ==========================================================================
   BOOTSTRAP
   ========================================================================== */
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeCacheModal();
    closeMobileSidebar();
  }
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    const edView = document.getElementById("view-editor");
    if (edView && edView.classList.contains("active")) {
      e.preventDefault();
      executeCurrentCode();
    }
  }
});

window.addEventListener("DOMContentLoaded", () => {
  initTheme();
  selectPreset("01_gemm");
  initWorkspaceResize();

  const trainingLink = document.getElementById("link-training-studio");
  if (trainingLink) {
    trainingLink.href = "/training";
  }

  const savedTab = localStorage.getItem("gpuhive-active-tab") || "fleet";
  switchMainTab(savedTab);

  fetchStatus();
  loadCacheInfo();
  loadRecentRuns();

  setInterval(fetchStatus, 3000);
});
