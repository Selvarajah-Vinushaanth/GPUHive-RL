/**
 * GPUHive Studio Desktop - Frontend Controller & Installation Wizard Engine
 * Supports Linux, macOS, and Windows with Native Dialogs & Build Streaming
 */

let studioState = {
  currentStep: 1,
  totalSteps: 5,
  activeTab: "wizard",
  workspaceRoot: "",
  environment: null,
  gpus: [],
  cluster: null,
  services: null,
  config: {},
  theme: "light",
  installPollInterval: null,
};

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initEventListeners();
  loadInitialStatus();
});

// ==========================================================================
// Theme Management (Professional Light Default + Dark Toggle)
// ==========================================================================

function initTheme() {
  const savedTheme = localStorage.getItem("gpuhive_theme") || "light";
  setTheme(savedTheme);

  const toggleBtn = document.getElementById("btn-theme-toggle");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const nextTheme = studioState.theme === "light" ? "dark" : "light";
      setTheme(nextTheme);
    });
  }
}

function setTheme(theme) {
  studioState.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("gpuhive_theme", theme);

  const toggleBtn = document.getElementById("btn-theme-toggle");
  if (toggleBtn) {
    toggleBtn.textContent = theme === "light" ? "🌓" : "☀️";
    toggleBtn.title = `Switch to ${theme === "light" ? "Dark" : "Light"} Mode`;
  }
}

// ==========================================================================
// Event Listeners Initialization
// ==========================================================================

function initEventListeners() {
  // Stepper Clicks
  document.querySelectorAll(".step-item").forEach(item => {
    item.addEventListener("click", () => {
      const step = parseInt(item.getAttribute("data-step"), 10);
      goToStep(step);
    });
  });

  // Top Navigation Tabs
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const tab = btn.getAttribute("data-tab");
      switchTab(tab);
    });
  });

  // Workspace & Cluster File Pickers (Native OS Dialogs)
  const btnBrowseWs = document.getElementById("btn-browse-ws");
  if (btnBrowseWs) btnBrowseWs.addEventListener("click", browseWorkspaceDirectory);

  const btnBrowseCluster = document.getElementById("btn-browse-cluster");
  if (btnBrowseCluster) btnBrowseCluster.addEventListener("click", browseClusterConfigFile);

  const btnChangeWs = document.getElementById("btn-change-workspace");
  if (btnChangeWs) btnChangeWs.addEventListener("click", browseWorkspaceDirectory);

  // Policy Export Native Dialog
  const btnExportPolicy = document.getElementById("btn-export-policy");
  if (btnExportPolicy) btnExportPolicy.addEventListener("click", exportPolicyNative);

  // Cluster Fleet Prober
  const btnProbeCluster = document.getElementById("btn-probe-cluster");
  if (btnProbeCluster) btnProbeCluster.addEventListener("click", probeClusterLatency);

  // Installation Wizard Action
  const btnStartInstall = document.getElementById("btn-start-install");
  if (btnStartInstall) btnStartInstall.addEventListener("click", startAutomatedInstallation);

  const btnCopyLogs = document.getElementById("btn-copy-logs");
  if (btnCopyLogs) btnCopyLogs.addEventListener("click", copyInstallLogs);

  // Sandbox Simulation
  const btnSimulateSandbox = document.getElementById("btn-simulate-sandbox");
  if (btnSimulateSandbox) btnSimulateSandbox.addEventListener("click", runSandboxSimulation);
}

// ==========================================================================
// Status Probing & UI Rendering
// ==========================================================================

async function loadInitialStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) return;
    const data = await res.json();
    
    studioState.environment = data.environment;
    studioState.gpus = data.gpus;
    studioState.cluster = data.cluster;
    studioState.services = data.services;
    studioState.config = data.config || {};
    studioState.workspaceRoot = data.environment?.workspace?.path || "";

    renderStatusUI();

    if (studioState.config.skip_wizard) {
      const targetTab = studioState.config.default_mode || "training";
      switchTab(targetTab);
    }
  } catch (err) {
    console.error("Failed to load studio status:", err);
  }
}

function renderStatusUI() {
  const wsInput = document.getElementById("input-ws-path");
  if (wsInput && studioState.workspaceRoot) {
    wsInput.value = studioState.workspaceRoot;
  }

  const clusterInput = document.getElementById("input-cluster-path");
  if (clusterInput && studioState.environment?.workspace?.cluster_yaml) {
    clusterInput.value = studioState.environment.workspace.cluster_yaml;
  }

  const statusBadgeText = document.getElementById("cluster-status-text");
  if (statusBadgeText && studioState.cluster) {
    const online = studioState.cluster.online_nodes || 0;
    const total = studioState.cluster.total_nodes || 0;
    const vram = studioState.cluster.total_vram_gb || 0;
    statusBadgeText.textContent = `${online}/${total} Nodes Online (${vram.toFixed(1)} GB)`;
  }

  renderSubsystemHealth();
  renderHardwareDiagnostics();
  renderClusterFleet();
}

function renderSubsystemHealth() {
  const nativeText = document.getElementById("diag-native-engine");
  if (nativeText && studioState.environment) {
    const hasLib = studioState.environment.workspace?.has_native_lib;
    nativeText.innerHTML = hasLib 
      ? `<span style="color: var(--accent-green); font-weight: 600;">✓ Compiled & Ready (libgpuhive_exec)</span>`
      : `<span style="color: var(--accent-amber); font-weight: 600;">⚠️ Not compiled yet (Click Step 2 to build)</span>`;
  }

  const policyText = document.getElementById("diag-policy-count");
  if (policyText && studioState.environment) {
    const policies = studioState.environment.workspace?.policies || [];
    policyText.innerHTML = policies.length > 0
      ? `<span style="color: var(--accent-green); font-weight: 600;">✓ ${policies.length} Trained Policy Artefacts Found</span>`
      : `<span style="color: var(--accent-amber); font-weight: 600;">Default Smoke-Test Policy Active</span>`;
  }
}

function renderHardwareDiagnostics() {
  const osText = document.getElementById("diag-os");
  if (osText && studioState.environment) {
    const os = studioState.environment.os;
    osText.textContent = `${os.system} ${os.arch} (Python ${os.python})`;
  }

  const ramText = document.getElementById("diag-ram");
  if (ramText && studioState.environment) {
    const mem = studioState.environment.memory;
    ramText.textContent = `${mem.total_gb} GB (${mem.free_gb} GB available)`;
  }

  const gpuContainer = document.getElementById("diag-gpu-list");
  if (gpuContainer && studioState.gpus) {
    gpuContainer.innerHTML = studioState.gpus.map(g => `
      <div class="node-card online">
        <div class="node-header">
          <span class="node-name">GPU ${g.index}: ${g.name}</span>
          <span class="latency-chip">${g.driver_version || 'Active'}</span>
        </div>
        <div style="font-size: 12px; color: var(--text-secondary); margin-top: 4px;">
          VRAM: ${(g.vram_total_mb / 1024).toFixed(1)} GB | Temp: ${g.temp_c}°C | Util: ${g.util_pct}%
        </div>
      </div>
    `).join("");
  }
}

function renderClusterFleet() {
  const container = document.getElementById("cluster-nodes-list");
  const fleetContainer = document.getElementById("fleet-live-list");
  if (!studioState.cluster) return;

  const nodes = studioState.cluster.nodes || [];
  const html = nodes.map(n => `
    <div class="node-card ${n.online ? 'online' : 'offline'}">
      <div class="node-header">
        <span class="node-name">${n.name}</span>
        <span class="latency-chip ${n.online ? '' : 'offline'}">
          ${n.online ? `${n.ping_ms} ms RTT` : 'Offline / Standby'}
        </span>
      </div>
      <div style="font-size: 12px; color: var(--text-secondary); margin-top: 4px;">
        Host: <code>${n.host}:${n.port}</code> | Role: ${n.is_local ? 'Coordinator' : 'Worker Node'}
      </div>
      <div style="font-size: 11px; color: var(--text-muted);">
        Hardware: ${n.gpus ? n.gpus.map(g => g.name).join(', ') : 'NVIDIA GPU'}
      </div>
    </div>
  `).join("");

  if (container) container.innerHTML = html;
  if (fleetContainer) fleetContainer.innerHTML = html;
}

// ==========================================================================
// Automated Installation & Compilation Engine
// ==========================================================================

async function startAutomatedInstallation() {
  const btn = document.getElementById("btn-start-install");
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = "⏳ Building Runtime Engine...";
  }

  try {
    const res = await fetch("/api/wizard/install", { method: "POST" });
    const data = await res.json();
    
    // Start polling logs
    if (studioState.installPollInterval) clearInterval(studioState.installPollInterval);
    studioState.installPollInterval = setInterval(pollInstallationLogs, 500);
  } catch (err) {
    alert("Failed to start installation: " + err);
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = "⚡ Run Automated Build & Setup";
    }
  }
}

async function pollInstallationLogs() {
  try {
    const res = await fetch("/api/wizard/install/logs");
    if (!res.ok) return;
    const data = await res.json();

    const progressBar = document.getElementById("install-progress-bar");
    const pctLabel = document.getElementById("install-pct-label");
    const phaseLabel = document.getElementById("install-phase-label");
    const terminal = document.getElementById("install-terminal");

    if (progressBar) progressBar.style.width = `${data.progress}%`;
    if (pctLabel) pctLabel.textContent = `${data.progress}%`;

    if (terminal && data.logs) {
      terminal.innerHTML = data.logs.map(line => {
        let cls = "terminal-line-info";
        if (line.includes("[✓]") || line.includes("🎉") || line.includes("successfully")) cls = "terminal-line-success";
        else if (line.includes("[!]")) cls = "terminal-line-warn";
        else if (line.includes("[✗]") || line.includes("error")) cls = "terminal-line-error";
        return `<div class="${cls}">${escapeHtml(line)}</div>`;
      }).join("");
      terminal.scrollTop = terminal.scrollHeight;
    }

    if (data.status === "running") {
      if (phaseLabel) phaseLabel.textContent = "Status: Compiling & Linking Execution Plane...";
    } else if (data.status === "success") {
      if (phaseLabel) phaseLabel.textContent = "Status: ✓ Build Complete & Verified!";
      clearInterval(studioState.installPollInterval);
      const btn = document.getElementById("btn-start-install");
      if (btn) {
        btn.disabled = false;
        btn.innerHTML = "✓ Build Completed";
        btn.classList.remove("btn-primary");
        btn.classList.add("btn-success");
      }
      // Re-probe status to refresh health badges
      loadInitialStatus();
    } else if (data.status === "error") {
      if (phaseLabel) phaseLabel.textContent = `Status: Error (${data.error || 'Failed'})`;
      clearInterval(studioState.installPollInterval);
      const btn = document.getElementById("btn-start-install");
      if (btn) {
        btn.disabled = false;
        btn.innerHTML = "⚠️ Retry Build";
      }
    }
  } catch (err) {
    console.error("Failed to poll install logs:", err);
  }
}

function copyInstallLogs() {
  const terminal = document.getElementById("install-terminal");
  if (terminal) {
    navigator.clipboard.writeText(terminal.innerText).then(() => {
      alert("Installation logs copied to clipboard!");
    });
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

// ==========================================================================
// Native Dialogs & System Actions
// ==========================================================================

async function browseWorkspaceDirectory() {
  try {
    const res = await fetch("/api/dialog/select-directory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: "Select GPUHive Repository Root Directory",
        initial_dir: studioState.workspaceRoot || ""
      })
    });
    const data = await res.json();
    if (data.selected) {
      studioState.workspaceRoot = data.selected;
      document.getElementById("input-ws-path").value = data.selected;
      
      await fetch("/api/workspace/set", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workspace_root: data.selected })
      });

      loadInitialStatus();
    }
  } catch (err) {
    alert("Could not open directory picker: " + err);
  }
}

async function browseClusterConfigFile() {
  try {
    const res = await fetch("/api/dialog/select-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: "Select cluster.yaml Configuration File",
        initial_dir: studioState.workspaceRoot || "",
        filters: [["YAML Configuration (*.yaml;*.yml)", "*.yaml;*.yml"], ["All Files", "*.*"]]
      })
    });
    const data = await res.json();
    if (data.selected) {
      document.getElementById("input-cluster-path").value = data.selected;
    }
  } catch (err) {
    alert("Could not open file picker: " + err);
  }
}

async function exportPolicyNative() {
  try {
    const res = await fetch("/api/dialog/save-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: "Export Sealed GPUHive Policy Artefact",
        default_name: "gpuhive_policy_latest.npz",
        initial_dir: studioState.workspaceRoot || ""
      })
    });
    const data = await res.json();
    if (data.selected) {
      const exportRes = await fetch("/api/policy/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_path: data.selected })
      });
      const exportData = await exportRes.json();
      if (exportData.success) {
        alert(`✨ Policy successfully exported!\n\nLocation: ${exportData.exported_to}\nSize: ${exportData.size_kb} KB`);
      } else {
        alert("Failed to export policy: " + exportData.error);
      }
    }
  } catch (err) {
    alert("Export dialog error: " + err);
  }
}

async function probeClusterLatency() {
  const btn = document.getElementById("btn-probe-cluster");
  if (btn) btn.innerHTML = "⏳ Probing RTT...";
  try {
    const res = await fetch("/api/probe/cluster", { method: "POST" });
    if (res.ok) {
      studioState.cluster = await res.json();
      renderClusterFleet();
    }
  } catch (err) {
    console.error("Cluster probe failed:", err);
  } finally {
    if (btn) btn.innerHTML = "⚡ Re-probe Cluster Latency";
  }
}

// ==========================================================================
// Wizard Navigation
// ==========================================================================

function goToStep(step) {
  studioState.currentStep = step;

  document.querySelectorAll(".step-item").forEach(item => {
    const s = parseInt(item.getAttribute("data-step"), 10);
    item.classList.remove("active");
    if (s === step) {
      item.classList.add("active");
    } else if (s < step) {
      item.classList.add("completed");
    }
  });

  document.querySelectorAll(".wizard-step-pane").forEach(pane => {
    pane.classList.remove("active");
    if (parseInt(pane.getAttribute("data-pane"), 10) === step) {
      pane.classList.add("active");
    }
  });

  const btnBack = document.getElementById("btn-wizard-back");
  const btnNext = document.getElementById("btn-wizard-next");
  if (btnBack) btnBack.style.display = step === 1 ? "none" : "inline-flex";
  if (btnNext) {
    if (step === studioState.totalSteps) {
      btnNext.innerHTML = "🚀 Launch GPUHive Studio";
      btnNext.classList.add("btn-primary");
    } else {
      btnNext.innerHTML = "Continue →";
      btnNext.classList.add("btn-primary");
    }
  }
}

function handleWizardNext() {
  if (studioState.currentStep < studioState.totalSteps) {
    goToStep(studioState.currentStep + 1);
  } else {
    const modeSelect = document.getElementById("select-default-mode");
    const chosenMode = modeSelect ? modeSelect.value : "training";
    const chkSkip = document.getElementById("chk-skip-wizard");
    const skip = chkSkip ? chkSkip.checked : false;

    fetch("/api/config/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        default_mode: chosenMode,
        skip_wizard: skip
      })
    });

    switchTab(chosenMode);
  }
}

function handleWizardBack() {
  if (studioState.currentStep > 1) {
    goToStep(studioState.currentStep - 1);
  }
}

function switchTab(tabId) {
  studioState.activeTab = tabId;

  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-tab") === tabId);
  });

  document.querySelectorAll(".view-panel").forEach(panel => {
    panel.classList.toggle("active", panel.id === `view-${tabId}`);
  });

  if (tabId === "training") {
    const iframe = document.getElementById("iframe-training");
    if (iframe && (!iframe.src || iframe.src === "about:blank")) {
      iframe.src = "http://127.0.0.1:8081";
    }
  } else if (tabId === "inference") {
    const iframe = document.getElementById("iframe-inference");
    if (iframe && (!iframe.src || iframe.src === "about:blank")) {
      iframe.src = "http://127.0.0.1:8080";
    }
  }
}

// ==========================================================================
// Interactive Policy & Workload Sandbox
// ==========================================================================

async function runSandboxSimulation() {
  const workload = document.getElementById("sb-workload").value;
  const size = parseInt(document.getElementById("sb-size").value, 10);
  const nodes = parseInt(document.getElementById("sb-nodes").value, 10);

  const btn = document.getElementById("btn-simulate-sandbox");
  if (btn) btn.innerHTML = "⏳ Simulating RL Policy...";

  try {
    const res = await fetch("/api/sandbox/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workload, size, nodes })
    });
    const data = await res.json();

    document.getElementById("sb-speedup-result").textContent = `${data.speedup}x`;
    document.getElementById("sb-single-ms").textContent = `${data.single_gpu_latency_ms} ms`;
    document.getElementById("sb-multi-ms").textContent = `${data.multi_gpu_latency_ms} ms`;
    document.getElementById("sb-active-nodes").textContent = `${data.co_allocation_degree} Nodes`;

    const bar = document.getElementById("sb-allocation-bar");
    if (bar && data.shares) {
      bar.innerHTML = data.shares.map((s, idx) => `
        <div class="alloc-segment alloc-seg-${(idx % 3) + 1}" style="width: ${s * 100}%;">
          gpuhive${idx + 1}: ${(s * 100).toFixed(0)}%
        </div>
      `).join("");
    }
  } catch (err) {
    alert("Simulation error: " + err);
  } finally {
    if (btn) btn.innerHTML = "▶ Run Autonomous Policy Dispatch";
  }
}
