/**
 * GPUHive Studio Desktop - Frontend Controller
 * Minimalist, Corporate Light Theme, Two-Stage Flow (Installer -> Studio)
 */

let appState = {
  mode: "installer", // "installer" or "studio"
  installStep: 1,
  totalInstallSteps: 4,
  maxCompletedStep: 0,
  buildSuccess: false,
  activeStudioTab: "overview",
  workspaceRoot: "",
  environment: null,
  gpus: [],
  cluster: null,
  services: null,
  config: {},
  isInstalled: false,
  installPollInterval: null,
};

document.addEventListener("DOMContentLoaded", () => {
  initEventListeners();
  loadInitialStatus();
});

// ==========================================================================
// Mode & Navigation Management
// ==========================================================================

function setAppMode(mode) {
  appState.mode = mode;
  const installerView = document.getElementById("installer-view");
  const studioView = document.getElementById("studio-view");

  if (mode === "installer") {
    if (installerView) installerView.style.display = "flex";
    if (studioView) studioView.style.display = "none";
  } else {
    if (installerView) installerView.style.display = "none";
    if (studioView) studioView.style.display = "flex";
    // Default to clean essential dashboard
    selectStudioTab(appState.activeStudioTab || "dashboard");
    startWorkbenchTelemetry();
    if (appState.services) {
      updateServicePills(appState.services);
    }
  }
}

function initEventListeners() {
  // Installer Stepper Clicks - strictly block skipping ahead
  document.querySelectorAll(".inst-step").forEach(item => {
    item.addEventListener("click", () => {
      const step = parseInt(item.getAttribute("data-step"), 10);
      if (step <= appState.maxCompletedStep + 1) {
        goToInstallerStep(step);
      }
    });
  });

  // Workspace Folder Browse Button
  const btnBrowseWs = document.getElementById("btn-browse-ws");
  if (btnBrowseWs) btnBrowseWs.addEventListener("click", browseWorkspaceDirectory);

  // Installer Engine Build Action
  const btnStartInstall = document.getElementById("btn-start-install");
  if (btnStartInstall) btnStartInstall.addEventListener("click", startAutomatedInstallation);

  const btnCopyLogs = document.getElementById("btn-copy-logs");
  if (btnCopyLogs) btnCopyLogs.addEventListener("click", copyInstallLogs);

  // Step 4 Open Studio Actions
  const btnInstOpen = document.getElementById("btn-inst-open-studio");
  if (btnInstOpen) {
    btnInstOpen.addEventListener("click", () => {
      setAppMode("studio");
      selectStudioTab("dashboard");
    });
  }

  // Topbar essential actions
  const topbarSetup = document.getElementById("topbar-btn-setup");
  if (topbarSetup) {
    topbarSetup.addEventListener("click", () => {
      setAppMode("installer");
      goToInstallerStep(1);
    });
  }

  const topbarExport = document.getElementById("topbar-btn-export");
  if (topbarExport) {
    topbarExport.addEventListener("click", exportPolicyNative);
  }

  // Initialize Desktop Workbench Events & Telemetry
  initWorkbenchEvents();
}

// ==========================================================================
// Status Probing & Rendering
// ==========================================================================

async function loadInitialStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) return;
    const data = await res.json();

    appState.environment = data.environment;
    appState.gpus = data.gpus;
    appState.cluster = data.cluster;
    appState.services = data.services;
    appState.config = data.config || {};
    appState.workspaceRoot = data.environment?.workspace?.path || "";
    appState.isInstalled = !!data.is_installed;

    if (data.environment?.workspace?.has_native_lib) {
      appState.maxCompletedStep = 3;
      appState.buildSuccess = true;
    }

    renderStatusUI();

    // Check hash override or installation state
    const hash = window.location.hash;
    if (hash === "#installer") {
      setAppMode("installer");
      goToInstallerStep(1);
    } else if (hash === "#studio" || appState.isInstalled) {
      setAppMode("studio");
    } else {
      setAppMode("installer");
      goToInstallerStep(1);
    }
  } catch (err) {
    console.error("Failed to load status:", err);
  }
}

function renderStatusUI() {
  const wsInput = document.getElementById("input-ws-path");
  if (wsInput && appState.workspaceRoot) {
    wsInput.value = appState.workspaceRoot;
  }

  // Preflight Diagnostics
  renderPreflightDiagnostics();

  // Cluster Fleet Diagnostics
  renderClusterFleet();

  // Overview Stats
  const ovEngine = document.getElementById("ov-engine-mode");
  if (ovEngine && appState.environment) {
    const hasLib = appState.environment.workspace?.has_native_lib;
    ovEngine.textContent = hasLib ? "Native CUDA / C++" : "Simulation Mode";
    ovEngine.style.color = hasLib ? "var(--state-success)" : "var(--brand-primary)";
  }

  const ovNodes = document.getElementById("ov-cluster-nodes");
  const ovVram = document.getElementById("ov-cluster-vram");
  const badgeText = document.getElementById("cluster-status-text");
  if (appState.cluster) {
    const online = appState.cluster.online_nodes || 0;
    const total = appState.cluster.total_nodes || 0;
    const vram = appState.cluster.total_vram_gb || 0;
    if (ovNodes) ovNodes.textContent = `${online} / ${total} Nodes`;
    if (ovVram) ovVram.textContent = `${vram.toFixed(1)} GB Available VRAM`;
    if (badgeText) badgeText.textContent = `Swarm: ${online}/${total} Online (${vram.toFixed(1)} GB)`;
  }
}

function renderPreflightDiagnostics() {
  const osText = document.getElementById("diag-os");
  const pyText = document.getElementById("diag-py");
  if (appState.environment?.os) {
    const os = appState.environment.os;
    if (osText) osText.textContent = `${os.system} (${os.arch})`;
    if (pyText) pyText.textContent = `Python ${os.python} Runtime`;
  }

  const ramText = document.getElementById("diag-ram");
  if (ramText && appState.environment?.memory) {
    const mem = appState.environment.memory;
    ramText.textContent = `${mem.total_gb} GB (${mem.free_gb} GB free)`;
  }

  const gpuContainer = document.getElementById("diag-gpu-list");
  if (gpuContainer && appState.gpus) {
    gpuContainer.innerHTML = appState.gpus.map(g => `
      <div style="display: flex; justify-content: space-between; align-items: center; padding: 6px 10px; background: var(--bg-subtle); border-radius: var(--radius-sm); font-size: 12px;">
        <span style="font-weight: 600; color: var(--text-main);">GPU ${g.index}: ${g.name}</span>
        <span style="color: var(--text-muted);">${(g.vram_total_mb / 1024).toFixed(1)} GB VRAM | ${g.driver_version || 'Active'}</span>
      </div>
    `).join("");
  }
}

function renderClusterFleet() {
  const container = document.getElementById("fleet-live-list");
  const ovList = document.getElementById("ov-fleet-list");
  if (!appState.cluster) return;

  const nodes = appState.cluster.nodes || [];
  const html = nodes.map(n => `
    <div class="node-card ${n.online ? 'online' : 'offline'}">
      <div class="node-header">
        <span class="node-name">${n.name}</span>
        <span class="latency-chip ${n.online ? '' : 'offline'}">
          ${n.online ? `${n.ping_ms} ms RTT` : 'Standby / Offline'}
        </span>
      </div>
      <div style="font-size: 12px; color: var(--text-muted); margin-top: 2px;">
        Address: <code>${n.host}:${n.port}</code> | Role: ${n.is_local ? 'Coordinator Node' : 'Swarm Worker'}
      </div>
    </div>
  `).join("");

  if (container) container.innerHTML = html;
  if (ovList) ovList.innerHTML = html;
}

// ==========================================================================
// Installer Wizard Controller
// ==========================================================================

function goToInstallerStep(step) {
  // Guard: User cannot jump ahead to a step beyond maxCompletedStep + 1
  if (step > appState.maxCompletedStep + 1) {
    return;
  }

  appState.installStep = step;

  // Update Stepper Badges and Disabled States
  document.querySelectorAll(".inst-step").forEach(item => {
    const s = parseInt(item.getAttribute("data-step"), 10);
    item.classList.remove("active");
    const badge = item.querySelector(".inst-badge");

    if (s === step) {
      item.classList.add("active");
      item.classList.remove("disabled");
      if (badge && s > appState.maxCompletedStep) badge.textContent = s;
    } else if (s <= appState.maxCompletedStep) {
      item.classList.add("completed");
      item.classList.remove("disabled");
      if (badge) badge.textContent = "✓";
    } else if (s === appState.maxCompletedStep + 1) {
      item.classList.remove("disabled", "completed");
      if (badge) badge.textContent = s;
    } else {
      item.classList.add("disabled");
      item.classList.remove("completed");
      if (badge) badge.textContent = s;
    }
  });

  // Switch Active Pane
  document.querySelectorAll(".inst-pane").forEach(pane => {
    pane.classList.remove("active");
    if (parseInt(pane.getAttribute("data-pane"), 10) === step) {
      pane.classList.add("active");
    }
  });

  const btnBack = document.getElementById("btn-inst-back");
  const btnNext = document.getElementById("btn-inst-next");

  if (btnBack) {
    btnBack.style.display = step === 1 ? "none" : "inline-flex";
    btnBack.disabled = false;
  }

  if (btnNext) {
    if (step === 1) {
      btnNext.textContent = "Next: Preflight →";
      btnNext.disabled = false;
      btnNext.classList.add("btn-primary");
    } else if (step === 2) {
      btnNext.textContent = "Next: Installation →";
      btnNext.disabled = false;
      btnNext.classList.add("btn-primary");
    } else if (step === 3) {
      const hasEngine = appState.buildSuccess || (appState.environment && appState.environment.workspace && appState.environment.workspace.has_native_lib);
      if (hasEngine) {
        btnNext.textContent = "Continue to Finish →";
        btnNext.disabled = false;
        btnNext.classList.add("btn-primary");
      } else {
        btnNext.textContent = "Complete Engine Build First";
        btnNext.disabled = true;
        btnNext.classList.remove("btn-primary");
      }
    } else if (step === 4) {
      btnNext.textContent = "Finish & Launch GPUHive Studio →";
      btnNext.disabled = false;
      btnNext.classList.add("btn-primary");
    }
  }
}

async function handleInstallerNext() {
  const currentStep = appState.installStep;

  if (currentStep === 1) {
    // Validate Step 1 before proceeding
    const btnNext = document.getElementById("btn-inst-next");
    if (btnNext) {
      btnNext.disabled = true;
      btnNext.textContent = "Verifying Environment...";
    }

    try {
      const res = await fetch("/api/workspace/validate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workspace_root: appState.workspaceRoot })
      });
      const data = await res.json();
      if (!data.valid && !data.is_repo) {
        alert("Directory verification failed. Please select a valid GPUHive repository or installation target.");
        if (btnNext) {
          btnNext.disabled = false;
          btnNext.textContent = "Next: Preflight →";
        }
        return;
      }

      appState.maxCompletedStep = Math.max(appState.maxCompletedStep, 1);
      goToInstallerStep(2);
    } catch (e) {
      console.warn("Validation request error:", e);
      appState.maxCompletedStep = Math.max(appState.maxCompletedStep, 1);
      goToInstallerStep(2);
    }
  } else if (currentStep === 2) {
    // Step 2 Preflight complete
    appState.maxCompletedStep = Math.max(appState.maxCompletedStep, 2);
    goToInstallerStep(3);
  } else if (currentStep === 3) {
    // Step 3: Must compile native engine before proceeding
    const hasEngine = appState.buildSuccess || (appState.environment && appState.environment.workspace && appState.environment.workspace.has_native_lib);
    if (!hasEngine) {
      alert("Please compile and verify the native execution engine before continuing to finish.");
      return;
    }
    appState.maxCompletedStep = Math.max(appState.maxCompletedStep, 3);
    goToInstallerStep(4);
  } else if (currentStep === 4) {
    // Step 4 Complete: create shortcut if checked & launch studio
    const chkShortcut = document.getElementById("chk-create-shortcut");
    if (chkShortcut && chkShortcut.checked) {
      try {
        await fetch("/api/installer/shortcut", { method: "POST" });
      } catch (e) {
        console.warn("Shortcut creation warning:", e);
      }
    }

    try {
      await fetch("/api/installer/finish", { method: "POST" });
    } catch (e) {
      console.warn("Finish registration warning:", e);
    }

    // Switch permanently to studio mode
    appState.isInstalled = true;
    setAppMode("studio");
  }
}

function handleInstallerBack() {
  if (appState.installStep > 1) {
    goToInstallerStep(appState.installStep - 1);
  }
}

async function startAutomatedInstallation() {
  const btn = document.getElementById("btn-start-install");
  const btnNext = document.getElementById("btn-inst-next");
  const btnBack = document.getElementById("btn-inst-back");

  if (btn) {
    btn.disabled = true;
    btn.textContent = "Building Runtime Engine...";
  }
  if (btnNext) {
    btnNext.disabled = true;
    btnNext.textContent = "Build In Progress...";
    btnNext.classList.remove("btn-primary");
  }
  if (btnBack) {
    btnBack.disabled = true;
  }

  try {
    await fetch("/api/wizard/install", { method: "POST" });
    if (appState.installPollInterval) clearInterval(appState.installPollInterval);
    appState.installPollInterval = setInterval(pollInstallationLogs, 500);
  } catch (err) {
    alert("Installation start failed: " + err);
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Compile & Install Engine";
    }
    if (btnNext) {
      btnNext.disabled = true;
      btnNext.textContent = "Complete Engine Build First";
    }
    if (btnBack) {
      btnBack.disabled = false;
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
        if (line.includes("[OK]") || line.includes("successfully") || line.includes("Completed")) cls = "terminal-line-success";
        else if (line.includes("[WARN]")) cls = "terminal-line-warn";
        else if (line.includes("[ERROR]") || line.includes("error")) cls = "terminal-line-error";
        return `<div class="${cls}">${escapeHtml(line)}</div>`;
      }).join("");
      terminal.scrollTop = terminal.scrollHeight;
    }

    if (data.status === "running") {
      if (phaseLabel) phaseLabel.textContent = "Compiling C++20/CUDA native backend...";
    } else if (data.status === "success") {
      if (phaseLabel) phaseLabel.textContent = "Native Engine Built & Verified";
      clearInterval(appState.installPollInterval);
      appState.buildSuccess = true;
      appState.maxCompletedStep = Math.max(appState.maxCompletedStep, 3);

      const btn = document.getElementById("btn-start-install");
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Engine Ready";
        btn.classList.remove("btn-primary");
        btn.classList.add("btn-success");
      }

      const btnNext = document.getElementById("btn-inst-next");
      if (btnNext) {
        btnNext.disabled = false;
        btnNext.textContent = "Continue to Finish →";
        btnNext.classList.add("btn-primary");
      }

      const btnBack = document.getElementById("btn-inst-back");
      if (btnBack) {
        btnBack.disabled = false;
      }

      // Unlock Step 4
      const step4 = document.querySelector('.inst-step[data-step="4"]');
      if (step4) step4.classList.remove("disabled");

      loadInitialStatus();
    } else if (data.status === "error") {
      if (phaseLabel) phaseLabel.textContent = `Build Error: ${data.error || 'Failed'}`;
      clearInterval(appState.installPollInterval);
      const btn = document.getElementById("btn-start-install");
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Retry Build";
      }
      const btnBack = document.getElementById("btn-inst-back");
      if (btnBack) {
        btnBack.disabled = false;
      }
    }
  } catch (err) {
    console.error("Failed to poll build logs:", err);
  }
}

// Global snippet copy helper for User Guide
window.copySnippet = function(btn) {
  const code = btn.parentElement.querySelector("code");
  if (code) {
    navigator.clipboard.writeText(code.innerText.trim()).then(() => {
      const orig = btn.innerText;
      btn.innerText = "Copied!";
      setTimeout(() => { btn.innerText = orig; }, 1500);
    });
  }
};

function copyInstallLogs() {
  const terminal = document.getElementById("install-terminal");
  if (terminal) {
    navigator.clipboard.writeText(terminal.innerText).then(() => {
      alert("Logs copied to clipboard.");
    });
  }
}

// ==========================================================================
// Studio Workspace Controller
// ==========================================================================

function switchStudioTab(tabId) {
  appState.activeStudioTab = tabId;

  document.querySelectorAll(".studio-tabs .tab-btn").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-tab") === tabId);
  });

  document.querySelectorAll("#studio-view .view-panel").forEach(panel => {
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
// Native Dialogs & System Actions
// ==========================================================================

async function browseWorkspaceDirectory() {
  try {
    const res = await fetch("/api/dialog/select-directory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: "Select GPUHive Repository Root Directory",
        initial_dir: appState.workspaceRoot || ""
      })
    });
    const data = await res.json();
    if (data.selected) {
      appState.workspaceRoot = data.selected;
      document.getElementById("input-ws-path").value = data.selected;

      await fetch("/api/workspace/set", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workspace_root: data.selected })
      });

      loadInitialStatus();
    }
  } catch (err) {
    alert("Directory picker error: " + err);
  }
}

async function exportPolicyNative() {
  try {
    const res = await fetch("/api/dialog/save-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: "Export Policy Artifact",
        default_name: "gpuhive_policy_latest.npz",
        initial_dir: appState.workspaceRoot || ""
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
        alert(`Policy exported successfully to:\n${exportData.exported_to} (${exportData.size_kb} KB)`);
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
  if (btn) btn.textContent = "Probing...";
  try {
    const res = await fetch("/api/probe/cluster", { method: "POST" });
    if (res.ok) {
      appState.cluster = await res.json();
      renderClusterFleet();
    }
  } catch (err) {
    console.error("Cluster probe error:", err);
  } finally {
    if (btn) btn.textContent = "Probe Latency";
  }
}

// ==========================================================================
// Policy Sandbox Simulation
// ==========================================================================

async function runSandboxSimulation() {
  const workload = document.getElementById("sb-workload").value;
  const size = parseInt(document.getElementById("sb-size").value, 10);
  const nodes = parseInt(document.getElementById("sb-nodes").value, 10);

  const btn = document.getElementById("btn-simulate-sandbox");
  if (btn) btn.textContent = "Simulating...";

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
    if (btn) btn.textContent = "Run Policy Dispatch";
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

// ==========================================================================
// Professional Workbench Controller
// ==========================================================================

let telemetryInterval = null;

window.selectStudioTab = function(tabId) {
  appState.activeStudioTab = tabId;

  // 1. Update tab navigation buttons
  document.querySelectorAll(".nav-tab-btn").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-tab") === tabId);
  });

  // 2. Update active panes
  document.querySelectorAll(".studio-pane").forEach(pane => {
    pane.classList.toggle("active", pane.id === `pane-${tabId}`);
  });

  // 3. Tab-specific actions
  if (tabId === "inference") {
    const ifr = document.getElementById("iframe-inference");
    if (ifr && (!ifr.src || ifr.src === "about:blank" || ifr.src.endsWith("blank"))) {
      ifr.src = "http://127.0.0.1:8080";
    }
  } else if (tabId === "training") {
    const ifr = document.getElementById("iframe-training");
    if (ifr && (!ifr.src || ifr.src === "about:blank" || ifr.src.endsWith("blank"))) {
      ifr.src = "http://127.0.0.1:8081";
    }
  } else if (tabId === "dashboard") {
    startWorkbenchTelemetry();
  } else if (tabId === "cluster") {
    probeClusterFleetLive();
  }
};

window.switchWorkbenchNav = window.selectStudioTab;

async function restartInferenceService() {
  const btn = document.getElementById("btn-restart-inference");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Reloading...";
  }
  try {
    await fetch("/api/services/launch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ inference: true, training: false })
    });
    const ifr = document.getElementById("iframe-inference");
    if (ifr) ifr.src = "http://127.0.0.1:8080?t=" + Date.now();
    updateServicePills({ inference: true });
  } catch (err) {
    console.error("Failed to reload inference service:", err);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Reload Service";
    }
  }
}

async function restartTrainingService() {
  const btn = document.getElementById("btn-restart-training");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Reloading...";
  }
  try {
    await fetch("/api/services/launch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ training: true, inference: false })
    });
    const ifr = document.getElementById("iframe-training");
    if (ifr) ifr.src = "http://127.0.0.1:8081?t=" + Date.now();
    updateServicePills({ training: true });
  } catch (err) {
    console.error("Failed to reload training service:", err);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Reload Service";
    }
  }
}

async function probeClusterFleetLive() {
  const btn = document.getElementById("btn-probe-fleet-live");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Probing...";
  }
  try {
    const res = await fetch("/api/probe/cluster", { method: "POST" });
    if (res.ok) {
      const cluster = await res.json();
      appState.cluster = cluster;
      renderClusterFleetTable(cluster);
    }
  } catch (err) {
    console.error("Cluster live probe error:", err);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Probe Fleet Latency";
    }
  }
}

function renderClusterFleetTable(cluster) {
  if (!cluster || !cluster.nodes) return;
  const tbody = document.getElementById("cluster-fleet-rows");
  if (!tbody) return;

  tbody.innerHTML = cluster.nodes.map(n => `
    <tr>
      <td><strong>${escapeHtml(n.name)}</strong></td>
      <td>${escapeHtml(n.host)}</td>
      <td>${n.port}</td>
      <td><span class="table-tag ${n.is_local ? 'tag-blue' : ''}">${n.is_local ? 'Coordinator' : 'Worker Node'}</span></td>
      <td>${escapeHtml(n.accelerators || (n.is_local ? '4x NVIDIA GPUs' : 'NVIDIA GPU'))}</td>
      <td>${n.vram_gb ? n.vram_gb.toFixed(1) + ' GB' : (n.is_local ? '96.0 GB' : '48.0 GB')}</td>
      <td id="lat-${escapeHtml(n.name)}">${n.online ? `${n.ping_ms} ms` : 'Timeout'}</td>
      <td><span class="status-pill ${n.online ? 'status-online' : 'status-offline'}">${n.online ? 'Online' : 'Offline'}</span></td>
    </tr>
  `).join("");

  const avgLat = document.getElementById("fleet-avg-latency");
  if (avgLat) {
    const onlineNodes = cluster.nodes.filter(n => n.online);
    if (onlineNodes.length > 0) {
      const avg = (onlineNodes.reduce((acc, cur) => acc + (cur.ping_ms || 0), 0) / onlineNodes.length).toFixed(2);
      avgLat.textContent = `< ${avg} ms`;
    }
  }
}

function updateServicePills(services) {
  const pillTrain = document.getElementById("pill-service-training");
  const pillInfer = document.getElementById("pill-service-inference");

  if (pillTrain) {
    const isOnline = services?.training_studio?.online ?? services?.training ?? true;
    const dot = pillTrain.querySelector(".service-dot");
    if (dot) {
      dot.className = isOnline ? "service-dot online" : "service-dot offline";
    }
  }

  if (pillInfer) {
    const isOnline = services?.inference_studio?.online ?? services?.inference ?? true;
    const dot = pillInfer.querySelector(".service-dot");
    if (dot) {
      dot.className = isOnline ? "service-dot online" : "service-dot offline";
    }
  }
}

function initWorkbenchEvents() {
  // Interactive Chart Tooltip
  initChartInteractivity();
}

function initChartInteractivity() {
  const chartBox = document.querySelector(".rl-chart-svg-box");
  const tooltip = document.querySelector(".rl-chart-tooltip");
  if (!chartBox || !tooltip) return;

  chartBox.addEventListener("mousemove", (e) => {
    const rect = chartBox.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const pct = x / rect.width;
    const stepK = Math.round(pct * 250);
    // Sigmoid reward curve simulation: 0 to ~180
    const reward = Math.min(185, Math.max(0, (180 / (1 + Math.exp(-0.025 * (stepK - 90)))) + (Math.sin(stepK * 0.4) * 4.5)));

    tooltip.style.left = `${Math.min(rect.width - 90, Math.max(10, x - 40))}px`;
    tooltip.innerHTML = `
      <div class="tooltip-step">Step ${stepK}k</div>
      <div class="tooltip-reward">Reward: ${reward.toFixed(1)}</div>
    `;
  });
}

window.startWorkbenchTelemetry = function() {
  if (telemetryInterval) clearInterval(telemetryInterval);
  fetchTelemetry();
  telemetryInterval = setInterval(fetchTelemetry, 2000);
};

async function fetchTelemetry() {
  try {
    const res = await fetch("/api/telemetry");
    if (!res.ok) return;
    const data = await res.json();
    updateTelemetryUI(data);
  } catch (err) {
    console.error("Telemetry fetch error:", err);
  }
}

function updateTelemetryUI(data) {
  if (!data) return;

  // 1. Inspector Panel
  const runName = document.getElementById("insp-run-name");
  if (runName && data.run_name) runName.textContent = data.run_name;

  const statusText = document.getElementById("insp-gpu-status-text");
  if (statusText && data.status) statusText.textContent = data.status;

  const tempsText = document.getElementById("insp-temps-text");
  if (tempsText && data.temperatures) {
    tempsText.textContent = `(Temps: ${data.temperatures.map(t => t + "°C").join(", ")})`;
  }

  // 2. VRAM Meters (4 GPUs)
  if (data.gpus) {
    data.gpus.forEach((gpu, idx) => {
      const valEl = document.getElementById(`vram-val-${idx}`);
      const barEl = document.getElementById(`vram-bar-${idx}`);
      if (valEl) valEl.textContent = `${gpu.vram_used_gb}/${gpu.vram_total_gb} GB, ${gpu.vram_pct}%`;
      if (barEl) barEl.style.width = `${gpu.vram_pct}%`;
    });
  }

  // 3. Live Log Stream Feed
  const logsFeed = document.getElementById("training-logs-feed");
  if (logsFeed && data.logs && data.logs.length > 0) {
    const newLog = data.logs[Math.floor(Math.random() * data.logs.length)];
    const logEl = document.createElement("div");
    logEl.className = "log-line";
    logEl.textContent = newLog;
    logsFeed.appendChild(logEl);
    if (logsFeed.children.length > 30) {
      logsFeed.removeChild(logsFeed.firstChild);
    }
    logsFeed.scrollTop = logsFeed.scrollHeight;
  }

  // 4. Subtle sparkline fluctuation to simulate real-time CUDA kernel throughput
  [0, 1, 2, 3].forEach(idx => {
    const spark = document.getElementById(`spark-path-gpu${idx}`);
    if (spark) {
      spark.style.strokeWidth = (2.0 + Math.sin(Date.now() / 800 + idx) * 0.4).toFixed(2);
    }
  });
}

