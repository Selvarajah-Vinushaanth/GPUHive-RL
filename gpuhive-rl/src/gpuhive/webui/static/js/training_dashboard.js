/**
 * GPUHive RL Training Studio - Interactive Client Script
 * Zero external CDN dependencies - Canvas-based real-time curves & live telemetry.
 */

let lastLogIdx = 0;
let isPolling = false;
let pollTimer = null;
let currentStatus = "idle";
let historyData = [];
let currentHardware = null;
let currentTrainingState = null;
let isFleetCollapsed = true;

// Color palette matching theme
const COLORS = {
  green: "#16a34a",
  blue: "#2563eb",
  purple: "#7c3aed",
  orange: "#d97706",
  cyan: "#0891b2",
  red: "#dc2626",
  slate: "#64748b",
  grid: "#e2e8f0",
  bg: "#ffffff",
};

const GPU_PALETTE = [
  "#2563eb", // blue
  "#7c3aed", // purple
  "#0891b2", // cyan
  "#16a34a", // green
  "#d97706", // amber
  "#dc2626", // red
  "#db2777", // pink
  "#4f46e5", // indigo
];

// Initialize on DOM load
window.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initSidebar();
  initNavLinks();
  initFormListeners();
  fetchInitialStatus();
  startPollingLoop();
  pollHardwareStatus();

  const savedTab = localStorage.getItem("gpuhive-training-active-tab") || "config";
  switchTrainingTab(savedTab);

  window.addEventListener("resize", renderAllCharts);
});

function initNavLinks() {
  const infLink = document.getElementById("link-inference-studio");
  const headInfLink = document.getElementById("header-link-inference-studio");
  if (window.location.hostname) {
    const targetUrl = `http://${window.location.hostname}:8080`;
    if (infLink) infLink.href = targetUrl;
    if (headInfLink) headInfLink.href = targetUrl;
  }
}

function initFormListeners() {
  const cloneChk = document.getElementById("cfg-clone");
  const samplesGroup = document.getElementById("group-clone-samples");
  const epochsGroup = document.getElementById("group-clone-epochs");

  if (cloneChk && samplesGroup && epochsGroup) {
    cloneChk.addEventListener("change", () => {
      const show = cloneChk.checked;
      samplesGroup.style.display = show ? "flex" : "none";
      epochsGroup.style.display = show ? "flex" : "none";
    });
  }

  const cfgMachine = document.getElementById("cfg-machine");
  if (cfgMachine) {
    cfgMachine.addEventListener("change", () => {
      updateFleetVisibility();
      updateDevicesStat();
    });
  }

  const btnToggleFleet = document.getElementById("btn-toggle-fleet");
  const fleetHeader = document.getElementById("fleet-topology-header");
  if (btnToggleFleet) {
    btnToggleFleet.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleFleetDetails();
    });
  }
  if (fleetHeader) {
    fleetHeader.addEventListener("click", () => {
      toggleFleetDetails();
    });
  }
}

async function fetchInitialStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) return;
    const data = await res.json();
    if (data.hardware) {
      currentHardware = data.hardware;
      renderHardware(data.hardware);
    }
    if (data.training) {
      currentTrainingState = data.training;
      updateUIWithState(data.training);
    }
  } catch (err) {
    console.error("Failed to load initial status:", err);
  }
}

let hwPollTimer = null;

async function pollHardwareStatus() {
  try {
    const res = await fetch("/api/status");
    if (res.ok) {
      const data = await res.json();
      const hw = data.hardware || data;
      if (hw && (hw.devices || hw.cluster)) {
        currentHardware = hw;
        renderHardware(hw);
      }
    }
  } catch (err) {
    // Ignore network hiccups
  } finally {
    hwPollTimer = setTimeout(pollHardwareStatus, 3000);
  }
}

function getOnlineDeviceCount() {
  if (currentHardware) {
    if (currentHardware.cluster && currentHardware.cluster.is_multi_node) {
      const nodes = currentHardware.cluster.nodes || [];
      const onlineNodes = nodes.filter(n => n.online);
      if (onlineNodes.length > 0) {
        return onlineNodes.length;
      }
      if (currentHardware.cluster.online_nodes !== undefined && currentHardware.cluster.online_nodes > 0) {
        return currentHardware.cluster.online_nodes;
      }
    }
    if (currentHardware.devices && currentHardware.devices.length > 0) {
      return currentHardware.devices.length;
    }
  }
  return null;
}

function getMaxDevices() {
  const cfgMachine = document.getElementById("cfg-machine");
  const val = cfgMachine ? cfgMachine.value : "";
  if (val === "uni-server-1gpu") return 1;
  if (val === "uni-server-2gpu") return 2;
  if (val === "hetero-4") return 4;
  if (val === "extreme-8") return 8;

  // For cluster fleet (e.g. cluster-fleet-3node, auto, or physical cluster):
  // Dynamically adapt to the count of currently ONLINE / available GPUs!
  const onlineCount = getOnlineDeviceCount();
  if (onlineCount !== null && onlineCount > 0) {
    return onlineCount;
  }

  if (currentTrainingState && currentTrainingState.metrics && currentTrainingState.metrics.max_devices) {
    return currentTrainingState.metrics.max_devices;
  }
  return 3;
}

function updateDevicesStat() {
  const maxDev = getMaxDevices();
  const m = (currentTrainingState && currentTrainingState.metrics) || {};
  const activeDev = m.active_devices !== undefined ? Number(m.active_devices).toFixed(1) : "0.0";
  setElemText("stat-devices", `${activeDev} / ${maxDev}`);
  setElemText("metric-devices-val", `${activeDev} / ${maxDev}`);
}

function updateFleetVisibility() {
  const fleetPanel = document.getElementById("fleet-topology-panel");
  const cfgMachine = document.getElementById("cfg-machine");
  if (!fleetPanel) return;

  const isMultiNodeCluster = currentHardware && currentHardware.cluster && currentHardware.cluster.is_multi_node;
  const selectedPreset = cfgMachine ? cfgMachine.value : "";
  const isFleetPreset = selectedPreset === "cluster-fleet-3node" || (selectedPreset === "auto" && isMultiNodeCluster);

  // Dynamically display ONLY when cluster-fleet preset is selected and cluster has nodes!
  if (isMultiNodeCluster && isFleetPreset) {
    fleetPanel.style.display = "block";
  } else {
    fleetPanel.style.display = "none";
  }
}

function toggleFleetDetails() {
  isFleetCollapsed = !isFleetCollapsed;
  const details = document.getElementById("fleet-details-container");
  const summaryBar = document.getElementById("fleet-summary-bar");
  const toggleBtnText = document.getElementById("fleet-toggle-text");

  if (details && summaryBar && toggleBtnText) {
    if (isFleetCollapsed) {
      details.style.display = "none";
      summaryBar.style.display = "block";
      toggleBtnText.textContent = "Show Details ▾";
    } else {
      details.style.display = "block";
      summaryBar.style.display = "none";
      toggleBtnText.textContent = "Hide Details ▴";
    }
  }
}

function renderHardware(hw) {
  currentHardware = hw;
  const pill = document.getElementById("gpu-info-text");
  const fleetPanel = document.getElementById("fleet-topology-panel");
  const fleetBadge = document.getElementById("fleet-status-badge");
  const nodesGrid = document.getElementById("fleet-nodes-grid");
  const summaryBar = document.getElementById("fleet-summary-bar");

  if (hw.cluster && hw.cluster.is_multi_node) {
    // Strictly filter to nodes that are online - never display offline nodes
    const allNodes = hw.cluster.nodes || [];
    const onlineNodes = allNodes.filter(n => n.online);
    const onlineCount = onlineNodes.length;
    const numGpus = hw.devices ? hw.devices.length : onlineCount;
    if (pill) {
      pill.textContent = `Fleet: ${onlineCount} Online (${numGpus} GPU${numGpus === 1 ? '' : 's'})`;
    }

    updateFleetVisibility();

    if (fleetBadge) {
      const totalVramMb = onlineNodes.reduce((acc, n) => {
        const gpu = (n.gpus && n.gpus[0]) || {};
        return acc + (gpu.vram_total_mb || 16384);
      }, 0);
      const vramGb = (totalVramMb / 1024).toFixed(1);
      fleetBadge.innerText = `${onlineCount} Node${onlineCount === 1 ? '' : 's'} Online (${vramGb} GB)`;
    }

    if (summaryBar) {
      if (onlineNodes.length === 0) {
        summaryBar.innerHTML = `<span style="color: #dc2626;">🔴 No online GPU nodes detected in fleet</span>`;
      } else {
        const nodePills = onlineNodes.map(n => {
          const ping = n.ping_ms < 5 ? "Coord" : `${n.ping_ms} ms`;
          return `🟢 <strong>${n.name}</strong> (${n.is_local ? 'Coord' : ping})`;
        }).join(" &nbsp;•&nbsp; ");
        summaryBar.innerHTML = nodePills;
      }
    }

    if (nodesGrid) {
      if (onlineNodes.length === 0) {
        nodesGrid.innerHTML = `
          <div class="fleet-empty-alert">
            No online GPU nodes currently active in the cluster. Start worker daemons to connect.
          </div>`;
      } else {
        nodesGrid.innerHTML = onlineNodes.map(n => {
          const gpu = (n.gpus && n.gpus[0]) || { name: "NVIDIA RTX 4070 Ti SUPER", vram_total_mb: 16376, vram_used_mb: 0 };
          const vramGb = (gpu.vram_total_mb / 1024).toFixed(1);
          const isCoord = n.is_local;
          const pingStr = n.ping_ms < 5 ? "0.1 ms" : `${n.ping_ms} ms`;
          const cleanName = (gpu.name || "NVIDIA GPU").replace(/NVIDIA (GeForce )?/i, "");

          return `
            <div class="fleet-node-card ${isCoord ? 'node-coord' : ''}">
              <div class="fnode-top">
                <div class="fnode-title-group">
                  <span class="fnode-dot"></span>
                  <span class="fnode-name">${n.name}</span>
                </div>
                <span class="fnode-role-badge ${isCoord ? 'fnode-role-coord' : 'fnode-role-worker'}">
                  ${isCoord ? 'Coordinator' : 'Worker'}
                </span>
              </div>
              <div class="fnode-meta-grid">
                <div>Host: <strong>${n.host}:${n.port}</strong></div>
                <div>Network RTT: <strong style="color: ${n.ping_ms < 5 ? '#10b981' : '#0284c7'};">${pingStr}</strong></div>
                <div>Status: <strong style="color: #10b981;">Active / Synced</strong></div>
                <div>Fabric: <strong>Zero-Copy RPC</strong></div>
              </div>
              <div class="fnode-gpu-box">
                <div class="fnode-gpu-title">
                  <span>GPU 0: ${cleanName}</span>
                  <span style="color: var(--accent-blue); font-size: 10px; font-weight: 700;">${vramGb} GB</span>
                </div>
                <div class="fnode-gpu-bar-wrap">
                  <div class="fnode-gpu-bar-track">
                    <div class="fnode-gpu-bar-fill" style="width: 4%;"></div>
                  </div>
                  <div class="fnode-gpu-stats">
                    <span>Allocated: 0.0 GB</span>
                    <span>Total: ${vramGb} GB</span>
                  </div>
                </div>
              </div>
            </div>
          `;
        }).join('');
      }
    }
    updateDevicesStat();
    return;
  }

  if (fleetPanel) fleetPanel.style.display = "none";
  if (pill && hw.devices && hw.devices.length > 0) {
    const d = hw.devices[0];
    const count = hw.devices.length;
    if (hw.has_real_gpu) {
      pill.textContent = count > 1 ? `${d.name} (${count} GPUs)` : `${d.name} (${Math.round(d.vram_total_mb / 1024)}GB)`;
    } else {
      pill.textContent = `${d.name} [Simulated]`;
    }
  }

  const sidebarGpu = document.getElementById("sidebar-gpu-model");
  if (sidebarGpu && hw.devices && hw.devices.length > 0) {
    const rawName = hw.devices[0].name || "RTX 4070 Ti SUPER";
    sidebarGpu.textContent = rawName.replace(/NVIDIA (GeForce )?/i, "");
  }
  updateDevicesStat();
}

function startPollingLoop() {
  if (pollTimer) clearTimeout(pollTimer);
  const poll = async () => {
    try {
      const res = await fetch(`/api/train_progress?from_log=${lastLogIdx}`);
      if (res.ok) {
        const state = await res.json();
        // If a new training run started and backend log_count is less than lastLogIdx,
        // reset lastLogIdx to 0 so we continuously append the new run's logs from the beginning!
        if (state.log_count !== undefined && state.log_count < lastLogIdx) {
          lastLogIdx = 0;
          const resRestart = await fetch(`/api/train_progress?from_log=0`);
          if (resRestart.ok) {
            const restartedState = await resRestart.json();
            updateUIWithState(restartedState);
            return;
          }
        }
        updateUIWithState(state);
      }
    } catch (e) {
      // Network hiccup or server reloading
    } finally {
      const delay = currentStatus === "running" ? 600 : 2000;
      pollTimer = setTimeout(poll, delay);
    }
  };
  poll();
}

function updateUIWithState(state) {
  currentTrainingState = state;
  currentStatus = state.status || "idle";

  // Update status badge & dot
  const statusText = document.getElementById("pipeline-status-text");
  const statusDot = document.getElementById("status-dot-indicator");
  const actionMsg = document.getElementById("train-action-msg");
  const spinner = document.getElementById("train-spinner");
  const btnStart = document.getElementById("btn-train-start");
  const btnStop = document.getElementById("btn-train-stop");

  if (statusText) statusText.textContent = `STATUS: ${currentStatus.toUpperCase()}`;
  if (statusDot) {
    statusDot.className = currentStatus === "running" ? "status-dot running" : "status-dot";
  }

  if (btnStart) btnStart.disabled = currentStatus === "running";
  if (btnStop) btnStop.disabled = currentStatus !== "running";
  if (spinner) spinner.style.display = currentStatus === "running" ? "inline-block" : "none";

  if (actionMsg) {
    if (currentStatus === "running") {
      actionMsg.textContent = `Training stage: ${state.current_stage || "active"}`;
    } else if (currentStatus === "completed") {
      actionMsg.textContent = "Training finished successfully!";
    } else if (currentStatus === "stopped") {
      actionMsg.textContent = "Training halted by user.";
    } else {
      actionMsg.textContent = "Ready to train";
    }
  }

  // Update Elapsed Time
  const timeBadge = document.getElementById("stepper-time-badge");
  const statElapsed = document.getElementById("stat-elapsed");
  const statSub = document.getElementById("stat-status-sub");
  const elapsed = (state.elapsed_seconds || 0).toFixed(1) + "s";
  if (timeBadge) timeBadge.textContent = `Elapsed: ${elapsed}`;
  if (statElapsed) statElapsed.textContent = elapsed;
  if (statSub) statSub.textContent = `Status: ${currentStatus}`;

  // Update KPIs
  const m = state.metrics || {};
  const rewardStr = m.mean_reward !== undefined ? (m.mean_reward >= 0 ? "+" : "") + Number(m.mean_reward).toFixed(2) : "+0.00";
  setElemText("stat-reward", rewardStr);
  setElemText("stat-reward-2", rewardStr);

  const speedupStr = m.mean_speedup !== undefined ? Number(m.mean_speedup).toFixed(2) + "x" : "1.00x";
  setElemText("stat-speedup", speedupStr);
  setElemText("stat-speedup-2", speedupStr);

  const polLossStr = m.policy_loss !== undefined ? Number(m.policy_loss).toFixed(4) : "0.0000";
  setElemText("stat-loss-policy", polLossStr);
  setElemText("stat-loss-policy-2", polLossStr);

  const valLossNum = m.value_loss !== undefined ? Number(m.value_loss) : 0;
  const valLossStr = valLossNum.toFixed(2);
  setElemText("stat-loss-value", valLossStr);
  setElemText("stat-loss-value-2", valLossStr);

  const entropyNum = m.entropy !== undefined ? Number(m.entropy) : 0;
  const entropyStr = (entropyNum < 0 ? "−" : "") + Math.abs(entropyNum).toFixed(4);
  setElemText("stat-entropy", entropyStr);
  setElemText("stat-entropy-top", entropyStr);

  const subValue = document.getElementById("stat-sub-value");
  if (subValue) {
    subValue.textContent = "The Critic is learning to predict scheduling outcomes.";
  }
  const subValueTop = document.getElementById("stat-sub-value-top");
  if (subValueTop) {
    subValueTop.textContent = "The Critic is learning to predict scheduling outcomes.";
  }

  const subEntropy = document.getElementById("stat-sub-entropy");
  const subEntropyTop = document.getElementById("stat-sub-entropy-top");
  const entropyText = (entropyNum < 0.05)
    ? "The policy has become highly confident and less exploratory"
    : "Exploration coefficient";
  if (subEntropy) subEntropy.textContent = entropyText;
  if (subEntropyTop) subEntropyTop.textContent = entropyText;

  updateDevicesStat();
  updateFleetVisibility();
  const gatePassStr = m.gate1_pass_rate !== undefined ? Number(m.gate1_pass_rate).toFixed(1) + "%" : "100.0%";
  setElemText("stat-gate-pass", gatePassStr);
  setElemText("stat-gate-pass-top", gatePassStr);

  // Update Metrics Tab Deep Cards
  setElemText("metric-reward-val", rewardStr);
  setElemText("metric-speedup-val", speedupStr);
  setElemText("metric-ploss-val", polLossStr);
  setElemText("metric-vloss-val", valLossStr);
  setElemText("metric-entropy-val", entropyStr);
  setElemText("metric-gate-val", gatePassStr);
  setElemText("metric-elapsed-val", elapsed);

  const metricSubEntropy = document.getElementById("metric-sub-entropy");
  if (metricSubEntropy) metricSubEntropy.textContent = entropyText;
  const metricSubValue = document.getElementById("metric-sub-value");
  if (metricSubValue) metricSubValue.textContent = "The Critic is learning to predict scheduling outcomes.";

  // Update Stepper Cards
  updateStageCard(1, state.stage1, state.stage_idx === 1);
  updateStageCard(2, state.stage2, state.stage_idx === 2);
  updateStageCard(3, state.stage3, state.stage_idx === 3);
  updateStageCard(4, state.stage4, state.stage_idx === 4);

  // Update Stepper specific pills
  if (state.stage1) {
    setElemText("stage-val-samples", Number(state.stage1.samples || 2048).toLocaleString());
    setElemText("stage-val-epochs", `${state.stage1.epochs || 0} / ${state.config?.clone_epochs || 10}`);
    setElemText("stage-val-loss", Number(state.stage1.loss || 0).toFixed(4));
    setElemText("stage-val-time-1", (state.stage1.wall_seconds || 0).toFixed(1) + "s");
  }
  if (state.stage2) {
    setElemText("stage-val-steps", `${Number(state.stage2.timesteps || 0).toLocaleString()} / ${Number(state.stage2.total_steps || 4000).toLocaleString()}`);
    setElemText("stage-val-reward", (state.stage2.mean_reward >= 0 ? "+" : "") + Number(state.stage2.mean_reward || 0).toFixed(2));
    setElemText("stage-val-speedup", Number(state.stage2.mean_speedup || 1.0).toFixed(2) + "x");
    setElemText("stage-val-time-2", (state.stage2.wall_seconds || 0).toFixed(1) + "s");
  }
  if (state.stage3) {
    const isFt = (state.stage3.total_steps || 0) > 0;
    setElemText("stage-val-mode", isFt ? "Live Calibration" : "Simulated Skip");
    setElemText("stage-val-ftsteps", Number(state.stage3.total_steps || 0).toLocaleString());
    setElemText("stage-val-time-3", (state.stage3.wall_seconds || 0).toFixed(1) + "s");
  }
  if (state.stage4) {
    if (state.stage4.artefact_name) setElemText("stage-val-artefact", state.stage4.artefact_name);
    if (state.stage4.sha256) setElemText("stage-val-sha", state.stage4.sha256.substring(0, 12) + "...");
    setElemText("stage-val-final-speedup", Number(state.stage4.speedup_final || 1.0).toFixed(2) + "x");
  }

  // Update Logs in Terminal
  if (state.new_logs && state.new_logs.length > 0) {
    appendLogs(state.new_logs);
    lastLogIdx = (state.log_count !== undefined) ? state.log_count : (lastLogIdx + state.new_logs.length);
  }

  // Update History and render charts
  if (state.history && state.history.length > 0) {
    historyData = state.history;
    renderAllCharts();
  }
}

function updateStageCard(stageNum, stageData, isCurrent) {
  const card = document.getElementById(`stage-card-${stageNum}`);
  const tag = document.getElementById(`stage-tag-${stageNum}`);
  const progFill = document.getElementById(`stage-prog-${stageNum}`);
  if (!card || !stageData) return;

  const status = (stageData.status || "pending").toLowerCase();
  card.className = `stepper-card ${status === "running" ? "active" : (status === "completed" ? "completed" : "")}`;

  if (tag) {
    tag.textContent = status.toUpperCase();
    tag.className = `status-tag tag-${status}`;
  }

  if (progFill) {
    let pct = stageData.progress || 0;
    if (status === "completed") pct = 100;
    progFill.style.width = `${Math.min(100, Math.max(0, pct))}%`;
  }
}

function setElemText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

function appendLogs(logs) {
  const terminal = document.getElementById("console-terminal");
  const chk = document.getElementById("chk-autoscroll");
  if (!terminal) return;

  for (const line of logs) {
    const div = document.createElement("div");
    div.className = "log-line";

    if (line.includes("[Stage") || line.includes("[*]")) {
      div.className += " log-stage";
    } else if (line.includes("[✓") || line.includes("[✨")) {
      div.className += " log-success";
    } else if (line.includes("[PPO")) {
      div.className += " log-ppo";
    } else if (line.includes("[USER]")) {
      div.className += " log-user";
    } else if (line.includes("[!")) {
      div.className += " log-warning";
    }
    div.textContent = line;
    terminal.appendChild(div);
  }

  if (chk && chk.checked) {
    terminal.scrollTop = terminal.scrollHeight;
  }
}

function clearLogs() {
  const terminal = document.getElementById("console-terminal");
  if (terminal) {
    terminal.innerHTML = '<div class="log-line log-system">[GPUHive RL Studio] Console cleared.</div>';
  }
}

function copyLogs() {
  const terminal = document.getElementById("console-terminal");
  if (terminal) {
    navigator.clipboard.writeText(terminal.innerText).then(() => {
      const line = document.createElement("div");
      line.className = "log-line log-system";
      line.textContent = `[${new Date().toLocaleTimeString()}] [Clipboard] Logs copied to clipboard.`;
      terminal.appendChild(line);
      terminal.scrollTop = terminal.scrollHeight;
    });
  }
}

// -------------------------------------------------------------
// Canvas Convergence Curves Rendering Engine (Zero CDN Dependency)
// -------------------------------------------------------------
function renderAllCharts() {
  if (!historyData || historyData.length === 0) return;

  const lastItem = historyData[historyData.length - 1];
  const totalSteps = lastItem && (lastItem.step || lastItem.timesteps)
    ? (lastItem.step || lastItem.timesteps)
    : (historyData.length * 40);

  // Chart 1: Reward & Speedup
  const rewards = historyData.map(d => d.reward);
  const speedups = historyData.map(d => d.speedup);
  drawDualSeriesChart(
    "chart-reward-speedup",
    rewards,
    speedups,
    "Reward",
    "Speedup (x)",
    COLORS.green,
    COLORS.blue,
    false,
    totalSteps
  );

  // Chart 2: Losses (Policy & Value Loss)
  const polLosses = historyData.map(d => d.policy_loss);
  const valLosses = historyData.map(d => d.value_loss);
  drawDualSeriesChart(
    "chart-losses",
    polLosses,
    valLosses,
    "Actor Loss",
    "Critic Loss",
    COLORS.purple,
    COLORS.orange,
    true,
    totalSteps
  );

  // Chart 3: Entropy & Single Device Fallback Rate
  const entropies = historyData.map(d => d.entropy);
  const singleRates = historyData.map(d => d.single_rate);
  drawDualSeriesChart(
    "chart-entropy",
    entropies,
    singleRates,
    "Entropy",
    "Single-GPU Fallback (%)",
    COLORS.cyan,
    COLORS.red,
    true,
    totalSteps
  );
}

function drawDualSeriesChart(canvasId, s1, s2, label1, label2, color1, color2, clampZero = false, maxSteps = null) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;

  // Setup HiDPI sizing
  const rect = canvas.getBoundingClientRect();
  if (rect.width > 0 && rect.height > 0) {
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);
  }

  const w = rect.width;
  const h = rect.height;
  ctx.clearRect(0, 0, w, h);

  const padLeft = 42;
  const padRight = 42;
  const padTop = 16;
  const padBottom = 22;
  const plotW = w - padLeft - padRight;
  const plotH = h - padTop - padBottom;

  if (plotW <= 0 || plotH <= 0 || s1.length < 2) {
    // Draw placeholder
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Awaiting initial PPO training iterations...", w / 2, h / 2);
    return;
  }

  // Draw Grid lines
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  ctx.strokeStyle = isDark ? "rgba(255, 255, 255, 0.08)" : COLORS.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    const y = padTop + (plotH / 4) * i;
    ctx.moveTo(padLeft, y);
    ctx.lineTo(w - padRight, y);
  }
  ctx.stroke();

  // Compute Bounds for Series 1 (Left Y-Axis)
  let min1 = Math.min(...s1);
  let max1 = Math.max(...s1);
  if (clampZero && min1 > 0) min1 = 0;
  if (max1 === min1) { max1 += 1; min1 -= 1; }
  const range1 = max1 - min1;

  // Compute Bounds for Series 2 (Right Y-Axis)
  let min2 = Math.min(...s2);
  let max2 = Math.max(...s2);
  if (clampZero && min2 > 0) min2 = 0;
  if (max2 === min2) { max2 += 1; min2 -= 1; }
  const range2 = max2 - min2;

  // Draw Series 1 Line
  drawLineSeries(ctx, s1, min1, range1, padLeft, padTop, plotW, plotH, color1);

  // Draw Series 2 Line
  drawLineSeries(ctx, s2, min2, range2, padLeft, padTop, plotW, plotH, color2);

  // Axis Labels Left (Series 1)
  ctx.fillStyle = color1;
  ctx.font = "9.5px monospace";
  ctx.textAlign = "right";
  ctx.fillText(formatNum(max1), padLeft - 6, padTop + 8);
  ctx.fillText(formatNum(min1), padLeft - 6, padTop + plotH);

  // Axis Labels Right (Series 2)
  ctx.fillStyle = color2;
  ctx.textAlign = "left";
  ctx.fillText(formatNum(max2), w - padRight + 6, padTop + 8);
  ctx.fillText(formatNum(min2), w - padRight + 6, padTop + plotH);

  // X Axis endpoints
  ctx.fillStyle = isDark ? "#94a3b8" : COLORS.slate;
  ctx.textAlign = "left";
  ctx.fillText("0", padLeft, h - 6);
  ctx.textAlign = "right";
  const stepLabel = maxSteps !== null ? `${Number(maxSteps).toLocaleString()} steps` : `${s1.length * 40} steps`;
  ctx.fillText(stepLabel, w - padRight, h - 6);
}

function drawLineSeries(ctx, series, minVal, rangeVal, padLeft, padTop, plotW, plotH, color) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.8;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();

  const stepX = plotW / (series.length - 1);
  for (let i = 0; i < series.length; i++) {
    const val = series[i];
    const normY = (val - minVal) / rangeVal;
    const x = padLeft + i * stepX;
    const y = padTop + plotH - (normY * plotH);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Draw subtle gradient area under curve
  ctx.lineTo(padLeft + (series.length - 1) * stepX, padTop + plotH);
  ctx.lineTo(padLeft, padTop + plotH);
  ctx.closePath();
  ctx.fillStyle = hexToRgba(color, 0.08);
  ctx.fill();
}

function formatNum(n) {
  if (Math.abs(n) >= 100) return n.toFixed(0);
  if (Math.abs(n) >= 1) return n.toFixed(2);
  return n.toFixed(3);
}

function hexToRgba(hex, alpha) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// -------------------------------------------------------------
// Interactive Operations (Start, Stop, Reset, Test Policy)
// -------------------------------------------------------------
async function startTraining() {
  const machine = document.getElementById("cfg-machine")?.value || "hetero-4";
  const pretrain_steps = parseInt(document.getElementById("cfg-pretrain-steps")?.value || "4000");
  const envs = parseInt(document.getElementById("cfg-envs")?.value || "4");
  const lr = parseFloat(document.getElementById("cfg-lr")?.value || "0.0003");
  const finetune_steps = parseInt(document.getElementById("cfg-finetune-steps")?.value || "0");
  const clone = document.getElementById("cfg-clone")?.checked ?? true;
  const clone_samples = parseInt(document.getElementById("cfg-clone-samples")?.value || "2048");
  const clone_epochs = parseInt(document.getElementById("cfg-clone-epochs")?.value || "10");

  const payload = {
    machine,
    pretrain_steps,
    envs,
    lr,
    finetune_steps,
    clone,
    clone_samples,
    clone_epochs,
  };

  const btnStart = document.getElementById("btn-train-start");
  if (btnStart) btnStart.disabled = true;

  try {
    const res = await fetch("/api/train_start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await res.json();
    if (!result.success) {
      alert("Could not start training: " + (result.message || "Unknown error"));
      if (btnStart) btnStart.disabled = false;
    } else {
      lastLogIdx = 0;
      const terminal = document.getElementById("console-terminal");
      if (terminal && terminal.children.length > 1) {
        const divider = document.createElement("div");
        divider.className = "log-line log-stage";
        divider.style.marginTop = "12px";
        divider.style.paddingTop = "8px";
        divider.style.borderTop = "1px dashed #64748b";
        divider.textContent = `[GPUHive RL Studio] ---------------- New Run (${new Date().toLocaleTimeString()}) ----------------`;
        terminal.appendChild(divider);
      }
    }
  } catch (err) {
    alert("Network error starting training: " + err);
    if (btnStart) btnStart.disabled = false;
  }
}

async function stopTraining() {
  try {
    await fetch("/api/train_stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
  } catch (err) {
    console.error("Stop training error:", err);
  }
}

async function resetTraining() {
  if (currentStatus === "running") {
    if (!confirm("Training is currently in progress. Reset session anyway?")) return;
  }
  try {
    await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    lastLogIdx = 0;
    historyData = [];
    clearLogs();
    fetchInitialStatus();
  } catch (err) {
    console.error("Reset error:", err);
  }
}

async function testPolicyInference() {
  const task = document.getElementById("eval-task")?.value || "matmul";
  const size = parseInt(document.getElementById("eval-size")?.value || "2048");
  const btn = document.getElementById("btn-eval");
  const resultBox = document.getElementById("eval-result-box");

  if (btn) {
    btn.disabled = true;
    btn.textContent = "Inferring...";
  }

  try {
    const res = await fetch("/api/test_policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task, size }),
    });
    const data = await res.json();
    if (data.success && data.result) {
      renderPolicyDecision(data.result);
      if (resultBox) resultBox.style.display = "block";
    } else {
      alert("Policy inference failed: " + (data.error || "Unknown error"));
    }
  } catch (err) {
    alert("Error executing policy test: " + err);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = "<span>⚡ Test Policy</span>";
    }
  }
}

function renderPolicyDecision(result) {
  setElemText("eval-speedup", `${result.predicted_speedup}x`);
  const labels = result.node_labels || {};
  const devText = (result.selected_gpus || []).map(g => labels[g] || `GPU ${g}`).join(", ") || "GPU 0";
  setElemText("eval-devices", devText);
  setElemText("eval-chunk", result.chunk_size || "Default");
  setElemText("eval-comm", result.comm_path || "P2P_DIRECT");

  const gateBadge = document.getElementById("eval-gate1-badge");
  if (gateBadge) {
    if (result.gate1_approved) {
      gateBadge.className = "badge-gate-pass";
      gateBadge.textContent = "Gate 1: Approved (Feasible)";
    } else {
      gateBadge.className = "status-tag tag-warning";
      gateBadge.textContent = "Gate 1: Fallback (" + (result.gate1_reason || "Masked") + ")";
    }
  }

  // Render distribution bar
  const distBar = document.getElementById("eval-dist-bar");
  if (distBar && result.work_distribution) {
    distBar.innerHTML = "";
    const shares = result.work_distribution;
    const gpus = result.selected_gpus || [];

    shares.forEach((share, idx) => {
      const slice = document.createElement("div");
      slice.className = "dist-slice";
      const pct = (share * 100).toFixed(1);
      slice.style.width = `${pct}%`;
      slice.style.backgroundColor = GPU_PALETTE[idx % GPU_PALETTE.length];
      const gId = gpus[idx] ?? idx;
      const label = labels[gId] ? labels[gId].replace("GPU ", "G") : `GPU${gId}`;
      slice.textContent = `${label}: ${pct}%`;
      slice.title = `${labels[gId] || 'GPU ' + gId}: ${share * 100}% workload share`;
      distBar.appendChild(slice);
    });
  }
}

// ---------------------------------------------------------------------------
// THEME & SIDEBAR STATE MANAGEMENT (Shopeers Glass UX)
// ---------------------------------------------------------------------------
function initTheme() {
  const saved = localStorage.getItem("gpuhive-theme") || "light";
  document.documentElement.setAttribute("data-theme", saved);
}

function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme") || "light";
  const next = current === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("gpuhive-theme", next);
  logConsole(`[Theme] Switched to ${next === "dark" ? "Obsidian Dark Glass" : "Light Professional"} mode.`);
  renderAllCharts();
}

function toggleSidebar() {
  const sidebar = document.getElementById("sidebar");
  if (!sidebar) return;
  sidebar.classList.toggle("collapsed");
}

function initSidebar() {
  const sidebar = document.getElementById("sidebar");
  if (sidebar) {
    sidebar.classList.remove("collapsed");
    try { localStorage.removeItem("gpuhive-sidebar-collapsed"); } catch (e) {}
  }
}

// ---------------------------------------------------------------------------
// FOCUSED TAB VIEW SWITCHER (Single Active Pane, Zero Clutter)
// ---------------------------------------------------------------------------
function switchTrainingTab(tabId, ev) {
  if (ev) ev.preventDefault();

  const validTabs = ["config", "stepper", "curves", "metrics", "eval", "fleet", "console"];
  if (!validTabs.includes(tabId)) {
    tabId = "config";
  }

  // 1. Switch active view pane
  validTabs.forEach(id => {
    const view = document.getElementById(`view-${id}`);
    if (view) {
      if (id === tabId) {
        view.classList.add("active");
      } else {
        view.classList.remove("active");
      }
    }
  });

  // 2. Switch active top view-tab-pill
  validTabs.forEach(id => {
    const btn = document.getElementById(`tab-btn-${id}`);
    if (btn) {
      if (id === tabId) {
        btn.classList.add("active");
      } else {
        btn.classList.remove("active");
      }
    }
  });

  // 3. Switch active sidebar nav item
  validTabs.forEach(id => {
    const navItem = document.getElementById(`nav-item-${id}`);
    if (navItem) {
      if (id === tabId) {
        navItem.classList.add("active");
      } else {
        navItem.classList.remove("active");
      }
    }
  });

  localStorage.setItem("gpuhive-training-active-tab", tabId);

  // Tab-specific responsive layout updates
  if (tabId === "curves") {
    setTimeout(renderAllCharts, 60);
  } else if (tabId === "console") {
    setTimeout(scrollConsoleToBottom, 50);
  }
}

function logConsole(msg) {
  appendLogs([msg]);
}

function scrollConsoleToBottom() {
  const terminal = document.getElementById("console-terminal");
  if (terminal) {
    terminal.scrollTop = terminal.scrollHeight;
  }
}

function handleSearchKey(ev) {
  if (ev.key === "Enter") {
    const q = ev.target.value.toLowerCase().trim();
    if (!q) return;
    if (q.includes("step") || q.includes("stage") || q.includes("pipe")) {
      switchTrainingTab("stepper");
    } else if (q.includes("curve") || q.includes("loss") || q.includes("chart") || q.includes("graph")) {
      switchTrainingTab("curves");
    } else if (q.includes("metric") || q.includes("telemet") || q.includes("stat")) {
      switchTrainingTab("metrics");
    } else if (q.includes("eval") || q.includes("play") || q.includes("infer") || q.includes("test")) {
      switchTrainingTab("eval");
    } else if (q.includes("fleet") || q.includes("topo") || q.includes("cluster") || q.includes("gpu")) {
      switchTrainingTab("fleet");
    } else if (q.includes("log") || q.includes("console") || q.includes("term")) {
      switchTrainingTab("console");
    } else {
      switchTrainingTab("config");
      const cfg = document.getElementById("cfg-machine");
      if (cfg) {
        for (let i = 0; i < cfg.options.length; i++) {
          if (cfg.options[i].text.toLowerCase().includes(q)) {
            cfg.selectedIndex = i;
            updateFleetVisibility();
            updateDevicesStat();
            break;
          }
        }
      }
    }
  }
}

window.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    const searchInput = document.getElementById("global-search-input");
    if (searchInput) {
      searchInput.focus();
      searchInput.select();
    }
  }
});

