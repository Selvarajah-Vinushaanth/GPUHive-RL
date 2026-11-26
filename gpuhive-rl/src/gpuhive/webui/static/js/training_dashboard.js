/* ==========================================================================
   GPUHive RL Training Studio — Client Controller
   Real PPO Metrics | Experiment Comparison | Interactive Canvas Charts
   ========================================================================== */

const VIEW_META = {
  config: {
    title: "Curriculum & Training Setup",
    subtitle: "Configure 4-stage PPO curriculum, hyperparameters, and sealed policy checkpoints"
  },
  curves: {
    title: "Learning Curves & Training Metrics",
    subtitle: "Real PPO optimization progress — episode reward, speedup, losses, and entropy"
  },
  experiments: {
    title: "Experiments & Checkpoints",
    subtitle: "Inspect saved policy artefacts, verify SHA-256 seals, and compare training runs"
  },
  eval: {
    title: "Policy Playground (Inference)",
    subtitle: "Evaluate active RL policy scheduling decisions against live cluster hardware"
  },
  fleet: {
    title: "Cluster Fleet Topology",
    subtitle: "Master and worker servers discovered via cluster.yaml with live GPU telemetry"
  },
  console: {
    title: "Training Logs Console",
    subtitle: "Filterable real-time logs for behaviour cloning, PPO rollouts, fine-tuning, and errors"
  }
};

const GPU_PALETTE = ["#4f46e5", "#059669", "#2563eb", "#d97706", "#0891b2", "#db2777"];
const COMPARE_PALETTE = ["#4f46e5", "#059669", "#d97706", "#dc2626"];

let currentStatus = "idle";
let historyData = [];
let rawLogs = [];
let lastLogIdx = 0;
let activeLogFilter = "all";
let lastHardwareData = null;
let allExperiments = [];
let selectedExperimentIds = new Set();
let inferenceHistory = [];
let pollIntervalId = null;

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

function showBanner(msg) {
  const b = document.getElementById("system-banner");
  const t = document.getElementById("system-banner-text");
  if (!b || !t) return;
  t.textContent = msg;
  b.classList.add("visible");
}

function hideBanner() {
  document.getElementById("system-banner")?.classList.remove("visible");
}

/* ==========================================================================
   THEME, SIDEBAR & NAVIGATION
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
  renderAllCharts();
  if (lastHardwareData) renderFleetTopologySvg(lastHardwareData);
  renderExperimentComparison();
}

function toggleSidebar() {
  document.getElementById("sidebar")?.classList.toggle("collapsed");
}

function openMobileSidebar() {
  document.getElementById("sidebar")?.classList.add("mobile-open");
  document.getElementById("sidebar-backdrop")?.classList.add("open");
}

function closeMobileSidebar() {
  document.getElementById("sidebar")?.classList.remove("mobile-open");
  document.getElementById("sidebar-backdrop")?.classList.remove("open");
}

function switchTrainingTab(tabId, ev) {
  if (ev) ev.preventDefault();
  if (tabId === "stepper") tabId = "config";
  if (tabId === "metrics") tabId = "curves";
  const valid = ["config", "curves", "experiments", "eval", "fleet", "console"];
  if (!valid.includes(tabId)) tabId = "config";

  valid.forEach(id => {
    document.getElementById(`view-${id}`)?.classList.toggle("active", id === tabId);
    document.getElementById(`nav-item-${id}`)?.classList.toggle("active", id === tabId);
  });

  const meta = VIEW_META[tabId] || VIEW_META.config;
  setText("header-page-title", meta.title);
  setText("header-page-subtitle", meta.subtitle);
  localStorage.setItem("gpuhive-training-active-tab", tabId);
  closeMobileSidebar();

  if (tabId === "curves") setTimeout(renderAllCharts, 40);
  else if (tabId === "experiments") loadExperiments();
  else if (tabId === "fleet" && lastHardwareData) setTimeout(() => renderFleetTopologySvg(lastHardwareData), 40);
  else if (tabId === "console") setTimeout(scrollConsoleToBottom, 40);
}

/* ==========================================================================
   INITIAL STATUS & POLLING
   ========================================================================== */
async function fetchInitialStatus() {
  try {
    const res = await fetch("/api/training_status", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    hideBanner();

    if (data.hardware) {
      lastHardwareData = data.hardware;
      renderHardwareInfo(data.hardware);
      renderFleetTopologySvg(data.hardware);
      renderFleetCards(data.hardware);
    }

    if (data.presets && Array.isArray(data.presets)) {
      syncPresetsDropdown(data.presets);
    }

    if (data.active_policy) {
      renderActivePolicy(data.active_policy);
    }

    if (data.experiments_count !== undefined) {
      setText("nav-badge-exp", String(data.experiments_count));
    }

    if (data.training) {
      applyTrainingState(data.training);
      if (Array.isArray(data.training.logs) && data.training.logs.length > rawLogs.length) {
        rawLogs = [...data.training.logs];
        lastLogIdx = rawLogs.length;
        renderFilteredLogs();
      }
    }
  } catch (err) {
    showBanner(`Unable to connect to Training Studio API (${err.message}).`);
    const pill = document.getElementById("header-cluster-pill");
    if (pill) pill.className = "pill pill-err";
    setText("gpu-info-text", "Disconnected");
    const sbPill = document.getElementById("sidebar-conn-pill");
    if (sbPill) sbPill.className = "pill pill-err";
    setText("sidebar-conn-text", "Offline");
  }
}

async function pollProgress() {
  try {
    const res = await fetch(`/api/train_progress?from_log=${lastLogIdx}`, { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    applyTrainingState(data);

    if (Array.isArray(data.new_logs) && data.new_logs.length > 0) {
      rawLogs.push(...data.new_logs);
      lastLogIdx = data.log_count ?? rawLogs.length;
      renderFilteredLogs();
    }
  } catch (_) {}
}

function syncPresetsDropdown(presets) {
  const sel = document.getElementById("cfg-machine");
  if (!sel) return;
  const currentVal = sel.value;
  const labels = {
    "cluster-fleet-3node": "cluster-fleet-3node (Live 3-Node Cluster)",
    "hetero-4": "hetero-4 (Heterogeneous 4-GPU Profile)",
    "uni-server-2gpu": "uni-server-2gpu (2-GPU Server)",
    "uni-server-1gpu": "uni-server-1gpu (1-GPU Server)",
    "extreme-8": "extreme-8 (8-GPU Cluster Profile)",
    "auto": "auto (Live Detected Hardware)"
  };
  sel.innerHTML = presets.map(p => `<option value="${escHtml(p)}">${escHtml(labels[p] || p)}</option>`).join("");
  if (presets.includes(currentVal)) sel.value = currentVal;
}

/* ==========================================================================
   HARDWARE & FLEET RENDERING (100% REAL TELEMETRY)
   ========================================================================== */
function stateMeta(state) {
  switch (state) {
    case "busy": return { label: "Busy", pill: "pill-warn", color: "#d97706" };
    case "offline": return { label: "Disconnected", pill: "pill-offline", color: "#64748b" };
    default: return { label: "Connected", pill: "pill-ok", color: "#059669" };
  }
}

function renderHardwareInfo(hw) {
  const cudaStr = hw.cuda_version && hw.cuda_version !== "unavailable" && hw.cuda_version !== "N/A"
    ? `CUDA ${hw.cuda_version}`
    : "CPU Mode";
  const drvStr = hw.driver_version && hw.driver_version !== "unavailable" && hw.driver_version !== "N/A"
    ? `Driver ${hw.driver_version}`
    : "No NVML";

  const dev0 = (hw.devices || [])[0];
  const shortModel = dev0 ? dev0.name.replace(/NVIDIA (GeForce )?/i, "") : "No GPU Detected";
  const vramGb = dev0 ? `${(dev0.vram_total_mb / 1024).toFixed(0)} GB` : "0 GB";

  setText("sidebar-gpu-model", shortModel);
  setText("sidebar-gpu-specs", `${vramGb} • ${cudaStr} • ${drvStr}`);

  const sbPill = document.getElementById("sidebar-conn-pill");
  if (sbPill) sbPill.className = "pill pill-ok";
  setText("sidebar-conn-text", "Online");

  const cluster = hw.cluster;
  const headerPill = document.getElementById("header-cluster-pill");
  const fleetBadge = document.getElementById("fleet-status-badge");

  if (cluster && cluster.is_multi_node) {
    const on = cluster.online_nodes || 0;
    const tot = cluster.total_nodes || 0;
    const off = cluster.offline_nodes || 0;
    setText("nav-badge-fleet", `${on}/${tot}`);
    setText("gpu-info-text", `${on}/${tot} Nodes (${Math.round((cluster.total_fleet_vram_mb || 0) / 1024)} GB)`);
    if (headerPill) headerPill.className = off > 0 ? "pill pill-warn" : "pill pill-ok";
    if (fleetBadge) {
      fleetBadge.className = off > 0 ? "pill pill-warn" : "pill pill-ok";
      fleetBadge.textContent = `${on}/${tot} Online${off > 0 ? ` • ${off} Disconnected` : ""}`;
    }
  } else {
    setText("nav-badge-fleet", `${(hw.devices || []).length} GPU`);
    setText("gpu-info-text", `${shortModel} (${vramGb})`);
    if (headerPill) headerPill.className = hw.has_real_gpu ? "pill pill-ok" : "pill pill-warn";
    if (fleetBadge) {
      fleetBadge.className = "pill pill-info";
      fleetBadge.textContent = hw.has_real_gpu ? "Single-Node CUDA" : "Simulated Profile";
    }
  }
}

function renderFleetTopologySvg(hw) {
  const container = document.getElementById("fleet-topology-svg");
  if (!container || !hw) return;

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const surface = isDark ? "#111a2e" : "#ffffff";
  const border = isDark ? "#2d3f5e" : "#cbd5e1";
  const textPrimary = isDark ? "#f1f5f9" : "#0f172a";
  const textMuted = isDark ? "#94a3b8" : "#64748b";
  const pillBg = isDark ? "#18233a" : "#f1f5f9";

  const nodes = (hw.cluster && Array.isArray(hw.cluster.nodes) && hw.cluster.nodes.length)
    ? hw.cluster.nodes
    : [{
        name: "local-host", host: "127.0.0.1", port: 8081, is_local: true, online: true, state: "connected",
        ping_ms: 0.0, network_gbps: 12.0, gpus: hw.devices || []
      }];

  const master = nodes.find(n => n.is_local) || nodes[0];
  const workers = nodes.filter(n => n !== master);

  const W = 820;
  const H = Math.max(195, workers.length * 84 + 32);
  const mX = 36, mY = H / 2 - 40, mW = 240, mH = 80;
  const wX = 530, wW = 250, wH = 70;
  const masterMeta = stateMeta(master.state || (master.online ? "connected" : "offline"));
  const masterGpu = (master.gpus && master.gpus[0]) || null;

  let linksSvg = "";
  let workersSvg = "";

  if (!workers.length) {
    workersSvg = `
      <rect x="${wX}" y="${H / 2 - 34}" width="${wW}" height="68" rx="10" fill="${surface}" stroke="${border}" stroke-dasharray="5,4" />
      <text x="${wX + wW / 2}" y="${H / 2 - 4}" text-anchor="middle" fill="${textMuted}" font-size="12" font-weight="600">Single-Node Training Host</text>
      <text x="${wX + wW / 2}" y="${H / 2 + 14}" text-anchor="middle" fill="${textMuted}" font-size="10.5">Simulation + local calibration</text>
    `;
  } else {
    const spacing = H / workers.length;
    workers.forEach((w, i) => {
      const wy = Math.round(spacing * i + (spacing - wH) / 2);
      const sm = stateMeta(w.state || (w.online ? "connected" : "offline"));
      const g = (w.gpus && w.gpus[0]) || null;
      const sx = mX + mW, sy = mY + mH / 2, ex = wX, ey = wy + wH / 2, mx = (sx + ex) / 2;
      const dash = w.online ? "" : 'stroke-dasharray="6,5"';
      const label = w.online ? `${w.ping_ms ?? 0} ms • ${w.network_gbps || 1} Gbps` : "DISCONNECTED";

      linksSvg += `
        <path d="M ${sx} ${sy} C ${mx} ${sy}, ${mx} ${ey}, ${ex} ${ey}" fill="none" stroke="${sm.color}" stroke-width="${w.online ? 2 : 1.5}" ${dash} />
        <rect x="${mx - 68}" y="${(sy + ey) / 2 - 10}" width="136" height="20" rx="10" fill="${pillBg}" stroke="${border}" />
        <text x="${mx}" y="${(sy + ey) / 2 + 3.5}" text-anchor="middle" fill="${w.online ? textPrimary : sm.color}" font-size="10" font-family="JetBrains Mono, monospace" font-weight="600">${escHtml(label)}</text>
      `;

      const gpuLine = w.online && g
        ? `${g.name.replace(/NVIDIA (GeForce )?/i, "")} • ${g.util_pct ?? 0}% • ${(g.vram_used_mb / 1024).toFixed(1)}/${(g.vram_total_mb / 1024).toFixed(0)} GB`
        : "Worker unreachable on port " + (w.port || 8765);

      workersSvg += `
        <rect x="${wX}" y="${wy}" width="${wW}" height="${wH}" rx="10" fill="${surface}" stroke="${sm.color}" stroke-width="1.5" opacity="${w.online ? 1 : 0.78}" />
        <circle cx="${wX + 15}" cy="${wy + 19}" r="4.5" fill="${sm.color}" />
        <text x="${wX + 26}" y="${wy + 23}" fill="${textPrimary}" font-size="12.5" font-weight="700">${escHtml(w.name)}</text>
        <text x="${wX + wW - 12}" y="${wy + 23}" text-anchor="end" fill="${sm.color}" font-size="10" font-weight="700">${sm.label.toUpperCase()}</text>
        <text x="${wX + 14}" y="${wy + 41}" fill="${textMuted}" font-size="10.5" font-family="JetBrains Mono, monospace">${escHtml(w.host)}:${w.port || 8765}</text>
        <text x="${wX + 14}" y="${wy + 57}" fill="${textMuted}" font-size="10.5" font-family="JetBrains Mono, monospace">${escHtml(gpuLine.slice(0, 36))}</text>
      `;
    });
  }

  const mGpuLine = masterGpu
    ? `${masterGpu.name.replace(/NVIDIA (GeForce )?/i, "")} • ${masterGpu.util_pct ?? 0}%`
    : "Coordinator";

  container.innerHTML = `
    <svg class="topology-svg" viewBox="0 0 ${W} ${H}" style="height:${H}px;">
      ${linksSvg}
      <rect x="${mX}" y="${mY}" width="${mW}" height="${mH}" rx="11" fill="${surface}" stroke="#4f46e5" stroke-width="2" />
      <circle cx="${mX + 15}" cy="${mY + 20}" r="4.5" fill="${masterMeta.color}" />
      <text x="${mX + 27}" y="${mY + 24}" fill="${textPrimary}" font-size="13" font-weight="800">${escHtml(master.name)}</text>
      <text x="${mX + mW - 12}" y="${mY + 23}" text-anchor="end" fill="#4f46e5" font-size="10" font-weight="700">MASTER</text>
      <text x="${mX + 14}" y="${mY + 44}" fill="${textMuted}" font-size="10.5" font-family="JetBrains Mono, monospace">${escHtml(master.host)} • PPO Trainer</text>
      <text x="${mX + 14}" y="${mY + 62}" fill="${textPrimary}" font-size="10.5" font-family="JetBrains Mono, monospace">${escHtml(mGpuLine.slice(0, 34))}</text>
      ${workersSvg}
    </svg>
  `;
}

function renderFleetCards(hw) {
  const grid = document.getElementById("fleet-nodes-grid");
  if (!grid || !hw) return;

  const nodes = (hw.cluster && Array.isArray(hw.cluster.nodes) && hw.cluster.nodes.length)
    ? hw.cluster.nodes
    : [{
        name: "local-host", host: "127.0.0.1", port: 8081, is_local: true, online: true, state: "connected",
        ping_ms: 0.0, network_gbps: 12.0, gpus: hw.devices || []
      }];

  grid.innerHTML = nodes.map(node => {
    const st = node.state || (node.online ? "connected" : "offline");
    const sm = stateMeta(st);
    const gpusHtml = !node.online
      ? `<div class="gpu-box" style="border-style:dashed;">
           <div style="font-size:12px; font-weight:600; color:var(--text-muted);">Worker Disconnected</div>
           <div style="font-size:11.5px; color:var(--text-muted);">No telemetry from <code>${escHtml(node.host)}:${node.port || 8765}</code>. Training &amp; inference use online nodes only.</div>
         </div>`
      : (node.gpus || []).map(g => {
          const totMb = Number(g.vram_total_mb || 0);
          const usedMb = Number(g.vram_used_mb || 0);
          const freeMb = Number(g.vram_free_mb || Math.max(0, totMb - usedMb));
          const vramPct = totMb > 0 ? Math.round((usedMb / totMb) * 100) : 0;
          const util = Math.max(0, Math.min(100, Number(g.util_pct ?? g.utilization_pct ?? 0)));
          const temp = Number(g.temp_c ?? g.temperature_c ?? 0);
          return `
            <div class="gpu-box">
              <div style="display:flex; justify-content:space-between; align-items:center; font-size:12px; font-weight:600;">
                <span>GPU ${g.id}: ${escHtml(g.name.replace(/NVIDIA (GeForce )?/i, ""))}</span>
                <span class="pill pill-mono" style="padding:1px 7px; font-size:10.5px;">${temp > 0 ? temp + "°C" : "--°C"}</span>
              </div>
              <div class="metric-bar-row">
                <div class="metric-bar-label"><span>GPU Utilization</span><span>${util}%</span></div>
                <div class="bar-track"><div class="bar-fill bar-fill-green" style="width:${util}%;"></div></div>
              </div>
              <div class="metric-bar-row">
                <div class="metric-bar-label"><span>VRAM (${(usedMb / 1024).toFixed(1)} / ${(totMb / 1024).toFixed(1)} GB)</span><span>${(freeMb / 1024).toFixed(1)} GB free (${vramPct}%)</span></div>
                <div class="bar-track"><div class="bar-fill ${vramPct >= 90 ? "bar-fill-red" : "bar-fill-blue"}" style="width:${vramPct}%;"></div></div>
              </div>
            </div>
          `;
        }).join("");

    return `
      <article class="node-card state-${escHtml(st)}">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px;">
          <div>
            <div style="display:flex; align-items:center; gap:7px;">
              <strong style="font-size:14px;">${escHtml(node.name)}</strong>
              <span class="pill ${node.is_local ? "pill-accent" : "pill-offline"}" style="padding:1px 7px; font-size:10px;">${node.is_local ? "Master" : "Worker"}</span>
            </div>
            <div class="mono" style="font-size:11px; color:var(--text-muted);">${escHtml(node.host)}:${node.port || 8765} • RTT ${node.online ? `${node.ping_ms ?? 0} ms` : "timeout"}</div>
          </div>
          <span class="pill ${sm.pill}" style="padding:2px 8px; font-size:11px;"><span class="status-dot"></span> ${sm.label}</span>
        </div>
        ${gpusHtml}
      </article>
    `;
  }).join("");
}

/* ==========================================================================
   TRAINING STATE, STEPPER & ACTIVE POLICY
   ========================================================================== */
function renderActivePolicy(pol) {
  if (!pol || !pol.loaded) {
    setText("pol-artefact-name", "None loaded");
    const badge = document.getElementById("active-seal-badge");
    if (badge) { badge.className = "pill pill-warn"; badge.textContent = "Not Sealed"; }
    return;
  }
  setText("pol-artefact-name", pol.name || "--");
  setText("pol-algorithm", pol.algorithm || "PPO");
  setText("pol-timesteps", (pol.timesteps || 0).toLocaleString());
  setText("pol-params", (pol.parameters || 0).toLocaleString());
  setText("pol-sha256", pol.sha256_short || (pol.sha256 || "").slice(0, 12) || "--");
  setText("pol-machine", pol.machine || "auto");

  const badge = document.getElementById("active-seal-badge");
  if (badge) {
    badge.className = pol.sealed ? "pill pill-ok" : "pill pill-warn";
    badge.textContent = pol.sealed ? "SHA-256 Verified" : "Unsealed";
  }
}

function applyTrainingState(state) {
  currentStatus = state.status || "idle";
  const isRunning = currentStatus === "running";

  const btnStart = document.getElementById("btn-start");
  const btnStop = document.getElementById("btn-stop");
  if (btnStart) btnStart.disabled = isRunning;
  if (btnStop) btnStop.disabled = !isRunning;

  const statusPill = document.getElementById("pipeline-status-pill");
  const statusDot = document.getElementById("status-dot-indicator");
  setText("pipeline-status-text", currentStatus.toUpperCase());
  if (statusPill) {
    if (isRunning) statusPill.className = "pill pill-accent";
    else if (currentStatus === "completed") statusPill.className = "pill pill-ok";
    else if (currentStatus === "error") statusPill.className = "pill pill-err";
    else if (currentStatus === "stopped") statusPill.className = "pill pill-warn";
    else statusPill.className = "pill pill-offline";
  }
  if (statusDot) statusDot.classList.toggle("pulse", isRunning);

  setText("elapsed-time-pill", `Elapsed: ${Number(state.elapsed_seconds || 0).toFixed(1)}s`);

  // Show real error banner if training failed
  const errBox = document.getElementById("training-error-box");
  if (errBox) {
    if (state.error) {
      setText("training-error-text", `Training error: ${state.error}`);
      errBox.classList.add("visible");
    } else {
      errBox.classList.remove("visible");
    }
  }

  // Update 4 stages
  updateStageCard(1, state.stage1, s =>
    s.status === "completed" ? `${s.samples} samples • loss ${s.loss} (${s.wall_seconds}s)`
      : s.status === "running" ? `Epoch ${s.epochs} • loss ${s.loss}`
      : s.status === "skipped" ? "Skipped" : "Heuristic teacher warmstart"
  );
  updateStageCard(2, state.stage2, s =>
    s.status === "completed" || s.status === "running"
      ? `${(s.timesteps || 0).toLocaleString()} / ${(s.total_steps || 0).toLocaleString()} steps • ${s.mean_speedup}x`
      : s.status === "skipped" ? "Skipped" : "Cost-model PPO rollouts"
  );
  updateStageCard(3, state.stage3, s =>
    s.status === "completed" || s.status === "running"
      ? `${(s.timesteps || 0).toLocaleString()} / ${(s.total_steps || 0).toLocaleString()} steps (${s.wall_seconds}s)`
      : s.status === "skipped" ? "Skipped (0 steps)" : "Real CUDA kernel calibration"
  );
  updateStageCard(4, state.stage4, s =>
    s.status === "completed" ? `${s.artefact_name} (${(s.sha256 || "").slice(0, 10)}…)`
      : s.status === "running" ? "Verifying Gate 1 & writing SHA-256 seal…" : "SHA-256 artefact verification"
  );

  // Metrics & KPIs
  const m = state.metrics || {};
  setText("stat-timesteps", Number(m.timesteps || 0).toLocaleString());
  setText("kpi-iter-pill", `It ${m.iteration || 0}`);
  setText("stat-wall-meta", `Wall time: ${Number(state.elapsed_seconds || m.wall_seconds || 0).toFixed(1)}s`);
  setText("stat-reward", historyData.length || m.timesteps ? Number(m.mean_reward || 0).toFixed(3) : "--");
  setText("stat-speedup", historyData.length || m.timesteps ? `${Number(m.mean_speedup || 1).toFixed(2)}x` : "--");
  setText("stat-devices-meta", `Avg active GPUs: ${Number(m.active_devices || 0).toFixed(1)} / ${m.max_devices || "--"}`);
  setText("stat-loss", historyData.length || m.timesteps ? Number(m.policy_loss || 0).toFixed(4) : "--");
  setText("stat-entropy-meta", `Val loss: ${Number(m.value_loss || 0).toFixed(4)} • Entropy: ${Number(m.entropy || 0).toFixed(3)}`);

  setText("diag-ploss", Number(m.policy_loss || 0).toFixed(4));
  setText("diag-vloss", Number(m.value_loss || 0).toFixed(4));
  setText("diag-entropy", Number(m.entropy || 0).toFixed(4));
  setText("diag-srate", `${Number(m.single_rate || 0).toFixed(1)}%`);
  setText("diag-devs", `${Number(m.active_devices || 0).toFixed(2)} / ${m.max_devices || "--"}`);
  setText("diag-lr", String(m.learning_rate || 0.0003));
  setText("diag-gate1-pill", `Gate 1 Feasibility: ${Number(m.gate1_pass_rate ?? 100).toFixed(1)}%`);

  if (Array.isArray(state.history)) {
    const changed = state.history.length !== historyData.length || isRunning;
    historyData = state.history;
    setText("curves-points-pill", `${historyData.length} rollout checkpoints`);
    if (changed) renderAllCharts();
  }

  if (state.stage4 && state.stage4.status === "completed" && state.stage4.sha256) {
    setText("pol-artefact-name", state.stage4.artefact_name || "policy_studio_latest.npz");
    setText("pol-sha256", state.stage4.sha256.slice(0, 12));
  }
}

function updateStageCard(num, stageObj, metaFn) {
  if (!stageObj) return;
  const card = document.getElementById(`stage-card-${num}`);
  const badge = document.getElementById(`stage-status-${num}`);
  const bar = document.getElementById(`stage-bar-${num}`);
  const meta = document.getElementById(`stage-meta-${num}`);
  const st = stageObj.status || "pending";

  if (card) card.className = `stage-card ${st}`;
  if (badge) {
    badge.className = `pill ${st === "completed" ? "pill-ok" : (st === "running" ? "pill-accent" : "pill-offline")}`;
    badge.textContent = st.charAt(0).toUpperCase() + st.slice(1);
  }
  const pct = st === "completed" ? 100 : (st === "running" ? Math.max(8, Number(stageObj.progress || 0)) : 0);
  if (bar) bar.style.width = `${pct}%`;
  if (meta) meta.textContent = metaFn(stageObj);
}

/* ==========================================================================
   TRAINING CONTROLS
   ========================================================================== */
async function startTraining() {
  const payload = {
    machine: document.getElementById("cfg-machine")?.value || "hetero-4",
    init_mode: document.getElementById("cfg-init-mode")?.value || "warmstart",
    save_mode: document.getElementById("cfg-save-mode")?.value || "safe_versioned",
    pretrain_steps: parseInt(document.getElementById("cfg-pretrain-steps")?.value || "4000", 10),
    envs: parseInt(document.getElementById("cfg-envs")?.value || "4", 10),
    lr: parseFloat(document.getElementById("cfg-lr")?.value || "0.0003"),
    finetune_steps: parseInt(document.getElementById("cfg-finetune-steps")?.value || "0", 10),
    clone: Boolean(document.getElementById("cfg-clone")?.checked),
    clone_samples: parseInt(document.getElementById("cfg-clone-samples")?.value || "1024", 10),
    clone_epochs: parseInt(document.getElementById("cfg-clone-epochs")?.value || "8", 10)
  };

  try {
    const res = await fetch("/api/train_start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!data.success) {
      showBanner(data.message || "Could not start training.");
      return;
    }
    hideBanner();
    lastLogIdx = 0;
    rawLogs = [];
    renderFilteredLogs();
    pollProgress();
  } catch (err) {
    showBanner(`Failed to start training: ${err.message}`);
  }
}

async function stopTraining() {
  try {
    await fetch("/api/train_stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  } catch (err) {
    showBanner(`Stop request failed: ${err.message}`);
  }
}

async function resetTraining() {
  if (currentStatus === "running" && !confirm("Training is running. Stop and reset session?")) return;
  try {
    await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    lastLogIdx = 0;
    rawLogs = [];
    historyData = [];
    renderFilteredLogs();
    renderAllCharts();
    fetchInitialStatus();
  } catch (err) {
    showBanner(`Reset failed: ${err.message}`);
  }
}

/* ==========================================================================
   INTERACTIVE HIDPI CANVAS CHARTS WITH HOVER TOOLTIPS
   ========================================================================== */
function drawInteractiveChart(canvasId, tipId, seriesList, emptyText) {
  const canvas = document.getElementById(canvasId);
  const tip = document.getElementById(tipId);
  if (!canvas) return;
  const wrap = canvas.parentElement;
  const width = Math.max(260, wrap.clientWidth - 24);
  const height = Math.max(170, wrap.clientHeight - 20);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = width * dpr;
  canvas.height = height * dpr;

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const gridCol = isDark ? "#23324d" : "#e2e8f0";
  const textCol = isDark ? "#94a3b8" : "#64748b";

  ctx.clearRect(0, 0, width, height);

  if (!historyData || historyData.length < 2) {
    ctx.fillStyle = textCol;
    ctx.font = "12px 'Plus Jakarta Sans', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(emptyText || "Start a training run to record live PPO curves", width / 2, height / 2);
    canvas._chartMeta = null;
    return;
  }

  const padL = 48, padR = 16, padT = 14, padB = 26;
  const cw = width - padL - padR;
  const ch = height - padT - padB;

  const allVals = seriesList.flatMap(s => historyData.map(d => Number(d[s.key] ?? 0)));
  let minV = Math.min(...allVals);
  let maxV = Math.max(...allVals);
  if (minV === maxV) { minV -= 0.5; maxV += 0.5; }
  const margin = (maxV - minV) * 0.1;
  minV -= margin;
  maxV += margin;

  const getX = (i) => padL + (i / Math.max(1, historyData.length - 1)) * cw;
  const getY = (v) => padT + ch - ((v - minV) / (maxV - minV)) * ch;

  // Grid & Y labels
  ctx.strokeStyle = gridCol;
  ctx.lineWidth = 1;
  ctx.fillStyle = textCol;
  ctx.font = "10px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  for (let g = 0; g <= 4; g++) {
    const frac = g / 4;
    const y = padT + ch * (1 - frac);
    const val = minV + (maxV - minV) * frac;
    ctx.beginPath();
    ctx.setLineDash([3, 3]);
    ctx.moveTo(padL, y);
    ctx.lineTo(width - padR, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillText(val.toFixed(Math.abs(maxV) >= 10 ? 1 : 2), padL - 6, y + 3);
  }

  // X axis labels
  ctx.textAlign = "center";
  const xTicks = [0, Math.floor((historyData.length - 1) / 2), historyData.length - 1];
  xTicks.forEach(idx => {
    const step = historyData[idx]?.step ?? idx;
    const lbl = step >= 1000 ? `${(step / 1000).toFixed(1)}k` : String(step);
    ctx.fillText(lbl, getX(idx), height - 8);
  });

  // Series lines
  seriesList.forEach(s => {
    ctx.beginPath();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = "round";
    historyData.forEach((pt, i) => {
      const x = getX(i);
      const y = getY(Number(pt[s.key] ?? 0));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });

  canvas._chartMeta = { padL, padR, padT, ch, cw, seriesList, tip };
  if (!canvas._hoverBound) {
    canvas._hoverBound = true;
    canvas.addEventListener("mousemove", (e) => {
      const meta = canvas._chartMeta;
      if (!meta || !historyData.length || !meta.tip) return;
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const frac = Math.max(0, Math.min(1, (mx - meta.padL) / Math.max(1, meta.cw)));
      const idx = Math.round(frac * (historyData.length - 1));
      const pt = historyData[idx];
      if (!pt) return;
      const lines = [`Step ${Number(pt.step || 0).toLocaleString()}`];
      meta.seriesList.forEach(s => {
        lines.push(`${s.label}: ${Number(pt[s.key] ?? 0).toFixed(s.digits ?? 3)}${s.unit || ""}`);
      });
      meta.tip.innerHTML = lines.map(escHtml).join("<br>");
      meta.tip.style.display = "block";
      meta.tip.style.left = `${Math.min(rect.width - 145, Math.max(8, mx + 12))}px`;
      meta.tip.style.top = "12px";
    });
    canvas.addEventListener("mouseleave", () => {
      const meta = canvas._chartMeta;
      if (meta?.tip) meta.tip.style.display = "none";
    });
  }
}

function renderAllCharts() {
  const last = historyData[historyData.length - 1];
  setText("badge-chart-reward", last ? `${Number(last.reward).toFixed(3)}` : "--");
  setText("badge-chart-speedup", last ? `${Number(last.speedup).toFixed(2)}x` : "--");

  drawInteractiveChart("chart-reward", "tip-reward", [
    { key: "reward", label: "Reward", color: "#059669", digits: 3 }
  ]);
  drawInteractiveChart("chart-speedup", "tip-speedup", [
    { key: "speedup", label: "Speedup", color: "#2563eb", digits: 2, unit: "x" }
  ]);
  drawInteractiveChart("chart-loss", "tip-loss", [
    { key: "policy_loss", label: "Policy Loss", color: "#4f46e5", digits: 4 },
    { key: "value_loss", label: "Value Loss", color: "#d97706", digits: 4 }
  ]);
  drawInteractiveChart("chart-entropy", "tip-entropy", [
    { key: "entropy", label: "Entropy", color: "#059669", digits: 4 },
    { key: "single_rate", label: "Fallback", color: "#dc2626", digits: 1, unit: "%" }
  ]);
}

/* ==========================================================================
   EXPERIMENTS & SIDE-BY-SIDE COMPARISON (REAL /api/experiments)
   ========================================================================== */
async function loadExperiments() {
  const wrap = document.getElementById("experiments-table-wrap");
  if (!wrap) return;
  try {
    const res = await fetch("/api/experiments", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    allExperiments = data.experiments || [];
    setText("nav-badge-exp", String(allExperiments.length));
    if (data.active_policy) renderActivePolicy(data.active_policy);

    if (!allExperiments.length) {
      wrap.innerHTML = `<div class="empty-state"><div class="empty-state-title">No saved checkpoints found on disk</div><div class="empty-state-desc">Run a training pipeline in Curriculum &amp; Setup to generate sealed policy artefacts.</div></div>`;
      return;
    }

    wrap.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th style="width:36px;">Cmp</th>
            <th>Run / Artefact</th>
            <th>Profile</th>
            <th>Timesteps</th>
            <th>Final Reward</th>
            <th>Speedup</th>
            <th>Wall Time</th>
            <th>SHA-256 Seal</th>
            <th>Model Control</th>
          </tr>
        </thead>
        <tbody>
          ${allExperiments.map(exp => {
            const checked = selectedExperimentIds.has(exp.id) ? "checked" : "";
            const sealPill = exp.seal_verified === true
              ? `<span class="pill pill-ok" style="padding:1px 7px; font-size:10.5px;">Verified</span>`
              : (exp.seal_verified === false
                  ? `<span class="pill pill-err" style="padding:1px 7px; font-size:10.5px;">Mismatch</span>`
                  : `<span class="pill pill-offline" style="padding:1px 7px; font-size:10.5px;">No Seal</span>`);
            const actionBtn = exp.is_active
              ? `<span class="pill pill-ok" style="padding:2px 8px; font-size:10.5px;">Active Champion</span>`
              : `<button class="btn btn-sm" onclick="activateExperiment('${escHtml(exp.id)}', '${escHtml(exp.rel_path)}')" title="Backup current model and activate this checkpoint">Activate</button>`;
            return `
              <tr>
                <td><input type="checkbox" ${checked} onchange="toggleExperimentCompare('${escHtml(exp.id)}', this.checked)" aria-label="Compare ${escHtml(exp.run_name)}"></td>
                <td>
                  <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
                    <strong style="color:var(--text-primary);">${escHtml(exp.run_name)}</strong>
                    ${exp.is_active ? `<span class="pill pill-accent" style="padding:1px 6px; font-size:10px;">Active</span>` : ""}
                  </div>
                  <div class="mono" style="font-size:11px; color:var(--text-muted);">${escHtml(exp.filename)} • ${exp.size_kb} KB • ${escHtml(exp.sha256_short)}</div>
                </td>
                <td class="mono" style="font-size:11.5px;">${escHtml(exp.machine)}</td>
                <td class="mono" style="font-weight:600;">${(exp.timesteps || 0).toLocaleString()}</td>
                <td class="mono">${exp.final_reward !== null && exp.final_reward !== undefined ? Number(exp.final_reward).toFixed(3) : "--"}</td>
                <td class="mono" style="color:var(--green); font-weight:700;">${exp.final_speedup !== null && exp.final_speedup !== undefined ? `${Number(exp.final_speedup).toFixed(2)}x` : "--"}</td>
                <td class="mono">${exp.wall_seconds ? `${exp.wall_seconds}s` : "--"}</td>
                <td>${sealPill}</td>
                <td>${actionBtn}</td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    `;
    renderExperimentComparison();
  } catch (err) {
    wrap.innerHTML = `<div class="empty-state"><div class="empty-state-title">Failed to load experiments</div><div class="empty-state-desc">${escHtml(err.message)}</div></div>`;
  }
}

function toggleExperimentCompare(expId, isChecked) {
  if (isChecked) {
    if (selectedExperimentIds.size >= 4) {
      showBanner("Select up to 4 experiments at once for side-by-side comparison.");
      loadExperiments();
      return;
    }
    selectedExperimentIds.add(expId);
  } else {
    selectedExperimentIds.delete(expId);
  }
  setText("exp-selected-pill", `${selectedExperimentIds.size} selected for comparison`);
  renderExperimentComparison();
}

function clearExperimentSelection() {
  selectedExperimentIds.clear();
  setText("exp-selected-pill", "0 selected for comparison");
  loadExperiments();
}

async function activateExperiment(expId, relPath) {
  try {
    const res = await fetch("/api/activate_policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: expId, path: relPath })
    });
    const data = await res.json();
    if (!data.success) {
      showBanner(`Activation failed: ${data.error || "Unknown error"}`);
      return;
    }
    hideBanner();
    await fetchInitialStatus();
    await loadExperiments();
  } catch (err) {
    showBanner(`Activation error: ${err.message}`);
  }
}

function renderExperimentComparison() {
  const card = document.getElementById("exp-compare-card");
  const tbl = document.getElementById("exp-compare-table");
  const chartWrap = document.getElementById("exp-compare-chart-wrap");
  const svgWrap = document.getElementById("exp-compare-svg");
  if (!card || !tbl) return;

  const chosen = allExperiments.filter(e => selectedExperimentIds.has(e.id));
  if (!chosen.length) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";

  const rows = [
    ["Algorithm", e => e.algorithm],
    ["Target Profile", e => e.machine],
    ["Timesteps", e => (e.timesteps || 0).toLocaleString()],
    ["Parameters", e => (e.parameters || 0).toLocaleString()],
    ["Learning Rate", e => e.lr ? String(e.lr) : "--"],
    ["Final Reward", e => e.final_reward !== null && e.final_reward !== undefined ? Number(e.final_reward).toFixed(3) : "--"],
    ["Final Speedup", e => e.final_speedup !== null && e.final_speedup !== undefined ? `${Number(e.final_speedup).toFixed(2)}x` : "--"],
    ["Wall Time", e => e.wall_seconds ? `${e.wall_seconds}s` : "--"],
    ["SHA-256 Seal", e => e.seal_verified === true ? "Verified" : (e.seal_verified === false ? "Mismatch" : "None")]
  ];

  tbl.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Metric</th>
          ${chosen.map((e, i) => `<th><span class="status-dot" style="display:inline-block; color:${COMPARE_PALETTE[i % COMPARE_PALETTE.length]}; margin-right:6px;"></span>${escHtml(e.run_name)} (${escHtml(e.stage)})</th>`).join("")}
        </tr>
      </thead>
      <tbody>
        ${rows.map(([lbl, fn]) => `
          <tr>
            <td style="font-weight:600; color:var(--text-primary);">${escHtml(lbl)}</td>
            ${chosen.map(e => `<td class="mono">${escHtml(fn(e))}</td>`).join("")}
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;

  const withHistory = chosen.filter(e => Array.isArray(e.history) && e.history.length >= 2);
  if (!withHistory.length || !chartWrap || !svgWrap) {
    if (chartWrap) chartWrap.style.display = "none";
    return;
  }
  chartWrap.style.display = "block";

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const gridCol = isDark ? "#263348" : "#e2e8f0";
  const labelCol = isDark ? "#94a3b8" : "#64748b";
  const W = 720, H = 190, padL = 50, padR = 20, padT = 14, padB = 26;
  const cw = W - padL - padR, ch = H - padT - padB;
  const allRew = withHistory.flatMap(e => e.history.map(h => Number(h.reward || 0)));
  let minR = Math.min(...allRew), maxR = Math.max(...allRew);
  if (minR === maxR) { minR -= 0.5; maxR += 0.5; }

  const paths = withHistory.map((e, idx) => {
    const color = COMPARE_PALETTE[chosen.indexOf(e) % COMPARE_PALETTE.length];
    const pts = e.history;
    const d = pts.map((p, i) => {
      const x = padL + (i / Math.max(1, pts.length - 1)) * cw;
      const y = padT + ch - ((Number(p.reward || 0) - minR) / (maxR - minR)) * ch;
      return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
    }).join(" ");
    return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.4" />`;
  }).join("");

  const grid = [0, 0.5, 1].map(f => {
    const y = padT + ch * (1 - f);
    const val = (minR + (maxR - minR) * f).toFixed(2);
    return `
      <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${gridCol}" stroke-dasharray="3,3" />
      <text x="${padL - 8}" y="${y + 3}" fill="${labelCol}" font-size="10" text-anchor="end" font-family="JetBrains Mono, monospace">${val}</text>
    `;
  }).join("");

  svgWrap.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%; height:190px; display:block;">
      ${grid}
      ${paths}
    </svg>
  `;
}

/* ==========================================================================
   POLICY PLAYGROUND (INFERENCE EVALUATION)
   ========================================================================== */
async function testPolicyInference(verifyHardware = false) {
  const task = document.getElementById("eval-task")?.value || "matmul";
  const size = parseInt(document.getElementById("eval-size")?.value || "2048", 10);
  const btn = document.getElementById("btn-eval");
  const btnVer = document.getElementById("btn-eval-verify");
  if (btn) btn.disabled = true;
  if (btnVer) btnVer.disabled = true;
  if (verifyHardware && btnVer) btnVer.textContent = "Verifying on GPUs…";
  else if (btn) btn.textContent = "Evaluating…";

  try {
    const res = await fetch("/api/test_policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task, size, verify_hardware: Boolean(verifyHardware) })
    });
    const data = await res.json();
    if (!data.success || !data.result) {
      showBanner(`Policy inference failed: ${data.error || "Unknown error"}`);
      return;
    }

    const r = data.result;
    const emptyEl = document.getElementById("eval-empty");
    const box = document.getElementById("eval-result-box");
    if (emptyEl) emptyEl.style.display = "none";
    if (box) box.style.display = "flex";

    setText("eval-speedup", `${r.predicted_speedup}x`);
    const labels = r.node_labels || {};
    const devText = (r.selected_gpus || []).map(g => labels[g] || `GPU ${g}`).join(", ") || "GPU 0";
    setText("eval-devices", devText);
    setText("eval-chunk", String(r.chunk_size || 1));
    setText("eval-comm", String(r.comm_path || "auto"));

    const gateBadge = document.getElementById("eval-gate1-badge");
    if (gateBadge) {
      gateBadge.className = r.gate1_approved ? "pill pill-ok" : "pill pill-warn";
      gateBadge.textContent = r.gate1_approved ? "Gate 1: Approved (Feasible)" : `Gate 1: Fallback (${r.gate1_reason || "Masked"})`;
    }

    const hw = r.hardware_verification || {};
    const hwBox = document.getElementById("eval-hw-verify-box");
    const hwBadge = document.getElementById("eval-verify-badge");
    if (hw.ran) {
      if (hwBox) hwBox.style.display = "flex";
      if (hwBadge) {
        hwBadge.style.display = "inline-flex";
        hwBadge.className = hw.parity_passed ? "pill pill-ok" : "pill pill-err";
        hwBadge.textContent = hw.parity_passed ? "Hardware Parity Verified ✓" : "Hardware Check Error";
      }
      if (hw.error) {
        setText("eval-hw-mode", `Error: ${hw.error}`);
        setText("eval-hw-rl", "--");
        setText("eval-hw-single", "--");
        setText("eval-hw-equal", "--");
        setText("eval-hw-parity", "Error");
      } else {
        setText("eval-hw-mode", `${hw.hardware_mode || "CUDA"} · ${hw.size_label || size}`);
        setText("eval-hw-rl", `${hw.rl_ms} ms (${hw.speedup_vs_equal}x vs Equal)`);
        setText("eval-hw-single", `${hw.single_ms} ms`);
        setText("eval-hw-equal", `${hw.equal_ms} ms`);
        setText("eval-hw-parity", hw.parity_passed ? `PASS (diff ≤ ${hw.max_abs_diff})` : `FAIL (${hw.max_abs_diff})`);
      }
    } else {
      if (hwBox) hwBox.style.display = "none";
      if (hwBadge) hwBadge.style.display = "none";
    }

    const bar = document.getElementById("eval-dist-bar");
    if (bar && Array.isArray(r.work_distribution)) {
      const gpus = r.selected_gpus || [];
      bar.innerHTML = r.work_distribution.map((share, idx) => {
        const pct = (Number(share) * 100).toFixed(1);
        const gid = gpus[idx] ?? idx;
        const lbl = labels[gid] || `GPU ${gid}`;
        return `<div class="share-seg" style="width:${Math.max(8, pct)}%; background:${GPU_PALETTE[idx % GPU_PALETTE.length]};" title="${escHtml(lbl)}: ${pct}%">${escHtml(lbl.replace("GPU ", "G"))} ${pct}%</div>`;
      }).join("");
    }

    const noteEl = document.getElementById("eval-context-note");
    if (noteEl) {
      const polLabel = r.policy_name ? `${r.policy_name} (${r.policy_sha256 || "--"}, ${(r.policy_timesteps || 0).toLocaleString()} steps)` : "active policy";
      const eqPred = r.pred_equal_ms ? ` vs Equal ${r.pred_equal_ms} ms` : "";
      const timePart = (r.single_ms || r.predicted_total_ms)
        ? ` • CostModel: Single ${r.single_ms} ms vs RL ${r.predicted_total_ms} ms${eqPred}`
        : "";
      const commPart = r.comm_path_reason ? `\nComm Path: ${r.comm_path_reason}` : "";
      noteEl.textContent = `Evaluated Policy: ${polLabel}${timePart}${commPart}`;
      noteEl.style.whiteSpace = "pre-line";
    }

    const histSpeedup = hw.ran && !hw.error ? `${hw.speedup_vs_equal}x vs Eq (real)` : `${r.predicted_speedup}x (pred)`;
    inferenceHistory.unshift({
      time: new Date().toLocaleTimeString(),
      task: r.task,
      size: r.size,
      devices: devText,
      split: (r.work_distribution || []).map(s => `${Math.round(s * 100)}%`).join(" / "),
      speedup: histSpeedup,
      gate1: hw.ran ? (r.gate1_approved && hw.parity_passed) : r.gate1_approved
    });
    renderInferenceHistory();
  } catch (err) {
    showBanner(`Inference error: ${err.message}`);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Evaluate Policy"; }
    if (btnVer) { btnVer.disabled = false; btnVer.textContent = "Evaluate & Verify on Real GPUs"; }
  }
}

function renderInferenceHistory() {
  const card = document.getElementById("eval-history-card");
  const tbody = document.getElementById("eval-history-tbody");
  if (!card || !tbody || !inferenceHistory.length) return;
  card.style.display = "block";
  tbody.innerHTML = inferenceHistory.slice(0, 10).map(item => `
    <tr>
      <td class="mono" style="font-size:11.5px; color:var(--text-muted);">${escHtml(item.time)}</td>
      <td style="font-weight:600; color:var(--text-primary);">${escHtml(item.task)}</td>
      <td class="mono">${escHtml(item.size)}</td>
      <td class="mono" style="font-size:11.5px;">${escHtml(item.devices)}</td>
      <td class="mono">${escHtml(item.split)}</td>
      <td class="mono" style="color:var(--green); font-weight:700;">${escHtml(item.speedup)}</td>
      <td><span class="pill ${item.gate1 ? "pill-ok" : "pill-warn"}" style="padding:1px 7px; font-size:10.5px;">${item.gate1 ? "Pass" : "Fallback"}</span></td>
    </tr>
  `).join("");
}

/* ==========================================================================
   FILTERABLE TRAINING LOGS CONSOLE
   ========================================================================== */
function classifyLog(line) {
  const s = String(line || "");
  if (s.includes("[ERROR]") || s.toLowerCase().includes("traceback")) return "err";
  if (s.includes("[!]") || s.toLowerCase().includes("warning")) return "warn";
  if (s.includes("[✓") || s.includes("[✨")) return "success";
  if (s.includes("[Stage")) return "stage";
  if (s.includes("[PPO")) return "ppo";
  return "default";
}

function setLogFilter(filter) {
  activeLogFilter = filter;
  document.querySelectorAll("#log-filter-pills .filter-pill").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.filter === filter);
  });
  renderFilteredLogs();
}

function renderFilteredLogs() {
  const term = document.getElementById("console-terminal");
  if (!term) return;
  const q = (document.getElementById("log-search-input")?.value || "").toLowerCase().trim();

  const filtered = rawLogs.filter(line => {
    const cls = classifyLog(line);
    if (activeLogFilter === "stage" && cls !== "stage" && cls !== "success") return false;
    if (activeLogFilter === "ppo" && cls !== "ppo") return false;
    if (activeLogFilter === "warn" && cls !== "warn" && cls !== "err") return false;
    if (q && !String(line).toLowerCase().includes(q)) return false;
    return true;
  });

  if (!filtered.length) {
    term.innerHTML = `<div class="log-line log-muted">${rawLogs.length ? "No logs match the active filter." : "[GPUHive RL Studio] Ready. Start training to stream PPO step logs."}</div>`;
    return;
  }

  term.innerHTML = filtered.map(line => {
    const cls = classifyLog(line);
    return `<div class="log-line ${cls !== "default" ? `log-${cls}` : ""}">${escHtml(line)}</div>`;
  }).join("");

  if (document.getElementById("chk-autoscroll")?.checked) {
    scrollConsoleToBottom();
  }
}

function scrollConsoleToBottom() {
  const term = document.getElementById("console-terminal");
  if (term) term.scrollTop = term.scrollHeight;
}

function clearLogs() {
  rawLogs = [];
  renderFilteredLogs();
}

function copyLogs() {
  if (navigator.clipboard) navigator.clipboard.writeText(rawLogs.join("\n"));
}

/* ==========================================================================
   BOOTSTRAP
   ========================================================================== */
window.addEventListener("resize", () => {
  if (document.getElementById("view-curves")?.classList.contains("active")) renderAllCharts();
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeMobileSidebar();
});

window.addEventListener("DOMContentLoaded", () => {
  initTheme();
  const infLink = document.getElementById("link-inference-studio");
  const infBadge = document.getElementById("badge-inference-studio");
  if (infLink) {
    if (window.location.pathname.startsWith("/training")) {
      infLink.href = "/";
      if (infBadge) infBadge.textContent = "/";
    } else if (window.location.hostname) {
      infLink.href = `http://${window.location.hostname}:8080`;
      if (infBadge) infBadge.textContent = ":8080";
    }
  }

  const savedTab = localStorage.getItem("gpuhive-training-active-tab") || "config";
  switchTrainingTab(savedTab);

  fetchInitialStatus();
  loadExperiments();

  pollIntervalId = setInterval(pollProgress, 1200);
  setInterval(fetchInitialStatus, 5000);
});
