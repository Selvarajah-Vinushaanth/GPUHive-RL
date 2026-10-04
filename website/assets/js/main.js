/**
 * GPUHive Studio - Download Website Client Controller
 * OS Detection, Code Tab Switching, Interactive Downloads, Checksum Copying
 */

document.addEventListener("DOMContentLoaded", () => {
  detectUserOS();
  adaptDownloadLinks();
  initCodeTabs();
  initCopyButtons();
});

// ============================================================================
// 1. Operating System Auto-Detection & Download Routing
// ============================================================================

const RELEASE_VERSION = "v1.3.0";
const REPO_URL = "https://github.com/Selvarajah-Vinushaanth/GPUHive-RL";
const GITHUB_DOWNLOAD_BASE = `${REPO_URL}/releases/download/${RELEASE_VERSION}`;

// Detect if running locally (localhost / 127.0.0.1 / file://)
const isLocal = window.location.hostname === "localhost" || 
                window.location.hostname === "127.0.0.1" || 
                window.location.protocol === "file:";

const DOWNLOAD_BASE = isLocal ? "./downloads" : GITHUB_DOWNLOAD_BASE;

const DOWNLOAD_FILES = {
  windows: {
    filename: "GPUHiveStudio-Setup-v1.3-x64.exe",
    url: `${DOWNLOAD_BASE}/GPUHiveStudio-Setup-v1.3-x64.exe`,
    size: "34.2 MB",
    label: "Download for Windows (64-bit)",
    sub: "Windows 10 / 11 installer (.exe)",
  },
  linux: {
    filename: "GPUHiveStudio-Setup-Linux-x86_64.run",
    url: `${DOWNLOAD_BASE}/GPUHiveStudio-Setup-Linux-x86_64.run`,
    size: "30.0 MB",
    label: "Download for Linux (x86_64)",
    sub: "Self-extracting runner (.run) • Ubuntu / Debian / RHEL",
  },
  mac: {
    filename: "GPUHiveStudio-macOS-Universal.dmg",
    url: `${DOWNLOAD_BASE}/GPUHiveStudio-macOS-Universal.dmg`,
    size: "36.5 MB",
    label: "Download for macOS",
    sub: "Apple Silicon & Intel DMG (.dmg)",
  }
};

function adaptDownloadLinks() {
  if (!isLocal) return;

  // In local test mode, route all GitHub release download links to local ./downloads/
  document.querySelectorAll('a[href*="/releases/download/"]').forEach(a => {
    const filename = a.getAttribute("download") || a.href.split("/").pop();
    a.href = `./downloads/${filename}`;
  });
}


function detectUserOS() {
  const userAgent = window.navigator.userAgent.toLowerCase();
  let os = "linux"; // Default

  if (userAgent.includes("win")) {
    os = "windows";
  } else if (userAgent.includes("mac")) {
    os = "mac";
  } else if (userAgent.includes("linux")) {
    os = "linux";
  }

  // Update Hero Primary CTA
  const heroBtn = document.getElementById("hero-primary-download-btn");
  const heroSub = document.getElementById("hero-detected-os-label");
  const config = DOWNLOAD_FILES[os] || DOWNLOAD_FILES.linux;

  if (heroBtn) {
    heroBtn.href = config.url;
    heroBtn.setAttribute("download", config.filename);
    heroBtn.innerHTML = `
      <svg class="btn-icon-svg" viewBox="0 0 24 24">
        <path d="M19 9h-4V3H9v6H5l7 7 7-7zM5 18v2h14v-2H5z"/>
      </svg>
      <span>${config.label}</span>
    `;
  }

  if (heroSub) {
    heroSub.textContent = `Auto-detected: ${config.sub} • Version 1.3`;
  }

  // Highlight featured card in downloads section
  const cardWin = document.getElementById("card-download-windows");
  const cardLinux = document.getElementById("card-download-linux");
  const cardMac = document.getElementById("card-download-mac");

  [cardWin, cardLinux, cardMac].forEach(c => c?.classList.remove("card-featured"));

  if (os === "windows" && cardWin) cardWin.classList.add("card-featured");
  else if (os === "linux" && cardLinux) cardLinux.classList.add("card-featured");
  else if (os === "mac" && cardMac) cardMac.classList.add("card-featured");
}

// ============================================================================
// 2. Interactive Code Tabs
// ============================================================================

function initCodeTabs() {
  const tabs = document.querySelectorAll(".code-tab-btn");
  tabs.forEach(tab => {
    tab.addEventListener("click", () => {
      const targetId = tab.getAttribute("data-tab");

      // Update button states
      document.querySelectorAll(".code-tab-btn").forEach(b => b.classList.remove("active"));
      tab.classList.add("active");

      // Update pane states
      document.querySelectorAll(".code-tab-pane").forEach(p => p.classList.remove("active"));
      const targetPane = document.getElementById(`tab-pane-${targetId}`);
      if (targetPane) targetPane.classList.add("active");
    });
  });
}

// ============================================================================
// 3. Copy-to-Clipboard Helpers
// ============================================================================

function initCopyButtons() {
  document.querySelectorAll(".terminal-copy-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const parent = btn.closest(".terminal-pre");
      const code = parent ? parent.querySelector("code") : null;
      if (!code) return;

      const text = code.innerText.trim();
      navigator.clipboard.writeText(text).then(() => {
        const originalText = btn.textContent;
        btn.textContent = "Copied!";
        btn.style.backgroundColor = "#15803d";
        setTimeout(() => {
          btn.textContent = originalText;
          btn.style.backgroundColor = "";
        }, 1800);
      });
    });
  });
}

// Global copy helper for inline checksums
window.copyText = function(text, element) {
  navigator.clipboard.writeText(text).then(() => {
    if (element) {
      const orig = element.innerText;
      element.innerText = "Copied!";
      setTimeout(() => { element.innerText = orig; }, 1500);
    }
  });
};
