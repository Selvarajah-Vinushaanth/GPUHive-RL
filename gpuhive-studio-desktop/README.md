# ⚡ GPUHive Studio Desktop

A standalone, cross-platform Desktop Application and Master Control Hub for the **GPUHive-RL** distributed GPU scheduling system.

Designed for end users with a **modern professional light theme**, seamless dark mode toggle, and an **interactive 5-step Installation & Setup Wizard** that builds native C++20/CUDA engines and verifies hardware with zero manual terminal configuration.

Supports **Linux** (Ubuntu, Debian, Fedora, Arch), **Windows** (10, 11), and **macOS** (Apple Silicon & Intel) with zero external GUI framework bloat.

---

## 🚀 One-Click Launch

### On Linux
Open a terminal in this directory and run:
```bash
./launch.sh
```
*Or directly via Python:*
```bash
python3 run_studio.py
```

### On macOS
Open Terminal in this directory and run:
```bash
chmod +x launch.sh && ./launch.sh
```
*Or directly via Python:*
```bash
python3 run_studio.py
```

### On Windows
Simply **double-click** `launch.bat` in File Explorer, or in PowerShell:
```powershell
.\launch.ps1
```
*Or via Command Prompt:*
```cmd
launch.bat
```

---

## ✨ Features

### 1. 🧙 Interactive 5-Step Installation & Setup Wizard
- **Step 1: Workspace & Path Setup**
  - Interactive **[📁 Browse Folder...]** buttons that open your **native OS file/folder picker** (`zenity`/`kdialog` on Linux, native Windows Explorer on Windows, `osascript` on macOS).
  - Validates `gpuhive-rl` (Decision Plane), `gpuhive-runtime` (Execution Plane), and configuration files.
- **Step 2: Automated Build & Installation Engine**
  - Click **[⚡ Run Automated Build & Setup]** to compile native C++20/CUDA execution libraries (`libgpuhive_exec.so` / `gpuhive_exec.dll`).
  - Real-time progress bar (0% to 100%) and interactive streaming terminal console with log copy capability.
- **Step 3: Hardware & Accelerator Diagnostics**
  - Probes host CPU, RAM, and local NVIDIA GPUs via `nvidia-smi` / NVML.
  - Displays GPU VRAM, utilization, temperatures, and driver versions.
- **Step 4: Multi-Node Fleet Network Latency Prober**
  - Real-time **[⚡ Re-probe Cluster Latency]** button: pings coordinator (`gpuhive1`) and worker daemons (`gpuhive2`, `gpuhive3`) and measures round-trip time (RTT in ms).
- **Step 5: Operational Launch & Workspace Selection**
  - Choose between RL Training Studio, Inference Studio, or Policy Sandbox, with an option to remember preferences for subsequent launches.

---

### 2. 🎨 Professional Light Theme with Dark Mode Toggle
- Curated enterprise light theme with crisp typography, subtle elevation shadows, and clean borders.
- Top-bar **[🌓 Theme Toggle]** button allows instant switching between Light and Dark mode with saved user preferences.

---

### 3. 🎛️ Master Studio Workspace Tabs
- **🏋️ RL Training Studio**: Embedded full visual studio for PPO pretraining, teacher heuristic warmstart, live hardware calibration, and policy sealing.
- **⚡ Inference Runtime Studio**: Live transparent multi-GPU workload execution, tensor slicing, and zero-copy memory dispatch.
- **🧪 Interactive Policy & Workload Sandbox**: Test custom matrix multiplication (GEMM), Conv2D, or Attention workloads against your trained policies to visualize predicted multi-GPU Speedup and Dirichlet GPU allocation shares.
- **🌐 Cluster Fleet Map**: Node topology cards, heartbeat monitors, and real-time status.

---

### 4. 💾 Native Policy Export & Management
- Click **[💾 Export Policy]** in the top navigation bar to open your native OS Save File dialog and export sealed `.npz` policies directly to your chosen desktop folder.

---

## 🛠️ Architecture & Compatibility

| Operating System | Native Window Engine | Native File/Folder Dialogs | Build & Compile Engine |
| :--- | :--- | :--- | :--- |
| **Linux** | Chrome/Chromium App Mode or `pywebview` | `zenity` (GTK) / `kdialog` / `tkinter` | `bash scripts/build_runtime.sh` (`g++` / `nvcc`) |
| **Windows** | Microsoft Edge App Mode or `pywebview` | PowerShell `System.Windows.Forms` / `tkinter` | MSVC `cl.exe` / `nvcc` / Visual Studio |
| **macOS** | Chrome App Mode / Safari / `pywebview` | `osascript` (AppleScript) / `tkinter` | Clang C++20 (`clang++`) |
