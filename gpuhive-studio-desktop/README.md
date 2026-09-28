# ⚡ GPUHive Studio Desktop

A standalone, cross-platform Desktop Application and Master Control Hub for the **GPUHive-RL** distributed GPU scheduling system.

Supports **Linux** (Ubuntu, Debian, Fedora, Arch) and **Windows** (10, 11) with zero external GUI framework bloat.

---

## 🚀 One-Click Launch

### On Linux / macOS
Open a terminal in this directory and run:
```bash
./launch.sh
```
*Or directly via Python:*
```bash
python3 run_studio.py
```

### On Windows
Simply **double-click** `launch.bat` in File Explorer, or in PowerShell / Command Prompt:
```cmd
launch.bat
```
*Or directly via Python:*
```cmd
python run_studio.py
```

---

## ✨ Features

### 1. 🧙 Interactive 4-Step Setup & Configuration Wizard
- **Step 1: Workspace & Path Setup**
  - Interactive **[📁 Browse Folder...]** buttons that open your **native OS file/folder picker** (`zenity` on Linux, native Windows Explorer on Windows).
  - Validates `gpuhive-rl` (Decision Plane), `gpuhive-runtime` (Execution Plane), and native CUDA C++ libraries.
- **Step 2: Hardware & Accelerator Diagnostics**
  - Probes host CPU, RAM, and local NVIDIA GPUs via `nvidia-smi` / NVML.
  - Displays GPU VRAM, utilization, temperatures, and driver versions.
- **Step 3: Multi-Node Fleet Network Latency Prober**
  - Real-time **[⚡ Re-probe Cluster Latency]** button: pings coordinator (`gpuhive1`) and worker daemons (`gpuhive2`, `gpuhive3`) and measures round-trip time (RTT in ms).
- **Step 4: Operational Workspace Selection**
  - Choose between RL Training Studio, Inference Studio, or Policy Sandbox, with an option to remember preferences for subsequent launches.

---

### 2. 🎛️ Master Studio Workspace Tabs
- **🏋️ RL Training Studio**: Embedded full visual studio for PPO pretraining, teacher heuristic warmstart, live hardware calibration, and policy sealing.
- **⚡ Inference Runtime Studio**: Live transparent multi-GPU workload execution, tensor slicing, and zero-copy memory dispatch.
- **🧪 Interactive Policy & Workload Sandbox**: Test custom matrix multiplication (GEMM), Conv2D, or Attention workloads against your trained policies to visualize predicted multi-GPU Speedup and Dirichlet GPU allocation shares.
- **🌐 Cluster Fleet Map**: Node topology cards, heartbeat monitors, and real-time status.

---

### 3. 💾 Native Policy Export & Management
- Click **[💾 Export Policy]** in the top navigation bar to open your native OS Save File dialog and export sealed `.npz` policies directly to your chosen desktop folder.

---

## 🛠️ Architecture & Compatibility

| Operating System | Native Window Engine | Native File/Folder Dialogs |
| :--- | :--- | :--- |
| **Linux** | Chrome/Chromium App Mode or `pywebview` | `zenity` (GTK) / `kdialog` / `tkinter` |
| **Windows** | Microsoft Edge App Mode or `pywebview` | PowerShell `System.Windows.Forms` / `tkinter` |
| **macOS** | Chrome App Mode or Safari / `pywebview` | `osascript` (AppleScript) / `tkinter` |
