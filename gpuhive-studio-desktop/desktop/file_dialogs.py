"""Cross-platform native OS file and directory dialogs.

Supports:
- Linux: zenity, kdialog, or tkinter
- Windows: PowerShell (System.Windows.Forms) or tkinter
- macOS: osascript (AppleScript) or tkinter
- Graceful fallbacks for headless / terminal usage.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, List, Tuple


def select_directory(title: str = "Select Directory", initial_dir: Optional[str] = None) -> Optional[str]:
    """Open a native OS directory picker dialog and return the absolute path."""
    init_path = str(Path(initial_dir).resolve()) if initial_dir and Path(initial_dir).exists() else str(Path.cwd())

    # 1. Windows: Native Windows Folder Browser via PowerShell
    if sys.platform == "win32":
        try:
            ps_script = f"""
            [System.Reflection.Assembly]::LoadWithPartialName("System.Windows.Forms") | Out-Null
            $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
            $dlg.Description = "{title}"
            $dlg.SelectedPath = "{init_path.replace('/', '\\')}"
            $dlg.ShowNewFolderButton = $true
            if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{
                Write-Output $dlg.SelectedPath
            }}
            """
            res = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            out = res.stdout.strip()
            if out and Path(out).is_dir():
                return str(Path(out).resolve())
        except Exception:
            pass

    # 2. Linux: zenity (GNOME / Ubuntu / standard desktop)
    if sys.platform.startswith("linux"):
        if shutil.which("zenity"):
            try:
                cmd = ["zenity", "--file-selection", "--directory", f"--title={title}", f"--filename={init_path}/"]
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                out = res.stdout.strip()
                if out and Path(out).is_dir():
                    return str(Path(out).resolve())
            except Exception:
                pass

        if shutil.which("kdialog"):
            try:
                cmd = ["kdialog", "--getexistingdirectory", init_path, f"--title={title}"]
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                out = res.stdout.strip()
                if out and Path(out).is_dir():
                    return str(Path(out).resolve())
            except Exception:
                pass

    # 3. macOS: AppleScript native picker
    if sys.platform == "darwin":
        try:
            script = f'POSIX path of (choose folder with prompt "{title}" default location POSIX file "{init_path}")'
            res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=120)
            out = res.stdout.strip()
            if out and Path(out).is_dir():
                return str(Path(out).resolve())
        except Exception:
            pass

    # 4. Fallback: Tkinter (if installed and DISPLAY / GUI available)
    try:
        import tkinter  # type: ignore[import-not-found]
        from tkinter import filedialog  # type: ignore[import-not-found]
        root = tkinter.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title=title, initialdir=init_path)
        root.destroy()
        if selected and Path(selected).is_dir():
            return str(Path(selected).resolve())
    except Exception:
        pass

    return None


def select_file(
    title: str = "Select File",
    initial_dir: Optional[str] = None,
    file_types: Optional[List[Tuple[str, str]]] = None,
) -> Optional[str]:
    """Open a native OS file picker dialog and return the absolute path.
    
    file_types example: [("Policy Artefacts (*.npz)", "*.npz"), ("All Files (*.*)", "*.*")]
    """
    init_path = str(Path(initial_dir).resolve()) if initial_dir and Path(initial_dir).exists() else str(Path.cwd())

    # 1. Windows: Native OpenFileDialog via PowerShell
    if sys.platform == "win32":
        try:
            # Format filter for Windows Forms: "NPZ Files (*.npz)|*.npz|All Files (*.*)|*.*"
            if file_types:
                filter_parts = []
                for label, ext in file_types:
                    filter_parts.append(f"{label}|{ext}")
                win_filter = "|".join(filter_parts)
            else:
                win_filter = "All Files (*.*)|*.*"

            ps_script = f"""
            [System.Reflection.Assembly]::LoadWithPartialName("System.Windows.Forms") | Out-Null
            $dlg = New-Object System.Windows.Forms.OpenFileDialog
            $dlg.Title = "{title}"
            $dlg.InitialDirectory = "{init_path.replace('/', '\\')}"
            $dlg.Filter = "{win_filter}"
            if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{
                Write-Output $dlg.FileName
            }}
            """
            res = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            out = res.stdout.strip()
            if out and Path(out).is_file():
                return str(Path(out).resolve())
        except Exception:
            pass

    # 2. Linux: zenity
    if sys.platform.startswith("linux"):
        if shutil.which("zenity"):
            try:
                cmd = ["zenity", "--file-selection", f"--title={title}", f"--filename={init_path}/"]
                if file_types:
                    for label, ext in file_types:
                        cmd.append(f"--file-filter={label} | {ext}")
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                out = res.stdout.strip()
                if out and Path(out).is_file():
                    return str(Path(out).resolve())
            except Exception:
                pass

        if shutil.which("kdialog"):
            try:
                cmd = ["kdialog", "--getopenfilename", init_path, f"--title={title}"]
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                out = res.stdout.strip()
                if out and Path(out).is_file():
                    return str(Path(out).resolve())
            except Exception:
                pass

    # 3. macOS: AppleScript
    if sys.platform == "darwin":
        try:
            script = f'POSIX path of (choose file with prompt "{title}" default location POSIX file "{init_path}")'
            res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=120)
            out = res.stdout.strip()
            if out and Path(out).is_file():
                return str(Path(out).resolve())
        except Exception:
            pass

    # 4. Fallback: Tkinter
    try:
        import tkinter
        from tkinter import filedialog
        root = tkinter.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        types_arg = file_types or [("All Files", "*.*")]
        selected = filedialog.askopenfilename(title=title, initialdir=init_path, filetypes=types_arg)
        root.destroy()
        if selected and Path(selected).is_file():
            return str(Path(selected).resolve())
    except Exception:
        pass

    return None


def save_file_dialog(
    title: str = "Save File As",
    default_name: str = "policy_export.npz",
    initial_dir: Optional[str] = None,
) -> Optional[str]:
    """Open a native OS Save File dialog and return the chosen path."""
    init_path = str(Path(initial_dir).resolve()) if initial_dir and Path(initial_dir).exists() else str(Path.cwd())

    # Windows
    if sys.platform == "win32":
        try:
            ps_script = f"""
            [System.Reflection.Assembly]::LoadWithPartialName("System.Windows.Forms") | Out-Null
            $dlg = New-Object System.Windows.Forms.SaveFileDialog
            $dlg.Title = "{title}"
            $dlg.FileName = "{default_name}"
            $dlg.InitialDirectory = "{init_path.replace('/', '\\')}"
            $dlg.Filter = "Policy Artefact (*.npz)|*.npz|All Files (*.*)|*.*"
            if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{
                Write-Output $dlg.FileName
            }}
            """
            res = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            out = res.stdout.strip()
            if out:
                return str(Path(out).resolve())
        except Exception:
            pass

    # Linux: zenity
    if sys.platform.startswith("linux") and shutil.which("zenity"):
        try:
            target = os.path.join(init_path, default_name)
            cmd = ["zenity", "--file-selection", "--save", "--confirm-overwrite", f"--title={title}", f"--filename={target}"]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            out = res.stdout.strip()
            if out:
                return str(Path(out).resolve())
        except Exception:
            pass

    # macOS: AppleScript native save file dialog
    if sys.platform == "darwin":
        try:
            script = f'POSIX path of (choose file name with prompt "{title}" default name "{default_name}" default location POSIX file "{init_path}")'
            res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=120)
            out = res.stdout.strip()
            if out:
                return str(Path(out).resolve())
        except Exception:
            pass

    # Fallback: Tkinter
    try:
        import tkinter  # type: ignore[import-not-found]
        from tkinter import filedialog  # type: ignore[import-not-found]
        root = tkinter.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.asksaveasfilename(
            title=title, initialdir=init_path, initialfile=default_name, defaultextension=".npz"
        )
        root.destroy()
        if selected:
            return str(Path(selected).resolve())
    except Exception:
        pass

    return None

