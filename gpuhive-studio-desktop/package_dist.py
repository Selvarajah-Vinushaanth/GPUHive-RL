#!/usr/bin/env python3
"""Unified Distribution and Packaging Orchestrator for GPUHive Studio.

Builds:
- Windows : GPUHiveStudio-Setup-v1.3-x64.exe (Inno Setup) + Standalone ZIP
- Linux   : GPUHiveStudio-Setup-Linux-x86_64.run (Self-Extracting) + Standalone Tarball
- macOS   : GPUHiveStudio-macOS-Universal.dmg + Standalone ZIP

Usage:
  python3 package_dist.py [--all] [--installer-only]
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).parent.resolve()
REPO_ROOT = APP_DIR.parent.resolve()
DIST_DIR = APP_DIR / "dist" / "GPUHiveStudio"
INSTALLER_DIR = APP_DIR / "dist-installer"


def log(msg: str):
    print(f"[*] {msg}")


def log_ok(msg: str):
    print(f"[OK] {msg}")


def log_err(msg: str):
    print(f"[ERROR] {msg}")


def ensure_icons():
    """Ensure Windows .ico and PNG icons are present."""
    png_path = APP_DIR / "static" / "img" / "gpuhive-icon.png"
    ico_path = APP_DIR / "static" / "img" / "gpuhive-icon.ico"

    if png_path.is_file() and not ico_path.is_file():
        try:
            from PIL import Image
            img = Image.open(png_path)
            sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
            img.save(ico_path, format="ICO", sizes=sizes)
            log_ok(f"Generated multi-res icon: {ico_path}")
        except Exception as e:
            log(f"Icon generation note: {e}")


def prebuild_native_runtime():
    """Pre-build libgpuhive_exec if on Linux/macOS."""
    if sys.platform.startswith("linux"):
        build_script = REPO_ROOT / "gpuhive-runtime" / "scripts" / "build_runtime.sh"
        if build_script.is_file():
            log(f"Compiling C++20 / CUDA runtime via {build_script.name}...")
            res = subprocess.run(["bash", str(build_script)], cwd=str(REPO_ROOT / "gpuhive-runtime"))
            if res.returncode == 0:
                log_ok("Native runtime compiled successfully.")


def run_pyinstaller():
    """Execute PyInstaller to bundle the standalone application."""
    log("Running PyInstaller to freeze application binary...")
    spec_file = APP_DIR / "gpuhive_studio.spec"

    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", str(spec_file)]
    res = subprocess.run(cmd, cwd=str(APP_DIR))
    if res.returncode != 0:
        log_err("PyInstaller build failed.")
        sys.exit(res.returncode)

    log_ok(f"Standalone application bundle created at: {DIST_DIR}")


def build_linux_installer():
    """Generate self-extracting .run installer for Linux."""
    installer_script = APP_DIR / "packaging" / "linux" / "build_run_installer.sh"
    if installer_script.is_file():
        log("Building self-extracting Linux installer (.run)...")
        subprocess.run(["bash", str(installer_script)], cwd=str(APP_DIR), check=True)


def build_windows_installer():
    """Check for Inno Setup compiler and build setup .exe if available."""
    iss_file = APP_DIR / "packaging" / "windows" / "installer.iss"
    iscc = shutil.which("iscc") or shutil.which("ISCC.exe")
    if not iscc:
        # Check standard program files path
        standard_path = Path("C:/Program Files (x86)/Inno Setup 6/ISCC.exe")
        if standard_path.is_file():
            iscc = str(standard_path)

    if iscc and iss_file.is_file():
        log("Compiling Windows Inno Setup installer (.exe)...")
        subprocess.run([iscc, str(iss_file)], cwd=str(APP_DIR), check=True)
        log_ok("Windows Installer created in dist-installer/")
    else:
        log(f"Note: Inno Setup compiler (iscc) not found in PATH.")
        log(f"To build GPUHiveStudio-Setup-v1.3-x64.exe on Windows, install Inno Setup and run:")
        log(f'  iscc "{iss_file}"')


def create_portable_archive():
    """Create portable zip or tar.gz distribution."""
    INSTALLER_DIR.mkdir(parents=True, exist_ok=True)
    system = platform.system().lower()
    machine = platform.machine().lower()

    if sys.platform == "win32":
        archive_name = f"GPUHiveStudio-v1.3-{system}-{machine}.zip"
        archive_path = INSTALLER_DIR / archive_name
        log(f"Creating portable zip archive: {archive_path}...")
        shutil.make_archive(str(INSTALLER_DIR / f"GPUHiveStudio-v1.3-{system}-{machine}"), "zip", APP_DIR / "dist", "GPUHiveStudio")
        log_ok(f"Created: {archive_path}")
    else:
        archive_name = f"GPUHiveStudio-v1.3-{system}-{machine}.tar.gz"
        archive_path = INSTALLER_DIR / archive_name
        log(f"Creating portable tarball archive: {archive_path}...")
        shutil.make_archive(str(INSTALLER_DIR / f"GPUHiveStudio-v1.3-{system}-{machine}"), "gztar", APP_DIR / "dist", "GPUHiveStudio")
        log_ok(f"Created: {archive_path}")


def main():
    parser = argparse.ArgumentParser(description="GPUHive Studio Distribution Packaging Orchestrator")
    parser.add_argument("--all", action="store_true", help="Build both PyInstaller bundle and OS installer")
    parser.add_argument("--installer-only", action="store_true", help="Build OS installer from existing PyInstaller dist")
    args = parser.parse_args()

    print("==================================================================")
    print("      GPUHive Studio Standalone Distribution Packaging Engine     ")
    print("==================================================================")
    print(f"  [+] Host OS     : {platform.system()} {platform.machine()}")
    print(f"  [+] App Root    : {APP_DIR}")
    print(f"  [+] Repo Root   : {REPO_ROOT}")
    print("==================================================================")

    ensure_icons()

    if not args.installer_only:
        prebuild_native_runtime()
        run_pyinstaller()

    if sys.platform.startswith("linux"):
        build_linux_installer()
    elif sys.platform == "win32":
        build_windows_installer()

    create_portable_archive()

    print("==================================================================")
    log_ok("Packaging Pipeline Completed Successfully!")
    if INSTALLER_DIR.is_dir():
        print("[*] Output Packages in 'dist-installer/':")
        for f in INSTALLER_DIR.iterdir():
            if f.is_file():
                sz = f.stat().st_size / (1024 * 1024)
                print(f"    - {f.name} ({sz:.1f} MB)")
    print("==================================================================")


if __name__ == "__main__":
    main()
