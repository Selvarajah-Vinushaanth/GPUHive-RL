# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path

block_cipher = None

APP_ROOT = Path('.').resolve()
REPO_ROOT = (APP_ROOT / '..').resolve()

# Collect static, templates, and embedded engine data
datas = [
    (str(APP_ROOT / 'static'), 'static'),
    (str(APP_ROOT / 'templates'), 'templates'),
]

# Include engine packages if available
rl_src = REPO_ROOT / 'gpuhive-rl' / 'src'
if rl_src.is_dir():
    datas.append((str(rl_src), 'engine/gpuhive-rl/src'))

rt_src = REPO_ROOT / 'gpuhive-runtime' / 'src'
if rt_src.is_dir():
    datas.append((str(rt_src), 'engine/gpuhive-runtime/src'))

rt_lib = REPO_ROOT / 'gpuhive-runtime' / 'lib'
if rt_lib.is_dir():
    datas.append((str(rt_lib), 'engine/gpuhive-runtime/lib'))

artifacts_dir = REPO_ROOT / 'artifacts'
if artifacts_dir.is_dir():
    datas.append((str(artifacts_dir), 'engine/artifacts'))

cluster_yaml = REPO_ROOT / 'cluster.yaml'
if cluster_yaml.is_file():
    datas.append((str(cluster_yaml), 'engine'))

hiddenimports = [
    'jinja2',
    'requests',
    'numpy',
    'gymnasium',
    'desktop',
    'desktop.api_handler',
    'desktop.app',
    'desktop.file_dialogs',
    'desktop.server_manager',
    'desktop.system_probes',
    'gpuhive',
    'gpuhive.webui',
    'gpuhive.webui.training_dashboard',
    'gpuhive_runtime',
    'gpuhive_runtime.webui',
    'gpuhive_runtime.webui.dashboard',
]

icon_path = str(APP_ROOT / 'static' / 'img' / 'gpuhive-icon.ico') if sys.platform == 'win32' else str(APP_ROOT / 'static' / 'img' / 'gpuhive-icon.png')

a = Analysis(
    ['run_studio.py'],
    pathex=[
        str(APP_ROOT),
        str(APP_ROOT / 'desktop'),
        str(rl_src),
        str(rt_src),
    ],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'scipy', 'tkinter.test'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# Single-folder bundle for packaging inside Inno Setup / AppImage
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='GPUHiveStudio',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_path,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='GPUHiveStudio',
)
