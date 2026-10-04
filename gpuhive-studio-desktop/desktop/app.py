"""GPUHive Studio Desktop Application and Window Manager.

Supports:
- pywebview native window (if installed)
- Native OS App window via Chrome / Edge / Chromium (--app mode)
- Background service lifecycle management
- Clean shutdown on exit
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Optional

# Ensure package and parent directory are on sys.path for direct execution and IDE analyzers
_CURRENT_DIR = Path(__file__).parent.resolve()
_APP_DIR = _CURRENT_DIR.parent.resolve()
for _p in [str(_APP_DIR), str(_CURRENT_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .api_handler import StudioAPIHandler
    from .server_manager import BackgroundServerManager
except (ImportError, ValueError):
    from api_handler import StudioAPIHandler  # type: ignore[import-not-found,no-redef]
    from server_manager import BackgroundServerManager  # type: ignore[import-not-found,no-redef]


def find_free_port(start_port: int = 8085) -> int:
    """Find a free TCP port starting from start_port."""
    port = start_port
    while port < 65535:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
        port += 1
    return start_port


def launch_native_app_window(url: str, title: str = "GPUHive RL Studio", width: int = 1520, height: int = 960) -> Optional[subprocess.Popen]:
    """Launch a frameless/app-mode native OS window using Edge, Chrome, or pywebview."""
    
    # 1. Check for pywebview if available (dynamically imported to avoid static linter warnings)
    try:
        import importlib.util
        if importlib.util.find_spec("webview") is not None:
            import webview  # type: ignore[import-untyped,import-not-found]
            webview.create_window(
                title=title,
                url=url,
                width=width,
                height=height,
                resizable=True,
                min_size=(1100, 700),
                background_color="#f8fafc"
            )
            webview.start()
            return None
    except Exception:
        pass

    # 2. Native OS App Window Mode via Chrome, Edge, Chromium, or Brave (Windows, macOS, Linux)
    candidate_browsers = []
    if sys.platform == "win32":
        # Windows locations
        msedge_paths = [
            os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
            os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
            os.path.expandvars(r"%LocalAppData%\Microsoft\Edge\Application\msedge.exe"),
        ]
        chrome_paths = [
            os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
            os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
            os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
        ]
        candidate_browsers.extend([p for p in msedge_paths + chrome_paths if os.path.isfile(p)])
    elif sys.platform == "darwin":
        # macOS locations
        mac_paths = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            os.path.expanduser("~/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            os.path.expanduser("~/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
        ]
        candidate_browsers.extend([p for p in mac_paths if os.path.isfile(p)])
    else:
        # Linux locations
        for b in ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"]:
            which_b = shutil.which(b)
            if which_b:
                candidate_browsers.append(which_b)

    # Launch browser in standalone desktop application window mode (--app)
    if candidate_browsers:
        browser_bin = candidate_browsers[0]
        # Isolated profile directory in user cache so it doesn't collide with existing browser tabs
        cache_dir = Path.home() / ".cache" / "gpuhive_studio_desktop"
        if sys.platform == "win32":
            cache_dir = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "GPUHiveStudio"
        cache_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            browser_bin,
            f"--app={url}",
            f"--window-size={width},{height}",
            f"--user-data-dir={cache_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--app-id=gpuhive_studio"
        ]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return proc
        except Exception:
            pass

    # 3. Fallback: Open system default browser
    webbrowser.open(url)
    return None


def get_config_paths() -> list[Path]:
    """Return prioritized paths for user and local studio_config.json."""
    paths: list[Path] = []
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            paths.append(Path(appdata) / "GPUHive" / "studio_config.json")
    elif sys.platform == "darwin":
        paths.append(Path.home() / "Library" / "Application Support" / "GPUHive" / "studio_config.json")
    else:
        paths.append(Path.home() / ".config" / "gpuhive" / "studio_config.json")
    paths.append(Path(__file__).parent.parent / "studio_config.json")
    return paths


def load_studio_config() -> dict:
    """Load configuration from user directory or local workspace."""
    for p in get_config_paths():
        if p.is_file():
            try:
                import json
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return {}


def save_studio_config(data: dict) -> None:
    """Save configuration to both OS user config directory and local folder."""
    import json
    for p in get_config_paths():
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass


def get_base_dir() -> Path:
    """Return base application root for both source and frozen PyInstaller bundle."""
    if getattr(sys, "frozen", False):
        if hasattr(sys, "_MEIPASS"):
            return Path(sys._MEIPASS).resolve()
        return Path(sys.executable).parent.resolve()
    return Path(__file__).parent.parent.resolve()


def resolve_default_workspace() -> str:
    """Detect workspace location: bundled engine or repository root."""
    base_dir = get_base_dir()

    candidates = [
        base_dir / "engine",
        Path(sys.executable).parent.resolve() / "engine" if getattr(sys, "frozen", False) else None,
        base_dir.parent.resolve(),  # Repository root when running from source
        base_dir,
    ]
    for c in candidates:
        if c and c.is_dir() and ((c / "gpuhive-rl").is_dir() or (c / "gpuhive-runtime").is_dir()):
            return str(c.resolve())

    return str(base_dir.parent.resolve())


class StudioDesktopApp:
    """Master Coordinator for GPUHive Studio Desktop."""

    def __init__(self, workspace_root: Optional[str] = None, port: int = 8085):
        if workspace_root:
            self.workspace_root = str(Path(workspace_root).resolve())
        else:
            self.workspace_root = resolve_default_workspace()

        self.port = find_free_port(port)
        self.server_mgr = BackgroundServerManager(self.workspace_root)
        self.http_server: Optional[ThreadingHTTPServer] = None
        self.server_thread: Optional[threading.Thread] = None

        # Configure API handler
        StudioAPIHandler.workspace_root = self.workspace_root
        StudioAPIHandler.server_mgr = self.server_mgr

    def start_http_server(self):
        """Start the Studio Hub API & Web Server."""
        self.http_server = ThreadingHTTPServer(("127.0.0.1", self.port), StudioAPIHandler)
        self.server_thread = threading.Thread(target=self.http_server.serve_forever, daemon=True)
        self.server_thread.start()

    def run(self, no_window: bool = False, force_installer: bool = False, force_studio: bool = False, silent: bool = False):
        """Start servers and launch desktop application window."""
        self.start_http_server()

        # Check installed status from persistent user configuration
        cfg = load_studio_config()
        is_installed = cfg.get("installed", False)

        # In standalone/frozen executable distribution, user already installed via .exe / installer
        if getattr(sys, "frozen", False) and not cfg.get("force_installer", False):
            is_installed = True

        if force_installer:
            is_installed = False
        elif force_studio:
            is_installed = True

        if not silent:
            print("==================================================================")
            print("           GPUHive Studio Desktop Application                     ")
            print("==================================================================")
            print(f"  [+] Workspace Root : {self.workspace_root}")
            print(f"  [+] Studio Hub URL : http://127.0.0.1:{self.port}")
            print("==================================================================")

        if not is_installed:
            # Mode A: Installer Box (Compact, focused setup wizard window)
            if not silent:
                print("[*] Launching GPUHive Setup Wizard (Compact Setup Mode)...")
            app_url = f"http://127.0.0.1:{self.port}#installer"
            window_width = 720
            window_height = 600
            window_title = "GPUHive Setup"
        else:
            # Mode B: Master Studio Workspace (Full window with Training & Inference Studios)
            if not silent:
                print("[*] Starting GPUHive Master Studio Workspace...")
            self.server_mgr.start_training_studio(8081)
            self.server_mgr.start_inference_studio(8080)
            app_url = f"http://127.0.0.1:{self.port}#studio"
            window_width = 1480
            window_height = 920
            window_title = "GPUHive Studio"

        if not silent:
            print(f"[OK] Application window ready: {app_url}")

        proc = None
        if not no_window:
            proc = launch_native_app_window(app_url, title=window_title, width=window_width, height=window_height)

        if not silent:
            print("[*] Studio is running in desktop mode.")

        try:
            if proc:
                # Wait for window process to close
                proc.wait()
            else:
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            if not silent:
                print("\n[*] Shutting down GPUHive Studio Desktop...")
            if self.http_server:
                self.http_server.shutdown()
            self.server_mgr.shutdown_all()
            if not silent:
                print("[OK] All services stopped cleanly. Goodbye!")


def handle_service_dispatch() -> bool:
    """Handle standalone background service execution when spawned in frozen mode."""
    if "--run-service" in sys.argv:
        try:
            idx = sys.argv.index("--run-service")
            service = sys.argv[idx + 1].lower()
            port = 8081 if service == "training" else 8080
            if "--port" in sys.argv:
                port = int(sys.argv[sys.argv.index("--port") + 1])

            base_dir = get_base_dir()
            for extra in [
                base_dir / "engine" / "gpuhive-rl" / "src",
                base_dir / "engine" / "gpuhive-runtime" / "src",
            ]:
                if str(extra) not in sys.path:
                    sys.path.insert(0, str(extra))

            if service == "training":
                from gpuhive.webui.training_dashboard import run_training_server
                run_training_server(host="0.0.0.0", port=port)
            elif service == "inference":
                from gpuhive_runtime.webui.dashboard import main as run_inference
                sys.argv = [sys.argv[0], "--port", str(port)]
                run_inference()
            return True
        except Exception as e:
            sys.stderr.write(f"Service dispatch error: {e}\n")
            sys.exit(1)
    return False


def main():
    if handle_service_dispatch():
        return

    parser = argparse.ArgumentParser(description="GPUHive Studio Desktop Application")
    parser.add_argument("--workspace", "-w", default=None, help="GPUHive repository root directory")
    parser.add_argument("--port", "-p", type=int, default=8085, help="Port to serve Studio Hub (default: 8085)")
    parser.add_argument("--no-window", action="store_true", help="Run server only without launching browser/window")
    parser.add_argument("--installer", action="store_true", help="Force launch in compact installer mode")
    parser.add_argument("--studio", action="store_true", help="Force launch in full studio workspace mode")
    parser.add_argument("--silent", "-s", action="store_true", help="Launch silently in background app mode")
    args = parser.parse_args()

    app = StudioDesktopApp(workspace_root=args.workspace, port=args.port)
    app.run(no_window=args.no_window, force_installer=args.installer, force_studio=args.studio, silent=args.silent)


if __name__ == "__main__":
    main()

