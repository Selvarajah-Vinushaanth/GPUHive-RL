#!/usr/bin/env python3
"""
GPUHive Studio Website — Local Test Server
Run this instead of opening index.html directly in the browser.

Usage:
    cd /home/user/fyp-ag/website
    python3 serve.py

Then open: http://localhost:8090
"""

import http.server
import socketserver
import os

PORT = 8099

class DownloadAwareHandler(http.server.SimpleHTTPRequestHandler):
    """Serves .run and other binary files with correct Content-Type
    so browsers download them instead of rendering as text."""

    FORCE_DOWNLOAD_TYPES = {
        ".run":    "application/octet-stream",
        ".sh":     "application/octet-stream",
        ".bin":    "application/octet-stream",
        ".tar.gz": "application/gzip",
        ".tgz":    "application/gzip",
        ".gz":     "application/gzip",
        ".zip":    "application/zip",
        ".exe":    "application/octet-stream",
        ".dmg":    "application/octet-stream",
    }

    def guess_type(self, path):
        # Check known force-download extensions first
        for ext, mime in self.FORCE_DOWNLOAD_TYPES.items():
            if path.endswith(ext):
                return mime
        return super().guess_type(path)

    def send_response_only(self, code, message=None):
        super().send_response_only(code, message)

    def end_headers(self):
        # Force download for binary files
        path = self.translate_path(self.path)
        for ext in self.FORCE_DOWNLOAD_TYPES:
            if path.endswith(ext):
                filename = os.path.basename(path)
                self.send_header("Content-Disposition",
                                 f'attachment; filename="{filename}"')
                break
        # Allow cross-origin (so iframes work in testing)
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, fmt, *args):
        # Cleaner output
        path = args[0].split(" ")[1] if args else ""
        code = args[1] if len(args) > 1 else ""
        print(f"  [{code}] {path}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    with socketserver.TCPServer(("", PORT), DownloadAwareHandler) as httpd:
        httpd.allow_reuse_address = True
        print("=" * 55)
        print(f"  GPUHive Studio Website — Local Server")
        print(f"  Open:  http://localhost:{PORT}")
        print(f"  Stop:  Ctrl+C")
        print("=" * 55)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n  Server stopped.")
