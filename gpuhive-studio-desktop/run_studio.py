#!/usr/bin/env python3
"""GPUHive Studio Desktop - Cross-Platform Application Launcher.

Usage:
  Linux / macOS : python3 run_studio.py
  Windows       : python run_studio.py
"""

import sys
from pathlib import Path

APP_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(APP_DIR))

from desktop.app import main

if __name__ == "__main__":
    main()
