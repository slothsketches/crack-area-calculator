#!/usr/bin/env python3
"""
Build script for Crack Threshold using Nuitka.
Creates a standalone executable.
"""

import subprocess
import sys
import shutil
from pathlib import Path

def build():
    print("🚀 Starting compilation with Nuitka...")
    
    # Ensure dist directory exists
    dist_dir = Path("dist")
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    dist_dir.mkdir()
    
    cmd = [
        "uv", "run", "nuitka",
        "main.py",
        "--mode=onefile",
        "--enable-plugin=pyside6",
        "--include-data-dir=src/styles=src/styles",
        "--output-dir=dist",
        "--product-name=Crack Threshold",
        "--product-version=1.0.0",
        "--company-name=Reviewer",
        "--file-description=Crack Detection Utility",
        "--copyright=Copyright © 2026",
    ]
    
    # Run the command
    print(f"Executing: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True)
        print("\n✅ Build successful!")
        print(f"Executable available in: {dist_dir.absolute()}")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Build failed with exit code {e.returncode}")
        sys.exit(e.returncode)

if __name__ == "__main__":
    build()
