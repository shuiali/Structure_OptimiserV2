#!/usr/bin/env python3
"""Single-command launcher for SPX Architect (builds frontend if needed, starts FastAPI)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
DIST = FRONTEND / "dist"


def ensure_frontend_built() -> None:
    if DIST.exists() and (DIST / "index.html").exists():
        return
    npm = shutil.which("npm")
    if npm is None:
        raise FileNotFoundError("npm executable not found on PATH; install Node.js to build the frontend.")
    print("[start.py] Building frontend bundle...")
    if not (FRONTEND / "node_modules" / ".bin").exists():
        subprocess.run([npm, "install"], cwd=str(FRONTEND), check=True)
    subprocess.run([npm, "run", "build"], cwd=str(FRONTEND), check=True)


def main() -> None:
    ensure_frontend_built()
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"\n  SPX Architect running at http://{host}:{port}\n")
    uvicorn.run("backend.main:app", host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
