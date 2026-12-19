#!/usr/bin/env python3
"""Single-command launcher for SPX Architect (builds frontend if needed, starts FastAPI)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
DIST = FRONTEND / "dist"


def _maybe_reexec_venv() -> None:
    if os.environ.get("SPX_VENV_REEXEC") == "1":
        return
    venv_dir = ROOT / ".venv"
    venv_python = venv_dir / "bin" / "python"
    if venv_python.is_file() and Path(sys.prefix).resolve() != venv_dir.resolve():
        os.environ["SPX_VENV_REEXEC"] = "1"
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])


_maybe_reexec_venv()

import uvicorn


def load_env_file() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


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


def ensure_rust_core_built() -> None:
    try:
        import spx_core  # noqa: F401
        return
    except ImportError:
        pass
    rust_dir = ROOT / "rust_core"
    if not (rust_dir / "Cargo.toml").is_file():
        print("[start.py] Warning: rust_core not found; using NumPy fallback.")
        return
    if shutil.which("cargo") is None:
        print("[start.py] Warning: cargo not found on PATH; using NumPy fallback.")
        return
    print("[start.py] Building Rust spx_core extension via maturin...")
    try:
        subprocess.run(
            [sys.executable, "-m", "maturin", "develop", "--release"],
            cwd=str(rust_dir),
            check=True,
        )
    except Exception as exc:
        print(f"[start.py] Warning: failed to build spx_core ({exc}); using NumPy fallback.")


def main() -> None:
    load_env_file()
    ensure_rust_core_built()
    ensure_frontend_built()
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"\n  SPX Architect running at http://{host}:{port}\n")
    uvicorn.run("backend.main:app", host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
