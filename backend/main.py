"""FastAPI server for SPX/Index Options Structure Finder & Pro Payoff Lab."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.feed import fetch_live_tastytrade_chain, generate_synthetic_chain
from backend.optimizers import scan_structures

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

app = FastAPI(title="SPX Architect — Options Structure Finder & Payoff Lab", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ScanRequest(BaseModel):
    symbol: str = Field(default="SPX", min_length=1, max_length=12)
    source: str = Field(default="synthetic_contango")  # synthetic_contango | synthetic_backwardation | live
    min_dte: int = Field(default=7, ge=1, le=180)
    max_dte: int = Field(default=45, ge=2, le=365)
    hold_days: float = Field(default=7.0, ge=1.0, le=90.0)
    rv_iv_ratio: float = Field(default=0.80, ge=0.30, le=1.50)
    beta: float = Field(default=-0.80, ge=-2.0, le=0.0)
    max_capital: float = Field(default=0.0, ge=0.0)
    engine: str = Field(default="all")  # all | desk | milp
    objective: str = Field(default="balanced")  # balanced | buffer | ev_roc | vol_resilient
    # Optional session-only credentials (never persisted to disk or logged)
    tt_client_secret: Optional[str] = None
    tt_refresh_token: Optional[str] = None


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "has_env_tt_creds": bool(os.environ.get("TT_CLIENT_SECRET") and os.environ.get("TT_REFRESH_TOKEN")),
    }


@app.post("/api/scan")
async def api_scan(req: ScanRequest):
    t0 = time.monotonic()
    if req.max_dte < req.min_dte:
        raise HTTPException(status_code=400, detail="max_dte must be >= min_dte")

    src = req.source.lower().strip()
    try:
        if src == "live":
            chain = await fetch_live_tastytrade_chain(
                symbol=req.symbol,
                min_dte=req.min_dte,
                max_dte=req.max_dte,
                client_secret=req.tt_client_secret,
                refresh_token=req.tt_refresh_token,
            )
        elif src == "synthetic_backwardation":
            chain = generate_synthetic_chain(
                symbol=req.symbol,
                regime="backwardation",
                min_dte=req.min_dte,
                max_dte=req.max_dte,
            )
        else:
            chain = generate_synthetic_chain(
                symbol=req.symbol,
                regime="contango",
                min_dte=req.min_dte,
                max_dte=req.max_dte,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    structures = scan_structures(
        chain=chain,
        hold_days=req.hold_days,
        rv_iv_ratio=req.rv_iv_ratio,
        beta=req.beta,
        max_capital=req.max_capital,
        engine=req.engine,
        objective=req.objective,
    )
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    return {
        "chain": chain,
        "structures": structures,
        "scan_ms": elapsed_ms,
    }


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
