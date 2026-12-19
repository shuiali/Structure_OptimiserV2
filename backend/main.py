"""FastAPI server for SPX Architect v5 — Pure-MILP Discovery, SSE Streaming & Rust MC Lab."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as pkg_version
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend import core_bridge, feed, mc_evolver, montecarlo
from backend.jobs import DiscoveryJobManager
from backend.rules import SolverRules

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"


def _load_dotenv() -> None:
    env_path = BASE_DIR / ".env"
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


_load_dotenv()

try:
    HIGHS_VERSION = pkg_version("highspy")
except PackageNotFoundError:
    HIGHS_VERSION = "unknown"

app = FastAPI(title="SPX Architect v5 — Options Structure Discovery & MC Lab", version="5.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)

job_manager = DiscoveryJobManager()


class SnapshotRequest(BaseModel):
    symbol: str = Field(default="SPX", min_length=1, max_length=16)
    source: str = Field(default="live")
    tt_client_secret: Optional[str] = None
    tt_refresh_token: Optional[str] = None
    seed: int = 42


class DiscoverRequest(BaseModel):
    snapshot_id: str
    max_bpr: Optional[float] = Field(default=None, ge=1.0)
    rules: SolverRules = Field(default_factory=SolverRules)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "has_env_tt_creds": bool(
            os.environ.get("TT_CLIENT_SECRET") and os.environ.get("TT_REFRESH_TOKEN")
        ),
        "core_engine": "rust" if core_bridge.USING_RUST else "numpy",
        "highs_version": HIGHS_VERSION,
    }


@app.post("/api/snapshot")
async def create_snapshot(req: SnapshotRequest):
    src = req.source.lower().strip()
    try:
        if src == "live":
            snap = await feed.fetch_live_tastytrade_chain(
                symbol=req.symbol,
                client_secret=req.tt_client_secret,
                refresh_token=req.tt_refresh_token,
            )
        elif src in ("synthetic_contango", "synthetic_backwardation", "synthetic_flat"):
            if os.environ.get("ALLOW_SYNTHETIC_SNAPSHOT") != "1":
                raise ValueError(
                    "Synthetic snapshots are disabled; only live Tastytrade quotes are allowed."
                )
            snap = await run_in_threadpool(
                feed.generate_synthetic_chain,
                symbol=req.symbol,
                regime=src,
                seed=req.seed,
            )
        else:
            raise ValueError(f"Unsupported snapshot source: {req.source}")
    except feed.SnapshotIncomplete as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        msg = str(exc)
        if hasattr(exc, "exceptions") and getattr(exc, "exceptions", None):
            inner = exc.exceptions[0]
            msg = str(inner.exceptions[0]) if hasattr(inner, "exceptions") and inner.exceptions else str(inner)
        raise HTTPException(status_code=400, detail=msg) from exc

    return {
        "snapshot_id": snap["snapshot_id"],
        "symbol": snap["symbol"],
        "source": snap["source"],
        "as_of": snap["as_of"],
        "spot": snap["spot"],
        "raw_spot": snap["raw_spot"],
        "spot_anchored": snap["spot_anchored"],
        "rate": snap["rate"],
        "rate_source": snap["rate_source"],
        "n_expirations": len(snap["expirations"]),
        "n_contracts": sum(len(e["contracts"]) for e in snap["expirations"]),
        "expirations": [e["expiration"] for e in snap["expirations"]],
        "clock": snap["clock"],
        "vol_stats": snap["vol_stats"],
        "feed_audit": snap["feed_audit"],
    }


@app.get("/api/snapshot/{snapshot_id}")
async def get_snapshot(snapshot_id: str):
    snap = feed.get_cached_snapshot(snapshot_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Snapshot not found: {snapshot_id}")
    return snap


@app.post("/api/discover", status_code=202)
async def start_discover(req: DiscoverRequest):
    snap = feed.get_cached_snapshot(req.snapshot_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Snapshot not found: {req.snapshot_id}")
    if req.max_bpr is not None and float(req.max_bpr) < float(req.rules.bpr_min) - 1e-9:
        raise HTTPException(
            status_code=422,
            detail=f"Conflicting BPR limits: max_bpr ({req.max_bpr:.2f}) < rules.bpr_min ({req.rules.bpr_min:.2f})",
        )
    job_id = job_manager.create_job(snapshot=snap, rules=req.rules, max_bpr=req.max_bpr)
    return {"job_id": job_id}


@app.get("/api/discover/{job_id}/stream")
async def stream_discover(
    job_id: str,
    last_event_id: Optional[str] = Header(default=None, alias="Last-Event-ID"),
    after_event_id: Optional[int] = Query(default=None, ge=0),
):
    if job_manager.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    parsed_last_id: Optional[int] = None
    if last_event_id is not None and last_event_id.strip():
        try:
            parsed_last_id = int(last_event_id.strip())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Last-Event-ID") from exc
    elif after_event_id is not None:
        parsed_last_id = int(after_event_id)

    return StreamingResponse(
        job_manager.stream_events(job_id, last_event_id=parsed_last_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/discover/{job_id}/pause")
async def pause_discover(job_id: str):
    try:
        return await job_manager.pause(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc


@app.post("/api/discover/{job_id}/resume")
async def resume_discover(job_id: str):
    try:
        return await job_manager.resume(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc


@app.post("/api/discover/{job_id}/stop")
async def stop_discover(job_id: str):
    try:
        return await job_manager.stop(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc


@app.post("/api/discover/{job_id}/dig-deeper")
async def dig_deeper_discover(job_id: str):
    try:
        return await job_manager.dig_deeper(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc


@app.get("/api/discover/{job_id}/results")
async def get_discover_results(
    job_id: str,
    cursor: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
):
    try:
        return job_manager.get_results(job_id, cursor=cursor, limit=limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc


@app.post("/api/mc/run")
async def run_mc(req: montecarlo.McRunRequest, stream: int = Query(default=0, ge=0, le=1)):
    snap = feed.get_cached_snapshot(req.snapshot_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Snapshot not found: {req.snapshot_id}")

    if stream == 1:
        return StreamingResponse(
            montecarlo.stream_mc_simulation(snap, req),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache"},
        )

    try:
        return await run_in_threadpool(montecarlo.run_mc_simulation, snap, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/mc/evolve")
async def evolve_mc(req: mc_evolver.McEvolveRequest):
    snap = feed.get_cached_snapshot(req.snapshot_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Snapshot not found: {req.snapshot_id}")
    try:
        return await run_in_threadpool(mc_evolver.evolve_structure_mc, snap, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"])
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
