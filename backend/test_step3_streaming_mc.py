"""Step 3 verification suite: Interruptible SSE Jobs, Rust MC Lab, Beam Evolver & Clean API."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import socket
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

os.environ["ALLOW_SYNTHETIC_SNAPSHOT"] = "1"

import httpx
import pytest
import uvicorn

from backend import mc_evolver, montecarlo
from backend.main import app


@asynccontextmanager
async def _live_server() -> AsyncIterator[str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.02)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


async def _create_synthetic_snapshot(client: httpx.AsyncClient, symbol: str = "SPX") -> str:
    resp = await client.post(
        "/api/snapshot",
        json={"symbol": symbol, "source": "synthetic_contango", "seed": 42},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["snapshot_id"]


def _parse_sse_block(block: str) -> Optional[Tuple[int, str, Dict[str, Any]]]:
    eid: Optional[int] = None
    evt = "message"
    data_lines: List[str] = []
    for line in block.splitlines():
        if line.startswith("id:"):
            eid = int(line[3:].strip())
        elif line.startswith("event:"):
            evt = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if eid is None or not data_lines:
        return None
    return eid, evt, json.loads("\n".join(data_lines))


def _pick_defined_risk_legs(snap: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Pick a valid C4-defined-risk 2-expiry calendar/diagonal spread from snapshot."""
    exps = sorted(e["expiration"] for e in snap["expirations"])
    assert len(exps) >= 2
    e1, e2 = exps[0], exps[1]
    spot = float(snap["spot"])

    e1_puts = [c for c in snap["expirations"][0]["contracts"] if c["option_type"] == "P"]
    e2_puts = [c for c in snap["expirations"][1]["contracts"] if c["option_type"] == "P"]
    atm_e1 = min(e1_puts, key=lambda c: abs(float(c["strike"]) - spot))
    atm_e2 = min(e2_puts, key=lambda c: abs(float(c["strike"]) - float(atm_e1["strike"])))

    return [
        {
            "symbol": atm_e1["symbol"],
            "expiration": atm_e1["expiration"],
            "option_type": "P",
            "strike": float(atm_e1["strike"]),
            "qty": -1,
        },
        {
            "symbol": atm_e2["symbol"],
            "expiration": atm_e2["expiration"],
            "option_type": "P",
            "strike": float(atm_e2["strike"]),
            "qty": 1,
        },
    ]


@pytest.mark.asyncio
async def test_sse_stream_pause_resume_stop():
    async with _live_server() as base_url:
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            snap_id = await _create_synthetic_snapshot(client)
            disc = await client.post(
                "/api/discover",
                json={
                    "snapshot_id": snap_id,
                    "rules": {
                        "workers": 2,
                        "plateau_sd": 0.8,
                        "plateau_target_sd": 1.0,
                        "plateau_eps_bpr": -0.04,
                        "core_eps_bpr": -0.04,
                        "lambda_tail_2p2": 2.5,
                        "lambda_tail_2p5": 3.5,
                        "kappa_slope": 3.0,
                        "include_triples": True,
                    },
                },
            )
            assert disc.status_code == 202
            job_id = disc.json()["job_id"]

            events: List[Tuple[int, str, Dict[str, Any]]] = []
            paused_at: Optional[float] = None
            events_during_pause = 0
            done_event: Optional[Dict[str, Any]] = None
            stop_called_at: Optional[float] = None

            async def _read_stream() -> None:
                nonlocal events_during_pause, done_event
                async with client.stream("GET", f"/api/discover/{job_id}/stream") as resp:
                    assert resp.status_code == 200
                    assert "text/event-stream" in resp.headers.get("content-type", "")
                    buf = ""
                    async for chunk in resp.aiter_text():
                        buf += chunk
                        while "\n\n" in buf:
                            block, buf = buf.split("\n\n", 1)
                            parsed = _parse_sse_block(block)
                            if parsed is None:
                                continue
                            events.append(parsed)
                            _, evt_name, payload = parsed
                            if paused_at is not None and stop_called_at is None and evt_name == "structure":
                                events_during_pause += 1
                            if evt_name == "done":
                                done_event = payload
                                return

            reader = asyncio.create_task(_read_stream())

            # Wait until snapshot, plan, and at least one structure arrive
            try:
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:
                    names = [e[1] for e in events]
                    if "snapshot" in names and "plan" in names and "structure" in names:
                        break
                    if "done" in names:
                        break
                    await asyncio.sleep(0.05)

                names = [e[1] for e in events]
                assert names[0] == "snapshot"
                assert names[1] == "plan"
                assert "structure" in names

                # Pause and confirm structure emission stops < 1.0 s
                p_resp = await client.post(f"/api/discover/{job_id}/pause")
                assert p_resp.status_code == 200
                assert p_resp.json()["state"] == "paused"
                await asyncio.sleep(0.3)
                paused_at = time.monotonic()
                events_during_pause = 0
                await asyncio.sleep(0.7)
                assert events_during_pause == 0

                # Resume
                paused_at = None
                r_resp = await client.post(f"/api/discover/{job_id}/resume")
                assert r_resp.status_code == 200
                assert r_resp.json()["state"] == "running"
                await asyncio.sleep(0.3)

                # Stop and confirm done{reason:"user_stop"} < 1.5 s
                stop_called_at = time.monotonic()
                s_resp = await client.post(f"/api/discover/{job_id}/stop")
                assert s_resp.status_code == 200
                assert s_resp.json()["state"] == "stopped"

                await asyncio.wait_for(reader, timeout=1.5)
                stop_elapsed = time.monotonic() - stop_called_at
                assert stop_elapsed < 1.5
                assert done_event is not None
                assert done_event["reason"] == "user_stop"
                assert done_event["exhaustive"] is False
            finally:
                if not reader.done():
                    reader.cancel()
                    try:
                        await reader
                    except asyncio.CancelledError:
                        pass


@pytest.mark.asyncio
async def test_sse_last_event_id_replay():
    async with _live_server() as base_url:
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            snap_id = await _create_synthetic_snapshot(client)
            disc = await client.post(
                "/api/discover",
                json={
                    "snapshot_id": snap_id,
                    "rules": {"workers": 2, "include_triples": False},
                },
            )
            assert disc.status_code == 202
            job_id = disc.json()["job_id"]

            first_ids: List[int] = []
            k_target = 5
            async with client.stream("GET", f"/api/discover/{job_id}/stream") as resp:
                buf = ""
                async for chunk in resp.aiter_text():
                    buf += chunk
                    while "\n\n" in buf:
                        block, buf = buf.split("\n\n", 1)
                        parsed = _parse_sse_block(block)
                        if parsed is None:
                            continue
                        first_ids.append(parsed[0])
                        if len(first_ids) >= k_target or parsed[1] == "done":
                            break
                    if len(first_ids) >= k_target:
                        break

            last_k = first_ids[-1]
            replayed_ids: List[int] = []
            async with client.stream(
                "GET",
                f"/api/discover/{job_id}/stream",
                headers={"Last-Event-ID": str(last_k)},
            ) as resp2:
                buf = ""
                async for chunk in resp2.aiter_text():
                    buf += chunk
                    while "\n\n" in buf:
                        block, buf = buf.split("\n\n", 1)
                        parsed = _parse_sse_block(block)
                        if parsed is None:
                            continue
                        replayed_ids.append(parsed[0])
                        if parsed[1] == "done" or len(replayed_ids) >= 5:
                            break
                    if replayed_ids and (len(replayed_ids) >= 5 or "event: done" in buf):
                        break

            await client.post(f"/api/discover/{job_id}/stop")

            combined = first_ids + replayed_ids
            assert len(combined) == len(set(combined)), "Duplicate SSE event IDs detected"
            assert combined == list(range(1, len(combined) + 1)), f"Non-contiguous IDs: {combined}"


@pytest.mark.asyncio
async def test_mc_lab_determinism_and_monotonicity():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        snap_id = await _create_synthetic_snapshot(client)
        snap = (await client.get(f"/api/snapshot/{snap_id}")).json()
        legs = _pick_defined_risk_legs(snap)

        base_payload = {
            "snapshot_id": snap_id,
            "legs": legs,
            "hold_days": 5,
            "target_roc_pct": 25.0,
            "target_basis": "bpr",
            "stop_loss_pct": 0.0,
            "paths": 10000,
            "seed": 42,
        }

        r1 = await client.post("/api/mc/run", json=base_payload)
        r2 = await client.post("/api/mc/run", json=base_payload)
        assert r1.status_code == 200, r1.text
        assert r2.status_code == 200, r2.text

        j1 = r1.json()
        j2 = r2.json()
        j1_cmp = json.loads(json.dumps(j1))
        j2_cmp = json.loads(json.dumps(j2))
        j1_cmp["convergence"]["elapsed_ms"] = 0.0
        j2_cmp["convergence"]["elapsed_ms"] = 0.0
        assert json.dumps(j1_cmp, sort_keys=True) == json.dumps(j2_cmp, sort_keys=True)

        assert j1["convergence"]["hit_se_pct"] <= 1.0
        bc = j1["metrics"]["bucket_counts"]
        assert bc["down"] + bc["mid"] + bc["up"] == 10000
        assert len(j1["buffer_expansion"]) == 4
        assert len(j1["stress_heatmap"]["roc_matrix"]) == 33
        assert len(j1["stress_heatmap"]["roc_matrix"][0]) == 61

        # Monotonicity: hit_pct(10%) >= hit_pct(25%) >= hit_pct(50%)
        r10 = (await client.post("/api/mc/run", json={**base_payload, "target_roc_pct": 10.0})).json()
        r50 = (await client.post("/api/mc/run", json={**base_payload, "target_roc_pct": 50.0})).json()
        assert r10["metrics"]["hit_pct"] >= j1["metrics"]["hit_pct"] >= r50["metrics"]["hit_pct"]

        # Stop-loss cap works cleanly
        r_sl = (await client.post("/api/mc/run", json={**base_payload, "stop_loss_pct": 15.0})).json()
        assert r_sl["metrics"]["es5"] >= j1["metrics"]["es5"]
        assert r_sl["metrics"]["avg_days_to_exit"] <= j1["metrics"]["avg_days_to_exit"]


@pytest.mark.asyncio
async def test_mc_defined_risk_floor():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        snap_id = await _create_synthetic_snapshot(client)
        snap = (await client.get(f"/api/snapshot/{snap_id}")).json()
        legs = _pick_defined_risk_legs(snap)

        res = await client.post(
            "/api/mc/run",
            json={
                "snapshot_id": snap_id,
                "legs": legs,
                "hold_days": 5,
                "target_roc_pct": 25.0,
                "target_basis": "bpr",
                "stop_loss_pct": 0.0,
                "paths": 2000,
                "seed": 123,
            },
        )
        assert res.status_code == 200
        data = res.json()
        bpr = data["bpr"]
        # Worst simulated path bin edge must satisfy R >= -BPR - $10
        worst_roc_pct = data["histogram"]["bin_edges_pct"][0]
        worst_usd = (worst_roc_pct / 100.0) * bpr
        assert worst_usd >= -bpr - 10.0


@pytest.mark.asyncio
async def test_mc_beam_evolver_defined_risk():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        snap_id = await _create_synthetic_snapshot(client)
        snap = (await client.get(f"/api/snapshot/{snap_id}")).json()
        legs = _pick_defined_risk_legs(snap)

        resp = await client.post(
            "/api/mc/evolve",
            json={
                "snapshot_id": snap_id,
                "seed_legs": legs,
                "hold_days": 5,
                "target_roc_pct": 25.0,
                "target_basis": "bpr",
                "generations": 2,
                "beam_width": 6,
                "paths_per_eval": 1000,
                "seed": 42,
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert len(data["candidates"]) > 0
        for cand in data["candidates"]:
            assert mc_evolver.check_c4_defined_risk(cand["legs"]) is True
            assert cand["mutation_summary"]


@pytest.mark.asyncio
async def test_api_cors_and_dead_routes_removed():
    assert not Path("backend/optimizers.py").exists()
    assert not Path("backend/test_math.py").exists()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        scan_resp = await client.post("/api/scan", json={"symbol": "SPX"})
        assert scan_resp.status_code == 404

        ok_cors = await client.options(
            "/api/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert ok_cors.headers.get("access-control-allow-origin") == "http://localhost:5173"

        bad_cors = await client.options(
            "/api/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert "access-control-allow-origin" not in bad_cors.headers


@pytest.mark.asyncio
async def test_discover_rejects_conflicting_max_bpr():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        snap_id = await _create_synthetic_snapshot(client)
        resp = await client.post(
            "/api/discover",
            json={
                "snapshot_id": snap_id,
                "max_bpr": 100.0,
                "rules": {"bpr_min": 250.0},
            },
        )
        assert resp.status_code == 422


@pytest.mark.asyncio
async def test_live_job_full_chain_default_rules_and_schema():
    from backend import bpr as bpr_mod, feed

    async with _live_server() as base_url:
        async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as client:
            snap_resp = await client.post(
                "/api/snapshot",
                json={"symbol": "SPX", "source": "synthetic_backwardation", "seed": 42},
            )
            assert snap_resp.status_code == 200
            snap_id = snap_resp.json()["snapshot_id"]
            snap = feed.get_cached_snapshot(snap_id)
            assert snap is not None

            t0 = time.monotonic()
            disc = await client.post(
                "/api/discover",
                json={
                    "snapshot_id": snap_id,
                    "rules": {
                        "workers": 4,
                        "include_triples": True,
                        "allow_relaxation": True,
                    },
                },
            )
            assert disc.status_code == 202
            job_id = disc.json()["job_id"]

            plan_evt: Optional[Dict[str, Any]] = None
            structs: List[Dict[str, Any]] = []
            first_struct_s: Optional[float] = None
            async with client.stream("GET", f"/api/discover/{job_id}/stream") as resp:
                buf = ""
                async for chunk in resp.aiter_text():
                    buf += chunk
                    while "\n\n" in buf:
                        block, buf = buf.split("\n\n", 1)
                        parsed = _parse_sse_block(block)
                        if parsed is None:
                            continue
                        _, evt_name, payload = parsed
                        if evt_name == "plan":
                            plan_evt = payload
                        elif evt_name == "structure":
                            if first_struct_s is None:
                                first_struct_s = time.monotonic() - t0
                            structs.append(payload)
                        elif evt_name == "done":
                            break
                    if len(structs) >= 3 or (plan_evt and "event: done" in buf):
                        break

            await client.post(f"/api/discover/{job_id}/stop")
            assert plan_evt is not None
            assert isinstance(plan_evt["lp_feasible"], int)
            assert isinstance(plan_evt["lp_infeasible"], int)
            assert plan_evt["lp_infeasible"] >= 0
            assert plan_evt["lp_feasible"] > 0
            assert len(structs) >= 1
            assert first_struct_s is not None and first_struct_s < 5.0, f"First structure took {first_struct_s:.2f}s"

            s = structs[0]
            assert isinstance(s["feasible_holds"], list)
            assert all(isinstance(h, int) for h in s["feasible_holds"])
            assert s["proof"] in ("optimal", "gap", "node_limit")
            assert isinstance(s["relaxations"], list)
            m = s["metrics"]
            assert "ret_on_bpr_pct" in m
            assert "theta_per_day" in m
            assert "theta_over_bpr_pct" in m
            assert "greeks" in m
            assert m["ev_usd"] > 0.0
            assert m["win_prob_pct"] >= 60.0
            assert m["plateau_sd"]["down"] >= 0.75
            assert m["plateau_sd"]["up"] >= 0.75
            assert m["p_atm"] > 0.0
            assert m["atm_pnl_vol_down"] > 0.0
            assert m["atm_pnl_vol_up"] > 0.0
            assert m["min_core_vol_pnl"] > 0.0

            # Independent BPR check (default realistic slippage 0.25 / 0.25 / $1.50)
            exp_map = {e["expiration"]: e for e in snap["expirations"]}
            w_contracts = [c for w_e in s["window"] for c in exp_map[w_e]["contracts"]]
            bpr_mats = bpr_mod.bpr_row_coefficients(
                w_contracts, s["window"][0], snap["spot"], snap["rate"], 0.25, 0.25, 1.50
            )
            qmap = {(l["expiration"], l["option_type"], round(float(l["strike"]), 4)): int(l["qty"]) for l in s["legs"]}
            qp = [max(0, qmap.get((c["expiration"], c["option_type"], round(float(c["strike"]), 4)), 0)) for c in w_contracts]
            qm = [max(0, -qmap.get((c["expiration"], c["option_type"], round(float(c["strike"]), 4)), 0)) for c in w_contracts]
            indep_bpr = bpr_mod.evaluate_bpr(qp, qm, bpr_mats, model="conservative", bpr_min=250.0).bpr
            assert abs(indep_bpr - float(m["bpr"])) <= 0.05


@pytest.mark.asyncio
async def test_dig_deeper_no_stale_done_replay():
    import copy
    from backend import feed

    full = feed.generate_synthetic_chain("SPX", regime="synthetic_backwardation", seed=42)
    exps = [e for e in full["expirations"] if float(e["dte_trading"]) >= 16.0]
    tiny_snap = copy.deepcopy(full)
    tiny_snap["expirations"] = [exps[0], exps[len(exps) // 2], exps[-1]]
    tiny_snap["snapshot_id"] = f"dd_test_{full['snapshot_id'][:8]}"
    feed.put_cached_snapshot(tiny_snap)

    async with _live_server() as base_url:
        async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as client:
            snap_id = tiny_snap["snapshot_id"]
            disc = await client.post(
                "/api/discover",
                json={
                    "snapshot_id": snap_id,
                    "rules": {
                        "workers": 2,
                        "plateau_sd": 0.8,
                        "plateau_target_sd": 1.0,
                        "plateau_eps_bpr": -0.04,
                        "core_eps_bpr": -0.04,
                        "lambda_tail_2p2": 2.5,
                        "lambda_tail_2p5": 3.5,
                        "kappa_slope": 3.0,
                        "include_triples": False,
                        "allow_relaxation": False,
                        "node_limit": 1,
                        "fast_first_pass_nodes": 1,
                    },
                },
            )
            assert disc.status_code == 202
            job_id = disc.json()["job_id"]

            last_eid = 0
            done_1: Optional[Dict[str, Any]] = None
            async with client.stream("GET", f"/api/discover/{job_id}/stream") as resp:
                buf = ""
                async for chunk in resp.aiter_text():
                    buf += chunk
                    while "\n\n" in buf:
                        block, buf = buf.split("\n\n", 1)
                        parsed = _parse_sse_block(block)
                        if parsed is None:
                            continue
                        last_eid = max(last_eid, parsed[0])
                        if parsed[1] == "done":
                            done_1 = parsed[2]
                            break
                    if done_1 is not None:
                        break

            assert done_1 is not None
            assert done_1["node_limit_windows"] >= 1
            assert done_1["exhaustive"] is False

            dd_resp = await client.post(f"/api/discover/{job_id}/dig-deeper")
            assert dd_resp.status_code == 200
            dd_data = dd_resp.json()
            assert dd_data["requeued_windows"] >= 1
            assert dd_data["state"] == "running"

            seen_events_after: List[str] = []
            async with client.stream(
                "GET",
                f"/api/discover/{job_id}/stream?after_event_id={last_eid}",
            ) as resp2:
                buf = ""
                async for chunk in resp2.aiter_text():
                    buf += chunk
                    while "\n\n" in buf:
                        block, buf = buf.split("\n\n", 1)
                        parsed = _parse_sse_block(block)
                        if parsed is None:
                            continue
                        seen_events_after.append(parsed[1])
                        if parsed[1] == "done":
                            break
                    if "done" in seen_events_after:
                        break

            assert seen_events_after[0] != "done"
            assert "progress" in seen_events_after
            assert seen_events_after[-1] == "done"


@pytest.mark.asyncio
async def test_worker_failure_prevents_exhaustive():
    from backend import jobs

    mgr = jobs.DiscoveryJobManager()
    try:
        job = jobs.DiscoveryJob(
            job_id="fail_test_01",
            snapshot={"snapshot_id": "s", "expirations": []},
            rules=jobs.SolverRules(),
            max_bpr=None,
            flag=mgr._manager.Value("i", 0),
        )
        job.failed_windows = 1
        job.windows_done = 1
        job.windows_total = 1
        payload = mgr._build_done_payload(job)
        assert payload["exhaustive"] is False
        assert payload["failed_windows"] == 1
        assert payload["reason"] == "error"
    finally:
        mgr.shutdown()


def test_rust_candidate_discovery_and_core_vol():
    from backend import core_bridge, feed, rules, tent_discovery

    assert core_bridge.USING_RUST, "Expected Rust spx_core to be active"
    snap = feed.generate_synthetic_chain("SPX", regime="synthetic_backwardation", seed=42)
    r = rules.SolverRules(workers=4, include_triples=True, allow_relaxation=True, rv_iv_ratio=0.85)
    t0 = time.perf_counter()
    cands = tent_discovery.generate_wide_tent_seeds_rust(snap, r)
    dt = time.perf_counter() - t0
    assert dt < 2.0, f"Rust Stage-0 took too long: {dt:.2f}s"
    assert len(cands) >= 5, f"Expected >= 5 Rust candidates, got {len(cands)}"
    for s in cands[:10]:
        m = s["metrics"]
        assert m["ev_usd"] > 0.0
        assert min(m["plateau_sd"]["down"], m["plateau_sd"]["up"]) >= 0.75
        assert m["min_core_vol_pnl"] > 0.0
