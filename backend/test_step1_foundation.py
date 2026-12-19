"""Step 1 Foundation Verification Suite (11 required tests)."""
from __future__ import annotations

import ast
import asyncio
import json
import math
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend import bpr, clock, core_bridge, feed, pricing, volstats


def test_clock_holidays_early_close_settlement():
    assert clock.session_weight(date(2026, 11, 26)) == 0.0  # Thanksgiving
    assert clock.session_weight(date(2026, 12, 25)) == 0.0  # Christmas
    assert abs(clock.session_weight(date(2026, 12, 24)) - 210.0 / 390.0) < 1e-12

    t0 = datetime(2026, 12, 24, 10, 0, tzinfo=clock.ET)
    t1 = datetime(2026, 12, 28, 16, 0, tzinfo=clock.ET)
    expected_tau = (180.0 / 390.0 + 1.0) / 252.0
    assert abs(clock.tau_trading(t0, t1) - expected_tau) < 1e-9

    spx_exp = clock.expiry_timestamp_et(date(2026, 5, 15), "SPX")
    spxw_exp = clock.expiry_timestamp_et(date(2026, 5, 15), "SPXW")
    assert spx_exp.hour == 9 and spx_exp.minute == 30
    assert spxw_exp.hour == 16 and spxw_exp.minute == 0


def test_rust_numpy_parity():
    print(f"\n[core_bridge] USING_RUST={core_bridge.USING_RUST}")
    rng = np.random.default_rng(123)
    n = 500
    s = rng.uniform(100.0, 6000.0, size=n)
    f = s * rng.uniform(0.98, 1.03, size=n)
    k = f * rng.uniform(0.75, 1.25, size=n)
    t_tr = rng.uniform(4.0 / 252.0, 100.0 / 252.0, size=n)
    t_cal = t_tr * (252.0 / 365.0) * 1.4
    sig = rng.uniform(0.08, 0.75, size=n)
    is_call = rng.integers(0, 2, size=n).astype(bool)
    r = 0.045

    np_res = core_bridge.black76_batch_numpy(f, k, t_tr, t_cal, r, sig, s, is_call)
    if core_bridge.USING_RUST:
        rs_res = core_bridge.black76_batch(f, k, t_tr, t_cal, r, sig, s, is_call)
        for a, b in zip(rs_res, np_res):
            assert np.max(np.abs(a - b)) < 1e-11

    # IV round-trip < 1e-9 on non-vanishing-vega contracts (vega > 1e-3)
    prices = np_res[0]
    vegas = np_res[4]
    ivs = core_bridge.implied_vol_batch(prices, f, k, t_tr, t_cal, r, is_call)
    valid = np.isfinite(ivs) & (vegas > 1e-3)
    assert np.sum(valid) > 400
    assert np.max(np.abs(ivs[valid] - sig[valid])) < 1e-9

    # Scenario matrices parity
    z_grid = np.linspace(-3.0, 3.0, 15)
    carry = np.full(n, 0.03)
    skew = rng.uniform(-1.0, 0.2, size=n)
    eb = prices + 0.05
    es = np.maximum(0.01, prices - 0.05)
    hs = np.full(n, 0.05)
    pp_np, pm_np = core_bridge.build_scenario_matrices_numpy(
        f, k, t_tr, t_cal, r, sig, carry, skew, eb, es, hs, is_call,
        5850.0, 120.0, 5.0 / 252.0, 7.0 / 365.0, z_grid, -0.8, 0.5, 0.03, 0.5, 1.5,
    )
    pp, pm = core_bridge.build_scenario_matrices(
        f, k, t_tr, t_cal, r, sig, carry, skew, eb, es, hs, is_call,
        5850.0, 120.0, 5.0 / 252.0, 7.0 / 365.0, z_grid, -0.8, 0.5, 0.03, 0.5, 1.5,
    )
    assert np.max(np.abs(pp.reshape(-1) - pp_np)) < 1e-9
    assert np.max(np.abs(pm.reshape(-1) - pm_np)) < 1e-9


def test_python_ts_parity(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    ts_file = repo_root / "frontend" / "src" / "math" / "black76.ts"
    esbuild_bin = repo_root / "frontend" / "node_modules" / ".bin" / "esbuild.cmd"
    if not esbuild_bin.exists():
        esbuild_bin = repo_root / "frontend" / "node_modules" / ".bin" / "esbuild"

    snap = feed.generate_synthetic_chain("SPX", "synthetic_contango", seed=42)
    e1 = snap["expirations"][2]
    e2 = snap["expirations"][5]
    c_short = min(e1["contracts"], key=lambda c: abs(c["strike"] - snap["spot"]))
    c_long = min(e2["contracts"], key=lambda c: abs(c["strike"] - snap["spot"]))
    legs = [
        {**c_short, "qty": -1, "iv_offset": 0.0, "enabled": True},
        {**c_long, "qty": 1, "iv_offset": 0.0, "enabled": True},
    ]

    f0 = snap["spot"] * 1.003
    k_val = float(c_long["strike"])
    t_tr = float(c_long["t_tr"])
    t_cal = float(c_long["t_cal"])
    iv_val = float(c_long["iv"])
    r = snap["rate"]
    s0 = snap["spot"]
    py_g = core_bridge.black76_batch([f0], [k_val], [t_tr], [t_cal], r, [iv_val], [s0], [c_long["option_type"] == "C"])
    py_delta_s = float(py_g[1][0]) * (f0 / s0)

    exp_t_tr = [e["t_tr"] for e in snap["expirations"]]
    exp_atm_iv = [e["atm_iv"] for e in snap["expirations"]]
    py_bpr = bpr.evaluate_bpr(
        [0, 1], [1, 0],
        bpr.bpr_row_coefficients([c_short, c_long], e1["expiration"], s0, r, 0.75, 0.50, 1.50),
        model="conservative",
    ).bpr

    bundle_js = tmp_path / "black76_bundle.mjs"
    subprocess.run(
        [str(esbuild_bin), str(ts_file), "--bundle", "--format=esm", f"--outfile={bundle_js}"],
        check=True,
        capture_output=True,
        text=True,
    )

    driver = tmp_path / "run_parity.mjs"
    driver.write_text(
        f"""
import * as m from {json.dumps(bundle_js.as_uri())};
const g = m.black76Greeks({f0}, {s0}, {k_val}, {t_tr}, {t_cal}, {r}, {iv_val}, {json.dumps(c_long['option_type'])});
const epBuy = m.execPrice({c_long['bid']}, {c_long['ask']}, {c_long['mid']}, 1, 0.75);
const epSell = m.execPrice({c_short['bid']}, {c_short['ask']}, {c_short['mid']}, -1, 0.75);
const sigRoll = m.computeRollingSigma({s0}, {e1['atm_iv']}, {5.0/252.0}, 'cone', 0.0);
const legs = {json.dumps(legs)};
const tsBpr = m.evaluateStructureBpr(legs, {s0}, {r}, {json.dumps(e1['expiration'])}, 'conservative', 0.75, 0.50, 1.50, 250.0);
const ptOpt0 = m.evaluatePositionAtPoint(legs, {s0}, {s0}, 0.0, {r}, {json.dumps(exp_t_tr)}, {json.dumps(exp_atm_iv)}, 'optionstrat');
console.log(JSON.stringify({{ g, epBuy, epSell, sigRoll, tsBpr, ptOpt0 }}));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(driver)], check=True, capture_output=True, text=True)
    out = json.loads(proc.stdout)

    assert abs(out["g"]["price"] - float(py_g[0][0])) < 1e-9
    assert abs(out["g"]["delta"] - py_delta_s) < 1e-7
    assert abs(out["g"]["gamma"] - float(py_g[2][0])) < 1e-7
    assert abs(out["g"]["theta_per_td"] - float(py_g[3][0])) < 1e-7
    assert abs(out["g"]["vega"] - float(py_g[4][0])) < 1e-7
    assert abs(out["g"]["weighted_vega"] - float(py_g[5][0])) < 1e-7
    assert abs(out["g"]["volga"] - float(py_g[6][0])) < 1e-7
    assert abs(out["g"]["vanna"] - float(py_g[7][0])) < 1e-7

    assert abs(out["epBuy"] - pricing.exec_price(c_long["bid"], c_long["ask"], c_long["mid"], +1, 0.75)) < 1e-12
    assert abs(out["epSell"] - pricing.exec_price(c_short["bid"], c_short["ask"], c_short["mid"], -1, 0.75)) < 1e-12
    assert abs(out["sigRoll"] - pricing.compute_rolling_sigma(s0, e1["atm_iv"], 5.0 / 252.0)) < 1e-9
    assert abs(out["tsBpr"] - py_bpr) < 0.01
    assert abs(out["ptOpt0"]["pnl_usd"]) < 0.01


def test_two_way_fwd_var_zero_mirage_rn_ev():
    for regime in ("synthetic_contango", "synthetic_backwardation"):
        snap = feed.generate_synthetic_chain("SPX", regime, seed=42)
        s0 = snap["spot"]
        r = snap["rate"]
        exps = snap["expirations"]
        e1 = exps[2]
        e2 = exps[5]
        c_short = min(e1["contracts"], key=lambda c: abs(c["strike"] - e1["forward"]))
        c_long = min(e2["contracts"], key=lambda c: abs(c["strike"] - e2["forward"]))

        exp_t_tr = [e["t_tr"] for e in exps]
        exp_atm_iv = [e["atm_iv"] for e in exps]
        h_td = 5.0
        tau_h_tr = h_td / 252.0
        tau_h_cal = tau_h_tr * (float(e1["t_cal"]) / float(e1["t_tr"]))
        iv_h = math.sqrt(pricing._interp_total_var(exp_t_tr, exp_atm_iv, tau_h_tr) / tau_h_tr)

        xs, ws = np.polynomial.hermite.hermgauss(61)
        zs = xs * math.sqrt(2.0)
        weights = ws / math.sqrt(math.pi)

        ev = 0.0
        for exp_e, qty in ((e1, -1), (e2, +1)):
            k_atm = float(exp_e["forward"])
            iv_atm = float(exp_e["atm_iv"])
            t_tr_e = float(exp_e["t_tr"])
            t_cal_e = float(exp_e["t_cal"])
            carry_e = float(exp_e["carry"])
            p0 = float(core_bridge.black76_batch(
                [k_atm], [k_atm], [t_tr_e], [t_cal_e], r, [iv_atm], [s0], [True]
            )[0][0])

            ratio = pricing.compute_two_way_atm_ratio(exp_t_tr, exp_atm_iv, t_tr_e, tau_h_tr)
            iv_proj = iv_atm * ratio
            t_rem_tr = max(0.0, t_tr_e - tau_h_tr)
            t_rem_cal = max(0.0, t_cal_e - tau_h_cal)
            spot_z = s0 * np.exp(carry_e * tau_h_cal - 0.5 * iv_h * iv_h * tau_h_tr + iv_h * math.sqrt(tau_h_tr) * zs)
            fwd_z = k_atm * spot_z / (s0 * math.exp(carry_e * tau_h_cal))
            vals = core_bridge.black76_batch(
                fwd_z,
                np.full_like(fwd_z, k_atm),
                np.full_like(fwd_z, t_rem_tr),
                np.full_like(fwd_z, t_rem_cal),
                r,
                np.full_like(fwd_z, iv_proj),
                spot_z,
                np.full(len(fwd_z), True, dtype=bool),
            )[0]
            df_h = math.exp(-r * tau_h_cal)
            ev_leg = qty * 100.0 * (df_h * float(np.sum(weights * vals)) - p0)
            ev += ev_leg
        assert abs(ev) <= 1.0, f"RN EV mirage on {regime}: {ev}"


def test_optionstrat_mode_t0(tmp_path: Path):
    # Verified directly via black76.ts evaluatePositionAtPoint(..., 'optionstrat') at h=0
    test_python_ts_parity(tmp_path)


def test_bpr_reverse_diagonal():
    snap = feed.generate_synthetic_chain("SPX", "synthetic_contango", seed=42)
    e1 = snap["expirations"][1]
    e2 = snap["expirations"][4]
    p_front = min([c for c in e1["contracts"] if c["option_type"] == "P"], key=lambda c: abs(c["strike"] - 5850.0))
    p_back = min([c for c in e2["contracts"] if c["option_type"] == "P"], key=lambda c: abs(c["strike"] - 5250.0))
    mats = bpr.bpr_row_coefficients([p_front, p_back], e1["expiration"], snap["spot"], snap["rate"], 0.75, 0.50, 1.50)

    res_regt = bpr.evaluate_bpr([0, 2], [2, 0], mats, model="regt_intrinsic")
    res_cons = bpr.evaluate_bpr([0, 2], [2, 0], mats, model="conservative")
    assert res_regt.bpr >= 12000.0
    assert res_cons.bpr >= 12000.0


def test_feed_coverage_and_no_iv_fallback():
    # 1. AST/source inspection confirms zero 0.20 IV fallback in backend/feed.py
    feed_src = Path(feed.__file__).read_text(encoding="utf-8")
    tree = ast.parse(feed_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 0.20:
            raise AssertionError("Found forbidden 0.20 fallback constant in backend/feed.py")

    # 2. Mocked 85% coverage raises SnapshotIncomplete; 99% succeeds
    class MockStreamer:
        def __init__(self, syms_to_send):
            self.syms_to_send = syms_to_send

        async def subscribe(self, cls, syms):
            return None

        async def listen(self, cls):
            for s in self.syms_to_send:
                yield SimpleNamespace(event_symbol=s, bid_price=10.0, ask_price=10.4)

    all_syms = [f".SPX{i}" for i in range(100)]
    with pytest.raises(feed.SnapshotIncomplete):
        asyncio.run(feed.collect_dxlink_quotes(MockStreamer(all_syms[:85]), all_syms, hard_timeout_s=0.1, idle_done_s=0.05))

    quotes, cov = asyncio.run(
        feed.collect_dxlink_quotes(MockStreamer(all_syms[:99]), all_syms, hard_timeout_s=0.1, idle_done_s=0.05)
    )
    assert cov == 99.0
    assert len(quotes) == 99


def test_convexity_guard():
    contracts = [
        {"expiration": "2026-06-19", "option_type": "C", "strike": 5800.0, "bid": 100.0, "ask": 101.0, "mid": 100.5},
        {"expiration": "2026-06-19", "option_type": "C", "strike": 5850.0, "bid": 85.0, "ask": 86.0, "mid": 85.5},
        {"expiration": "2026-06-19", "option_type": "C", "strike": 5900.0, "bid": 50.0, "ask": 51.0, "mid": 50.5},
    ]
    # Butterfly cost: 0.5*101 + 0.5*51 - 85 = 76 - 85 = -9 < 0 -> body 5850 must be removed
    kept, removed = feed.apply_convexity_guard(contracts)
    assert removed == 1
    assert [c["strike"] for c in kept] == [5800.0, 5900.0]


def test_closed_hours_spot_anchoring():
    snap_base = feed.generate_synthetic_chain("SPX", "synthetic_contango", seed=42)
    raw_exps = [
        {
            "expiration": e["expiration"],
            "root": e["root"],
            "settlement_type": e["settlement_type"],
            "t_tr": e["t_tr"],
            "t_cal": e["t_cal"],
            "contracts": [
                {
                    "symbol": c["symbol"],
                    "streamer_symbol": c["streamer_symbol"],
                    "expiration": c["expiration"],
                    "strike": c["strike"],
                    "option_type": c["option_type"],
                    "bid": c["bid"],
                    "ask": c["ask"],
                    "open_interest": c["open_interest"],
                }
                for c in e["contracts"]
            ],
        }
        for e in snap_base["expirations"]
    ]
    divergent_raw_spot = snap_base["spot"] * 1.006  # 0.6% divergence (> 0.25%)
    anchored = feed.build_chain_snapshot(
        symbol="SPX",
        source="LIVE",
        raw_spot=divergent_raw_spot,
        raw_expirations=raw_exps,
        rate=snap_base["rate"],
        rate_source="test",
        as_of_et=datetime.fromisoformat(snap_base["as_of"]),
        market_open=False,
        vol_stats=snap_base["vol_stats"],
    )
    assert anchored["spot_anchored"] is True
    assert abs(anchored["spot"] - snap_base["spot"]) < 5.0


def test_hv_volstats(tmp_path: Path):
    rng = np.random.default_rng(7)
    log_r = rng.normal(0.0, 0.01, size=25)
    closes = [100.0]
    for r_i in log_r:
        closes.append(closes[-1] * math.exp(float(r_i)))
    hv = volstats.compute_hv_from_closes(closes)
    expected_s = float(np.std(log_r[-20:], ddof=1))
    assert abs(hv[20] - expected_s * math.sqrt(252.0)) < 1e-9

    # < 21 closes -> HV_20 is None
    assert volstats.compute_hv_from_closes(closes[:20])[20] is None

    # Stale cache (> 1 trading day old) falls through
    t_old = datetime(2026, 5, 1, 16, 0, tzinfo=clock.ET)
    t_now = datetime(2026, 5, 6, 16, 0, tzinfo=clock.ET)
    cache_file = tmp_path / "closes_SPX.json"
    cache_file.write_text(
        json.dumps({"symbol": "SPX", "updated_at": t_old.isoformat(), "records": [{"date": "2026-05-01", "close": 5850.0}]}),
        encoding="utf-8",
    )
    assert volstats.load_fresh_closes_cache("SPX", t_now, cache_dir=tmp_path) is None


def test_snapshot_immutable():
    feed.clear_snapshot_cache()
    s1 = feed.generate_synthetic_chain("SPX", "synthetic_contango", seed=42)
    s2 = feed.get_cached_snapshot(s1["snapshot_id"])
    assert s2 is not None
    assert s1["snapshot_id"] == s2["snapshot_id"]
    assert s1["as_of"] == s2["as_of"]
    assert s1["expirations"][0]["dte_trading"] == s2["expirations"][0]["dte_trading"]


def test_bpr_stress_rust_numpy_parity():
    assert core_bridge.USING_RUST, "Expected Rust spx_core to be active"
    snap = feed.generate_synthetic_chain("SPX", "synthetic_contango", seed=42)
    e1 = snap["expirations"][2]
    e2 = snap["expirations"][5]
    contracts = e1["contracts"][:6] + e2["contracts"][:6]
    s0 = float(snap["spot"])
    rate = float(snap["rate"])
    f0 = np.array([float(c["forward"]) for c in contracts], dtype=np.float64)
    k = np.array([float(c["strike"]) for c in contracts], dtype=np.float64)
    tt = np.array([float(c["t_tr"]) for c in contracts], dtype=np.float64)
    tc = np.array([float(c["t_cal"]) for c in contracts], dtype=np.float64)
    iv0 = np.array([float(c["iv"]) for c in contracts], dtype=np.float64)
    carry = np.array([float(c.get("carry", rate)) for c in contracts], dtype=np.float64)
    eb = np.array([pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), +1, 0.25) for c in contracts], dtype=np.float64)
    es = np.array([pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), -1, 0.25) for c in contracts], dtype=np.float64)
    hs = np.array([0.5 * max(0.0, float(c["ask"]) - float(c["bid"])) for c in contracts], dtype=np.float64)
    ic = np.array([c["option_type"] == "C" for c in contracts], dtype=bool)
    _, g_stress = bpr.build_bpr_grids(s0, k.tolist())
    tau_e1_tr = float(e1["t_tr"])
    tau_e1_cal = float(e1["t_cal"])

    sp_rs, sm_rs = core_bridge.build_bpr_stress(
        f0, k, tt, tc, iv0, carry, eb, es, hs, ic, g_stress, bpr.STRESS_SHOCKS,
        s0, rate, tau_e1_tr, tau_e1_cal, 0.25, 1.50,
    )
    sp_np, sm_np = core_bridge.build_bpr_stress_numpy(
        f0, k, tt, tc, iv0, carry, eb, es, hs, ic, g_stress, bpr.STRESS_SHOCKS,
        s0, rate, tau_e1_tr, tau_e1_cal, 0.25, 1.50,
    )
    assert np.max(np.abs(sp_rs - sp_np)) < 1e-9
    assert np.max(np.abs(sm_rs - sm_np)) < 1e-9


def test_tau_h_cal_python_ts_parity(tmp_path: Path):
    snap = feed.generate_synthetic_chain("SPX", "synthetic_contango", seed=42)
    s0 = float(snap["spot"])
    r = float(snap["rate"])
    exps = snap["expirations"]
    e1 = exps[4]
    e2 = exps[8]
    c_short = e1["contracts"][len(e1["contracts"]) // 2]
    c_long = e2["contracts"][len(e2["contracts"]) // 2]
    h_days = 7.0
    tau_h_tr = h_days / clock.TRADING_DAYS_PER_YEAR
    tau_h_cal = tau_h_tr * (float(e1["t_cal"]) / max(float(e1["t_tr"]), 1e-9))
    exp_t_tr = [float(e["t_tr"]) for e in exps]
    exp_atm_iv = [float(e["atm_iv"]) for e in exps]

    # Backend scenario matrix evaluation at z=0, VOL_CORR (eta=0.0, beta_s=-0.8)
    ratio_map = {
        e["expiration"]: pricing.compute_two_way_atm_ratio(exp_t_tr, exp_atm_iv, float(e["t_tr"]), tau_h_tr)
        for e in exps
    }
    pair = [(c_short, -1), (c_long, 1)]
    f0 = np.array([float(c["forward"]) for c, _ in pair], dtype=np.float64)
    k = np.array([float(c["strike"]) for c, _ in pair], dtype=np.float64)
    tt = np.array([float(c["t_tr"]) for c, _ in pair], dtype=np.float64)
    tc = np.array([float(c["t_cal"]) for c, _ in pair], dtype=np.float64)
    iv0 = np.array([float(c["iv"]) * ratio_map[c["expiration"]] for c, _ in pair], dtype=np.float64)
    carry = np.array([float(c.get("carry", r)) for c, _ in pair], dtype=np.float64)
    skew = np.zeros(2, dtype=np.float64)
    eb = np.array([pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), +1, 0.25) for c, _ in pair], dtype=np.float64)
    es = np.array([pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), -1, 0.25) for c, _ in pair], dtype=np.float64)
    hs = np.array([0.5 * max(0.0, float(c["ask"]) - float(c["bid"])) for c, _ in pair], dtype=np.float64)
    ic = np.array([c["option_type"] == "C" for c, _ in pair], dtype=bool)
    pp, pm = core_bridge.build_scenario_matrices(
        f0, k, tt, tc, r, iv0, carry, skew, eb, es, hs, ic,
        s0, s0 * float(e1["atm_iv"]) * math.sqrt(tau_h_tr), tau_h_tr, tau_h_cal,
        np.array([0.0]), -0.8, 0.0, 0.03, 0.25, 1.50,
    )
    py_pnl = float(pm[0, 0, 1] + pp[1, 0, 1])

    ts_file = Path(__file__).resolve().parent.parent / "frontend" / "src" / "math" / "black76.ts"
    esbuild_bin = Path(__file__).resolve().parent.parent / "frontend" / "node_modules" / ".bin" / "esbuild"
    bundle_js = tmp_path / "black76_tau.mjs"
    subprocess.run([str(esbuild_bin), str(ts_file), "--bundle", "--format=esm", f"--outfile={bundle_js}"], check=True, capture_output=True, text=True)
    legs = [{**c, "qty": q} for c, q in pair]
    driver = tmp_path / "run_tau.mjs"
    driver.write_text(
        f"""
import * as m from {json.dumps(bundle_js.as_uri())};
const pt = m.evaluatePositionAtPoint({json.dumps(legs)}, {s0}, {s0}, {h_days}, {r}, {json.dumps(exp_t_tr)}, {json.dumps(exp_atm_iv)}, 'realistic', -0.8, 0.0, 0.0, 0.25, 0.25, 1.50);
console.log(JSON.stringify(pt));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(driver)], check=True, capture_output=True, text=True)
    ts_pnl = float(json.loads(proc.stdout)["pnl_usd"])
    assert abs(ts_pnl - py_pnl) <= 0.05, f"TS={ts_pnl:.4f} vs Py={py_pnl:.4f}"
