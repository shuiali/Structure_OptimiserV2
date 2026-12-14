"""4 Fast Sanity Checks for Zero-Mirage Math, Defined Risk, OptionStrat Parity & SPX Scan."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from backend.feed import build_custom_synthetic_chain, generate_synthetic_chain
from backend.optimizers import _make_leg, scan_structures
from backend.pricing import check_defined_risk, compute_rn_ev, evaluate_legs_pnl_grid

ROOT = Path(__file__).resolve().parent.parent


def _pick_atm_leg(exp_slice: dict, spot: float, opt_type: str, qty: int) -> dict:
    c = min(
        (x for x in exp_slice["contracts"] if x["option_type"] == opt_type),
        key=lambda x: abs(float(x["strike"]) - spot),
    )
    return _make_leg(c, qty)


def test_1_zero_contango_and_backwardation_mirage():
    """Zero Contango/Backwardation Mirage: discounted RN EV within ±$1.00 of $0.00."""
    spot = 5850.0
    # Steep Contango (10d=16%, 20d=24%, 35d=22%) & Backwardation (10d=28%, 20d=20%, 35d=18%)
    regimes = [
        ("contango", [(10.0, 0.16), (20.0, 0.24), (35.0, 0.22)]),
        ("backwardation", [(10.0, 0.28), (20.0, 0.20), (35.0, 0.18)]),
    ]
    for name, exp_specs in regimes:
        chain = build_custom_synthetic_chain(
            symbol="SPX",
            spot=spot,
            exp_specs=exp_specs,
            skew_slope=0.0,
            skew_curve=0.0,
            spread_bps=0.0,
            source=f"SYNTHETIC_{name.upper()}",
        )
        e10, e20, e35 = chain["expirations"]
        s0 = chain["effective_spot"]
        r = chain["risk_free_rate"]
        carry = chain["carry_rate"]

        # Test ATM 10d/20d calendar, ATM 10d/35d calendar, and 3-exp double calendar at hold_days=7
        cal_10_20 = [_pick_atm_leg(e10, s0, "C", -1), _pick_atm_leg(e20, s0, "C", +1)]
        cal_10_35 = [_pick_atm_leg(e10, s0, "P", -1), _pick_atm_leg(e35, s0, "P", +1)]
        dbl_cal = cal_10_20 + cal_10_35

        for legs in (cal_10_20, cal_10_35, dbl_cal):
            rn_ev = compute_rn_ev(
                legs=legs,
                S_0=s0,
                r=r,
                carry_rate=carry,
                front_dte=e10["dte"],
                front_atm_iv=e10["atm_iv"],
                hold_days=7.0,
            )
            assert abs(rn_ev) <= 1.00, f"{name} mirage detected: discounted RN EV = ${rn_ev:.2f}"


def test_2_zero_naked_legs():
    """100% of returned structures (including MILP) have cum_C >= 0 and cum_P >= 0 at every expiration."""
    chain = generate_synthetic_chain("SPX", regime="contango", min_dte=7, max_dte=45)
    e0, e1 = chain["expirations"][0], chain["expirations"][1]
    s0 = chain["effective_spot"]

    # Negative test: reverse calendar MUST be rejected
    reverse_cal = [_pick_atm_leg(e0, s0, "C", +1), _pick_atm_leg(e1, s0, "C", -1)]
    assert not check_defined_risk(reverse_cal), "Reverse calendar must fail defined-risk check"

    # Full scan (desk + MILP)
    results = scan_structures(chain, hold_days=7.0, rv_iv_ratio=0.80, beta=-0.8, engine="all")
    assert len(results) > 0, "Scanner should return structures"

    for item in results:
        legs = item["legs"]
        exps = sorted({float(l["dte"]) for l in legs})
        for e in exps:
            cum_c = sum(int(l["qty"]) for l in legs if float(l["dte"]) >= e - 1e-9 and l["option_type"] == "C")
            cum_p = sum(int(l["qty"]) for l in legs if float(l["dte"]) >= e - 1e-9 and l["option_type"] == "P")
            assert cum_c >= 0, f"{item['name']} has naked short call ({cum_c}) at dte={e}"
            assert cum_p >= 0, f"{item['name']} has naked short put ({cum_p}) at dte={e}"


def test_3_optionstrat_parity_and_py_vs_ts():
    """OptionStrat mode at T+0 & S=spot equals $0.00 ± $0.01 and Python matches TypeScript within $0.05."""
    chain = generate_synthetic_chain("SPX", regime="contango", min_dte=7, max_dte=45)
    results = scan_structures(chain, hold_days=7.0, rv_iv_ratio=0.80, beta=-0.8, engine="desk")
    assert len(results) > 0
    struct = results[0]
    legs = struct["legs"]
    s0 = chain["effective_spot"]
    r = chain["risk_free_rate"]
    carry = chain["carry_rate"]
    front_dte = min(float(l["dte"]) for l in legs)
    front_atm_iv = min(legs, key=lambda l: float(l["dte"]))["exp_atm_iv"]

    # 1. OptionStrat Mode at T+0 & S = spot MUST equal $0.00 ± $0.01
    t0_pnl = float(
        evaluate_legs_pnl_grid(
            legs, np.array([s0]), s0, r, carry, front_dte, front_atm_iv,
            days_forward=0.0, beta=0.0, global_iv_offset=0.0, optionstrat_mode=True, include_costs=False,
        )[0]
    )
    assert abs(t0_pnl) <= 0.01, f"OptionStrat T+0 at spot was ${t0_pnl:.4f}, expected $0.00 ± $0.01"

    # 2. Python vs TypeScript exact parity across scenarios (OptionStrat & Realistic modes)
    test_spots = [s0 * 0.96, s0, s0 * 1.04]
    scenarios = [
        {"daysForward": 0.0, "optionstratMode": True, "beta": 0.0, "globalIvOffset": 0.0},
        {"daysForward": 5.0, "optionstratMode": True, "beta": 0.0, "globalIvOffset": 0.0},
        {"daysForward": 5.0, "optionstratMode": False, "beta": -0.8, "globalIvOffset": -0.03},
        {"daysForward": 5.0, "optionstratMode": False, "beta": -0.8, "globalIvOffset": 0.03},
    ]

    ts_file = ROOT / "frontend" / "src" / "math" / "black76.ts"
    payload = {
        "legs": legs,
        "S0": s0,
        "r": r,
        "carryRate": carry,
        "frontDte": front_dte,
        "frontAtmIv": front_atm_iv,
        "testSpots": test_spots,
        "scenarios": scenarios,
    }
    js_driver = (
        f"import {{ evaluatePnlOnly }} from {json.dumps(ts_file.as_uri())};\n"
        "const d = JSON.parse(process.argv[1]);\n"
        "const out = d.scenarios.map(sc => d.testSpots.map(sp => "
        "evaluatePnlOnly(d.legs, sp, d.S0, d.r, d.carryRate, d.frontDte, d.frontAtmIv, "
        "sc.daysForward, sc.beta, sc.globalIvOffset, sc.optionstratMode)));\n"
        "console.log(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_driver, json.dumps(payload)],
        capture_output=True,
        text=True,
        check=True,
    )
    ts_results = json.loads(proc.stdout.strip())

    for sc_idx, sc in enumerate(scenarios):
        py_vals = evaluate_legs_pnl_grid(
            legs, np.array(test_spots, dtype=float), s0, r, carry, front_dte, front_atm_iv,
            days_forward=sc["daysForward"],
            beta=sc["beta"],
            global_iv_offset=sc["globalIvOffset"],
            optionstrat_mode=sc["optionstratMode"],
            include_costs=not sc["optionstratMode"],
        )
        for sp_idx, sp in enumerate(test_spots):
            diff = abs(float(py_vals[sp_idx]) - float(ts_results[sc_idx][sp_idx]))
            assert diff <= 0.05, (
                f"Python vs TS mismatch at sc={sc}, S={sp:.1f}: "
                f"py={py_vals[sp_idx]:.4f}, ts={ts_results[sc_idx][sp_idx]:.4f}, diff=${diff:.4f}"
            )


def test_4_live_ready_spx_pass_check():
    """On normal contango SPX (rv_iv_ratio=0.80), >= 3 core families cleanly receive PASS."""
    chain = generate_synthetic_chain("SPX", regime="contango", min_dte=7, max_dte=45)
    results = scan_structures(chain, hold_days=7.0, rv_iv_ratio=0.80, beta=-0.8, engine="all")
    passed = [s for s in results if s["metrics"]["badge"] == "PASS"]
    assert len(passed) >= 3, f"Expected >= 3 PASS structures, got {len(passed)}"

    passed_families = {s["family"] for s in passed}
    assert "3-Exp IC + Dual-Cal" in passed_families, f"Missing 3-Exp IC + Dual-Cal PASS ({passed_families})"
    assert "VRP-MILP" in passed_families, f"Missing VRP-MILP PASS ({passed_families})"
    assert passed_families.intersection({"Double Diagonal", "8-Leg Flydagonal", "Classic Flyagonal"}), (
        f"Missing Double Diag / Flydagonal PASS ({passed_families})"
    )

    for s in passed:
        m = s["metrics"]
        assert m["sym_buf_sd"] >= 0.8, f"{s['name']} sym_buf_sd={m['sym_buf_sd']} < 0.8"
        assert m["atm_pnl_iv_m3"] > 0.0, f"{s['name']} failed -3% IV survival ({m['atm_pnl_iv_m3']})"
        assert m["atm_pnl_iv_p3"] > 0.0, f"{s['name']} failed +3% IV survival ({m['atm_pnl_iv_p3']})"
