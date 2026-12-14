"""Desk-Grade Wide-Tent Generators + Fat-Tailed VRP-MILP Optimizer (SciPy HiGHS)."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from backend.pricing import (
    CONTRACT_MULT,
    black76_price_vec,
    build_skewed_student_t_weights,
    check_defined_risk,
    leg_round_trip_cost,
    project_forward_vec,
    project_leg_iv_vec,
    score_structure,
)


def _make_leg(contract: dict, qty: int) -> dict:
    return {
        "symbol": contract["symbol"],
        "streamer_symbol": contract.get("streamer_symbol", ""),
        "expiration": contract["expiration"],
        "dte": float(contract["dte"]),
        "strike": float(contract["strike"]),
        "option_type": contract["option_type"],
        "qty": int(qty),
        "bid": float(contract["bid"]),
        "ask": float(contract["ask"]),
        "mid": float(contract["mid"]),
        "entry_price": float(contract["mid"]),
        "iv": float(contract["iv"]),
        "iv_offset": 0.0,
        "forward": float(contract["forward"]),
        "exp_atm_iv": float(contract["exp_atm_iv"]),
        "delta": float(contract["delta"]),
        "gamma": float(contract["gamma"]),
        "theta": float(contract["theta"]),
        "vega": float(contract["vega"]),
        "weighted_vega": float(contract["weighted_vega"]),
        "volga": float(contract["volga"]),
        "open_interest": int(contract.get("open_interest", 0)),
        "enabled": True,
    }


def _signature(legs: Sequence[dict]) -> Tuple[Tuple[str, int], ...]:
    merged: Dict[str, int] = {}
    for l in legs:
        merged[l["symbol"]] = merged.get(l["symbol"], 0) + int(l["qty"])
    return tuple(sorted((k, v) for k, v in merged.items() if v != 0))


def _merge_legs(legs: Sequence[dict]) -> List[dict]:
    by_sym: Dict[str, dict] = {}
    for l in legs:
        sym = l["symbol"]
        if sym in by_sym:
            by_sym[sym]["qty"] += int(l["qty"])
        else:
            by_sym[sym] = dict(l)
    return [l for l in by_sym.values() if l["qty"] != 0]


def _pick_contract(
    exp_slice: dict,
    opt_type: str,
    target_strike: float,
    min_strike: Optional[float] = None,
    max_strike: Optional[float] = None,
) -> Optional[dict]:
    cands = [
        c for c in exp_slice["contracts"]
        if c["option_type"] == opt_type
        and (min_strike is None or float(c["strike"]) >= min_strike - 1e-6)
        and (max_strike is None or float(c["strike"]) <= max_strike + 1e-6)
    ]
    if not cands:
        return None
    return min(cands, key=lambda c: abs(float(c["strike"]) - target_strike))


def _select_expirations_for_search(exps: List[dict], hold_days: float) -> List[dict]:
    """Return expirations with dte >= hold_days first; fallback to all if too few."""
    eligible = [e for e in exps if float(e["dte"]) >= hold_days - 0.1]
    return eligible if len(eligible) >= 2 else exps


def _generate_desk_candidates(
    chain: dict,
    hold_days: float,
) -> List[Tuple[str, str, List[dict]]]:
    """Generate 5 desk-grade wide-tent structure families (4 to 8 legs, 2 to 3 expirations)."""
    exps = _select_expirations_for_search(chain["expirations"], hold_days)
    if len(exps) < 2:
        return []
    spot = float(chain["effective_spot"])
    candidates: List[Tuple[str, str, List[dict]]] = []

    # Choose representative front / mid / back slices so generation is fast & thorough
    front_exps = exps[: min(3, len(exps) - 1)]

    # 1. Double Diagonal (4 legs: short front strangle + long back OTM wings)
    for e1 in front_exps:
        d1 = float(e1["dte"])
        eff_h = min(hold_days, d1)
        sig1 = spot * float(e1["atm_iv"]) * math.sqrt(max(eff_h, 1.0) / 365.0)
        back_list = [e for e in exps if float(e["dte"]) >= d1 + 4.0][:4]
        for e2 in back_list:
            for a_in in (0.45, 0.75, 1.05):
                for wing_add in (0.20, 0.50, 0.85):
                    sp = _pick_contract(e1, "P", spot - a_in * sig1)
                    sc = _pick_contract(e1, "C", spot + a_in * sig1)
                    lp = _pick_contract(e2, "P", spot - (a_in + wing_add) * sig1)
                    lc = _pick_contract(e2, "C", spot + (a_in + wing_add) * sig1)
                    if not (sp and sc and lp and lc):
                        continue
                    legs = _merge_legs([_make_leg(sp, -1), _make_leg(sc, -1), _make_leg(lp, 1), _make_leg(lc, 1)])
                    if len(legs) == 4:
                        name = f"Double Diag {int(round(d1))}d/{int(round(e2['dte']))}d ({int(sp['strike'])}P/{int(sc['strike'])}C)"
                        candidates.append((name, "Double Diagonal", legs))

    # 2. Classic Flyagonal (5 legs: front Call BWB + Put Diagonal)
    for e1 in front_exps:
        d1 = float(e1["dte"])
        eff_h = min(hold_days, d1)
        sig1 = spot * float(e1["atm_iv"]) * math.sqrt(max(eff_h, 1.0) / 365.0)
        back_list = [e for e in exps if float(e["dte"]) >= d1 + 5.0][:3]
        for e2 in back_list:
            for k1_off in (-0.1, 0.15):
                for w1 in (0.70, 1.00):
                    for w2 in (1.05, 1.45):
                        c1 = _pick_contract(e1, "C", spot + k1_off * sig1)
                        if not c1:
                            continue
                        c2 = _pick_contract(e1, "C", float(c1["strike"]) + w1 * sig1, min_strike=float(c1["strike"]) + 1e-3)
                        if not c2:
                            continue
                        c3 = _pick_contract(e1, "C", float(c2["strike"]) + w2 * sig1, min_strike=float(c2["strike"]) + 1e-3)
                        sp = _pick_contract(e1, "P", spot - 0.65 * sig1)
                        lp = _pick_contract(e2, "P", spot - 1.05 * sig1)
                        if not (c3 and sp and lp):
                            continue
                        legs = _merge_legs([
                            _make_leg(c1, 1), _make_leg(c2, -2), _make_leg(c3, 1),
                            _make_leg(sp, -1), _make_leg(lp, 1),
                        ])
                        if len(legs) == 5:
                            name = f"Flyagonal {int(round(d1))}d/{int(round(e2['dte']))}d ({int(c2['strike'])}C BWB + {int(sp['strike'])}P Diag)"
                            candidates.append((name, "Classic Flyagonal", legs))

    # 3. True 8-Leg Flydagonal (front Iron Fly + outer non-overlapping Call & Put Diagonals)
    for e1 in front_exps:
        d1 = float(e1["dte"])
        eff_h = min(hold_days, d1)
        sig1 = spot * float(e1["atm_iv"]) * math.sqrt(max(eff_h, 1.0) / 365.0)
        back_list = [e for e in exps if float(e["dte"]) >= d1 + 5.0][:3]
        for e2 in back_list:
            for fly_w in (0.75, 1.05, 1.35):
                p_atm = _pick_contract(e1, "P", spot)
                c_atm = _pick_contract(e1, "C", spot)
                if not (p_atm and c_atm):
                    continue
                k_atm = float(p_atm["strike"])
                p_wing = _pick_contract(e1, "P", k_atm - fly_w * sig1, max_strike=k_atm - 1e-3)
                c_wing = _pick_contract(e1, "C", k_atm + fly_w * sig1, min_strike=k_atm + 1e-3)
                if not (p_wing and c_wing):
                    continue
                for out_gap in (0.35, 0.70):
                    p_out_s = _pick_contract(e1, "P", float(p_wing["strike"]) - out_gap * sig1, max_strike=float(p_wing["strike"]) - 1e-3)
                    c_out_s = _pick_contract(e1, "C", float(c_wing["strike"]) + out_gap * sig1, min_strike=float(c_wing["strike"]) + 1e-3)
                    if not (p_out_s and c_out_s):
                        continue
                    p_out_l = _pick_contract(e2, "P", float(p_out_s["strike"]) - 0.20 * sig1)
                    c_out_l = _pick_contract(e2, "C", float(c_out_s["strike"]) + 0.20 * sig1)
                    if not (p_out_l and c_out_l):
                        continue
                    legs = _merge_legs([
                        _make_leg(p_wing, 1), _make_leg(p_atm, -1),
                        _make_leg(c_atm, -1), _make_leg(c_wing, 1),
                        _make_leg(p_out_s, -1), _make_leg(p_out_l, 1),
                        _make_leg(c_out_s, -1), _make_leg(c_out_l, 1),
                    ])
                    if len(legs) == 8:
                        name = f"8-Leg Flydagonal {int(round(d1))}d/{int(round(e2['dte']))}d ({int(k_atm)} Fly + Wings)"
                        candidates.append((name, "8-Leg Flydagonal", legs))

    # 4 & 5: 3-Expiration Structures (T1 < T2 < T3)
    if len(exps) >= 3:
        triples: List[Tuple[dict, dict, dict]] = []
        for i in range(min(2, len(exps) - 2)):
            for j in range(i + 1, min(i + 4, len(exps) - 1)):
                for k in range(j + 1, min(j + 4, len(exps))):
                    triples.append((exps[i], exps[j], exps[k]))
        triples = triples[:8]

        for t1, t2, t3 in triples:
            d1, d2, d3 = float(t1["dte"]), float(t2["dte"]), float(t3["dte"])
            eff_h = min(hold_days, d1)
            sig1 = spot * float(t1["atm_iv"]) * math.sqrt(max(eff_h, 1.0) / 365.0)

            # 4. 3-Exp Iron Condor + Dual-Calendar (8 legs)
            for ic_in in (0.75, 1.05, 1.35):
                for ic_w in (0.65, 1.00):
                    p_short = _pick_contract(t1, "P", spot - ic_in * sig1)
                    c_short = _pick_contract(t1, "C", spot + ic_in * sig1)
                    if not (p_short and c_short):
                        continue
                    p_long = _pick_contract(t1, "P", float(p_short["strike"]) - ic_w * sig1, max_strike=float(p_short["strike"]) - 1e-3)
                    c_long = _pick_contract(t1, "C", float(c_short["strike"]) + ic_w * sig1, min_strike=float(c_short["strike"]) + 1e-3)
                    if not (p_long and c_long):
                        continue
                    for cal_off in (0.95, 1.30):
                        p_cal_t2 = _pick_contract(t2, "P", spot - cal_off * sig1)
                        c_cal_t2 = _pick_contract(t2, "C", spot + cal_off * sig1)
                        if not (p_cal_t2 and c_cal_t2):
                            continue
                        p_cal_t3 = _pick_contract(t3, "P", float(p_cal_t2["strike"]))
                        c_cal_t3 = _pick_contract(t3, "C", float(c_cal_t2["strike"]))
                        if not (p_cal_t3 and c_cal_t3):
                            continue
                        legs = _merge_legs([
                            _make_leg(p_long, 1), _make_leg(p_short, -1),
                            _make_leg(c_short, -1), _make_leg(c_long, 1),
                            _make_leg(p_cal_t2, -1), _make_leg(p_cal_t3, 1),
                            _make_leg(c_cal_t2, -1), _make_leg(c_cal_t3, 1),
                        ])
                        if len(legs) == 8:
                            name = f"3-Exp IC + Dual-Cal {int(round(d1))}/{int(round(d2))}/{int(round(d3))}d"
                            candidates.append((name, "3-Exp IC + Dual-Cal", legs))

            # 5. 3-Exp Split-Diagonal (4 legs: T1 short straddle/strangle + T2 Put wing + T3 Call wing)
            for a_in in (0.0, 0.55, 0.90):
                for wing_add in (0.25, 0.65):
                    sp = _pick_contract(t1, "P", spot - a_in * sig1)
                    sc = _pick_contract(t1, "C", spot + a_in * sig1)
                    lp = _pick_contract(t2, "P", spot - (a_in + wing_add) * sig1)
                    lc = _pick_contract(t3, "C", spot + (a_in + wing_add) * sig1)
                    if not (sp and sc and lp and lc):
                        continue
                    legs = _merge_legs([_make_leg(sp, -1), _make_leg(sc, -1), _make_leg(lp, 1), _make_leg(lc, 1)])
                    if len(legs) == 4:
                        name = f"3-Exp Split-Diag {int(round(d1))}/{int(round(d2))}/{int(round(d3))}d ({int(sp['strike'])}P/{int(sc['strike'])}C)"
                        candidates.append((name, "3-Exp Split-Diagonal", legs))

    return candidates


def _select_milp_contracts(chain: dict, hold_days: float) -> Tuple[List[dict], List[dict]]:
    """Select 3 well-spaced expirations (T1/T2/T3) and 36-48 liquid contracts in ±2.5σ."""
    exps = _select_expirations_for_search(chain["expirations"], hold_days)
    if len(exps) >= 3:
        t1 = exps[0]
        t3 = exps[-1]
        mid_target = 0.5 * (float(t1["dte"]) + float(t3["dte"]))
        t2 = min(exps[1:-1], key=lambda e: abs(float(e["dte"]) - mid_target))
        chosen_exps = [t1, t2, t3]
    else:
        chosen_exps = exps

    spot = float(chain["effective_spot"])
    front_dte = float(chosen_exps[0]["dte"])
    front_atm_iv = float(chosen_exps[0]["atm_iv"])
    eff_hold = min(max(hold_days, 1.0), front_dte)
    # ±2.5σ around spot based on front expiry / hold window (at least 10d horizon so wings are included)
    sig_band = spot * front_atm_iv * math.sqrt(max(eff_hold, front_dte) / 365.0)
    lo_k = spot - 2.5 * sig_band
    hi_k = spot + 2.5 * sig_band

    per_exp_target = 14 if len(chosen_exps) == 3 else 20  # 42 total across 3 exps (7 calls + 7 puts per exp)
    selected: List[dict] = []

    for e in chosen_exps:
        for opt_type in ("P", "C"):
            pool = [
                c for c in e["contracts"]
                if c["option_type"] == opt_type
                and lo_k <= float(c["strike"]) <= hi_k
                and (float(c["ask"]) - float(c["bid"])) / max(float(c["mid"]), 0.5) <= 0.30
            ]
            # Prefer OTM + ATM + 1 slight ITM strike for clean structure building
            if opt_type == "P":
                pool = [c for c in pool if float(c["strike"]) <= spot + 0.35 * sig_band]
            else:
                pool = [c for c in pool if float(c["strike"]) >= spot - 0.35 * sig_band]
            pool.sort(key=lambda c: float(c["strike"]))
            target_side = per_exp_target // 2
            if len(pool) > target_side:
                idxs = [round(i * (len(pool) - 1) / (target_side - 1)) for i in range(target_side)]
                pool = [pool[i] for i in sorted(set(idxs))]
            selected.extend(pool)

    return chosen_exps, selected


def _solve_vrp_milp_single(
    contracts: List[dict],
    chosen_exps: List[dict],
    S_0: float,
    r: float,
    carry_rate: float,
    hold_days: float,
    rv_iv_ratio: float,
    beta: float,
    max_capital: float,
    core_sd: float,
    core_min_roc: float,
    capital_penalty: float,
    time_limit: float,
    exclude_sigs: Optional[List[Dict[int, int]]] = None,
) -> Optional[List[dict]]:
    """Run one SciPy HiGHS MILP solve with exact two-way forward-variance & fat-tailed VRP."""
    m = len(contracts)
    if m < 4:
        return None

    front_dte = float(chosen_exps[0]["dte"])
    front_atm_iv = float(chosen_exps[0]["atm_iv"])
    eff_hold = min(max(hold_days, 0.25), front_dte)
    dt_yr = eff_hold / 365.0
    sigma_imp_h = max(front_atm_iv * math.sqrt(dt_yr), 1e-5)
    sigma_real = max(front_atm_iv * rv_iv_ratio, 0.02)
    F_0_dt = S_0 * math.exp(carry_rate * dt_yr)

    # Canonical ±4σ VRP distribution grid (121 points)
    z_vrp = np.linspace(-4.0, 4.0, 121)
    S_vrp = S_0 * np.exp(z_vrp * sigma_imp_h)
    w_vrp = build_skewed_student_t_weights(S_vrp, F_0_dt, sigma_real, dt_yr, df=5.0, skew=0.10)

    # Core zero-red grid across [-core_sd, +core_sd] (11 points)
    z_core = np.linspace(-core_sd, core_sd, 11)
    S_core = S_0 * np.exp(z_core * sigma_imp_h)

    # Front-expiry stress grid across [-3.8σ, +3.8σ] (15 points)
    S_stress = S_0 * np.exp(np.linspace(-3.8, 3.8, 15) * sigma_imp_h)
    # Simultaneous-expiry margin test spots (unique strikes + extreme tails)
    uniq_k = sorted({float(c["strike"]) for c in contracts})
    if len(uniq_k) > 16:
        idxs = [round(i * (len(uniq_k) - 1) / 15) for i in range(16)]
        uniq_k = [uniq_k[i] for i in sorted(set(idxs))]
    S_margin = np.array([0.01, S_0 * 0.55] + uniq_k + [S_0 * 1.45, S_0 * 2.2], dtype=float)

    # Precompute linear per-contract matrices
    ev_pos = np.zeros(m)
    ev_neg = np.zeros(m)
    debit_pos = np.zeros(m)
    debit_neg = np.zeros(m)
    core_pos = np.zeros((len(S_core), m))
    core_neg = np.zeros((len(S_core), m))
    iv_m3_pos = np.zeros(m)
    iv_m3_neg = np.zeros(m)
    iv_p3_pos = np.zeros(m)
    iv_p3_neg = np.zeros(m)
    stress_loss_pos = np.zeros((len(S_stress) * 2, m))
    stress_loss_neg = np.zeros((len(S_stress) * 2, m))
    margin_loss_pos = np.zeros((len(S_margin), m))
    margin_loss_neg = np.zeros((len(S_margin), m))
    deltas = np.zeros(m)
    volgas = np.zeros(m)

    spot_arr = np.array([S_0], dtype=float)
    for i, c in enumerate(contracts):
        dte_i = float(c["dte"])
        K_i = float(c["strike"])
        opt_t = c["option_type"]
        F_0_i = float(c["forward"])
        iv_i = float(c["iv"])
        exp_atm_i = float(c["exp_atm_iv"])
        mid_val = CONTRACT_MULT * float(c["mid"])
        cost_i = leg_round_trip_cost({"qty": 1, "bid": c["bid"], "ask": c["ask"]})
        T_rem_hold = max(dte_i - eff_hold, 0.0) / 365.0
        T_rem_front = max(dte_i - front_dte, 0.0) / 365.0

        # VRP grid values
        F_vrp = project_forward_vec(F_0_i, S_vrp, S_0, carry_rate, eff_hold, dte_i)
        iv_vrp = project_leg_iv_vec(iv_i, dte_i, front_dte, eff_hold, front_atm_iv, exp_atm_i, S_vrp, S_0, beta, 0.0, 0.0, False)
        val_vrp = CONTRACT_MULT * black76_price_vec(F_vrp, K_i, T_rem_hold, r, iv_vrp, opt_t)
        exp_val = float(np.dot(w_vrp, val_vrp))
        ev_pos[i] = (exp_val - mid_val) - cost_i
        ev_neg[i] = -(exp_val - mid_val) - cost_i

        debit_pos[i] = mid_val + cost_i
        debit_neg[i] = -mid_val + cost_i

        # Core zero-red grid
        F_core = project_forward_vec(F_0_i, S_core, S_0, carry_rate, eff_hold, dte_i)
        iv_core = project_leg_iv_vec(iv_i, dte_i, front_dte, eff_hold, front_atm_iv, exp_atm_i, S_core, S_0, beta, 0.0, 0.0, False)
        val_core = CONTRACT_MULT * black76_price_vec(F_core, K_i, T_rem_hold, r, iv_core, opt_t)
        core_pos[:, i] = (val_core - mid_val) - cost_i
        core_neg[:, i] = -(val_core - mid_val) - cost_i

        # Dual-IV Survival (-3% and +3% at S_0)
        F_s0 = project_forward_vec(F_0_i, spot_arr, S_0, carry_rate, eff_hold, dte_i)
        iv_m3 = project_leg_iv_vec(iv_i, dte_i, front_dte, eff_hold, front_atm_iv, exp_atm_i, spot_arr, S_0, beta, -0.03, 0.0, False)
        iv_p3 = project_leg_iv_vec(iv_i, dte_i, front_dte, eff_hold, front_atm_iv, exp_atm_i, spot_arr, S_0, beta, +0.03, 0.0, False)
        v_m3 = float(CONTRACT_MULT * black76_price_vec(F_s0, K_i, T_rem_hold, r, iv_m3, opt_t)[0])
        v_p3 = float(CONTRACT_MULT * black76_price_vec(F_s0, K_i, T_rem_hold, r, iv_p3, opt_t)[0])
        iv_m3_pos[i] = (v_m3 - mid_val) - cost_i
        iv_m3_neg[i] = -(v_m3 - mid_val) - cost_i
        iv_p3_pos[i] = (v_p3 - mid_val) - cost_i
        iv_p3_neg[i] = -(v_p3 - mid_val) - cost_i

        # Front-expiry stress losses (0% IV and -5% IV)
        F_st = project_forward_vec(F_0_i, S_stress, S_0, carry_rate, front_dte, dte_i)
        for s_idx, iv_sh in enumerate((0.0, -0.05)):
            iv_st = project_leg_iv_vec(iv_i, dte_i, front_dte, front_dte, front_atm_iv, exp_atm_i, S_stress, S_0, beta, iv_sh, 0.0, False)
            val_st = CONTRACT_MULT * black76_price_vec(F_st, K_i, T_rem_front, r, iv_st, opt_t)
            sl = slice(s_idx * len(S_stress), (s_idx + 1) * len(S_stress))
            stress_loss_pos[sl, i] = mid_val + cost_i - val_st
            stress_loss_neg[sl, i] = -mid_val + cost_i + val_st

        # Simultaneous-expiry margin losses
        intr_m = CONTRACT_MULT * (np.maximum(S_margin - K_i, 0.0) if opt_t == "C" else np.maximum(K_i - S_margin, 0.0))
        margin_loss_pos[:, i] = mid_val + cost_i - intr_m
        margin_loss_neg[:, i] = -mid_val + cost_i + intr_m

        deltas[i] = CONTRACT_MULT * float(c["delta"])
        volgas[i] = CONTRACT_MULT * float(c["volga"])

    # Variables: [q_pos (m), q_neg (m), b_pos (m), b_neg (m), C_cap (1)]
    n_vars = 4 * m + 1
    idx_cap = 4 * m
    cap_ub = float(max_capital) if max_capital > 0.0 else max(15.0 * S_0, 40000.0)

    c_obj = np.zeros(n_vars)
    c_obj[0:m] = -ev_pos
    c_obj[m:2 * m] = -ev_neg
    c_obj[idx_cap] = capital_penalty

    integrality = np.ones(n_vars, dtype=int)
    integrality[idx_cap] = 0  # C_cap is continuous

    lb_v = np.zeros(n_vars)
    ub_v = np.zeros(n_vars)
    ub_v[0:2 * m] = 2.0
    ub_v[2 * m:4 * m] = 1.0
    lb_v[idx_cap] = 250.0
    ub_v[idx_cap] = cap_ub

    rows: List[np.ndarray] = []
    lhs_list: List[float] = []
    rhs_list: List[float] = []

    def _add_row(vec: np.ndarray, lo: float, hi: float):
        rows.append(vec)
        lhs_list.append(lo)
        rhs_list.append(hi)

    # 1. Linking q_pos/q_neg with b_pos/b_neg and mutual exclusion
    for i in range(m):
        v1 = np.zeros(n_vars); v1[i] = 1.0; v1[2 * m + i] = -2.0
        _add_row(v1, -np.inf, 0.0)
        v2 = np.zeros(n_vars); v2[i] = -1.0; v2[2 * m + i] = 1.0
        _add_row(v2, -np.inf, 0.0)
        v3 = np.zeros(n_vars); v3[m + i] = 1.0; v3[3 * m + i] = -2.0
        _add_row(v3, -np.inf, 0.0)
        v4 = np.zeros(n_vars); v4[m + i] = -1.0; v4[3 * m + i] = 1.0
        _add_row(v4, -np.inf, 0.0)
        v5 = np.zeros(n_vars); v5[2 * m + i] = 1.0; v5[3 * m + i] = 1.0
        _add_row(v5, -np.inf, 1.0)

    # 2. Active legs in [4, 8]
    v_legs = np.zeros(n_vars)
    v_legs[2 * m:4 * m] = 1.0
    _add_row(v_legs, 4.0, 8.0)

    # 3. Cumulative per-expiration defined risk (cum_C >= 0, cum_P >= 0)
    exp_dtes = sorted({float(e["dte"]) for e in chosen_exps})
    for ed in exp_dtes:
        vc = np.zeros(n_vars)
        vp = np.zeros(n_vars)
        for i, c in enumerate(contracts):
            if float(c["dte"]) >= ed - 1e-6:
                if c["option_type"] == "C":
                    vc[i] = 1.0; vc[m + i] = -1.0
                else:
                    vp[i] = 1.0; vp[m + i] = -1.0
        _add_row(vc, 0.0, np.inf)
        _add_row(vp, 0.0, np.inf)

    # 4. Delta neutral: |net_delta| <= 6 share-equivalents
    vd = np.zeros(n_vars)
    vd[0:m] = deltas
    vd[m:2 * m] = -deltas
    _add_row(vd, -6.0, 6.0)

    # 5. Net Volga >= 0 (favorable vol convexity)
    vv = np.zeros(n_vars)
    vv[0:m] = volgas
    vv[m:2 * m] = -volgas
    _add_row(vv, 0.0, np.inf)

    # 6. Capital upper bound constraints
    v_deb = np.zeros(n_vars)
    v_deb[0:m] = debit_pos; v_deb[m:2 * m] = debit_neg; v_deb[idx_cap] = -1.0
    _add_row(v_deb, -np.inf, 0.0)

    for k_row in range(stress_loss_pos.shape[0]):
        vs = np.zeros(n_vars)
        vs[0:m] = stress_loss_pos[k_row]; vs[m:2 * m] = stress_loss_neg[k_row]; vs[idx_cap] = -1.0
        _add_row(vs, -np.inf, 0.0)

    for k_row in range(margin_loss_pos.shape[0]):
        vm = np.zeros(n_vars)
        vm[0:m] = margin_loss_pos[k_row]; vm[m:2 * m] = margin_loss_neg[k_row]; vm[idx_cap] = -1.0
        _add_row(vm, -np.inf, 0.0)

    # 7. Zero-Red Core: PnL >= +core_min_roc * C_cap across ±core_sd
    for k_row in range(core_pos.shape[0]):
        vc_row = np.zeros(n_vars)
        vc_row[0:m] = core_pos[k_row]; vc_row[m:2 * m] = core_neg[k_row]; vc_row[idx_cap] = -core_min_roc
        _add_row(vc_row, 0.0, np.inf)

    # 8. Dual-IV Survival: PnL(ATM) > 0 at BOTH -3% IV and +3% IV
    v_im3 = np.zeros(n_vars)
    v_im3[0:m] = iv_m3_pos; v_im3[m:2 * m] = iv_m3_neg; v_im3[idx_cap] = -0.001
    _add_row(v_im3, 1.0, np.inf)

    v_ip3 = np.zeros(n_vars)
    v_ip3[0:m] = iv_p3_pos; v_ip3[m:2 * m] = iv_p3_neg; v_ip3[idx_cap] = -0.001
    _add_row(v_ip3, 1.0, np.inf)

    # 9. Optional no-good cuts to diversify multiple MILP solutions
    if exclude_sigs:
        for sig_map in exclude_sigs:
            v_cut = np.zeros(n_vars)
            active_cnt = 0
            for idx_i, sgn in sig_map.items():
                if sgn > 0:
                    v_cut[2 * m + idx_i] = 1.0
                else:
                    v_cut[3 * m + idx_i] = 1.0
                active_cnt += 1
            if active_cnt >= 2:
                _add_row(v_cut, -np.inf, float(active_cnt - 2))

    A = np.vstack(rows)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb_v, ub_v),
        constraints=LinearConstraint(A, np.array(lhs_list), np.array(rhs_list)),
        options={"time_limit": max(0.3, time_limit), "mip_rel_gap": 0.03},
    )
    if res.x is None:
        return None

    x = res.x
    legs: List[dict] = []
    for i, c in enumerate(contracts):
        qp = int(round(x[i]))
        qn = int(round(x[m + i]))
        qty = qp - qn
        if qty != 0:
            legs.append(_make_leg(c, qty))
    if not (4 <= len(legs) <= 8) or not check_defined_risk(legs):
        return None
    return legs


def run_vrp_milp(
    chain: dict,
    hold_days: float,
    rv_iv_ratio: float,
    beta: float,
    max_capital: float = 0.0,
    total_time_budget: float = 3.5,
) -> List[Tuple[str, str, List[dict]]]:
    """Run Bug-Free Fat-Tailed VRP-MILP (SciPy HiGHS) within 3.5s budget."""
    t0 = time.monotonic()
    chosen_exps, contracts = _select_milp_contracts(chain, hold_days)
    if len(contracts) < 4:
        return []

    S_0 = float(chain["effective_spot"])
    r = float(chain["risk_free_rate"])
    carry_rate = float(chain["carry_rate"])
    results: List[Tuple[str, str, List[dict]]] = []
    exclude_sigs: List[Dict[int, int]] = []
    sym_to_idx = {c["symbol"]: i for i, c in enumerate(contracts)}

    # Primary strict solve (±1.3σ Zero-Red Core, +0.5% capital floor)
    variants = [
        ("VRP-MILP Optimal (±1.3σ Core)", 1.30, 0.005, 0.012),
        ("VRP-MILP High-ROC (±1.3σ Core)", 1.30, 0.005, 0.035),
    ]
    for label, core_sd, min_roc, cap_pen in variants:
        rem = total_time_budget - (time.monotonic() - t0)
        if rem < 0.45:
            break
        legs = _solve_vrp_milp_single(
            contracts, chosen_exps, S_0, r, carry_rate, hold_days,
            rv_iv_ratio, beta, max_capital, core_sd, min_roc, cap_pen,
            time_limit=min(rem, 2.0), exclude_sigs=exclude_sigs,
        )
        if legs:
            results.append((label, "VRP-MILP", legs))
            sig_map = {sym_to_idx[l["symbol"]]: (1 if l["qty"] > 0 else -1) for l in legs if l["symbol"] in sym_to_idx}
            exclude_sigs.append(sig_map)

    # Graceful fallback if strict ±1.3σ was infeasible on an extreme/costly chain
    if not results:
        rem = total_time_budget - (time.monotonic() - t0)
        if rem >= 0.4:
            legs = _solve_vrp_milp_single(
                contracts, chosen_exps, S_0, r, carry_rate, hold_days,
                rv_iv_ratio, beta, max_capital, 0.90, 0.002, 0.004,
                time_limit=rem,
            )
            if legs:
                results.append(("VRP-MILP Adaptive (±0.9σ Core)", "VRP-MILP", legs))

    return results


def _objective_score(item: dict, objective: str) -> float:
    m = item["metrics"]
    if objective == "buffer":
        return m["sym_buf_sd"] * 100.0 + m["roc_pct"] * 2.0 + (0.01 * m["vrp_ev"])
    if objective == "ev_roc":
        return m["roc_pct"] * 20.0 + m["vrp_ev"] * 0.15 + m["sym_buf_sd"] * 5.0
    if objective == "vol_resilient":
        worst_iv = min(m["atm_pnl_iv_m3"], m["atm_pnl_iv_0"], m["atm_pnl_iv_p3"])
        return (100.0 * worst_iv / max(m["capital"], 100.0)) * 30.0 + m["sym_buf_sd"] * 12.0 + m["roc_pct"] * 4.0
    # Default: Best Balanced (Wide Tent + EV)
    worst_iv_roc = 100.0 * min(m["atm_pnl_iv_m3"], m["atm_pnl_iv_p3"]) / max(m["capital"], 100.0)
    return (
        min(m["sym_buf_sd"], 2.5) * 18.0
        + min(m["roc_pct"], 15.0) * 5.5
        + m["win_prob"] * 0.25
        + max(worst_iv_roc, -5.0) * 4.0
    )


def scan_structures(
    chain: dict,
    hold_days: float = 7.0,
    rv_iv_ratio: float = 0.80,
    beta: float = -0.8,
    max_capital: float = 0.0,
    engine: str = "all",
    objective: str = "balanced",
    max_results: int = 30,
) -> List[dict]:
    """Run desk generators and/or VRP-MILP, enforce zero naked legs, deduplicate, score & rank."""
    S_0 = float(chain["effective_spot"])
    r = float(chain["risk_free_rate"])
    carry_rate = float(chain["carry_rate"])
    divs = chain.get("discrete_dividends", [])

    raw_candidates: List[Tuple[str, str, List[dict]]] = []
    eng = engine.lower().strip()
    if eng in ("all", "desk", "desk_structures"):
        raw_candidates.extend(_generate_desk_candidates(chain, hold_days))
    if eng in ("all", "milp", "vrp_milp"):
        raw_candidates.extend(run_vrp_milp(chain, hold_days, rv_iv_ratio, beta, max_capital=max_capital))

    # Deduplicate by exact (symbol, qty) signature & strictly reject any non-defined-risk structure
    seen = set()
    scored: List[dict] = []
    for name, family, legs in raw_candidates:
        if not check_defined_risk(legs):
            continue
        sig = _signature(legs)
        if not sig or sig in seen:
            continue
        seen.add(sig)

        front_dte = min(float(l["dte"]) for l in legs)
        front_atm_iv = min(legs, key=lambda l: float(l["dte"]))["exp_atm_iv"]
        metrics = score_structure(
            legs=legs,
            S_0=S_0,
            r=r,
            carry_rate=carry_rate,
            front_dte=front_dte,
            front_atm_iv=float(front_atm_iv),
            hold_days=hold_days,
            rv_iv_ratio=rv_iv_ratio,
            beta=beta,
            discrete_dividends=divs,
        )
        if not metrics["checks"]["defined_risk"]:
            continue
        if max_capital > 0.0 and metrics["capital"] > max_capital:
            continue

        scored.append({
            "id": f"{family.lower().replace(' ', '_')}_{len(scored) + 1}",
            "name": name,
            "family": family,
            "legs": sorted(legs, key=lambda l: (float(l["dte"]), l["option_type"], float(l["strike"]))),
            "metrics": metrics,
        })

    # Rank: PASS first, then WARN, then FAIL; within tier sort by selected objective
    badge_rank = {"PASS": 0, "WARN": 1, "FAIL": 2}
    scored.sort(key=lambda item: (badge_rank.get(item["metrics"]["badge"], 3), -_objective_score(item, objective)))

    # Keep top results with family diversity so every strong family surfaces cleanly
    selected: List[dict] = []
    fam_counts: Dict[str, int] = {}
    for item in scored:
        fam = item["family"]
        cap_per_fam = 8 if fam == "VRP-MILP" else 6
        if fam_counts.get(fam, 0) >= cap_per_fam:
            continue
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        selected.append(item)
        if len(selected) >= max_results:
            break
    return selected
