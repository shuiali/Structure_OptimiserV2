"""Zero-Mirage Dual-Clock Black-76 Pricing, Forward/Dividend Calibration & Variance Conservation."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend import core_bridge

CONTRACT_MULT = 100.0
FEE_PER_CONTRACT_SIDE = 1.50
PHI_MILP_ENTRY = 0.75
PHI_MILP_EXIT = 0.50
PHI_UI = 0.25


def exec_price(
    bid: float,
    ask: float,
    mid: Optional[float],
    side: int | str,
    phi: float,
) -> float:
    """Slippage-adjusted execution price for buying (+1/'buy') or selling (-1/'sell')."""
    m = 0.5 * (bid + ask) if mid is None else float(mid)
    hs = 0.5 * max(0.0, ask - bid)
    is_buy = (side == 1) or (isinstance(side, str) and side.lower() in ("buy", "b", "+1"))
    return m + phi * hs if is_buy else m - phi * hs


def iv_calendar_equivalent(iv_tr: float, t_tr: float, t_cal: float) -> float:
    """Convert trading-time IV to calendar-time equivalent for broker UI display."""
    if t_cal <= 1e-12 or t_tr <= 0.0:
        return float(iv_tr)
    return float(iv_tr) * math.sqrt(t_tr / t_cal)


def compute_rolling_sigma(spot: float, iv_atm: float, t_tr_years: float) -> float:
    """1-sigma spot move in dollars on the trading-time clock."""
    return float(spot) * float(iv_atm) * math.sqrt(max(float(t_tr_years), 0.0))


def _interp_total_var(
    exp_t_tr: Sequence[float],
    exp_atm_iv: Sequence[float],
    t_query: float,
) -> float:
    """Piecewise-linear total ATM variance v(T) = iv^2 * T anchored at (0, 0)."""
    if t_query <= 0.0 or len(exp_t_tr) == 0:
        return 0.0
    pairs = sorted(zip(exp_t_tr, exp_atm_iv), key=lambda x: x[0])
    ts = [0.0] + [float(t) for t, _ in pairs]
    vs = [0.0] + [float(iv) * float(iv) * float(t) for t, iv in pairs]
    if t_query <= ts[-1]:
        return float(np.interp(t_query, ts, vs))
    # Extrapolate flat forward variance beyond last expiry
    last_iv = float(pairs[-1][1])
    return vs[-1] + last_iv * last_iv * (t_query - ts[-1])


def compute_two_way_atm_ratio(
    exp_t_tr: Sequence[float],
    exp_atm_iv: Sequence[float],
    target_t_tr: float,
    tau_h_tr: float,
) -> float:
    """Two-way ATM forward-variance conservation across contango and backwardation."""
    if tau_h_tr <= 1e-12 or target_t_tr <= tau_h_tr + 1e-9 or not exp_t_tr:
        return 1.0
    v_target = _interp_total_var(exp_t_tr, exp_atm_iv, target_t_tr)
    v_h = _interp_total_var(exp_t_tr, exp_atm_iv, tau_h_tr)
    dt_rem = target_t_tr - tau_h_tr
    v_fwd = max(v_target - v_h, (0.04 * 0.04) * dt_rem)
    iv_0 = math.sqrt(max(v_target, 1e-12) / target_t_tr)
    iv_fwd = math.sqrt(v_fwd / dt_rem)
    ratio = iv_fwd / max(iv_0, 1e-6)
    return max(0.50, min(2.00, ratio))


def compute_local_skew_slopes(contracts: List[dict]) -> None:
    """Compute dIV/d(ln K) per (expiration, option_type), clamped to [-3.0, 3.0]."""
    groups: Dict[Tuple[str, str], List[dict]] = {}
    for c in contracts:
        groups.setdefault((c["expiration"], c["option_type"]), []).append(c)

    for grp in groups.values():
        grp.sort(key=lambda x: float(x["strike"]))
        n = len(grp)
        if n == 1:
            grp[0]["skew_slope"] = 0.0
            continue
        for i in range(n):
            i_lo = max(0, i - 1)
            i_hi = min(n - 1, i + 1)
            k_lo = float(grp[i_lo]["strike"])
            k_hi = float(grp[i_hi]["strike"])
            iv_lo = float(grp[i_lo]["iv"])
            iv_hi = float(grp[i_hi]["iv"])
            d_lnk = math.log(max(k_hi, 1e-9) / max(k_lo, 1e-9))
            slope = (iv_hi - iv_lo) / d_lnk if abs(d_lnk) > 1e-9 else 0.0
            grp[i]["skew_slope"] = max(-3.0, min(3.0, slope))


def _extract_atm_forward(contracts: List[dict], spot: float, t_cal: float, rate: float) -> float:
    """Median of K + (C_mid - P_mid) * exp(r * T_cal) over 3 closest ATM paired strikes."""
    calls: Dict[float, float] = {}
    puts: Dict[float, float] = {}
    for c in contracts:
        k = float(c["strike"])
        m = float(c["mid"])
        if c["option_type"] == "C":
            calls[k] = m
        else:
            puts[k] = m
    paired = sorted(set(calls.keys()) & set(puts.keys()), key=lambda k: abs(k - spot))[:3]
    if not paired:
        return spot * math.exp(rate * t_cal)
    df_inv = math.exp(rate * max(t_cal, 0.0))
    fwds = [k + (calls[k] - puts[k]) * df_inv for k in paired]
    return float(np.median(fwds))


def calibrate_forwards_and_carry(
    expirations: List[dict],
    spot: float,
    rate: float,
) -> Tuple[List[dict], List[dict]]:
    """Calibrate implied forwards, persistent discrete ex-divs, carry, IV, and 7 Greeks."""
    exps_sorted = sorted(expirations, key=lambda e: (e["t_cal"], e["expiration"]))
    for e in exps_sorted:
        t_cal = float(e["t_cal"])
        e["forward"] = _extract_atm_forward(e["contracts"], spot, t_cal, rate)

    # Persistent discrete ex-dividend detection
    discrete_divs: List[dict] = []
    thresh = max(0.35, 0.0015 * spot)
    n_exp = len(exps_sorted)
    cum_div = 0.0
    for idx in range(n_exp):
        if idx < n_exp - 1:
            e0 = exps_sorted[idx]
            e1 = exps_sorted[idx + 1]
            dt_01 = max(0.0, float(e1["t_cal"]) - float(e0["t_cal"]))
            df_drop = float(e1["forward"]) - float(e0["forward"]) * math.exp(rate * dt_01)
            if df_drop < -thresh:
                persists = True
                if idx + 2 < n_exp:
                    e2 = exps_sorted[idx + 2]
                    dt_02 = max(0.0, float(e2["t_cal"]) - float(e0["t_cal"]))
                    drop_02 = float(e2["forward"]) - float(e0["forward"]) * math.exp(rate * dt_02)
                    persists = drop_02 < -0.5 * thresh
                if persists:
                    amt = -df_drop
                    cum_div += amt
                    discrete_divs.append({
                        "after_expiration": e0["expiration"],
                        "before_expiration": e1["expiration"],
                        "amount": round(amt, 4),
                    })
        e_cur = exps_sorted[idx]
        t_c = max(float(e_cur["t_cal"]), 1e-6)
        adj_fwd = max(float(e_cur["forward"]) + cum_div, 1e-6)
        raw_carry = math.log(adj_fwd / max(spot, 1e-6)) / t_c
        e_cur["carry"] = max(rate - 0.04, min(rate + 0.04, raw_carry))

    # Solve exact trading-time Black-76 IV and all 7 Greeks in batch
    for e in exps_sorted:
        contracts = e["contracts"]
        if not contracts:
            continue
        f_val = float(e["forward"])
        t_tr = float(e["t_tr"])
        t_cal = float(e["t_cal"])
        carry_val = float(e["carry"])

        mids = [float(c["mid"]) for c in contracts]
        fwds = [f_val] * len(contracts)
        ks = [float(c["strike"]) for c in contracts]
        t_trs = [t_tr] * len(contracts)
        t_cals = [t_cal] * len(contracts)
        is_calls = [c["option_type"] == "C" for c in contracts]

        ivs = core_bridge.implied_vol_batch(mids, fwds, ks, t_trs, t_cals, rate, is_calls)

        valid_contracts: List[dict] = []
        valid_ks: List[float] = []
        valid_ivs: List[float] = []
        valid_calls: List[bool] = []
        for c, iv in zip(contracts, ivs):
            if np.isfinite(iv) and 0.005 <= float(iv) <= 4.9:
                c["iv"] = float(iv)
                c["forward"] = f_val
                c["carry"] = carry_val
                c["t_tr"] = t_tr
                c["t_cal"] = t_cal
                valid_contracts.append(c)
                valid_ks.append(float(c["strike"]))
                valid_ivs.append(float(iv))
                valid_calls.append(c["option_type"] == "C")

        if not valid_contracts:
            e["contracts"] = []
            e["atm_iv"] = 0.20
            continue

        n_v = len(valid_contracts)
        price, delta_f, gamma, theta_td, vega, w_vega, volga, vanna = core_bridge.black76_batch(
            [f_val] * n_v,
            valid_ks,
            [t_tr] * n_v,
            [t_cal] * n_v,
            rate,
            valid_ivs,
            [spot] * n_v,
            valid_calls,
        )
        f_over_s = f_val / max(spot, 1e-9)
        for idx_c, c in enumerate(valid_contracts):
            c["model_price"] = float(price[idx_c])
            c["delta"] = float(delta_f[idx_c]) * f_over_s
            c["gamma"] = float(gamma[idx_c])
            c["theta_per_td"] = float(theta_td[idx_c])
            c["vega"] = float(vega[idx_c])
            c["weighted_vega"] = float(w_vega[idx_c])
            c["volga"] = float(volga[idx_c])
            c["vanna"] = float(vanna[idx_c])

        compute_local_skew_slopes(valid_contracts)

        # ATM IV at forward (or closest strikes)
        atm_sorted = sorted(valid_contracts, key=lambda x: abs(float(x["strike"]) - f_val))[:4]
        atm_iv = float(np.median([float(x["iv"]) for x in atm_sorted]))
        e["atm_iv"] = atm_iv
        for c in valid_contracts:
            c["exp_atm_iv"] = atm_iv
        e["contracts"] = valid_contracts

    return exps_sorted, discrete_divs
