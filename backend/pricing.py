"""Zero-Mirage Options Pricing, Two-Way Forward-Variance, Greeks & Physical VRP Engine.

Exact mathematical formulas mirrored in frontend/src/math/black76.ts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

INV_SQRT_2 = 1.0 / math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
CONTRACT_MULT = 100.0
ROUND_TRIP_FEE_PER_CONTRACT = 3.0
SLIPPAGE_BID_ASK_FRAC = 0.25


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * INV_SQRT_2))


def norm_pdf(x: float) -> float:
    return INV_SQRT_2PI * math.exp(-0.5 * x * x)


def norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x * INV_SQRT_2))


def norm_pdf_vec(x: np.ndarray) -> np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * x * x)


@dataclass
class GreeksResult:
    price: float
    delta: float          # per-share delta (multiply by 100 for contract share-equiv)
    gamma: float          # per-share gamma
    theta_day: float      # per-share $/calendar-day
    vega: float           # per-share $/1% IV (0.01 * dP/dsigma)
    weighted_vega: float  # vega * sqrt(30 / max(dte, 1))
    volga: float          # vega * d1 * d2 / sigma


def black76_price(
    F: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    opt_type: str,
) -> float:
    """Exact Black-76 option price (per share)."""
    if F <= 0.0 or K <= 0.0:
        return 0.0
    df = math.exp(-r * max(T, 0.0))
    if T <= 1e-9 or sigma <= 1e-9:
        intrinsic = max(F - K, 0.0) if opt_type == "C" else max(K - F, 0.0)
        return df * intrinsic
    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    if opt_type == "C":
        return df * (F * norm_cdf(d1) - K * norm_cdf(d2))
    return df * (K * norm_cdf(-d2) - F * norm_cdf(-d1))


def black76_price_vec(
    F: np.ndarray,
    K: float,
    T: float,
    r: float,
    sigma: np.ndarray,
    opt_type: str,
) -> np.ndarray:
    """Vectorized Black-76 option price (per share)."""
    df = math.exp(-r * max(T, 0.0))
    if T <= 1e-9:
        intrinsic = np.maximum(F - K, 0.0) if opt_type == "C" else np.maximum(K - F, 0.0)
        return df * intrinsic
    sqrt_t = math.sqrt(T)
    sig = np.maximum(sigma, 1e-6)
    vol_sqrt_t = sig * sqrt_t
    F_safe = np.maximum(F, 1e-9)
    d1 = (np.log(F_safe / K) + 0.5 * sig * sig * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    if opt_type == "C":
        return df * (F_safe * norm_cdf_vec(d1) - K * norm_cdf_vec(d2))
    return df * (K * norm_cdf_vec(-d2) - F_safe * norm_cdf_vec(-d1))


def black76_greeks(
    F: float,
    S: float,
    K: float,
    T: float,
    dte: float,
    r: float,
    sigma: float,
    opt_type: str,
) -> GreeksResult:
    """Analytical Black-76 price & Greeks (per share).

    F is the option expiration forward at current spot S (so dF/dS = F/S, q = r - ln(F/S)/T).
    """
    if F <= 0.0 or S <= 0.0 or K <= 0.0:
        return GreeksResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    df = math.exp(-r * max(T, 0.0))
    if T <= 1e-9 or sigma <= 1e-9:
        if opt_type == "C":
            intr = max(F - K, 0.0)
            delta = df * (F / S) if F > K else (0.5 * df * (F / S) if F == K else 0.0)
        else:
            intr = max(K - F, 0.0)
            delta = -df * (F / S) if F < K else (-0.5 * df * (F / S) if F == K else 0.0)
        return GreeksResult(df * intr, delta, 0.0, 0.0, 0.0, 0.0, 0.0)

    sqrt_t = math.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    pdf_d1 = norm_pdf(d1)
    f_over_s = F / S
    carry = math.log(max(f_over_s, 1e-9)) / T
    q = r - carry

    if opt_type == "C":
        nd1 = norm_cdf(d1)
        nd2 = norm_cdf(d2)
        price = df * (F * nd1 - K * nd2)
        delta = df * nd1 * f_over_s
        theta_annual = (
            -df * F * pdf_d1 * sigma / (2.0 * sqrt_t)
            + q * df * F * nd1
            - r * df * K * nd2
        )
    else:
        nmd1 = norm_cdf(-d1)
        nmd2 = norm_cdf(-d2)
        price = df * (K * nmd2 - F * nmd1)
        delta = -df * nmd1 * f_over_s
        theta_annual = (
            -df * F * pdf_d1 * sigma / (2.0 * sqrt_t)
            - q * df * F * nmd1
            + r * df * K * nmd2
        )

    gamma = df * pdf_d1 / (F * vol_sqrt_t) * (f_over_s * f_over_s)
    # Vega per 1% IV move (0.01 * dP/dsigma)
    vega = 0.01 * df * F * pdf_d1 * sqrt_t
    weighted_vega = vega * math.sqrt(30.0 / max(dte, 1.0))
    volga = vega * d1 * d2 / max(sigma, 1e-6)
    theta_day = theta_annual / 365.0
    return GreeksResult(price, delta, gamma, theta_day, vega, weighted_vega, volga)


def solve_black76_iv(
    market_mid: float,
    F: float,
    K: float,
    T: float,
    r: float,
    opt_type: str,
    fallback_iv: float = 0.20,
) -> float:
    """Solve exact Black-76 IV so T+0 model price reproduces market_mid within < $0.01."""
    if T <= 1e-9 or F <= 0.0 or K <= 0.0 or market_mid <= 0.0:
        return fallback_iv
    df = math.exp(-r * T)
    intrinsic = df * (max(F - K, 0.0) if opt_type == "C" else max(K - F, 0.0))
    if market_mid <= intrinsic + 1e-7:
        return 0.01
    hi = 5.0
    lo = 1e-4
    f_lo = black76_price(F, K, T, r, lo, opt_type) - market_mid
    f_hi = black76_price(F, K, T, r, hi, opt_type) - market_mid
    if f_lo >= 0.0:
        return lo
    if f_hi <= 0.0:
        return hi
    try:
        return float(brentq(lambda s: black76_price(F, K, T, r, s, opt_type) - market_mid, lo, hi, xtol=1e-7, rtol=1e-7, maxiter=80))
    except Exception:
        return fallback_iv


def extract_expiration_forward(
    contracts: Sequence[dict],
    spot: float,
    T: float,
    r: float,
) -> float:
    """Extract market forward F_e = median(K + (C_mid - P_mid) * exp(r * T_e)) across 3 closest ATM pairs."""
    by_strike: Dict[float, Dict[str, float]] = {}
    for c in contracts:
        k = float(c["strike"])
        by_strike.setdefault(k, {})[c["option_type"]] = float(c["mid"])
    paired = [(abs(k - spot), k, d["C"], d["P"]) for k, d in by_strike.items() if "C" in d and "P" in d]
    if not paired:
        return spot * math.exp(r * T)
    paired.sort(key=lambda x: x[0])
    top = paired[:3]
    erT = math.exp(r * T)
    fwds = [k + (c_mid - p_mid) * erT for _, k, c_mid, p_mid in top]
    return float(np.median(fwds))


def detect_discrete_dividends_and_carry(
    expirations: List[dict],
    spot: float,
    r: float,
) -> Tuple[List[dict], float]:
    """Detect discrete dividends and compute clamped residual carry_rate in [r - 0.04, r + 0.04].

    Discrete dividend detected ONLY when F_next - F_prev * exp(r * dT) < -max(0.35, 0.0015 * spot)
    AND persists into the next expiration.
    """
    divs: List[dict] = []
    n = len(expirations)
    thresh = max(0.35, 0.0015 * spot)
    for i in range(n - 1):
        e_prev = expirations[i]
        e_next = expirations[i + 1]
        dT = e_next["t_years"] - e_prev["t_years"]
        if dT <= 0.0:
            continue
        drop = e_next["forward"] - e_prev["forward"] * math.exp(r * dT)
        if drop < -thresh and i + 2 < n:
            e_after = expirations[i + 2]
            dT2 = e_after["t_years"] - e_prev["t_years"]
            persisted_drop = e_after["forward"] - e_prev["forward"] * math.exp(r * dT2)
            if persisted_drop < -0.5 * thresh:
                div_amt = float(-drop)
                divs.append({
                    "after_expiration": e_prev["expiration"],
                    "before_expiration": e_next["expiration"],
                    "after_dte": e_prev["dte"],
                    "before_dte": e_next["dte"],
                    "amount": round(div_amt, 4),
                })

    # Compute residual carry rate after adding back cumulative discrete dividends
    carries: List[float] = []
    for e in expirations:
        T_e = e["t_years"]
        if T_e <= 1e-6:
            continue
        cum_div = sum(d["amount"] for d in divs if e["dte"] >= d["before_dte"])
        f_adj = e["forward"] + cum_div
        if f_adj > 0.0 and spot > 0.0:
            carries.append(math.log(f_adj / spot) / T_e)
    raw_carry = float(np.median(carries)) if carries else r
    carry_rate = max(r - 0.04, min(r + 0.04, raw_carry))
    return divs, carry_rate


def compute_two_way_atm_ratio(
    leg_dte: float,
    front_dte: float,
    days_forward: float,
    front_atm_iv: float,
    back_atm_iv: float,
) -> float:
    """Strict TWO-WAY ATM forward-variance conservation (contango AND backwardation).

    For surviving back legs (leg_dte > front_dte, days_forward > 0):
      var_rem_atm = max(back_atm_iv^2 * T_j - front_atm_iv^2 * min(dt, front_dte)/365,
                        (0.50 * back_atm_iv)^2 * T_rem)
      atm_ratio   = clip(sqrt(var_rem_atm / T_rem) / back_atm_iv, 0.50, 1.85)
    """
    if days_forward <= 1e-9 or leg_dte <= front_dte + 1e-9:
        return 1.0
    T_j = leg_dte / 365.0
    T_rem = (leg_dte - days_forward) / 365.0
    if T_rem <= 1e-9 or back_atm_iv <= 1e-9:
        return 1.0
    dt_front = min(days_forward, front_dte) / 365.0
    var_rem_atm = max(
        back_atm_iv * back_atm_iv * T_j - front_atm_iv * front_atm_iv * dt_front,
        (0.50 * back_atm_iv) ** 2 * T_rem,
    )
    ratio = math.sqrt(var_rem_atm / T_rem) / back_atm_iv
    return max(0.50, min(1.85, ratio))


def project_leg_iv(
    iv_j: float,
    leg_dte: float,
    front_dte: float,
    days_forward: float,
    front_atm_iv: float,
    back_atm_iv: float,
    S_eval: float,
    S_0: float,
    beta: float,
    global_iv_offset: float,
    leg_iv_offset: float,
    optionstrat_mode: bool,
) -> float:
    """Project contract IV at (S_eval, days_forward)."""
    if optionstrat_mode:
        return max(0.04, min(2.50, iv_j + global_iv_offset + leg_iv_offset))
    atm_ratio = compute_two_way_atm_ratio(leg_dte, front_dte, days_forward, front_atm_iv, back_atm_iv)
    iv_base = max(0.04, min(2.50, iv_j * atm_ratio))
    spot_shift = beta * math.log(max(S_eval, 1e-9) / max(S_0, 1e-9)) if beta != 0.0 else 0.0
    return max(0.04, min(2.50, iv_base + spot_shift + global_iv_offset + leg_iv_offset))


def project_leg_iv_vec(
    iv_j: float,
    leg_dte: float,
    front_dte: float,
    days_forward: float,
    front_atm_iv: float,
    back_atm_iv: float,
    S_grid: np.ndarray,
    S_0: float,
    beta: float,
    global_iv_offset: float,
    leg_iv_offset: float,
    optionstrat_mode: bool,
) -> np.ndarray:
    """Vectorized contract IV projection over S_grid."""
    if optionstrat_mode:
        val = max(0.04, min(2.50, iv_j + global_iv_offset + leg_iv_offset))
        return np.full_like(S_grid, val, dtype=float)
    atm_ratio = compute_two_way_atm_ratio(leg_dte, front_dte, days_forward, front_atm_iv, back_atm_iv)
    iv_base = max(0.04, min(2.50, iv_j * atm_ratio))
    if beta != 0.0:
        spot_shift = beta * np.log(np.maximum(S_grid, 1e-9) / max(S_0, 1e-9))
        return np.clip(iv_base + spot_shift + global_iv_offset + leg_iv_offset, 0.04, 2.50)
    return np.full_like(S_grid, max(0.04, min(2.50, iv_base + global_iv_offset + leg_iv_offset)), dtype=float)


def project_forward_vec(
    F_0_leg: float,
    S_grid: np.ndarray,
    S_0: float,
    carry_rate: float,
    days_forward: float,
    leg_dte: float,
) -> np.ndarray:
    """Project expiration forward F_j(S_eval, dt) consistently from t=0 to expiry.

    At dt = 0: F_j(S, 0) = F_0_leg * (S / S_0)  (exact T+0 match at S = S_0).
    At dt = leg_dte: F_j(S, leg_dte) = S        (exact expiry intrinsic).
    For 0 < dt < leg_dte: F_j(S, dt) = F_0_leg * (S / F_0(dt)) where F_0(dt) = S_0 * exp(carry * dt).
    """
    if days_forward >= leg_dte - 1e-9:
        return S_grid.copy()
    if days_forward <= 1e-9:
        return F_0_leg * (S_grid / S_0)
    dt_yr = days_forward / 365.0
    F_0_dt = S_0 * math.exp(carry_rate * dt_yr)
    return F_0_leg * (S_grid / F_0_dt)


def check_defined_risk(legs: Sequence[dict]) -> bool:
    """Reject any structure where remaining sum(call_qty) < 0 or sum(put_qty) < 0 at ANY expiration E_k."""
    active = [l for l in legs if l.get("enabled", True) and l["qty"] != 0]
    if not active:
        return False
    exps = sorted({float(l["dte"]) for l in active})
    for e in exps:
        rem_c = sum(int(l["qty"]) for l in active if float(l["dte"]) >= e - 1e-9 and l["option_type"] == "C")
        rem_p = sum(int(l["qty"]) for l in active if float(l["dte"]) >= e - 1e-9 and l["option_type"] == "P")
        if rem_c < 0 or rem_p < 0:
            return False
    return True


def leg_round_trip_cost(leg: dict) -> float:
    """Realistic round-trip cost per leg: 25% of bid-ask spread + $3/contract."""
    qty_abs = abs(int(leg["qty"]))
    spread = max(float(leg["ask"]) - float(leg["bid"]), 0.0)
    return (SLIPPAGE_BID_ASK_FRAC * spread * CONTRACT_MULT + ROUND_TRIP_FEE_PER_CONTRACT) * qty_abs


def evaluate_legs_pnl_grid(
    legs: Sequence[dict],
    S_grid: np.ndarray,
    S_0: float,
    r: float,
    carry_rate: float,
    front_dte: float,
    front_atm_iv: float,
    days_forward: float,
    beta: float = -0.8,
    global_iv_offset: float = 0.0,
    optionstrat_mode: bool = False,
    include_costs: bool = True,
    discount_to_t0: bool = False,
) -> np.ndarray:
    """Evaluate total position P&L ($) across S_grid at days_forward."""
    total_val = np.zeros_like(S_grid, dtype=float)
    entry_val = 0.0
    total_cost = 0.0
    for leg in legs:
        if not leg.get("enabled", True) or leg["qty"] == 0:
            continue
        qty = int(leg["qty"])
        leg_dte = float(leg["dte"])
        T_rem = max(leg_dte - days_forward, 0.0) / 365.0
        F_vec = project_forward_vec(float(leg["forward"]), S_grid, S_0, carry_rate, days_forward, leg_dte)
        iv_vec = project_leg_iv_vec(
            float(leg["iv"]),
            leg_dte,
            front_dte,
            days_forward,
            front_atm_iv,
            float(leg["exp_atm_iv"]),
            S_grid,
            S_0,
            beta,
            global_iv_offset,
            float(leg.get("iv_offset", 0.0)),
            optionstrat_mode,
        )
        px = black76_price_vec(F_vec, float(leg["strike"]), T_rem, r, iv_vec, leg["option_type"])
        total_val += qty * CONTRACT_MULT * px
        entry_px = float(leg.get("entry_price", leg["mid"]))
        entry_val += qty * CONTRACT_MULT * entry_px
        if include_costs and not optionstrat_mode:
            total_cost += leg_round_trip_cost(leg)

    if discount_to_t0 and days_forward > 0.0:
        df_dt = math.exp(-r * (days_forward / 365.0))
        return df_dt * total_val - entry_val - total_cost
    return total_val - entry_val - total_cost


def build_skewed_student_t_weights(
    S_grid: np.ndarray,
    F_0_dt: float,
    sigma_realized: float,
    dt_years: float,
    df: float = 5.0,
    skew: float = 0.10,
) -> np.ndarray:
    """Fat-tailed, slightly left-skewed Student-t (df=5) probability weights over S_grid.

    Normalized so sum(w) == 1 and E[S] == F_0_dt (zero directional drift bias).
    """
    sig_h = max(sigma_realized * math.sqrt(max(dt_years, 1e-9)), 1e-5)
    x = np.log(np.maximum(S_grid, 1e-9) / F_0_dt)
    # Student-t(df) has variance df/(df-2) for unit scale
    base_scale = sig_h / math.sqrt(df / (df - 2.0))
    scale_left = base_scale * (1.0 + skew)
    scale_right = base_scale * (1.0 - skew)

    # Numerically solve mode shift mu so E[S] == F_0_dt
    def _weights(mu: float) -> np.ndarray:
        dx = x - mu
        s = np.where(dx < 0.0, scale_left, scale_right)
        u = dx / s
        # Unnormalized Student-t density in log-return space
        dens = (1.0 + (u * u) / df) ** (-0.5 * (df + 1.0))
        # Trapezoidal integration weights in x-space
        dx_step = np.empty_like(x)
        dx_step[0] = 0.5 * (x[1] - x[0])
        dx_step[-1] = 0.5 * (x[-1] - x[-2])
        dx_step[1:-1] = 0.5 * (x[2:] - x[:-2])
        w = dens * dx_step
        tot = float(np.sum(w))
        return w / tot if tot > 0.0 else np.full_like(x, 1.0 / len(x))

    try:
        mu_opt = float(
            brentq(
                lambda m: float(np.dot(_weights(m), S_grid)) - F_0_dt,
                -3.0 * sig_h,
                3.0 * sig_h,
                xtol=1e-7,
                maxiter=50,
            )
        )
    except Exception:
        mu_opt = -0.5 * sig_h * sig_h
    return _weights(mu_opt)


def build_rn_lognormal_weights(
    S_grid: np.ndarray,
    F_0_dt: float,
    sigma_imp: float,
    dt_years: float,
) -> np.ndarray:
    """Exact risk-neutral lognormal weights over S_grid with E^Q[S] = F_0_dt."""
    sig_h = max(sigma_imp * math.sqrt(max(dt_years, 1e-9)), 1e-5)
    x = np.log(np.maximum(S_grid, 1e-9) / F_0_dt)
    mu = -0.5 * sig_h * sig_h
    dens = np.exp(-0.5 * ((x - mu) / sig_h) ** 2)
    dx_step = np.empty_like(x)
    dx_step[0] = 0.5 * (x[1] - x[0])
    dx_step[-1] = 0.5 * (x[-1] - x[-2])
    dx_step[1:-1] = 0.5 * (x[2:] - x[:-2])
    w = dens * dx_step
    return w / float(np.sum(w))


def compute_rn_ev(
    legs: Sequence[dict],
    S_0: float,
    r: float,
    carry_rate: float,
    front_dte: float,
    front_atm_iv: float,
    hold_days: float,
) -> float:
    """Discounted risk-neutral EV with rv_iv_ratio=1.0, beta=0, zero slippage."""
    dt_yr = hold_days / 365.0
    sig_h = max(front_atm_iv * math.sqrt(max(dt_yr, 1e-9)), 1e-5)
    F_0_dt = S_0 * math.exp(carry_rate * dt_yr)
    z = np.linspace(-6.0, 6.0, 401)
    S_grid = F_0_dt * np.exp(-0.5 * sig_h * sig_h + sig_h * z)
    w = build_rn_lognormal_weights(S_grid, F_0_dt, front_atm_iv, dt_yr)
    pnl = evaluate_legs_pnl_grid(
        legs,
        S_grid,
        S_0,
        r,
        carry_rate,
        front_dte,
        front_atm_iv,
        hold_days,
        beta=0.0,
        global_iv_offset=0.0,
        optionstrat_mode=False,
        include_costs=False,
        discount_to_t0=True,
    )
    return float(np.dot(w, pnl))


def compute_conservative_capital(
    legs: Sequence[dict],
    S_0: float,
    r: float,
    carry_rate: float,
    front_dte: float,
    front_atm_iv: float,
    beta: float = -0.8,
) -> float:
    """Conservative capital: max(net_debit, front-expiry stress loss, simultaneous-expiry spread margin)."""
    active = [l for l in legs if l.get("enabled", True) and l["qty"] != 0]
    if not active:
        return 100.0
    entry_val = sum(int(l["qty"]) * CONTRACT_MULT * float(l.get("entry_price", l["mid"])) for l in active)
    total_cost = sum(leg_round_trip_cost(l) for l in active)
    net_debit = max(entry_val + total_cost, 0.0)

    # Simultaneous-expiry worst-case intrinsic loss (captures Reg-T spread & diagonal collateral)
    strikes = sorted({float(l["strike"]) for l in active})
    test_pts = [0.01, S_0 * 0.4, S_0 * 0.7] + strikes + [S_0, S_0 * 1.3, S_0 * 1.7, S_0 * 2.5]
    min_intr = float("inf")
    for s in test_pts:
        payoff = 0.0
        for l in active:
            k = float(l["strike"])
            intr = max(s - k, 0.0) if l["option_type"] == "C" else max(k - s, 0.0)
            payoff += int(l["qty"]) * CONTRACT_MULT * intr
        if payoff < min_intr:
            min_intr = payoff
    intrinsic_max_loss = max(entry_val + total_cost - min_intr, 0.0)

    # Worst-case front-expiry stress loss across [-50%, +50%] and {-5% IV, 0% IV, +8% IV}
    stress_grid = np.unique(
        np.concatenate([
            np.linspace(S_0 * 0.55, S_0 * 1.45, 65),
            np.array(strikes + [S_0], dtype=float),
        ])
    )
    worst_stress_pnl = 0.0
    for iv_shock in (-0.05, 0.0, 0.08):
        pnl = evaluate_legs_pnl_grid(
            active,
            stress_grid,
            S_0,
            r,
            carry_rate,
            front_dte,
            front_atm_iv,
            front_dte,
            beta=beta,
            global_iv_offset=iv_shock,
            optionstrat_mode=False,
            include_costs=True,
        )
        m = float(np.min(pnl))
        if m < worst_stress_pnl:
            worst_stress_pnl = m
    stress_loss = max(-worst_stress_pnl, 0.0)

    return max(net_debit, intrinsic_max_loss, stress_loss, 100.0)


def _find_crossing(S_grid: np.ndarray, vals: np.ndarray, idx_start: int, step: int, threshold: float) -> Optional[float]:
    """Walk from idx_start in direction step (-1 or +1) to find first crossing below threshold."""
    n = len(S_grid)
    i = idx_start
    while 0 <= i + step < n:
        v0 = float(vals[i])
        v1 = float(vals[i + step])
        if v1 <= threshold:
            if abs(v0 - v1) < 1e-12:
                return float(S_grid[i + step])
            frac = (v0 - threshold) / (v0 - v1)
            return float(S_grid[i] + frac * (S_grid[i + step] - S_grid[i]))
        i += step
    return None


def score_structure(
    legs: Sequence[dict],
    S_0: float,
    r: float,
    carry_rate: float,
    front_dte: float,
    front_atm_iv: float,
    hold_days: float,
    rv_iv_ratio: float = 0.80,
    beta: float = -0.8,
    discrete_dividends: Optional[List[dict]] = None,
) -> dict:
    """Full honest physical VRP scoring, Greeks, two-sided ATM buffer, exit triggers & 5-check badge."""
    active = [l for l in legs if l.get("enabled", True) and l["qty"] != 0]
    defined_risk = check_defined_risk(active)
    eff_hold = min(max(hold_days, 0.25), front_dte)
    dt_yr = eff_hold / 365.0
    sigma_imp_h = max(front_atm_iv * math.sqrt(dt_yr), 1e-5)
    sigma_real = max(front_atm_iv * rv_iv_ratio, 0.02)
    F_0_dt = S_0 * math.exp(carry_rate * dt_yr)

    # Canonical ±4σ grid (161 points, index 80 is exact S_0)
    z_grid = np.linspace(-4.0, 4.0, 161)
    S_grid = S_0 * np.exp(z_grid * sigma_imp_h)
    idx_spot = 80  # S_grid[80] == S_0 exactly

    weights = build_skewed_student_t_weights(S_grid, F_0_dt, sigma_real, dt_yr, df=5.0, skew=0.10)
    pnl_grid = evaluate_legs_pnl_grid(
        active, S_grid, S_0, r, carry_rate, front_dte, front_atm_iv, eff_hold,
        beta=beta, global_iv_offset=0.0, optionstrat_mode=False, include_costs=True,
    )

    capital = compute_conservative_capital(active, S_0, r, carry_rate, front_dte, front_atm_iv, beta=beta)
    vrp_ev = float(np.dot(weights, pnl_grid))
    roc_pct = 100.0 * vrp_ev / capital
    win_prob = 100.0 * float(np.sum(weights[pnl_grid > 0.0]))

    # ATM P&L at -3% IV, 0% IV, +3% IV
    spot_arr = np.array([S_0], dtype=float)
    atm_pnl_0 = float(pnl_grid[idx_spot])
    atm_pnl_m3 = float(
        evaluate_legs_pnl_grid(
            active, spot_arr, S_0, r, carry_rate, front_dte, front_atm_iv, eff_hold,
            beta=beta, global_iv_offset=-0.03, optionstrat_mode=False, include_costs=True,
        )[0]
    )
    atm_pnl_p3 = float(
        evaluate_legs_pnl_grid(
            active, spot_arr, S_0, r, carry_rate, front_dte, front_atm_iv, eff_hold,
            beta=beta, global_iv_offset=0.03, optionstrat_mode=False, include_costs=True,
        )[0]
    )

    # Two-sided ATM buffer (NEVER report remote green zone if ATM is red)
    down_open = False
    up_open = False
    be_down: Optional[float] = None
    be_up: Optional[float] = None
    if atm_pnl_0 <= 0.0:
        down_buf_sd = 0.0
        up_buf_sd = 0.0
        down_buf_pct = 0.0
        up_buf_pct = 0.0
    else:
        be_down = _find_crossing(S_grid, pnl_grid, idx_spot, -1, 0.0)
        be_up = _find_crossing(S_grid, pnl_grid, idx_spot, +1, 0.0)
        if be_down is None:
            down_open = True
            down_buf_sd = 4.0
            down_buf_pct = 100.0 * (1.0 - math.exp(-4.0 * sigma_imp_h))
        else:
            down_buf_sd = abs(math.log(be_down / S_0)) / sigma_imp_h
            down_buf_pct = 100.0 * (S_0 - be_down) / S_0
        if be_up is None:
            up_open = True
            up_buf_sd = 4.0
            up_buf_pct = 100.0 * (math.exp(4.0 * sigma_imp_h) - 1.0)
        else:
            up_buf_sd = abs(math.log(be_up / S_0)) / sigma_imp_h
            up_buf_pct = 100.0 * (be_up - S_0) / S_0

    sym_buf_sd = min(down_buf_sd, up_buf_sd)

    # Lower / Upper Exit Trigger prices (-5% of capital)
    exit_thresh = -0.05 * capital
    lower_exit = _find_crossing(S_grid, pnl_grid, idx_spot, -1, exit_thresh) if atm_pnl_0 > exit_thresh else S_0
    upper_exit = _find_crossing(S_grid, pnl_grid, idx_spot, +1, exit_thresh) if atm_pnl_0 > exit_thresh else S_0

    # Net T+0 Greeks (contract scale)
    net_delta = 0.0
    net_gamma = 0.0
    net_theta = 0.0
    net_vega = 0.0
    net_wvega = 0.0
    net_volga = 0.0
    net_debit = 0.0
    total_cost = 0.0
    max_rel_spread = 0.0
    ex_div_trap = False

    for l in active:
        qty = int(l["qty"])
        g = black76_greeks(
            float(l["forward"]), S_0, float(l["strike"]), float(l["dte"]) / 365.0,
            float(l["dte"]), r, float(l["iv"]), l["option_type"],
        )
        net_delta += qty * CONTRACT_MULT * g.delta
        net_gamma += qty * CONTRACT_MULT * g.gamma
        net_theta += qty * CONTRACT_MULT * g.theta_day
        net_vega += qty * CONTRACT_MULT * g.vega
        net_wvega += qty * CONTRACT_MULT * g.weighted_vega
        net_volga += qty * CONTRACT_MULT * g.volga
        net_debit += qty * CONTRACT_MULT * float(l.get("entry_price", l["mid"]))
        total_cost += leg_round_trip_cost(l)
        spread = max(float(l["ask"]) - float(l["bid"]), 0.0)
        rel_sp = spread / max(float(l["mid"]), 0.50)
        if rel_sp > max_rel_spread:
            max_rel_spread = rel_sp
        # Check ex-div assignment trap on short calls
        if discrete_dividends and qty < 0 and l["option_type"] == "C":
            intr = max(S_0 - float(l["strike"]), 0.0)
            extr = max(float(l["mid"]) - intr, 0.0)
            for div in discrete_dividends:
                if float(l["dte"]) >= float(div["before_dte"]) and extr < float(div["amount"]):
                    ex_div_trap = True

    # 5 practical checks
    check_defined = defined_risk
    check_ev = vrp_ev > 0.0
    check_buffer = (atm_pnl_0 > 0.0) and (sym_buf_sd >= 0.8)
    check_dual_iv = (atm_pnl_m3 > 0.0) and (atm_pnl_p3 > 0.0)
    check_liquidity = (not ex_div_trap) and (max_rel_spread <= 0.35) and (total_cost <= max(0.12 * capital, 600.0))

    checks = {
        "defined_risk": check_defined,
        "positive_ev": check_ev,
        "centered_buffer": check_buffer,
        "dual_iv_survival": check_dual_iv,
        "liquidity": check_liquidity,
    }
    passed_count = sum(1 for v in checks.values() if v)
    if passed_count == 5:
        badge = "PASS"
    elif check_defined and passed_count >= 3:
        badge = "WARN"
    else:
        badge = "FAIL"

    return {
        "badge": badge,
        "checks": checks,
        "capital": round(capital, 2),
        "net_debit": round(net_debit, 2),
        "total_cost": round(total_cost, 2),
        "vrp_ev": round(vrp_ev, 2),
        "roc_pct": round(roc_pct, 2),
        "win_prob": round(win_prob, 1),
        "atm_pnl_iv_m3": round(atm_pnl_m3, 2),
        "atm_pnl_iv_0": round(atm_pnl_0, 2),
        "atm_pnl_iv_p3": round(atm_pnl_p3, 2),
        "downside_buf_sd": round(down_buf_sd, 2),
        "upside_buf_sd": round(up_buf_sd, 2),
        "sym_buf_sd": round(sym_buf_sd, 2),
        "downside_buf_pct": round(down_buf_pct, 2),
        "upside_buf_pct": round(up_buf_pct, 2),
        "downside_open": down_open,
        "upside_open": up_open,
        "be_down": round(be_down, 2) if be_down is not None else None,
        "be_up": round(be_up, 2) if be_up is not None else None,
        "lower_exit_trigger": round(lower_exit, 2) if lower_exit is not None else None,
        "upper_exit_trigger": round(upper_exit, 2) if upper_exit is not None else None,
        "net_delta": round(net_delta, 2),
        "net_gamma": round(net_gamma, 4),
        "net_theta": round(net_theta, 2),
        "net_vega": round(net_vega, 2),
        "net_weighted_vega": round(net_wvega, 2),
        "net_volga": round(net_volga, 2),
        "front_dte": round(front_dte, 4),
        "front_atm_iv": round(front_atm_iv, 6),
        "hold_days": round(eff_hold, 2),
        "sigma_move_imp": round(sigma_imp_h, 6),
    }
