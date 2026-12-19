"""Native Rust (`spx_core`) bridge with 100% mathematically identical NumPy fallback."""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np
from scipy.special import erfc

try:
    import spx_core  # type: ignore[import-not-found]
    USING_RUST = True
except ImportError:
    spx_core = None
    USING_RUST = False

INV_SQRT_2PI = 0.39894228040143267793994605993438
FRAC_1_SQRT_2 = 1.0 / math.sqrt(2.0)
TRADING_DAYS_PER_YEAR = 252.0
CALENDAR_DAYS_PER_YEAR = 365.0


def _norm_cdf_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * erfc(-x * FRAC_1_SQRT_2)


def _norm_pdf_np(x: np.ndarray) -> np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _black76_price_np(
    f: np.ndarray,
    k: np.ndarray,
    t_tr: np.ndarray,
    t_cal: np.ndarray,
    r: float,
    sigma: np.ndarray,
    is_call: np.ndarray,
) -> np.ndarray:
    df = np.exp(-r * np.maximum(t_cal, 0.0))
    expired = (t_tr <= 1e-9) | (sigma <= 1e-9)
    intr = np.where(is_call, np.maximum(f - k, 0.0), np.maximum(k - f, 0.0))

    t_safe = np.maximum(t_tr, 1e-12)
    sig_safe = np.maximum(sigma, 1e-12)
    sqrt_t = np.sqrt(t_safe)
    vol_sqrt_t = sig_safe * sqrt_t
    d1 = (np.log(np.maximum(f, 1e-12) / np.maximum(k, 1e-12)) + 0.5 * sig_safe * sig_safe * t_safe) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    call_p = df * (f * _norm_cdf_np(d1) - k * _norm_cdf_np(d2))
    put_p = df * (k * _norm_cdf_np(-d2) - f * _norm_cdf_np(-d1))
    bs_p = np.where(is_call, call_p, put_p)
    return np.where(expired, df * intr, bs_p)


def black76_batch_numpy(
    f: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    r: float,
    sigma: Sequence[float] | np.ndarray,
    s: Sequence[float] | np.ndarray,
    is_call: Sequence[bool] | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f_a = np.asarray(f, dtype=np.float64)
    k_a = np.asarray(k, dtype=np.float64)
    tt_a = np.asarray(t_tr, dtype=np.float64)
    tc_a = np.asarray(t_cal, dtype=np.float64)
    sig_a = np.asarray(sigma, dtype=np.float64)
    s_a = np.asarray(s, dtype=np.float64)
    call_a = np.asarray(is_call, dtype=bool)

    df = np.exp(-r * np.maximum(tc_a, 0.0))
    expired = (tt_a <= 1e-9) | (sig_a <= 1e-9)

    t_safe = np.maximum(tt_a, 1e-12)
    sig_safe = np.maximum(sig_a, 1e-12)
    sqrt_t = np.sqrt(t_safe)
    vol_sqrt_t = sig_safe * sqrt_t
    d1 = (np.log(np.maximum(f_a, 1e-12) / np.maximum(k_a, 1e-12)) + 0.5 * sig_safe * sig_safe * t_safe) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    pdf_d1 = _norm_pdf_np(d1)

    nd1 = _norm_cdf_np(d1)
    nd2 = _norm_cdf_np(d2)
    nmd1 = _norm_cdf_np(-d1)
    nmd2 = _norm_cdf_np(-d2)

    price_bs = np.where(call_a, df * (f_a * nd1 - k_a * nd2), df * (k_a * nmd2 - f_a * nmd1))
    delta_bs = np.where(call_a, df * nd1, -df * nmd1)

    intr = np.where(call_a, np.maximum(f_a - k_a, 0.0), np.maximum(k_a - f_a, 0.0))
    delta_exp_c = np.where(f_a > k_a, df, np.where(f_a < k_a, 0.0, 0.5 * df))
    delta_exp_p = np.where(f_a < k_a, -df, np.where(f_a > k_a, 0.0, -0.5 * df))
    delta_exp = np.where(call_a, delta_exp_c, delta_exp_p)

    price = np.where(expired, df * intr, price_bs)
    delta = np.where(expired, delta_exp, delta_bs)
    gamma = np.where(expired, 0.0, (df * pdf_d1) / (f_a * vol_sqrt_t))
    vega = np.where(expired, 0.0, 0.01 * df * f_a * pdf_d1 * sqrt_t)
    w_vega = np.where(
        expired,
        0.0,
        vega * np.sqrt((30.0 / TRADING_DAYS_PER_YEAR) / np.maximum(t_safe, 1.0 / TRADING_DAYS_PER_YEAR)),
    )
    theta_per_td = np.where(
        expired,
        0.0,
        -(df * f_a * pdf_d1 * sig_safe) / (2.0 * TRADING_DAYS_PER_YEAR * sqrt_t)
        + (r * price) / CALENDAR_DAYS_PER_YEAR,
    )
    volga = np.where(expired, 0.0, 0.0001 * df * f_a * pdf_d1 * sqrt_t * (d1 * d2 / sig_safe))
    vanna = np.where(expired, 0.0, -0.01 * df * pdf_d1 * (d2 / sig_safe) * (f_a / s_a))

    return price, delta, gamma, theta_per_td, vega, w_vega, volga, vanna


def black76_batch(
    f: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    r: float,
    sigma: Sequence[float] | np.ndarray,
    s: Sequence[float] | np.ndarray,
    is_call: Sequence[bool] | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if USING_RUST:
        res = spx_core.black76_batch_rs(
            np.asarray(f, dtype=np.float64).tolist(),
            np.asarray(k, dtype=np.float64).tolist(),
            np.asarray(t_tr, dtype=np.float64).tolist(),
            np.asarray(t_cal, dtype=np.float64).tolist(),
            float(r),
            np.asarray(sigma, dtype=np.float64).tolist(),
            np.asarray(s, dtype=np.float64).tolist(),
            np.asarray(is_call, dtype=bool).tolist(),
        )
        return tuple(np.asarray(arr, dtype=np.float64) for arr in res)  # type: ignore[return-value]
    return black76_batch_numpy(f, k, t_tr, t_cal, r, sigma, s, is_call)


def implied_vol_batch_numpy(
    mid: Sequence[float] | np.ndarray,
    f: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    r: float,
    is_call: Sequence[bool] | np.ndarray,
) -> np.ndarray:
    m_a = np.asarray(mid, dtype=np.float64)
    f_a = np.asarray(f, dtype=np.float64)
    k_a = np.asarray(k, dtype=np.float64)
    tt_a = np.asarray(t_tr, dtype=np.float64)
    tc_a = np.asarray(t_cal, dtype=np.float64)
    call_a = np.asarray(is_call, dtype=bool)
    n = len(m_a)
    out = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        m = float(m_a[i])
        fi = float(f_a[i])
        ki = float(k_a[i])
        tt = float(tt_a[i])
        tc = float(tc_a[i])
        call = bool(call_a[i])
        if not math.isfinite(m) or tt <= 1e-9 or fi <= 0.0 or ki <= 0.0:
            continue
        df = math.exp(-r * max(tc, 0.0))
        intr = df * (max(fi - ki, 0.0) if call else max(ki - fi, 0.0))
        upper = df * (fi if call else ki)
        if m <= intr + 1e-9 or m >= upper - 1e-9:
            continue

        lo = 1e-4
        hi = 5.0
        sig = max(0.05, min(1.5, m / (df * fi * 0.4 * math.sqrt(tt))))
        sqrt_t = math.sqrt(tt)
        log_fk = math.log(fi / ki)
        for _ in range(100):
            vol_sqrt_t = sig * sqrt_t
            d1 = (log_fk + 0.5 * sig * sig * tt) / vol_sqrt_t
            d2 = d1 - vol_sqrt_t
            if call:
                p = df * (fi * 0.5 * math.erfc(-d1 * FRAC_1_SQRT_2) - ki * 0.5 * math.erfc(-d2 * FRAC_1_SQRT_2))
            else:
                p = df * (ki * 0.5 * math.erfc(d2 * FRAC_1_SQRT_2) - fi * 0.5 * math.erfc(d1 * FRAC_1_SQRT_2))
            diff = p - m
            if diff > 0.0:
                hi = sig
            else:
                lo = sig
            pdf_d1 = INV_SQRT_2PI * math.exp(-0.5 * d1 * d1)
            vega_raw = df * fi * pdf_d1 * sqrt_t
            if vega_raw > 1e-12 and abs(diff / vega_raw) < 1e-12:
                break
            cand = (sig - diff / vega_raw) if vega_raw > 1e-12 else 0.5 * (lo + hi)
            sig = cand if (lo < cand < hi) else 0.5 * (lo + hi)
            if (hi - lo) < 1e-12:
                break
        out[i] = sig
    return out


def implied_vol_batch(
    mid: Sequence[float] | np.ndarray,
    f: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    r: float,
    is_call: Sequence[bool] | np.ndarray,
) -> np.ndarray:
    if USING_RUST:
        res = spx_core.implied_vol_batch_rs(
            np.asarray(mid, dtype=np.float64).tolist(),
            np.asarray(f, dtype=np.float64).tolist(),
            np.asarray(k, dtype=np.float64).tolist(),
            np.asarray(t_tr, dtype=np.float64).tolist(),
            np.asarray(t_cal, dtype=np.float64).tolist(),
            float(r),
            np.asarray(is_call, dtype=bool).tolist(),
        )
        return np.asarray(res, dtype=np.float64)
    return implied_vol_batch_numpy(mid, f, k, t_tr, t_cal, r, is_call)


def build_scenario_matrices_numpy(
    f0: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    r: float,
    iv0: Sequence[float] | np.ndarray,
    carry: Sequence[float] | np.ndarray,
    skew_slope: Sequence[float] | np.ndarray,
    exec_buy: Sequence[float] | np.ndarray,
    exec_sell: Sequence[float] | np.ndarray,
    half_spread: Sequence[float] | np.ndarray,
    is_call: Sequence[bool] | np.ndarray,
    s0: float,
    sigma_h: float,
    tau_h_tr: float,
    tau_h_cal: float,
    z_grid: Sequence[float] | np.ndarray,
    beta_s: float,
    eta: float,
    delta_v: float,
    phi_exit: float,
    fee_per_side: float,
) -> Tuple[np.ndarray, np.ndarray]:
    f0_a = np.asarray(f0, dtype=np.float64)[:, None, None]
    k_a = np.asarray(k, dtype=np.float64)[:, None, None]
    t_rem_tr = np.maximum(np.asarray(t_tr, dtype=np.float64) - tau_h_tr, 0.0)[:, None, None]
    t_rem_cal = np.maximum(np.asarray(t_cal, dtype=np.float64) - tau_h_cal, 0.0)[:, None, None]
    iv0_a = np.asarray(iv0, dtype=np.float64)[:, None, None]
    carry_disc = np.exp(np.asarray(carry, dtype=np.float64) * tau_h_cal)[:, None, None]
    skew_a = np.asarray(skew_slope, dtype=np.float64)[:, None, None]
    buy_cost = (
        100.0 * np.asarray(exec_buy, dtype=np.float64)
        + 100.0 * phi_exit * np.asarray(half_spread, dtype=np.float64)
        + 2.0 * fee_per_side
    )[:, None, None]
    sell_net = (
        100.0 * np.asarray(exec_sell, dtype=np.float64)
        - 100.0 * phi_exit * np.asarray(half_spread, dtype=np.float64)
        - 2.0 * fee_per_side
    )[:, None, None]
    call_a = np.asarray(is_call, dtype=bool)[:, None, None]

    z_a = np.asarray(z_grid, dtype=np.float64)[None, :, None]
    l_a = (z_a * sigma_h) / s0
    spot_z = s0 * np.exp(l_a)
    fwd_z = f0_a * spot_z / (s0 * carry_disc)

    base_iv = iv0_a - eta * skew_a * l_a
    ivs = np.concatenate(
        [
            np.clip(base_iv, 0.04, 2.50),
            np.clip(base_iv + beta_s * l_a, 0.04, 2.50),
            np.clip(base_iv - 0.5 * beta_s * l_a, 0.04, 2.50),
            np.clip(base_iv + delta_v, 0.04, 2.50),
            np.clip(base_iv - delta_v, 0.04, 2.50),
        ],
        axis=2,
    )

    nc = len(f0_a)
    nz = len(z_grid)
    fwd_b = np.broadcast_to(fwd_z, (nc, nz, 5))
    k_b = np.broadcast_to(k_a, (nc, nz, 5))
    tt_b = np.broadcast_to(t_rem_tr, (nc, nz, 5))
    tc_b = np.broadcast_to(t_rem_cal, (nc, nz, 5))
    call_b = np.broadcast_to(call_a, (nc, nz, 5))

    val = 100.0 * _black76_price_np(fwd_b, k_b, tt_b, tc_b, r, ivs, call_b)
    pi_plus = (val - buy_cost).reshape(-1)
    pi_minus = (sell_net - val).reshape(-1)
    return pi_plus, pi_minus


def build_scenario_matrices(
    f0: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    r: float,
    iv0: Sequence[float] | np.ndarray,
    carry: Sequence[float] | np.ndarray,
    skew_slope: Sequence[float] | np.ndarray,
    exec_buy: Sequence[float] | np.ndarray,
    exec_sell: Sequence[float] | np.ndarray,
    half_spread: Sequence[float] | np.ndarray,
    is_call: Sequence[bool] | np.ndarray,
    s0: float,
    sigma_h: float,
    tau_h_tr: float,
    tau_h_cal: float,
    z_grid: Sequence[float] | np.ndarray,
    beta_s: float,
    eta: float,
    delta_v: float,
    phi_exit: float,
    fee_per_side: float,
) -> Tuple[np.ndarray, np.ndarray]:
    nc = len(f0)
    nz = len(z_grid)
    if USING_RUST:
        pp, pm = spx_core.build_scenario_matrices_rs(
            np.asarray(f0, dtype=np.float64).tolist(),
            np.asarray(k, dtype=np.float64).tolist(),
            np.asarray(t_tr, dtype=np.float64).tolist(),
            np.asarray(t_cal, dtype=np.float64).tolist(),
            float(r),
            np.asarray(iv0, dtype=np.float64).tolist(),
            np.asarray(carry, dtype=np.float64).tolist(),
            np.asarray(skew_slope, dtype=np.float64).tolist(),
            np.asarray(exec_buy, dtype=np.float64).tolist(),
            np.asarray(exec_sell, dtype=np.float64).tolist(),
            np.asarray(half_spread, dtype=np.float64).tolist(),
            np.asarray(is_call, dtype=bool).tolist(),
            float(s0),
            float(sigma_h),
            float(tau_h_tr),
            float(tau_h_cal),
            np.asarray(z_grid, dtype=np.float64).tolist(),
            float(beta_s),
            float(eta),
            float(delta_v),
            float(phi_exit),
            float(fee_per_side),
        )
        return (
            np.asarray(pp, dtype=np.float64).reshape(nc, nz, 5),
            np.asarray(pm, dtype=np.float64).reshape(nc, nz, 5),
        )
    pp, pm = build_scenario_matrices_numpy(
        f0, k, t_tr, t_cal, r, iv0, carry, skew_slope,
        exec_buy, exec_sell, half_spread, is_call,
        s0, sigma_h, tau_h_tr, tau_h_cal, z_grid,
        beta_s, eta, delta_v, phi_exit, fee_per_side,
    )
    return pp.reshape(nc, nz, 5), pm.reshape(nc, nz, 5)


def eval_bpr_stress_max_numpy(
    q_plus: Sequence[float] | np.ndarray,
    q_minus: Sequence[float] | np.ndarray,
    debit: float,
    intr_mat_flat: Sequence[float] | np.ndarray,
    stress_p_flat: Sequence[float] | np.ndarray,
    stress_m_flat: Sequence[float] | np.ndarray,
    n_contracts: int,
    n_intr: int,
    n_stress: int,
    bpr_min: float,
    include_stress: bool,
) -> Tuple[float, int, int]:
    qp = np.asarray(q_plus, dtype=np.float64)
    qm = np.asarray(q_minus, dtype=np.float64)
    active = (qp != 0.0) | (qm != 0.0)
    qp_a = qp[active]
    qm_a = qm[active]
    net_a = qp_a - qm_a

    best = float(bpr_min)
    kind = 0
    best_idx = 0
    if debit > best:
        best = float(debit)
        kind = 1

    if n_intr > 0 and active.any():
        intr_m = np.asarray(intr_mat_flat, dtype=np.float64).reshape(n_intr, n_contracts)[:, active]
        reqs = debit - 100.0 * (intr_m @ net_a)
        idx = int(np.argmax(reqs))
        if float(reqs[idx]) > best:
            best = float(reqs[idx])
            kind = 2
            best_idx = idx

    if include_stress and n_stress > 0 and active.any():
        sp_m = np.asarray(stress_p_flat, dtype=np.float64).reshape(n_stress, n_contracts)[:, active]
        sm_m = np.asarray(stress_m_flat, dtype=np.float64).reshape(n_stress, n_contracts)[:, active]
        reqs = -(sp_m @ qp_a + sm_m @ qm_a)
        idx = int(np.argmax(reqs))
        if float(reqs[idx]) > best:
            best = float(reqs[idx])
            kind = 3
            best_idx = idx

    return best, kind, best_idx


def eval_bpr_stress_max(
    q_plus: Sequence[float] | np.ndarray,
    q_minus: Sequence[float] | np.ndarray,
    debit: float,
    intr_mat_flat: Sequence[float] | np.ndarray,
    stress_p_flat: Sequence[float] | np.ndarray,
    stress_m_flat: Sequence[float] | np.ndarray,
    n_contracts: int,
    n_intr: int,
    n_stress: int,
    bpr_min: float,
    include_stress: bool,
) -> Tuple[float, int, int]:
    if USING_RUST:
        return spx_core.eval_bpr_stress_max_rs(
            np.asarray(q_plus, dtype=np.float64).tolist(),
            np.asarray(q_minus, dtype=np.float64).tolist(),
            float(debit),
            np.asarray(intr_mat_flat, dtype=np.float64).tolist(),
            np.asarray(stress_p_flat, dtype=np.float64).tolist(),
            np.asarray(stress_m_flat, dtype=np.float64).tolist(),
            int(n_contracts),
            int(n_intr),
            int(n_stress),
            float(bpr_min),
            bool(include_stress),
        )
    return eval_bpr_stress_max_numpy(
        q_plus, q_minus, debit, intr_mat_flat, stress_p_flat, stress_m_flat,
        n_contracts, n_intr, n_stress, bpr_min, include_stress,
    )


def verify_fine_grid_numpy(
    f0: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    iv0: Sequence[float] | np.ndarray,
    carry: Sequence[float] | np.ndarray,
    skew_slope: Sequence[float] | np.ndarray,
    exec_buy: Sequence[float] | np.ndarray,
    exec_sell: Sequence[float] | np.ndarray,
    half_spread: Sequence[float] | np.ndarray,
    is_call: Sequence[bool] | np.ndarray,
    qty_signed: Sequence[int] | np.ndarray,
    s0: float,
    sigma_h: float,
    tau_h_tr: float,
    tau_h_cal: float,
    r: float,
    plateau_sd: float,
    plateau_eps_bpr: float,
    core_eps_bpr: float,
    bpr: float,
    beta_s: float,
    eta: float,
    delta_v: float,
    phi_exit: float,
    fee_per_side: float,
    drop_anti_core: bool,
) -> Tuple[bool, float, float]:
    q_arr = np.asarray(qty_signed, dtype=np.int32)
    mask = q_arr != 0
    if not mask.any():
        return True, 0.0, 0.0
    q_a = q_arr[mask].astype(np.float64)
    f0_a = np.asarray(f0, dtype=np.float64)[mask]
    k_a = np.asarray(k, dtype=np.float64)[mask]
    t_rem_tr = np.maximum(np.asarray(t_tr, dtype=np.float64)[mask] - tau_h_tr, 0.0)
    t_rem_cal = np.maximum(np.asarray(t_cal, dtype=np.float64)[mask] - tau_h_cal, 0.0)
    iv0_a = np.asarray(iv0, dtype=np.float64)[mask]
    carry_disc = np.exp(np.asarray(carry, dtype=np.float64)[mask] * tau_h_cal)
    skew_a = np.asarray(skew_slope, dtype=np.float64)[mask]
    eb_a = np.asarray(exec_buy, dtype=np.float64)[mask]
    es_a = np.asarray(exec_sell, dtype=np.float64)[mask]
    hs_a = np.asarray(half_spread, dtype=np.float64)[mask]
    call_a = np.asarray(is_call, dtype=bool)[mask]

    cost_vec = np.where(
        q_a > 0,
        q_a * (100.0 * eb_a + 100.0 * phi_exit * hs_a + 2.0 * fee_per_side),
        (-q_a) * (100.0 * phi_exit * hs_a + 2.0 * fee_per_side - 100.0 * es_a),
    )

    def _eval(z_val: float, bm: float, dv: float) -> float:
        l_val = (z_val * sigma_h) / s0
        spot_z = s0 * math.exp(l_val)
        fwd_z = f0_a * spot_z / (s0 * carry_disc)
        iv = np.clip(iv0_a - eta * skew_a * l_val + bm * beta_s * l_val + dv, 0.04, 2.50)
        val = 100.0 * _black76_price_np(fwd_z, k_a, t_rem_tr, t_rem_cal, r, iv, call_a)
        return float(np.sum(q_a * val - cost_vec))

    req_hard = plateau_eps_bpr * bpr
    req_core = core_eps_bpr * bpr
    steps = int(round((2.0 * plateau_sd) / 0.02))
    worst_viol = 0.0
    worst_z = 0.0

    for si in range(steps + 1):
        z_val = -plateau_sd + si * 0.02
        for bm in (0.0, 1.0):
            viol = req_hard - _eval(z_val, bm, 0.0)
            if viol > worst_viol:
                worst_viol = viol
                worst_z = z_val

    core_z = (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6)
    beta_lo = 0.0 if drop_anti_core else -0.5
    for z_val in core_z:
        for bi in range(20):
            bm = beta_lo + (1.0 - beta_lo) * bi / 19.0
            for di in range(20):
                dv = -delta_v + 2.0 * delta_v * di / 19.0
                if bm < 0.0 and abs(dv) > 0.5 * delta_v:
                    continue
                viol = req_core - _eval(z_val, bm, dv)
                if viol > worst_viol:
                    worst_viol = viol
                    worst_z = z_val

    return worst_viol <= 1.0, float(worst_viol), float(worst_z)


def verify_fine_grid(
    f0: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    iv0: Sequence[float] | np.ndarray,
    carry: Sequence[float] | np.ndarray,
    skew_slope: Sequence[float] | np.ndarray,
    exec_buy: Sequence[float] | np.ndarray,
    exec_sell: Sequence[float] | np.ndarray,
    half_spread: Sequence[float] | np.ndarray,
    is_call: Sequence[bool] | np.ndarray,
    qty_signed: Sequence[int] | np.ndarray,
    s0: float,
    sigma_h: float,
    tau_h_tr: float,
    tau_h_cal: float,
    r: float,
    plateau_sd: float,
    plateau_eps_bpr: float,
    core_eps_bpr: float,
    bpr: float,
    beta_s: float,
    eta: float,
    delta_v: float,
    phi_exit: float,
    fee_per_side: float,
    drop_anti_core: bool,
) -> Tuple[bool, float, float]:
    if USING_RUST:
        return spx_core.verify_fine_grid_rs(
            np.asarray(f0, dtype=np.float64).tolist(),
            np.asarray(k, dtype=np.float64).tolist(),
            np.asarray(t_tr, dtype=np.float64).tolist(),
            np.asarray(t_cal, dtype=np.float64).tolist(),
            np.asarray(iv0, dtype=np.float64).tolist(),
            np.asarray(carry, dtype=np.float64).tolist(),
            np.asarray(skew_slope, dtype=np.float64).tolist(),
            np.asarray(exec_buy, dtype=np.float64).tolist(),
            np.asarray(exec_sell, dtype=np.float64).tolist(),
            np.asarray(half_spread, dtype=np.float64).tolist(),
            np.asarray(is_call, dtype=bool).tolist(),
            [int(q) for q in qty_signed],
            float(s0),
            float(sigma_h),
            float(tau_h_tr),
            float(tau_h_cal),
            float(r),
            float(plateau_sd),
            float(plateau_eps_bpr),
            float(core_eps_bpr),
            float(bpr),
            float(beta_s),
            float(eta),
            float(delta_v),
            float(phi_exit),
            float(fee_per_side),
            bool(drop_anti_core),
        )
    return verify_fine_grid_numpy(
        f0, k, t_tr, t_cal, iv0, carry, skew_slope, exec_buy, exec_sell, half_spread,
        is_call, qty_signed, s0, sigma_h, tau_h_tr, tau_h_cal, r,
        plateau_sd, plateau_eps_bpr, core_eps_bpr, bpr, beta_s, eta, delta_v,
        phi_exit, fee_per_side, drop_anti_core,
    )


def run_mc_paths_numpy(
    f0: Sequence[float],
    k: Sequence[float],
    t_tr: Sequence[float],
    t_cal: Sequence[float],
    iv_entry: Sequence[float],
    carry: Sequence[float],
    skew_slope: Sequence[float],
    exec_entry_usd: Sequence[float],
    exit_slip_fee_usd: Sequence[float],
    is_call: Sequence[bool],
    qty_signed: Sequence[int],
    atm_ratios_flat: Sequence[float],
    step_days: Sequence[float],
    step_dt_tr: Sequence[float],
    step_dt_cal: Sequence[float],
    s0: float,
    r: float,
    iv_atm_e1: float,
    rv_iv: float,
    rho_down: float,
    rho_up: float,
    vol_of_vol: float,
    stickiness: float,
    bpr: float,
    target_usd: float,
    stop_loss_usd: float,
    n_paths: int,
    seed: int,
    n_sample_paths: int,
) -> Tuple[List[float], List[float], List[bool], List[float], List[float], List[float], List[List[float]]]:
    rng = np.random.default_rng(seed)
    n_legs = len(qty_signed)
    n_steps = len(step_days)
    h_years = (step_days[-1] if n_steps else 1.0) / TRADING_DAYS_PER_YEAR
    sigma_h = s0 * iv_atm_e1 * math.sqrt(h_years)

    kappa_v = 4.0
    y0 = math.log(max(iv_atm_e1, 0.04))
    lambda_j = 2.5
    mu_j = -0.025
    sigma_j = 0.035
    k_j = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    t_scale = math.sqrt(4.0 / 6.0)

    f0_a = np.asarray(f0, dtype=np.float64)[None, :]
    k_a = np.asarray(k, dtype=np.float64)[None, :]
    t_tr_a = np.asarray(t_tr, dtype=np.float64)[None, :]
    t_cal_a = np.asarray(t_cal, dtype=np.float64)[None, :]
    iv_e_a = np.asarray(iv_entry, dtype=np.float64)[None, :]
    carry_a = np.asarray(carry, dtype=np.float64)[None, :]
    skew_a = np.asarray(skew_slope, dtype=np.float64)[None, :]
    entry_a = np.asarray(exec_entry_usd, dtype=np.float64)[None, :]
    exit_a = np.asarray(exit_slip_fee_usd, dtype=np.float64)[None, :]
    call_a = np.asarray(is_call, dtype=bool)[None, :]
    q_a = np.asarray(qty_signed, dtype=np.float64)[None, :]
    ratios = np.asarray(atm_ratios_flat, dtype=np.float64).reshape(n_steps, n_legs)

    spot = np.full(n_paths, s0, dtype=np.float64)
    y = np.full(n_paths, y0, dtype=np.float64)
    term_factor = np.zeros(n_paths, dtype=np.float64)
    skew_factor = np.zeros(n_paths, dtype=np.float64)

    exited = np.zeros(n_paths, dtype=bool)
    hit_flags = np.zeros(n_paths, dtype=bool)
    realized = np.zeros(n_paths, dtype=np.float64)
    exit_days = np.full(n_paths, step_days[-1] if n_steps else 1.0, dtype=np.float64)
    roc_grid = np.zeros((n_paths, n_steps), dtype=np.float64)

    elapsed_cal = 0.0
    for st in range(n_steps):
        dt = float(step_dt_tr[st])
        sqrt_dt = math.sqrt(dt)
        z_s = rng.standard_t(6.0, size=n_paths) * t_scale
        z_v = rng.standard_normal(size=n_paths)
        rho = np.where(z_s < 0.0, rho_down, rho_up)

        iv_atm_cur = np.clip(np.exp(y), 0.04, 2.50)
        sig_real = np.clip(iv_atm_cur * rv_iv, 0.03, 2.50)

        n_jumps = rng.poisson(max(lambda_j * dt, 1e-12), size=n_paths)
        jump_sum = np.where(
            n_jumps > 0,
            n_jumps * mu_j + np.sqrt(np.maximum(n_jumps, 0)) * sigma_j * rng.standard_normal(size=n_paths),
            0.0,
        )

        spot *= np.exp(
            (-0.5 * sig_real * sig_real - lambda_j * k_j) * dt
            + sig_real * sqrt_dt * z_s
            + jump_sum
        )

        w_v = rho * z_s + np.sqrt(np.maximum(1.0 - rho * rho, 0.0)) * z_v
        y += kappa_v * (y0 - y) * dt + vol_of_vol * sqrt_dt * w_v
        term_factor = 0.92 * term_factor + 0.012 * sqrt_dt * rng.standard_normal(size=n_paths)
        skew_factor = 0.92 * skew_factor + 0.015 * sqrt_dt * rng.standard_normal(size=n_paths)

        elapsed_tr = float(step_days[st]) / TRADING_DAYS_PER_YEAR
        elapsed_cal += float(step_dt_cal[st])
        log_m = np.log(spot / s0)[:, None]
        atm_mult = (np.clip(np.exp(y), 0.04, 2.50) / max(iv_atm_e1, 0.04))[:, None]

        t_rem_tr = np.maximum(t_tr_a - elapsed_tr, 0.0)
        t_rem_cal = np.maximum(t_cal_a - elapsed_cal, 0.0)
        fwd = f0_a * spot[:, None] / (s0 * np.exp(carry_a * elapsed_cal))
        term_w = np.minimum(np.sqrt(t_rem_tr / 0.12), 1.5) - 1.0
        moneyness = np.log(k_a / spot[:, None])
        iv_leg = np.clip(
            iv_e_a * ratios[st][None, :] * atm_mult
            - stickiness * skew_a * log_m
            + term_factor[:, None] * term_w
            + skew_factor[:, None] * moneyness,
            0.04,
            2.50,
        )
        val = 100.0 * _black76_price_np(
            fwd,
            np.broadcast_to(k_a, (n_paths, n_legs)),
            np.broadcast_to(t_rem_tr, (n_paths, n_legs)),
            np.broadcast_to(t_rem_cal, (n_paths, n_legs)),
            r,
            iv_leg,
            np.broadcast_to(call_a, (n_paths, n_legs)),
        )
        net_pnl = np.sum(q_a * val - entry_a - np.abs(q_a) * exit_a, axis=1)

        newly_hit = (~exited) & (net_pnl >= target_usd)
        newly_stop = (~exited) & (~newly_hit) & (stop_loss_usd < 0.0) & (net_pnl <= stop_loss_usd)
        is_last = st + 1 == n_steps

        hit_flags |= newly_hit
        realized = np.where(newly_hit | newly_stop, net_pnl, realized)
        exit_days = np.where(newly_hit | newly_stop, float(step_days[st]), exit_days)
        exited |= newly_hit | newly_stop
        if is_last:
            realized = np.where(~exited, net_pnl, realized)
            exit_days = np.where(~exited, float(step_days[st]), exit_days)

        shown = np.where(exited, realized, net_pnl)
        roc_grid[:, st] = 100.0 * shown / max(bpr, 1.0)

    terminal_z = np.log(spot / s0) * s0 / max(sigma_h, 1e-6)
    terminal_iv_ratio = np.clip(np.exp(y), 0.04, 2.50) / max(iv_atm_e1, 0.04)

    stride = max(1, n_paths // max(n_sample_paths, 1))
    sampled = roc_grid[::stride][:n_sample_paths].tolist()

    return (
        realized.tolist(),
        exit_days.tolist(),
        hit_flags.tolist(),
        terminal_z.tolist(),
        terminal_iv_ratio.tolist(),
        roc_grid.reshape(-1).tolist(),
        sampled,
    )


def run_mc_paths(
    f0: Sequence[float],
    k: Sequence[float],
    t_tr: Sequence[float],
    t_cal: Sequence[float],
    iv_entry: Sequence[float],
    carry: Sequence[float],
    skew_slope: Sequence[float],
    exec_entry_usd: Sequence[float],
    exit_slip_fee_usd: Sequence[float],
    is_call: Sequence[bool],
    qty_signed: Sequence[int],
    atm_ratios_flat: Sequence[float],
    step_days: Sequence[float],
    step_dt_tr: Sequence[float],
    step_dt_cal: Sequence[float],
    s0: float,
    r: float,
    iv_atm_e1: float,
    rv_iv: float,
    rho_down: float,
    rho_up: float,
    vol_of_vol: float,
    stickiness: float,
    bpr: float,
    target_usd: float,
    stop_loss_usd: float,
    n_paths: int,
    seed: int,
    n_sample_paths: int,
) -> Tuple[List[float], List[float], List[bool], List[float], List[float], List[float], List[List[float]]]:
    if USING_RUST:
        return spx_core.run_mc_paths_rs(
            list(f0), list(k), list(t_tr), list(t_cal), list(iv_entry),
            list(carry), list(skew_slope), list(exec_entry_usd), list(exit_slip_fee_usd),
            list(is_call), [int(q) for q in qty_signed], list(atm_ratios_flat),
            list(step_days), list(step_dt_tr), list(step_dt_cal),
            float(s0), float(r), float(iv_atm_e1), float(rv_iv),
            float(rho_down), float(rho_up), float(vol_of_vol), float(stickiness),
            float(bpr), float(target_usd), float(stop_loss_usd),
            int(n_paths), int(seed), int(n_sample_paths),
        )
    return run_mc_paths_numpy(
        f0, k, t_tr, t_cal, iv_entry, carry, skew_slope, exec_entry_usd, exit_slip_fee_usd,
        is_call, qty_signed, atm_ratios_flat, step_days, step_dt_tr, step_dt_cal,
        s0, r, iv_atm_e1, rv_iv, rho_down, rho_up, vol_of_vol, stickiness,
        bpr, target_usd, stop_loss_usd, n_paths, seed, n_sample_paths,
    )


def build_bpr_stress_numpy(
    f0: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    iv0: Sequence[float] | np.ndarray,
    carry: Sequence[float] | np.ndarray,
    exec_buy: Sequence[float] | np.ndarray,
    exec_sell: Sequence[float] | np.ndarray,
    half_spread: Sequence[float] | np.ndarray,
    is_call: Sequence[bool] | np.ndarray,
    g_stress: Sequence[float] | np.ndarray,
    shocks: Sequence[float] | np.ndarray,
    s0: float,
    rate: float,
    tau_e1_tr: float,
    tau_e1_cal: float,
    phi_exit: float,
    fee_per_side: float,
) -> Tuple[np.ndarray, np.ndarray]:
    f0_a = np.asarray(f0, dtype=np.float64)
    k_a = np.asarray(k, dtype=np.float64)
    tt_a = np.asarray(t_tr, dtype=np.float64)
    tc_a = np.asarray(t_cal, dtype=np.float64)
    iv_a = np.asarray(iv0, dtype=np.float64)
    ca_a = np.asarray(carry, dtype=np.float64)
    eb_a = np.asarray(exec_buy, dtype=np.float64)
    es_a = np.asarray(exec_sell, dtype=np.float64)
    hs_a = np.asarray(half_spread, dtype=np.float64)
    ic_a = np.asarray(is_call, dtype=bool)
    gs_a = np.asarray(g_stress, dtype=np.float64)
    sh_a = np.asarray(shocks, dtype=np.float64)

    nc = len(f0_a)
    n_spots = len(gs_a)
    n_shocks = len(sh_a)
    n_stress = n_spots * n_shocks

    t_rem_tr = np.maximum(0.0, tt_a - float(tau_e1_tr))
    t_rem_cal = np.maximum(0.0, tc_a - float(tau_e1_cal))
    carry_disc = np.exp(ca_a * float(tau_e1_cal))

    spot_grid = np.repeat(gs_a, n_shocks)
    shock_grid = np.tile(sh_a, n_spots)

    fwd_mat = (f0_a[None, :] * spot_grid[:, None]) / (float(s0) * carry_disc[None, :])
    iv_mat = np.clip(iv_a[None, :] + shock_grid[:, None], 0.04, 2.50)

    k_mat = np.broadcast_to(k_a[None, :], (n_stress, nc))
    tt_mat = np.broadcast_to(t_rem_tr[None, :], (n_stress, nc))
    tc_mat = np.broadcast_to(t_rem_cal[None, :], (n_stress, nc))
    s_mat = np.broadcast_to(spot_grid[:, None], (n_stress, nc))
    call_mat = np.broadcast_to(ic_a[None, :], (n_stress, nc))

    val_flat = black76_batch(
        fwd_mat.reshape(-1),
        k_mat.reshape(-1),
        tt_mat.reshape(-1),
        tc_mat.reshape(-1),
        float(rate),
        iv_mat.reshape(-1),
        s_mat.reshape(-1),
        call_mat.reshape(-1),
    )[0]
    val_mat = 100.0 * val_flat.reshape(n_stress, nc)

    buy_cost = (100.0 * eb_a + 100.0 * float(phi_exit) * hs_a + 2.0 * float(fee_per_side))[None, :]
    sell_net = (100.0 * es_a - 100.0 * float(phi_exit) * hs_a - 2.0 * float(fee_per_side))[None, :]
    return val_mat - buy_cost, sell_net - val_mat


def build_bpr_stress(
    f0: Sequence[float] | np.ndarray,
    k: Sequence[float] | np.ndarray,
    t_tr: Sequence[float] | np.ndarray,
    t_cal: Sequence[float] | np.ndarray,
    iv0: Sequence[float] | np.ndarray,
    carry: Sequence[float] | np.ndarray,
    exec_buy: Sequence[float] | np.ndarray,
    exec_sell: Sequence[float] | np.ndarray,
    half_spread: Sequence[float] | np.ndarray,
    is_call: Sequence[bool] | np.ndarray,
    g_stress: Sequence[float] | np.ndarray,
    shocks: Sequence[float] | np.ndarray,
    s0: float,
    rate: float,
    tau_e1_tr: float,
    tau_e1_cal: float,
    phi_exit: float,
    fee_per_side: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if USING_RUST and hasattr(spx_core, "build_bpr_stress_rs"):
        nc = len(f0)
        n_stress = len(g_stress) * len(shocks)
        sp_flat, sm_flat = spx_core.build_bpr_stress_rs(
            np.asarray(f0, dtype=np.float64).tolist(),
            np.asarray(k, dtype=np.float64).tolist(),
            np.asarray(t_tr, dtype=np.float64).tolist(),
            np.asarray(t_cal, dtype=np.float64).tolist(),
            np.asarray(iv0, dtype=np.float64).tolist(),
            np.asarray(carry, dtype=np.float64).tolist(),
            np.asarray(exec_buy, dtype=np.float64).tolist(),
            np.asarray(exec_sell, dtype=np.float64).tolist(),
            np.asarray(half_spread, dtype=np.float64).tolist(),
            [bool(x) for x in is_call],
            np.asarray(g_stress, dtype=np.float64).tolist(),
            np.asarray(shocks, dtype=np.float64).tolist(),
            float(s0),
            float(rate),
            float(tau_e1_tr),
            float(tau_e1_cal),
            float(phi_exit),
            float(fee_per_side),
        )
        return (
            np.asarray(sp_flat, dtype=np.float64).reshape(n_stress, nc),
            np.asarray(sm_flat, dtype=np.float64).reshape(n_stress, nc),
        )
    return build_bpr_stress_numpy(
        f0, k, t_tr, t_cal, iv0, carry, exec_buy, exec_sell, half_spread, is_call,
        g_stress, shocks, s0, rate, tau_e1_tr, tau_e1_cal, phi_exit, fee_per_side,
    )


def discover_rust_candidates(
    exp_idx: Sequence[int],
    strike: Sequence[float],
    f0: Sequence[float],
    t_tr: Sequence[float],
    t_cal: Sequence[float],
    iv: Sequence[float],
    carry: Sequence[float],
    bid: Sequence[float],
    ask: Sequence[float],
    mid: Sequence[float],
    delta: Sequence[float],
    theta_per_td: Sequence[float],
    volga: Sequence[float],
    is_call: Sequence[bool],
    exp_t_tr: Sequence[float],
    exp_t_cal: Sequence[float],
    exp_atm_iv: Sequence[float],
    exp_dte_tr: Sequence[float],
    s0: float,
    rate: float,
    phi_entry: float,
    phi_exit: float,
    fee_per_side: float,
    rv_iv_ratio: float,
    beta_s: float,
    bpr_min: float,
    bpr_cap: float,
    bpr_conservative: bool,
    velocity_on: bool,
    rho_min: float,
    theta_min: float,
    short_front_theta: bool,
    include_triples: bool,
    drop_anti_core: bool,
    min_legs: int,
    max_legs: int,
    max_qty: int,
    hold_grid: Sequence[int],
) -> Optional[List[Tuple[List[Tuple[int, int]], int, str, float]]]:
    if not (USING_RUST and hasattr(spx_core, "discover_rust_candidates_rs")):
        return None
    return spx_core.discover_rust_candidates_rs(
        [int(x) for x in exp_idx],
        [float(x) for x in strike],
        [float(x) for x in f0],
        [float(x) for x in t_tr],
        [float(x) for x in t_cal],
        [float(x) for x in iv],
        [float(x) for x in carry],
        [float(x) for x in bid],
        [float(x) for x in ask],
        [float(x) for x in mid],
        [float(x) for x in delta],
        [float(x) for x in theta_per_td],
        [float(x) for x in volga],
        [bool(x) for x in is_call],
        [float(x) for x in exp_t_tr],
        [float(x) for x in exp_t_cal],
        [float(x) for x in exp_atm_iv],
        [float(x) for x in exp_dte_tr],
        float(s0),
        float(rate),
        float(phi_entry),
        float(phi_exit),
        float(fee_per_side),
        float(rv_iv_ratio),
        float(beta_s),
        float(bpr_min),
        float(bpr_cap),
        bool(bpr_conservative),
        bool(velocity_on),
        float(rho_min),
        float(theta_min),
        bool(short_front_theta),
        bool(include_triples),
        bool(drop_anti_core),
        int(min_legs),
        int(max_legs),
        int(max_qty),
        [int(x) for x in hold_grid],
    )
