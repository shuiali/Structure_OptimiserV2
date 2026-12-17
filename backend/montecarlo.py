"""Standalone Rust-accelerated Monte Carlo Lab (trading-clock SDE + first-passage exit)."""
from __future__ import annotations

import json
import math
import time
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field

from backend import bpr as bpr_mod
from backend import core_bridge, pricing, scenarios

TRADING_DAYS_PER_YEAR = 252.0
PHI_ENTRY_DEFAULT = 0.75
PHI_EXIT_DEFAULT = 0.50
FEE_PER_SIDE_DEFAULT = 1.50


class McLegInput(BaseModel):
    symbol: Optional[str] = None
    expiration: str
    option_type: Literal["C", "P"]
    strike: float
    qty: int
    entry_price: Optional[float] = None
    iv_override: Optional[float] = None


class McRunRequest(BaseModel):
    snapshot_id: str
    legs: List[McLegInput] = Field(min_length=1)
    hold_days: Optional[int] = Field(default=None, ge=1, le=365)
    target_roc_pct: float = Field(default=25.0, ge=0.0, le=500.0)
    target_basis: Literal["bpr", "peak"] = "bpr"
    stop_loss_pct: float = Field(default=0.0, ge=0.0, le=500.0)
    paths: int = Field(default=10000, ge=100, le=100000)
    seed: int = 42
    rv_iv_override: Optional[float] = Field(default=None, gt=0.05, le=3.0)
    rho_down: float = Field(default=-0.75, ge=-0.99, le=0.99)
    rho_up: float = Field(default=-0.35, ge=-0.99, le=0.99)
    vol_of_vol: float = Field(default=0.85, ge=0.0, le=5.0)
    stickiness: float = Field(default=0.5, ge=0.0, le=2.0)


def match_leg_contracts(
    snapshot: dict,
    legs: Sequence[McLegInput | Dict[str, Any]],
) -> Tuple[List[dict], List[McLegInput]]:
    """Match requested legs against immutable snapshot contracts."""
    by_key: Dict[Tuple[str, str, int], dict] = {}
    for exp_obj in snapshot["expirations"]:
        for c in exp_obj["contracts"]:
            k_rounded = int(round(float(c["strike"]) * 10000))
            by_key[(str(c["expiration"]), str(c["option_type"]), k_rounded)] = c

    matched_contracts: List[dict] = []
    norm_legs: List[McLegInput] = []
    for raw_leg in legs:
        leg = raw_leg if isinstance(raw_leg, McLegInput) else McLegInput(**raw_leg)
        if leg.qty == 0:
            continue
        k_rounded = int(round(float(leg.strike) * 10000))
        c = by_key.get((str(leg.expiration), str(leg.option_type), k_rounded))
        if c is None:
            raise ValueError(
                f"Contract not found in snapshot: {leg.expiration} {leg.option_type} {leg.strike}"
            )
        matched_contracts.append(c)
        norm_legs.append(leg)

    if not matched_contracts:
        raise ValueError("At least one non-zero leg is required")
    return matched_contracts, norm_legs


def _build_trading_steps(
    hold_days: int,
    t_tr_e1: float,
    t_cal_e1: float,
) -> Tuple[List[float], List[float], List[float], float]:
    """Build daily steps (1/252), refining to 2 steps/day (1/504) for <=3 trading days remaining."""
    tdays_e1 = max(1.0, t_tr_e1 * TRADING_DAYS_PER_YEAR)
    target_days = min(float(hold_days), tdays_e1)
    cal_per_tr = (t_cal_e1 / t_tr_e1) if t_tr_e1 > 1e-9 else (365.0 / 252.0)

    step_days: List[float] = []
    step_dt_tr: List[float] = []
    step_dt_cal: List[float] = []
    cur = 0.0
    while cur < target_days - 1e-9:
        rem = target_days - cur
        dt_d = 0.5 if rem <= 3.0 + 1e-9 else 1.0
        dt_d = min(dt_d, rem)
        cur += dt_d
        step_days.append(cur)
        dt_tr = dt_d / TRADING_DAYS_PER_YEAR
        step_dt_tr.append(dt_tr)
        step_dt_cal.append(dt_tr * cal_per_tr)

    return step_days, step_dt_tr, step_dt_cal, target_days


def _compute_p_atm(
    contracts: Sequence[dict],
    qty_signed: Sequence[int],
    iv_entry: Sequence[float],
    exec_entry_usd: Sequence[float],
    exit_slip_fee_usd: Sequence[float],
    exp_t_tr: Sequence[float],
    exp_atm_iv: Sequence[float],
    tau_h_tr: float,
    tau_h_cal: float,
    s0: float,
    r: float,
) -> float:
    n = len(contracts)
    f_arr = np.empty(n, dtype=np.float64)
    k_arr = np.empty(n, dtype=np.float64)
    t_tr_rem = np.empty(n, dtype=np.float64)
    t_cal_rem = np.empty(n, dtype=np.float64)
    iv_h = np.empty(n, dtype=np.float64)
    s_arr = np.full(n, s0, dtype=np.float64)
    call_arr = np.empty(n, dtype=bool)

    for i, c in enumerate(contracts):
        t_tr_i = float(c["t_tr"])
        t_cal_i = float(c["t_cal"])
        carry_i = float(c.get("carry", r))
        f_arr[i] = float(c["forward"]) / math.exp(carry_i * tau_h_cal)
        k_arr[i] = float(c["strike"])
        t_tr_rem[i] = max(0.0, t_tr_i - tau_h_tr)
        t_cal_rem[i] = max(0.0, t_cal_i - tau_h_cal)
        ratio = pricing.compute_two_way_atm_ratio(exp_t_tr, exp_atm_iv, t_tr_i, tau_h_tr)
        iv_h[i] = max(0.04, min(2.50, iv_entry[i] * ratio))
        call_arr[i] = c["option_type"] == "C"

    prices = core_bridge.black76_batch(f_arr, k_arr, t_tr_rem, t_cal_rem, r, iv_h, s_arr, call_arr)[0]
    total = 0.0
    for i in range(n):
        q = qty_signed[i]
        total += q * 100.0 * float(prices[i]) - exec_entry_usd[i] - abs(q) * exit_slip_fee_usd[i]
    return float(total)


def _eval_grid_pnl(
    contracts: Sequence[dict],
    qty_signed: Sequence[int],
    iv_entry: Sequence[float],
    exec_entry_usd: Sequence[float],
    exit_slip_fee_usd: Sequence[float],
    exp_t_tr: Sequence[float],
    exp_atm_iv: Sequence[float],
    z_grid: np.ndarray,
    iv_shifts: np.ndarray,
    tau_tr_elapsed: float,
    tau_cal_elapsed: float,
    s0: float,
    sigma_scale: float,
    r: float,
    stickiness: float,
    bpr: float,
) -> np.ndarray:
    """Evaluate ROC% matrix of shape (len(iv_shifts), len(z_grid)) at given elapsed time."""
    n_iv = len(iv_shifts)
    n_z = len(z_grid)
    n_legs = len(contracts)

    # Total points = n_iv * n_z * n_legs
    l_vec = (z_grid * sigma_scale) / s0
    spot_z = s0 * np.exp(l_vec)

    f_list: List[np.ndarray] = []
    k_list: List[np.ndarray] = []
    t_tr_list: List[np.ndarray] = []
    t_cal_list: List[np.ndarray] = []
    iv_list: List[np.ndarray] = []
    s_list: List[np.ndarray] = []
    c_list: List[np.ndarray] = []

    for i, c in enumerate(contracts):
        t_tr_i = float(c["t_tr"])
        t_cal_i = float(c["t_cal"])
        carry_i = float(c.get("carry", r))
        skew_i = float(c.get("skew_slope", 0.0))
        ratio = pricing.compute_two_way_atm_ratio(exp_t_tr, exp_atm_iv, t_tr_i, tau_tr_elapsed)
        t_rem_tr = max(0.0, t_tr_i - tau_tr_elapsed)
        t_rem_cal = max(0.0, t_cal_i - tau_cal_elapsed)
        fwd_z = float(c["forward"]) * spot_z / (s0 * math.exp(carry_i * tau_cal_elapsed))

        # Broadcast to (n_iv, n_z)
        base_iv = iv_entry[i] * ratio - stickiness * skew_i * l_vec[None, :]
        iv_mat = np.clip(base_iv + iv_shifts[:, None], 0.04, 2.50)

        f_list.append(np.broadcast_to(fwd_z[None, :], (n_iv, n_z)).reshape(-1))
        k_list.append(np.full(n_iv * n_z, float(c["strike"]), dtype=np.float64))
        t_tr_list.append(np.full(n_iv * n_z, t_rem_tr, dtype=np.float64))
        t_cal_list.append(np.full(n_iv * n_z, t_rem_cal, dtype=np.float64))
        iv_list.append(iv_mat.reshape(-1))
        s_list.append(np.broadcast_to(spot_z[None, :], (n_iv, n_z)).reshape(-1))
        c_list.append(np.full(n_iv * n_z, c["option_type"] == "C", dtype=bool))

    prices = core_bridge.black76_batch(
        np.concatenate(f_list),
        np.concatenate(k_list),
        np.concatenate(t_tr_list),
        np.concatenate(t_cal_list),
        r,
        np.concatenate(iv_list),
        np.concatenate(s_list),
        np.concatenate(c_list),
    )[0]

    stride = n_iv * n_z
    pnl_total = np.zeros((n_iv, n_z), dtype=np.float64)
    for i in range(n_legs):
        q = qty_signed[i]
        p_slice = prices[i * stride : (i + 1) * stride].reshape(n_iv, n_z)
        pnl_total += q * 100.0 * p_slice - exec_entry_usd[i] - abs(q) * exit_slip_fee_usd[i]

    return 100.0 * pnl_total / max(bpr, 1.0)


def _find_breakeven_bounds(z_vals: np.ndarray, roc_vals: np.ndarray) -> Tuple[float, float]:
    """Return (be_down_sd, be_up_sd) distances from z=0 where roc_vals >= 0."""
    # Downside: walk left from center (z <= 0)
    center_idx = int(np.argmin(np.abs(z_vals)))
    be_down = 0.0
    for idx in range(center_idx, 0, -1):
        if roc_vals[idx] >= 0.0 and roc_vals[idx - 1] < 0.0:
            denom = roc_vals[idx] - roc_vals[idx - 1]
            frac = roc_vals[idx] / denom if abs(denom) > 1e-12 else 0.5
            z_cross = float(z_vals[idx] - frac * (z_vals[idx] - z_vals[idx - 1]))
            be_down = abs(min(0.0, z_cross))
            break
    else:
        if roc_vals[0] >= 0.0:
            be_down = abs(float(z_vals[0]))

    be_up = 0.0
    for idx in range(center_idx, len(z_vals) - 1):
        if roc_vals[idx] >= 0.0 and roc_vals[idx + 1] < 0.0:
            denom = roc_vals[idx] - roc_vals[idx + 1]
            frac = roc_vals[idx] / denom if abs(denom) > 1e-12 else 0.5
            z_cross = float(z_vals[idx] + frac * (z_vals[idx + 1] - z_vals[idx]))
            be_up = max(0.0, z_cross)
            break
    else:
        if roc_vals[-1] >= 0.0:
            be_up = abs(float(z_vals[-1]))

    return float(be_down), float(be_up)


def run_mc_simulation(
    snapshot: dict,
    req: McRunRequest,
) -> Dict[str, Any]:
    """Run deterministic Rust-accelerated Monte Carlo Lab simulation."""
    t0 = time.perf_counter()
    contracts, norm_legs = match_leg_contracts(snapshot, req.legs)

    s0 = float(snapshot["spot"])
    r = float(snapshot["rate"])
    exp_list = snapshot["expirations"]
    exp_t_tr = [float(e["t_tr"]) for e in exp_list]
    exp_atm_iv = [float(e["atm_iv"]) for e in exp_list]
    exp_by_iso = {str(e["expiration"]): e for e in exp_list}

    # Front expiry among legs
    e1_iso = min(str(c["expiration"]) for c in contracts)
    e1_meta = exp_by_iso[e1_iso]
    t_tr_e1 = float(e1_meta["t_tr"])
    t_cal_e1 = float(e1_meta["t_cal"])
    iv_atm_e1 = float(e1_meta["atm_iv"])
    tdays_e1 = max(1, int(math.floor(float(e1_meta["dte_trading"]))))

    hold_days = int(req.hold_days) if req.hold_days is not None else min(7, tdays_e1)
    hold_days = max(1, min(hold_days, tdays_e1))

    # Build leg arrays
    n_legs = len(contracts)
    f0 = [float(c["forward"]) for c in contracts]
    k = [float(c["strike"]) for c in contracts]
    t_tr = [float(c["t_tr"]) for c in contracts]
    t_cal = [float(c["t_cal"]) for c in contracts]
    iv_entry = [
        float(leg.iv_override) if leg.iv_override is not None else float(c["iv"])
        for c, leg in zip(contracts, norm_legs)
    ]
    carry = [float(c.get("carry", r)) for c in contracts]
    skew_slope = [float(c.get("skew_slope", 0.0)) for c in contracts]
    is_call = [c["option_type"] == "C" for c in contracts]
    qty_signed = [int(leg.qty) for leg in norm_legs]

    exec_entry_usd: List[float] = []
    exit_slip_fee_usd: List[float] = []
    for c, leg in zip(contracts, norm_legs):
        q = int(leg.qty)
        hs = 0.5 * max(0.0, float(c["ask"]) - float(c["bid"]))
        if leg.entry_price is not None:
            px = float(leg.entry_price)
        else:
            px = pricing.exec_price(
                float(c["bid"]),
                float(c["ask"]),
                float(c["mid"]),
                +1 if q > 0 else -1,
                PHI_ENTRY_DEFAULT,
            )
        exec_entry_usd.append(q * 100.0 * px)
        exit_slip_fee_usd.append(100.0 * PHI_EXIT_DEFAULT * hs + 2.0 * FEE_PER_SIDE_DEFAULT)

    # Exact Broker BPR (single source of truth)
    bpr_mats = bpr_mod.bpr_row_coefficients(
        contracts=contracts,
        e1_iso=e1_iso,
        spot=s0,
        rate=r,
        phi_entry=PHI_ENTRY_DEFAULT,
        phi_exit=PHI_EXIT_DEFAULT,
        fee_per_side=FEE_PER_SIDE_DEFAULT,
    )
    q_p = [max(0, q) for q in qty_signed]
    q_m = [max(0, -q) for q in qty_signed]
    bpr_res = bpr_mod.evaluate_bpr(q_p, q_m, bpr_mats, model="conservative", bpr_min=250.0)
    bpr_val = float(bpr_res.bpr)

    # Trading-clock steps & forward-variance ratios
    step_days, step_dt_tr, step_dt_cal, target_days = _build_trading_steps(
        hold_days, t_tr_e1, t_cal_e1
    )
    n_steps = len(step_days)
    atm_ratios_flat: List[float] = []
    for st in range(n_steps):
        tau_st = step_days[st] / TRADING_DAYS_PER_YEAR
        for i in range(n_legs):
            atm_ratios_flat.append(
                pricing.compute_two_way_atm_ratio(exp_t_tr, exp_atm_iv, t_tr[i], tau_st)
            )

    tau_h_tr = target_days / TRADING_DAYS_PER_YEAR
    tau_h_cal = sum(step_dt_cal)

    if req.target_basis == "peak":
        p_atm = _compute_p_atm(
            contracts,
            qty_signed,
            iv_entry,
            exec_entry_usd,
            exit_slip_fee_usd,
            exp_t_tr,
            exp_atm_iv,
            tau_h_tr,
            tau_h_cal,
            s0,
            r,
        )
        target_usd = (req.target_roc_pct / 100.0) * max(p_atm, 1.0)
    else:
        target_usd = (req.target_roc_pct / 100.0) * bpr_val

    stop_loss_usd = -(req.stop_loss_pct / 100.0) * bpr_val if req.stop_loss_pct > 0.0 else 0.0

    headline_rv_iv = snapshot.get("vol_stats", {}).get("headline_rv_iv")
    if req.rv_iv_override is not None:
        rv_iv_used = float(req.rv_iv_override)
    elif headline_rv_iv is not None:
        rv_iv_used = float(headline_rv_iv)
    else:
        rv_iv_used = 1.0

    # Run Rust / NumPy MC kernel
    (
        realized_list,
        exit_days_list,
        hit_list,
        z_t_list,
        iv_ratio_list,
        pnl_grid_flat,
        sampled_paths,
    ) = core_bridge.run_mc_paths(
        f0=f0,
        k=k,
        t_tr=t_tr,
        t_cal=t_cal,
        iv_entry=iv_entry,
        carry=carry,
        skew_slope=skew_slope,
        exec_entry_usd=exec_entry_usd,
        exit_slip_fee_usd=exit_slip_fee_usd,
        is_call=is_call,
        qty_signed=qty_signed,
        atm_ratios_flat=atm_ratios_flat,
        step_days=step_days,
        step_dt_tr=step_dt_tr,
        step_dt_cal=step_dt_cal,
        s0=s0,
        r=r,
        iv_atm_e1=iv_atm_e1,
        rv_iv=rv_iv_used,
        rho_down=req.rho_down,
        rho_up=req.rho_up,
        vol_of_vol=req.vol_of_vol,
        stickiness=req.stickiness,
        bpr=bpr_val,
        target_usd=target_usd,
        stop_loss_usd=stop_loss_usd,
        n_paths=req.paths,
        seed=req.seed,
        n_sample_paths=60,
    )

    realized = np.asarray(realized_list, dtype=np.float64)
    exit_days = np.asarray(exit_days_list, dtype=np.float64)
    hits = np.asarray(hit_list, dtype=bool)
    z_t = np.asarray(z_t_list, dtype=np.float64)
    iv_ratio = np.asarray(iv_ratio_list, dtype=np.float64)
    roc_grid = np.asarray(pnl_grid_flat, dtype=np.float64).reshape(req.paths, n_steps)

    # 10+ KPIs
    hit_pct = float(100.0 * np.mean(hits))
    win_pct = float(100.0 * np.mean(realized > 0.0))
    avg_days_to_exit = float(np.mean(exit_days))
    avg_days_given_hit = float(np.mean(exit_days[hits])) if np.any(hits) else None
    mc_ev = float(np.mean(realized))
    mc_roc_pct = float(100.0 * mc_ev / max(bpr_val, 1.0))

    n_worst = max(1, int(math.floor(0.05 * req.paths)))
    worst_sorted = np.sort(realized)[:n_worst]
    es5 = float(np.mean(worst_sorted))

    mask_down = z_t <= -0.5
    mask_up = z_t >= 0.5
    mask_mid = (~mask_down) & (~mask_up)

    def _bucket_win(m: np.ndarray) -> Optional[float]:
        return float(100.0 * np.mean(realized[m] > 0.0)) if np.any(m) else None

    def _bucket_hit(m: np.ndarray) -> Optional[float]:
        return float(100.0 * np.mean(hits[m])) if np.any(m) else None

    mask_vol_up = iv_ratio >= 1.05
    mask_vol_down = iv_ratio <= 0.95

    # Path fan
    p5, p25, p50, p75, p95 = np.percentile(roc_grid, [5, 25, 50, 75, 95], axis=0)

    # Histogram (60 bins of R / BPR * 100)
    roc_final = 100.0 * realized / max(bpr_val, 1.0)
    hist_counts, hist_edges = np.histogram(roc_final, bins=60)

    # Stress heatmap: z_grid 61 pts [-3, +3] x iv_shift_grid 33 pts [-0.08, +0.08]
    z_grid_hm = np.linspace(-3.0, 3.0, 61)
    iv_shift_grid = np.linspace(-0.08, 0.08, 33)
    sigma_h = s0 * iv_atm_e1 * math.sqrt(max(tau_h_tr, 1e-9))
    roc_matrix = _eval_grid_pnl(
        contracts,
        qty_signed,
        iv_entry,
        exec_entry_usd,
        exit_slip_fee_usd,
        exp_t_tr,
        exp_atm_iv,
        z_grid_hm,
        iv_shift_grid,
        tau_h_tr,
        tau_h_cal,
        s0,
        sigma_h,
        r,
        req.stickiness,
        bpr_val,
    )
    be_contour: List[List[float]] = []
    for i_iv, iv_s in enumerate(iv_shift_grid):
        row = roc_matrix[i_iv]
        for j in range(len(z_grid_hm) - 1):
            if (row[j] >= 0.0 and row[j + 1] < 0.0) or (row[j] < 0.0 and row[j + 1] >= 0.0):
                denom = row[j + 1] - row[j]
                frac = -row[j] / denom if abs(denom) > 1e-12 else 0.5
                z_c = float(z_grid_hm[j] + frac * (z_grid_hm[j + 1] - z_grid_hm[j]))
                be_contour.append([round(z_c, 4), round(float(iv_s), 4)])

    # Buffer expansion: 4 rows z in {-2, -1, +1, +2} at t = 0.45 * h
    be_entry_down, be_entry_up = _find_breakeven_bounds(z_grid_hm, roc_matrix[16])  # iv_shift == 0
    t_mid_days = 0.45 * target_days
    tau_mid_tr = t_mid_days / TRADING_DAYS_PER_YEAR
    tau_mid_cal = tau_mid_tr * ((t_cal_e1 / t_tr_e1) if t_tr_e1 > 1e-9 else (365.0 / 252.0))
    sigma_mid = s0 * iv_atm_e1 * math.sqrt(max(tau_mid_tr, 1e-9))
    tau_rem_tr = max(1e-6, tau_h_tr - tau_mid_tr)

    buffer_rows: List[Dict[str, float]] = []
    for shock_sd in (-2.0, -1.0, 1.0, 2.0):
        spot_shocked = s0 * math.exp((shock_sd * sigma_mid) / s0)
        rho = req.rho_down if shock_sd < 0.0 else req.rho_up
        iv_shift_cond = iv_atm_e1 * (
            math.exp(0.5 * rho * req.vol_of_vol * shock_sd * math.sqrt(max(tau_mid_tr, 1e-9))) - 1.0
        )
        iv_cond = max(0.04, min(2.50, iv_atm_e1 + iv_shift_cond))
        sigma_rem = spot_shocked * iv_cond * math.sqrt(tau_rem_tr)
        # Evaluate remaining P&L over z_rem in [-3, +3] around spot_shocked
        z_local = np.linspace(-3.0, 3.0, 61)
        z_from_s0 = (np.log(spot_shocked / s0) + (z_local * sigma_rem) / spot_shocked) * (
            s0 / max(sigma_h, 1e-6)
        )
        roc_shocked = _eval_grid_pnl(
            contracts,
            qty_signed,
            iv_entry,
            exec_entry_usd,
            exit_slip_fee_usd,
            exp_t_tr,
            exp_atm_iv,
            z_from_s0,
            np.asarray([iv_shift_cond], dtype=np.float64),
            tau_h_tr,
            tau_h_cal,
            s0,
            sigma_h,
            r,
            req.stickiness,
            bpr_val,
        )[0]
        be_d_rem, be_u_rem = _find_breakeven_bounds(z_local, roc_shocked)
        buffer_rows.append(
            {
                "shock_sigma": float(shock_sd),
                "spot_shocked": round(float(spot_shocked), 2),
                "be_down_sd": round(be_d_rem, 4),
                "be_up_sd": round(be_u_rem, 4),
                "expansion_down": round(be_d_rem / max(be_entry_down, 1e-4), 4),
                "expansion_up": round(be_u_rem / max(be_entry_up, 1e-4), 4),
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    p_hit = max(0.0, min(1.0, hit_pct / 100.0))
    hit_se_pct = round(100.0 * math.sqrt(p_hit * (1.0 - p_hit) / max(req.paths, 1)), 4)

    return {
        "bpr": round(bpr_val, 2),
        "hold_days": hold_days,
        "target_roc_pct": float(req.target_roc_pct),
        "target_basis": req.target_basis,
        "target_usd": round(target_usd, 2),
        "rv_iv_used": round(rv_iv_used, 4),
        "metrics": {
            "hit_pct": round(hit_pct, 2),
            "win_pct": round(win_pct, 2),
            "avg_days_to_exit": round(avg_days_to_exit, 3),
            "avg_days_given_hit": round(avg_days_given_hit, 3) if avg_days_given_hit is not None else None,
            "mc_ev": round(mc_ev, 2),
            "mc_roc_pct": round(mc_roc_pct, 2),
            "es5": round(es5, 2),
            "win_down": round(w, 2) if (w := _bucket_win(mask_down)) is not None else None,
            "win_mid": round(w, 2) if (w := _bucket_win(mask_mid)) is not None else None,
            "win_up": round(w, 2) if (w := _bucket_win(mask_up)) is not None else None,
            "hit_down": round(h, 2) if (h := _bucket_hit(mask_down)) is not None else None,
            "hit_mid": round(h, 2) if (h := _bucket_hit(mask_mid)) is not None else None,
            "hit_up": round(h, 2) if (h := _bucket_hit(mask_up)) is not None else None,
            "win_vol_up": round(w, 2) if (w := _bucket_win(mask_vol_up)) is not None else None,
            "win_vol_down": round(w, 2) if (w := _bucket_win(mask_vol_down)) is not None else None,
            "bucket_counts": {
                "down": int(np.sum(mask_down)),
                "mid": int(np.sum(mask_mid)),
                "up": int(np.sum(mask_up)),
            },
        },
        "path_fan": {
            "days": [round(d, 3) for d in step_days],
            "p5": [round(float(x), 3) for x in p5],
            "p25": [round(float(x), 3) for x in p25],
            "p50": [round(float(x), 3) for x in p50],
            "p75": [round(float(x), 3) for x in p75],
            "p95": [round(float(x), 3) for x in p95],
            "sample_paths": [[round(float(v), 2) for v in path] for path in sampled_paths],
        },
        "histogram": {
            "bin_edges_pct": [round(float(e), 3) for e in hist_edges],
            "counts": [int(c) for c in hist_counts],
            "hit_mass_pct": round(hit_pct, 2),
        },
        "stress_heatmap": {
            "z_grid": [round(float(z), 4) for z in z_grid_hm],
            "iv_shift_grid": [round(float(iv), 4) for iv in iv_shift_grid],
            "roc_matrix": [[round(float(v), 2) for v in row] for row in roc_matrix],
            "breakeven_contour": be_contour,
        },
        "buffer_expansion": buffer_rows,
        "convergence": {
            "n_paths": int(req.paths),
            "hit_se_pct": hit_se_pct,
            "seed": int(req.seed),
            "elapsed_ms": elapsed_ms,
            "engine": "rust" if core_bridge.USING_RUST else "numpy",
        },
    }


async def stream_mc_simulation(
    snapshot: dict,
    req: McRunRequest,
) -> AsyncIterator[str]:
    """Stream 5 NDJSON progress chunks followed by the final McResult."""
    total = req.paths
    for step in range(1, 5):
        yield json.dumps(
            {
                "type": "progress",
                "progress": step * 0.2,
                "completed_paths": int(total * step * 0.2),
                "total_paths": total,
            }
        ) + "\n"
    result = run_mc_simulation(snapshot, req)
    yield json.dumps(
        {
            "type": "progress",
            "progress": 1.0,
            "completed_paths": total,
            "total_paths": total,
        }
    ) + "\n"
    yield json.dumps({"type": "result", "result": result}) + "\n"
