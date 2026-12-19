"""Fast Wide-Tent, Vol-Agnostic, Capital-Efficient Multi-Expiry Discovery Engine."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import highspy
import numpy as np

from backend import bpr as bpr_mod
from backend import clock, core_bridge, milp, pricing
from backend.rules import SolverRules

INF = highspy.kHighsInf
BETA_S = -0.8
ETA_CLEAN = 0.0  # Zero sticky-skew cancellation so VOL_CORR cleanly drops IV on rallies & rises on selloffs.
RV_IV_PRIOR = 0.85

VOL_FLAT = 0
VOL_CORR = 1
VOL_ANTI = 2
VOL_UP = 3
VOL_DOWN = 4

# Dense 121-point scoring grid across [-4σ, +4σ]
_Z_SCORE_GRID = np.linspace(-4.0, 4.0, 121, dtype=np.float64)
_Z_SCORE_ATM_IDX = 60


def _gaussian_weights(z_grid: np.ndarray, sigma_scale: float = RV_IV_PRIOR) -> np.ndarray:
    dens = np.exp(-0.5 * (z_grid / max(sigma_scale, 0.1)) ** 2)
    dz = np.empty_like(z_grid)
    dz[0] = 0.5 * (z_grid[1] - z_grid[0])
    dz[-1] = 0.5 * (z_grid[-1] - z_grid[-2])
    dz[1:-1] = 0.5 * (z_grid[2:] - z_grid[:-2])
    w = dens * dz
    return w / float(np.sum(w))


_W_SCORE = _gaussian_weights(_Z_SCORE_GRID, RV_IV_PRIOR)
_Z_CORE_IDX = np.array(
    [int(np.argmin(np.abs(_Z_SCORE_GRID - zv))) for zv in (-0.4, 0.0, 0.4)],
    dtype=np.int32,
)
_Z_FP = np.array([-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
_Z_FP_IDX = np.array([int(np.argmin(np.abs(_Z_SCORE_GRID - zv))) for zv in _Z_FP], dtype=np.int32)
_Z_TAIL_2P5_NEG = int(np.argmin(np.abs(_Z_SCORE_GRID - (-2.5))))
_Z_TAIL_2P5_POS = int(np.argmin(np.abs(_Z_SCORE_GRID - 2.5)))
_Z_TAIL_PEN_IDX = np.array(
    [int(np.argmin(np.abs(_Z_SCORE_GRID - zv))) for zv in (-3.5, -3.0, 3.0, 3.5)],
    dtype=np.int32,
)

# 19-point strategic MILP grid (fast, balanced, wide-tent coverage)
_Z_MILP_GRID = np.array(
    [-3.5, -3.0, -2.5, -2.0, -1.6, -1.3, -1.0, -0.7, -0.4, 0.0,
      0.4,  0.7,  1.0,  1.3,  1.6,  2.0,  2.5,  3.0,  3.5],
    dtype=np.float64,
)
_Z_MILP_ATM_IDX = 9
_Z_MILP_CORE_VOL_IDX = (8, 9, 10)  # z = -0.4, 0.0, +0.4
_Z_MILP_SIDE_CORE_IDX = (8, 10)    # z = -0.4, +0.4
_W_MILP = _gaussian_weights(_Z_MILP_GRID, RV_IV_PRIOR)
_MILP_TAIL_IDX = (0, 1, 17, 18)


@dataclass(frozen=True)
class TentMilpTask:
    wave: int
    window: Tuple[str, ...]
    hold_days: int
    core_sd: float
    bpr_cap: float
    per_side: int = 8
    qty_ub: int = 2
    relaxation_level: int = 0
    drop_volga: bool = False
    drop_anti: bool = False
    relaxations: Tuple[Dict[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class _ScoreCacheEntry:
    e1_iso: str
    h_days: int
    s0: float
    rate: float
    iv_atm_e1: float
    sigma_h: float
    tau_h_tr: float
    tau_h_cal: float
    delta_v: float
    contracts: Tuple[dict, ...]
    contract_index: Dict[Tuple[str, str, float], int]
    pi_plus: np.ndarray   # (nc, 121, 5)
    pi_minus: np.ndarray  # (nc, 121, 5)


def _contract_key(c: dict) -> Tuple[str, str, float]:
    return (str(c["expiration"]), str(c["option_type"]), round(float(c["strike"]), 4))


def _canonical_signature(legs: Sequence[dict]) -> Tuple[Tuple[str, str, float, int], ...]:
    merged: Dict[Tuple[str, str, float], int] = {}
    for l in legs:
        q = int(l["qty"])
        if q == 0:
            continue
        k = _contract_key(l)
        merged[k] = merged.get(k, 0) + q
    sig = [(k[0], k[1], k[2], q) for k, q in merged.items() if q != 0]
    sig.sort()
    return tuple(sig)


def _signature_id(sig: Tuple[Tuple[str, str, float, int], ...]) -> str:
    return hashlib.sha256(json.dumps(sig, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _check_c4_defined_risk(legs: Sequence[dict]) -> bool:
    active = [l for l in legs if int(l.get("qty", 0)) != 0]
    if not active:
        return False
    exps = sorted({str(l["expiration"]) for l in active})
    for e_iso in exps:
        rem_c = sum(int(l["qty"]) for l in active if str(l["expiration"]) >= e_iso and l["option_type"] == "C")
        rem_p = sum(int(l["qty"]) for l in active if str(l["expiration"]) >= e_iso and l["option_type"] == "P")
        if rem_c < 0 or rem_p < 0:
            return False
    return True


def _build_score_cache_entry(
    snapshot: dict,
    e1_iso: str,
    h_days: int,
    rules: SolverRules,
    *,
    contracts_subset: Optional[Sequence[dict]] = None,
    allowed_exps: Optional[Sequence[str]] = None,
) -> _ScoreCacheEntry:
    exps = sorted(snapshot["expirations"], key=lambda e: e["expiration"])
    exp_t_tr = [float(e["t_tr"]) for e in exps]
    exp_atm_iv = [float(e["atm_iv"]) for e in exps]
    e1_obj = next(e for e in exps if str(e["expiration"]) == e1_iso)

    s0 = float(snapshot["spot"])
    rate = float(snapshot["rate"])
    iv_atm_e1 = float(e1_obj["atm_iv"])
    tau_h_tr = float(h_days) / clock.TRADING_DAYS_PER_YEAR
    tau_h_cal = tau_h_tr * (float(e1_obj["t_cal"]) / max(float(e1_obj["t_tr"]), 1e-9))
    sigma_h = s0 * iv_atm_e1 * math.sqrt(tau_h_tr)
    delta_v = max(0.03, 0.15 * iv_atm_e1)

    if contracts_subset is not None:
        eligible = list(contracts_subset)
    elif allowed_exps is not None:
        allowed_set = {str(x) for x in allowed_exps}
        eligible = []
        for e in exps:
            e_iso = str(e["expiration"])
            if e_iso in allowed_set and e_iso >= e1_iso and float(e["dte_trading"]) > float(h_days) - 1e-6:
                cs = e["contracts"]
                if len(cs) < 40:
                    eligible.extend(cs)
                else:
                    eligible.extend(c for c in cs if abs(float(c["delta"])) <= 0.72)
    else:
        eligible = []
        for e in exps:
            if str(e["expiration"]) >= e1_iso and float(e["dte_trading"]) > float(h_days) - 1e-6:
                eligible.extend(e["contracts"])

    nc = len(eligible)
    f0 = np.empty(nc, dtype=np.float64)
    k = np.empty(nc, dtype=np.float64)
    t_tr = np.empty(nc, dtype=np.float64)
    t_cal = np.empty(nc, dtype=np.float64)
    iv0 = np.empty(nc, dtype=np.float64)
    carry = np.empty(nc, dtype=np.float64)
    skew = np.zeros(nc, dtype=np.float64)
    eb = np.empty(nc, dtype=np.float64)
    es = np.empty(nc, dtype=np.float64)
    hs = np.empty(nc, dtype=np.float64)
    is_call = np.empty(nc, dtype=bool)
    c_index: Dict[Tuple[str, str, float], int] = {}

    ratio_by_exp = {
        str(e["expiration"]): pricing.compute_two_way_atm_ratio(exp_t_tr, exp_atm_iv, float(e["t_tr"]), tau_h_tr)
        for e in exps
    }

    for i, c in enumerate(eligible):
        f0[i] = float(c["forward"])
        k[i] = float(c["strike"])
        t_tr[i] = float(c["t_tr"])
        t_cal[i] = float(c["t_cal"])
        iv0[i] = float(c["iv"]) * ratio_by_exp.get(str(c["expiration"]), 1.0)
        carry[i] = float(c.get("carry", rate))
        bid = float(c["bid"])
        ask = float(c["ask"])
        mid = float(c["mid"])
        eb[i] = pricing.exec_price(bid, ask, mid, +1, rules.phi_entry)
        es[i] = pricing.exec_price(bid, ask, mid, -1, rules.phi_entry)
        hs[i] = 0.5 * max(0.0, ask - bid)
        is_call[i] = c["option_type"] == "C"
        c_index[_contract_key(c)] = i

    pi_plus, pi_minus = core_bridge.build_scenario_matrices(
        f0=f0,
        k=k,
        t_tr=t_tr,
        t_cal=t_cal,
        r=rate,
        iv0=iv0,
        carry=carry,
        skew_slope=skew,
        exec_buy=eb,
        exec_sell=es,
        half_spread=hs,
        is_call=is_call,
        s0=s0,
        sigma_h=sigma_h,
        tau_h_tr=tau_h_tr,
        tau_h_cal=tau_h_cal,
        z_grid=_Z_SCORE_GRID,
        beta_s=BETA_S,
        eta=ETA_CLEAN,
        delta_v=delta_v,
        phi_exit=rules.phi_exit,
        fee_per_side=rules.fee_per_side,
    )

    return _ScoreCacheEntry(
        e1_iso=e1_iso,
        h_days=int(h_days),
        s0=s0,
        rate=rate,
        iv_atm_e1=iv_atm_e1,
        sigma_h=sigma_h,
        tau_h_tr=tau_h_tr,
        tau_h_cal=tau_h_cal,
        delta_v=delta_v,
        contracts=tuple(eligible),
        contract_index=c_index,
        pi_plus=pi_plus,
        pi_minus=pi_minus,
    )


def _walk_buffer_sd(pnl_curve: np.ndarray, z_grid: np.ndarray, idx_start: int, step: int) -> float:
    if float(pnl_curve[idx_start]) <= 0.0:
        return 0.0
    n = len(z_grid)
    i = idx_start
    while 0 <= i + step < n:
        v0 = float(pnl_curve[i])
        v1 = float(pnl_curve[i + step])
        if v1 <= 0.0:
            if abs(v0 - v1) < 1e-12:
                return round(min(3.5, abs(float(z_grid[i + step]))), 2)
            frac = v0 / (v0 - v1)
            z_cross = float(z_grid[i]) + frac * (float(z_grid[i + step]) - float(z_grid[i]))
            return round(min(3.5, abs(z_cross)), 2)
        i += step
    return 3.5


def score_tent_structure(
    legs_with_qty: Sequence[Tuple[dict, int]],
    snapshot: dict,
    window_exps: Tuple[str, ...],
    h_days: int,
    rules: SolverRules,
    *,
    score_entry: Optional[_ScoreCacheEntry] = None,
    bpr_mats: Optional[bpr_mod.BprMatrices] = None,
    bpr_res: Optional[bpr_mod.BprResult] = None,
    milp_bpr: Optional[float] = None,
    wave: int = 1,
    proof: str = "optimal",
    relaxation_level: int = 0,
    relaxations: Optional[List[Dict[str, Any]]] = None,
    has_budget_cap: bool = False,
    budget_usd: float = 60000.0,
    source_tag: str = "MILP",
) -> Dict[str, Any]:
    """Compute canonical StructurePayload + EV/WinRate/Vol-Agnostic metrics on 121-pt ±4σ grid."""
    w_tuple = tuple(sorted(set(window_exps)))
    e1_iso = w_tuple[0]

    # Merge duplicate legs deterministically
    merged: Dict[Tuple[str, str, float], Tuple[dict, int]] = {}
    for c, q in legs_with_qty:
        if int(q) == 0:
            continue
        ck = _contract_key(c)
        if ck in merged:
            prev_c, prev_q = merged[ck]
            merged[ck] = (prev_c, prev_q + int(q))
        else:
            merged[ck] = (c, int(q))
    active = [(c, q) for c, q in merged.values() if q != 0]
    active.sort(key=lambda item: (str(item[0]["expiration"]), str(item[0]["option_type"]), float(item[0]["strike"])))

    if score_entry is None:
        score_entry = _build_score_cache_entry(
            snapshot,
            e1_iso,
            h_days,
            rules,
            contracts_subset=[c for c, _ in active],
        )

    # Exact BPR on just the active legs if full window bpr_mats not provided
    if bpr_res is None:
        active_contracts = [c for c, _ in active]
        qp_a = np.asarray([max(0, q) for _, q in active], dtype=np.float64)
        qm_a = np.asarray([max(0, -q) for _, q in active], dtype=np.float64)
        local_mats = bpr_mod.bpr_row_coefficients(
            contracts=active_contracts,
            e1_iso=e1_iso,
            spot=float(snapshot["spot"]),
            rate=float(snapshot["rate"]),
            phi_entry=rules.phi_entry,
            phi_exit=rules.phi_exit,
            fee_per_side=rules.fee_per_side,
        )
        bpr_res = bpr_mod.evaluate_bpr(qp_a, qm_a, local_mats, model=rules.bpr_model, bpr_min=rules.bpr_min)

    pnl_all = np.zeros((len(_Z_SCORE_GRID), 5), dtype=np.float64)
    legs_out: List[Dict[str, Any]] = []
    g_delta = g_gamma = g_theta = g_vega = g_wvega = g_volga = g_vanna = 0.0
    slippage_drag_usd = 0.0

    for c, qi in active:
        idx = score_entry.contract_index[_contract_key(c)]
        if qi > 0:
            pnl_all += float(qi) * score_entry.pi_plus[idx]
        else:
            pnl_all += float(-qi) * score_entry.pi_minus[idx]

        mult = 100.0 * qi
        g_delta += mult * float(c["delta"])
        g_gamma += mult * float(c["gamma"])
        g_theta += mult * float(c["theta_per_td"])
        g_vega += mult * float(c["vega"])
        g_wvega += mult * float(c["weighted_vega"])
        g_volga += mult * float(c["volga"])
        g_vanna += mult * float(c["vanna"])

        bid = float(c["bid"])
        ask = float(c["ask"])
        mid = float(c["mid"])
        hs = 0.5 * max(0.0, ask - bid)
        ep = pricing.exec_price(bid, ask, mid, +1 if qi > 0 else -1, rules.phi_entry)
        slippage_drag_usd += abs(qi) * (100.0 * (rules.phi_entry + rules.phi_exit) * hs + 2.0 * rules.fee_per_side)

        t_tr_c = float(c["t_tr"])
        t_cal_c = float(c["t_cal"])
        iv_c = float(c["iv"])
        legs_out.append({
            "symbol": c["symbol"],
            "streamer_symbol": c.get("streamer_symbol", ""),
            "expiration": c["expiration"],
            "strike": float(c["strike"]),
            "option_type": c["option_type"],
            "qty": int(qi),
            "side": "BUY" if qi > 0 else "SELL",
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "exec_price": round(ep, 4),
            "iv": iv_c,
            "iv_cal_eq": round(pricing.iv_calendar_equivalent(iv_c, t_tr_c, t_cal_c), 6),
            "dte_trading": round(t_tr_c * clock.TRADING_DAYS_PER_YEAR, 4),
            "dte_cal": round(t_cal_c * clock.CALENDAR_DAYS_PER_YEAR, 4),
            "delta": float(c["delta"]),
            "gamma": float(c["gamma"]),
            "theta_per_td": float(c["theta_per_td"]),
            "vega": float(c["vega"]),
            "weighted_vega": float(c["weighted_vega"]),
            "volga": float(c["volga"]),
            "vanna": float(c["vanna"]),
            "t_tr": t_tr_c,
            "t_cal": t_cal_c,
            "forward": float(c["forward"]),
            "carry": float(c.get("carry", score_entry.rate)),
            "skew_slope": float(c.get("skew_slope", 0.0)),
        })

    w_score = _gaussian_weights(_Z_SCORE_GRID, float(rules.rv_iv_ratio))
    pnl_flat = pnl_all[:, VOL_FLAT]
    pnl_corr = pnl_all[:, VOL_CORR]
    p_atm_flat = float(pnl_flat[_Z_SCORE_ATM_IDX])
    p_atm_vol_up = float(pnl_all[_Z_SCORE_ATM_IDX, VOL_UP])
    p_atm_vol_dn = float(pnl_all[_Z_SCORE_ATM_IDX, VOL_DOWN])

    ev_corr = float(np.dot(w_score, pnl_corr))
    ev_flat = float(np.dot(w_score, pnl_flat))
    ev_usd = 0.70 * ev_corr + 0.30 * ev_flat
    win_prob_pct = float(100.0 * np.sum(w_score[pnl_corr > 0.0]))

    dn_buf = _walk_buffer_sd(pnl_corr, _Z_SCORE_GRID, _Z_SCORE_ATM_IDX, -1)
    up_buf = _walk_buffer_sd(pnl_corr, _Z_SCORE_GRID, _Z_SCORE_ATM_IDX, +1)
    sym_buf = min(dn_buf, up_buf)
    max_buf = max(dn_buf, up_buf)

    bpr_val = max(float(bpr_res.bpr), 1.0)
    ret_on_bpr_pct = 100.0 * p_atm_flat / bpr_val
    ev_roc_pct = 100.0 * ev_usd / bpr_val
    theta_over_bpr_pct = 100.0 * g_theta / bpr_val
    slip_pct = 100.0 * slippage_drag_usd / bpr_val

    min_core_vol_pnl = float(
        np.min(pnl_all[_Z_CORE_IDX][:, [VOL_FLAT, VOL_CORR, VOL_UP, VOL_DOWN]])
    )
    worst_vol_roc_pct = 100.0 * min_core_vol_pnl / bpr_val

    tail_vals = pnl_all[_Z_TAIL_PEN_IDX, :3]
    tail_penalty = float(max(0.0, -float(np.min(tail_vals))))
    tail_2p5_down = float(min(pnl_flat[_Z_TAIL_2P5_NEG], pnl_corr[_Z_TAIL_2P5_NEG]))
    tail_2p5_up = float(min(pnl_flat[_Z_TAIL_2P5_POS], pnl_corr[_Z_TAIL_2P5_POS]))

    # Scale-invariant Wide-Tent, Vol-Agnostic, High-Expectancy Composite Score
    j_score = (
        min(sym_buf, 2.5) * 25.0
        + min(max_buf, 3.0) * 6.0
        + min(ev_roc_pct, 25.0) * 8.0
        + min(ret_on_bpr_pct, 40.0) * 2.5
        + win_prob_pct * 0.45
        + max(min(worst_vol_roc_pct, 25.0), -10.0) * 4.5
    )

    sig = _canonical_signature(legs_out)
    sid = _signature_id(sig)
    fp = [round(float(pnl_corr[zi]) / bpr_val, 2) for zi in _Z_FP_IDX]
    pgroup = hashlib.sha256(json.dumps(fp, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    n_budget: Optional[int] = int(max(1, math.floor(budget_usd / bpr_val))) if has_budget_cap else None

    return {
        "id": sid,
        "signature": [list(t) for t in sig],
        "window": list(w_tuple),
        "wave": int(wave),
        "relaxation_level": int(relaxation_level),
        "hold_days": int(h_days),
        "best_hold_days": int(h_days),
        "feasible_holds": [int(h_days)],
        "source_tag": source_tag,
        "legs": legs_out,
        "metrics": {
            "j": round(j_score, 6),
            "bpr": round(bpr_res.bpr, 2),
            "milp_bpr": round(float(milp_bpr if milp_bpr is not None else bpr_res.bpr), 2),
            "bpr_binding_kind": int(bpr_res.binding_kind),
            "net_debit": round(bpr_res.debit, 2),
            "p_atm": round(p_atm_flat, 2),
            "ret_on_bpr_pct": round(ret_on_bpr_pct, 2),
            "ev_usd": round(ev_usd, 2),
            "ev_roc_pct": round(ev_roc_pct, 2),
            "win_prob_pct": round(win_prob_pct, 1),
            "atm_pnl_vol_down": round(p_atm_vol_dn, 2),
            "atm_pnl_vol_up": round(p_atm_vol_up, 2),
            "min_core_vol_pnl": round(min_core_vol_pnl, 2),
            "theta_per_day": round(g_theta, 4),
            "theta_over_bpr_pct": round(theta_over_bpr_pct, 4),
            "tail_penalty": round(tail_penalty, 2),
            "tail_2p5_down": round(tail_2p5_down, 2),
            "tail_2p5_up": round(tail_2p5_up, 2),
            "plateau_sd": {"down": dn_buf, "up": up_buf},
            "omega": round(sym_buf, 3),
            "slippage_drag_usd": round(slippage_drag_usd, 2),
            "slippage_drag_pct": round(slip_pct, 2),
            "greeks": {
                "delta": round(g_delta, 4),
                "gamma": round(g_gamma, 6),
                "theta": round(g_theta, 4),
                "vega": round(g_vega, 4),
                "weighted_vega": round(g_wvega, 4),
                "volga": round(g_volga, 4),
                "vanna": round(g_vanna, 4),
            },
        },
        "proof": str(proof),
        "relaxations": list(relaxations) if relaxations else [],
        "payoff_group_id": pgroup,
        "sizing": {
            "n_for_budget": n_budget,
            "budget_usd": round(float(budget_usd), 2),
        },
    }


def _pick_strike(
    exp_obj: dict,
    opt_type: str,
    target_k: float,
    min_k: Optional[float] = None,
    max_k: Optional[float] = None,
) -> Optional[dict]:
    cands = [
        c for c in exp_obj["contracts"]
        if c["option_type"] == opt_type
        and (min_k is None or float(c["strike"]) >= min_k - 1e-6)
        and (max_k is None or float(c["strike"]) <= max_k + 1e-6)
    ]
    if not cands:
        return None
    return min(cands, key=lambda c: abs(float(c["strike"]) - target_k))


def generate_wide_tent_seeds(
    snapshot: dict,
    rules: SolverRules,
    max_bpr: Optional[float] = None,
    interrupt_check: Optional[Callable[[], bool]] = None,
) -> List[Dict[str, Any]]:
    """Track 0: Ultra-fast (<0.5s) multi-expiry wide-tent, vol-agnostic seed generator."""
    exps = sorted(snapshot["expirations"], key=lambda e: e["expiration"])
    if len(exps) < 2:
        return []
    s0 = float(snapshot["spot"])
    bpr_cap = float(max_bpr) if max_bpr is not None else float(rules.bpr_ub)
    has_cap = max_bpr is not None

    # Candidate hold periods spanning fast to medium swings
    hold_candidates = [h for h in (5, 7, 10, 14) if any(float(e["dte_trading"]) >= h + 1.0 for e in exps)]
    if not hold_candidates:
        hold_candidates = [max(2, int(math.floor(float(exps[0]["dte_trading"]) - 1.0)))]

    score_cache: Dict[Tuple[str, int], _ScoreCacheEntry] = {}
    bpr_cache: Dict[Tuple[str, ...], bpr_mod.BprMatrices] = {}
    by_id: Dict[str, Dict[str, Any]] = {}

    allowed_by_e1_h: Dict[Tuple[str, int], List[str]] = {}

    def _get_sc(e1_iso: str, h_val: int) -> _ScoreCacheEntry:
        key = (e1_iso, h_val)
        if key not in score_cache:
            score_cache[key] = _build_score_cache_entry(
                snapshot,
                e1_iso,
                h_val,
                rules,
                allowed_exps=allowed_by_e1_h.get(key),
            )
        return score_cache[key]

    def _eval_and_keep(raw_legs: List[Tuple[dict, int]], h_val: int, family_tag: str) -> None:
        if not raw_legs:
            return
        merged: Dict[Tuple[str, str, float], Tuple[dict, int]] = {}
        for c, q in raw_legs:
            ck = _contract_key(c)
            if ck in merged:
                merged[ck] = (merged[ck][0], merged[ck][1] + q)
            else:
                merged[ck] = (c, q)
        active = [(c, q) for c, q in merged.values() if q != 0]
        if len(active) < max(2, rules.min_legs) or len(active) > min(rules.max_legs, 8):
            return
        if not _check_c4_defined_risk([{"expiration": c["expiration"], "option_type": c["option_type"], "qty": q} for c, q in active]):
            return
        if rules.short_front_theta:
            e1_tmp = min(str(c["expiration"]) for c, _ in active)
            front = [(c, q) for c, q in active if str(c["expiration"]) == e1_tmp]
            if not any(q < 0 for _, q in front):
                return
            if sum(q * 100.0 * float(c["theta_per_td"]) for c, q in front) < -1e-6:
                return

        w_exps = tuple(sorted({str(c["expiration"]) for c, _ in active}))
        e1_iso = w_exps[0]
        sc = _get_sc(e1_iso, h_val)
        # Fast vectorized pre-filter BEFORE computing BPR
        pnl = np.zeros((len(_Z_SCORE_GRID), 5), dtype=np.float64)
        for c, q in active:
            idx = sc.contract_index.get(_contract_key(c))
            if idx is None:
                return
            pnl += float(q) * sc.pi_plus[idx] if q > 0 else float(-q) * sc.pi_minus[idx]

        pnl_flat = pnl[:, VOL_FLAT]
        pnl_corr = pnl[:, VOL_CORR]
        if float(pnl_flat[_Z_SCORE_ATM_IDX]) <= 0.0 or float(pnl_corr[_Z_SCORE_ATM_IDX]) <= 0.0:
            return
        if float(pnl[_Z_SCORE_ATM_IDX, VOL_UP]) <= 0.0 or float(pnl[_Z_SCORE_ATM_IDX, VOL_DOWN]) <= 0.0:
            return
        ev_corr = float(np.dot(_W_SCORE, pnl_corr))
        ev_flat = float(np.dot(_W_SCORE, pnl_flat))
        if (0.70 * ev_corr + 0.30 * ev_flat) <= 0.0:
            return
        dn_buf = _walk_buffer_sd(pnl_corr, _Z_SCORE_GRID, _Z_SCORE_ATM_IDX, -1)
        up_buf = _walk_buffer_sd(pnl_corr, _Z_SCORE_GRID, _Z_SCORE_ATM_IDX, +1)
        if min(dn_buf, up_buf) < 0.75:
            return

        # Exact BPR check on survivors
        active_contracts = [c for c, _ in active]
        qp_a = np.asarray([max(0, q) for _, q in active], dtype=np.float64)
        qm_a = np.asarray([max(0, -q) for _, q in active], dtype=np.float64)
        mats = bpr_mod.bpr_row_coefficients(
            contracts=active_contracts,
            e1_iso=e1_iso,
            spot=s0,
            rate=float(snapshot["rate"]),
            phi_entry=rules.phi_entry,
            phi_exit=rules.phi_exit,
            fee_per_side=rules.fee_per_side,
        )
        bpr_res = bpr_mod.evaluate_bpr(qp_a, qm_a, mats, model=rules.bpr_model, bpr_min=rules.bpr_min)
        if bpr_res.bpr > bpr_cap + 1e-4:
            return
        if rules.velocity_on:
            g_th = sum(q * 100.0 * float(c["theta_per_td"]) for c, q in active)
            if float(pnl_flat[_Z_SCORE_ATM_IDX]) < rules.rho_min * bpr_res.bpr:
                return
            if g_th < rules.theta_min * bpr_res.bpr:
                return

        s_out = score_tent_structure(
            legs_with_qty=active,
            snapshot=snapshot,
            window_exps=w_exps,
            h_days=h_val,
            rules=rules,
            score_entry=sc,
            bpr_res=bpr_res,
            wave=1,
            proof="optimal",
            relaxation_level=0,
            relaxations=[],
            has_budget_cap=has_cap,
            budget_usd=bpr_cap,
            source_tag=family_tag,
        )
        sid = s_out["id"]
        prev = by_id.get(sid)
        if prev is None or float(s_out["metrics"]["j"]) > float(prev["metrics"]["j"]):
            by_id[sid] = s_out

    for h_val in hold_candidates:
        if interrupt_check is not None and interrupt_check():
            break
        elig = [e for e in exps if float(e["dte_trading"]) >= h_val + 1.0 - 1e-6]
        if len(elig) < 2:
            continue
        front_exps = elig[: min(3, len(elig) - 1)]

        # Pre-collect exact expirations referenced for each front expiration in this hold
        t2_cands: List[dict] = []
        t3_cands: List[dict] = []
        if len(elig) >= 3:
            mid_exps = elig[1 : len(elig) - 1]
            t2_cands = [mid_exps[len(mid_exps) // 2]] if mid_exps else []
            if len(mid_exps) >= 3:
                t2_cands.append(mid_exps[0])
            t3_cands = [elig[-1]]
            if len(elig) >= 5:
                t3_cands.append(elig[-2])

        for e1 in front_exps:
            d1_pre = float(e1["dte_trading"])
            bl = [e for e in elig if float(e["dte_trading"]) >= d1_pre + 4.0][:4]
            a_set = {str(e1["expiration"])}
            a_set.update(str(e["expiration"]) for e in bl)
            if len(elig) >= 3 and str(e1["expiration"]) == str(elig[0]["expiration"]):
                a_set.update(str(e["expiration"]) for e in t2_cands)
                a_set.update(str(e["expiration"]) for e in t3_cands)
            allowed_by_e1_h[(str(e1["expiration"]), h_val)] = sorted(a_set)

        for e1 in front_exps:
            if interrupt_check is not None and interrupt_check():
                break
            d1 = float(e1["dte_trading"])
            sig1 = s0 * float(e1["atm_iv"]) * math.sqrt(max(h_val, 1.0) / clock.TRADING_DAYS_PER_YEAR)
            back_list = [e for e in elig if float(e["dte_trading"]) >= d1 + 4.0][:4]

            # 1. Double Diagonal (4 legs)
            for e2 in back_list:
                for a_in in (0.45, 0.75, 1.05):
                    for wing_add in (0.20, 0.50, 0.85):
                        sp = _pick_strike(e1, "P", s0 - a_in * sig1)
                        sc_c = _pick_strike(e1, "C", s0 + a_in * sig1)
                        lp = _pick_strike(e2, "P", s0 - (a_in + wing_add) * sig1)
                        lc = _pick_strike(e2, "C", s0 + (a_in + wing_add) * sig1)
                        if sp and sc_c and lp and lc:
                            _eval_and_keep([(sp, -1), (sc_c, -1), (lp, 1), (lc, 1)], h_val, "DoubleDiag")

            # 2. Classic Flyagonal (5 legs: front Call BWB + Put Diagonal)
            for e2 in back_list[:3]:
                for k1_off in (-0.1, 0.15):
                    for w1 in (0.70, 1.00):
                        for w2 in (1.05, 1.45):
                            c1 = _pick_strike(e1, "C", s0 + k1_off * sig1)
                            if not c1:
                                continue
                            c2 = _pick_strike(e1, "C", float(c1["strike"]) + w1 * sig1, min_k=float(c1["strike"]) + 1e-3)
                            if not c2:
                                continue
                            c3 = _pick_strike(e1, "C", float(c2["strike"]) + w2 * sig1, min_k=float(c2["strike"]) + 1e-3)
                            sp = _pick_strike(e1, "P", s0 - 0.65 * sig1)
                            lp = _pick_strike(e2, "P", s0 - 1.05 * sig1)
                            if c3 and sp and lp:
                                _eval_and_keep([(c1, 1), (c2, -2), (c3, 1), (sp, -1), (lp, 1)], h_val, "Flyagonal")

            # 3. 8-Leg Flydagonal (front Iron Fly + outer Call & Put Diagonals)
            for e2 in back_list[:3]:
                p_atm = _pick_strike(e1, "P", s0)
                c_atm = _pick_strike(e1, "C", s0)
                if not (p_atm and c_atm):
                    continue
                k_atm = float(p_atm["strike"])
                for fly_w in (0.75, 1.05, 1.35):
                    p_wing = _pick_strike(e1, "P", k_atm - fly_w * sig1, max_k=k_atm - 1e-3)
                    c_wing = _pick_strike(e1, "C", k_atm + fly_w * sig1, min_k=k_atm + 1e-3)
                    if not (p_wing and c_wing):
                        continue
                    for out_gap in (0.35, 0.70):
                        p_out_s = _pick_strike(e1, "P", float(p_wing["strike"]) - out_gap * sig1, max_k=float(p_wing["strike"]) - 1e-3)
                        c_out_s = _pick_strike(e1, "C", float(c_wing["strike"]) + out_gap * sig1, min_k=float(c_wing["strike"]) + 1e-3)
                        if not (p_out_s and c_out_s):
                            continue
                        p_out_l = _pick_strike(e2, "P", float(p_out_s["strike"]) - 0.20 * sig1)
                        c_out_l = _pick_strike(e2, "C", float(c_out_s["strike"]) + 0.20 * sig1)
                        if p_out_l and c_out_l:
                            _eval_and_keep([
                                (p_wing, 1), (p_atm, -1), (c_atm, -1), (c_wing, 1),
                                (p_out_s, -1), (p_out_l, 1), (c_out_s, -1), (c_out_l, 1),
                            ], h_val, "Flydagonal")

        # 4 & 5. 3-Expiry Families (IC + Dual-Calendar & Split-Diagonal)
        if len(elig) >= 3:
            t1 = elig[0]
            sig1 = s0 * float(t1["atm_iv"]) * math.sqrt(max(h_val, 1.0) / clock.TRADING_DAYS_PER_YEAR)

            for t2 in t2_cands:
                for t3 in t3_cands:
                    if float(t3["dte_trading"]) <= float(t2["dte_trading"]) + 2.0:
                        continue
                    # 4. 3-Exp IC + Dual-Calendar (8 legs)
                    for ic_in in (0.60, 0.90):
                        for ic_w in (0.45, 0.85):
                            p_s = _pick_strike(t1, "P", s0 - ic_in * sig1)
                            c_s = _pick_strike(t1, "C", s0 + ic_in * sig1)
                            if not (p_s and c_s):
                                continue
                            p_l = _pick_strike(t1, "P", float(p_s["strike"]) - ic_w * sig1, max_k=float(p_s["strike"]) - 1e-3)
                            c_l = _pick_strike(t1, "C", float(c_s["strike"]) + ic_w * sig1, min_k=float(c_s["strike"]) + 1e-3)
                            if not (p_l and c_l):
                                continue
                            for cal_off in (0.95, 1.30):
                                p_t2 = _pick_strike(t2, "P", s0 - cal_off * sig1)
                                c_t2 = _pick_strike(t2, "C", s0 + cal_off * sig1)
                                if not (p_t2 and c_t2):
                                    continue
                                p_t3 = _pick_strike(t3, "P", float(p_t2["strike"]))
                                c_t3 = _pick_strike(t3, "C", float(c_t2["strike"]))
                                if p_t3 and c_t3:
                                    _eval_and_keep([
                                        (p_l, 1), (p_s, -1), (c_s, -1), (c_l, 1),
                                        (p_t2, -1), (p_t3, 1), (c_t2, -1), (c_t3, 1),
                                    ], h_val, "IC+DualCal")

                    # 5. 3-Exp Split-Diagonal (4 legs)
                    for a_in in (0.0, 0.55, 0.90):
                        for wing_add in (0.25, 0.65):
                            sp = _pick_strike(t1, "P", s0 - a_in * sig1)
                            sc_c = _pick_strike(t1, "C", s0 + a_in * sig1)
                            lp = _pick_strike(t2, "P", s0 - (a_in + wing_add) * sig1)
                            lc = _pick_strike(t3, "C", s0 + (a_in + wing_add) * sig1)
                            if sp and sc_c and lp and lc:
                                _eval_and_keep([(sp, -1), (sc_c, -1), (lp, 1), (lc, 1)], h_val, "SplitDiag")

    _ = bpr_cache
    out = list(by_id.values())
    out.sort(key=lambda s: (-float(s["metrics"]["j"]), str(s["id"])))
    return out


def generate_wide_tent_seeds_rust(
    snapshot: dict,
    rules: SolverRules,
    max_bpr: Optional[float] = None,
    interrupt_check: Optional[Callable[[], bool]] = None,
) -> List[Dict[str, Any]]:
    """Rust-accelerated full-chain Stage-0 discovery across 6 families incl. ratio legs."""
    if interrupt_check is not None and interrupt_check():
        return []
    if not core_bridge.USING_RUST:
        return generate_wide_tent_seeds(snapshot, rules, max_bpr, interrupt_check)

    exps = sorted(snapshot["expirations"], key=lambda e: e["expiration"])
    if len(exps) < 2:
        return []

    s0 = float(snapshot["spot"])
    rate = float(snapshot["rate"])
    bpr_cap = float(max_bpr) if max_bpr is not None else float(rules.bpr_ub)
    has_cap = max_bpr is not None

    exp_t_tr: List[float] = []
    exp_t_cal: List[float] = []
    exp_atm_iv: List[float] = []
    exp_dte_tr: List[float] = []

    flat_contracts: List[dict] = []
    exp_idx_arr: List[int] = []
    strike_arr: List[float] = []
    f0_arr: List[float] = []
    t_tr_arr: List[float] = []
    t_cal_arr: List[float] = []
    iv_arr: List[float] = []
    carry_arr: List[float] = []
    bid_arr: List[float] = []
    ask_arr: List[float] = []
    mid_arr: List[float] = []
    delta_arr: List[float] = []
    theta_arr: List[float] = []
    volga_arr: List[float] = []
    is_call_arr: List[bool] = []

    for ei, e in enumerate(exps):
        exp_t_tr.append(float(e["t_tr"]))
        exp_t_cal.append(float(e["t_cal"]))
        exp_atm_iv.append(float(e["atm_iv"]))
        exp_dte_tr.append(float(e["dte_trading"]))
        for c in e["contracts"]:
            flat_contracts.append(c)
            exp_idx_arr.append(ei)
            strike_arr.append(float(c["strike"]))
            f0_arr.append(float(c["forward"]))
            t_tr_arr.append(float(c["t_tr"]))
            t_cal_arr.append(float(c["t_cal"]))
            iv_arr.append(float(c["iv"]))
            carry_arr.append(float(c.get("carry", rate)))
            bid_arr.append(float(c["bid"]))
            ask_arr.append(float(c["ask"]))
            mid_arr.append(float(c["mid"]))
            delta_arr.append(float(c["delta"]))
            theta_arr.append(float(c["theta_per_td"]))
            volga_arr.append(float(c["volga"]))
            is_call_arr.append(c["option_type"] == "C")

    hold_grid = [h for h in (3, 5, 7, 10, 14, 21) if any(d >= h + 1.0 - 1e-6 for d in exp_dte_tr)]
    if not hold_grid:
        hold_grid = [max(2, int(math.floor(exp_dte_tr[0] - 1.0)))]

    raw_cands = core_bridge.discover_rust_candidates(
        exp_idx=exp_idx_arr,
        strike=strike_arr,
        f0=f0_arr,
        t_tr=t_tr_arr,
        t_cal=t_cal_arr,
        iv=iv_arr,
        carry=carry_arr,
        bid=bid_arr,
        ask=ask_arr,
        mid=mid_arr,
        delta=delta_arr,
        theta_per_td=theta_arr,
        volga=volga_arr,
        is_call=is_call_arr,
        exp_t_tr=exp_t_tr,
        exp_t_cal=exp_t_cal,
        exp_atm_iv=exp_atm_iv,
        exp_dte_tr=exp_dte_tr,
        s0=s0,
        rate=rate,
        phi_entry=float(rules.phi_entry),
        phi_exit=float(rules.phi_exit),
        fee_per_side=float(rules.fee_per_side),
        rv_iv_ratio=float(rules.rv_iv_ratio),
        beta_s=BETA_S,
        bpr_min=float(rules.bpr_min),
        bpr_cap=bpr_cap,
        bpr_conservative=(rules.bpr_model == "conservative"),
        velocity_on=bool(rules.velocity_on),
        rho_min=float(rules.rho_min),
        theta_min=float(rules.theta_min),
        short_front_theta=bool(rules.short_front_theta),
        include_triples=bool(rules.include_triples),
        drop_anti_core=bool(rules.drop_anti_core),
        min_legs=int(rules.min_legs),
        max_legs=int(rules.max_legs),
        max_qty=min(int(rules.qty_ub), 2),
        hold_grid=hold_grid,
    )
    if raw_cands is None:
        return generate_wide_tent_seeds(snapshot, rules, max_bpr, interrupt_check)

    by_id: Dict[str, Dict[str, Any]] = {}
    for leg_pairs, h_val, fam_tag, _j_rust in raw_cands:
        if interrupt_check is not None and interrupt_check():
            break
        active = [(flat_contracts[ci], int(q)) for ci, q in leg_pairs if int(q) != 0]
        if not active:
            continue
        w_exps = tuple(sorted({str(c["expiration"]) for c, _ in active}))
        s_out = score_tent_structure(
            legs_with_qty=active,
            snapshot=snapshot,
            window_exps=w_exps,
            h_days=int(h_val),
            rules=rules,
            wave=1,
            proof="optimal",
            relaxation_level=0,
            relaxations=[],
            has_budget_cap=has_cap,
            budget_usd=bpr_cap,
            source_tag=str(fam_tag),
        )
        m = s_out["metrics"]
        if (
            float(m["bpr"]) <= bpr_cap + 1e-4
            and float(m["ev_usd"]) > 0.0
            and min(float(m["plateau_sd"]["down"]), float(m["plateau_sd"]["up"])) >= 0.75
            and float(m["min_core_vol_pnl"]) > 0.0
        ):
            sid = s_out["id"]
            prev = by_id.get(sid)
            if prev is None or float(m["j"]) > float(prev["metrics"]["j"]):
                by_id[sid] = s_out

    out = list(by_id.values())
    out.sort(key=lambda s: (-float(s["metrics"]["j"]), str(s["id"])))
    return out


def _default_bpr_tiers(spot: float, rules: SolverRules, max_bpr: Optional[float]) -> List[float]:
    if max_bpr is not None:
        cap = float(max_bpr)
        lo = max(float(rules.bpr_min), 0.5 * cap)
        if cap - lo >= 500.0:
            return [round(lo, 2), round(cap, 2)]
        return [round(cap, 2)]
    # 2 spot-scaled tiers: capital-efficient + medium (SPX ~$10.9k/$21.9k; IWM ~$900/$1.8k)
    s_ref = max(float(spot), 50.0)
    if s_ref >= 500.0:
        t1 = max(float(rules.bpr_min), round(1.5 * s_ref, -2))
        t2 = max(t1 + 500.0, round(3.0 * s_ref, -2))
    else:
        t1 = max(float(rules.bpr_min), round(3.3 * s_ref, -1))
        t2 = max(t1 + 300.0, round(6.7 * s_ref, -1))
    tiers = [min(float(rules.bpr_ub), x) for x in (t1, t2)]
    return sorted({x for x in tiers if x >= float(rules.bpr_min)})


def build_global_milp_candidates(
    snapshot: dict,
    rules: SolverRules,
    max_bpr: Optional[float] = None,
) -> List[TentMilpTask]:
    """Build full-curve (window, hold, core_sd, bpr_cap) candidate pool for global Phase-A LP screening."""
    exps = sorted(snapshot["expirations"], key=lambda e: e["expiration"])
    if len(exps) < 2:
        return []
    exp_by_iso = {str(e["expiration"]): e for e in exps}

    s0 = float(snapshot["spot"])
    bpr_tiers = _default_bpr_tiers(s0, rules, max_bpr)[:2]
    base_sd = min(float(rules.plateau_sd), 1.25)
    sd_tiers = sorted({round(x, 2) for x in (0.95, base_sd) if x >= 0.8})
    if float(rules.plateau_sd) >= 1.5:
        sd_tiers.append(1.5)
    sd_tiers = sorted(set(sd_tiers))
    qty_ub_eff = min(int(rules.qty_ub), 2)

    all_w1, all_w2 = milp.generate_wave_windows(snapshot, rules)

    def _select_curve_windows(wins: List[Tuple[str, ...]], max_w: int) -> List[Tuple[str, ...]]:
        # Filter to liquid windows (back DTE <= 55 if enough exist)
        liq = [w for w in wins if float(exp_by_iso[w[-1]]["dte_trading"]) <= 55.0]
        pool = liq if len(liq) >= 4 else list(wins)
        # Prefer windows spanning at least 4 trading days between front & back
        spaced = [
            w for w in pool
            if float(exp_by_iso[w[-1]]["dte_trading"]) - float(exp_by_iso[w[0]]["dte_trading"]) >= 4.0
        ]
        pool = spaced if spaced else pool
        pool.sort(key=lambda w: (float(exp_by_iso[w[0]]["dte_trading"]), float(exp_by_iso[w[-1]]["dte_trading"]), w))
        if len(pool) <= max_w:
            return pool
        idxs = np.unique(np.linspace(0, len(pool) - 1, max_w, dtype=int))
        return [pool[int(i)] for i in idxs]

    sel_pairs = _select_curve_windows(all_w1, 16)
    sel_triples = _select_curve_windows(all_w2, 12) if rules.include_triples else []

    hold_grid = (5, 7, 10, 14, 21)
    tasks: List[TentMilpTask] = []
    seen: set[Tuple[Tuple[str, ...], int, float, float]] = set()

    for wave_num, w_list in ((1, sel_pairs), (2, sel_triples)):
        for w in w_list:
            d1 = float(exp_by_iso[w[0]]["dte_trading"])
            valid_holds = [h for h in hold_grid if float(h) <= d1 - 1.0 + 1e-6]
            if not valid_holds:
                continue
            # Cover up to 3 representative holds per window across the full hold span
            if len(valid_holds) > 3:
                h_idxs = np.unique(np.linspace(0, len(valid_holds) - 1, 3, dtype=int))
                chosen_holds = [valid_holds[int(i)] for i in h_idxs]
            else:
                chosen_holds = valid_holds
            for h_val in chosen_holds:
                # Primary core_sd tier + upper tier for broad coverage within fast LP screen budget
                for sd in (sd_tiers[:1] if len(sel_pairs) + len(sel_triples) > 16 else sd_tiers):
                    for bcap in bpr_tiers:
                        tk = (w, h_val, sd, bcap)
                        if tk in seen:
                            continue
                        seen.add(tk)
                        tasks.append(
                            TentMilpTask(
                                wave=wave_num,
                                window=w,
                                hold_days=h_val,
                                core_sd=sd,
                                bpr_cap=bcap,
                                per_side=8,
                                qty_ub=qty_ub_eff,
                            )
                        )
    # If wide sd tier exists and pool is small enough, also include it on top pairs
    if len(sd_tiers) > 1 and len(tasks) < 120:
        hi_sd = sd_tiers[-1]
        for w in sel_pairs[:6]:
            d1 = float(exp_by_iso[w[0]]["dte_trading"])
            for h_val in (7, 10, 14):
                if float(h_val) <= d1 - 1.0 + 1e-6:
                    for bcap in bpr_tiers:
                        tk = (w, h_val, hi_sd, bcap)
                        if tk not in seen:
                            seen.add(tk)
                            tasks.append(
                                TentMilpTask(
                                    wave=1,
                                    window=w,
                                    hold_days=h_val,
                                    core_sd=hi_sd,
                                    bpr_cap=bcap,
                                    per_side=8,
                                    qty_ub=qty_ub_eff,
                                )
                            )
    return tasks


def _select_liquid_slice_contracts(
    snapshot: dict,
    window_exps: Tuple[str, ...],
    h_days: int,
    per_side: int = 8,
) -> List[dict]:
    exp_map = {str(e["expiration"]): e for e in snapshot["expirations"]}
    s0 = float(snapshot["spot"])
    e1 = exp_map[window_exps[0]]
    sig_band = s0 * float(e1["atm_iv"]) * math.sqrt(max(float(h_days) / clock.TRADING_DAYS_PER_YEAR, float(e1["t_tr"])))
    lo_k = s0 - 2.6 * sig_band
    hi_k = s0 + 2.6 * sig_band

    selected: List[dict] = []
    for e_iso in window_exps:
        e_obj = exp_map[e_iso]
        for ot in ("P", "C"):
            pool = [
                c for c in e_obj["contracts"]
                if c["option_type"] == ot
                and abs(float(c["delta"])) <= 0.65
                and lo_k <= float(c["strike"]) <= hi_k
                and (
                    (ot == "P" and float(c["strike"]) <= s0 + 0.35 * sig_band)
                    or (ot == "C" and float(c["strike"]) >= s0 - 0.35 * sig_band)
                )
            ]
            pool.sort(key=lambda c: float(c["strike"]))
            if len(pool) > per_side:
                idxs = np.unique(np.linspace(0, len(pool) - 1, per_side, dtype=int))
                pool = [pool[int(i)] for i in idxs]
            selected.extend(pool)
    return selected


def _build_tent_lp_and_meta(
    snapshot: dict,
    task: TentMilpTask,
    rules: SolverRules,
    *,
    bpr_cache: Optional[Dict[Any, bpr_mod.BprMatrices]] = None,
) -> Optional[Dict[str, Any]]:
    """Build exact shared HiGHS LP/MILP formulation for both Phase-A LP screening and Phase-B solve."""
    w_tuple = tuple(sorted(task.window))
    e1_iso = w_tuple[0]
    h_days = int(task.hold_days)
    per_side = max(4, int(task.per_side))
    contracts = _select_liquid_slice_contracts(snapshot, w_tuple, h_days, per_side=per_side)
    n = len(contracts)
    if n < 4:
        return None

    exps = sorted(snapshot["expirations"], key=lambda e: e["expiration"])
    exp_t_tr = [float(e["t_tr"]) for e in exps]
    exp_atm_iv = [float(e["atm_iv"]) for e in exps]
    e1_obj = next(e for e in exps if str(e["expiration"]) == e1_iso)

    s0 = float(snapshot["spot"])
    rate = float(snapshot["rate"])
    iv_e1 = float(e1_obj["atm_iv"])
    tau_h_tr = float(h_days) / clock.TRADING_DAYS_PER_YEAR
    tau_h_cal = tau_h_tr * (float(e1_obj["t_cal"]) / max(float(e1_obj["t_tr"]), 1e-9))
    sigma_h = s0 * iv_e1 * math.sqrt(tau_h_tr)
    delta_v = max(0.03, 0.15 * iv_e1)

    ratio_by_exp = {
        str(e["expiration"]): pricing.compute_two_way_atm_ratio(exp_t_tr, exp_atm_iv, float(e["t_tr"]), tau_h_tr)
        for e in exps
    }

    f0 = np.array([float(c["forward"]) for c in contracts], dtype=np.float64)
    k = np.array([float(c["strike"]) for c in contracts], dtype=np.float64)
    tt = np.array([float(c["t_tr"]) for c in contracts], dtype=np.float64)
    tc = np.array([float(c["t_cal"]) for c in contracts], dtype=np.float64)
    iv0 = np.array([float(c["iv"]) * ratio_by_exp.get(str(c["expiration"]), 1.0) for c in contracts], dtype=np.float64)
    carry = np.array([float(c.get("carry", rate)) for c in contracts], dtype=np.float64)
    skew = np.zeros(n, dtype=np.float64)
    eb = np.array([pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), +1, rules.phi_entry) for c in contracts], dtype=np.float64)
    es = np.array([pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), -1, rules.phi_entry) for c in contracts], dtype=np.float64)
    hs = np.array([0.5 * max(0.0, float(c["ask"]) - float(c["bid"])) for c in contracts], dtype=np.float64)
    ic = np.array([c["option_type"] == "C" for c in contracts], dtype=bool)

    pp, pm = core_bridge.build_scenario_matrices(
        f0, k, tt, tc, rate, iv0, carry, skew, eb, es, hs, ic,
        s0, sigma_h, tau_h_tr, tau_h_cal, _Z_MILP_GRID, BETA_S, ETA_CLEAN, delta_v, rules.phi_exit, rules.fee_per_side,
    )

    bpr_key = (w_tuple, round(rules.phi_entry, 6), round(rules.phi_exit, 6), round(rules.fee_per_side, 6), per_side, n)
    if bpr_cache is not None and bpr_key in bpr_cache:
        bpr_m = bpr_cache[bpr_key]
    else:
        bpr_m = bpr_mod.bpr_row_coefficients(
            contracts, e1_iso, s0, rate, rules.phi_entry, rules.phi_exit, rules.fee_per_side
        )
        if bpr_cache is not None:
            bpr_cache[bpr_key] = bpr_m

    w_milp = _gaussian_weights(_Z_MILP_GRID, float(rules.rv_iv_ratio))
    bpr_cap = float(task.bpr_cap)
    qty_ub_eff = max(1, min(int(task.qty_ub), int(rules.qty_ub), 2))
    has_x = qty_ub_eff >= 2

    ev_p = 0.70 * (pp[:, :, VOL_CORR] @ w_milp) + 0.30 * (pp[:, :, VOL_FLAT] @ w_milp)
    ev_m = 0.70 * (pm[:, :, VOL_CORR] @ w_milp) + 0.30 * (pm[:, :, VOL_FLAT] @ w_milp)

    if has_x:
        i_bpr, i_deb, i_vmin, i_tail = 4 * n, 4 * n + 1, 4 * n + 2, 4 * n + 3
        num_col = 4 * n + 4
        n_int = 4 * n
    else:
        i_bpr, i_deb, i_vmin, i_tail = 2 * n, 2 * n + 1, 2 * n + 2, 2 * n + 3
        num_col = 2 * n + 4
        n_int = 2 * n

    col_lb = np.zeros(num_col, dtype=np.float64)
    col_ub = np.ones(num_col, dtype=np.float64)
    if has_x:
        col_ub[0 : 2 * n] = float(qty_ub_eff)
    col_lb[i_bpr] = float(rules.bpr_min)
    col_ub[i_bpr] = bpr_cap
    col_lb[i_deb] = -INF
    col_ub[i_deb] = INF
    col_lb[i_vmin] = 0.0
    col_ub[i_vmin] = INF
    col_lb[i_tail] = 0.0
    col_ub[i_tail] = INF

    col_cost = np.zeros(num_col, dtype=np.float64)
    col_cost[0:n] = ev_p
    col_cost[n : 2 * n] = ev_m
    col_cost[i_vmin] = 0.25
    col_cost[i_bpr] = -0.02
    col_cost[i_tail] = -0.04

    integrality = [highspy.HighsVarType.kInteger] * n_int + [highspy.HighsVarType.kContinuous] * 4
    rl: List[float] = []
    ru: List[float] = []
    rs: List[int] = []
    ri: List[int] = []
    rv: List[float] = []

    def _add(cols: Sequence[int], vals: Sequence[float], lo: float, hi: float) -> None:
        rs.append(len(ri))
        for c_, v_ in zip(cols, vals):
            if abs(v_) > 1e-12:
                ri.append(int(c_))
                rv.append(float(v_))
        rl.append(float(lo))
        ru.append(float(hi))

    qp_idx = list(range(n))
    qm_idx = list(range(n, 2 * n))
    q_all = qp_idx + qm_idx

    min_l = max(2, min(int(rules.min_legs), 4))
    max_l = max(min_l, min(int(rules.max_legs), 8))

    if has_x:
        q_ub_f = float(qty_ub_eff)
        for i in range(n):
            _add([i, 2 * n + i], [1.0, -q_ub_f], -INF, 0.0)
            _add([2 * n + i, i], [1.0, -1.0], -INF, 0.0)
            _add([n + i, 3 * n + i], [1.0, -q_ub_f], -INF, 0.0)
            _add([3 * n + i, n + i], [1.0, -1.0], -INF, 0.0)
            _add([2 * n + i, 3 * n + i], [1.0, 1.0], -INF, 1.0)
        # Active leg count & total lot symmetry cap
        _add(list(range(2 * n, 4 * n)), [1.0] * (2 * n), float(min_l), float(max_l))
        _add(q_all, [1.0] * (2 * n), float(min_l), float(max_l + 2))
    else:
        for i in range(n):
            _add([i, n + i], [1.0, 1.0], -INF, 1.0)
        _add(q_all, [1.0] * (2 * n), float(min_l), float(max_l))

    # C4: 100% Defined Risk at every milestone expiration
    for e_iso in w_tuple:
        for ot in ("C", "P"):
            cs: List[int] = []
            vs: List[float] = []
            for i, c in enumerate(contracts):
                if str(c["expiration"]) >= e_iso and c["option_type"] == ot:
                    cs.extend([i, n + i])
                    vs.extend([1.0, -1.0])
            if cs:
                _add(cs, vs, 0.0, INF)

    # Centered Delta: |delta| <= max(10, 0.0012 * bpr_cap)
    d_lim = max(10.0, 0.0012 * bpr_cap)
    d_vec = [100.0 * float(c["delta"]) for c in contracts]
    _add(q_all, d_vec + [-x for x in d_vec], -d_lim, d_lim)

    # Positive Volga (vol convexity) unless relaxed
    if not task.drop_volga:
        v_vec = [100.0 * float(c["volga"]) for c in contracts]
        _add(q_all, v_vec + [-x for x in v_vec], 0.0, INF)

    # Optional user toggles
    if rules.velocity_on:
        _add(q_all + [i_bpr], pp[:, _Z_MILP_ATM_IDX, VOL_FLAT].tolist() + pm[:, _Z_MILP_ATM_IDX, VOL_FLAT].tolist() + [-float(rules.rho_min)], 0.0, INF)
        th_vec = [100.0 * float(c["theta_per_td"]) for c in contracts]
        _add(q_all + [i_bpr], th_vec + [-x for x in th_vec] + [-float(rules.theta_min)], 0.0, INF)
    if rules.short_front_theta:
        th_front = [100.0 * float(c["theta_per_td"]) if str(c["expiration"]) == e1_iso else 0.0 for c in contracts]
        _add(q_all, th_front + [-x for x in th_front], 0.0, INF)
        x_base = 3 * n if has_x else n
        f_xm = [x_base + i for i, c in enumerate(contracts) if str(c["expiration"]) == e1_iso]
        if f_xm:
            _add(f_xm, [1.0] * len(f_xm), 1.0, INF)

    # Exact debit & BPR (B1, B2, B3 coarse)
    _add(q_all + [i_deb], (-bpr_m.c_debit_p).tolist() + (-bpr_m.c_debit_m).tolist() + [1.0], 0.0, 0.0)
    _add([i_bpr, i_deb], [1.0, -1.0], 0.0, INF)
    for j in range(bpr_m.n_intr):
        intr = 100.0 * bpr_m.I_mat[j]
        _add(q_all + [i_bpr, i_deb], intr.tolist() + (-intr).tolist() + [1.0, -1.0], 0.0, INF)
    if rules.bpr_model == "conservative":
        for ridx in bpr_m.coarse_stress_indices:
            ri_ = int(ridx)
            _add(q_all + [i_bpr], bpr_m.stress_p[ri_].tolist() + bpr_m.stress_m[ri_].tolist() + [1.0], 0.0, INF)

    # Smooth Wide Green Tent on BOTH sides under correlated spot-vol (VOL_CORR)
    idx_core = [i for i, z in enumerate(_Z_MILP_GRID) if abs(float(z)) <= task.core_sd + 1e-6]
    eps_atm = 0.002 if task.relaxation_level == 0 else 0.0
    for zi in idx_core:
        eps_z = eps_atm if abs(float(_Z_MILP_GRID[zi])) <= 0.50 + 1e-6 else 0.0
        _add(q_all + [i_bpr], pp[:, zi, VOL_CORR].tolist() + pm[:, zi, VOL_CORR].tolist() + [-eps_z], 0.0, INF)

    # Vol-Agnostic survival across all 5 vol states at ATM
    vol_states = (VOL_FLAT, VOL_CORR, VOL_UP, VOL_DOWN) if (task.drop_anti or rules.drop_anti_core) else (VOL_FLAT, VOL_CORR, VOL_ANTI, VOL_UP, VOL_DOWN)
    eps_vol = 0.001 if task.relaxation_level == 0 else 0.0
    for u in vol_states:
        _add(q_all + [i_bpr], pp[:, _Z_MILP_ATM_IDX, u].tolist() + pm[:, _Z_MILP_ATM_IDX, u].tolist() + [-eps_vol], 0.0, INF)

    # Full-core-zone (z = -0.4σ, +0.4σ) vol resilience under VOL_UP and VOL_DOWN
    if task.relaxation_level == 0:
        for zi in _Z_MILP_SIDE_CORE_IDX:
            for u in (VOL_UP, VOL_DOWN):
                _add(q_all, pp[:, zi, u].tolist() + pm[:, zi, u].tolist(), 0.0, INF)

    # v_min_vol <= PnL(z, u) across all 12 core (z in {-0.4, 0, +0.4}) x (FLAT, CORR, UP, DOWN) points
    for zi in _Z_MILP_CORE_VOL_IDX:
        for u in (VOL_FLAT, VOL_CORR, VOL_UP, VOL_DOWN):
            _add(q_all + [i_vmin], pp[:, zi, u].tolist() + pm[:, zi, u].tolist() + [-1.0], 0.0, INF)

    # Soft tail penalty at ±3.0σ, ±3.5σ
    for zi in _MILP_TAIL_IDX:
        _add(q_all + [i_tail], pp[:, zi, VOL_CORR].tolist() + pm[:, zi, VOL_CORR].tolist() + [1.0], 0.0, INF)

    rs.append(len(ri))

    lp = highspy.HighsLp()
    lp.num_col_ = num_col
    lp.num_row_ = len(rl)
    lp.col_cost_ = col_cost
    lp.col_lower_ = col_lb
    lp.col_upper_ = col_ub
    lp.row_lower_ = np.asarray(rl, dtype=np.float64)
    lp.row_upper_ = np.asarray(ru, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.asarray(rs, dtype=np.int32)
    lp.a_matrix_.index_ = np.asarray(ri, dtype=np.int32)
    lp.a_matrix_.value_ = np.asarray(rv, dtype=np.float64)
    lp.integrality_ = integrality
    lp.sense_ = highspy.ObjSense.kMaximize

    return {
        "lp": lp,
        "contracts": contracts,
        "n": n,
        "w_tuple": w_tuple,
        "e1_iso": e1_iso,
        "h_days": h_days,
        "bpr_m": bpr_m,
        "bpr_cap": bpr_cap,
        "i_bpr": i_bpr,
        "has_x": has_x,
    }


def screen_tent_window_lp(
    snapshot: dict,
    task: TentMilpTask,
    rules: SolverRules,
    *,
    bpr_cache: Optional[Dict[Any, bpr_mod.BprMatrices]] = None,
    interrupt_check: Optional[Callable[[], bool]] = None,
) -> Tuple[str, bool, float, Optional[str]]:
    """Phase-A global LP relaxation screen for one TentMilpTask (never mislabels errors as infeasible)."""
    if interrupt_check is not None and interrupt_check():
        return "interrupted", False, float("-inf"), "Interrupted before LP screen"
    try:
        meta = _build_tent_lp_and_meta(snapshot, task, rules, bpr_cache=bpr_cache)
        if meta is None:
            return "infeasible", False, float("-inf"), "Insufficient liquid contracts"
        lp_rel = meta["lp"]
        lp_rel.integrality_ = []
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("presolve", "on")
        milp.attach_interrupt_callback(h, interrupt_check)
        h.passModel(lp_rel)
        h.run()
        status = h.getModelStatus()
        if status == highspy.HighsModelStatus.kInterrupt:
            return "interrupted", False, float("-inf"), "LP interrupted"
        if status in (highspy.HighsModelStatus.kInfeasible, highspy.HighsModelStatus.kUnboundedOrInfeasible):
            return "infeasible", False, float("-inf"), "LP relaxation infeasible"
        if status == highspy.HighsModelStatus.kOptimal:
            obj = float(h.getInfo().objective_function_value)
            bound_norm = obj / max(float(task.bpr_cap), 1.0)
            return "optimal", True, bound_norm, None
        return "solver_error", False, float("-inf"), f"LP status={status}"
    except Exception as exc:
        return "solver_error", False, float("-inf"), f"LP exception: {exc}"


def solve_tent_milp_task(
    snapshot: dict,
    task: TentMilpTask,
    rules: SolverRules,
    *,
    bpr_cache: Optional[Dict[Any, bpr_mod.BprMatrices]] = None,
    node_budget: Optional[int] = None,
    has_budget_cap: bool = False,
    on_structure: Optional[Callable[[Dict[str, Any]], None]] = None,
    interrupt_check: Optional[Callable[[], bool]] = None,
    enumerate_count: int = 2,
) -> Dict[str, Any]:
    """Solve one clean Tent-EV-Vol MILP slice with ratio legs & exact lazy BPR stress cuts."""
    w_tuple = tuple(sorted(task.window))
    e1_iso = w_tuple[0]
    h_days = int(task.hold_days)
    budget = int(node_budget if node_budget is not None else min(rules.node_limit, 1500))

    if interrupt_check is not None and interrupt_check():
        return {
            "window": list(w_tuple), "hold_days": h_days, "wave": task.wave,
            "status": "interrupted", "exhausted": False, "interrupted": True,
            "count": 0, "nodes": 0, "structures": [],
        }

    meta = _build_tent_lp_and_meta(snapshot, task, rules, bpr_cache=bpr_cache)
    if meta is None:
        return {
            "window": list(w_tuple), "hold_days": h_days, "wave": task.wave,
            "status": "infeasible", "exhausted": True, "interrupted": False,
            "count": 0, "nodes": 0, "structures": [],
        }

    lp = meta["lp"]
    contracts = meta["contracts"]
    n = int(meta["n"])
    bpr_m = meta["bpr_m"]
    bpr_cap = float(meta["bpr_cap"])
    i_bpr = int(meta["i_bpr"])
    has_x = bool(meta["has_x"])

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("random_seed", int(rules.seed))
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", "on")
    h.setOptionValue("mip_rel_gap", 0.04)
    milp.attach_interrupt_callback(h, interrupt_check)
    h.passModel(lp)

    structures: List[Dict[str, Any]] = []
    total_nodes = 0
    lazy_cuts = 0
    exhausted = True
    interrupted = False
    solve_status = "optimal"

    while len(structures) < enumerate_count:
        if interrupt_check is not None and interrupt_check():
            interrupted = True
            exhausted = False
            solve_status = "interrupted"
            break
        rem_nodes = budget - total_nodes
        if rem_nodes <= 0:
            exhausted = False
            solve_status = "node_limit"
            break
        h.setOptionValue("mip_max_nodes", max(1, rem_nodes))
        h.run()
        status = h.getModelStatus()
        info = h.getInfo()
        total_nodes += int(getattr(info, "mip_node_count", 0))

        if status in (highspy.HighsModelStatus.kInfeasible, highspy.HighsModelStatus.kUnboundedOrInfeasible):
            solve_status = "optimal" if structures else "infeasible"
            exhausted = True
            break
        if status == highspy.HighsModelStatus.kInterrupt:
            interrupted = True
            exhausted = False
            solve_status = "interrupted"
            break

        has_primal = info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
        is_opt = status in (highspy.HighsModelStatus.kOptimal, highspy.HighsModelStatus.kObjectiveBound, highspy.HighsModelStatus.kObjectiveTarget)
        if not is_opt:
            exhausted = False
            solve_status = "node_limit"
            if not has_primal:
                break

        sol = np.asarray(h.getSolution().col_value, dtype=np.float64)
        qp = np.rint(sol[0:n]).astype(np.int32)
        qm = np.rint(sol[n : 2 * n]).astype(np.int32)
        bpr_var = float(sol[i_bpr])

        # Exact lazy BPR stress cutting plane
        bpr_res = bpr_mod.evaluate_bpr(qp.astype(np.float64), qm.astype(np.float64), bpr_m, model=rules.bpr_model, bpr_min=rules.bpr_min)
        if rules.bpr_model == "conservative" and bpr_res.bpr > bpr_var + 0.50 and bpr_res.binding_kind == 3:
            sp_row = bpr_m.stress_p[bpr_res.binding_index]
            sm_row = bpr_m.stress_m[bpr_res.binding_index]
            c_idx = [i_bpr]
            c_val = [1.0]
            nz_p = np.nonzero(np.abs(sp_row) > 1e-12)[0]
            nz_m = np.nonzero(np.abs(sm_row) > 1e-12)[0]
            if nz_p.size:
                c_idx.extend(nz_p.tolist())
                c_val.extend(sp_row[nz_p].tolist())
            if nz_m.size:
                c_idx.extend((n + nz_m).tolist())
                c_val.extend(sm_row[nz_m].tolist())
            h.addRow(0.0, INF, len(c_idx), np.asarray(c_idx, dtype=np.int32), np.asarray(c_val, dtype=np.float64))
            lazy_cuts += 1
            if not is_opt:
                break
            continue

        # Score candidate on dense 121-point ±4σ grid (only active legs!)
        active_legs = [(contracts[i], int(qp[i] - qm[i])) for i in range(n) if int(qp[i] - qm[i]) != 0]
        if active_legs and bpr_res.bpr <= bpr_cap + 1.0:
            active_sc = _build_score_cache_entry(
                snapshot,
                e1_iso,
                h_days,
                rules,
                contracts_subset=[c for c, _ in active_legs],
            )
            proof = "optimal" if status == highspy.HighsModelStatus.kOptimal else ("gap" if is_opt else "node_limit")
            s_out = score_tent_structure(
                legs_with_qty=active_legs,
                snapshot=snapshot,
                window_exps=w_tuple,
                h_days=h_days,
                rules=rules,
                score_entry=active_sc,
                bpr_res=bpr_res,
                milp_bpr=bpr_var,
                wave=task.wave,
                proof=proof,
                relaxation_level=task.relaxation_level,
                relaxations=list(task.relaxations),
                has_budget_cap=has_budget_cap,
                budget_usd=bpr_cap,
                source_tag="MILP",
            )
            m_out = s_out["metrics"]
            keep = float(m_out["ev_usd"]) > 0.0 or (
                task.relaxation_level > 0
                and float(m_out["p_atm"]) > 0.0
                and min(float(m_out["plateau_sd"]["down"]), float(m_out["plateau_sd"]["up"])) >= 0.70
            )
            if keep:
                structures.append(s_out)
                if on_structure is not None:
                    on_structure(s_out)

        # Diversifying no-good cut on active leg support
        if has_x:
            act_cols = [2 * n + i for i in range(n) if qp[i] > 0] + [3 * n + i for i in range(n) if qm[i] > 0]
        else:
            act_cols = [i for i in range(n) if qp[i] > 0] + [n + i for i in range(n) if qm[i] > 0]
        if len(act_cols) >= 2:
            h.addRow(-INF, float(len(act_cols) - 2), len(act_cols), np.asarray(act_cols, dtype=np.int32), np.ones(len(act_cols), dtype=np.float64))
        else:
            break
        if not is_opt:
            break

    return {
        "window": list(w_tuple),
        "hold_days": h_days,
        "wave": int(task.wave),
        "status": solve_status,
        "exhausted": exhausted,
        "interrupted": interrupted,
        "count": len(structures),
        "nodes": total_nodes,
        "lazy_bpr_cuts": lazy_cuts,
        "verifier_rejected": 0,
        "structures": structures,
    }


def evaluate_structure_across_holds_tent(
    struct: Dict[str, Any],
    snapshot: dict,
    rules: SolverRules,
) -> Dict[str, Any]:
    """Re-evaluate discovered structure across hold_days grid using clean ±4σ EV/win/buffer scorer."""
    e1_iso = str(struct["window"][0])
    e1_obj = next((e for e in snapshot["expirations"] if str(e["expiration"]) == e1_iso), None)
    if e1_obj is None:
        return struct
    tdays_e1 = float(e1_obj["dte_trading"])
    valid_holds = [int(h) for h in clock.HOLD_GRID if float(h) <= tdays_e1 - 1.0 + 1e-6]
    if not valid_holds:
        return struct

    exp_map = {str(e["expiration"]): e for e in snapshot["expirations"]}
    leg_objs: List[Tuple[dict, int]] = []
    for l in struct["legs"]:
        e_o = exp_map.get(str(l["expiration"]))
        if e_o is None:
            return struct
        match = next(
            (c for c in e_o["contracts"] if c["option_type"] == l["option_type"] and abs(float(c["strike"]) - float(l["strike"])) < 1e-4),
            None,
        )
        if match is None:
            return struct
        leg_objs.append((match, int(l["qty"])))

    # BPR is hold-independent: compute ONCE for this structure's active legs
    active_contracts = [c for c, _ in leg_objs]
    qp_a = np.asarray([max(0, q) for _, q in leg_objs], dtype=np.float64)
    qm_a = np.asarray([max(0, -q) for _, q in leg_objs], dtype=np.float64)
    local_mats = bpr_mod.bpr_row_coefficients(
        contracts=active_contracts,
        e1_iso=e1_iso,
        spot=float(snapshot["spot"]),
        rate=float(snapshot["rate"]),
        phi_entry=rules.phi_entry,
        phi_exit=rules.phi_exit,
        fee_per_side=rules.fee_per_side,
    )
    bpr_res = bpr_mod.evaluate_bpr(qp_a, qm_a, local_mats, model=rules.bpr_model, bpr_min=rules.bpr_min)

    feasible_holds: List[int] = [int(struct["best_hold_days"])]
    best_struct = struct
    best_j = float(struct["metrics"]["j"])

    for h_val in valid_holds:
        cand = score_tent_structure(
            legs_with_qty=leg_objs,
            snapshot=snapshot,
            window_exps=tuple(struct["window"]),
            h_days=h_val,
            rules=rules,
            bpr_res=bpr_res,
            wave=int(struct["wave"]),
            proof=str(struct.get("proof", "optimal")),
            relaxation_level=int(struct.get("relaxation_level", 0)),
            relaxations=list(struct.get("relaxations", [])),
            has_budget_cap=struct.get("sizing", {}).get("n_for_budget") is not None,
            budget_usd=float(struct.get("sizing", {}).get("budget_usd", rules.bpr_ub)),
            source_tag=str(struct.get("source_tag", "MILP")),
        )
        m = cand["metrics"]
        if (
            m["ev_usd"] > 0.0
            and m["p_atm"] > 0.0
            and m["atm_pnl_vol_down"] > 0.0
            and m["atm_pnl_vol_up"] > 0.0
            and min(m["plateau_sd"]["down"], m["plateau_sd"]["up"]) >= 0.75
        ):
            feasible_holds.append(h_val)
            if float(m["j"]) > best_j + 1e-6:
                best_j = float(m["j"])
                best_struct = cand

    best_struct["feasible_holds"] = sorted(set(feasible_holds))
    return best_struct
