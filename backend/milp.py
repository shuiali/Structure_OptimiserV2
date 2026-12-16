"""Pure-MILP Discovery Engine using direct highspy, Exact Lazy BPR Cuts & 2-Wave Sweep."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import highspy
import numpy as np

from backend import bpr as bpr_mod
from backend import clock, core_bridge, pricing, scenarios
from backend.rules import SolverRules

INF = highspy.kHighsInf
EventCallback = Callable[[str, Dict[str, Any]], None]
InterruptCheck = Callable[[], bool]


def attach_interrupt_callback(
    h: highspy.Highs,
    interrupt_check: Optional[InterruptCheck],
) -> None:
    """Dynamically attaches HiGHS MIP interrupt callback across highspy 1.7-1.16+."""
    if interrupt_check is None:
        return
    cb_enum = getattr(getattr(highspy, "cb", highspy), "HighsCallbackType", None)
    if cb_enum is None or not hasattr(cb_enum, "kCallbackMipInterrupt"):
        return

    def _cb(cb_type: Any, message: Any, data_out: Any, data_in: Any, user_data: Any) -> None:
        if interrupt_check():
            data_in.user_interrupt = True

    h.setCallback(_cb, None)
    h.startCallback(cb_enum.kCallbackMipInterrupt)


class ColumnMap:
    """Deterministic contiguous column layout for Window W (n contracts, m ext points/side)."""

    def __init__(self, n: int, m_ext: int) -> None:
        self.n = n
        self.m_ext = m_ext
        self.bp0 = np.arange(0, n, dtype=np.int32)
        self.bp1 = np.arange(n, 2 * n, dtype=np.int32)
        self.bm0 = np.arange(2 * n, 3 * n, dtype=np.int32)
        self.bm1 = np.arange(3 * n, 4 * n, dtype=np.int32)
        self.xp = np.arange(4 * n, 5 * n, dtype=np.int32)
        self.xm = np.arange(5 * n, 6 * n, dtype=np.int32)
        base = 6 * n
        self.idx_bpr = base
        self.idx_tail = base + 1
        self.idx_omega = base + 2
        self.g_neg = np.arange(base + 3, base + 3 + m_ext, dtype=np.int32)
        self.g_pos = np.arange(base + 3 + m_ext, base + 3 + 2 * m_ext, dtype=np.int32)
        self.total_cols = base + 3 + 2 * m_ext

    def all_beta_cols(self) -> np.ndarray:
        return np.concatenate([self.bp0, self.bp1, self.bm0, self.bm1])


def add_linear_pnl_row(
    rows_lb: List[float],
    rows_ub: List[float],
    row_starts: List[int],
    row_idx: List[int],
    row_val: List[float],
    cmap: ColumnMap,
    coeff_qp: np.ndarray,
    coeff_qm: np.ndarray,
    extra_cols: List[Tuple[int, float]],
    lb: float,
    ub: float,
) -> None:
    """Appends sum_i (coeff_qp[i]*(bp0+2*bp1) + coeff_qm[i]*(bm0+2*bm1)) + extras in [lb, ub]."""
    row_starts.append(len(row_idx))
    for i in range(cmap.n):
        cp = float(coeff_qp[i])
        if abs(cp) > 1e-12:
            row_idx.extend([int(cmap.bp0[i]), int(cmap.bp1[i])])
            row_val.extend([cp, 2.0 * cp])
        cm = float(coeff_qm[i])
        if abs(cm) > 1e-12:
            row_idx.extend([int(cmap.bm0[i]), int(cmap.bm1[i])])
            row_val.extend([cm, 2.0 * cm])
    for col, val in extra_cols:
        if abs(val) > 1e-12:
            row_idx.append(int(col))
            row_val.append(float(val))
    rows_lb.append(float(lb))
    rows_ub.append(float(ub))


def _add_sparse_row(
    rows_lb: List[float],
    rows_ub: List[float],
    row_starts: List[int],
    row_idx: List[int],
    row_val: List[float],
    cols: Sequence[int],
    vals: Sequence[float],
    lb: float,
    ub: float,
) -> None:
    row_starts.append(len(row_idx))
    for col, val in zip(cols, vals):
        if abs(val) > 1e-12:
            row_idx.append(int(col))
            row_val.append(float(val))
    rows_lb.append(float(lb))
    rows_ub.append(float(ub))


def compute_tight_big_m(
    pi_plus_z_flat: np.ndarray,
    pi_minus_z_flat: np.ndarray,
    qty_ub: int,
    max_legs: int,
    bpr_ub: float,
    plateau_eps_bpr: float,
) -> float:
    """Exact tight Big-M using ONLY top-L_max contract exposures (40-80x tighter than sum-all)."""
    per_c = qty_ub * np.maximum(np.abs(pi_plus_z_flat), np.abs(pi_minus_z_flat))
    k = min(max_legs, len(per_c))
    top_sum = float(np.sort(per_c)[-k:].sum()) if k > 0 else 0.0
    return bpr_ub * (1.0 + plateau_eps_bpr) + top_sum + 1.0


def add_lazy_bpr_stress_cut(
    h: highspy.Highs,
    cmap: ColumnMap,
    stress_p_row: np.ndarray,
    stress_m_row: np.ndarray,
) -> None:
    """Injects BPR + sum_i (q_p[i]*stress_p[i] + q_m[i]*stress_m[i]) >= 0 via h.addRow."""
    idx = [int(cmap.idx_bpr)]
    val = [1.0]
    for i in range(cmap.n):
        sp = float(stress_p_row[i])
        if abs(sp) > 1e-12:
            idx.extend([int(cmap.bp0[i]), int(cmap.bp1[i])])
            val.extend([sp, 2.0 * sp])
        sm = float(stress_m_row[i])
        if abs(sm) > 1e-12:
            idx.extend([int(cmap.bm0[i]), int(cmap.bm1[i])])
            val.extend([sm, 2.0 * sm])
    h.addRow(0.0, INF, len(idx), np.asarray(idx, dtype=np.int32), np.asarray(val, dtype=np.float64))


def add_exact_nogood_cut(h: highspy.Highs, cmap: ColumnMap, sol_col_values: np.ndarray) -> None:
    """Exact bit-vector no-good cut over all beta columns (bijection with signed quantities)."""
    beta_cols = cmap.all_beta_cols()
    bits = np.rint(sol_col_values[beta_cols]).astype(np.int32)
    s1_count = int(bits.sum())
    vals = np.where(bits == 1, 1.0, -1.0).astype(np.float64)
    h.addRow(-INF, float(s1_count - 1), len(beta_cols), beta_cols, vals)


@dataclass
class WindowModelBundle:
    lp: highspy.HighsLp
    cmap: ColumnMap
    contracts: List[dict]
    pi_plus: np.ndarray
    pi_minus: np.ndarray
    iv0_h: np.ndarray
    bpr_mats: bpr_mod.BprMatrices
    scen_entry: scenarios.ScenarioMatrixCacheEntry
    window_exps: Tuple[str, ...]
    h_days: int
    bpr_ub_eff: float


def _configure_highs(h: highspy.Highs, rules: SolverRules, interrupt_check: Optional[InterruptCheck]) -> None:
    h.setOptionValue("output_flag", False)
    h.setOptionValue("random_seed", int(rules.seed))
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", "on")
    h.setOptionValue("mip_rel_gap", float(rules.mip_rel_gap))
    h.setOptionValue("mip_abs_gap", float(rules.mip_abs_gap))
    h.setOptionValue("mip_max_nodes", int(rules.node_limit))
    attach_interrupt_callback(h, interrupt_check)


def build_window_model(
    snapshot: dict,
    window_exps: Sequence[str],
    h_days: int,
    rules: SolverRules,
    max_bpr: Optional[float] = None,
    scen_entry: Optional[scenarios.ScenarioMatrixCacheEntry] = None,
    bpr_cache: Optional[Dict[Tuple[str, ...], bpr_mod.BprMatrices]] = None,
) -> WindowModelBundle:
    """Build HiGHS MILP model ONCE for expiration window W at hold h."""
    w_tuple = tuple(sorted(window_exps))
    e1_iso = w_tuple[0]

    if scen_entry is None:
        scen_entry = scenarios.get_or_build_scenarios(snapshot, e1_iso, h_days, rules)

    w_contracts, pi_p, pi_m, iv0_h = scenarios.slice_window_scenarios(scen_entry, w_tuple)
    n = len(w_contracts)
    if n == 0:
        raise ValueError(f"Empty contract slice for window {w_tuple} at h={h_days}")

    if bpr_cache is not None and w_tuple in bpr_cache:
        bpr_mats = bpr_cache[w_tuple]
    else:
        bpr_mats = bpr_mod.bpr_row_coefficients(
            contracts=w_contracts,
            e1_iso=e1_iso,
            spot=float(snapshot["spot"]),
            rate=float(snapshot["rate"]),
            phi_entry=rules.phi_entry,
            phi_exit=rules.phi_exit,
            fee_per_side=rules.fee_per_side,
        )
        if bpr_cache is not None:
            bpr_cache[w_tuple] = bpr_mats

    layout = scen_entry.layout
    omega_ub = max(float(rules.plateau_sd), float(rules.plateau_target_sd))
    m_ext = min(
        len(layout.idx_ext_pos),
        max(0, int(round((omega_ub - float(rules.plateau_sd)) / 0.1))),
    )
    cmap = ColumnMap(n, m_ext)

    bpr_ub_eff = float(rules.bpr_ub) if max_bpr is None else min(float(rules.bpr_ub), float(max_bpr))
    if bpr_ub_eff < rules.bpr_min:
        bpr_ub_eff = float(rules.bpr_min)

    num_col = cmap.total_cols
    col_lower = np.zeros(num_col, dtype=np.float64)
    col_upper = np.ones(num_col, dtype=np.float64)
    col_cost = np.zeros(num_col, dtype=np.float64)
    integrality = np.full(num_col, highspy.HighsVarType.kInteger, dtype=object)

    if rules.qty_ub == 1:
        col_upper[cmap.bp1] = 0.0
        col_upper[cmap.bm1] = 0.0

    col_lower[cmap.idx_bpr] = float(rules.bpr_min)
    col_upper[cmap.idx_bpr] = bpr_ub_eff
    integrality[cmap.idx_bpr] = highspy.HighsVarType.kContinuous

    col_lower[cmap.idx_tail] = 0.0
    col_upper[cmap.idx_tail] = INF
    integrality[cmap.idx_tail] = highspy.HighsVarType.kContinuous

    col_lower[cmap.idx_omega] = float(rules.plateau_sd)
    col_upper[cmap.idx_omega] = omega_ub
    integrality[cmap.idx_omega] = highspy.HighsVarType.kContinuous

    # Objective: P_atm(q) - lam_bpr*BPR - lam_tail*Tail + lam_theta*Theta(q)*h + omega_tb*(omega - plateau_sd)
    pi_p_atm = pi_p[:, layout.idx_atm, scenarios.VOL_FLAT]
    pi_m_atm = pi_m[:, layout.idx_atm, scenarios.VOL_FLAT]
    theta_vec = np.asarray([100.0 * float(c["theta_per_td"]) for c in w_contracts], dtype=np.float64)
    th_term = rules.obj_lambda_theta * float(h_days) * theta_vec

    col_cost[cmap.bp0] = pi_p_atm + th_term
    col_cost[cmap.bp1] = 2.0 * (pi_p_atm + th_term)
    col_cost[cmap.bm0] = pi_m_atm - th_term
    col_cost[cmap.bm1] = 2.0 * (pi_m_atm - th_term)
    col_cost[cmap.idx_bpr] = -float(rules.obj_lambda_bpr)
    col_cost[cmap.idx_tail] = -float(rules.obj_lambda_tail)
    col_cost[cmap.idx_omega] = float(rules.obj_omega_tiebreak)
    obj_offset = -float(rules.obj_omega_tiebreak) * float(rules.plateau_sd)

    rows_lb: List[float] = []
    rows_ub: List[float] = []
    row_starts: List[int] = []
    row_idx: List[int] = []
    row_val: List[float] = []

    # Bit-to-active linking & C1
    for i in range(n):
        xp_i = int(cmap.xp[i])
        xm_i = int(cmap.xm[i])
        bp0_i = int(cmap.bp0[i])
        bp1_i = int(cmap.bp1[i])
        bm0_i = int(cmap.bm0[i])
        bm1_i = int(cmap.bm1[i])

        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, [xp_i, bp0_i], [1.0, -1.0], 0.0, INF)
        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, [xp_i, bp1_i], [1.0, -1.0], 0.0, INF)
        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, [xp_i, bp0_i, bp1_i], [1.0, -1.0, -1.0], -INF, 0.0)

        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, [xm_i, bm0_i], [1.0, -1.0], 0.0, INF)
        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, [xm_i, bm1_i], [1.0, -1.0], 0.0, INF)
        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, [xm_i, bm0_i, bm1_i], [1.0, -1.0, -1.0], -INF, 0.0)

        if rules.qty_ub == 2:
            _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, [bp0_i, bp1_i], [1.0, 2.0], -INF, 2.0)
            _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, [bm0_i, bm1_i], [1.0, 2.0], -INF, 2.0)

        # C1: xp[i] + xm[i] <= 1
        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, [xp_i, xm_i], [1.0, 1.0], -INF, 1.0)

    # C2: min_legs <= sum(xp + xm) <= max_legs
    all_x = np.concatenate([cmap.xp, cmap.xm]).tolist()
    _add_sparse_row(
        rows_lb, rows_ub, row_starts, row_idx, row_val,
        all_x, [1.0] * len(all_x), float(rules.min_legs), float(rules.max_legs),
    )

    # C3: every E_k in W has >= 1 active leg
    for e_iso in w_tuple:
        e_cols: List[int] = []
        for i, c in enumerate(w_contracts):
            if c["expiration"] == e_iso:
                e_cols.extend([int(cmap.xp[i]), int(cmap.xm[i])])
        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, e_cols, [1.0] * len(e_cols), 1.0, INF)

    # C4: 100% defined risk at every milestone E_k in W for C and P
    for e_iso in w_tuple:
        for opt_type in ("C", "P"):
            cols_c4: List[int] = []
            vals_c4: List[float] = []
            for i, c in enumerate(w_contracts):
                if c["expiration"] >= e_iso and c["option_type"] == opt_type:
                    cols_c4.extend([int(cmap.bp0[i]), int(cmap.bp1[i]), int(cmap.bm0[i]), int(cmap.bm1[i])])
                    vals_c4.extend([1.0, 2.0, -1.0, -2.0])
            if cols_c4:
                _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, cols_c4, vals_c4, 0.0, INF)

    # C5: zero-variable primitive ratio (at least one odd quantity; post-filters gcd == 3)
    if rules.primitive_only:
        odd_cols = np.concatenate([cmap.bp0, cmap.bm0]).tolist()
        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, odd_cols, [1.0] * len(odd_cols), 1.0, INF)

    # B1: BPR - Debit(q) >= 0
    add_linear_pnl_row(
        rows_lb, rows_ub, row_starts, row_idx, row_val,
        cmap, -bpr_mats.c_debit_p, -bpr_mats.c_debit_m, [(cmap.idx_bpr, 1.0)], 0.0, INF,
    )

    # B2: intrinsic worst-case across G_intr
    for j in range(bpr_mats.n_intr):
        intr_j = bpr_mats.I_mat[j]
        cp_b2 = 100.0 * intr_j - bpr_mats.c_debit_p
        cm_b2 = -100.0 * intr_j - bpr_mats.c_debit_m
        add_linear_pnl_row(
            rows_lb, rows_ub, row_starts, row_idx, row_val,
            cmap, cp_b2, cm_b2, [(cmap.idx_bpr, 1.0)], 0.0, INF,
        )

    # B3 (Coarse 57 rows seeded; exact lazy cuts added on integer incumbents)
    if rules.bpr_model == "conservative":
        for r_idx in bpr_mats.coarse_stress_indices:
            ri = int(r_idx)
            add_linear_pnl_row(
                rows_lb, rows_ub, row_starts, row_idx, row_val,
                cmap, bpr_mats.stress_p[ri], bpr_mats.stress_m[ri], [(cmap.idx_bpr, 1.0)], 0.0, INF,
            )

    # C6: Hard plateau in {flat, corr}
    for z_idx in layout.idx_hard:
        zi = int(z_idx)
        for u in (scenarios.VOL_FLAT, scenarios.VOL_CORR):
            add_linear_pnl_row(
                rows_lb, rows_ub, row_starts, row_idx, row_val,
                cmap, pi_p[:, zi, u], pi_m[:, zi, u], [(cmap.idx_bpr, -float(rules.plateau_eps_bpr))], 0.0, INF,
            )

    # C7: Core zone in {vol+, vol-} (+ {anti} unless drop_anti_core)
    core_states = (
        (scenarios.VOL_UP, scenarios.VOL_DOWN)
        if rules.drop_anti_core
        else (scenarios.VOL_ANTI, scenarios.VOL_UP, scenarios.VOL_DOWN)
    )
    for z_idx in layout.idx_core:
        zi = int(z_idx)
        for u in core_states:
            add_linear_pnl_row(
                rows_lb, rows_ub, row_starts, row_idx, row_val,
                cmap, pi_p[:, zi, u], pi_m[:, zi, u], [(cmap.idx_bpr, -float(rules.core_eps_bpr))], 0.0, INF,
            )

    # C8: Exact Top-L_max Big-M plateau extension
    if m_ext > 0:
        for j in range(m_ext):
            zn = int(layout.idx_ext_neg[j])
            m_n = compute_tight_big_m(
                pi_p[:, zn, scenarios.VOL_FLAT],
                pi_m[:, zn, scenarios.VOL_FLAT],
                rules.qty_ub,
                rules.max_legs,
                bpr_ub_eff,
                rules.plateau_eps_bpr,
            )
            add_linear_pnl_row(
                rows_lb, rows_ub, row_starts, row_idx, row_val,
                cmap,
                pi_p[:, zn, scenarios.VOL_FLAT],
                pi_m[:, zn, scenarios.VOL_FLAT],
                [(cmap.idx_bpr, -float(rules.plateau_eps_bpr)), (int(cmap.g_neg[j]), -m_n)],
                -m_n,
                INF,
            )

            zp = int(layout.idx_ext_pos[j])
            m_p = compute_tight_big_m(
                pi_p[:, zp, scenarios.VOL_FLAT],
                pi_m[:, zp, scenarios.VOL_FLAT],
                rules.qty_ub,
                rules.max_legs,
                bpr_ub_eff,
                rules.plateau_eps_bpr,
            )
            add_linear_pnl_row(
                rows_lb, rows_ub, row_starts, row_idx, row_val,
                cmap,
                pi_p[:, zp, scenarios.VOL_FLAT],
                pi_m[:, zp, scenarios.VOL_FLAT],
                [(cmap.idx_bpr, -float(rules.plateau_eps_bpr)), (int(cmap.g_pos[j]), -m_p)],
                -m_p,
                INF,
            )

        for j in range(m_ext - 1):
            _add_sparse_row(
                rows_lb, rows_ub, row_starts, row_idx, row_val,
                [int(cmap.g_neg[j + 1]), int(cmap.g_neg[j])], [1.0, -1.0], -INF, 0.0,
            )
            _add_sparse_row(
                rows_lb, rows_ub, row_starts, row_idx, row_val,
                [int(cmap.g_pos[j + 1]), int(cmap.g_pos[j])], [1.0, -1.0], -INF, 0.0,
            )

        _add_sparse_row(
            rows_lb, rows_ub, row_starts, row_idx, row_val,
            [cmap.idx_omega] + cmap.g_neg.tolist(),
            [1.0] + [-0.1] * m_ext,
            -INF,
            float(rules.plateau_sd),
        )
        _add_sparse_row(
            rows_lb, rows_ub, row_starts, row_idx, row_val,
            [cmap.idx_omega] + cmap.g_pos.tolist(),
            [1.0] + [-0.1] * m_ext,
            -INF,
            float(rules.plateau_sd),
        )

    # C9: Optional velocity constraints
    if rules.velocity_on:
        add_linear_pnl_row(
            rows_lb, rows_ub, row_starts, row_idx, row_val,
            cmap, pi_p_atm, pi_m_atm, [(cmap.idx_bpr, -float(rules.rho_min))], 0.0, INF,
        )
        add_linear_pnl_row(
            rows_lb, rows_ub, row_starts, row_idx, row_val,
            cmap, theta_vec, -theta_vec, [(cmap.idx_bpr, -float(rules.theta_min))], 0.0, INF,
        )

    # C10: Optional short front theta constraints
    if rules.short_front_theta:
        front_theta_p = np.where([c["expiration"] == e1_iso for c in w_contracts], theta_vec, 0.0)
        add_linear_pnl_row(
            rows_lb, rows_ub, row_starts, row_idx, row_val,
            cmap, front_theta_p, -front_theta_p, [], 0.0, INF,
        )
        front_xm = [int(cmap.xm[i]) for i, c in enumerate(w_contracts) if c["expiration"] == e1_iso]
        _add_sparse_row(rows_lb, rows_ub, row_starts, row_idx, row_val, front_xm, [1.0] * len(front_xm), 1.0, INF)

    # C11: Tail caps at ±2.2σ and ±2.5σ in {flat, corr}
    for u in (scenarios.VOL_FLAT, scenarios.VOL_CORR):
        for zi, lam in (
            (layout.idx_tail_2p2_neg, rules.lambda_tail_2p2),
            (layout.idx_tail_2p2_pos, rules.lambda_tail_2p2),
            (layout.idx_tail_2p5_neg, rules.lambda_tail_2p5),
            (layout.idx_tail_2p5_pos, rules.lambda_tail_2p5),
        ):
            add_linear_pnl_row(
                rows_lb, rows_ub, row_starts, row_idx, row_val,
                cmap,
                pi_p[:, zi, u] + float(lam) * pi_p_atm,
                pi_m[:, zi, u] + float(lam) * pi_m_atm,
                [],
                0.0,
                INF,
            )

    # C12: Outward slope along BOTH positive (1.8->3.0) AND negative (-1.8->-3.0) wings
    slope_coeff = 0.1 * float(rules.kappa_slope)
    for u in (scenarios.VOL_FLAT, scenarios.VOL_CORR):
        for wing_indices in (layout.idx_slope_pos, layout.idx_slope_neg):
            for k in range(len(wing_indices) - 1):
                z0 = int(wing_indices[k])
                z1 = int(wing_indices[k + 1])
                add_linear_pnl_row(
                    rows_lb, rows_ub, row_starts, row_idx, row_val,
                    cmap,
                    pi_p[:, z1, u] - pi_p[:, z0, u] + slope_coeff * pi_p_atm,
                    pi_m[:, z1, u] - pi_m[:, z0, u] + slope_coeff * pi_m_atm,
                    [],
                    0.0,
                    INF,
                )

    # C13: Tail penalty at {±3.0, ±3.5} in {flat, corr, anti}
    for z_idx in layout.idx_tail_penalty:
        zi = int(z_idx)
        for u in (scenarios.VOL_FLAT, scenarios.VOL_CORR, scenarios.VOL_ANTI):
            add_linear_pnl_row(
                rows_lb, rows_ub, row_starts, row_idx, row_val,
                cmap, pi_p[:, zi, u], pi_m[:, zi, u], [(cmap.idx_tail, 1.0)], 0.0, INF,
            )

    row_starts.append(len(row_idx))

    lp = highspy.HighsLp()
    lp.num_col_ = num_col
    lp.num_row_ = len(rows_lb)
    lp.col_cost_ = col_cost
    lp.col_lower_ = col_lower
    lp.col_upper_ = col_upper
    lp.row_lower_ = np.asarray(rows_lb, dtype=np.float64)
    lp.row_upper_ = np.asarray(rows_ub, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.asarray(row_starts, dtype=np.int32)
    lp.a_matrix_.index_ = np.asarray(row_idx, dtype=np.int32)
    lp.a_matrix_.value_ = np.asarray(row_val, dtype=np.float64)
    lp.integrality_ = list(integrality)
    lp.sense_ = highspy.ObjSense.kMaximize
    lp.offset_ = obj_offset

    return WindowModelBundle(
        lp=lp,
        cmap=cmap,
        contracts=w_contracts,
        pi_plus=pi_p,
        pi_minus=pi_m,
        iv0_h=iv0_h,
        bpr_mats=bpr_mats,
        scen_entry=scen_entry,
        window_exps=w_tuple,
        h_days=int(h_days),
        bpr_ub_eff=bpr_ub_eff,
    )


def screen_window_lp(
    bundle: WindowModelBundle,
    rules: SolverRules,
    interrupt_check: Optional[InterruptCheck] = None,
) -> Tuple[bool, float, str]:
    """Solve continuous LP relaxation of (W, h). Returns (feasible, bound, certificate)."""
    lp_relax = highspy.HighsLp()
    lp_relax.num_col_ = bundle.lp.num_col_
    lp_relax.num_row_ = bundle.lp.num_row_
    lp_relax.col_cost_ = bundle.lp.col_cost_
    lp_relax.col_lower_ = bundle.lp.col_lower_
    lp_relax.col_upper_ = bundle.lp.col_upper_
    lp_relax.row_lower_ = bundle.lp.row_lower_
    lp_relax.row_upper_ = bundle.lp.row_upper_
    lp_relax.a_matrix_.format_ = bundle.lp.a_matrix_.format_
    lp_relax.a_matrix_.start_ = bundle.lp.a_matrix_.start_
    lp_relax.a_matrix_.index_ = bundle.lp.a_matrix_.index_
    lp_relax.a_matrix_.value_ = bundle.lp.a_matrix_.value_
    lp_relax.sense_ = bundle.lp.sense_
    lp_relax.offset_ = bundle.lp.offset_

    h = highspy.Highs()
    _configure_highs(h, rules, interrupt_check)
    h.passModel(lp_relax)
    h.run()
    status = h.getModelStatus()
    if status == highspy.HighsModelStatus.kOptimal:
        bound = float(h.getObjectiveValue())
        if bound < rules.min_score - 1e-6:
            return False, bound, f"LP bound {bound:.2f} < min_score {rules.min_score:.2f}"
        return True, bound, "LP feasible"
    if status == highspy.HighsModelStatus.kInterrupt:
        return False, -INF, "Interrupted during LP screen"
    return False, -INF, "LP relaxation infeasible"


def _canonical_signature(contracts: Sequence[dict], q_signed: np.ndarray) -> Tuple[Tuple[str, str, float, int], ...]:
    sig = [
        (str(c["expiration"]), str(c["option_type"]), round(float(c["strike"]), 4), int(q))
        for c, q in zip(contracts, q_signed)
        if int(q) != 0
    ]
    sig.sort()
    return tuple(sig)


def _signature_id(sig: Tuple[Tuple[str, str, float, int], ...]) -> str:
    raw = json.dumps(sig, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _measure_plateau_bounds(
    pnl_flat: np.ndarray,
    pnl_corr: np.ndarray,
    layout: scenarios.ZGridLayout,
    bpr_val: float,
    plateau_eps_bpr: float,
    plateau_sd: float,
) -> Tuple[float, float]:
    """Measure outward plateau width (down, up) in sigma units across flat & corr."""
    thresh = plateau_eps_bpr * bpr_val - 1e-4

    def _walk(indices: np.ndarray) -> float:
        reached = float(plateau_sd)
        for zi in indices:
            if pnl_flat[zi] >= thresh and pnl_corr[zi] >= thresh:
                reached = abs(float(layout.z_grid[zi]))
            else:
                break
        return round(reached, 2)

    down = _walk(layout.idx_ext_neg)
    up = _walk(layout.idx_ext_pos)
    return down, up


def _payoff_group_id(pnl_flat: np.ndarray, layout: scenarios.ZGridLayout, bpr_val: float) -> str:
    denom = max(float(bpr_val), 1.0)
    fp = [round(float(pnl_flat[zi]) / denom, 2) for zi in layout.idx_fingerprint]
    return hashlib.sha256(json.dumps(fp, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]


def _score_structure(
    bundle: WindowModelBundle,
    q_p: np.ndarray,
    q_m: np.ndarray,
    bpr_res: bpr_mod.BprResult,
    milp_bpr: float,
    rules: SolverRules,
    wave: int,
    relaxation_level: int,
) -> Dict[str, Any]:
    q_signed = (q_p - q_m).astype(np.int32)
    layout = bundle.scen_entry.layout
    pnl_all = np.tensordot(q_p, bundle.pi_plus, axes=(0, 0)) + np.tensordot(q_m, bundle.pi_minus, axes=(0, 0))
    pnl_flat = pnl_all[:, scenarios.VOL_FLAT]
    pnl_corr = pnl_all[:, scenarios.VOL_CORR]

    p_atm = float(pnl_flat[layout.idx_atm])
    tail_vals = pnl_all[layout.idx_tail_penalty, :3]
    tail_penalty = float(max(0.0, -float(np.min(tail_vals))))

    tail_2p5_down = float(min(pnl_flat[layout.idx_tail_2p5_neg], pnl_corr[layout.idx_tail_2p5_neg]))
    tail_2p5_up = float(min(pnl_flat[layout.idx_tail_2p5_pos], pnl_corr[layout.idx_tail_2p5_pos]))

    p_down, p_up = _measure_plateau_bounds(
        pnl_flat, pnl_corr, layout, bpr_res.bpr, rules.plateau_eps_bpr, rules.plateau_sd
    )
    omega_ub = max(float(rules.plateau_sd), float(rules.plateau_target_sd))
    omega_val = min(omega_ub, max(float(rules.plateau_sd), min(p_down, p_up)))

    # Portfolio Greeks & legs payload
    legs_out: List[Dict[str, Any]] = []
    g_delta = g_gamma = g_theta = g_vega = g_wvega = g_volga = g_vanna = 0.0
    slippage_drag_usd = 0.0

    for i, c in enumerate(bundle.contracts):
        qi = int(q_signed[i])
        if qi == 0:
            continue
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

        legs_out.append({
            "symbol": c["symbol"],
            "streamer_symbol": c.get("streamer_symbol", ""),
            "expiration": c["expiration"],
            "strike": float(c["strike"]),
            "option_type": c["option_type"],
            "qty": qi,
            "side": "BUY" if qi > 0 else "SELL",
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "exec_price": round(ep, 4),
            "iv": float(c["iv"]),
            "delta": float(c["delta"]),
            "gamma": float(c["gamma"]),
            "theta_per_td": float(c["theta_per_td"]),
            "vega": float(c["vega"]),
            "weighted_vega": float(c["weighted_vega"]),
            "volga": float(c["volga"]),
            "vanna": float(c["vanna"]),
            "t_tr": float(c["t_tr"]),
            "t_cal": float(c["t_cal"]),
            "forward": float(c["forward"]),
            "carry": float(c.get("carry", bundle.scen_entry.rate)),
            "skew_slope": float(c.get("skew_slope", 0.0)),
        })

    legs_out.sort(key=lambda x: (x["expiration"], x["option_type"], x["strike"]))

    j_score = (
        p_atm
        - float(rules.obj_lambda_bpr) * bpr_res.bpr
        - float(rules.obj_lambda_tail) * tail_penalty
        + float(rules.obj_lambda_theta) * g_theta * float(bundle.h_days)
        + float(rules.obj_omega_tiebreak) * (omega_val - float(rules.plateau_sd))
    )

    sig = _canonical_signature(bundle.contracts, q_signed)
    sid = _signature_id(sig)
    roc_pct = 100.0 * p_atm / max(bpr_res.bpr, 1.0)
    slip_pct = 100.0 * slippage_drag_usd / max(bpr_res.bpr, 1.0)
    n_budget = int(max(1, math.floor(bundle.bpr_ub_eff / max(bpr_res.bpr, 1.0))))

    return {
        "id": sid,
        "signature": [list(t) for t in sig],
        "window": list(bundle.window_exps),
        "wave": int(wave),
        "relaxation_level": int(relaxation_level),
        "hold_days": int(bundle.h_days),
        "best_hold_days": int(bundle.h_days),
        "feasible_holds": [
            {
                "hold_days": int(bundle.h_days),
                "j": round(j_score, 4),
                "p_atm": round(p_atm, 2),
                "roc_pct": round(roc_pct, 2),
            }
        ],
        "legs": legs_out,
        "metrics": {
            "j": round(j_score, 6),
            "bpr": round(bpr_res.bpr, 2),
            "milp_bpr": round(float(milp_bpr), 2),
            "bpr_binding_kind": int(bpr_res.binding_kind),
            "net_debit": round(bpr_res.debit, 2),
            "p_atm": round(p_atm, 2),
            "roc_pct": round(roc_pct, 2),
            "tail_penalty": round(tail_penalty, 2),
            "tail_2p5_down": round(tail_2p5_down, 2),
            "tail_2p5_up": round(tail_2p5_up, 2),
            "plateau_sd": {"down": p_down, "up": p_up},
            "omega": round(omega_val, 3),
            "slippage_drag_usd": round(slippage_drag_usd, 2),
            "slippage_drag_pct": round(slip_pct, 2),
        },
        "greeks": {
            "delta": round(g_delta, 4),
            "gamma": round(g_gamma, 6),
            "theta": round(g_theta, 4),
            "vega": round(g_vega, 4),
            "weighted_vega": round(g_wvega, 4),
            "volga": round(g_volga, 4),
            "vanna": round(g_vanna, 4),
        },
        "payoff_group_id": _payoff_group_id(pnl_flat, layout, bpr_res.bpr),
        "sizing": {
            "n_for_budget": n_budget,
            "budget_usd": round(bundle.bpr_ub_eff, 2),
        },
    }


def enumerate_window(
    bundle: WindowModelBundle,
    rules: SolverRules,
    wave: int = 1,
    relaxation_level: int = 0,
    on_structure: Optional[Callable[[Dict[str, Any]], None]] = None,
    interrupt_check: Optional[InterruptCheck] = None,
) -> Dict[str, Any]:
    """Exhaustively enumerate every viable structure in (W, h) via exact lazy BPR + no-good cuts."""
    h = highspy.Highs()
    _configure_highs(h, rules, interrupt_check)
    h.passModel(bundle.lp)

    cmap = bundle.cmap
    n = cmap.n
    scen = bundle.scen_entry

    f0_arr = np.asarray([float(c["forward"]) for c in bundle.contracts], dtype=np.float64)
    k_arr = np.asarray([float(c["strike"]) for c in bundle.contracts], dtype=np.float64)
    t_tr_arr = np.asarray([float(c["t_tr"]) for c in bundle.contracts], dtype=np.float64)
    t_cal_arr = np.asarray([float(c["t_cal"]) for c in bundle.contracts], dtype=np.float64)
    carry_arr = np.asarray([float(c.get("carry", scen.rate)) for c in bundle.contracts], dtype=np.float64)
    skew_arr = np.asarray([float(c.get("skew_slope", 0.0)) for c in bundle.contracts], dtype=np.float64)
    eb_arr = np.asarray(
        [pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), +1, rules.phi_entry) for c in bundle.contracts],
        dtype=np.float64,
    )
    es_arr = np.asarray(
        [pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), -1, rules.phi_entry) for c in bundle.contracts],
        dtype=np.float64,
    )
    hs_arr = np.asarray(
        [0.5 * max(0.0, float(c["ask"]) - float(c["bid"])) for c in bundle.contracts],
        dtype=np.float64,
    )
    call_arr = np.asarray([c["option_type"] == "C" for c in bundle.contracts], dtype=bool)

    structures: List[Dict[str, Any]] = []
    verifier_rejected = 0
    lazy_bpr_cuts = 0
    exhausted = True
    interrupted = False
    solve_status = "optimal"

    while True:
        if interrupt_check is not None and interrupt_check():
            interrupted = True
            exhausted = False
            solve_status = "interrupted"
            break

        h.run()
        status = h.getModelStatus()
        info = h.getInfo()

        if status in (
            highspy.HighsModelStatus.kInfeasible,
            highspy.HighsModelStatus.kUnboundedOrInfeasible,
        ):
            solve_status = "optimal" if structures else "infeasible"
            exhausted = True
            break

        if status == highspy.HighsModelStatus.kInterrupt:
            interrupted = True
            exhausted = False
            solve_status = "interrupted"
            break

        is_optimal = status in (
            highspy.HighsModelStatus.kOptimal,
            highspy.HighsModelStatus.kObjectiveBound,
            highspy.HighsModelStatus.kObjectiveTarget,
        )
        has_primal = info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible

        if not is_optimal:
            exhausted = False
            solve_status = "node_limit"
            if not has_primal:
                break

        obj_val = float(h.getObjectiveValue())
        if is_optimal and obj_val < rules.min_score - 1e-6:
            solve_status = "optimal"
            exhausted = True
            break

        col_vals = np.asarray(h.getSolution().col_value, dtype=np.float64)
        bp0 = np.rint(col_vals[cmap.bp0]).astype(np.int32)
        bp1 = np.rint(col_vals[cmap.bp1]).astype(np.int32)
        bm0 = np.rint(col_vals[cmap.bm0]).astype(np.int32)
        bm1 = np.rint(col_vals[cmap.bm1]).astype(np.int32)
        q_p = bp0 + 2 * bp1
        q_m = bm0 + 2 * bm1
        bpr_var = float(col_vals[cmap.idx_bpr])

        # Exact lazy BPR stress cutting plane
        bpr_res = bpr_mod.evaluate_bpr(
            q_p, q_m, bundle.bpr_mats, model=rules.bpr_model, bpr_min=rules.bpr_min
        )
        if (
            rules.bpr_model == "conservative"
            and bpr_res.bpr > bpr_var + 0.50
            and bpr_res.binding_kind == 3
        ):
            add_lazy_bpr_stress_cut(
                h,
                cmap,
                bundle.bpr_mats.stress_p[bpr_res.binding_index],
                bundle.bpr_mats.stress_m[bpr_res.binding_index],
            )
            lazy_bpr_cuts += 1
            if not is_optimal:
                break
            continue

        # Primitive GCD check (post-filters gcd == 3)
        q_signed = q_p - q_m
        nz = [abs(int(q)) for q in q_signed if q != 0]
        if rules.primitive_only and nz and math.gcd(*nz) > 1:
            add_exact_nogood_cut(h, cmap, col_vals)
            if not is_optimal:
                break
            continue

        # Fine-grid verifier (0.02 sigma x 400 vol states)
        ok, _worst_viol, _worst_z = core_bridge.verify_fine_grid(
            f0=f0_arr,
            k=k_arr,
            t_tr=t_tr_arr,
            t_cal=t_cal_arr,
            iv0=bundle.iv0_h,
            carry=carry_arr,
            skew_slope=skew_arr,
            exec_buy=eb_arr,
            exec_sell=es_arr,
            half_spread=hs_arr,
            is_call=call_arr,
            qty_signed=q_signed,
            s0=scen.s0,
            sigma_h=scen.sigma_h,
            tau_h_tr=scen.tau_h_tr,
            tau_h_cal=scen.tau_h_cal,
            r=scen.rate,
            plateau_sd=rules.plateau_sd,
            plateau_eps_bpr=rules.plateau_eps_bpr,
            core_eps_bpr=rules.core_eps_bpr,
            bpr=bpr_res.bpr,
            beta_s=scenarios.BETA_S,
            eta=scenarios.ETA_STICKY,
            delta_v=scen.delta_v,
            phi_exit=rules.phi_exit,
            fee_per_side=rules.fee_per_side,
            drop_anti_core=rules.drop_anti_core,
        )
        if not ok:
            verifier_rejected += 1
            add_exact_nogood_cut(h, cmap, col_vals)
            if not is_optimal:
                break
            continue

        struct = _score_structure(
            bundle=bundle,
            q_p=q_p.astype(np.float64),
            q_m=q_m.astype(np.float64),
            bpr_res=bpr_res,
            milp_bpr=bpr_var,
            rules=rules,
            wave=wave,
            relaxation_level=relaxation_level,
        )
        if struct["metrics"]["j"] >= rules.min_score - 1e-6:
            structures.append(struct)
            if on_structure is not None:
                on_structure(struct)

        # Exact bit-vector no-good cut ONLY (never Hamming cut in MILP)
        add_exact_nogood_cut(h, cmap, col_vals)
        if not is_optimal:
            break

    return {
        "window": list(bundle.window_exps),
        "hold_days": int(bundle.h_days),
        "wave": int(wave),
        "status": solve_status,
        "exhausted": exhausted,
        "interrupted": interrupted,
        "count": len(structures),
        "lazy_bpr_cuts": lazy_bpr_cuts,
        "verifier_rejected": verifier_rejected,
        "structures": structures,
    }


def _cal_gap_days(exp_a: str, exp_b: str) -> int:
    return (date.fromisoformat(exp_b) - date.fromisoformat(exp_a)).days


def generate_wave_windows(
    snapshot: dict,
    rules: SolverRules,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str, str]]]:
    """Build Wave 1 (all 2-exp pairs) and Wave 2 (anchored or all 3-exp triples)."""
    exps = sorted(snapshot["expirations"], key=lambda e: e["expiration"])
    exp_isos = [str(e["expiration"]) for e in exps]

    wave1: List[Tuple[str, str]] = [
        (ea, eb)
        for ea, eb in combinations(exp_isos, 2)
        if _cal_gap_days(ea, eb) >= 5
    ]

    wave2: List[Tuple[str, str, str]] = []
    if rules.include_triples and len(exp_isos) >= 3:
        if rules.triples_anchor_mode == "all_expirations":
            pool = exp_isos
        else:
            anchors = set(exp_isos[:2])
            for iso in exp_isos:
                d = date.fromisoformat(iso)
                if d.weekday() == 4:  # Fridays (includes 3rd-Friday monthlies)
                    anchors.add(iso)
            pool = sorted(anchors)
        wave2 = [
            (ea, eb, ec)
            for ea, eb, ec in combinations(pool, 3)
            if _cal_gap_days(ea, eb) >= 5 and _cal_gap_days(eb, ec) >= 5
        ]

    return wave1, wave2


def _evaluate_structure_across_holds(
    struct: Dict[str, Any],
    snapshot: dict,
    rules: SolverRules,
) -> Dict[str, Any]:
    """Analytically evaluate a discovered structure across all valid h in HOLD_GRID."""
    w_exps = tuple(struct["window"])
    e1_iso = w_exps[0]
    e1_obj = next(e for e in snapshot["expirations"] if e["expiration"] == e1_iso)
    tdays_e1 = float(e1_obj["dte_trading"])
    valid_holds = [h for h in clock.HOLD_GRID if float(h) <= tdays_e1 - 1.0 + 1e-9]
    if not valid_holds:
        return struct

    bpr_val = float(struct["metrics"]["bpr"])
    g_theta = float(struct["greeks"]["theta"])
    leg_map = {
        (l["expiration"], l["option_type"], round(float(l["strike"]), 4)): int(l["qty"])
        for l in struct["legs"]
    }

    feasible_holds: List[Dict[str, Any]] = []
    best_h = int(struct["hold_days"])
    best_j = float(struct["metrics"]["j"])

    for h_val in valid_holds:
        scen = scenarios.get_or_build_scenarios(snapshot, e1_iso, h_val, rules)
        layout = scen.layout
        pnl_all = np.zeros((len(layout.z_grid), 5), dtype=np.float64)
        missing = False
        for ckey, qty in leg_map.items():
            idx = scen.contract_index.get(ckey)
            if idx is None:
                missing = True
                break
            if qty > 0:
                pnl_all += float(qty) * scen.pi_plus[idx]
            else:
                pnl_all += float(-qty) * scen.pi_minus[idx]
        if missing:
            continue

        pnl_flat = pnl_all[:, scenarios.VOL_FLAT]
        pnl_corr = pnl_all[:, scenarios.VOL_CORR]
        p_atm = float(pnl_flat[layout.idx_atm])

        # Check C6, C7, C9, C11, C12 analytically
        hard_req = rules.plateau_eps_bpr * bpr_val - 1e-4
        if np.min(pnl_flat[layout.idx_hard]) < hard_req or np.min(pnl_corr[layout.idx_hard]) < hard_req:
            continue
        core_req = rules.core_eps_bpr * bpr_val - 1e-4
        core_states = (scenarios.VOL_UP, scenarios.VOL_DOWN) if rules.drop_anti_core else (scenarios.VOL_ANTI, scenarios.VOL_UP, scenarios.VOL_DOWN)
        if any(np.min(pnl_all[layout.idx_core, u]) < core_req for u in core_states):
            continue
        if rules.velocity_on and (p_atm < rules.rho_min * bpr_val - 1e-4 or g_theta < rules.theta_min * bpr_val - 1e-4):
            continue
        tail_ok = True
        for u in (scenarios.VOL_FLAT, scenarios.VOL_CORR):
            if pnl_all[layout.idx_tail_2p2_neg, u] + rules.lambda_tail_2p2 * p_atm < -1e-4:
                tail_ok = False
            if pnl_all[layout.idx_tail_2p2_pos, u] + rules.lambda_tail_2p2 * p_atm < -1e-4:
                tail_ok = False
            if pnl_all[layout.idx_tail_2p5_neg, u] + rules.lambda_tail_2p5 * p_atm < -1e-4:
                tail_ok = False
            if pnl_all[layout.idx_tail_2p5_pos, u] + rules.lambda_tail_2p5 * p_atm < -1e-4:
                tail_ok = False
        if not tail_ok:
            continue

        slope_ok = True
        sc = 0.1 * rules.kappa_slope * p_atm
        for u in (scenarios.VOL_FLAT, scenarios.VOL_CORR):
            for wing in (layout.idx_slope_pos, layout.idx_slope_neg):
                diffs = pnl_all[wing[1:], u] - pnl_all[wing[:-1], u] + sc
                if np.min(diffs) < -1e-4:
                    slope_ok = False
                    break
            if not slope_ok:
                break
        if not slope_ok:
            continue

        tail_pen = float(max(0.0, -float(np.min(pnl_all[layout.idx_tail_penalty, :3]))))
        p_down, p_up = _measure_plateau_bounds(pnl_flat, pnl_corr, layout, bpr_val, rules.plateau_eps_bpr, rules.plateau_sd)
        omega_ub = max(float(rules.plateau_sd), float(rules.plateau_target_sd))
        omega_val = min(omega_ub, max(float(rules.plateau_sd), min(p_down, p_up)))
        j_h = (
            p_atm
            - float(rules.obj_lambda_bpr) * bpr_val
            - float(rules.obj_lambda_tail) * tail_pen
            + float(rules.obj_lambda_theta) * g_theta * float(h_val)
            + float(rules.obj_omega_tiebreak) * (omega_val - float(rules.plateau_sd))
        )
        feasible_holds.append({
            "hold_days": int(h_val),
            "j": round(j_h, 4),
            "p_atm": round(p_atm, 2),
            "roc_pct": round(100.0 * p_atm / max(bpr_val, 1.0), 2),
        })
        if j_h > best_j + 1e-6:
            best_j = j_h
            best_h = int(h_val)

    if feasible_holds:
        struct["feasible_holds"] = feasible_holds
        struct["best_hold_days"] = best_h
    return struct


def compute_result_hash(structures: Sequence[Dict[str, Any]]) -> str:
    """Deterministic SHA-256 hash over sorted (id, round(j, 6)) pairs."""
    pairs = sorted((str(s["id"]), round(float(s["metrics"]["j"]), 6)) for s in structures)
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()


def _relaxation_steps(base_rules: SolverRules) -> List[Tuple[int, str, Dict[str, Any]]]:
    steps: List[Tuple[int, str, Dict[str, Any]]] = [
        (1, "R1: relax plateau_sd 1.8 -> 1.5", {"plateau_sd": min(base_rules.plateau_sd, 1.5)}),
    ]
    if base_rules.velocity_on:
        steps.append((
            2,
            "R2: relax velocity rho_min 0.12 -> 0.08, theta_min 0.0020 -> 0.0012",
            {
                "rho_min": min(base_rules.rho_min, 0.08),
                "theta_min": min(base_rules.theta_min, 0.0012),
            },
        ))
    steps.extend([
        (
            3,
            "R3: relax lambda_tail_2p5 1.5 -> 2.0, kappa_slope 1.0 -> 1.5",
            {
                "lambda_tail_2p5": max(base_rules.lambda_tail_2p5, 2.0),
                "kappa_slope": max(base_rules.kappa_slope, 1.5),
            },
        ),
        (4, "R4: relax plateau_sd 1.5 -> 1.2", {"plateau_sd": min(base_rules.plateau_sd, 1.2)}),
        (5, "R5: drop anti-correlated vol state from core", {"drop_anti_core": True}),
    ])
    return steps


def run_discovery_sweep(
    snapshot: dict,
    rules: SolverRules,
    max_bpr: Optional[float] = None,
    on_event: Optional[EventCallback] = None,
    interrupt_check: Optional[InterruptCheck] = None,
) -> Dict[str, Any]:
    """Run deterministic 2-Wave Progressive MILP Sweep with LP Bound Screen & R1-R5 Relaxation."""
    exp_by_iso = {str(e["expiration"]): e for e in snapshot["expirations"]}
    wave1, wave2 = generate_wave_windows(snapshot, rules)

    def _emit(evt: str, payload: Dict[str, Any]) -> None:
        if on_event is not None:
            on_event(evt, payload)

    def _run_waves(active_rules: SolverRules, relax_level: int) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], int, bool]:
        by_id: Dict[str, Dict[str, Any]] = {}
        certificates: List[Dict[str, Any]] = []
        total_ver_rej = 0
        was_interrupted = False
        bpr_cache: Dict[Tuple[str, ...], bpr_mod.BprMatrices] = {}

        for wave_num, windows in ((1, wave1), (2, wave2)):
            if not windows:
                continue
            if interrupt_check is not None and interrupt_check():
                was_interrupted = True
                break

            tasks: List[Tuple[Tuple[str, ...], int]] = []
            for w in windows:
                tdays_e1 = float(exp_by_iso[w[0]]["dte_trading"])
                for h_val in clock.HOLD_GRID:
                    if float(h_val) <= tdays_e1 - 1.0 + 1e-9:
                        tasks.append((w, int(h_val)))

            # Phase A: Exact LP bound screen
            screened: List[Tuple[float, Tuple[str, ...], int, WindowModelBundle]] = []
            for w, h_val in tasks:
                if interrupt_check is not None and interrupt_check():
                    was_interrupted = True
                    break
                bundle = build_window_model(
                    snapshot=snapshot,
                    window_exps=w,
                    h_days=h_val,
                    rules=active_rules,
                    max_bpr=max_bpr,
                    bpr_cache=bpr_cache,
                )
                feas, bound, cert = screen_window_lp(bundle, active_rules, interrupt_check)
                if not feas:
                    certificates.append({
                        "window": list(w),
                        "hold_days": h_val,
                        "wave": wave_num,
                        "status": "infeasible_lp",
                        "certificate": cert,
                    })
                    _emit("window_done", {
                        "window": list(w),
                        "hold_days": h_val,
                        "wave": wave_num,
                        "status": "infeasible_lp",
                        "certificate": cert,
                        "count": 0,
                    })
                else:
                    screened.append((bound, w, h_val, bundle))

            if was_interrupted:
                break

            # Sort descending by LP bound, deterministic tie-break by (window, h)
            screened.sort(key=lambda item: (-round(item[0], 6), item[1], item[2]))

            # Phase B: Exact MILP enumeration
            for _bound, w, h_val, bundle in screened:
                if interrupt_check is not None and interrupt_check():
                    was_interrupted = True
                    break

                def _on_struct(s: Dict[str, Any]) -> None:
                    sid = s["id"]
                    prev = by_id.get(sid)
                    if prev is None or float(s["metrics"]["j"]) > float(prev["metrics"]["j"]):
                        by_id[sid] = s
                        _emit("structure", s)

                res = enumerate_window(
                    bundle=bundle,
                    rules=active_rules,
                    wave=wave_num,
                    relaxation_level=relax_level,
                    on_structure=_on_struct,
                    interrupt_check=interrupt_check,
                )
                total_ver_rej += int(res["verifier_rejected"])
                if res["count"] == 0:
                    certificates.append({
                        "window": list(w),
                        "hold_days": h_val,
                        "wave": wave_num,
                        "status": res["status"],
                        "certificate": f"MILP {res['status']}",
                    })
                _emit("window_done", {
                    "window": list(w),
                    "hold_days": h_val,
                    "wave": wave_num,
                    "status": res["status"],
                    "exhausted": res["exhausted"],
                    "count": res["count"],
                    "lazy_bpr_cuts": res["lazy_bpr_cuts"],
                    "verifier_rejected": res["verifier_rejected"],
                })
                if res["interrupted"]:
                    was_interrupted = True
                    break

            if was_interrupted:
                break

        return by_id, certificates, total_ver_rej, was_interrupted

    # Strict pass (level 0)
    by_id, certificates, total_ver_rej, was_interrupted = _run_waves(rules, 0)
    active_rules = rules
    final_relax_level = 0

    # Progressive relaxation ladder R1-R5 ONLY if strict pass yielded 0 structures
    if not by_id and rules.allow_relaxation and not was_interrupted:
        cur_data = rules.model_dump()
        for level, desc, updates in _relaxation_steps(rules):
            cur_data.update(updates)
            active_rules = SolverRules(**cur_data)
            _emit("relaxation", {
                "level": level,
                "description": desc,
                "changes": updates,
            })
            by_id, certificates, rej_i, was_interrupted = _run_waves(active_rules, level)
            total_ver_rej += rej_i
            final_relax_level = level
            if by_id or was_interrupted:
                break

    # Multi-hold analytical evaluation & deterministic ordering
    final_structures: List[Dict[str, Any]] = []
    for s in by_id.values():
        final_structures.append(_evaluate_structure_across_holds(s, snapshot, active_rules))

    final_structures.sort(key=lambda s: (-float(s["metrics"]["j"]), str(s["id"])))
    result_hash = compute_result_hash(final_structures)

    if was_interrupted:
        reason = "interrupted"
    elif not final_structures:
        reason = "no_viable_structures"
    else:
        reason = "completed"

    done_payload: Dict[str, Any] = {
        "reason": reason,
        "count": len(final_structures),
        "result_hash": result_hash,
        "relaxation_level": final_relax_level,
        "verifier_rejected": total_ver_rej,
        "certificates": certificates if not final_structures else [],
    }
    _emit("done", done_payload)

    return {
        "structures": final_structures,
        "done": done_payload,
        "result_hash": result_hash,
        "relaxation_level": final_relax_level,
        "verifier_rejected": total_ver_rej,
    }
