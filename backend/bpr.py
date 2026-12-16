"""Single Source of Truth for Broker Buying Power Reduction (BPR) across MILP & Scorer."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from backend import core_bridge
from backend.pricing import CONTRACT_MULT, exec_price

STRESS_SHOCKS = (-0.05, 0.0, 0.08)


@dataclass(frozen=True)
class BprMatrices:
    c_debit_p: np.ndarray
    c_debit_m: np.ndarray
    I_mat: np.ndarray
    stress_p: np.ndarray
    stress_m: np.ndarray
    coarse_stress_indices: np.ndarray
    g_intr: np.ndarray
    g_stress: np.ndarray
    shocks: Tuple[float, ...]
    n_contracts: int
    n_intr: int
    n_stress: int


@dataclass(frozen=True)
class BprResult:
    bpr: float
    binding_kind: int  # 0=bpr_min, 1=debit, 2=intrinsic, 3=stress
    binding_index: int
    debit: float


def build_bpr_grids(
    spot: float,
    strikes: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build intrinsic (G_intr) and front-expiry stress (G_stress) spot grids."""
    s0 = float(spot)
    k_list = [float(k) for k in strikes]
    intr_anchors = [0.01, 0.4 * s0, 0.7 * s0, s0, 1.3 * s0, 1.7 * s0, 2.5 * s0]
    g_intr = np.unique(np.sort(np.asarray(k_list + intr_anchors, dtype=np.float64)))

    stress_lin = np.linspace(0.55 * s0, 1.45 * s0, 65).tolist()
    g_stress = np.unique(np.sort(np.asarray(k_list + stress_lin, dtype=np.float64)))
    return g_intr, g_stress


def bpr_row_coefficients(
    contracts: Sequence[dict],
    e1_iso: str,
    spot: float,
    rate: float,
    phi_entry: float,
    phi_exit: float,
    fee_per_side: float,
) -> BprMatrices:
    """Compute exact B1/B2/B3 row coefficients and 57 coarse stress indices."""
    nc = len(contracts)
    if nc == 0:
        raise ValueError("Cannot build BPR matrices for empty contract list")

    s0 = float(spot)
    strikes = np.asarray([float(c["strike"]) for c in contracts], dtype=np.float64)
    is_call = np.asarray([c["option_type"] == "C" for c in contracts], dtype=bool)
    f0 = np.asarray([float(c["forward"]) for c in contracts], dtype=np.float64)
    t_tr = np.asarray([float(c["t_tr"]) for c in contracts], dtype=np.float64)
    t_cal = np.asarray([float(c["t_cal"]) for c in contracts], dtype=np.float64)
    iv0 = np.asarray([float(c["iv"]) for c in contracts], dtype=np.float64)
    carry = np.asarray([float(c.get("carry", rate)) for c in contracts], dtype=np.float64)
    bids = np.asarray([float(c["bid"]) for c in contracts], dtype=np.float64)
    asks = np.asarray([float(c["ask"]) for c in contracts], dtype=np.float64)
    mids = np.asarray([float(c["mid"]) for c in contracts], dtype=np.float64)
    hs = 0.5 * np.maximum(0.0, asks - bids)

    exec_buy = np.asarray(
        [exec_price(b, a, m, +1, phi_entry) for b, a, m in zip(bids, asks, mids)],
        dtype=np.float64,
    )
    exec_sell = np.asarray(
        [exec_price(b, a, m, -1, phi_entry) for b, a, m in zip(bids, asks, mids)],
        dtype=np.float64,
    )

    c_debit_p = CONTRACT_MULT * exec_buy + fee_per_side
    c_debit_m = -(CONTRACT_MULT * exec_sell - fee_per_side)

    g_intr, g_stress = build_bpr_grids(s0, strikes.tolist())
    n_intr = len(g_intr)
    I_mat = np.where(
        is_call[None, :],
        np.maximum(g_intr[:, None] - strikes[None, :], 0.0),
        np.maximum(strikes[None, :] - g_intr[:, None], 0.0),
    )

    # Front-expiry E1 timestamps
    e1_contracts = [c for c in contracts if c["expiration"] == e1_iso]
    if e1_contracts:
        tau_e1_tr = float(e1_contracts[0]["t_tr"])
        tau_e1_cal = float(e1_contracts[0]["t_cal"])
    else:
        tau_e1_tr = float(np.min(t_tr))
        tau_e1_cal = float(np.min(t_cal))

    t_rem_tr = np.maximum(0.0, t_tr - tau_e1_tr)
    t_rem_cal = np.maximum(0.0, t_cal - tau_e1_cal)
    carry_disc = np.exp(carry * tau_e1_cal)

    n_spots = len(g_stress)
    n_shocks = len(STRESS_SHOCKS)
    n_stress = n_spots * n_shocks

    # Vectorized batch evaluation across all (g_stress x STRESS_SHOCKS x contracts)
    spot_grid = np.repeat(g_stress, n_shocks)  # (n_stress,)
    shock_grid = np.tile(np.asarray(STRESS_SHOCKS, dtype=np.float64), n_spots)  # (n_stress,)

    fwd_mat = (f0[None, :] * spot_grid[:, None]) / (s0 * carry_disc[None, :])
    iv_mat = np.clip(iv0[None, :] + shock_grid[:, None], 0.04, 2.50)

    k_mat = np.broadcast_to(strikes[None, :], (n_stress, nc))
    tt_mat = np.broadcast_to(t_rem_tr[None, :], (n_stress, nc))
    tc_mat = np.broadcast_to(t_rem_cal[None, :], (n_stress, nc))
    s_mat = np.broadcast_to(spot_grid[:, None], (n_stress, nc))
    call_mat = np.broadcast_to(is_call[None, :], (n_stress, nc))

    val_flat = core_bridge.black76_batch(
        fwd_mat.reshape(-1),
        k_mat.reshape(-1),
        tt_mat.reshape(-1),
        tc_mat.reshape(-1),
        rate,
        iv_mat.reshape(-1),
        s_mat.reshape(-1),
        call_mat.reshape(-1),
    )[0]
    val_mat = CONTRACT_MULT * val_flat.reshape(n_stress, nc)

    buy_cost = (CONTRACT_MULT * exec_buy + CONTRACT_MULT * phi_exit * hs + 2.0 * fee_per_side)[None, :]
    sell_net = (CONTRACT_MULT * exec_sell - CONTRACT_MULT * phi_exit * hs - 2.0 * fee_per_side)[None, :]

    stress_p = val_mat - buy_cost
    stress_m = sell_net - val_mat

    # 19 evenly spaced spots in [0.60 * S0, 1.40 * S0] -> 57 coarse rows for MILP seeding
    coarse_targets = np.linspace(0.60 * s0, 1.40 * s0, 19)
    coarse_spot_idx = np.unique(
        [int(np.argmin(np.abs(g_stress - target))) for target in coarse_targets]
    )
    coarse_rows: List[int] = []
    for si in coarse_spot_idx:
        for sh_i in range(n_shocks):
            coarse_rows.append(int(si) * n_shocks + sh_i)

    return BprMatrices(
        c_debit_p=c_debit_p,
        c_debit_m=c_debit_m,
        I_mat=I_mat,
        stress_p=stress_p,
        stress_m=stress_m,
        coarse_stress_indices=np.asarray(coarse_rows, dtype=np.int64),
        g_intr=g_intr,
        g_stress=g_stress,
        shocks=STRESS_SHOCKS,
        n_contracts=nc,
        n_intr=n_intr,
        n_stress=n_stress,
    )


def evaluate_bpr(
    q_plus: Sequence[float] | np.ndarray,
    q_minus: Sequence[float] | np.ndarray,
    bpr_matrices: BprMatrices,
    model: str = "conservative",
    bpr_min: float = 250.0,
) -> BprResult:
    """Evaluate exact BPR (single source of truth for MILP & Scorer)."""
    qp = np.asarray(q_plus, dtype=np.float64)
    qm = np.asarray(q_minus, dtype=np.float64)
    debit = float(np.dot(qp, bpr_matrices.c_debit_p) + np.dot(qm, bpr_matrices.c_debit_m))
    include_stress = model.lower().strip() == "conservative"

    best, kind, idx = core_bridge.eval_bpr_stress_max(
        qp,
        qm,
        debit,
        bpr_matrices.I_mat.reshape(-1),
        bpr_matrices.stress_p.reshape(-1),
        bpr_matrices.stress_m.reshape(-1),
        bpr_matrices.n_contracts,
        bpr_matrices.n_intr,
        bpr_matrices.n_stress,
        bpr_min,
        include_stress,
    )
    return BprResult(
        bpr=float(best),
        binding_kind=int(kind),
        binding_index=int(idx),
        debit=debit,
    )
