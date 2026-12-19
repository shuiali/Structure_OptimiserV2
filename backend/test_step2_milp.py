"""Step 2 Verification Suite: Pure-MILP Discovery Engine (10 mandatory tests)."""
from __future__ import annotations

import ast
import copy
import math
import os
import subprocess
import sys
from itertools import combinations, product
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
import pytest

from backend import bpr as bpr_mod
from backend import core_bridge, feed, milp, pricing, scenarios
from backend.rules import SolverRules


def _sample_full_surface_strikes(contracts: List[dict], n_strikes: int) -> List[dict]:
    """Select n_strikes evenly spaced across the full liquid strike range (wings + ATM)."""
    ks = sorted({float(c["strike"]) for c in contracts})
    if len(ks) <= n_strikes:
        return list(contracts)
    idx = np.unique(np.linspace(0, len(ks) - 1, n_strikes, dtype=int))
    k_set = {ks[int(i)] for i in idx}
    out = [c for c in contracts if float(c["strike"]) in k_set]
    pricing.compute_local_skew_slopes(out)
    return out


def _make_tiny_snapshot(n_strikes: int = 5) -> dict:
    """Build a compact deterministic 2-expiration x n_strikes x C/P snapshot."""
    full = feed.generate_synthetic_chain("SPX", regime="synthetic_backwardation", seed=42)
    exps = [e for e in full["expirations"] if float(e["dte_trading"]) >= 12.0]
    e1 = next(e for e in exps if float(e["dte_trading"]) >= 15.0)
    e2 = exps[-1]

    tiny_exps = []
    for e in (e1, e2):
        e_copy = copy.deepcopy(e)
        e_copy["contracts"] = _sample_full_surface_strikes(e["contracts"], n_strikes)
        tiny_exps.append(e_copy)

    snap = copy.deepcopy(full)
    snap["expirations"] = tiny_exps
    snap["snapshot_id"] = f"tiny_{n_strikes}_{full['snapshot_id'][:8]}"
    return snap


def _make_compact_spx_snapshot(n_exp: int = 2, n_strikes: int = 5) -> dict:
    """Compact deterministic multi-expiry SPX snapshot spanning full strike surface."""
    full = feed.generate_synthetic_chain("SPX", regime="synthetic_backwardation", seed=42)
    exps = [e for e in full["expirations"] if float(e["dte_trading"]) >= 15.0]
    if n_exp == 2:
        picked = [exps[0], exps[-1]]
    else:
        idxs = np.unique(np.linspace(0, len(exps) - 1, min(n_exp, len(exps)), dtype=int))
        picked = [exps[int(i)] for i in idxs]

    out_exps = []
    for e in picked:
        e_copy = copy.deepcopy(e)
        e_copy["contracts"] = _sample_full_surface_strikes(e["contracts"], n_strikes)
        out_exps.append(e_copy)

    snap = copy.deepcopy(full)
    snap["expirations"] = out_exps
    snap["snapshot_id"] = f"compact_{n_exp}_{n_strikes}_{full['snapshot_id'][:8]}"
    return snap


def _bruteforce_feasible_signatures(
    bundle: milp.WindowModelBundle,
    rules: SolverRules,
) -> Set[Tuple[Tuple[str, str, float, int], ...]]:
    """Exact brute-force enumeration over all feasible 2..max_legs structures."""
    contracts = bundle.contracts
    n = len(contracts)
    e1_iso, e2_iso = bundle.window_exps
    exp_idx = np.asarray([0 if c["expiration"] == e1_iso else 1 for c in contracts], dtype=np.int32)
    is_call = np.asarray([c["option_type"] == "C" for c in contracts], dtype=bool)
    theta_vec = np.asarray([100.0 * float(c["theta_per_td"]) for c in contracts], dtype=np.float64)

    pi_p = bundle.pi_plus
    pi_m = bundle.pi_minus
    layout = bundle.scen_entry.layout
    scen = bundle.scen_entry
    bpr_mats = bundle.bpr_mats

    f0_arr = np.asarray([float(c["forward"]) for c in contracts], dtype=np.float64)
    k_arr = np.asarray([float(c["strike"]) for c in contracts], dtype=np.float64)
    t_tr_arr = np.asarray([float(c["t_tr"]) for c in contracts], dtype=np.float64)
    t_cal_arr = np.asarray([float(c["t_cal"]) for c in contracts], dtype=np.float64)
    carry_arr = np.asarray([float(c.get("carry", scen.rate)) for c in contracts], dtype=np.float64)
    skew_arr = np.asarray([float(c.get("skew_slope", 0.0)) for c in contracts], dtype=np.float64)
    eb_arr = np.asarray(
        [pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), +1, rules.phi_entry) for c in contracts],
        dtype=np.float64,
    )
    es_arr = np.asarray(
        [pricing.exec_price(float(c["bid"]), float(c["ask"]), float(c["mid"]), -1, rules.phi_entry) for c in contracts],
        dtype=np.float64,
    )
    hs_arr = np.asarray(
        [0.5 * max(0.0, float(c["ask"]) - float(c["bid"])) for c in contracts],
        dtype=np.float64,
    )

    qtys = [q for q in range(-rules.qty_ub, rules.qty_ub + 1) if q != 0]
    core_states = (
        (scenarios.VOL_UP, scenarios.VOL_DOWN)
        if rules.drop_anti_core
        else (scenarios.VOL_ANTI, scenarios.VOL_UP, scenarios.VOL_DOWN)
    )
    omega_ub = max(float(rules.plateau_sd), float(rules.plateau_target_sd))
    m_ext = min(len(layout.idx_ext_pos), max(0, int(round((omega_ub - float(rules.plateau_sd)) / 0.1))))

    sigs: Set[Tuple[Tuple[str, str, float, int], ...]] = set()

    for n_legs in range(rules.min_legs, rules.max_legs + 1):
        for idxs in combinations(range(n), n_legs):
            e_mask = 0
            for i in idxs:
                e_mask |= 1 << int(exp_idx[i])
            if e_mask != 3:
                continue

            per_pos_qtys = []
            for i in idxs:
                if exp_idx[i] == 1:
                    same_back_type = sum(
                        1 for j in idxs if exp_idx[j] == 1 and is_call[j] == is_call[i]
                    )
                    if same_back_type == 1:
                        per_pos_qtys.append([q for q in qtys if q > 0])
                        continue
                per_pos_qtys.append(qtys)

            for q_tup in product(*per_pos_qtys):
                if rules.primitive_only and math.gcd(*[abs(q) for q in q_tup]) > 1:
                    continue

                c_all = p_all = c_back = p_back = 0
                front_short = False
                front_th = 0.0
                tot_th = 0.0
                for i, q in zip(idxs, q_tup):
                    tot_th += q * theta_vec[i]
                    if exp_idx[i] == 0:
                        front_th += q * theta_vec[i]
                        if q < 0:
                            front_short = True
                    if is_call[i]:
                        c_all += q
                        if exp_idx[i] == 1:
                            c_back += q
                    else:
                        p_all += q
                        if exp_idx[i] == 1:
                            p_back += q
                if c_all < 0 or p_all < 0 or c_back < 0 or p_back < 0:
                    continue

                if rules.short_front_theta and (not front_short or front_th < -1e-6):
                    continue

                pnl = np.zeros((len(layout.z_grid), 5), dtype=np.float64)
                for i, q in zip(idxs, q_tup):
                    if q > 0:
                        pnl += float(q) * pi_p[i]
                    else:
                        pnl += float(-q) * pi_m[i]

                pnl_flat = pnl[:, scenarios.VOL_FLAT]
                pnl_corr = pnl[:, scenarios.VOL_CORR]
                p_atm = float(pnl_flat[layout.idx_atm])

                tail_ok = True
                for u in (scenarios.VOL_FLAT, scenarios.VOL_CORR):
                    if (
                        pnl[layout.idx_tail_2p2_neg, u] + rules.lambda_tail_2p2 * p_atm < -1e-5
                        or pnl[layout.idx_tail_2p2_pos, u] + rules.lambda_tail_2p2 * p_atm < -1e-5
                        or pnl[layout.idx_tail_2p5_neg, u] + rules.lambda_tail_2p5 * p_atm < -1e-5
                        or pnl[layout.idx_tail_2p5_pos, u] + rules.lambda_tail_2p5 * p_atm < -1e-5
                    ):
                        tail_ok = False
                        break
                if not tail_ok:
                    continue

                slope_ok = True
                sc = 0.1 * rules.kappa_slope * p_atm
                for u in (scenarios.VOL_FLAT, scenarios.VOL_CORR):
                    for wing in (layout.idx_slope_pos, layout.idx_slope_neg):
                        if np.min(pnl[wing[1:], u] - pnl[wing[:-1], u] + sc) < -1e-5:
                            slope_ok = False
                            break
                    if not slope_ok:
                        break
                if not slope_ok:
                    continue

                qp_vec = np.zeros(n, dtype=np.float64)
                qm_vec = np.zeros(n, dtype=np.float64)
                q_signed = np.zeros(n, dtype=np.int32)
                for i, q in zip(idxs, q_tup):
                    q_signed[i] = q
                    if q > 0:
                        qp_vec[i] = float(q)
                    else:
                        qm_vec[i] = float(-q)

                bpr_res = bpr_mod.evaluate_bpr(
                    qp_vec, qm_vec, bpr_mats, model=rules.bpr_model, bpr_min=rules.bpr_min
                )
                bpr_val = bpr_res.bpr
                if bpr_val > bundle.bpr_ub_eff + 1e-4:
                    continue

                hard_req = rules.plateau_eps_bpr * bpr_val - 1e-5
                if np.min(pnl_flat[layout.idx_hard]) < hard_req or np.min(pnl_corr[layout.idx_hard]) < hard_req:
                    continue
                core_req = rules.core_eps_bpr * bpr_val - 1e-5
                if any(np.min(pnl[layout.idx_core, u]) < core_req for u in core_states):
                    continue

                if rules.velocity_on:
                    if p_atm < rules.rho_min * bpr_val - 1e-5 or tot_th < rules.theta_min * bpr_val - 1e-5:
                        continue

                tail_pen = float(max(0.0, -float(np.min(pnl[layout.idx_tail_penalty, :3]))))
                k_neg = 0
                for j in range(m_ext):
                    if pnl_flat[layout.idx_ext_neg[j]] >= hard_req:
                        k_neg += 1
                    else:
                        break
                k_pos = 0
                for j in range(m_ext):
                    if pnl_flat[layout.idx_ext_pos[j]] >= hard_req:
                        k_pos += 1
                    else:
                        break
                omega_val = min(omega_ub, float(rules.plateau_sd) + 0.1 * min(k_neg, k_pos))
                j_val = (
                    p_atm
                    - rules.obj_lambda_bpr * bpr_val
                    - rules.obj_lambda_tail * tail_pen
                    + rules.obj_lambda_theta * tot_th * bundle.h_days
                    + rules.obj_omega_tiebreak * (omega_val - rules.plateau_sd)
                )
                if j_val < rules.min_score - 1e-6:
                    continue

                ok, _, _ = core_bridge.verify_fine_grid(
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
                    is_call=is_call,
                    qty_signed=q_signed,
                    s0=scen.s0,
                    sigma_h=scen.sigma_h,
                    tau_h_tr=scen.tau_h_tr,
                    tau_h_cal=scen.tau_h_cal,
                    r=scen.rate,
                    plateau_sd=rules.plateau_sd,
                    plateau_eps_bpr=rules.plateau_eps_bpr,
                    core_eps_bpr=rules.core_eps_bpr,
                    bpr=bpr_val,
                    beta_s=scenarios.BETA_S,
                    eta=scenarios.ETA_STICKY,
                    delta_v=scen.delta_v,
                    phi_exit=rules.phi_exit,
                    fee_per_side=rules.fee_per_side,
                    drop_anti_core=rules.drop_anti_core,
                )
                if not ok:
                    continue

                sigs.add(milp._canonical_signature(contracts, q_signed))

    return sigs


# ---------------------------------------------------------------------------
# 1. Exhaustive MILP vs Brute-Force Equality across toggle combos
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("velocity_on,short_front_theta", [(False, False), (True, False), (False, True)])
def test_exhaustive_vs_bruteforce(velocity_on: bool, short_front_theta: bool) -> None:
    snap = _make_tiny_snapshot(n_strikes=5)
    w_exps = tuple(e["expiration"] for e in snap["expirations"])
    h_days = 14

    rules = SolverRules(
        qty_ub=2,
        min_legs=2,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        bpr_min=250.0,
        bpr_ub=45000.0,
        velocity_on=velocity_on,
        rho_min=0.05,
        theta_min=0.0005,
        short_front_theta=short_front_theta,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=7000.0,
        allow_relaxation=False,
    )
    bundle = milp.build_window_model(snap, w_exps, h_days, rules)
    res = milp.enumerate_window(bundle, rules, wave=1, relaxation_level=0)
    assert res["exhausted"] is True

    milp_sigs = {tuple(tuple(x) for x in s["signature"]) for s in res["structures"]}
    bf_sigs = _bruteforce_feasible_signatures(bundle, rules)
    assert len(milp_sigs) >= 1, "Expected non-empty feasible set for meaningful brute-force comparison"
    assert milp_sigs == bf_sigs


# ---------------------------------------------------------------------------
# 2. Exact Lazy BPR Parity (MILP <= $1.00, 200 random <= $0.01)
# ---------------------------------------------------------------------------
def test_bpr_lazy_exact_parity() -> None:
    snap = _make_compact_spx_snapshot(n_exp=2, n_strikes=5)
    rules = SolverRules(
        qty_ub=2,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=7000.0,
        include_triples=False,
        allow_relaxation=False,
    )
    out = milp.run_discovery_sweep(snap, rules)
    assert len(out["structures"]) >= 1

    for s in out["structures"]:
        assert abs(float(s["metrics"]["milp_bpr"]) - float(s["metrics"]["bpr"])) <= 1.00

    # 200 random structures evaluated directly vs NumPy reference
    w_exps = (snap["expirations"][0]["expiration"], snap["expirations"][1]["expiration"])
    w_contracts = snap["expirations"][0]["contracts"] + snap["expirations"][1]["contracts"]
    bpr_mats = bpr_mod.bpr_row_coefficients(
        w_contracts, w_exps[0], snap["spot"], snap["rate"],
        rules.phi_entry, rules.phi_exit, rules.fee_per_side,
    )
    rng = np.random.default_rng(123)
    nc = len(w_contracts)
    for _ in range(200):
        qp = np.zeros(nc, dtype=np.float64)
        qm = np.zeros(nc, dtype=np.float64)
        chosen = rng.choice(nc, size=min(4, nc), replace=False)
        for idx in chosen:
            if rng.random() < 0.5:
                qp[idx] = float(rng.integers(1, 4))
            else:
                qm[idx] = float(rng.integers(1, 4))
        res_bridge = bpr_mod.evaluate_bpr(qp, qm, bpr_mats, model="conservative", bpr_min=rules.bpr_min)
        debit = float(np.dot(qp, bpr_mats.c_debit_p) + np.dot(qm, bpr_mats.c_debit_m))
        intr_max = float(np.max(debit - 100.0 * (bpr_mats.I_mat @ (qp - qm))))
        stress_max = float(np.max(-(bpr_mats.stress_p @ qp + bpr_mats.stress_m @ qm)))
        exact_ref = max(rules.bpr_min, debit, intr_max, stress_max)
        assert abs(res_bridge.bpr - exact_ref) <= 0.01


# ---------------------------------------------------------------------------
# 3. Determinism across PYTHONHASHSEED=1 vs 2
# ---------------------------------------------------------------------------
def test_determinism() -> None:
    script = (
        "from backend import milp; "
        "from backend.rules import SolverRules; "
        "from backend.test_step2_milp import _make_compact_spx_snapshot; "
        "snap = _make_compact_spx_snapshot(n_exp=2, n_strikes=5); "
        "rules = SolverRules(qty_ub=2, max_legs=4, plateau_sd=0.6, plateau_target_sd=0.8, "
        "plateau_eps_bpr=-0.06, core_eps_bpr=-0.06, lambda_tail_2p2=2.5, lambda_tail_2p5=3.5, "
        "kappa_slope=3.0, min_score=7000.0, include_triples=False, allow_relaxation=False); "
        "out = milp.run_discovery_sweep(snap, rules); "
        "assert len(out['structures']) >= 1; "
        "print(out['result_hash'])"
    )
    hashes = []
    for hseed in ("1", "2"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hseed
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        hashes.append(proc.stdout.strip().splitlines()[-1])
    assert len(hashes[0]) == 64
    assert hashes[0] == hashes[1]


# ---------------------------------------------------------------------------
# 4. Fine-Grid Plateau Verification
# ---------------------------------------------------------------------------
def test_plateau_verified() -> None:
    snap = _make_compact_spx_snapshot(n_exp=2, n_strikes=5)
    rules = SolverRules(
        qty_ub=2,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=7000.0,
        include_triples=False,
        allow_relaxation=False,
    )
    out = milp.run_discovery_sweep(snap, rules)
    assert len(out["structures"]) >= 1

    for s in out["structures"]:
        e1_iso = s["window"][0]
        h_days = int(s["hold_days"])
        scen = scenarios.get_or_build_scenarios(snap, e1_iso, h_days, rules)
        w_contracts, _, _, iv0_h = scenarios.slice_window_scenarios(scen, s["window"])
        qty_map = {(l["expiration"], l["option_type"], round(l["strike"], 4)): int(l["qty"]) for l in s["legs"]}
        q_signed = np.asarray([qty_map.get(scenarios.contract_key(c), 0) for c in w_contracts], dtype=np.int32)

        ok, worst_viol, _ = core_bridge.verify_fine_grid(
            f0=[c["forward"] for c in w_contracts],
            k=[c["strike"] for c in w_contracts],
            t_tr=[c["t_tr"] for c in w_contracts],
            t_cal=[c["t_cal"] for c in w_contracts],
            iv0=iv0_h,
            carry=[c.get("carry", scen.rate) for c in w_contracts],
            skew_slope=[c.get("skew_slope", 0.0) for c in w_contracts],
            exec_buy=[pricing.exec_price(c["bid"], c["ask"], c["mid"], +1, rules.phi_entry) for c in w_contracts],
            exec_sell=[pricing.exec_price(c["bid"], c["ask"], c["mid"], -1, rules.phi_entry) for c in w_contracts],
            half_spread=[0.5 * max(0.0, c["ask"] - c["bid"]) for c in w_contracts],
            is_call=[c["option_type"] == "C" for c in w_contracts],
            qty_signed=q_signed,
            s0=scen.s0,
            sigma_h=scen.sigma_h,
            tau_h_tr=scen.tau_h_tr,
            tau_h_cal=scen.tau_h_cal,
            r=scen.rate,
            plateau_sd=rules.plateau_sd,
            plateau_eps_bpr=rules.plateau_eps_bpr,
            core_eps_bpr=rules.core_eps_bpr,
            bpr=float(s["metrics"]["bpr"]),
            beta_s=scenarios.BETA_S,
            eta=scenarios.ETA_STICKY,
            delta_v=scen.delta_v,
            phi_exit=rules.phi_exit,
            fee_per_side=rules.fee_per_side,
            drop_anti_core=rules.drop_anti_core,
        )
        assert ok is True, f"Fine-grid violated by {worst_viol}"


# ---------------------------------------------------------------------------
# 5. Tail Caps (±2.2σ / ±2.5σ) & Outward Slope on BOTH Wings
# ---------------------------------------------------------------------------
def test_tail_and_outward_slope() -> None:
    snap = _make_compact_spx_snapshot(n_exp=2, n_strikes=5)
    rules = SolverRules(
        qty_ub=2,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=7000.0,
        include_triples=False,
        allow_relaxation=False,
    )
    out = milp.run_discovery_sweep(snap, rules)
    assert len(out["structures"]) >= 1

    for s in out["structures"]:
        scen = scenarios.get_or_build_scenarios(snap, s["window"][0], int(s["hold_days"]), rules)
        layout = scen.layout
        pnl = np.zeros((len(layout.z_grid), 5), dtype=np.float64)
        for l in s["legs"]:
            idx = scen.contract_index[(l["expiration"], l["option_type"], round(float(l["strike"]), 4))]
            q = int(l["qty"])
            pnl += float(q) * scen.pi_plus[idx] if q > 0 else float(-q) * scen.pi_minus[idx]

        p_atm = float(pnl[layout.idx_atm, scenarios.VOL_FLAT])
        for u in (scenarios.VOL_FLAT, scenarios.VOL_CORR):
            assert pnl[layout.idx_tail_2p2_neg, u] + rules.lambda_tail_2p2 * p_atm >= -1e-3
            assert pnl[layout.idx_tail_2p2_pos, u] + rules.lambda_tail_2p2 * p_atm >= -1e-3
            assert pnl[layout.idx_tail_2p5_neg, u] + rules.lambda_tail_2p5 * p_atm >= -1e-3
            assert pnl[layout.idx_tail_2p5_pos, u] + rules.lambda_tail_2p5 * p_atm >= -1e-3

            sc = 0.1 * rules.kappa_slope * p_atm
            for wing in (layout.idx_slope_pos, layout.idx_slope_neg):
                for k in range(len(wing) - 1):
                    assert pnl[wing[k + 1], u] - pnl[wing[k], u] + sc >= -1e-3


# ---------------------------------------------------------------------------
# 6. Defined Risk (C4) at Every Expiry Milestone & Primitive Ratio (gcd == 1)
# ---------------------------------------------------------------------------
def test_defined_risk_and_primitive() -> None:
    snap = _make_compact_spx_snapshot(n_exp=2, n_strikes=5)
    rules = SolverRules(
        qty_ub=3,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=9000.0,
        include_triples=False,
        allow_relaxation=False,
    )
    out = milp.run_discovery_sweep(snap, rules)
    assert len(out["structures"]) >= 1

    for s in out["structures"]:
        legs = s["legs"]
        qtys = [abs(int(l["qty"])) for l in legs]
        assert math.gcd(*qtys) == 1
        for e_iso in s["window"]:
            for opt_type in ("C", "P"):
                net_q = sum(
                    int(l["qty"])
                    for l in legs
                    if l["expiration"] >= e_iso and l["option_type"] == opt_type
                )
                assert net_q >= 0


# ---------------------------------------------------------------------------
# 7. No Silent Empty & Relaxation Ladder (R1-R5)
# ---------------------------------------------------------------------------
def test_no_silent_empty_and_relaxation() -> None:
    snap = _make_compact_spx_snapshot(n_exp=2, n_strikes=5)
    impossible_rules = SolverRules(
        qty_ub=2,
        max_legs=4,
        plateau_sd=2.4,
        plateau_target_sd=2.5,
        plateau_eps_bpr=0.95,
        include_triples=False,
        allow_relaxation=False,
    )
    events_strict: List[Tuple[str, dict]] = []
    out_strict = milp.run_discovery_sweep(
        snap, impossible_rules, on_event=lambda e, p: events_strict.append((e, p))
    )
    assert out_strict["done"]["reason"] == "no_viable_structures"
    assert len(out_strict["done"]["certificates"]) > 0

    relax_rules = impossible_rules.model_copy(update={"allow_relaxation": True})
    events_relax: List[Tuple[str, dict]] = []
    milp.run_discovery_sweep(
        snap, relax_rules, on_event=lambda e, p: events_relax.append((e, p))
    )
    relax_events = [p for e, p in events_relax if e == "relaxation"]
    assert len(relax_events) >= 1
    assert relax_events[0]["level"] == 1


# ---------------------------------------------------------------------------
# 8. Zero VRP Contamination in MILP
# ---------------------------------------------------------------------------
def test_no_vrp_in_milp() -> None:
    snap1 = _make_compact_spx_snapshot(n_exp=2, n_strikes=5)
    snap2 = copy.deepcopy(snap1)
    snap1["vol_stats"]["headline_rv_iv"] = 0.50
    snap2["vol_stats"]["headline_rv_iv"] = 1.40

    rules = SolverRules(
        qty_ub=2,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=7000.0,
        include_triples=False,
        allow_relaxation=False,
    )
    out1 = milp.run_discovery_sweep(snap1, rules)
    out2 = milp.run_discovery_sweep(snap2, rules)
    assert len(out1["structures"]) >= 1
    assert out1["result_hash"] == out2["result_hash"]


# ---------------------------------------------------------------------------
# 9. Velocity & Short-Front-Theta Toggles
# ---------------------------------------------------------------------------
def test_toggles() -> None:
    snap = _make_compact_spx_snapshot(n_exp=2, n_strikes=5)

    # Velocity toggle ON
    vel_rules = SolverRules(
        qty_ub=2,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        velocity_on=True,
        rho_min=0.12,
        theta_min=0.0020,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=7000.0,
        include_triples=False,
        allow_relaxation=False,
    )
    vel_out = milp.run_discovery_sweep(snap, vel_rules)
    assert len(vel_out["structures"]) >= 1
    for s in vel_out["structures"]:
        bpr_v = float(s["metrics"]["bpr"])
        assert float(s["metrics"]["p_atm"]) / bpr_v >= 0.12 - 1e-4
        assert float(s["metrics"]["greeks"]["theta"]) / bpr_v >= 0.0020 - 1e-5

    # Short-front-theta toggle ON
    sft_rules = SolverRules(
        qty_ub=2,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        short_front_theta=True,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=7000.0,
        include_triples=False,
        allow_relaxation=False,
    )
    sft_out = milp.run_discovery_sweep(snap, sft_rules)
    assert len(sft_out["structures"]) >= 1
    for s in sft_out["structures"]:
        e1_iso = s["window"][0]
        front_legs = [l for l in s["legs"] if l["expiration"] == e1_iso]
        assert any(int(l["qty"]) < 0 for l in front_legs)
        front_theta = sum(int(l["qty"]) * 100.0 * float(l["theta_per_td"]) for l in front_legs)
        assert front_theta >= -1e-4


# ---------------------------------------------------------------------------
# 10. Python AST Inspection: Zero Forbidden Caps & Zero Wall-Clock time_limit
# ---------------------------------------------------------------------------
def test_ast_no_caps() -> None:
    forbidden = {
        "max_contracts_total",
        "milp_n_max",
        "max_results",
        "per_family_cap",
        "target_outer_per_side",
        "max_live_expirations",
        "screen_top_k",
    }
    backend_dir = Path(__file__).resolve().parent
    targets = ["milp.py", "scenarios.py", "feed.py", "rules.py"]

    for fname in targets:
        tree = ast.parse((backend_dir / fname).read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden:
                pytest.fail(f"Forbidden identifier {node.id!r} found in {fname}")
            if isinstance(node, ast.arg) and node.arg in forbidden:
                pytest.fail(f"Forbidden argument {node.arg!r} found in {fname}")
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                pytest.fail(f"Forbidden attribute {node.attr!r} found in {fname}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in forbidden:
                pytest.fail(f"Forbidden key {node.value!r} found in {fname}")

            if fname == "milp.py":
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("scipy"), "scipy must not be imported in milp.py"
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("scipy"), "scipy must not be imported in milp.py"
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "setOptionValue":
                        if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "time_limit":
                            pytest.fail("Wall-clock time_limit HiGHS option is forbidden in milp.py")


# ---------------------------------------------------------------------------
# 11. Canonical StructurePayload Schema Parity
# ---------------------------------------------------------------------------
def test_canonical_structure_schema() -> None:
    snap = _make_compact_spx_snapshot(n_exp=2, n_strikes=5)
    rules = SolverRules(
        qty_ub=2,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=7000.0,
        include_triples=False,
        allow_relaxation=False,
    )
    out = milp.run_discovery_sweep(snap, rules, max_bpr=40000.0)
    assert len(out["structures"]) >= 1
    for s in out["structures"]:
        assert isinstance(s["feasible_holds"], list)
        assert all(isinstance(h, int) for h in s["feasible_holds"])
        assert s["proof"] in ("optimal", "gap", "node_limit")
        assert isinstance(s["relaxations"], list)
        m = s["metrics"]
        assert "roc_pct" not in m
        assert isinstance(m["ret_on_bpr_pct"], (int, float))
        assert isinstance(m["theta_per_day"], (int, float))
        assert isinstance(m["theta_over_bpr_pct"], (int, float))
        assert "greeks" not in s
        assert isinstance(m["greeks"], dict)
        for gk in ("delta", "gamma", "theta", "vega", "weighted_vega", "volga", "vanna"):
            assert gk in m["greeks"]
        for leg in s["legs"]:
            assert isinstance(leg["dte_trading"], (int, float))
            assert isinstance(leg["dte_cal"], (int, float))
            assert isinstance(leg["iv_cal_eq"], (int, float))
        assert isinstance(s["sizing"]["n_for_budget"], int)


# ---------------------------------------------------------------------------
# 12. Scenario Cache Non-Contamination & Missing-Expiry Guard
# ---------------------------------------------------------------------------
def test_scenario_cache_no_cross_window_contamination() -> None:
    scenarios.clear_scenario_cache()
    full = feed.generate_synthetic_chain("SPX", regime="synthetic_backwardation", seed=42)
    exps = [e for e in full["expirations"] if float(e["dte_trading"]) >= 16.0]
    e1, e2, e3 = exps[0], exps[1], exps[2]
    rules = SolverRules()

    snap_ab = copy.deepcopy(full)
    snap_ab["expirations"] = [e1, e2]
    snap_ac = copy.deepcopy(full)
    snap_ac["expirations"] = [e1, e3]

    entry_ab = scenarios.get_or_build_scenarios(snap_ab, e1["expiration"], 5, rules)
    entry_ac = scenarios.get_or_build_scenarios(snap_ac, e1["expiration"], 5, rules)
    assert entry_ab is not entry_ac

    w_c, _, _, _ = scenarios.slice_window_scenarios(entry_ac, (e1["expiration"], e3["expiration"]))
    assert {c["expiration"] for c in w_c} == {e1["expiration"], e3["expiration"]}

    with pytest.raises(ValueError, match="missing from scenario cache"):
        scenarios.slice_window_scenarios(entry_ab, (e1["expiration"], e3["expiration"]))


# ---------------------------------------------------------------------------
# 13. Conflicting max_bpr < bpr_min Raises ValueError
# ---------------------------------------------------------------------------
def test_conflicting_max_bpr_rejected() -> None:
    snap = _make_tiny_snapshot(n_strikes=5)
    w_exps = tuple(e["expiration"] for e in snap["expirations"])
    rules = SolverRules(bpr_min=500.0)
    with pytest.raises(ValueError, match="Conflicting BPR limits"):
        milp.build_window_model(snap, w_exps, 5, rules, max_bpr=250.0)


# ---------------------------------------------------------------------------
# 14. LP Solver Errors Are Not Misclassified As Infeasible
# ---------------------------------------------------------------------------
def test_lp_solver_error_not_infeasible(monkeypatch: pytest.MonkeyPatch) -> None:
    import highspy

    snap = _make_tiny_snapshot(n_strikes=5)
    w_exps = tuple(e["expiration"] for e in snap["expirations"])
    rules = SolverRules()
    bundle = milp.build_window_model(snap, w_exps, 5, rules)

    err_status = getattr(highspy.HighsModelStatus, "kSolveError", highspy.HighsModelStatus.kModelError)
    monkeypatch.setattr(highspy.Highs, "getModelStatus", lambda self: err_status)
    lp_status, feas, _bound, cert = milp.screen_window_lp_status(bundle, rules)
    assert lp_status == "solver_error"
    assert feas is False
    assert "error" in cert.lower()


# ---------------------------------------------------------------------------
# 15. Fast Projected LP Screen Matches Full LP Screen Parity
# ---------------------------------------------------------------------------
def test_screen_window_lp_fast_parity() -> None:
    snap = _make_compact_spx_snapshot(n_exp=2, n_strikes=5)
    w_exps = tuple(e["expiration"] for e in snap["expirations"])

    feas_rules = SolverRules(
        qty_ub=2,
        max_legs=4,
        plateau_sd=0.6,
        plateau_target_sd=0.8,
        plateau_eps_bpr=-0.06,
        core_eps_bpr=-0.06,
        lambda_tail_2p2=2.5,
        lambda_tail_2p5=3.5,
        kappa_slope=3.0,
        min_score=7000.0,
    )
    b_feas = milp.build_window_model(snap, w_exps, 14, feas_rules)
    st1, f1, bnd1, _ = milp.screen_window_lp_status(b_feas, feas_rules)
    st2, f2, bnd2, _ = milp.screen_window_lp_fast(snap, w_exps, 14, feas_rules)
    assert st1 == st2 == "optimal"
    assert f1 is f2 is True
    assert abs(bnd1 - bnd2) <= 1e-4

    infeas_rules = SolverRules(plateau_sd=2.4, plateau_target_sd=2.5, plateau_eps_bpr=0.95)
    b_inf = milp.build_window_model(snap, w_exps, 14, infeas_rules)
    st3, f3, _bnd3, _ = milp.screen_window_lp_status(b_inf, infeas_rules)
    st4, f4, _bnd4, _ = milp.screen_window_lp_fast(snap, w_exps, 14, infeas_rules)
    assert st3 == st4 == "infeasible"
    assert f3 is f4 is False
