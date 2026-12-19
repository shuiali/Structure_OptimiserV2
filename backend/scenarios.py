"""(snapshot_id, E1_iso, h_days)-anchored Scenario Matrix Cache."""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend import clock, core_bridge, pricing
from backend.rules import SolverRules

BETA_S = -0.8
ETA_STICKY = 0.5

VOL_FLAT = 0
VOL_CORR = 1
VOL_ANTI = 2
VOL_UP = 3
VOL_DOWN = 4


@dataclass(frozen=True)
class ZGridLayout:
    """Canonical sorted z-grid and exact index maps for MILP & scoring."""

    z_grid: np.ndarray
    idx_atm: int
    idx_hard: np.ndarray
    idx_ext_neg: np.ndarray  # outward from -plateau_sd: -(p+0.1), -(p+0.2), ...
    idx_ext_pos: np.ndarray  # outward from +plateau_sd: +(p+0.1), +(p+0.2), ...
    idx_core: np.ndarray
    idx_tail_2p2_neg: int
    idx_tail_2p2_pos: int
    idx_tail_2p5_neg: int
    idx_tail_2p5_pos: int
    idx_tail_penalty: np.ndarray  # -3.5, -3.0, +3.0, +3.5
    idx_slope_pos: np.ndarray  # 1.8 -> 1.9 -> ... -> 3.0 (outward)
    idx_slope_neg: np.ndarray  # -1.8 -> -1.9 -> ... -> -3.0 (outward)
    idx_fingerprint: np.ndarray  # 11-point quantized payoff fingerprint grid


@dataclass(frozen=True)
class ScenarioMatrixCacheEntry:
    """Precomputed scenario matrices for all contracts with expiration >= E1 at hold h."""

    snapshot_id: str
    e1_iso: str
    h_days: int
    s0: float
    rate: float
    iv_atm_e1: float
    sigma_h: float
    tau_h_tr: float
    tau_h_cal: float
    delta_v: float
    layout: ZGridLayout
    contracts: Tuple[dict, ...]
    contract_index: Dict[Tuple[str, str, float], int]
    iv0_h: np.ndarray
    exec_buy: np.ndarray
    exec_sell: np.ndarray
    half_spread: np.ndarray
    pi_plus: np.ndarray  # (n_contracts, n_z, 5)
    pi_minus: np.ndarray  # (n_contracts, n_z, 5)


_SCENARIO_CACHE: OrderedDict[Tuple, ScenarioMatrixCacheEntry] = OrderedDict()
_SCENARIO_CACHE_MAX = 128


def clear_scenario_cache() -> None:
    _SCENARIO_CACHE.clear()


def _r4(val: float) -> float:
    return round(float(val), 4)


def _step_range(start: float, stop: float, step: float = 0.1) -> List[float]:
    n = int(round((stop - start) / step))
    if n < 0:
        return []
    return [_r4(start + k * step) for k in range(n + 1)]


def build_z_grid_layout(
    plateau_sd: float,
    plateau_target_sd: float,
) -> ZGridLayout:
    """Build canonical unique sorted z_grid and exact index maps."""
    p_sd = _r4(plateau_sd)
    ext_max = _r4(max(2.6, plateau_target_sd, p_sd))

    z_hard_vals = _step_range(-p_sd, p_sd, 0.1)
    n_ext = max(0, int(round((ext_max - p_sd) / 0.1)))
    z_ext_pos_vals = [_r4(p_sd + 0.1 * (k + 1)) for k in range(n_ext)]
    z_ext_neg_vals = [_r4(-(p_sd + 0.1 * (k + 1))) for k in range(n_ext)]
    z_core_vals = _step_range(-0.6, 0.6, 0.1)
    z_tail_vals = [-3.5, -3.0, -2.5, -2.2, 2.2, 2.5, 3.0, 3.5]
    z_slope_pos_vals = _step_range(1.8, 3.0, 0.1)
    z_slope_neg_vals = [_r4(-v) for v in z_slope_pos_vals]  # outward: -1.8, -1.9, ..., -3.0
    z_fp_vals = [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]

    all_vals = sorted(
        set(
            [0.0]
            + z_hard_vals
            + z_ext_pos_vals
            + z_ext_neg_vals
            + z_core_vals
            + z_tail_vals
            + z_slope_pos_vals
            + z_slope_neg_vals
            + z_fp_vals
        )
    )
    z_grid = np.asarray(all_vals, dtype=np.float64)
    idx_map = {_r4(v): i for i, v in enumerate(all_vals)}

    return ZGridLayout(
        z_grid=z_grid,
        idx_atm=idx_map[0.0],
        idx_hard=np.asarray([idx_map[v] for v in z_hard_vals], dtype=np.int32),
        idx_ext_neg=np.asarray([idx_map[v] for v in z_ext_neg_vals], dtype=np.int32),
        idx_ext_pos=np.asarray([idx_map[v] for v in z_ext_pos_vals], dtype=np.int32),
        idx_core=np.asarray([idx_map[v] for v in z_core_vals], dtype=np.int32),
        idx_tail_2p2_neg=idx_map[-2.2],
        idx_tail_2p2_pos=idx_map[2.2],
        idx_tail_2p5_neg=idx_map[-2.5],
        idx_tail_2p5_pos=idx_map[2.5],
        idx_tail_penalty=np.asarray(
            [idx_map[-3.5], idx_map[-3.0], idx_map[3.0], idx_map[3.5]],
            dtype=np.int32,
        ),
        idx_slope_pos=np.asarray([idx_map[v] for v in z_slope_pos_vals], dtype=np.int32),
        idx_slope_neg=np.asarray([idx_map[v] for v in z_slope_neg_vals], dtype=np.int32),
        idx_fingerprint=np.asarray([idx_map[v] for v in z_fp_vals], dtype=np.int32),
    )


def contract_key(c: dict) -> Tuple[str, str, float]:
    return (str(c["expiration"]), str(c["option_type"]), round(float(c["strike"]), 4))


def _scenario_cache_key(
    snapshot: dict,
    e1_iso: str,
    h_days: int,
    rules: SolverRules,
) -> Tuple:
    exp_fingerprint = tuple(sorted(str(e["expiration"]) for e in snapshot["expirations"]))
    return (
        str(snapshot["snapshot_id"]),
        exp_fingerprint,
        str(e1_iso),
        int(h_days),
        _r4(rules.plateau_sd),
        _r4(rules.plateau_target_sd),
        round(float(rules.phi_entry), 6),
        round(float(rules.phi_exit), 6),
        round(float(rules.fee_per_side), 6),
    )


def get_or_build_scenarios(
    snapshot: dict,
    e1_iso: str,
    h_days: int,
    rules: SolverRules,
) -> ScenarioMatrixCacheEntry:
    """Return cached (snapshot_id, exp_fingerprint, E1_iso, h_days) scenario matrices or build them."""
    cache_key = _scenario_cache_key(snapshot, e1_iso, h_days, rules)
    cached = _SCENARIO_CACHE.get(cache_key)
    if cached is not None:
        _SCENARIO_CACHE.move_to_end(cache_key)
        return cached

    exps = snapshot["expirations"]
    e1_obj: Optional[dict] = None
    exp_t_tr: List[float] = []
    exp_atm_iv: List[float] = []
    eligible_contracts: List[dict] = []

    for e in sorted(exps, key=lambda x: x["expiration"]):
        exp_t_tr.append(float(e["t_tr"]))
        exp_atm_iv.append(float(e["atm_iv"]))
        if e["expiration"] == e1_iso:
            e1_obj = e
        if e["expiration"] >= e1_iso and float(e["dte_trading"]) > float(h_days):
            for c in e["contracts"]:
                eligible_contracts.append(c)

    if e1_obj is None:
        raise ValueError(f"Front expiration {e1_iso} not found in snapshot")
    if not eligible_contracts:
        raise ValueError(f"No eligible contracts with expiration >= {e1_iso} and dte_trading > {h_days}")

    s0 = float(snapshot["spot"])
    rate = float(snapshot["rate"])
    iv_atm_e1 = float(e1_obj["atm_iv"])
    tau_h_tr = float(h_days) / clock.TRADING_DAYS_PER_YEAR
    e1_t_tr = max(float(e1_obj["t_tr"]), 1e-9)
    e1_t_cal = float(e1_obj["t_cal"])
    tau_h_cal = tau_h_tr * (e1_t_cal / e1_t_tr)

    sigma_h = s0 * iv_atm_e1 * math.sqrt(tau_h_tr)
    delta_v = max(0.03, 0.15 * iv_atm_e1)

    layout = build_z_grid_layout(rules.plateau_sd, rules.plateau_target_sd)

    nc = len(eligible_contracts)
    f0 = np.empty(nc, dtype=np.float64)
    k = np.empty(nc, dtype=np.float64)
    t_tr = np.empty(nc, dtype=np.float64)
    t_cal = np.empty(nc, dtype=np.float64)
    iv0_h = np.empty(nc, dtype=np.float64)
    carry = np.empty(nc, dtype=np.float64)
    skew_slope = np.empty(nc, dtype=np.float64)
    exec_buy = np.empty(nc, dtype=np.float64)
    exec_sell = np.empty(nc, dtype=np.float64)
    half_spread = np.empty(nc, dtype=np.float64)
    is_call = np.empty(nc, dtype=bool)
    c_index: Dict[Tuple[str, str, float], int] = {}

    atm_ratio_by_exp: Dict[str, float] = {}
    for e in exps:
        atm_ratio_by_exp[e["expiration"]] = pricing.compute_two_way_atm_ratio(
            exp_t_tr, exp_atm_iv, float(e["t_tr"]), tau_h_tr
        )

    for idx, c in enumerate(eligible_contracts):
        f0[idx] = float(c["forward"])
        k[idx] = float(c["strike"])
        t_tr[idx] = float(c["t_tr"])
        t_cal[idx] = float(c["t_cal"])
        ratio = atm_ratio_by_exp.get(c["expiration"], 1.0)
        iv0_h[idx] = float(c["iv"]) * ratio
        carry[idx] = float(c.get("carry", rate))
        skew_slope[idx] = float(c.get("skew_slope", 0.0))
        bid = float(c["bid"])
        ask = float(c["ask"])
        mid = float(c["mid"])
        exec_buy[idx] = pricing.exec_price(bid, ask, mid, +1, rules.phi_entry)
        exec_sell[idx] = pricing.exec_price(bid, ask, mid, -1, rules.phi_entry)
        half_spread[idx] = 0.5 * max(0.0, ask - bid)
        is_call[idx] = c["option_type"] == "C"
        c_index[contract_key(c)] = idx

    pi_plus, pi_minus = core_bridge.build_scenario_matrices(
        f0=f0,
        k=k,
        t_tr=t_tr,
        t_cal=t_cal,
        r=rate,
        iv0=iv0_h,
        carry=carry,
        skew_slope=skew_slope,
        exec_buy=exec_buy,
        exec_sell=exec_sell,
        half_spread=half_spread,
        is_call=is_call,
        s0=s0,
        sigma_h=sigma_h,
        tau_h_tr=tau_h_tr,
        tau_h_cal=tau_h_cal,
        z_grid=layout.z_grid,
        beta_s=BETA_S,
        eta=ETA_STICKY,
        delta_v=delta_v,
        phi_exit=rules.phi_exit,
        fee_per_side=rules.fee_per_side,
    )

    entry = ScenarioMatrixCacheEntry(
        snapshot_id=str(snapshot["snapshot_id"]),
        e1_iso=str(e1_iso),
        h_days=int(h_days),
        s0=s0,
        rate=rate,
        iv_atm_e1=iv_atm_e1,
        sigma_h=sigma_h,
        tau_h_tr=tau_h_tr,
        tau_h_cal=tau_h_cal,
        delta_v=delta_v,
        layout=layout,
        contracts=tuple(eligible_contracts),
        contract_index=c_index,
        iv0_h=iv0_h,
        exec_buy=exec_buy,
        exec_sell=exec_sell,
        half_spread=half_spread,
        pi_plus=pi_plus,
        pi_minus=pi_minus,
    )

    _SCENARIO_CACHE[cache_key] = entry
    while len(_SCENARIO_CACHE) > _SCENARIO_CACHE_MAX:
        _SCENARIO_CACHE.popitem(last=False)
    return entry


def slice_window_scenarios(
    entry: ScenarioMatrixCacheEntry,
    window_exps: Sequence[str],
) -> Tuple[List[dict], np.ndarray, np.ndarray, np.ndarray]:
    """Slice contracts, pi_plus, pi_minus, and iv0_h for an expiration window W."""
    exp_set = set(window_exps)
    indices = [i for i, c in enumerate(entry.contracts) if c["expiration"] in exp_set]
    present_exps = {entry.contracts[i]["expiration"] for i in indices}
    missing = sorted(exp_set - present_exps)
    if missing:
        raise ValueError(
            f"Window expirations missing from scenario cache for E1={entry.e1_iso}, "
            f"h={entry.h_days}: {missing}"
        )
    idx_arr = np.asarray(indices, dtype=np.int32)
    w_contracts = [entry.contracts[i] for i in indices]
    return (
        w_contracts,
        entry.pi_plus[idx_arr],
        entry.pi_minus[idx_arr],
        entry.iv0_h[idx_arr],
    )


def export_scenario_memmap(
    entry: ScenarioMatrixCacheEntry,
    directory: str | Path,
) -> Dict[str, Any]:
    """Export scenario arrays as read-only .npy files for zero-pickle worker memmap reads."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"scen_{entry.snapshot_id}_{entry.e1_iso}_{entry.h_days}"
        f"_{len(entry.layout.z_grid)}_{len(entry.contracts)}"
    )
    p_plus = out_dir / f"{stem}_pi_plus.npy"
    p_minus = out_dir / f"{stem}_pi_minus.npy"
    p_z = out_dir / f"{stem}_z_grid.npy"
    p_iv0 = out_dir / f"{stem}_iv0_h.npy"
    if not p_plus.exists():
        np.save(p_plus, entry.pi_plus)
    if not p_minus.exists():
        np.save(p_minus, entry.pi_minus)
    if not p_z.exists():
        np.save(p_z, entry.layout.z_grid)
    if not p_iv0.exists():
        np.save(p_iv0, entry.iv0_h)
    return {
        "pi_plus_path": str(p_plus),
        "pi_minus_path": str(p_minus),
        "z_grid_path": str(p_z),
        "iv0_h_path": str(p_iv0),
        "snapshot_id": str(entry.snapshot_id),
        "e1_iso": str(entry.e1_iso),
        "h_days": int(entry.h_days),
        "s0": float(entry.s0),
        "rate": float(entry.rate),
        "iv_atm_e1": float(entry.iv_atm_e1),
        "sigma_h": float(entry.sigma_h),
        "tau_h_tr": float(entry.tau_h_tr),
        "tau_h_cal": float(entry.tau_h_cal),
        "delta_v": float(entry.delta_v),
    }


def load_scenario_memmap(paths: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open exported scenario .npy arrays in read-only memmap mode."""
    return (
        np.load(paths["pi_plus_path"], mmap_mode="r"),
        np.load(paths["pi_minus_path"], mmap_mode="r"),
        np.load(paths["z_grid_path"], mmap_mode="r"),
    )


def load_scenario_entry_from_memmap(
    snapshot: dict,
    rules: SolverRules,
    memmap_meta: Dict[str, Any],
) -> ScenarioMatrixCacheEntry:
    """Reconstruct a ScenarioMatrixCacheEntry backed by zero-copy read-only memmaps."""
    e1_iso = str(memmap_meta["e1_iso"])
    h_days = int(memmap_meta["h_days"])
    cache_key = _scenario_cache_key(snapshot, e1_iso, h_days, rules)
    cached = _SCENARIO_CACHE.get(cache_key)
    if cached is not None:
        _SCENARIO_CACHE.move_to_end(cache_key)
        return cached

    pi_plus = np.load(memmap_meta["pi_plus_path"], mmap_mode="r")
    pi_minus = np.load(memmap_meta["pi_minus_path"], mmap_mode="r")
    iv0_h = np.load(memmap_meta["iv0_h_path"], mmap_mode="r")
    layout = build_z_grid_layout(rules.plateau_sd, rules.plateau_target_sd)

    by_ckey: Dict[Tuple[str, str, float], dict] = {}
    for e in snapshot["expirations"]:
        for c in e["contracts"]:
            by_ckey[contract_key(c)] = c

    raw_keys = memmap_meta.get("contract_keys")
    if raw_keys is not None:
        eligible_contracts = [by_ckey[(str(k[0]), str(k[1]), round(float(k[2]), 4))] for k in raw_keys]
    else:
        eligible_contracts = [
            c
            for e in sorted(snapshot["expirations"], key=lambda x: x["expiration"])
            if e["expiration"] >= e1_iso and float(e["dte_trading"]) > float(h_days)
            for c in e["contracts"]
        ]

    nc = len(eligible_contracts)
    exec_buy = np.empty(nc, dtype=np.float64)
    exec_sell = np.empty(nc, dtype=np.float64)
    half_spread = np.empty(nc, dtype=np.float64)
    c_index: Dict[Tuple[str, str, float], int] = {}
    for idx, c in enumerate(eligible_contracts):
        bid = float(c["bid"])
        ask = float(c["ask"])
        mid = float(c["mid"])
        exec_buy[idx] = pricing.exec_price(bid, ask, mid, +1, rules.phi_entry)
        exec_sell[idx] = pricing.exec_price(bid, ask, mid, -1, rules.phi_entry)
        half_spread[idx] = 0.5 * max(0.0, ask - bid)
        c_index[contract_key(c)] = idx

    entry = ScenarioMatrixCacheEntry(
        snapshot_id=str(memmap_meta["snapshot_id"]),
        e1_iso=e1_iso,
        h_days=h_days,
        s0=float(memmap_meta["s0"]),
        rate=float(memmap_meta["rate"]),
        iv_atm_e1=float(memmap_meta["iv_atm_e1"]),
        sigma_h=float(memmap_meta["sigma_h"]),
        tau_h_tr=float(memmap_meta["tau_h_tr"]),
        tau_h_cal=float(memmap_meta["tau_h_cal"]),
        delta_v=float(memmap_meta["delta_v"]),
        layout=layout,
        contracts=tuple(eligible_contracts),
        contract_index=c_index,
        iv0_h=iv0_h,
        exec_buy=exec_buy,
        exec_sell=exec_sell,
        half_spread=half_spread,
        pi_plus=pi_plus,
        pi_minus=pi_minus,
    )
    _SCENARIO_CACHE[cache_key] = entry
    while len(_SCENARIO_CACHE) > _SCENARIO_CACHE_MAX:
        _SCENARIO_CACHE.popitem(last=False)
    return entry
