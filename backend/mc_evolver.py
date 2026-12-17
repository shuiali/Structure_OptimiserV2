"""On-demand nonlinear Monte Carlo Beam Refiner (never runs during MILP discovery)."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from backend import core_bridge, montecarlo


class McEvolveLeg(BaseModel):
    symbol: Optional[str] = None
    expiration: str
    option_type: Literal["C", "P"]
    strike: float
    qty: int


class McEvolveRequest(BaseModel):
    snapshot_id: str
    seed_legs: List[McEvolveLeg] = Field(min_length=1)
    hold_days: int = Field(default=7, ge=1, le=365)
    target_roc_pct: float = Field(default=25.0, ge=0.0, le=500.0)
    target_basis: Literal["bpr", "peak"] = "bpr"
    stop_loss_pct: float = Field(default=0.0, ge=0.0, le=500.0)
    generations: int = Field(default=3, ge=1, le=10)
    beam_width: int = Field(default=6, ge=1, le=20)
    paths_per_eval: int = Field(default=2000, ge=200, le=20000)
    seed: int = 42
    rv_iv_override: Optional[float] = Field(default=None, gt=0.05, le=3.0)
    rho_down: float = Field(default=-0.75, ge=-0.99, le=0.99)
    rho_up: float = Field(default=-0.35, ge=-0.99, le=0.99)
    vol_of_vol: float = Field(default=0.85, ge=0.0, le=5.0)
    stickiness: float = Field(default=0.5, ge=0.0, le=2.0)


def check_c4_defined_risk(legs: Sequence[Dict[str, Any]]) -> bool:
    """Strictly verify C4 cumulative defined risk at every expiry milestone for C and P."""
    if not legs:
        return False
    exps = sorted({str(leg["expiration"]) for leg in legs})
    for opt_type in ("C", "P"):
        for ek in exps:
            cum_qty = sum(
                int(leg["qty"])
                for leg in legs
                if leg["option_type"] == opt_type and str(leg["expiration"]) >= ek
            )
            if cum_qty < 0:
                return False
    return True


def _canonical_key(legs: Sequence[Dict[str, Any]]) -> Tuple[Tuple[str, str, int, int], ...]:
    return tuple(
        sorted(
            (
                str(l["expiration"]),
                str(l["option_type"]),
                int(round(float(l["strike"]) * 10000)),
                int(l["qty"]),
            )
            for l in legs
        )
    )


def _normalize_and_validate_legs(
    legs: Sequence[Dict[str, Any]],
    contract_lookup: Dict[Tuple[str, str, int], dict],
) -> Optional[List[Dict[str, Any]]]:
    """Merge duplicate contracts, enforce 1 <= |qty| <= 3, contract existence, and C4."""
    merged: Dict[Tuple[str, str, int], int] = {}
    for l in legs:
        key = (str(l["expiration"]), str(l["option_type"]), int(round(float(l["strike"]) * 10000)))
        merged[key] = merged.get(key, 0) + int(l["qty"])

    out: List[Dict[str, Any]] = []
    for key, qty in sorted(merged.items()):
        if qty == 0:
            continue
        if abs(qty) > 3:
            return None
        c = contract_lookup.get(key)
        if c is None:
            return None
        out.append(
            {
                "symbol": str(c["symbol"]),
                "expiration": str(c["expiration"]),
                "option_type": str(c["option_type"]),
                "strike": float(c["strike"]),
                "qty": int(qty),
            }
        )

    if len(out) < 2 or not check_c4_defined_risk(out):
        return None
    return out


def _score_mc_result(res: Dict[str, Any]) -> float:
    m = res["metrics"]
    hit_pct = float(m["hit_pct"])
    win_down = float(m["win_down"]) if m["win_down"] is not None else 0.0
    win_up = float(m["win_up"]) if m["win_up"] is not None else 0.0
    win_vol_up = float(m["win_vol_up"]) if m["win_vol_up"] is not None else 0.0
    win_vol_down = float(m["win_vol_down"]) if m["win_vol_down"] is not None else 0.0
    mc_roc_pct = float(m["mc_roc_pct"])
    mc_ev = float(m["mc_ev"])

    score = (
        0.45 * hit_pct
        + 0.35 * min(win_down, win_up)
        + 0.20 * min(win_vol_up, win_vol_down)
        + 0.50 * mc_roc_pct
    )
    if mc_ev < 0.0:
        score -= min(25.0, abs(mc_ev) * 0.02)
    return round(float(score), 4)


def _format_strike(k: float) -> str:
    return f"{int(round(k))}" if abs(k - round(k)) < 1e-6 else f"{k:.1f}"


def _generate_neighbors(
    legs: List[Dict[str, Any]],
    strikes_by_exp_type: Dict[Tuple[str, str], List[float]],
    expirations_sorted: List[str],
    contract_lookup: Dict[Tuple[str, str, int], dict],
) -> List[Tuple[List[Dict[str, Any]], str]]:
    """Generate C4-preserving strike-nudge, back-expiry shift, and wing-ratio mutations."""
    e1 = min(str(l["expiration"]) for l in legs)
    neighbors: List[Tuple[List[Dict[str, Any]], str]] = []

    for idx, leg in enumerate(legs):
        exp = str(leg["expiration"])
        opt = str(leg["option_type"])
        strike = float(leg["strike"])
        qty = int(leg["qty"])

        # 1. Strike nudge (+-1, +-2 adjacent strikes)
        avail_strikes = strikes_by_exp_type.get((exp, opt), [])
        if strike in avail_strikes:
            s_idx = avail_strikes.index(strike)
            for delta_idx in (-2, -1, 1, 2):
                ni = s_idx + delta_idx
                if 0 <= ni < len(avail_strikes):
                    new_k = avail_strikes[ni]
                    cand_raw = [dict(l) for l in legs]
                    cand_raw[idx]["strike"] = new_k
                    cand = _normalize_and_validate_legs(cand_raw, contract_lookup)
                    if cand is not None:
                        tag = f"Nudged {exp[5:]} {_format_strike(strike)}{opt} -> {_format_strike(new_k)}{opt}"
                        neighbors.append((cand, tag))

        # 2. Back-expiry shift (+-1 adjacent expiry > E1 at matching/nearest strike)
        if exp > e1 and exp in expirations_sorted:
            e_idx = expirations_sorted.index(exp)
            for delta_e in (-1, 1):
                nei = e_idx + delta_e
                if 0 <= nei < len(expirations_sorted):
                    new_exp = expirations_sorted[nei]
                    if new_exp <= e1:
                        continue
                    target_strikes = strikes_by_exp_type.get((new_exp, opt), [])
                    if not target_strikes:
                        continue
                    nearest_k = min(target_strikes, key=lambda x: abs(x - strike))
                    cand_raw = [dict(l) for l in legs]
                    cand_raw[idx]["expiration"] = new_exp
                    cand_raw[idx]["strike"] = nearest_k
                    cand = _normalize_and_validate_legs(cand_raw, contract_lookup)
                    if cand is not None:
                        tag = f"Shifted back {exp[5:]} -> {new_exp[5:]} {_format_strike(nearest_k)}{opt}"
                        neighbors.append((cand, tag))

        # 3. Wing ratio tune (+-1 qty within 1 <= |q| <= 3)
        for dq in (-1, 1):
            new_q = qty + dq
            if new_q == 0 or abs(new_q) > 3:
                continue
            cand_raw = [dict(l) for l in legs]
            cand_raw[idx]["qty"] = new_q
            cand = _normalize_and_validate_legs(cand_raw, contract_lookup)
            if cand is not None:
                tag = f"Ratio {exp[5:]} {_format_strike(strike)}{opt} {qty:+d} -> {new_q:+d}"
                neighbors.append((cand, tag))

    return neighbors


def evolve_structure_mc(
    snapshot: dict,
    req: McEvolveRequest,
) -> Dict[str, Any]:
    """Run on-demand nonlinear MC Beam Refiner over C4-preserving mutations."""
    t0 = time.perf_counter()

    contract_lookup: Dict[Tuple[str, str, int], dict] = {}
    strikes_by_exp_type: Dict[Tuple[str, str], List[float]] = {}
    for exp_obj in snapshot["expirations"]:
        for c in exp_obj["contracts"]:
            exp = str(c["expiration"])
            opt = str(c["option_type"])
            k_val = float(c["strike"])
            contract_lookup[(exp, opt, int(round(k_val * 10000)))] = c
            strikes_by_exp_type.setdefault((exp, opt), []).append(k_val)

    for key in strikes_by_exp_type:
        strikes_by_exp_type[key] = sorted(set(strikes_by_exp_type[key]))

    expirations_sorted = sorted(str(e["expiration"]) for e in snapshot["expirations"])

    seed_raw = [l.model_dump() for l in req.seed_legs]
    seed_legs = _normalize_and_validate_legs(seed_raw, contract_lookup)
    if seed_legs is None:
        raise ValueError("seed_legs must exist in snapshot, have 1 <= |qty| <= 3, and satisfy C4 defined risk")

    def _eval_legs(legs_list: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], float]:
        mc_req = montecarlo.McRunRequest(
            snapshot_id=req.snapshot_id,
            legs=[montecarlo.McLegInput(**l) for l in legs_list],
            hold_days=req.hold_days,
            target_roc_pct=req.target_roc_pct,
            target_basis=req.target_basis,
            stop_loss_pct=req.stop_loss_pct,
            paths=req.paths_per_eval,
            seed=req.seed,
            rv_iv_override=req.rv_iv_override,
            rho_down=req.rho_down,
            rho_up=req.rho_up,
            vol_of_vol=req.vol_of_vol,
            stickiness=req.stickiness,
        )
        mc_res = montecarlo.run_mc_simulation(snapshot, mc_req)
        return mc_res, _score_mc_result(mc_res)

    base_res, base_score = _eval_legs(seed_legs)
    base_key = _canonical_key(seed_legs)

    baseline_entry = {
        "legs": seed_legs,
        "bpr": base_res["bpr"],
        "hit_pct": base_res["metrics"]["hit_pct"],
        "win_down": base_res["metrics"]["win_down"],
        "win_up": base_res["metrics"]["win_up"],
        "mc_ev": base_res["metrics"]["mc_ev"],
        "mc_roc_pct": base_res["metrics"]["mc_roc_pct"],
        "score": base_score,
    }

    seen: set[Tuple[Tuple[str, str, int, int], ...]] = {base_key}
    beam: List[Dict[str, Any]] = [{**baseline_entry, "mutation_summary": "Baseline"}]
    all_candidates: Dict[Tuple[Tuple[str, str, int, int], ...], Dict[str, Any]] = {}

    max_evals_per_gen = max(12, req.beam_width * 3)

    for _gen in range(req.generations):
        gen_pool: List[Tuple[List[Dict[str, Any]], str]] = []
        for parent in beam:
            for cand_legs, summary in _generate_neighbors(
                parent["legs"],
                strikes_by_exp_type,
                expirations_sorted,
                contract_lookup,
            ):
                ckey = _canonical_key(cand_legs)
                if ckey not in seen:
                    seen.add(ckey)
                    gen_pool.append((cand_legs, summary))
                    if len(gen_pool) >= max_evals_per_gen:
                        break
            if len(gen_pool) >= max_evals_per_gen:
                break

        if not gen_pool:
            break

        gen_scored: List[Dict[str, Any]] = []
        for cand_legs, summary in gen_pool:
            mc_res, sc = _eval_legs(cand_legs)
            m = mc_res["metrics"]
            d_hit = round(float(m["hit_pct"]) - float(baseline_entry["hit_pct"]), 1)
            d_down = round(
                float(m["win_down"] or 0.0) - float(baseline_entry["win_down"] or 0.0), 1
            )
            entry = {
                "legs": cand_legs,
                "mutation_summary": f"{summary} ({d_hit:+.1f}% hit, {d_down:+.1f}% down-win)",
                "bpr": mc_res["bpr"],
                "hit_pct": m["hit_pct"],
                "win_down": m["win_down"],
                "win_up": m["win_up"],
                "mc_ev": m["mc_ev"],
                "mc_roc_pct": m["mc_roc_pct"],
                "score": sc,
            }
            gen_scored.append(entry)
            all_candidates[_canonical_key(cand_legs)] = entry

        combined = sorted(
            beam + gen_scored,
            key=lambda x: (-float(x["score"]), -float(x["hit_pct"])),
        )
        beam = combined[: req.beam_width]

    top_candidates = sorted(
        all_candidates.values(),
        key=lambda x: (-float(x["score"]), -float(x["hit_pct"])),
    )[: req.beam_width]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "baseline": baseline_entry,
        "candidates": top_candidates,
        "elapsed_ms": elapsed_ms,
        "engine": "rust" if core_bridge.USING_RUST else "numpy",
    }
