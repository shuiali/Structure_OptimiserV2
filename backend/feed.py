"""Immutable Full-Matrix Market Feed (Live Tastytrade DXLink + Deterministic Synthetic)."""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from backend import clock, core_bridge, pricing, volstats

DTE_MIN = 4
DTE_MAX = 100
DELTA_MIN = 0.05
DELTA_MAX = 0.85
MAX_REL_SPREAD = 0.35
MIN_ABS_SPREAD_ALLOW = 0.10
MIN_OI = 5
STREAM_CHUNK_SIZE = 500
STREAM_CHUNK_DELAY_S = 0.6
STREAM_HARD_TIMEOUT_S = 25.0
STREAM_IDLE_DONE_S = 2.0
TARGET_COVERAGE_PCT = 98.0
MIN_COVERAGE_PCT = 90.0
DEFAULT_RISK_FREE_RATE = 0.045

INDEX_SYMBOLS = {"SPX", "XSP", "NDX", "RUT", "VIX", "DJX", "OEX"}

SYNTHETIC_DEFAULTS: Dict[str, Tuple[float, float, float, float]] = {
    # symbol: (spot, base_iv, div_yield, strike_step)
    "SPX": (5850.0, 0.165, 0.013, 15.0),
    "XSP": (585.0, 0.165, 0.013, 2.0),
    "SPY": (585.0, 0.165, 0.013, 2.0),
    "QQQ": (505.0, 0.215, 0.006, 2.0),
    "IWM": (220.0, 0.225, 0.012, 1.0),
    "NVDA": (135.0, 0.440, 0.0003, 1.0),
    "NDX": (20800.0, 0.215, 0.006, 50.0),
}

_SNAPSHOT_LRU: OrderedDict[str, dict] = OrderedDict()
_LRU_MAX = 8


class SnapshotIncomplete(RuntimeError):
    """Raised when live DXLink quote coverage is below MIN_COVERAGE_PCT."""

    def __init__(self, coverage_pct: float, received: int, expected: int) -> None:
        self.coverage_pct = float(coverage_pct)
        self.received = int(received)
        self.expected = int(expected)
        super().__init__(
            f"Live snapshot incomplete: {coverage_pct:.1f}% coverage ({received}/{expected} quotes)"
        )


def put_cached_snapshot(snapshot: dict) -> None:
    sid = snapshot["snapshot_id"]
    if sid in _SNAPSHOT_LRU:
        _SNAPSHOT_LRU.move_to_end(sid)
    _SNAPSHOT_LRU[sid] = snapshot
    while len(_SNAPSHOT_LRU) > _LRU_MAX:
        _SNAPSHOT_LRU.popitem(last=False)


def get_cached_snapshot(snapshot_id: str) -> Optional[dict]:
    snap = _SNAPSHOT_LRU.get(snapshot_id)
    if snap is not None:
        _SNAPSHOT_LRU.move_to_end(snapshot_id)
    return snap


def clear_snapshot_cache() -> None:
    _SNAPSHOT_LRU.clear()


def _passes_liquidity_filter(c: dict) -> bool:
    bid = float(c.get("bid", 0.0))
    ask = float(c.get("ask", 0.0))
    if not (math.isfinite(bid) and math.isfinite(ask)):
        return False
    if bid <= 0.0 or ask <= bid:
        return False
    mid = 0.5 * (bid + ask)
    spread = ask - bid
    if spread > max(MAX_REL_SPREAD * mid, MIN_ABS_SPREAD_ALLOW):
        return False
    oi = c.get("open_interest")
    if oi is not None and int(oi) < MIN_OI:
        return False
    return True


def apply_convexity_guard(contracts: List[dict]) -> Tuple[List[dict], int]:
    """Remove monotonicity and negative-cost executable butterfly violations."""
    groups: Dict[Tuple[str, str], List[dict]] = {}
    for c in contracts:
        groups.setdefault((c["expiration"], c["option_type"]), []).append(c)

    kept: List[dict] = []
    removed_total = 0

    for (exp, opt_type), grp in groups.items():
        grp.sort(key=lambda x: float(x["strike"]))
        changed = True
        while changed and len(grp) >= 2:
            changed = False
            # 1. Monotonicity check
            for i in range(len(grp) - 1):
                c0 = grp[i]
                c1 = grp[i + 1]
                if opt_type == "C":
                    if float(c1["bid"]) > float(c0["ask"]) + 1e-4 or float(c1["mid"]) > float(c0["mid"]) + 1e-4:
                        grp.pop(i + 1)
                        removed_total += 1
                        changed = True
                        break
                else:
                    if float(c1["ask"]) < float(c0["bid"]) - 1e-4 or float(c1["mid"]) < float(c0["mid"]) - 1e-4:
                        grp.pop(i)
                        removed_total += 1
                        changed = True
                        break
            if changed or len(grp) < 3:
                continue

            # 2. Butterfly convexity check: w1 * ask(K1) + w3 * ask(K3) - bid(K2) >= -1e-4
            for i in range(len(grp) - 2):
                c1, c2, c3 = grp[i], grp[i + 1], grp[i + 2]
                k1, k2, k3 = float(c1["strike"]), float(c2["strike"]), float(c3["strike"])
                span = k3 - k1
                if span <= 1e-9:
                    continue
                w1 = (k3 - k2) / span
                w3 = (k2 - k1) / span
                fly_cost = w1 * float(c1["ask"]) + w3 * float(c3["ask"]) - float(c2["bid"])
                if fly_cost < -1e-4:
                    grp.pop(i + 1)
                    removed_total += 1
                    changed = True
                    break

        kept.extend(grp)

    kept.sort(key=lambda x: (x["expiration"], x["option_type"], float(x["strike"])))
    return kept, removed_total


def _canonical_snapshot_id(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def build_chain_snapshot(
    symbol: str,
    source: str,
    raw_spot: float,
    raw_expirations: List[dict],
    rate: float,
    rate_source: str,
    as_of_et: datetime,
    market_open: bool,
    vol_stats: dict,
    coverage_pct: float = 100.0,
    expected_meta: Optional[Dict[str, dict]] = None,
    received_syms: Optional[Sequence[str]] = None,
) -> dict:
    """Filter, calibrate, anchor spot if closed, guard convexity, and freeze snapshot."""
    dropped_liquidity = 0
    exps_pre: List[dict] = []

    for e in sorted(raw_expirations, key=lambda x: x["expiration"]):
        clean: List[dict] = []
        for c in e["contracts"]:
            if not _passes_liquidity_filter(c):
                dropped_liquidity += 1
                continue
            cc = dict(c)
            bid = float(cc["bid"])
            ask = float(cc["ask"])
            cc["bid"] = round(bid, 4)
            cc["ask"] = round(ask, 4)
            cc["mid"] = round(0.5 * (bid + ask), 4)
            clean.append(cc)
        if len(clean) >= 4:
            exps_pre.append({
                "expiration": e["expiration"],
                "root": e.get("root", symbol.upper()),
                "settlement_type": e.get("settlement_type"),
                "t_tr": float(e["t_tr"]),
                "t_cal": float(e["t_cal"]),
                "dte_trading": float(e["t_tr"]) * clock.TRADING_DAYS_PER_YEAR,
                "dte_calendar": float(e["t_cal"]) * clock.CALENDAR_DAYS_PER_YEAR,
                "dte_cal": float(e["t_cal"]) * clock.CALENDAR_DAYS_PER_YEAR,
                "contracts": clean,
            })

    if not exps_pre:
        raise ValueError(f"No liquid option contracts available for {symbol}")

    # First-pass forward extraction to check closed-hours S_imp anchor
    effective_spot = float(raw_spot)
    spot_anchored = False
    front_e = exps_pre[0]
    f_front = pricing._extract_atm_forward(front_e["contracts"], effective_spot, front_e["t_cal"], rate)
    s_imp = f_front * math.exp(-rate * max(front_e["t_cal"], 0.0))
    if not market_open and abs(s_imp - effective_spot) / max(effective_spot, 1e-6) > 0.0025:
        effective_spot = float(s_imp)
        spot_anchored = True

    exps_cal, discrete_divs = pricing.calibrate_forwards_and_carry(exps_pre, effective_spot, rate)

    # Filter by delta [0.05, 0.85] and apply convexity guard
    dropped_delta = 0
    convexity_removed = 0
    final_exps: List[dict] = []

    for e in exps_cal:
        delta_ok: List[dict] = []
        for c in e["contracts"]:
            ad = abs(float(c["delta"]))
            if DELTA_MIN <= ad <= DELTA_MAX:
                delta_ok.append(c)
            else:
                dropped_delta += 1
        guarded, conv_rem = apply_convexity_guard(delta_ok)
        convexity_removed += conv_rem
        if len(guarded) >= 2:
            pricing.compute_local_skew_slopes(guarded)
            e_out = dict(e)
            e_out["contracts"] = guarded
            final_exps.append(e_out)

    if not final_exps:
        raise ValueError(f"No contracts passed delta/convexity filters for {symbol}")

    sessions = clock.export_sessions(as_of_et, days_ahead=120)
    strike_range_by_expiration: Dict[str, List[float]] = {}
    coverage_by_expiration: Dict[str, float] = {}
    coverage_by_type: Dict[str, float] = {}

    if expected_meta is not None:
        rx_set = set(received_syms or ())
        expected_contracts = len(expected_meta)
        received_contracts = sum(1 for s in expected_meta if s in rx_set)
        missing_contracts = max(0, expected_contracts - received_contracts)
        exp_tot: Dict[str, int] = {}
        exp_rx: Dict[str, int] = {}
        type_tot: Dict[str, int] = {"C": 0, "P": 0}
        type_rx: Dict[str, int] = {"C": 0, "P": 0}
        for ssym, meta in expected_meta.items():
            exp_iso = str(meta["expiration"])
            ot = str(meta["option_type"])
            exp_tot[exp_iso] = exp_tot.get(exp_iso, 0) + 1
            type_tot[ot] = type_tot.get(ot, 0) + 1
            if ssym in rx_set:
                exp_rx[exp_iso] = exp_rx.get(exp_iso, 0) + 1
                type_rx[ot] = type_rx.get(ot, 0) + 1
        for exp_iso, tot in sorted(exp_tot.items()):
            coverage_by_expiration[exp_iso] = round(100.0 * exp_rx.get(exp_iso, 0) / max(tot, 1), 2)
        for ot, tot in sorted(type_tot.items()):
            if tot > 0:
                coverage_by_type[ot] = round(100.0 * type_rx.get(ot, 0) / tot, 2)
    else:
        total_final = sum(len(e["contracts"]) for e in final_exps)
        expected_contracts = total_final
        received_contracts = total_final
        missing_contracts = 0
        for e in final_exps:
            coverage_by_expiration[str(e["expiration"])] = round(float(coverage_pct), 2)
        coverage_by_type = {"C": round(float(coverage_pct), 2), "P": round(float(coverage_pct), 2)}

    for e in final_exps:
        ks = [float(c["strike"]) for c in e["contracts"]]
        if ks:
            strike_range_by_expiration[str(e["expiration"])] = [min(ks), max(ks)]

    feed_audit = {
        "coverage_pct": round(float(coverage_pct), 2),
        "expected_contracts": int(expected_contracts),
        "received_contracts": int(received_contracts),
        "missing_contracts": int(missing_contracts),
        "coverage_by_expiration": coverage_by_expiration,
        "coverage_by_type": coverage_by_type,
        "strike_range_by_expiration": strike_range_by_expiration,
        "dropped_liquidity": dropped_liquidity,
        "dropped_delta": dropped_delta,
        "convexity_removed": convexity_removed,
        "spot_anchored": spot_anchored,
        "raw_spot": round(float(raw_spot), 4),
        "effective_spot": round(float(effective_spot), 4),
    }

    snapshot = {
        "symbol": symbol.upper(),
        "source": source,
        "spot": round(float(effective_spot), 4),
        "raw_spot": round(float(raw_spot), 4),
        "spot_anchored": spot_anchored,
        "rate": float(rate),
        "rate_source": rate_source,
        "market_open": bool(market_open),
        "as_of": as_of_et.isoformat(),
        "clock": {
            "as_of_et": as_of_et.isoformat(),
            "market_open": bool(market_open),
            "sessions": sessions,
        },
        "discrete_dividends": discrete_divs,
        "vol_stats": vol_stats,
        "feed_audit": feed_audit,
        "expirations": final_exps,
    }
    snapshot["snapshot_id"] = _canonical_snapshot_id({
        "symbol": snapshot["symbol"],
        "source": snapshot["source"],
        "as_of": snapshot["as_of"],
        "spot": snapshot["spot"],
        "expirations": [
            {
                "expiration": e["expiration"],
                "contracts": [
                    (c["strike"], c["option_type"], c["bid"], c["ask"])
                    for c in e["contracts"]
                ],
            }
            for e in final_exps
        ],
    })
    put_cached_snapshot(snapshot)
    return snapshot


def generate_synthetic_chain(
    symbol: str = "SPX",
    regime: str = "synthetic_contango",
    seed: int = 42,
    as_of: Optional[datetime] = None,
) -> dict:
    """Deterministic multi-expiration synthetic chain (full weekly + monthly, 5-95 DTE)."""
    sym = symbol.upper().strip()
    spot, base_iv, div_yield, step = SYNTHETIC_DEFAULTS.get(sym, (100.0, 0.25, 0.01, 2.0))
    rate = DEFAULT_RISK_FREE_RATE

    reg = regime.lower().strip()
    if reg in ("synthetic_backwardation", "backwardation"):
        term_slope = -0.055
        src_label = "SYNTHETIC_BACKWARDATION"
    elif reg in ("synthetic_flat", "flat"):
        term_slope = 0.0
        src_label = "SYNTHETIC_FLAT"
    else:
        term_slope = 0.045
        src_label = "SYNTHETIC_CONTANGO"

    if as_of is None:
        # Deterministic default anchor on a regular trading day close
        base_dt = datetime(2026, 5, 1, 16, 0, tzinfo=clock.ET)
        as_of_et, market_open = clock.anchor_market_clock(base_dt)
    else:
        as_of_et, market_open = clock.anchor_market_clock(as_of)

    # Build weekly + monthly expiries in [5, 95] calendar days
    exp_dates: List[Tuple[date, str, str]] = []
    d0 = as_of_et.date()
    for cal_d in range(5, 96):
        cand = d0 + timedelta(days=cal_d)
        if clock.session_weight(cand) <= 0.0:
            continue
        # Fridays (weekly) + 3rd Friday AM for SPX + a few mid-week SPXW expiries
        if cand.weekday() == 4:
            is_third_fri = 15 <= cand.day <= 21
            if sym == "SPX" and is_third_fri:
                exp_dates.append((cand, "SPX", "AM"))
            else:
                exp_dates.append((cand, "SPXW" if sym == "SPX" else sym, "PM"))
        elif sym == "SPX" and cand.weekday() in (0, 2) and cal_d <= 35:
            exp_dates.append((cand, "SPXW", "PM"))

    rng = np.random.default_rng(seed)
    raw_exps: List[dict] = []

    for exp_d, root, stype in exp_dates:
        exp_ts = clock.expiry_timestamp_et(exp_d, root, stype)
        t_tr = clock.tau_trading(as_of_et, exp_ts)
        t_cal = clock.tau_calendar(as_of_et, exp_ts)
        if t_tr <= 1e-4 or t_cal <= 1e-4:
            continue

        fwd = spot * math.exp((rate - div_yield) * t_cal)
        atm_iv = max(0.06, base_iv + term_slope * math.exp(-t_cal * 6.0) * (-1.0 if term_slope > 0 else 1.0) + term_slope * (0.3 if term_slope > 0 else 0.0))
        if term_slope > 0:
            atm_iv = base_iv * (0.85 + 0.30 * min(t_cal / 0.25, 1.0))
        elif term_slope < 0:
            atm_iv = base_iv * (1.30 - 0.35 * min(t_cal / 0.25, 1.0))
        else:
            atm_iv = base_iv

        sigma_move = spot * atm_iv * math.sqrt(t_tr)
        k_lo = max(step, math.floor((spot - 2.6 * sigma_move) / step) * step)
        k_hi = math.ceil((spot + 2.6 * sigma_move) / step) * step
        strikes = np.arange(k_lo, k_hi + 0.5 * step, step)

        contracts: List[dict] = []
        for k_val in strikes:
            k_f = float(k_val)
            m = math.log(k_f / fwd)
            iv_k = max(0.05, atm_iv - 0.14 * m + 0.18 * m * m)
            for opt_type in ("C", "P"):
                mid_p = core_bridge.black76_batch(
                    [fwd], [k_f], [t_tr], [t_cal], rate, [iv_k], [spot], [opt_type == "C"]
                )[0][0]
                mid_f = float(mid_p)
                if mid_f < 0.05:
                    continue
                hs = max(0.05, min(0.03 * mid_f, 0.25 + 0.0002 * spot))
                bid = max(0.05, round(mid_f - hs, 2))
                ask = round(mid_f + hs, 2)
                if ask <= bid:
                    ask = round(bid + 0.05, 2)
                contracts.append({
                    "symbol": f"{root}{exp_d.strftime('%y%m%d')}{opt_type}{int(round(k_f * 1000)):08d}",
                    "streamer_symbol": f".{root}{exp_d.strftime('%y%m%d')}{opt_type}{int(k_f)}",
                    "expiration": exp_d.isoformat(),
                    "strike": k_f,
                    "option_type": opt_type,
                    "bid": bid,
                    "ask": ask,
                    "open_interest": int(rng.integers(50, 2500)),
                    "volume": int(rng.integers(10, 800)),
                })

        raw_exps.append({
            "expiration": exp_d.isoformat(),
            "root": root,
            "settlement_type": stype,
            "t_tr": t_tr,
            "t_cal": t_cal,
            "contracts": contracts,
        })

    # Synthetic 45-day daily closes matching ~0.82 * base_iv
    daily_sigma = (base_iv * 0.82) / math.sqrt(clock.TRADING_DAYS_PER_YEAR)
    rets = rng.normal(0.0, daily_sigma, size=45)
    closes = [spot * math.exp(-float(np.sum(rets)))]
    for r_i in rets:
        closes.append(closes[-1] * math.exp(float(r_i)))

    # Pre-build vol_stats after calibration; pass empty then update
    snap = build_chain_snapshot(
        symbol=sym,
        source=src_label,
        raw_spot=spot,
        raw_expirations=raw_exps,
        rate=rate,
        rate_source="synthetic_default",
        as_of_et=as_of_et,
        market_open=market_open,
        vol_stats={},
        coverage_pct=100.0,
    )
    snap["vol_stats"] = volstats.build_vol_stats(closes, snap["expirations"], source="synthetic")
    snap["snapshot_id"] = _canonical_snapshot_id({
        "symbol": snap["symbol"],
        "source": snap["source"],
        "as_of": snap["as_of"],
        "spot": snap["spot"],
        "expirations": [
            {
                "expiration": e["expiration"],
                "contracts": [
                    (c["strike"], c["option_type"], c["bid"], c["ask"])
                    for c in e["contracts"]
                ],
            }
            for e in snap["expirations"]
        ],
    })
    put_cached_snapshot(snap)
    return snap


async def collect_dxlink_quotes(
    streamer: Any,
    streamer_symbols: Sequence[str],
    hard_timeout_s: float = STREAM_HARD_TIMEOUT_S,
    idle_done_s: float = STREAM_IDLE_DONE_S,
) -> Tuple[Dict[str, Tuple[float, float]], float]:
    """Subscribe in 500-symbol chunks; enforce 90% minimum coverage gate."""
    from tastytrade.dxfeed import Quote

    expected = len(streamer_symbols)
    if expected == 0:
        return {}, 0.0

    quotes: Dict[str, Tuple[float, float]] = {}
    target_set = set(streamer_symbols)

    async def _subscribe_and_collect(syms: Sequence[str], deadline: float) -> None:
        for i in range(0, len(syms), STREAM_CHUNK_SIZE):
            if i > 0:
                await asyncio.sleep(STREAM_CHUNK_DELAY_S)
            chunk = list(syms[i : i + STREAM_CHUNK_SIZE])
            await streamer.subscribe(Quote, chunk)

        last_rx = time.monotonic()
        it = streamer.listen(Quote).__aiter__()
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            try:
                q = await asyncio.wait_for(it.__anext__(), timeout=min(idle_done_s, rem))
            except (asyncio.TimeoutError, StopAsyncIteration):
                break
            sym = getattr(q, "event_symbol", None)
            if sym in target_set:
                bid = float(getattr(q, "bid_price", 0.0) or 0.0)
                ask = float(getattr(q, "ask_price", 0.0) or 0.0)
                if math.isfinite(bid) and math.isfinite(ask) and ask > 0.0:
                    quotes[sym] = (bid, ask)
                    last_rx = time.monotonic()
            cov = 100.0 * len(quotes) / expected
            now = time.monotonic()
            if len(quotes) >= expected:
                break
            if cov >= TARGET_COVERAGE_PCT and (now - last_rx) >= idle_done_s:
                break
            if now >= deadline:
                break

    deadline1 = time.monotonic() + hard_timeout_s
    await _subscribe_and_collect(streamer_symbols, deadline1)

    missing = [s for s in streamer_symbols if s not in quotes]
    if missing and (100.0 * len(quotes) / expected) < TARGET_COVERAGE_PCT:
        deadline2 = time.monotonic() + min(8.0, hard_timeout_s * 0.35)
        await _subscribe_and_collect(missing, deadline2)

    coverage_pct = 100.0 * len(quotes) / expected
    if coverage_pct < MIN_COVERAGE_PCT:
        raise SnapshotIncomplete(coverage_pct, len(quotes), expected)

    return quotes, coverage_pct


async def fetch_live_tastytrade_chain(
    symbol: str,
    min_dte: int = DTE_MIN,
    max_dte: int = DTE_MAX,
    client_secret: Optional[str] = None,
    refresh_token: Optional[str] = None,
    rate: float = DEFAULT_RISK_FREE_RATE,
) -> dict:
    """Fetch full-matrix live option chain + daily candles via Tastytrade DXLink."""
    from tastytrade import DXLinkStreamer, Session
    from tastytrade.dxfeed import Candle, Quote
    from tastytrade.instruments import get_option_chain

    c_secret = client_secret or os.environ.get("TT_CLIENT_SECRET", "")
    r_token = refresh_token or os.environ.get("TT_REFRESH_TOKEN", "")
    if not c_secret or not r_token:
        raise ValueError("Missing Tastytrade credentials (TT_CLIENT_SECRET / TT_REFRESH_TOKEN)")

    sym = symbol.upper().strip()
    as_of_et, market_open = clock.anchor_market_clock()
    sess = Session(c_secret, r_token)
    if inspect.iscoroutinefunction(get_option_chain):
        chain_map = await get_option_chain(sess, sym)
    else:
        chain_map = await asyncio.to_thread(get_option_chain, sess, sym)
        if inspect.isawaitable(chain_map):
            chain_map = await chain_map

    # Filter expirations in [min_dte, max_dte] calendar days
    d0 = as_of_et.date()
    eligible: List[Tuple[date, list]] = []
    for exp_d, opts in sorted(chain_map.items()):
        cal_dte = (exp_d - d0).days
        if max(DTE_MIN, min_dte) <= cal_dte <= min(DTE_MAX, max_dte):
            eligible.append((exp_d, list(opts)))

    if not eligible:
        raise ValueError(f"No expirations found in [{min_dte}, {max_dte}] DTE for {sym}")

    async with DXLinkStreamer(sess) as streamer:
        # 1. Spot quote
        await streamer.subscribe(Quote, [sym])
        raw_spot = 0.0
        t_spot_end = time.monotonic() + 5.0
        async for q in streamer.listen(Quote):
            if getattr(q, "event_symbol", "") == sym:
                b = float(getattr(q, "bid_price", 0.0) or 0.0)
                a = float(getattr(q, "ask_price", 0.0) or 0.0)
                if b > 0.0 and a >= b:
                    raw_spot = 0.5 * (b + a)
                    break
            if time.monotonic() > t_spot_end:
                break
        if raw_spot <= 0.0:
            raise ValueError(f"Could not obtain live spot quote for {sym}")

        # 2. Vectorized first-pass strike filter using approximate delta [0.04, 0.88]
        cand_opts: List[Tuple[date, Any, str, Any, float, float, float, bool]] = []
        cand_f: List[float] = []
        cand_k: List[float] = []
        cand_ttr: List[float] = []
        cand_tcal: List[float] = []
        cand_iv: List[float] = []
        cand_s: List[float] = []
        cand_call: List[bool] = []

        for exp_d, opts in eligible:
            if not opts:
                continue
            first_opt = opts[0]
            root0 = getattr(first_opt, "root_symbol", sym) or sym
            stype0 = getattr(first_opt, "settlement_type", None)
            exp_ts0 = clock.expiry_timestamp_et(exp_d, root0, stype0)
            t_tr0 = clock.tau_trading(as_of_et, exp_ts0)
            t_cal0 = clock.tau_calendar(as_of_et, exp_ts0)
            if t_tr0 <= 1e-4:
                continue
            fwd0 = raw_spot * math.exp(rate * t_cal0)
            for opt in opts:
                k_f = float(opt.strike_price)
                is_call = str(opt.option_type).upper().startswith("C")
                cand_opts.append((exp_d, opt, root0, stype0, t_tr0, t_cal0, k_f, is_call))
                cand_f.append(fwd0)
                cand_k.append(k_f)
                cand_ttr.append(t_tr0)
                cand_tcal.append(t_cal0)
                cand_iv.append(0.22)
                cand_s.append(raw_spot)
                cand_call.append(is_call)

        streamer_syms: List[str] = []
        meta_by_sym: Dict[str, dict] = {}
        if cand_opts:
            approx_dfs = core_bridge.black76_batch(
                cand_f, cand_k, cand_ttr, cand_tcal, rate, cand_iv, cand_s, cand_call
            )[1]
            for (exp_d, opt, root, stype, t_tr, t_cal, k_f, is_call), approx_df in zip(
                cand_opts, approx_dfs
            ):
                if 0.04 <= abs(float(approx_df)) <= 0.88:
                    ssym = opt.streamer_symbol
                    streamer_syms.append(ssym)
                    meta_by_sym[ssym] = {
                        "symbol": opt.symbol,
                        "streamer_symbol": ssym,
                        "expiration": exp_d.isoformat(),
                        "root": root,
                        "settlement_type": stype,
                        "t_tr": t_tr,
                        "t_cal": t_cal,
                        "strike": k_f,
                        "option_type": "C" if is_call else "P",
                        "open_interest": getattr(opt, "open_interest", None),
                    }

        quotes, coverage_pct = await collect_dxlink_quotes(streamer, streamer_syms)

        # 3. Daily candles for VolStats in same session
        dxlink_closes: List[Tuple[str, float]] = []
        try:
            candle_sym = f"{sym}{{=d}}"
            from_time = as_of_et - timedelta(days=70)
            await streamer.subscribe_candle([candle_sym], "1d", from_time)
            t_c_end = time.monotonic() + 3.0
            seen_dates: Dict[str, float] = {}
            c_it = streamer.listen(Candle).__aiter__()
            while True:
                rem = t_c_end - time.monotonic()
                if rem <= 0.0:
                    break
                try:
                    cd = await asyncio.wait_for(c_it.__anext__(), timeout=min(1.0, rem))
                except (asyncio.TimeoutError, StopAsyncIteration):
                    break
                if getattr(cd, "event_symbol", "") == candle_sym:
                    c_px = float(getattr(cd, "close", 0.0) or 0.0)
                    c_ts = getattr(cd, "time", None)
                    if c_px > 0.0 and c_ts is not None:
                        d_iso = datetime.fromtimestamp(c_ts / 1000.0, tz=clock.ET).date().isoformat()
                        seen_dates[d_iso] = c_px
            dxlink_closes = sorted(seen_dates.items())
        except Exception:
            dxlink_closes = []

    by_exp: Dict[str, dict] = {}
    for ssym, (bid, ask) in quotes.items():
        m = meta_by_sym[ssym]
        exp_iso = m["expiration"]
        if exp_iso not in by_exp:
            by_exp[exp_iso] = {
                "expiration": exp_iso,
                "root": m["root"],
                "settlement_type": m["settlement_type"],
                "t_tr": m["t_tr"],
                "t_cal": m["t_cal"],
                "contracts": [],
            }
        by_exp[exp_iso]["contracts"].append({
            "symbol": m["symbol"],
            "streamer_symbol": ssym,
            "expiration": exp_iso,
            "strike": m["strike"],
            "option_type": m["option_type"],
            "bid": bid,
            "ask": ask,
            "open_interest": m["open_interest"],
        })

    snap = build_chain_snapshot(
        symbol=sym,
        source="LIVE",
        raw_spot=raw_spot,
        raw_expirations=list(by_exp.values()),
        rate=rate,
        rate_source="default_treasury",
        as_of_et=as_of_et,
        market_open=market_open,
        vol_stats={},
        coverage_pct=coverage_pct,
        expected_meta=meta_by_sym,
        received_syms=list(quotes.keys()),
    )
    snap["vol_stats"] = await volstats.compute_vol_stats(
        sym, snap["expirations"], as_of_et, dxlink_closes=dxlink_closes, market_open=market_open
    )
    put_cached_snapshot(snap)
    return snap
