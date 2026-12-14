"""Live Tastytrade OAuth2/DXLink Feed + Synthetic Multi-Expiration Chain Generator.

Implements:
  1. No ±2% Strike Wall (full ±span coverage with inner ±2% kept dense and outer strided).
  2. Closed-Market Spot Anchor (put-call parity front forward implied spot + weekend 16:00 ET DTE anchor).
  3. Crossed / zero-ask quote rejection and exact Black-76 IV calibration.
"""
from __future__ import annotations

import asyncio
import math
import os
from datetime import date, datetime, time, timedelta
from typing import Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from backend.pricing import (
    black76_greeks,
    black76_price,
    detect_discrete_dividends_and_carry,
    extract_expiration_forward,
    solve_black76_iv,
)

ET_TZ = ZoneInfo("America/New_York")
INDEX_SYMBOLS = {"SPX", "XSP", "NDX", "RUT", "VIX", "DJX", "OEX"}
DEFAULT_RISK_FREE_RATE = 0.045

SYNTHETIC_DEFAULTS: Dict[str, Tuple[float, float, float, float]] = {
    # symbol: (spot, base_iv, div_yield, strike_step_inner)
    "SPX": (5850.0, 0.165, 0.013, 15.0),
    "XSP": (585.0, 0.165, 0.013, 2.0),
    "SPY": (585.0, 0.165, 0.013, 2.0),
    "QQQ": (505.0, 0.215, 0.006, 2.0),
    "IWM": (220.0, 0.225, 0.012, 1.0),
    "NVDA": (135.0, 0.440, 0.0003, 1.0),
    "NDX": (20800.0, 0.215, 0.006, 50.0),
}


def get_market_clock(now_utc: Optional[datetime] = None) -> Tuple[datetime, bool, str]:
    """Return (reference_time_et, market_open, status_label).

    On weekends, anchors reference time to last Friday 16:00 ET so DTEs are deterministic.
    """
    now_et = (now_utc or datetime.now(ET_TZ)).astimezone(ET_TZ)
    wd = now_et.weekday()  # 0=Mon .. 6=Sun
    t_now = now_et.time()
    market_open = (wd < 5) and (time(9, 30) <= t_now < time(16, 0))
    if wd >= 5:
        days_back = wd - 4
        ref_date = (now_et - timedelta(days=days_back)).date()
        ref_et = datetime.combine(ref_date, time(16, 0), tzinfo=ET_TZ)
        return ref_et, False, f"Weekend (anchored to {ref_date.isoformat()} 16:00 ET)"
    return now_et, market_open, ("Market Open" if market_open else "After-Hours / Closed")


def compute_dte(exp_date: date, ref_et: datetime) -> float:
    """Exact calendar DTE to 16:00 ET expiration."""
    exp_dt = datetime.combine(exp_date, time(16, 0), tzinfo=ET_TZ)
    return max((exp_dt - ref_et).total_seconds() / 86400.0, 1.0 / 1440.0)


def filter_and_stride_strikes(
    strikes: Sequence[float],
    spot: float,
    dte: float,
    target_outer_per_side: int = 12,
) -> List[float]:
    """Mandatory Feed Fix #1: No ±2% Strike Wall.

    Span = ±max(0.06 * spot, 2.5 * spot * 0.22 * sqrt(dte / 365)).
    Keep EVERY strike inside ±2% of spot, and stride strikes outside ±2% so ~50-60 contracts/exp
    cleanly cover 10Δ-90Δ without dropping wings or overloading DXLink.
    """
    span = max(0.06 * spot, 2.5 * spot * 0.22 * math.sqrt(max(dte, 1.0) / 365.0))
    lo, hi = spot - span, spot + span
    in_span = sorted({float(k) for k in strikes if lo <= float(k) <= hi})
    inner_lo, inner_hi = spot * 0.98, spot * 1.02

    left_outer = [k for k in in_span if k < inner_lo]
    inner = [k for k in in_span if inner_lo <= k <= inner_hi]
    right_outer = [k for k in in_span if k > inner_hi]

    def _stride(arr: List[float], target: int, keep_right_edge: bool) -> List[float]:
        if len(arr) <= target:
            return arr
        step = max(1, math.ceil(len(arr) / target))
        picked = arr[::step]
        if keep_right_edge and arr[-1] not in picked:
            picked.append(arr[-1])
        elif not keep_right_edge and arr[0] not in picked:
            picked.insert(0, arr[0])
        return sorted(set(picked))

    return _stride(left_outer, target_outer_per_side, False) + inner + _stride(right_outer, target_outer_per_side, True)


def _calibrate_chain_snapshot(
    symbol: str,
    source: str,
    raw_spot: float,
    raw_expirations: List[dict],
    r: float,
    ref_et: datetime,
    market_open: bool,
    clock_label: str,
) -> dict:
    """Apply quote filtering, forward extraction, spot anchor, dividend detection, and exact Black-76 IV."""
    # Step 1: Reject crossed (bid > ask) or zero-ask quotes, build clean expiration list
    exps_clean: List[dict] = []
    for e in sorted(raw_expirations, key=lambda x: x["dte"]):
        valid = []
        for c in e["contracts"]:
            bid = float(c["bid"])
            ask = float(c["ask"])
            if math.isnan(bid) or math.isnan(ask) or ask <= 0.0 or bid < 0.0 or bid > ask:
                continue
            mid = 0.5 * (bid + ask)
            if mid <= 0.0:
                continue
            c_copy = dict(c)
            c_copy["bid"] = round(bid, 4)
            c_copy["ask"] = round(ask, 4)
            c_copy["mid"] = round(mid, 4)
            valid.append(c_copy)
        if len(valid) < 4:
            continue
        t_years = max(float(e["dte"]), 1.0 / 1440.0) / 365.0
        fwd = extract_expiration_forward(valid, raw_spot, t_years, r)
        exps_clean.append({
            "expiration": e["expiration"],
            "dte": float(e["dte"]),
            "t_years": t_years,
            "forward": fwd,
            "contracts": valid,
        })

    if not exps_clean:
        raise ValueError(f"No valid option contracts available for {symbol}")

    # Step 2: Mandatory Feed Fix #2 — Closed-Market Spot Anchor
    front = exps_clean[0]
    s_imp = front["forward"] * math.exp(-r * front["t_years"])
    rel_diff = abs(raw_spot - s_imp) / max(s_imp, 1e-6)
    spot_anchored = False
    anchor_reason: Optional[str] = None
    effective_spot = raw_spot
    if (not market_open) or (rel_diff > 0.0025):
        # Only anchor in LIVE mode or when drift > 0.25%
        if source == "LIVE" or rel_diff > 0.0025:
            effective_spot = s_imp
            spot_anchored = True
            if not market_open:
                anchor_reason = f"{clock_label}: anchored spot {raw_spot:.2f} → parity {s_imp:.2f}"
            else:
                anchor_reason = f"Parity drift {rel_diff * 100:.2f}% > 0.25%: anchored {raw_spot:.2f} → {s_imp:.2f}"

    # Re-extract forwards around effective_spot for clean ATM centering
    for e in exps_clean:
        e["forward"] = extract_expiration_forward(e["contracts"], effective_spot, e["t_years"], r)

    # Step 3: Discrete dividend detection + clamped residual carry
    discrete_divs, carry_rate = detect_discrete_dividends_and_carry(exps_clean, effective_spot, r)

    # Step 4: Exact Black-76 IV solve + ATM IV + T+0 analytical Greeks per contract
    for e in exps_clean:
        F_e = e["forward"]
        T_e = e["t_years"]
        dte_e = e["dte"]
        for c in e["contracts"]:
            iv_exact = solve_black76_iv(
                c["mid"], F_e, float(c["strike"]), T_e, r, c["option_type"], fallback_iv=c.get("iv", 0.20)
            )
            g = black76_greeks(F_e, effective_spot, float(c["strike"]), T_e, dte_e, r, iv_exact, c["option_type"])
            c["iv"] = float(iv_exact)
            c["forward"] = float(F_e)
            c["dte"] = float(dte_e)
            c["expiration"] = e["expiration"]
            c["delta"] = round(g.delta, 5)
            c["gamma"] = round(g.gamma, 6)
            c["theta"] = round(g.theta_day, 5)
            c["vega"] = round(g.vega, 5)
            c["weighted_vega"] = round(g.weighted_vega, 5)
            c["volga"] = round(g.volga, 5)

        # Compute clean ATM IV for this expiration (median IV of 2 closest strikes to F_e)
        atm_sorted = sorted(e["contracts"], key=lambda x: abs(float(x["strike"]) - F_e))
        atm_ivs = [c["iv"] for c in atm_sorted[:4] if 0.02 < c["iv"] < 3.0]
        exp_atm_iv = float(sum(atm_ivs) / len(atm_ivs)) if atm_ivs else 0.20
        e["atm_iv"] = float(exp_atm_iv)
        e["forward"] = float(F_e)
        e["dte"] = float(dte_e)
        for c in e["contracts"]:
            c["exp_atm_iv"] = e["atm_iv"]

    return {
        "symbol": symbol.upper(),
        "source": source,
        "raw_spot": round(raw_spot, 2),
        "effective_spot": round(effective_spot, 2),
        "spot_anchored": spot_anchored,
        "anchor_reason": anchor_reason,
        "market_open": market_open,
        "as_of_et": ref_et.strftime("%Y-%m-%d %H:%M ET"),
        "risk_free_rate": r,
        "carry_rate": round(carry_rate, 6),
        "discrete_dividends": discrete_divs,
        "expirations": exps_clean,
    }


def build_custom_synthetic_chain(
    symbol: str,
    spot: float,
    exp_specs: Sequence[Tuple[float, float]],
    r: float = DEFAULT_RISK_FREE_RATE,
    div_yield: float = 0.013,
    skew_slope: float = -0.35,
    skew_curve: float = 0.40,
    spread_bps: float = 0.008,
    source: str = "SYNTHETIC_CONTANGO",
    strike_step: Optional[float] = None,
) -> dict:
    """Build a clean deterministic synthetic option chain for any (dte, atm_iv) term structure."""
    ref_et, market_open, clock_label = get_market_clock()
    base_step = strike_step or (15.0 if spot >= 3000 else (5.0 if spot >= 1000 else (2.0 if spot >= 300 else 1.0)))
    raw_exps: List[dict] = []

    for dte, atm_iv in sorted(exp_specs, key=lambda x: x[0]):
        T = max(dte, 1.0 / 1440.0) / 365.0
        exp_date = (ref_et + timedelta(days=int(round(dte)))).date()
        F_e = spot * math.exp((r - div_yield) * T)
        span = max(0.06 * spot, 2.5 * spot * 0.22 * math.sqrt(max(dte, 1.0) / 365.0))
        lo = math.floor((spot - span) / base_step) * base_step
        hi = math.ceil((spot + span) / base_step) * base_step
        all_strikes = []
        k = lo
        while k <= hi + 1e-9:
            if k > 0:
                all_strikes.append(round(k, 2))
            k += base_step
        strikes = filter_and_stride_strikes(all_strikes, spot, dte, target_outer_per_side=12)

        contracts: List[dict] = []
        sqrt_t = math.sqrt(T)
        for K in strikes:
            moneyness = math.log(K / F_e) / max(atm_iv * sqrt_t, 0.02)
            # Clamp skew wings smoothly so no butterfly arbitrage
            m_clamped = max(-3.0, min(3.0, moneyness))
            iv_k = atm_iv * (1.0 + skew_slope * 0.16 * m_clamped + skew_curve * 0.028 * m_clamped * m_clamped)
            iv_k = max(0.05, min(1.80, iv_k))
            for opt_type in ("C", "P"):
                mid = black76_price(F_e, K, T, r, iv_k, opt_type)
                if mid < 0.05:
                    continue
                # Tight realistic spreads for liquid index/ETF options
                min_tick = 0.10 if spot >= 2000 else 0.02
                half_sp = max(0.5 * min_tick, 0.5 * spread_bps * mid + 0.03 * abs(m_clamped) * min_tick)
                half_sp = min(half_sp, mid * 0.20)
                bid = max(0.01, mid - half_sp)
                ask = mid + half_sp
                mid_final = 0.5 * (bid + ask)
                sym_code = f"{symbol.upper()}_{exp_date.strftime('%y%m%d')}{opt_type}{int(round(K * 1000)):08d}"
                contracts.append({
                    "symbol": sym_code,
                    "streamer_symbol": f".{sym_code}",
                    "expiration": exp_date.isoformat(),
                    "dte": float(dte),
                    "strike": float(K),
                    "option_type": opt_type,
                    "bid": bid,
                    "ask": ask,
                    "mid": mid_final,
                    "iv": iv_k,
                    "open_interest": int(max(150, 4500 * math.exp(-0.4 * m_clamped * m_clamped))),
                    "volume": int(max(40, 1800 * math.exp(-0.5 * m_clamped * m_clamped))),
                    "multiplier": 100,
                })
        raw_exps.append({
            "expiration": exp_date.isoformat(),
            "dte": float(dte),
            "contracts": contracts,
        })

    return _calibrate_chain_snapshot(
        symbol=symbol,
        source=source,
        raw_spot=spot,
        raw_expirations=raw_exps,
        r=r,
        ref_et=ref_et,
        market_open=True,  # synthetic spot is exact parity
        clock_label=clock_label,
    )


def generate_synthetic_chain(
    symbol: str = "SPX",
    regime: str = "contango",
    min_dte: int = 7,
    max_dte: int = 45,
    r: float = DEFAULT_RISK_FREE_RATE,
) -> dict:
    """Generate a realistic multi-expiration synthetic chain (Normal Contango or Backwardation)."""
    sym = symbol.upper()
    spot, base_iv, div_y, step = SYNTHETIC_DEFAULTS.get(sym, (500.0, 0.24, 0.008, 2.5))
    candidate_dtes = [5, 7, 10, 14, 17, 21, 28, 35, 42, 49, 56, 63]
    dtes = [d for d in candidate_dtes if min_dte <= d <= max_dte]
    if len(dtes) < 3:
        lo = max(3, min_dte)
        hi = max(lo + 14, max_dte)
        dtes = sorted({lo, lo + (hi - lo) // 3, lo + 2 * (hi - lo) // 3, hi})

    exp_specs: List[Tuple[float, float]] = []
    for d in dtes:
        t_norm = min(max((d - 7.0) / 35.0, 0.0), 1.5)
        if regime.lower().startswith("back"):
            # Backwardation: elevated front vol decaying smoothly with DTE
            iv = base_iv * (1.55 - 0.42 * (1.0 - math.exp(-1.5 * t_norm)))
            source = "SYNTHETIC_BACKWARDATION"
        else:
            # Normal contango: modest upward-sloping term structure
            iv = base_iv * (0.88 + 0.24 * (1.0 - math.exp(-1.3 * t_norm)))
            source = "SYNTHETIC_CONTANGO"
        exp_specs.append((float(d), round(iv, 5)))

    return build_custom_synthetic_chain(
        symbol=sym,
        spot=spot,
        exp_specs=exp_specs,
        r=r,
        div_yield=div_y,
        skew_slope=-0.38 if sym in INDEX_SYMBOLS or sym in {"SPY", "QQQ", "IWM"} else -0.22,
        skew_curve=0.40,
        spread_bps=0.007 if sym in {"SPX", "SPY", "QQQ", "XSP"} else 0.012,
        source=source,
        strike_step=step,
    )


async def fetch_live_tastytrade_chain(
    symbol: str,
    min_dte: int = 7,
    max_dte: int = 45,
    client_secret: Optional[str] = None,
    refresh_token: Optional[str] = None,
    r: float = DEFAULT_RISK_FREE_RATE,
    stream_timeout_sec: float = 3.5,
) -> dict:
    """Fetch live option chain from Tastytrade OAuth2 + DXLinkStreamer (Quote, Greeks, Summary).

    Reads credentials from args or TT_CLIENT_SECRET / TT_REFRESH_TOKEN env vars (never writes to disk).
    """
    from tastytrade import DXLinkStreamer, Session
    from tastytrade.dxfeed import Greeks, Quote, Summary
    from tastytrade.instruments import get_option_chain
    from tastytrade.market_data import get_market_data
    from tastytrade.order import InstrumentType

    secret = (client_secret or os.environ.get("TT_CLIENT_SECRET", "")).strip()
    token = (refresh_token or os.environ.get("TT_REFRESH_TOKEN", "")).strip()
    if not secret or not token:
        raise ValueError(
            "Missing Tastytrade OAuth credentials. Set TT_CLIENT_SECRET & TT_REFRESH_TOKEN env vars "
            "or enter session-only credentials in the Live Tastytrade panel."
        )

    sym = symbol.upper().strip()
    ref_et, market_open, clock_label = get_market_clock()
    session = Session(provider_secret=secret, refresh_token=token)

    # 1. Fetch live underlying spot
    inst_type = InstrumentType.INDEX if sym in INDEX_SYMBOLS else InstrumentType.EQUITY
    raw_spot = 0.0
    try:
        md = await get_market_data(session, sym, inst_type)
        for field in ("mark", "last", "mid", "close", "prev_close"):
            val = getattr(md, field, None)
            if val is not None and float(val) > 0:
                raw_spot = float(val)
                break
    except Exception:
        raw_spot = 0.0

    # 2. Fetch full option chain metadata
    chain_map = await get_option_chain(session, sym)
    if not chain_map:
        raise ValueError(f"Tastytrade returned empty option chain for {sym}")

    # Filter expirations within [min_dte, max_dte]
    exp_candidates: List[Tuple[date, float, list]] = []
    for exp_date, opts in sorted(chain_map.items()):
        dte = compute_dte(exp_date, ref_et)
        if min_dte - 0.5 <= dte <= max_dte + 0.5:
            exp_candidates.append((exp_date, dte, opts))

    if not exp_candidates:
        raise ValueError(f"No expirations found for {sym} in {min_dte}..{max_dte} DTE")

    # If daily expirations create > 12 slices (e.g. SPX), keep Fridays + evenly spaced slices (<= 10)
    if len(exp_candidates) > 10:
        fridays = [x for x in exp_candidates if x[0].weekday() == 4]
        picked = list(fridays)
        if exp_candidates[0] not in picked:
            picked.insert(0, exp_candidates[0])
        if exp_candidates[-1] not in picked:
            picked.append(exp_candidates[-1])
        picked.sort(key=lambda x: x[0])
        if len(picked) > 10:
            idxs = [round(i * (len(picked) - 1) / 9) for i in range(10)]
            picked = [picked[i] for i in sorted(set(idxs))]
        exp_candidates = picked

    # Fallback spot estimate from median strike if market_data failed
    if raw_spot <= 0.0:
        all_k = sorted(float(o.strike_price) for o in exp_candidates[0][2])
        raw_spot = all_k[len(all_k) // 2]

    # 3. Apply Mandatory Feed Fix #1 (No ±2% Strike Wall) per expiration
    selected_opts: List[Tuple[date, float, object]] = []
    streamer_symbols: List[str] = []
    for exp_date, dte, opts in exp_candidates:
        avail_strikes = [float(o.strike_price) for o in opts if getattr(o, "active", True)]
        chosen_strikes = set(filter_and_stride_strikes(avail_strikes, raw_spot, dte, target_outer_per_side=12))
        for o in opts:
            if not getattr(o, "active", True):
                continue
            if float(o.strike_price) in chosen_strikes and o.streamer_symbol:
                selected_opts.append((exp_date, dte, o))
                streamer_symbols.append(o.streamer_symbol)

    if not streamer_symbols:
        raise ValueError(f"No active streamer contracts selected for {sym}")

    # 4. Stream Quote, Greeks, Summary via DXLinkStreamer
    quotes: Dict[str, Quote] = {}
    greeks_map: Dict[str, Greeks] = {}
    summaries: Dict[str, Summary] = {}

    async with DXLinkStreamer(session) as streamer:
        await streamer.subscribe(Quote, streamer_symbols)
        await streamer.subscribe(Greeks, streamer_symbols)
        await streamer.subscribe(Summary, streamer_symbols)

        async def _collect(event_cls, store: dict):
            async for ev in streamer.listen(event_cls):
                store[ev.event_symbol] = ev
                if event_cls is Quote and len(quotes) >= int(0.92 * len(streamer_symbols)):
                    break

        tasks = [
            asyncio.create_task(_collect(Quote, quotes)),
            asyncio.create_task(_collect(Greeks, greeks_map)),
            asyncio.create_task(_collect(Summary, summaries)),
        ]
        try:
            await asyncio.wait(tasks, timeout=stream_timeout_sec, return_when=asyncio.ALL_COMPLETED)
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    # 5. Assemble raw expiration slices
    by_exp: Dict[str, dict] = {}
    for exp_date, dte, o in selected_opts:
        ss = o.streamer_symbol
        q = quotes.get(ss)
        if q is None or q.bid_price is None or q.ask_price is None:
            continue
        bid = float(q.bid_price)
        ask = float(q.ask_price)
        if math.isnan(bid) or math.isnan(ask) or ask <= 0.0 or bid < 0.0 or bid > ask:
            continue
        g = greeks_map.get(ss)
        s_ev = summaries.get(ss)
        opt_type = "C" if str(o.option_type).upper().endswith("C") or str(o.option_type).upper() == "CALL" else "P"
        exp_key = exp_date.isoformat()
        if exp_key not in by_exp:
            by_exp[exp_key] = {"expiration": exp_key, "dte": dte, "contracts": []}
        by_exp[exp_key]["contracts"].append({
            "symbol": o.symbol,
            "streamer_symbol": ss,
            "expiration": exp_key,
            "dte": dte,
            "strike": float(o.strike_price),
            "option_type": opt_type,
            "bid": bid,
            "ask": ask,
            "mid": 0.5 * (bid + ask),
            "iv": float(g.volatility) if (g and g.volatility and not math.isnan(float(g.volatility))) else 0.20,
            "open_interest": int(s_ev.open_interest) if (s_ev and s_ev.open_interest is not None) else 0,
            "volume": int(s_ev.prev_day_volume) if (s_ev and s_ev.prev_day_volume is not None) else 0,
            "multiplier": int(getattr(o, "shares_per_contract", 100) or 100),
        })

    return _calibrate_chain_snapshot(
        symbol=sym,
        source="LIVE",
        raw_spot=raw_spot,
        raw_expirations=list(by_exp.values()),
        r=r,
        ref_et=ref_et,
        market_open=market_open,
        clock_label=clock_label,
    )
