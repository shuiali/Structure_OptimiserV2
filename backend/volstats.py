"""Realized Volatility (HV10/20/30), Variance-Interpolated ATM IV, and RV/IV Ratio."""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np

from backend import clock

CACHE_DIR = Path.home() / ".cache" / "spx_architect"
YAHOO_MAP = {
    "SPX": "^GSPC",
    "NDX": "^NDX",
    "RUT": "^RUT",
    "VIX": "^VIX",
    "DJX": "^DJI",
    "OEX": "^OEX",
}


def compute_hv_from_closes(closes: Sequence[float]) -> Dict[int, Optional[float]]:
    """Compute annualized sample log-return HV_n = sqrt(252 * var(r, ddof=1)) for n in (10, 20, 30)."""
    arr = np.asarray([float(c) for c in closes if c is not None and float(c) > 0.0], dtype=np.float64)
    out: Dict[int, Optional[float]] = {10: None, 20: None, 30: None}
    if len(arr) < 2:
        return out
    log_rets = np.diff(np.log(arr))
    for n in (10, 20, 30):
        if len(log_rets) >= n:
            sub = log_rets[-n:]
            var = float(np.var(sub, ddof=1))
            out[n] = math.sqrt(clock.TRADING_DAYS_PER_YEAR * max(var, 0.0))
    return out


def interpolate_iv_at_cal_days(
    expirations: Sequence[dict],
    target_cal_days: float,
) -> Optional[float]:
    """Variance-interpolated trading-time ATM IV at a target calendar-day horizon."""
    pts: List[Tuple[float, float]] = []
    for e in expirations:
        t_tr = float(e.get("t_tr", 0.0))
        t_cal_days = float(e.get("t_cal", 0.0)) * clock.CALENDAR_DAYS_PER_YEAR
        atm_iv = float(e.get("atm_iv", 0.0))
        if t_tr > 0.0 and t_cal_days > 0.0 and atm_iv > 0.0:
            pts.append((t_cal_days, atm_iv * atm_iv * t_tr))

    if not pts:
        return None
    pts.sort(key=lambda x: x[0])
    # Deduplicate same calendar day by taking mean variance
    xs = [p[0] for p in pts]
    vs = [p[1] for p in pts]

    if target_cal_days <= xs[0]:
        t_tr_0 = float(expirations[0].get("t_tr", target_cal_days / clock.CALENDAR_DAYS_PER_YEAR))
        return math.sqrt(max(vs[0] / max(t_tr_0, 1e-6), 0.0))
    if target_cal_days >= xs[-1]:
        # Extrapolate using last point's IV
        last_e = max(expirations, key=lambda e: float(e.get("t_cal", 0.0)))
        return float(last_e.get("atm_iv", 0.20))

    v_interp = float(np.interp(target_cal_days, xs, vs))
    # Approximate trading time at target_cal_days via linear interp of t_tr vs cal_days
    tr_pts = sorted(
        (float(e.get("t_cal", 0.0)) * clock.CALENDAR_DAYS_PER_YEAR, float(e.get("t_tr", 0.0)))
        for e in expirations
        if float(e.get("t_tr", 0.0)) > 0.0
    )
    t_tr_q = float(np.interp(target_cal_days, [p[0] for p in tr_pts], [p[1] for p in tr_pts]))
    return math.sqrt(max(v_interp / max(t_tr_q, 1e-6), 0.0))


def _cache_path(symbol: str) -> Path:
    safe = symbol.upper().replace("^", "_").replace("/", "_")
    return CACHE_DIR / f"closes_{safe}.json"


def save_closes_cache(symbol: str, records: List[Tuple[str, float]], as_of: datetime) -> None:
    """Persist daily close series to ~/.cache/spx_architect/closes_<SYM>.json."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "symbol": symbol.upper(),
        "updated_at": as_of.isoformat(),
        "records": [{"date": d, "close": float(c)} for d, c in records],
    }
    _cache_path(symbol).write_text(json.dumps(payload), encoding="utf-8")


def load_fresh_closes_cache(
    symbol: str,
    as_of: datetime,
    cache_dir: Optional[Path] = None,
) -> Optional[List[float]]:
    """Load disk cache if <= 1 trading day old per backend/clock.py."""
    path = (cache_dir / f"closes_{symbol.upper()}.json") if cache_dir else _cache_path(symbol)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        updated_str = data.get("updated_at")
        records = data.get("records", [])
        if not updated_str or not records:
            return None
        updated_dt = datetime.fromisoformat(updated_str)
        age_td = clock.trading_days_between(updated_dt, as_of)
        if age_td > 1.0 + 1e-6:
            return None
        return [float(r["close"]) for r in records if r.get("close") is not None]
    except Exception:
        return None


async def fetch_yahoo_closes(symbol: str, days: int = 60) -> Optional[List[Tuple[str, float]]]:
    """Tier-3 fallback: Yahoo Finance daily chart via httpx."""
    ticker = YAHOO_MAP.get(symbol.upper(), symbol.upper())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": f"{max(days, 60)}d", "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            resp = await client.get(url, params=params, headers=headers)
            if resp.status_code != 200:
                return None
            j = resp.json()
        res = j["chart"]["result"][0]
        ts_list = res["timestamp"]
        closes = res["indicators"]["quote"][0]["close"]
        out: List[Tuple[str, float]] = []
        for ts, c in zip(ts_list, closes):
            if c is not None and float(c) > 0.0:
                d_str = datetime.fromtimestamp(int(ts), tz=clock.ET).date().isoformat()
                out.append((d_str, float(c)))
        return out if out else None
    except Exception:
        return None


def build_vol_stats(
    closes: Optional[Sequence[float]],
    expirations: Sequence[dict],
    source: str,
    reason: Optional[str] = None,
) -> dict:
    """Assemble vol_stats contract dict (HV10/20/30, IV14/30/45, RV/IV, headline_rv_iv)."""
    hv = compute_hv_from_closes(closes or [])
    iv14 = interpolate_iv_at_cal_days(expirations, 14.0)
    iv30 = interpolate_iv_at_cal_days(expirations, 30.0)
    iv45 = interpolate_iv_at_cal_days(expirations, 45.0)

    def _ratio(h_val: Optional[float], i_val: Optional[float]) -> Optional[float]:
        if h_val is None or i_val is None or i_val <= 1e-6:
            return None
        return round(h_val / i_val, 4)

    rv_iv = {
        "10": _ratio(hv[10], iv14),
        "20": _ratio(hv[20], iv30),
        "30": _ratio(hv[30], iv45),
    }
    return {
        "hv": {str(k): (round(v, 6) if v is not None else None) for k, v in hv.items()},
        "iv_interp": {
            "14": round(iv14, 6) if iv14 is not None else None,
            "30": round(iv30, 6) if iv30 is not None else None,
            "45": round(iv45, 6) if iv45 is not None else None,
        },
        "rv_iv": rv_iv,
        "headline_rv_iv": rv_iv["20"],
        "source": source,
        "rv_reason": reason,
    }


async def compute_vol_stats(
    symbol: str,
    expirations: Sequence[dict],
    as_of: datetime,
    dxlink_closes: Optional[List[Tuple[str, float]]] = None,
    market_open: bool = False,
    cache_dir: Optional[Path] = None,
) -> dict:
    """3-tier daily close fetch -> HV10/20/30 + variance-interpolated IV -> RV/IV."""
    # Tier 1: DXLink candles (drop today's partial candle if market open)
    if dxlink_closes:
        today_iso = as_of.date().isoformat()
        filtered = [
            (d, c) for d, c in dxlink_closes
            if not (market_open and d == today_iso)
        ]
        if filtered:
            save_closes_cache(symbol, filtered, as_of)
            return build_vol_stats([c for _, c in filtered], expirations, source="dxlink")

    # Tier 2: Fresh disk cache (<= 1 trading day old)
    cached = load_fresh_closes_cache(symbol, as_of, cache_dir=cache_dir)
    if cached:
        return build_vol_stats(cached, expirations, source="disk_cache")

    # Tier 3: Yahoo Finance daily chart
    yahoo = await fetch_yahoo_closes(symbol, days=60)
    if yahoo:
        save_closes_cache(symbol, yahoo, as_of)
        return build_vol_stats([c for _, c in yahoo], expirations, source="yahoo")

    # Tier 4: Unavailable
    return build_vol_stats(None, expirations, source="unavailable", reason="No daily close history available")
