"""Authoritative XNYS trading-time calendar, closed-hours anchoring, and AM/PM settlement."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

ET = ZoneInfo("America/New_York")
TRADING_DAYS_PER_YEAR = 252.0
CALENDAR_DAYS_PER_YEAR = 365.0
STANDARD_SESSION_MINUTES = 390.0
HOLD_GRID = (2, 3, 5, 7, 10, 14, 21, 28, 35)


@lru_cache(maxsize=1)
def _get_xnys() -> xcals.ExchangeCalendar:
    """Cached singleton XNYS exchange calendar."""
    return xcals.get_calendar("XNYS")


def _to_et(ts: Optional[datetime]) -> datetime:
    if ts is None:
        return datetime.now(ET)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=ET)
    return ts.astimezone(ET)


def now_et() -> datetime:
    """Current timezone-aware timestamp in America/New_York."""
    return datetime.now(ET)


def session_bounds_et(d: date) -> Optional[Tuple[datetime, datetime]]:
    """Return (open_et, close_et) for an XNYS session date, or None if closed."""
    cal = _get_xnys()
    ts = pd.Timestamp(d)
    if not cal.is_session(ts):
        return None
    open_dt = cal.session_open(ts).tz_convert(ET).to_pydatetime()
    close_dt = cal.session_close(ts).tz_convert(ET).to_pydatetime()
    return open_dt, close_dt


def session_weight(d: date) -> float:
    """Fraction of a standard 390-minute session (1.0 full, 210/390 early close, 0.0 closed)."""
    bounds = session_bounds_et(d)
    if bounds is None:
        return 0.0
    open_dt, close_dt = bounds
    minutes = (close_dt - open_dt).total_seconds() / 60.0
    return max(0.0, minutes / STANDARD_SESSION_MINUTES)


def is_market_open(ts: Optional[datetime] = None) -> bool:
    """True if ts falls inside an active XNYS regular trading session [open, close)."""
    t_et = _to_et(ts)
    bounds = session_bounds_et(t_et.date())
    if bounds is None:
        return False
    open_dt, close_dt = bounds
    return open_dt <= t_et < close_dt


def anchor_market_clock(ts: Optional[datetime] = None) -> Tuple[datetime, bool]:
    """Return (anchored_et, market_open).

    When the market is closed (evening/weekend/holiday), anchors to the most
    recent XNYS session close so zero-time weekend drift never corrupts DTE/IV.
    """
    t_et = _to_et(ts)
    if is_market_open(t_et):
        return t_et, True

    d = t_et.date()
    bounds = session_bounds_et(d)
    if bounds is not None and t_et >= bounds[1]:
        return bounds[1], False

    cal = _get_xnys()
    # Look back up to 14 days to find the most recent completed session
    for offset in range(1, 15):
        prev_d = d - timedelta(days=offset)
        prev_bounds = session_bounds_et(prev_d)
        if prev_bounds is not None:
            return prev_bounds[1], False

    # Fallback using calendar previous_session
    prev_sess = cal.date_to_session(pd.Timestamp(d), direction="previous")
    close_dt = cal.session_close(prev_sess).tz_convert(ET).to_pydatetime()
    return close_dt, False


def expiry_timestamp_et(
    exp_date: date,
    root: str,
    settlement_type: Optional[str] = None,
) -> datetime:
    """Return exact expiration timestamp in ET (AM 09:30 ET vs PM session close)."""
    stype = (settlement_type or "").strip().upper()
    root_u = root.strip().upper()
    is_am = (stype == "AM") or (not stype and root_u == "SPX")
    if is_am:
        return datetime.combine(exp_date, time(9, 30), tzinfo=ET)
    bounds = session_bounds_et(exp_date)
    if bounds is not None:
        return bounds[1]
    return datetime.combine(exp_date, time(16, 0), tzinfo=ET)


def tau_trading(t0: datetime, t1: datetime) -> float:
    """Exact trading-time years in [t0, t1] across XNYS sessions / (390 * 252)."""
    a = _to_et(t0)
    b = _to_et(t1)
    if b <= a:
        return 0.0

    cal = _get_xnys()
    start_ts = pd.Timestamp(a.date())
    end_ts = pd.Timestamp(b.date())
    sessions = cal.sessions_in_range(start_ts, end_ts)

    total_minutes = 0.0
    for sess in sessions:
        s_open = cal.session_open(sess).tz_convert(ET).to_pydatetime()
        s_close = cal.session_close(sess).tz_convert(ET).to_pydatetime()
        ov_start = max(a, s_open)
        ov_end = min(b, s_close)
        if ov_end > ov_start:
            total_minutes += (ov_end - ov_start).total_seconds() / 60.0

    return total_minutes / (STANDARD_SESSION_MINUTES * TRADING_DAYS_PER_YEAR)


def trading_days_between(t0: datetime, t1: datetime) -> float:
    """Exact trading days in [t0, t1]."""
    return tau_trading(t0, t1) * TRADING_DAYS_PER_YEAR


def tau_calendar(t0: datetime, t1: datetime) -> float:
    """Exact calendar-time years in [t0, t1] on 365-day basis."""
    a = _to_et(t0)
    b = _to_et(t1)
    if b <= a:
        return 0.0
    return max(0.0, (b - a).total_seconds() / (CALENDAR_DAYS_PER_YEAR * 86400.0))


def export_sessions(as_of: datetime, days_ahead: int = 120) -> List[Dict[str, object]]:
    """Export XNYS sessions from as_of.date() - 1 day to as_of.date() + days_ahead."""
    a = _to_et(as_of)
    cal = _get_xnys()
    start_d = a.date() - timedelta(days=1)
    end_d = a.date() + timedelta(days=days_ahead)
    sessions = cal.sessions_in_range(pd.Timestamp(start_d), pd.Timestamp(end_d))
    out: List[Dict[str, object]] = []
    for sess in sessions:
        s_open = cal.session_open(sess).tz_convert(ET).to_pydatetime()
        s_close = cal.session_close(sess).tz_convert(ET).to_pydatetime()
        weight = max(0.0, (s_close - s_open).total_seconds() / 60.0 / STANDARD_SESSION_MINUTES)
        out.append({
            "date": sess.date().isoformat(),
            "open_iso": s_open.isoformat(),
            "close_iso": s_close.isoformat(),
            "weight": weight,
        })
    return out
