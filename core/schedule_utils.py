"""
VectorTrade - IST Trading Date & Next-Working-Day Execution Helpers
Used across both Offline signal generation/MongoDB sync and Online execution guards.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional

import pytz

IST_TZ = pytz.timezone("Asia/Kolkata")


def get_ist_now() -> datetime:
    """Returns timezone-aware current datetime in Asia/Kolkata (IST)."""
    return datetime.now(IST_TZ)


def get_ist_today() -> date:
    """Returns today's calendar date in IST."""
    return get_ist_now().date()


def get_next_working_date(ref_date: Optional[date] = None) -> date:
    """
    Computes the next equity market working day (Mon-Fri) after `ref_date`.
    - If tomorrow is Saturday or Sunday, skips the weekend -> returns Monday.
    - If tomorrow is a weekday (Mon-Fri), returns tomorrow.
    """
    base = ref_date or get_ist_today()
    candidate = base + timedelta(days=1)
    while candidate.weekday() >= 5:  # 5 = Saturday, 6 = Sunday
        candidate += timedelta(days=1)
    return candidate


def is_execution_date_due(execution_date_str: Optional[str], ref_date: Optional[date] = None) -> bool:
    """
    Returns True only if `execution_date_str` (YYYY-MM-DD) matches `ref_date` (today IST).
    Returns True if `execution_date_str` is empty/missing (backward-compatible legacy docs).
    """
    raw = str(execution_date_str or "").strip()[:10]
    if not raw:
        return True
    today_str = (ref_date or get_ist_today()).strftime("%Y-%m-%d")
    return raw == today_str


def is_nse_market_open(now_ist: Optional[datetime] = None) -> bool:
    """Returns True during Mon-Fri 09:15-15:30 IST cash market hours."""
    dt = now_ist or get_ist_now()
    if dt.weekday() >= 5:
        return False
    hm = dt.hour * 60 + dt.minute
    return (9 * 60 + 15) <= hm < (15 * 60 + 30)


def get_market_cache_window_key(now_ist: Optional[datetime] = None) -> str:
    """
    Returns a deterministic cache epoch key:
      - During live market (Mon-Fri 09:15-15:29 IST): `OPEN_YYYY-MM-DD` (paired with 300s TTL)
      - 15:30-15:59 IST post-close: `EOD_YYYY-MM-DD_1530`
      - >= 16:00 IST through next morning < 09:15 IST (and weekends): `EOD_<last_trading_weekday>_1600`
    """
    dt = now_ist or get_ist_now()
    cur_date = dt.date()
    wd = cur_date.weekday()
    hm = dt.hour * 60 + dt.minute

    if wd < 5 and (9 * 60 + 15) <= hm < (15 * 60 + 30):
        return f"OPEN_{cur_date.strftime('%Y-%m-%d')}"

    if wd < 5 and hm >= 16 * 60:
        return f"EOD_{cur_date.strftime('%Y-%m-%d')}_1600"

    if wd < 5 and hm >= (15 * 60 + 30):
        return f"EOD_{cur_date.strftime('%Y-%m-%d')}_1530"

    # Weekend OR weekday before 09:15 -> anchor to previous weekday's 16:00 EOD window
    prev = cur_date - timedelta(days=1)
    while prev.weekday() >= 5:
        prev -= timedelta(days=1)
    return f"EOD_{prev.strftime('%Y-%m-%d')}_1600"
