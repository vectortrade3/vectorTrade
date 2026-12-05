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
