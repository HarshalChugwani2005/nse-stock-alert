"""NSE trading-session helpers (IST, holidays from pandas_market_calendars)."""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
OPEN = time(9, 15)
CLOSE = time(15, 30)


def now_ist() -> datetime:
    return datetime.now(IST)


MIN_EXPECTED_HOLIDAYS = 8  # NSE always has ~12-18 weekday holidays a year


def _extra_holidays() -> set[date]:
    """Holidays you add yourself in config.yaml -> extra_holidays: ["2027-01-26", ...]."""
    try:
        from .config import load_config
        return {pd.Timestamp(str(d)).date() for d in load_config().get("extra_holidays") or []}
    except Exception as e:
        log.warning("Could not read extra_holidays from config.yaml: %s", e)
        return set()


def _calendar_holidays(year: int) -> frozenset | None:
    from .config import STATE_DIR
    snap = STATE_DIR / f"nse_holidays_{year}.json"
    try:
        import pandas_market_calendars as mcal

        sched = mcal.get_calendar("NSE").schedule(f"{year}-01-01", f"{year}-12-31")
        trading = set(sched.index.date)
        all_weekdays = pd.bdate_range(f"{year}-01-01", f"{year}-12-31").date
        hols = frozenset(d for d in all_weekdays if d not in trading)
        if len(hols) >= MIN_EXPECTED_HOLIDAYS:
            snap.write_text(json.dumps(sorted(d.isoformat() for d in hols)))
        return hols
    except Exception as e:
        log.error("NSE holiday calendar failed (%s); trying the saved copy.", e)
    try:
        return frozenset(date.fromisoformat(d) for d in json.loads(snap.read_text()))
    except Exception:
        return None


@lru_cache(maxsize=8)
def _holidays(year: int) -> frozenset:
    hols = set(_calendar_holidays(year) or ()) | {d for d in _extra_holidays() if d.year == year}
    if len(hols) < MIN_EXPECTED_HOLIDAYS:
        log.warning("Only %d NSE holidays known for %d – the bot may treat holidays as trading days. "
                    "Upgrade pandas_market_calendars or list them in config.yaml -> extra_holidays.",
                    len(hols), year)
    return frozenset(hols)


def holiday_calendar_ok(year: int | None = None) -> bool:
    return len(_holidays(year or now_ist().year)) >= MIN_EXPECTED_HOLIDAYS


def is_trading_day(dt: datetime | None = None) -> bool:
    dt = dt or now_ist()
    return dt.weekday() < 5 and dt.date() not in _holidays(dt.year)


def is_market_open(dt: datetime | None = None) -> bool:
    dt = dt or now_ist()
    return is_trading_day(dt) and OPEN <= dt.time() <= CLOSE


def next_open(dt: datetime | None = None) -> datetime:
    dt = dt or now_ist()
    opening = dt.replace(hour=9, minute=15, second=0, microsecond=0)
    if is_trading_day(dt) and dt.time() < OPEN:
        return opening
    opening += timedelta(days=1)
    while not is_trading_day(opening):
        opening += timedelta(days=1)
    return opening


DAILY_BAR_FINAL = time(15, 45)  # the daily bar settles a little after the close


def session_finished_today(dt: datetime | None = None) -> bool:
    """True after today's session closed and its daily bar is final."""
    dt = dt or now_ist()
    return is_trading_day(dt) and dt.time() >= DAILY_BAR_FINAL


def market_status(dt: datetime | None = None) -> str:
    dt = dt or now_ist()
    if not is_trading_day(dt):
        return "Closed (holiday/weekend)"
    if dt.time() < OPEN:
        return "Pre-open"
    if dt.time() > CLOSE:
        return "Closed for the day"
    return "Open"
