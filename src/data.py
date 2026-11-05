"""Real market data from the Upstox API, with a local CSV cache for daily bars.

No synthetic or sample data is used anywhere: if Upstox returns nothing,
the functions return an empty result and the caller reports it.
Candles (daily and intraday) need no login; see src/upstox.py.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd

from .config import CACHE_DIR
from .market import DAILY_BAR_FINAL, IST, OPEN, is_trading_day, session_finished_today

log = logging.getLogger(__name__)
COLS = ["Open", "High", "Low", "Close", "Volume"]


def _cache_fresh(f, now: datetime) -> bool:
    """A daily cache file written during today's session holds a half-formed bar for today;
    once the session is over it must be downloaded again to get the final bar."""
    if not f.exists():
        return False
    if session_finished_today(now):
        written = datetime.fromtimestamp(f.stat().st_mtime, IST)
        return written.date() == now.date() and written.time() >= DAILY_BAR_FINAL
    return True


def _fetch_daily(client, t: str, years: int, now: datetime) -> pd.DataFrame:
    from . import upstox
    if not upstox.key_for(t):
        return pd.DataFrame(columns=COLS)
    today = now.date()
    df = client.daily(t, today - timedelta(days=int(365.25 * years)), today)
    # The historical endpoint may not have today's bar yet: take it from the intraday endpoint.
    if is_trading_day(now) and now.time() >= OPEN and (df.empty or df.index[-1].date() < today):
        bar = client.today_bar(t)
        if not bar.empty and bar.index[-1].date() == today:
            df = pd.concat([df, bar]) if not df.empty else bar
    return df[COLS] if not df.empty else df


def get_daily(tickers: list[str], years: int = 8, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """Daily OHLCV (split/bonus adjusted) from Upstox. Cached per ticker per day."""
    from . import upstox
    now = datetime.now(IST)
    today = now.strftime("%Y%m%d")
    result, missing = {}, []
    for t in tickers:
        f = CACHE_DIR / f"daily_{t.replace('^', 'IDX_')}_{years}y_{today}.csv"
        if use_cache and _cache_fresh(f, now):
            result[t] = pd.read_csv(f, index_col=0, parse_dates=True)
        else:
            missing.append(t)
    for old in CACHE_DIR.glob("daily_*.csv"):  # keep the cache from growing forever
        if not old.stem.endswith(today):
            old.unlink(missing_ok=True)
    if missing:
        client = upstox.public()
        for t in missing:
            try:
                df = _fetch_daily(client, t, years, now)
            except Exception as e:
                log.warning("Upstox daily bars failed for %s: %s", t, e)
                continue
            if df.empty:
                continue
            df.to_csv(CACHE_DIR / f"daily_{t.replace('^', 'IDX_')}_{years}y_{today}.csv")
            result[t] = df
    for t in tickers:
        if t not in result:
            log.warning("No daily data returned for %s (check the symbol; only NSE stocks are supported)", t)
    return result


# Where the last intraday data came from: {"source": "upstox"|None, "delayed": False, "by_ticker": {...}}
LAST_SOURCE: dict = {"source": None, "delayed": False, "by_ticker": {}}


def get_intraday(tickers: list[str], interval: str = "5m", days: int = 5) -> dict[str, pd.DataFrame]:
    """Intraday bars in IST from Upstox: the last `days` sessions including today's bars so far."""
    from . import upstox
    minutes = interval_minutes(interval)
    try:
        out = upstox.candles_client().intraday(tickers, minutes, days)
    except upstox.UpstoxAuthError as e:  # token lapsed mid-session: candles are public anyway
        log.warning("%s Using public candles.", e)
        out = upstox.public().intraday(tickers, minutes, days)
    LAST_SOURCE.update(source="upstox" if out else None, delayed=False,
                       by_ticker={t: "upstox" for t in out})
    return out


def source_note() -> str:
    """Short label for alerts/UI about where the last intraday data came from."""
    return "live · Upstox" if LAST_SOURCE.get("source") == "upstox" else "⚠️ no data from Upstox"


def drop_incomplete_bar(df: pd.DataFrame, interval_minutes: int = 5) -> pd.DataFrame:
    """The newest bar is still forming during market hours; signals use completed bars."""
    if df.empty:
        return df
    now = pd.Timestamp.now(tz=IST)
    if df.index[-1] + pd.Timedelta(minutes=interval_minutes) > now:
        return df.iloc[:-1]
    return df


def resample_bars(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Builds larger bars (e.g. 15m from 5m). NSE's 09:15 open sits on a 15-minute boundary,
    so bins line up with the session; empty overnight bins are dropped."""
    if df.empty:
        return df
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    out = df.resample(f"{minutes}min", label="left", closed="left").agg(agg)
    return out.dropna(subset=["Close"])


def interval_minutes(interval: str) -> int:
    """'5m' -> 5, '15m' -> 15, '1h' -> 60."""
    interval = interval.strip().lower()
    if interval.endswith("h"):
        return int(interval[:-1]) * 60
    return int(interval.rstrip("m"))


def last_price(df: pd.DataFrame) -> float | None:
    return float(df["Close"].iloc[-1]) if not df.empty else None
