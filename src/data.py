"""Real market data from the Upstox API, with a local CSV cache for daily bars.

No synthetic or sample data is used anywhere: if Upstox returns nothing,
the functions return an empty result and the caller reports it.
Candles (daily and intraday) need no login; see src/upstox.py.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .config import CACHE_DIR, DATA_DIR
from .market import DAILY_BAR_FINAL, IST, OPEN, is_trading_day, session_finished_today

log = logging.getLogger(__name__)
COLS = ["Open", "High", "Low", "Close", "Volume"]
DAILY_DIR = DATA_DIR / "history" / "1d"


def _cache_fresh(f, now: datetime) -> bool:
    """A daily cache file written during today's session holds a half-formed bar for today;
    once the session is over it must be downloaded again to get the final bar."""
    if not f.exists():
        return False
    if session_finished_today(now):
        written = datetime.fromtimestamp(f.stat().st_mtime, IST)
        return written.date() == now.date() and written.time() >= DAILY_BAR_FINAL
    return True


def _fetch_daily(client, t: str, frm, now: datetime) -> pd.DataFrame:
    today = now.date()
    df = client.daily(t, frm, today)
    # The historical endpoint may not have today's bar yet: take it from the intraday endpoint.
    if is_trading_day(now) and now.time() >= OPEN and (df.empty or df.index[-1].date() < today):
        bar = client.today_bar(t)
        if not bar.empty and bar.index[-1].date() == today:
            df = pd.concat([df, bar]) if not df.empty else bar
    return df[COLS].astype("float64") if not df.empty else pd.DataFrame(columns=COLS)


def _daily_path(t: str) -> Path:
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    return DAILY_DIR / f"{t.replace('^', 'IDX_')}.parquet"


def _covered_from(p: Path):
    """The earliest date this ticker's stored history was requested from (it may have listed later)."""
    try:
        return date.fromisoformat(p.with_suffix(".from").read_text().strip())
    except (OSError, ValueError):
        return None


def _update_daily(client, t: str, start, now: datetime, use_cache: bool = True) -> pd.DataFrame:
    """One stored history per ticker (data/history/1d), topped up with only the newest days.
    If the overlap with Upstox's latest data no longer matches (a split or bonus re-adjusted
    the past), the whole history is downloaded again."""
    p = _daily_path(t)
    old = pd.read_parquet(p) if p.exists() else None
    covered = _covered_from(p)
    if old is not None and not old.empty and covered is not None and covered <= start:
        if use_cache and _cache_fresh(p, now):
            return old
        frm = old.index[-1].date() - timedelta(days=10)
        new = _fetch_daily(client, t, frm, now)
        # Compare finished bars only: the stored last bar may have been a half-formed intraday bar.
        common = old.index[old.index < old.index[-1]].intersection(new.index)
        changed = len(common) and bool(((new.loc[common, "Close"] / old.loc[common, "Close"] - 1).abs()
                                        > 0.005).any())
        if changed:
            log.info("%s: past prices were re-adjusted (split/bonus?), downloading its history again", t)
            full = _fetch_daily(client, t, covered, now)
        else:
            full = pd.concat([old, new]) if not new.empty else old
            full = full[~full.index.duplicated(keep="last")].sort_index()
        from_day = covered
    else:
        full = _fetch_daily(client, t, start, now)
        from_day = start
    if full.empty:
        return full
    full.to_parquet(p)
    p.with_suffix(".from").write_text(str(from_day))
    return full


def get_daily(tickers: list[str], years: int = 8, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """Daily OHLCV (split/bonus adjusted) from Upstox, the last `years` years.
    Served from the shared local store; only new days are downloaded (several stocks at once)."""
    from . import upstox
    now = datetime.now(IST)
    start = now.date() - timedelta(days=int(365.25 * years))
    for old in CACHE_DIR.glob("daily_*.csv"):  # cache files from older versions
        old.unlink(missing_ok=True)
    client = upstox.public()

    def one(t):
        if not upstox.key_for(t):
            return t, None
        try:
            df = _update_daily(client, t, start, now, use_cache)
        except Exception as e:
            log.warning("Upstox daily bars failed for %s: %s", t, e)
            return t, None
        return t, (df[df.index >= pd.Timestamp(start)] if not df.empty else None)

    result = {t: df for t, df in upstox.parallel(one, list(dict.fromkeys(tickers))) if df is not None}
    for t in tickers:
        if t not in result:
            log.warning("No daily data returned for %s (check the symbol: SYMBOL.NS or SYMBOL.BO)", t)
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


def get_intraday_history(tickers: list[str], interval: str, sessions: int) -> dict[str, pd.DataFrame]:
    """The last `sessions` completed sessions of intraday bars per ticker, for training.

    Served from the local archive (data/history/<interval>); only date ranges the archive doesn't
    have yet are downloaded (older ones the first time, then just the newest days), several stocks
    at once and within the background rate budget, so the live engine keeps working meanwhile.
    """
    from . import upstox
    from .market import now_ist
    from .store import load_intraday, save_intraday
    minutes = interval_minutes(interval)
    today = now_ist().date()
    yday = today - timedelta(days=1)
    start = today - timedelta(days=int(sessions * 1.45) + 10)  # calendar days for N sessions
    arch = load_intraday(tickers, interval)
    client = upstox.public()
    done = [0]

    def one(t):
        if not upstox.key_for(t):
            return t, None
        a = arch.get(t)
        parts = [a] if a is not None and not a.empty else []
        if parts:
            first, last = a.index[0].date(), a.index[-1].date()
            ranges = [(start, first - timedelta(days=1))] if first > start + timedelta(days=7) else []
            ranges.append((last + timedelta(days=1), yday))
        else:
            ranges = [(start, yday)]
        try:
            for frm, to in ranges:
                if frm <= to:
                    parts.append(client.history(t, minutes, frm, to))
        except Exception as e:
            log.warning("Intraday history failed for %s: %s", t, e)
        parts = [p for p in parts if not p.empty]
        done[0] += 1
        if done[0] % 25 == 0:
            log.info("Intraday history: %d/%d stocks", done[0], len(tickers))
        if not parts:
            return t, None
        df = pd.concat(parts)
        return t, df[~df.index.duplicated(keep="last")].sort_index().between_time("09:15", "15:29")

    with upstox.background():
        out = {t: df for t, df in upstox.parallel(one, list(dict.fromkeys(tickers)), workers=4)
               if df is not None}
    save_intraday(out, interval)
    trimmed = {}
    for t, df in out.items():
        keep = sorted(set(df.index.date))[-sessions:]
        trimmed[t] = df[pd.Index(df.index.date).isin(keep)]
    return trimmed
