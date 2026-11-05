"""Local archive of intraday bars, so training history keeps growing without re-downloading it.

Every completed session's bars are merged into data/history/<interval>/<TICKER>.parquet.
Training then uses everything archived, so the intraday model's training set and its
test period get longer every week the bot runs.
"""
from __future__ import annotations

import logging

import pandas as pd

from .config import DATA_DIR
from .market import IST, now_ist, session_finished_today

log = logging.getLogger(__name__)
HISTORY_DIR = DATA_DIR / "history"
COLS = ["Open", "High", "Low", "Close", "Volume"]


def _path(ticker: str, interval: str):
    d = HISTORY_DIR / interval
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{ticker.replace('^', 'IDX_')}.parquet"


def _read(p) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_parquet(p)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    return df


def _completed_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keeps bars from finished sessions only (today's bars once the session is over)."""
    if df.empty:
        return df
    now = now_ist()
    dates = df.index.date
    if session_finished_today(now):
        return df[dates <= now.date()]
    return df[dates < now.date()]


def save_intraday(intra: dict[str, pd.DataFrame], interval: str) -> int:
    """Merges completed bars into the archive. Returns how many new bars were added."""
    added = 0
    for t, df in intra.items():
        new = _completed_only(df[[c for c in COLS if c in df.columns]])
        if new.empty:
            continue
        p = _path(t, interval)
        old = _read(p)
        merged = pd.concat([old, new]) if not old.empty else new
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        added += len(merged) - len(old)
        merged.astype("float64").to_parquet(p)
    if added:
        log.info("Archived %d new %s bars to %s", added, interval, HISTORY_DIR / interval)
    return added


def load_intraday(tickers: list[str], interval: str) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        df = _read(_path(t, interval))
        if not df.empty:
            out[t] = df
    return out


def merged_history(fresh: dict[str, pd.DataFrame], interval: str) -> dict[str, pd.DataFrame]:
    """Archive + freshly downloaded bars (fresh wins on overlap)."""
    arch = load_intraday(list(fresh), interval)
    out = {}
    for t, df in fresh.items():
        a = arch.get(t)
        if a is None or a.empty:
            out[t] = df
            continue
        m = pd.concat([a, df[COLS]])
        out[t] = m[~m.index.duplicated(keep="last")].sort_index()
    return out


def archive_summary(interval: str) -> dict:
    d = HISTORY_DIR / interval
    files = list(d.glob("*.parquet")) if d.exists() else []
    if not files:
        return {"tickers": 0, "sessions": 0, "first": None, "last": None}
    days, first, last = set(), None, None
    for f in files:
        idx = pd.read_parquet(f, columns=["Close"]).index
        if len(idx):
            days.update(idx.date)
            first = min(first, idx.min()) if first is not None else idx.min()
            last = max(last, idx.max()) if last is not None else idx.max()
    return {"tickers": len(files), "sessions": len(days),
            "first": str(pd.Timestamp(first).date()) if first is not None else None,
            "last": str(pd.Timestamp(last).date()) if last is not None else None}
