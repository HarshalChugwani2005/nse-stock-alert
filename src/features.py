"""Feature engineering shared by training and live prediction.

Every feature at row t uses only information available at the close of bar t,
so there is no look-ahead leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import add_all

DAILY_FEATURES = [
    "ret1", "ret3", "ret5", "ret10", "ret20",
    "rsi", "macd_hist_n", "dist_ema20", "dist_ema50", "dist_ema200",
    "bb_pctb", "atr_pct", "vol_ratio", "range_pct", "gap_pct",
    "close_pos", "dow", "mkt_ret1", "mkt_ret5", "mkt_dist_ema50", "rel_ret5",
]

INTRADAY_FEATURES = [
    "r1", "r3", "r6", "r12", "rsi", "macd_hist_n", "dist_vwap", "dist_ema21",
    "vol_ratio", "bar_range_atr", "mins_since_open", "day_ret", "day_range_pos",
    "bb_pctb", "gap_pct", "mkt_r6", "mkt_day_ret", "rel_r6",
]

INTRADAY_HORIZON = 6  # bars -> 30 minutes on 5-minute data


def daily_features(df: pd.DataFrame, mkt: pd.DataFrame | None = None) -> pd.DataFrame:
    d = add_all(df)
    c = d["Close"]
    for n in (1, 3, 5, 10, 20):
        d[f"ret{n}"] = c.pct_change(n)
    d["macd_hist_n"] = d["macd_hist"] / c
    for n in (20, 50, 200):
        d[f"dist_ema{n}"] = c / d[f"ema{n}"] - 1
    d["bb_pctb"] = (c - d["bb_lo"]) / (d["bb_up"] - d["bb_lo"]).replace(0, np.nan)
    d["atr_pct"] = d["atr"] / c
    d["range_pct"] = (d["High"] - d["Low"]) / c
    d["gap_pct"] = d["Open"] / c.shift() - 1
    d["close_pos"] = (c - d["Low"]) / (d["High"] - d["Low"]).replace(0, np.nan)
    d["dow"] = d.index.dayofweek
    if mkt is not None and not mkt.empty:
        m = mkt["Close"].reindex(d.index).ffill()
        d["mkt_ret1"] = m.pct_change()
        d["mkt_ret5"] = m.pct_change(5)
        d["mkt_dist_ema50"] = m / m.ewm(span=50, adjust=False).mean() - 1
        d["rel_ret5"] = d["ret5"] - d["mkt_ret5"]
    else:
        d["mkt_ret1"] = d["mkt_ret5"] = d["mkt_dist_ema50"] = d["rel_ret5"] = 0.0
    # Target: does the NEXT session close above its own open? (an intraday-long day)
    nxt_open, nxt_close = d["Open"].shift(-1), d["Close"].shift(-1)
    d["target"] = (nxt_close > nxt_open).astype(float)
    d.loc[nxt_close.isna(), "target"] = np.nan
    d["next_intraday_ret"] = nxt_close / nxt_open - 1
    return d


def intraday_features(df: pd.DataFrame, mkt: pd.DataFrame | None = None) -> pd.DataFrame:
    """mkt: the index's bars at the same interval (NIFTY 50), for market-relative features."""
    d = add_all(df, intraday=True)
    c = d["Close"]
    day = pd.Series(d.index.date, index=d.index)
    g = c.groupby(day)
    for n in (1, 3, 6, 12):
        d[f"r{n}"] = g.pct_change(n)
    d["macd_hist_n"] = d["macd_hist"] / c
    d["dist_vwap"] = c / d["vwap"] - 1
    d["dist_ema21"] = c / d["ema21"] - 1
    d["bar_range_atr"] = (d["High"] - d["Low"]) / d["atr"].replace(0, np.nan)
    t = d.index
    d["mins_since_open"] = (t.hour * 60 + t.minute) - (9 * 60 + 15)
    day_open = d["Open"].groupby(day).transform("first")
    d["day_ret"] = c / day_open - 1
    hi = d["High"].groupby(day).cummax()
    lo = d["Low"].groupby(day).cummin()
    d["day_range_pos"] = (c - lo) / (hi - lo).replace(0, np.nan)
    d["bb_pctb"] = (c - d["bb_lo"]) / (d["bb_up"] - d["bb_lo"]).replace(0, np.nan)
    # Opening gap vs. the previous session's last close (NaN on the first session).
    last_close = c.groupby(day).last()
    prev_close = pd.Series(last_close.shift(1).reindex(day.values).values, index=d.index)
    d["gap_pct"] = day_open / prev_close - 1
    if mkt is not None and not mkt.empty:
        m = mkt["Close"].reindex(d.index).ffill()
        mday = pd.Series(d.index.date, index=d.index)
        d["mkt_r6"] = m.groupby(mday).pct_change(6)
        d["mkt_day_ret"] = m / mkt["Open"].reindex(d.index).groupby(mday).transform("first") - 1
    else:
        d["mkt_r6"] = d["mkt_day_ret"] = np.nan  # LightGBM handles missing values
    d["rel_r6"] = d["r6"] - d["mkt_r6"]
    # Target: close 30 minutes later (same day only) higher than now
    fut = g.shift(-INTRADAY_HORIZON)
    d["fwd_ret"] = fut / c - 1
    d["target"] = (d["fwd_ret"] > 0).astype(float)
    d.loc[fut.isna(), "target"] = np.nan
    return d
