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
    # volatility-adjusted momentum, 52-week range, volume trend
    "ret5_atr", "ret20_atr", "dist_hi252", "dist_lo252", "vol_trend",
]

# Cross-sectional: each stock against every stock in the universe on the same day.
# Percentile ranks (0..1) of these columns, plus return relative to the stock's sector.
XS_BASE = ["ret1", "ret5", "ret20", "ret5_atr", "vol_ratio", "atr_pct", "dist_ema50", "rsi", "dist_hi252"]
XS_FEATURES = [f"xs_{c}" for c in XS_BASE] + ["sec_rel_ret5", "sec_rel_ret20"]
DAILY_MODEL_FEATURES = DAILY_FEATURES + XS_FEATURES

INTRADAY_FEATURES = [
    "r1", "r3", "r6", "r12", "rsi", "macd_hist_n", "dist_vwap", "dist_ema21",
    "vol_ratio", "bar_range_atr", "mins_since_open", "day_ret", "day_range_pos",
    "bb_pctb", "gap_pct", "mkt_r6", "mkt_day_ret", "rel_r6",
]

INTRADAY_HORIZON = 6  # bars -> 30 minutes on 5-minute data


def daily_features(df: pd.DataFrame, mkt: pd.DataFrame | None = None, trade: dict | None = None) -> pd.DataFrame:
    """trade: stop/target/cost settings for the training label (see trade_params)."""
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
    d["dow"] = d.index.day_of_week
    atr_pct = d["atr_pct"].replace(0, np.nan)
    d["ret5_atr"] = d["ret5"] / atr_pct
    d["ret20_atr"] = d["ret20"] / atr_pct
    d["dist_hi252"] = c / c.rolling(252, min_periods=200).max() - 1
    d["dist_lo252"] = c / c.rolling(252, min_periods=200).min() - 1
    d["vol_trend"] = d["Volume"].rolling(5).mean() / d["Volume"].rolling(20).mean().replace(0, np.nan)
    if mkt is not None and not mkt.empty:
        m = mkt["Close"].reindex(d.index).ffill()
        d["mkt_ret1"] = m.pct_change()
        d["mkt_ret5"] = m.pct_change(5)
        d["mkt_dist_ema50"] = m / m.ewm(span=50, adjust=False).mean() - 1
        d["rel_ret5"] = d["ret5"] - d["mkt_ret5"]
    else:
        d["mkt_ret1"] = d["mkt_ret5"] = d["mkt_dist_ema50"] = d["rel_ret5"] = 0.0
    nxt_open, nxt_close = d["Open"].shift(-1), d["Close"].shift(-1)
    d["next_intraday_ret"] = nxt_close / nxt_open - 1
    # Target: would the NEXT session's pick trade have made money after costs? Same rules as the
    # daily picks: buy at the open, stop/target from today's ATR, otherwise exit at the close.
    d["trade_net_ret"] = pick_trade_return(d, trade)
    d["target"] = (d["trade_net_ret"] > 0).astype(float)
    d.loc[d["trade_net_ret"].isna(), "target"] = np.nan
    return d


# Slower features for multi-week holds (momentum skips the last month, the classic 12-1 rule).
SLOW_FEATURES = ["mom_126_21", "mom_252_21", "vol_60", "ret60"]


def add_slow_features(f: pd.DataFrame) -> pd.DataFrame:
    """Adds SLOW_FEATURES to a daily_features() frame, in place. Past closes only."""
    c = f["Close"]
    f["mom_126_21"] = c.shift(21) / c.shift(126) - 1   # 6 months ago -> 1 month ago
    f["mom_252_21"] = c.shift(21) / c.shift(252) - 1   # 12 months ago -> 1 month ago
    f["vol_60"] = np.log(c).diff().rolling(60).std()
    f["ret60"] = c.pct_change(60)
    return f


def add_cross_sectional(panel: pd.DataFrame, sectors: dict[str, str] | None = None) -> pd.DataFrame:
    """panel: daily feature rows of many stocks (index = date, a "ticker" column).
    Adds XS_FEATURES in place: same-day percentile ranks and sector-relative returns.
    Uses only same-day values of already leak-free features, so it adds no look-ahead."""
    day = panel.index
    g = panel.groupby(level=0)
    for col in XS_BASE:
        panel[f"xs_{col}"] = g[col].rank(pct=True)
    known = sectors or {}
    sec = panel["ticker"].astype(str).map(lambda t: known.get(t, "other"))
    for n in (5, 20):
        col = f"ret{n}"
        panel[f"sec_rel_ret{n}"] = panel[col] - panel[col].groupby([day, sec.values]).transform("mean")
    return panel


def relative_label(panel: pd.DataFrame, ret_col: str = "trade_net_ret") -> pd.Series:
    """1 when the stock's next-session pick trade beats the median stock's that day, else 0.
    Market-wide moves cancel out, so the model has to learn which stocks to pick."""
    r = panel[ret_col]
    excess = r - r.groupby(level=0).transform("median")
    return (excess > 0).astype(float).where(r.notna())


# Defaults match daily_picks (stop/target in intraday ATR) and tracking.cost_pct.
TRADE_DEFAULTS = {"stop_atr_mult": 1.0, "target_atr_mult": 1.5, "intraday_atr_factor": 0.6, "cost_pct": 0.1}


def trade_params(cfg: dict) -> dict:
    dp = cfg.get("daily_picks") or {}
    return {**TRADE_DEFAULTS, **{k: float(dp[k]) for k in ("stop_atr_mult", "target_atr_mult",
                                                            "intraday_atr_factor") if k in dp},
            "cost_pct": float((cfg.get("tracking") or {}).get("cost_pct", TRADE_DEFAULTS["cost_pct"]))}


def pick_trade_return(d: pd.DataFrame, trade: dict | None = None) -> pd.Series:
    """Net return of a long trade taken at the next session's open (row t's ATR sizes it).
    Daily bars don't show whether the stop or the target came first, so a day that touches
    both counts as a stop (the conservative choice)."""
    tp = {**TRADE_DEFAULTS, **(trade or {})}
    atr_i = d["atr"] * tp["intraday_atr_factor"]
    o1, h1, l1, c1 = (d[k].shift(-1) for k in ("Open", "High", "Low", "Close"))
    stop_px = o1 - tp["stop_atr_mult"] * atr_i
    tgt_px = o1 + tp["target_atr_mult"] * atr_i
    gross = np.where(l1 <= stop_px, stop_px / o1 - 1,
                     np.where(h1 >= tgt_px, tgt_px / o1 - 1, c1 / o1 - 1))
    out = pd.Series(gross - tp["cost_pct"] / 100, index=d.index)
    return out.where(o1.notna() & c1.notna() & atr_i.notna())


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
    # Target: does the stock BEAT THE MARKET (NIFTY) over the next 30 minutes (same day only)?
    # Removing the market's own move leaves the part a stock-level model can actually learn.
    fut = g.shift(-INTRADAY_HORIZON)
    d["fwd_ret"] = fut / c - 1
    if mkt is not None and not mkt.empty:
        mfut = m.groupby(mday).shift(-INTRADAY_HORIZON)
        d["mkt_fwd_ret"] = mfut / m - 1
        d["rel_fwd_ret"] = d["fwd_ret"] - d["mkt_fwd_ret"]
    else:  # no index bars: fall back to the plain direction
        d["mkt_fwd_ret"] = np.nan
        d["rel_fwd_ret"] = d["fwd_ret"]
    d["target"] = (d["rel_fwd_ret"] > 0).astype(float)
    d.loc[d["rel_fwd_ret"].isna(), "target"] = np.nan
    return d
