"""Technical indicators implemented in pandas (no TA-Lib dependency)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(close: pd.Series, n=20, k=2.0):
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std()
    return mid + k * sd, mid, mid - k * sd


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - prev).abs(),
                    (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def vwap_intraday(df: pd.DataFrame) -> pd.Series:
    """VWAP that resets every trading day."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    day = df.index.date
    pv = (tp * df["Volume"]).groupby(day).cumsum()
    vol = df["Volume"].groupby(day).cumsum().replace(0, np.nan)
    return (pv / vol).fillna(df["Close"])


def add_all(df: pd.DataFrame, intraday: bool = False) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]
    df["ema9"], df["ema21"] = ema(c, 9), ema(c, 21)
    df["ema20"], df["ema50"], df["ema200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    df["rsi"] = rsi(c)
    df["macd"], df["macd_sig"], df["macd_hist"] = macd(c)
    df["bb_up"], df["bb_mid"], df["bb_lo"] = bollinger(c)
    df["atr"] = atr(df)
    df["vol_avg20"] = df["Volume"].shift(1).rolling(20).mean()
    df["vol_ratio"] = df["Volume"] / df["vol_avg20"].replace(0, np.nan)
    if intraday:
        df["vwap"] = vwap_intraday(df)
    return df
