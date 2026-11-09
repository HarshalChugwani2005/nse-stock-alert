"""End-of-day summary text, including the intraday trades block."""
from datetime import datetime

import numpy as np
import pandas as pd

from src import reports
from src.market import IST


def _daily(last_close=100.0, n=30, end="2026-11-05"):
    idx = pd.bdate_range(end=end, periods=n).tz_localize(IST)
    c = np.linspace(last_close - 5, last_close, n)
    return pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Volume": 1e6}, index=idx)


def test_eod_summary_includes_trades_block(sandbox, bars):
    cfg = {"daily_picks": {"enabled": False}}
    intra = {"TCS.NS": bars("2026-11-06", np.linspace(100, 103, 75)),
             "^NSEI": bars("2026-11-06", np.linspace(24000, 24120, 75))}
    daily = {"TCS.NS": _daily()}
    nxt = datetime(2026, 11, 9, 9, 15, tzinfo=IST)
    text = reports.eod_summary(cfg, daily, _daily(24000), intra, "^NSEI", 3, [], nxt,
                               trades_text="<b>Today's intraday trades</b> (1/1 winners)")
    assert "Market closed" in text and "3 alerts sent today." in text
    assert "\n\n<b>Today's intraday trades</b> (1/1 winners)" in text
    assert "Back at Mon 09 Nov, 09:15 IST." in text
    assert "intraday trades" not in reports.eod_summary(cfg, daily, _daily(24000), intra, "^NSEI", 1, [], nxt)
