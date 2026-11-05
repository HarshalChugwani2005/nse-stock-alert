"""Checks against the REAL Upstox API, so a change in Upstox's formats or limits is caught.

Skipped by default (the normal suite never touches the network). Run with:
    NSE_LIVE_TESTS=1 python -m pytest -m live          (PowerShell: $env:NSE_LIVE_TESTS=1)
Only the public candle endpoints are used: no login or API key needed.
"""
import os
from datetime import timedelta

import pandas as pd
import pytest

from src import upstox
from src.market import now_ist

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(os.getenv("NSE_LIVE_TESTS") != "1", reason="set NSE_LIVE_TESTS=1 to run")]


@pytest.fixture(scope="module")
def client():
    return upstox.Upstox()  # public: no token


def test_instrument_list_has_nse_bse_and_indices():
    for t in ("RELIANCE.NS", "TCS.NS", "RELIANCE.BO", "^NSEI", "^BSESN"):
        assert upstox.key_for(t), t


def test_daily_bars_shape_and_adjustment(client):
    today = now_ist().date()
    df = client.daily("RELIANCE.NS", today - timedelta(days=3 * 365), today)
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(df) > 600 and df.index.is_monotonic_increasing and df.index.tz is None
    assert (df["High"] >= df["Low"]).all() and (df["Close"] > 0).all()
    # Split/bonus adjusted: no overnight jump of more than 40% (RELIANCE had a 1:1 bonus in 2024).
    assert (df["Close"].pct_change().abs().dropna() < 0.4).all()


def test_five_minute_history_in_monthly_chunks(client):
    today = now_ist().date()
    df = client.history("RELIANCE.NS", 5, today - timedelta(days=70), today - timedelta(days=1))
    assert len(set(df.index.date)) >= 35                      # spans more than one 28-day window
    assert str(df.index.tz) == "Asia/Kolkata"
    steps = pd.Series(df.index).diff().dropna()
    assert (steps[steps < pd.Timedelta(hours=1)] == pd.Timedelta(minutes=5)).all()
    assert df.between_time("09:15", "15:25").shape[0] == len(df)


def test_today_endpoints_answer(client):
    bar = client.today_bar("RELIANCE.NS")                      # empty before the open / on holidays
    assert bar.empty or list(bar.columns) == ["Open", "High", "Low", "Close", "Volume"]
    cur = client.intraday_today("^NSEI", 5)
    assert cur.empty or cur.index.tz is not None
