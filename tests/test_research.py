"""Strategy research harness: forward returns, rebalancing and costs must be exactly right,
or every comparison it prints is wrong."""
import numpy as np
import pandas as pd
import pytest

from src import research


def _daily(seed, n=400):
    r = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-11-04", periods=n)
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.015, n)))
    o = c * (1 + r.normal(0, 0.003, n))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.01, "Low": np.minimum(o, c) * 0.99,
                         "Close": c, "Volume": r.integers(10_000, 50_000, n).astype(float)}, index=idx)


def test_forward_returns_start_at_the_next_open():
    d = _daily(1)
    p = research.build_panel({"A.NS": d, "B.NS": _daily(2)}, None, {})
    a = p[p["ticker"] == "A.NS"]
    t = a.index[10]
    i = d.index.get_loc(t)
    assert a.loc[t, "fwd_1i"] == pytest.approx(d["Close"].iloc[i + 1] / d["Open"].iloc[i + 1] - 1, rel=1e-5)
    assert a.loc[t, "fwd_5"] == pytest.approx(d["Open"].iloc[i + 6] / d["Open"].iloc[i + 1] - 1, rel=1e-5)
    assert a.loc[t, "mom_252_21"] == pytest.approx(d["Close"].iloc[i - 21] / d["Close"].iloc[i - 252] - 1, rel=1e-5)
    assert np.isnan(a["fwd_20"].iloc[-1])                      # no future: no label


def test_portfolio_rebalances_every_h_days_and_charges_turnover():
    days = pd.bdate_range("2026-01-01", periods=10)
    rows = []
    for k, d in enumerate(days):
        for j in range(8):
            # stock 0 is always the best; the 2nd pick alternates between stocks 1 and 2 by period
            score = {0: 9, 1: 5 if (k // 5) % 2 == 0 else 1, 2: 1 if (k // 5) % 2 == 0 else 5}.get(j, 0)
            rows.append({"date": d, "ticker": f"S{j}", "score": score, "fold": 0, "fwd_5": 0.01 * (j == 0)})
    sc = pd.DataFrame(rows).set_index("date")
    pf = research._portfolio(sc, 5, 2)
    assert list(pf["date"]) == [days[0], days[5]]              # one rebalance per 5 sessions
    assert pf["gross"].tolist() == pytest.approx([0.005, 0.005])
    assert pf["turnover"].tolist() == [1.0, 0.5]               # second time only one name changed
    cost = research.DELIVERY_COST_PCT / 100
    assert pf["net"].tolist() == pytest.approx([0.005 - cost, 0.005 - cost * 0.5])
    assert pf["bench"].tolist() == pytest.approx([0.01 / 8, 0.01 / 8])


def test_intraday_strategy_pays_full_cost_every_day():
    days = pd.bdate_range("2026-01-01", periods=3)
    sc = pd.DataFrame([{"date": d, "ticker": f"S{j}", "score": -j, "fold": 0, "fwd_1i": 0.0}
                       for d in days for j in range(4)]).set_index("date")
    pf = research._portfolio(sc, 1, 1)
    assert pf["net"].tolist() == pytest.approx([-research.INTRADAY_COST_PCT / 100] * 3)
