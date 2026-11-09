"""Intraday setup research: fills match the back-test, setups fire when they should, scoring."""
import numpy as np
import pandas as pd
import pytest

from src import intraday_research as ir
from src import trader
from src.market import IST

SQ = 15 * 60 + 15


def _walk(days=("2026-11-03", "2026-11-04", "2026-11-05"), seed=1):
    rng = np.random.default_rng(seed)
    parts = []
    for d in days:
        idx = pd.date_range(f"{d} 09:15", periods=75, freq="5min", tz=IST)
        c = 100 + np.cumsum(rng.normal(0, 0.4, 75))
        o = np.r_[c[0], c[:-1]] + rng.normal(0, 0.05, 75)
        parts.append(pd.DataFrame({"Open": o, "High": np.maximum(o, c) + 0.2, "Low": np.minimum(o, c) - 0.2,
                                   "Close": c, "Volume": 1000.0}, index=idx))
    return pd.concat(parts)


def test_fills_match_the_backtest_simulator():
    f = _walk()
    n = len(f)
    rng = np.random.default_rng(7)
    act = np.array(["AVOID"] * n, dtype=object)
    end_min = f.index.hour * 60 + f.index.minute + 5
    ok = np.flatnonzero((end_min >= 9 * 60 + 30) & (end_min < 14 * 60 + 45))
    for i in rng.choice(ok, 25, replace=False):
        act[i] = rng.choice(["BUY", "SELL"])  # isolated one-bar signals: always "fresh"
    risk = np.full(n, 0.8)
    vf = pd.DataFrame({"action": act, "risk": risk, "reward": risk * 1.5}, index=f.index)
    s = trader.settings({"trading": {"exit_on_reverse": False}})
    want = trader.simulate(f, vf, s, 0.1, "A")
    sig = np.where(act == "BUY", 1, np.where(act == "SELL", -1, 0))
    got = ir.run_events(f, sig, risk, risk * 1.5, 0.1, SQ, None, "A")
    assert len(want) > 5
    key = lambda t: (pd.Timestamp(t["entry_time"]), t["side"], round(t["exit"], 6), t["reason"])  # noqa: E731
    assert [key(t) for t in got] == [key(t) for t in want]
    assert [t["net_pct"] for t in got] == pytest.approx([t["net_pct"] for t in want])


def test_time_exit_and_no_target():
    f = _walk(days=("2026-11-03",))
    f[["Open", "High", "Low", "Close"]] = 100.0  # flat: nothing is hit
    sig = np.zeros(len(f), int)
    sig[5] = 1
    tr = ir.run_events(f, sig, np.full(len(f), 1.0), np.full(len(f), np.inf), 0.1, SQ, 12, "A")
    assert len(tr) == 1 and tr[0]["reason"] == "time"
    assert tr[0]["exit_time"] == f.index[6 + 11]  # entry bar + 11 more = 12 bars held
    assert tr[0]["net_pct"] == pytest.approx(-0.1)


def _features(f, mkt_day_ret=0.0):
    from src.features import intraday_features
    d = intraday_features(f)
    d["mkt_day_ret"] = mkt_day_ret
    return d


def test_orb_fires_once_per_day_on_the_first_break():
    idx = pd.date_range("2026-11-04 09:15", periods=75, freq="5min", tz=IST)
    c = np.full(75, 100.0)
    c[8], c[9], c[10] = 100.6, 99.0, 100.8  # 09:55 bar breaks the 30-min range up; later breaks ignored
    f = pd.DataFrame({"Open": c, "High": c + 0.1, "Low": c - 0.1, "Close": c, "Volume": 1000.0}, index=idx)
    sig = ir.signals(_features(f), 9 * 60 + 25, 14 * 60 + 45)["ORB 30m"]
    assert list(np.flatnonzero(sig)) == [8] and sig[8] == 1


def test_gap_and_relative_strength_setups():
    prev = pd.date_range("2026-11-03 09:15", periods=75, freq="5min", tz=IST)
    today = pd.date_range("2026-11-04 09:15", periods=75, freq="5min", tz=IST)
    c = np.r_[np.full(75, 100.0), np.linspace(102, 110, 75)]  # gaps up 2% and keeps going
    o = np.r_[np.full(75, 100.0), 102.0, c[75:-1]]
    f = pd.DataFrame({"Open": o, "High": np.maximum(o, c) + 0.05, "Low": np.minimum(o, c) - 0.05, "Close": c,
                      "Volume": 1000.0}, index=prev.append(today))
    sigs = ir.signals(_features(f, mkt_day_ret=0.0), 9 * 60 + 25, 14 * 60 + 45)
    at930 = 75 + 2  # the 09:25 bar closes at 09:30
    assert list(np.flatnonzero(sigs["gap and go"])) == [at930] and sigs["gap and go"][at930] == 1
    assert not sigs["gap fade"].any()
    at1015 = 75 + 11
    assert list(np.flatnonzero(sigs["rel. strength"])) == [at1015]  # ~1.2% up since the open, NIFTY flat


def test_score_marks_promising_only_with_a_confirmed_edge():
    sess = [f"2026-{m:02d}-{d:02d}" for m in (1, 2, 3, 4) for d in range(1, 21)]
    rng = np.random.default_rng(3)
    good = pd.DataFrame({"session": sess * 3, "net_pct": 0.3 + rng.normal(0, 0.3, len(sess) * 3)})
    good["gross_pct"] = good["net_pct"] + 0.1
    r = ir.score(good, sess)
    assert r["promising"] and r["select"]["t_daily"] > 2 and len(r["by_period_net_pct"]) == 4
    late_fail = good.copy()
    late_fail.loc[late_fail["session"] >= "2026-04-01", "net_pct"] -= 1.0  # edge gone in P4
    assert not ir.score(late_fail, sess)["promising"]


def test_format_results_handles_empty_and_rows():
    assert "no trades" in ir.format_results({"ranked": []})
    sess = [f"2026-01-{d:02d}" for d in range(1, 29)]
    tr = pd.DataFrame({"session": sess, "net_pct": 0.1, "gross_pct": 0.2})
    row = {"setup": "ORB 30m, ATR", **ir.score(tr, sess), "long_net_pct": 0.1, "short_net_pct": None}
    txt = ir.format_results({"ranked": [row], "span": "a to b", "sessions": 28, "stocks": 1, "cost_pct": 0.18})
    assert "ORB 30m" in txt and "Promising" in txt
