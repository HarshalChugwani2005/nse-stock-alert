"""Swing portfolio lifecycle: rebalance -> entry at the next open -> next rebalance -> the old
period closes at the new entry open, after costs, against the equal-weight universe."""
import copy
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src import swing
from src.config import load_config
from src.market import IST

DAYS = pd.bdate_range(end="2026-10-30", periods=420)


def _stock(seed, drift):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(drift, 0.01, len(DAYS))))
    o = c * (1 + r.normal(0, 0.002, len(DAYS)))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.005, "Low": np.minimum(o, c) * 0.995,
                         "Close": c, "Volume": 1e5}, index=DAYS)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(swing, "PORTFOLIO_FILE", tmp_path / "swing_portfolio.json")
    monkeypatch.setattr(swing, "BACKTEST_FILE", tmp_path / "swing_backtest.json")
    monkeypatch.setattr(swing, "RECORD_FILE", tmp_path / "swing_record.csv")
    monkeypatch.setattr(swing, "_is_session", lambda d: d.weekday() < 5)   # plain weekday calendar
    monkeypatch.setattr(swing, "session_finished_today", lambda now: True)
    from src import model as mdl
    sectors = {f"S{i}.NS": ("Oil Gas & Consumable Fuels" if i % 2 else "IT") for i in range(12)}
    monkeypatch.setattr(mdl, "sector_map", lambda cfg: sectors)
    cfg = copy.deepcopy(load_config())
    cfg["swing"] = {**swing.DEFAULTS, "hold_days": 5, "top_n": 3, "require_edge": False}
    # stock i drifts up faster the larger i is -> momentum should pick the highest numbers
    daily = {f"S{i}.NS": _stock(i, 0.0002 * i) for i in range(12)}
    return cfg, daily


def _upto(daily, d):
    return {t: df[df.index <= d] for t, df in daily.items()}


def _now(d):
    return datetime(d.year, d.month, d.day, 16, 0, tzinfo=IST)


def test_session_after_skips_weekends(env):
    from datetime import date
    assert swing.session_after(date(2026, 10, 30), 1) == date(2026, 11, 2)    # Fri -> Mon
    assert swing.session_after(date(2026, 10, 30), 5) == date(2026, 11, 6)


def test_full_lifecycle_and_record(env):
    cfg, daily = env
    s1 = DAYS[-30].date()
    panel = swing.build(cfg, _upto(daily, DAYS[-30]), None)
    bt = swing.backtest(cfg, panel)
    assert bt["calendars"] == 5 and set(bt) >= {"before", "after", "by_year", "turnover"}
    assert swing.due(cfg, _now(s1))                                    # no portfolio yet
    p1 = swing.rebalance(cfg, panel, _now(s1), bt)
    expect = swing.latest(cfg, panel)["ticker"].head(3).tolist()
    assert [x["ticker"] for x in p1["holdings"]] == expect and p1["turnover"] == 1.0
    assert p1["entry_session"] == swing.session_after(s1, 1).isoformat()
    assert p1["next_signal"] == swing.session_after(s1, 5).isoformat()

    entry = pd.Timestamp(p1["entry_session"])
    swing.update(cfg, _upto(daily, entry), entry.date())
    p = swing.load_portfolio()
    assert [x["entry"] for x in p["holdings"]] == pytest.approx(
        [round(float(daily[x["ticker"]].loc[entry, "Open"]), 2) for x in p["holdings"]])

    s2 = pd.Timestamp(p1["next_signal"])
    assert not swing.due(cfg, _now(swing.session_after(s1, 4)))       # not yet
    assert swing.due(cfg, _now(s2.date()))
    p2 = swing.rebalance(cfg, swing.build(cfg, _upto(daily, s2), None), _now(s2.date()), bt)
    exit_d = pd.Timestamp(p2["entry_session"])
    assert p2["closing"]["exit_session"] == p2["entry_session"]
    assert sorted(p2["kept"] + p2["bought"]) == sorted(x["ticker"] for x in p2["holdings"])
    assert p2["turnover"] == pytest.approx(len(p2["bought"]) / 3, abs=0.01)

    closed = swing.update(cfg, _upto(daily, exit_d), exit_d.date())
    assert len(closed) == 1 and "closing" not in swing.load_portfolio()
    held = p["holdings"]
    gross = np.mean([daily[x["ticker"]].loc[exit_d, "Open"] / x["entry"] - 1 for x in held])
    bench = np.mean([df.loc[exit_d, "Open"] / df.loc[entry, "Open"] - 1 for df in daily.values()])
    r = closed[0]
    assert r["gross_pct"] == pytest.approx(gross * 100, abs=0.01)
    assert r["net_pct"] == pytest.approx(gross * 100 - 0.3 * 1.0, abs=0.01)   # first period: full turnover
    assert r["bench_pct"] == pytest.approx(bench * 100, abs=0.01)
    rec = swing.load_record()
    assert len(rec) == 1 and rec["exit_session"].iloc[0] == exit_d.date().isoformat()
    assert swing.update(cfg, _upto(daily, exit_d), exit_d.date()) == []       # recorded once


def test_messages_escape_html_and_status(env):
    cfg, daily = env
    d = DAYS[-30]
    panel = swing.build(cfg, _upto(daily, d), None)
    bt = swing.backtest(cfg, panel)
    port = swing.rebalance(cfg, panel, _now(d.date()), bt)
    msg = swing.format_rebalance(port, bt)
    assert "Oil Gas &amp; Consumable Fuels" in msg and "Buy at the open on" in msg
    assert "&" not in msg.replace("&amp;", "")                                 # nothing unescaped
    st = swing.format_status(port, swing.load_record())
    assert "buy at the open on" in st


def test_engine_rebalances_once_after_the_close(env, sandbox, monkeypatch):
    cfg, daily = env
    from src import live
    monkeypatch.setattr(live.mdl, "load", lambda name: None)
    d = DAYS[-30]
    monkeypatch.setattr(swing, "load_universe_daily", lambda c: (_upto(daily, d), None))
    monkeypatch.setattr(live, "session_finished_today", lambda now: True)
    eng = live.LiveEngine(cfg)
    early = _now(d.date()).replace(hour=15, minute=50)
    assert eng.maybe_swing(early) is False                          # before send_at (16:00)
    now = _now(d.date()).replace(minute=5)
    assert eng.maybe_swing(now) is True
    assert "Swing portfolio" in sandbox["sent"][-1] and swing.load_portfolio() is not None
    n = len(sandbox["sent"])
    assert eng.maybe_swing(now) is False and len(sandbox["sent"]) == n  # once per day


def test_market_regime_200dma():
    idx = pd.date_range("2025-01-01", periods=220, freq="B")
    up_df = pd.DataFrame({"Close": np.linspace(100, 200, 220)}, index=idx)
    down_df = pd.DataFrame({"Close": np.linspace(200, 100, 220)}, index=idx)
    assert swing.market_regime(up_df)[0] is True
    assert swing.market_regime(down_df)[0] is False
    assert swing.market_regime(up_df.iloc[:50]) == (None, "")


def test_select_holdings_buffer_and_regime_and_vol_scaled(env):
    ranked = ["A", "B", "C", "D", "E", "F"]
    # Hard cut without buffer picks A, B
    assert swing.select_holdings(ranked, ["D", "F"], top_n=2, buffer_n=2) == ["A", "B"]
    # With buffer_n=4, D is in top 4 so kept; F is outside so replaced by A
    assert swing.select_holdings(ranked, ["D", "F"], top_n=2, buffer_n=4) == ["D", "A"]

    idx = pd.date_range("2025-01-01", periods=220, freq="B")
    assert swing.regime_exposure(pd.Series(np.linspace(100, 200, 220), index=idx)) == 1.0
    assert swing.regime_exposure(pd.Series(np.linspace(200, 100, 220), index=idx), below_ma_exposure=0.5) == 0.5
    assert swing.regime_exposure(pd.Series(np.linspace(200, 100, 50), index=idx[:50])) == 1.0

    close = pd.DataFrame({"A": np.linspace(100, 150, 270)}, index=pd.date_range("2025-01-01", periods=270, freq="B"))
    vs = swing.vol_scaled_score(close)
    assert vs["A"].notna().iloc[-1]

    # Regression check: explicit defaults reproduce identical backtest numbers
    cfg, daily = env
    panel = swing.build(cfg, _upto(daily, DAYS[-30]), None)
    bt_implicit = swing.backtest(cfg, panel)
    cfg_exp = {**cfg, "swing": {**cfg["swing"], "buffer_n": 20,
                                "regime_filter": False, "below_ma_exposure": 0.5, "score": "raw"}}
    bt_explicit = swing.backtest(cfg_exp, panel)
    assert bt_implicit["all"] == bt_explicit["all"] and bt_implicit["turnover"] == bt_explicit["turnover"]


def test_universe_mode_turnover_filters_by_adv(env):
    cfg, daily = env
    # Give the first 12 tickers high volume so turnover_top_n=12 excludes the last 3
    names = list(daily.keys())
    for i, t in enumerate(names):
        daily[t]["Volume"] = 1_000_000.0 if i < 12 else 10.0
    panel = swing.build(cfg, _upto(daily, DAYS[-30]), None)
    cfg_to = {**cfg, "swing": {**cfg["swing"], "universe_mode": "turnover", "turnover_top_n": 12, "top_n": 3}}
    day = swing.latest(cfg_to, panel)
    assert len(day) <= 12 and set(day["ticker"]).issubset(set(names[:12]))
    bt = swing.backtest(cfg_to, panel)
    assert bt["calendars"] == 5


def test_tax_rate_reduces_after_tax_cagr(env):
    cfg, daily = env
    panel = swing.build(cfg, _upto(daily, DAYS[-30]), None)
    bt0 = swing.backtest({**cfg, "swing": {**cfg["swing"], "tax_rate": 0.0}}, panel)
    bt20 = swing.backtest({**cfg, "swing": {**cfg["swing"], "tax_rate": 0.20}}, panel)
    assert bt0["all"]["after_tax_pct_per_year"] == bt0["all"]["net_pct_per_year"]
    assert bt20["all"]["after_tax_pct_per_year"] <= bt20["all"]["net_pct_per_year"]
    assert bt20["all"]["gross_pct_per_year"] >= bt20["all"]["net_pct_per_year"]


def test_regime_mode_daily_backtest(env):
    cfg, daily = env
    mkt = pd.DataFrame({"Close": np.linspace(200, 100, len(DAYS)),
                        "Open": np.linspace(200, 100, len(DAYS))}, index=DAYS)
    panel = swing.build(cfg, _upto(daily, DAYS[-30]), mkt)
    bt_reb = swing.backtest({**cfg, "swing": {**cfg["swing"], "regime_filter": True, "regime_mode": "rebalance"}}, panel, mkt=mkt)
    bt_day = swing.backtest({**cfg, "swing": {**cfg["swing"], "regime_filter": True, "regime_mode": "daily"}}, panel, mkt=mkt)
    assert bt_reb["calendars"] == bt_day["calendars"]
    assert "all" in bt_day and bt_day["all"]["net_pct_per_year"] != 0.0


def test_format_rebalance_and_status_with_capital(env):
    cfg, daily = env
    d = DAYS[-30]
    panel = swing.build(cfg, _upto(daily, d), None)
    bt = swing.backtest(cfg, panel)
    port = swing.rebalance(cfg, panel, _now(d.date()), bt)
    msg = swing.format_rebalance(port, bt, capital=300000)
    assert "sh</b>" in msg and "Capital ₹300,000" in msg and "cash left ₹" in msg and "<b>keep</b>" in msg
    st = swing.format_status(port, swing.load_record(), capital=300000)
    assert "sh</b>" in st and "Capital ₹300,000" in st
