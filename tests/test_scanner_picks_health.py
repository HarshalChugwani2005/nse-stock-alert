"""Market scanner, live pick tracking and the stale-feed alarm (no network)."""
import json
from datetime import datetime, timedelta

import pandas as pd
import pytest

from src import health, live, pickwatch, scanner
from src.market import IST

SC = {"enabled": True, "universe": "nifty200", "min_turnover_cr": 25, "min_rvol": 2.0, "min_move_atr": 1.0,
      "max_promoted": 2, "hold_minutes": 45, "skip_first_minutes": 5, "every_seconds": 30, "alert": True}


def dt(s):
    return datetime.fromisoformat(s).replace(tzinfo=IST)


BASE = {"prev_close": 100.0, "prev_high": 101.0, "prev_low": 99.0, "avg_vol": 1_000_000,
        "turnover_cr": 100.0, "atr_pct": 2.0}


# ---------------------------------------------------------------- scanner
def test_volume_curve_is_monotone_and_complete():
    pts = [scanner.cum_volume_fraction(m) for m in range(0, 400, 5)]
    assert pts == sorted(pts) and pts[0] == 0 and pts[-1] == 1.0
    assert 0.2 < scanner.cum_volume_fraction(60) < 0.3


def test_evaluate_flags_only_liquid_unusual_moves():
    # 60 min in: ~25% of a normal day's volume is expected; 750k = 3x normal. +3% = 1.5 ATR.
    q = {"price": 103.0, "open": 100.5, "volume": 750_000, "upper_circuit": 120, "lower_circuit": 80}
    r = scanner.evaluate("ABC.NS", q, BASE, 60, SC)
    assert r["hot"] and r["direction"] == "up" and r["broke"] == "prev_high"
    assert r["rvol"] == pytest.approx(3.0, rel=0.01) and r["move_atr"] == pytest.approx(1.5)
    assert not scanner.evaluate("ABC.NS", q, {**BASE, "turnover_cr": 5}, 60, SC)["hot"]          # illiquid
    assert not scanner.evaluate("ABC.NS", {**q, "upper_circuit": 103.0}, BASE, 60, SC)["hot"]   # at circuit
    assert not scanner.evaluate("ABC.NS", {**q, "volume": 300_000}, BASE, 60, SC)["hot"]        # normal volume
    assert not scanner.evaluate("ABC.NS", {**q, "price": 100.8}, BASE, 60, SC)["hot"]           # small move
    assert scanner.evaluate("ABC.NS", {"price": None}, BASE, 60, SC) is None


def test_compute_baseline_uses_only_completed_days(bars):
    idx = pd.date_range("2026-10-01", periods=25, freq="B")
    df = pd.DataFrame({"Open": 100.0, "High": 102.0, "Low": 98.0, "Close": 100.0, "Volume": 1e6}, index=idx)
    df.loc[idx[-1], ["High", "Volume"]] = [150.0, 9e9]  # "today": must be ignored
    b = scanner.compute_baseline({"X.NS": df}, idx[-1].date())["X.NS"]
    assert b["prev_high"] == 102.0 and b["avg_vol"] == 1e6 and b["atr_pct"] == pytest.approx(4.0)
    assert b["turnover_cr"] == pytest.approx(100 * 1e6 / 1e7)


def test_load_universe_parses_and_falls_back_to_cache(sandbox, monkeypatch):
    csv = ("Company Name,Industry,Symbol,Series,ISIN Code\nABB India Ltd.,Capital Goods,ABB,EQ,INE117A01022\n"
           "M&M Ltd.,Automobile,M&M,EQ,INE101A01026\nOdd Ltd.,X,ODD,BE,INE0\n")

    class R:
        status_code, text = 200, csv
    monkeypatch.setattr(scanner.requests, "get", lambda *a, **k: R())
    u = scanner.load_universe("nifty200")
    assert [x["ticker"] for x in u] == ["ABB.NS", "M&M.NS"] and u[1]["industry"] == "Automobile"

    def boom(*a, **k):
        raise scanner.requests.ConnectionError("offline")
    monkeypatch.setattr(scanner.requests, "get", boom)
    assert len(scanner.load_universe("nifty200", max_age_days=0)) == 2   # stale cache beats nothing
    with pytest.raises(ValueError):
        scanner.load_universe("sensex")


class QuoteClient:
    def __init__(self, quotes):
        self.q = quotes

    def quotes(self, tickers):
        return {t: v for t, v in self.q.items() if t in tickers}


def _scanner(monkeypatch, tickers):
    s = scanner.Scanner({"scanner": SC})
    monkeypatch.setattr(scanner, "load_universe", lambda name: [{"ticker": t, "symbol": t[:-3], "name": t,
                                                                 "industry": "X"} for t in tickers])
    monkeypatch.setattr(scanner, "load_baseline", lambda tk, name, today: {t: dict(BASE) for t in tk})
    return s


def test_scanner_promotes_alerts_once_and_expires(sandbox, monkeypatch):
    tickers = ["HOT1.NS", "HOT2.NS", "HOT3.NS", "WL.NS", "CALM.NS"]
    s = _scanner(monkeypatch, tickers)
    hot = {"price": 104.0, "open": 101, "volume": 900_000}
    c = QuoteClient({"HOT1.NS": {**hot, "volume": 1_200_000}, "HOT2.NS": hot, "HOT3.NS": {**hot, "price": 103.0},
                     "WL.NS": hot, "CALM.NS": {"price": 100.2, "open": 100, "volume": 100_000}})
    t0 = dt("2026-11-05 10:15")
    sigs = s.run(t0, c, watchlist=["WL.NS"])
    assert [x["ticker"] for x in sigs] == ["HOT1.NS", "HOT2.NS"]          # max_promoted=2, best first
    assert all(x["once_per_day"] and x["kind"] == "scanner" for x in sigs)
    assert set(s.promoted_tickers()) == {"HOT1.NS", "HOT2.NS"}             # watchlist stock not promoted
    assert s.run(t0 + timedelta(seconds=30), c, ["WL.NS"]) == []            # no repeat alert
    saved = json.loads(scanner.SCANNER_FILE.read_text())
    assert saved["breadth"]["advances"] == 5 and saved["promoted"]["HOT1.NS"]
    c.q = {t: {"price": 100.1, "open": 100, "volume": 200_000} for t in tickers}   # everything calms down
    s.run(t0 + timedelta(minutes=20), c, ["WL.NS"])
    assert len(s.promoted) == 2                                            # held for hold_minutes
    s.run(t0 + timedelta(minutes=70), c, ["WL.NS"])
    assert s.promoted == {}
    text = scanner.format_movers(s.result)
    assert "Breadth: 5 up" in text and "Nothing unusual" in text


def test_scanner_due_respects_open_and_interval():
    s = scanner.Scanner({"scanner": SC})
    assert not s.due(dt("2026-11-05 09:17"), live=True)          # first 5 minutes skipped
    assert s.due(dt("2026-11-05 09:21"), live=True)
    s.last_run = dt("2026-11-05 09:21")
    assert not s.due(dt("2026-11-05 09:21:20"), live=True) and s.due(dt("2026-11-05 09:21:31"), live=True)
    assert not s.due(dt("2026-11-05 09:24"), live=False)        # not logged in: every 5 minutes


# ---------------------------------------------------------------- live pick tracking
def _write_picks(dirpath, day, mode, picks, generated_at):
    (dirpath / f"picks_{day.replace('-', '')}.json").write_text(json.dumps(
        {"generated_at": generated_at, "session": day, "mode": mode, "picks": picks}))


PICK = {"ticker": "TCS.NS", "entry": 100.0, "stop": 98.0, "target": 103.0}


def test_live_pick_hits_target_once(sandbox):
    _write_picks(sandbox["dir"], "2026-11-05", "live", [PICK, {**PICK, "ticker": "INFY.NS"}],
                 "2026-11-05T09:35:00+05:30")
    pw = pickwatch.PickWatch({"tracking": {"cost_pct": 0.1}})
    now = dt("2026-11-05 10:00")
    assert pw.sync(now) and not pw.sync(now)                     # loads once
    assert pw.on_prices({"TCS.NS": 101.0, "INFY.NS": 99.0}, now) == []
    assert pw.picks()[0]["pnl_pct"] == pytest.approx(1.0)
    ev = pw.on_prices({"TCS.NS": 103.4, "INFY.NS": 97.5}, now + timedelta(minutes=5))
    assert [(e["ticker"], e["type"]) for e in ev] == [("TCS.NS", "target"), ("INFY.NS", "stop")]
    assert ev[0]["net"] == pytest.approx(2.9) and ev[1]["level"] == 98.0
    assert pw.on_prices({"TCS.NS": 104.0}, now + timedelta(minutes=6)) == []
    txt = pickwatch.format_event(ev[0], 0.1)
    assert "Pick hit target: TCS" in txt and "traded ₹103.40" in txt and "+2.90% after costs" in txt
    assert "🎯 TCS" in pickwatch.format_live(pw.data)


def test_next_session_pick_enters_at_open_and_bars_catch_spikes(sandbox, bars):
    _write_picks(sandbox["dir"], "2026-11-05", "next_session", [PICK], "2026-11-04T19:00:00+05:30")
    pw = pickwatch.PickWatch({"tracking": {"cost_pct": 0.1}})
    now = dt("2026-11-05 09:31")
    pw.sync(now)
    assert pw.picks()[0]["status"] == "waiting"
    b = bars("2026-11-05", [101.0, 101.5, 102.0])                # opens at 101 -> stop 99, target 104
    b.iloc[1, b.columns.get_loc("High")] = 104.5                 # spike between two price checks
    ev = pw.on_bars({"TCS.NS": b}, now)
    assert [e["type"] for e in ev] == ["entered", "target"]
    p = pw.picks()[0]
    assert (p["entry"], p["stop"], p["target"], p["exit"]) == (101.0, 99.0, 104.0, 104.0)


def test_stop_counts_first_when_one_bar_touches_both(sandbox, bars):
    _write_picks(sandbox["dir"], "2026-11-05", "live", [PICK], "2026-11-05T09:35:00+05:30")
    pw = pickwatch.PickWatch({})
    pw.sync(dt("2026-11-05 10:00"))
    b = bars("2026-11-05", [100.0] * 6)
    b.iloc[5, b.columns.get_loc("High")] = 104
    b.iloc[5, b.columns.get_loc("Low")] = 97
    ev = pw.on_bars({"TCS.NS": b}, dt("2026-11-05 10:00"))
    assert [e["type"] for e in ev] == ["stop"]


def test_regenerated_picks_rebuild_without_repeating_alerts(sandbox):
    _write_picks(sandbox["dir"], "2026-11-05", "live", [PICK], "2026-11-05T09:35:00+05:30")
    pw = pickwatch.PickWatch({})
    now = dt("2026-11-05 10:00")
    pw.sync(now)
    assert len(pw.on_prices({"TCS.NS": 103.5}, now)) == 1
    _write_picks(sandbox["dir"], "2026-11-05", "live", [PICK], "2026-11-05T10:05:00+05:30")
    assert pw.sync(now + timedelta(minutes=6))
    assert pw.on_prices({"TCS.NS": 103.5}, now + timedelta(minutes=7)) == []   # already announced today



def test_entered_evening_picks_survive_empty_live_picks(sandbox, bars):
    """09:35 live picks (here: none, model edge blocked) must not drop picks already entered at the open."""
    _write_picks(sandbox["dir"], "2026-11-05", "next_session", [PICK], "2026-11-04T19:00:00+05:30")
    pw = pickwatch.PickWatch({})
    pw.sync(dt("2026-11-05 09:31"))
    assert [e["type"] for e in pw.on_bars({"TCS.NS": bars("2026-11-05", [101.0, 101.2])},
                                          dt("2026-11-05 09:31"))] == ["entered"]
    _write_picks(sandbox["dir"], "2026-11-05", "live", [], "2026-11-05T09:35:00+05:30")
    assert pw.sync(dt("2026-11-05 09:36"))
    assert pw.open_tickers() == ["TCS.NS"] and pw.picks()[0]["entry"] == 101.0
    ev = pw.on_prices({"TCS.NS": 104.2}, dt("2026-11-05 10:00"))
    assert [e["type"] for e in ev] == ["target"]


# ---------------------------------------------------------------- stale-feed alarm
def test_feed_monitor_alarm_once_and_recovery(sandbox):
    sent = []
    m = health.FeedMonitor({"health": {"stale_seconds": 60}}, send=sent.append)
    t = dt("2026-11-05 11:00")
    m.fail("ltp", "timeout", t)
    assert m.check(t + timedelta(seconds=30)) == [] and sent == []
    assert m.check(t + timedelta(seconds=61)) == ["ltp"] and "Live prices stopped updating" in sent[0]
    m.fail("ltp", "timeout", t + timedelta(seconds=70))
    assert m.check(t + timedelta(seconds=90)) == [] and len(sent) == 1       # no repeat
    m.ok("ltp", t + timedelta(minutes=3))
    assert "updating again" in sent[1] and "after 3 min" in sent[1]
    m.fail("ltp", "blip", t + timedelta(minutes=4))
    m.ok("ltp", t + timedelta(minutes=4, seconds=10))                        # short blip: silent
    assert len(sent) == 2
    assert json.loads(health.HEALTH_FILE.read_text())["problems"] == {}


def test_feed_monitor_frozen_prices_and_silent_reset(sandbox):
    sent = []
    m = health.FeedMonitor({"health": {"frozen_minutes": 3}}, send=sent.append)
    t = dt("2026-11-05 11:00")
    for i in range(0, 200, 5):
        m.prices({"A": 1.0, "B": 2.0}, t + timedelta(seconds=i))
        m.check(t + timedelta(seconds=i))
    assert len(sent) == 1 and "frozen" in sent[0] and "since 11:00" in sent[0]
    m.reset(t + timedelta(hours=5))
    assert m.problems == {} and len(sent) == 1                               # no overnight "recovered"
    m2 = health.FeedMonitor({"health": {"enabled": False}}, send=sent.append)
    m2.fail("auth", "x", t)
    m2.check(t)
    assert len(sent) == 1                                                    # alarm switched off


def test_engine_bar_staleness_check(sandbox, bars):
    eng = live.LiveEngine.__new__(live.LiveEngine)
    eng.cfg = {"health": {"bars_grace_minutes": 5}}
    eng.health = health.FeedMonitor(eng.cfg, send=lambda s: None)
    live.LAST_SOURCE.update(source="upstox")
    fresh = bars("2026-11-05", [1.0] * 24)                                  # last bar 11:10
    eng._check_bars({"A": fresh}, dt("2026-11-05 11:16"), 5)
    assert "bars" not in eng.health.problems
    eng._check_bars({"A": fresh}, dt("2026-11-05 11:40"), 5)
    assert "bars" in eng.health.problems and "11:10" in eng.health.problems["bars"]["detail"]
    eng.health.problems.clear()
    eng._check_bars({}, dt("2026-11-05 11:40"), 5)
    assert "bars" in eng.health.problems
