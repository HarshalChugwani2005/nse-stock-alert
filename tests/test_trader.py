"""Intraday trade engine: entries, exits, square-off, forward record, PAPER/LIVE label, back-test."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src import trader, verdict
from src.market import IST

CFG = {"trading": {"costs": {"model": "flat"}}, "tracking": {"cost_pct": 0.1}, "verdict": {}}


def cfg_with(**trading):
    return {**CFG, "trading": {**CFG["trading"], **trading}}


def dt(s):
    return datetime.fromisoformat(s).replace(tzinfo=IST)


@pytest.fixture
def tsand(tmp_path, monkeypatch):
    monkeypatch.setattr(trader, "LIVE_FILE", tmp_path / "trades_live.json")
    monkeypatch.setattr(trader, "RECORD_FILE", tmp_path / "trades.csv")
    return tmp_path


def warm(t, tickers, when):
    """An earlier scan of the session that saw these stocks as AVOID, so a later BUY/SELL is fresh."""
    assert t.on_scan({k: row("AVOID") for k in tickers}, dt(when), model_ok=False) == []


def row(action, price=100.0, stop=None, target=None, prob=None, score=3):
    if stop is None and action == "BUY":
        stop, target = 99.0, 101.67
    if stop is None and action == "SELL":
        stop, target = 101.0, 98.33
    return {"price": price, "p_up_30m": prob,
            "verdict": {"action": action, "score": score, "stop": stop, "target": target, "reasons": ["x"]}}


def test_long_entry_then_target_from_live_price(tsand):
    t = trader.Trader(CFG)
    warm(t, ["A.NS"], "2026-11-06 09:55")
    ev = t.on_scan({"A.NS": row("BUY")}, dt("2026-11-06 10:00"), model_ok=False)
    assert [e["type"] for e in ev] == ["entry"] and ev[0]["pos"]["side"] == "long"
    assert ev[0]["pos"]["mode"] == "PAPER"
    assert t.on_prices({"A.NS": 101.0}, dt("2026-11-06 10:01")) == []
    ev = t.on_prices({"A.NS": 101.9}, dt("2026-11-06 10:02"))
    p = ev[0]["pos"]
    assert p["reason"] == "target" and p["exit"] == pytest.approx(101.67)
    assert p["net_pct"] == pytest.approx(1.67 - 0.1, abs=1e-3)
    rec = trader.load_record()
    assert len(rec) == 1 and rec.iloc[0]["side"] == "long"


def test_short_stop_and_messages(tsand):
    t = trader.Trader(CFG)
    warm(t, ["B.NS"], "2026-11-06 09:55")
    ev = t.on_scan({"B.NS": row("SELL")}, dt("2026-11-06 10:00"), model_ok=False)
    assert "SHORT SELL B" in trader.format_event(ev[0]) and "PAPER" in trader.format_event(ev[0])
    ev = t.on_prices({"B.NS": 101.2}, dt("2026-11-06 10:05"))
    p = ev[0]["pos"]
    assert p["reason"] == "stop" and p["gross_pct"] == pytest.approx(-1.0)
    assert "BUY TO COVER B" in trader.format_event(ev[0])


def test_signal_must_be_fresh_no_reentry_after_stop(tsand):
    t = trader.Trader(CFG)
    warm(t, ["A.NS"], "2026-11-06 09:55")
    t.on_scan({"A.NS": row("BUY")}, dt("2026-11-06 10:00"), model_ok=False)
    t.on_prices({"A.NS": 98.0}, dt("2026-11-06 10:02"))  # stopped
    assert t.on_scan({"A.NS": row("BUY", price=98.5, stop=97.5, target=100.0)},
                     dt("2026-11-06 10:05"), model_ok=False) == []
    t.on_scan({"A.NS": row("AVOID")}, dt("2026-11-06 10:10"), model_ok=False)
    ev = t.on_scan({"A.NS": row("BUY")}, dt("2026-11-06 10:15"), model_ok=False)
    assert ev and ev[0]["type"] == "entry"


def test_reverse_exit_and_model_rules(tsand):
    t = trader.Trader(CFG)
    warm(t, ["A.NS"], "2026-11-06 09:55")
    t.on_scan({"A.NS": row("BUY")}, dt("2026-11-06 10:00"), model_ok=False)
    ev = t.on_scan({"A.NS": row("SELL", price=99.5)}, dt("2026-11-06 10:05"), model_ok=False)
    assert ev[0]["type"] == "exit" and ev[0]["pos"]["reason"] == "reverse"
    # A fresh SELL on the stock just exited is a new signal: stop-and-reverse into a short.
    assert len(ev) == 2 and ev[1]["type"] == "entry" and ev[1]["pos"]["side"] == "short"
    # Model with an edge must agree; and a model turning exits.
    assert trader.entry_side(row("BUY")["verdict"], 0.4, True, trader.settings(CFG)) is None
    assert trader.entry_side(row("BUY")["verdict"], 0.4, False, trader.settings(CFG)) == "long"
    pos = {"side": "long"}
    assert trader.exit_reason(pos, {"action": "BUY"}, 0.3, True, trader.settings(CFG)) == "model"
    assert trader.exit_reason(pos, {"action": "BUY"}, 0.3, False, trader.settings(CFG)) is None


def test_window_limits_and_square_off(tsand):
    t = trader.Trader(cfg_with(max_open=1, short=False))
    pre = {"A.NS": row("BUY"), "B.NS": row("AVOID"), "C.NS": row("AVOID"), "D.NS": row("AVOID")}
    assert t.on_scan(pre, dt("2026-11-06 09:20"), model_ok=False) == []  # before 09:30
    ev = t.on_scan({"A.NS": row("BUY"), "B.NS": row("BUY"), "C.NS": row("SELL"), "Z.NS": row("BUY")},
                   dt("2026-11-06 10:00"), model_ok=False)
    # A was already BUY at 09:20 (stale), Z is seen for the first time, C is a short (off), B fits max_open 1.
    assert [e["pos"]["ticker"] for e in ev] == ["B.NS"]
    assert t.on_scan({"D.NS": row("BUY")}, dt("2026-11-06 14:50"), model_ok=False) == []  # after 14:45
    ev = t.on_prices({"B.NS": 100.4}, dt("2026-11-06 15:15"))
    assert ev[0]["pos"]["reason"] == "squareoff" and ev[0]["pos"]["exit"] == 100.4


def test_bars_catch_spikes_and_stale_positions_close(tsand, bars):
    t = trader.Trader(CFG)
    warm(t, ["A.NS", "B.NS"], "2026-11-06 09:55")
    t.on_scan({"A.NS": row("BUY")}, dt("2026-11-06 10:00:03"), model_ok=False)
    b = bars("2026-11-06", [100.0] * 12, start="09:55")
    b.loc[b.index[2], "Low"] = 98.5  # 10:05 bar dips through the stop
    ev = t.on_bars({"A.NS": b}, dt("2026-11-06 10:20"))
    assert ev and ev[0]["pos"]["reason"] == "stop"
    t.on_scan({"B.NS": row("SELL")}, dt("2026-11-06 11:00"), model_ok=False)
    # Engine was down at the close; next morning the leftover position is closed and recorded.
    t2 = trader.Trader(CFG)
    ev = t2.on_scan({}, dt("2026-11-09 09:40"), model_ok=False)
    assert ev and ev[0]["pos"]["reason"] == "close" and ev[0]["pos"]["ticker"] == "B.NS"
    assert len(trader.load_record()) == 2


def test_paper_label_until_proven(tsand):
    s = trader.settings(CFG)
    assert trader.mode_label(CFG)[0] == "PAPER"
    rows = [{"session": f"2026-10-{d:02d}", "ticker": "A.NS", "side": "long", "entry_time": f"2026-10-{d:02d}T10:0{k}",
             "net_pct": 0.2} for d in range(1, 22) for k in range(2)]
    trader.append_record(rows)
    ok, why = trader.proven(trader.stats(), s)
    assert ok, why
    assert trader.mode_label(CFG)[0] == "LIVE"
    assert trader.mode_label({**CFG, "trading": {"mode": "paper"}})[0] == "PAPER"
    trader.append_record([{**r, "net_pct": -0.5, "entry_time": r["entry_time"] + "x"} for r in rows])
    assert trader.mode_label(CFG)[0] == "PAPER"  # record turned negative: back to paper


def test_proven_rejects_noisy_positive_mean(tsand):
    # Positive mean (+0.10%), 22 sessions, 44 trades, but high day-to-day variance -> 95% LCB <= 0 -> PAPER
    rows = []
    for d in range(1, 23):
        val = 1.1 if d % 2 == 0 else -0.9  # mean +0.10%, std ~1.02% -> SE ~0.22% -> LCB < 0
        for k in range(2):
            rows.append({"session": f"2026-10-{d:02d}", "ticker": "A.NS", "side": "long",
                         "entry_time": f"2026-10-{d:02d}T10:0{k}", "net_pct": val})
    trader.append_record(rows)
    ok, why = trader.proven(trader.stats(), trader.settings(CFG))
    assert not ok and "statistically significant" in why
    assert trader.mode_label(CFG)[0] == "PAPER"


def test_on_bars_handles_naive_now(tsand, bars):
    tr = trader.Trader(CFG)
    b = bars("2026-11-06", [100.0, 101.0, 102.0])
    naive_now = datetime(2026, 11, 6, 9, 30)
    assert tr.on_bars({"TCS.NS": b}, naive_now) == []


def test_vectorised_verdict_matches_decide():
    rng = np.random.default_rng(0)
    n = 300
    idx = pd.date_range("2026-11-06 09:15", periods=n, freq="5min", tz=IST)
    f = pd.DataFrame({"Close": 100 + rng.normal(0, 1, n), "vwap": 100 + rng.normal(0, 1, n),
                      "ema9": 100 + rng.normal(0, 1, n), "ema21": 100 + rng.normal(0, 1, n),
                      "macd_hist": rng.normal(0, 1, n), "rsi": rng.uniform(10, 90, n),
                      "vol_ratio": rng.uniform(0, 3, n), "atr": rng.uniform(0.1, 1, n)}, index=idx)
    trend = pd.Series(rng.choice([True, False], n), index=idx)
    vf = trader.verdict_frame(f, trend)
    for i in range(0, n, 7):
        r = f.iloc[i]
        mins = (idx[i].hour * 60 + idx[i].minute + 5) - (9 * 60 + 15)
        d = verdict.decide(r.to_dict(), daily_trend_up=bool(trend.iloc[i]), mins_since_open=mins)
        assert vf["action"].iloc[i] == d["action"], i
        if d["stop"] is not None:
            assert abs(r["Close"] - d["stop"]) == pytest.approx(vf["risk"].iloc[i], abs=0.01)


def test_simulate_enters_next_open_and_squares_off(bars):
    b = bars("2026-11-06", np.linspace(100, 103, 75))  # steady climb all day
    f = b.assign(vwap=99.0, ema9=101.0, ema21=100.0, macd_hist=1.0, rsi=60.0, vol_ratio=1.0, atr=5.0)
    f.loc[f.index[:2], "macd_hist"] = -1.0  # AVOID on the 09:15 and 09:20 bars, BUY from the 09:25 bar
    vf = trader.verdict_frame(f, None)
    tr = trader.simulate(f, vf, trader.settings({"trading": {"short": False}}), 0.1, "A.NS")
    assert len(tr) == 1
    t = tr[0]
    assert pd.Timestamp(t["entry_time"]).strftime("%H:%M") == "09:30"  # signal at the 09:25 bar's close
    assert t["reason"] == "squareoff" and pd.Timestamp(t["exit_time"]).strftime("%H:%M") == "15:10"
    assert t["net_pct"] == pytest.approx(t["gross_pct"] - 0.1) and t["gross_pct"] > 0


def test_first_scan_after_a_start_only_records(tsand):
    """The 11:05 restart case: five stocks already BUY/SELL are stale, not five fresh signals."""
    t = trader.Trader(cfg_with(max_same_side=0))
    state = {f"S{i}.NS": row("SELL") for i in range(4)} | {"L.NS": row("BUY")}
    assert t.on_scan(state, dt("2026-11-09 11:05:32"), model_ok=False) == []
    assert t.on_scan(state, dt("2026-11-09 11:10"), model_ok=False) == []  # unchanged: still nothing
    ev = t.on_scan({**state, "L.NS": row("AVOID")}, dt("2026-11-09 11:15"), model_ok=False)
    assert ev == []
    ev = t.on_scan({**state, "L.NS": row("BUY")}, dt("2026-11-09 11:20"), model_ok=False)
    assert [e["pos"]["ticker"] for e in ev] == ["L.NS"]
    # A restart keeps the session's memory: the reloaded trader does not re-enter anything.
    assert trader.Trader(cfg_with(max_same_side=0)).on_scan(state, dt("2026-11-09 11:25"), model_ok=False) == []


def test_simulate_ignores_a_signal_already_there_at_the_open(bars):
    b = bars("2026-11-06", np.linspace(100, 103, 75))
    f = b.assign(vwap=99.0, ema9=101.0, ema21=100.0, macd_hist=1.0, rsi=60.0, vol_ratio=1.0, atr=5.0)
    vf = trader.verdict_frame(f, None)  # BUY from the first bar of the day: never a change
    assert trader.simulate(f, vf, trader.settings({"trading": {"short": False}}), 0.1, "A.NS") == []


def test_same_side_limit(tsand):
    t = trader.Trader(CFG)  # max_same_side 2 by default, max_open 5
    names = ["A.NS", "B.NS", "C.NS", "D.NS", "E.NS"]
    warm(t, names, "2026-11-09 11:00")
    ev = t.on_scan({"A.NS": row("SELL"), "B.NS": row("SELL"), "C.NS": row("SELL"), "D.NS": row("SELL"),
                    "E.NS": row("BUY")}, dt("2026-11-09 11:05"), model_ok=False)
    assert [(e["pos"]["ticker"], e["pos"]["side"]) for e in ev] == [("A.NS", "short"), ("B.NS", "short"),
                                                                   ("E.NS", "long")]
    assert t.data["blocked"] == {"max_same_side": 2}


def test_model_veto_without_a_proven_edge():
    assert trader.entry_side(row("SELL")["verdict"], 0.9, False, trader.settings(CFG)) == "short"  # off by default
    s = trader.settings(cfg_with(model_veto_prob=0.7))
    sell, buy = row("SELL")["verdict"], row("BUY")["verdict"]
    assert trader.entry_side(sell, 0.78, False, s) is None  # model strongly says up: no short
    assert trader.entry_side(sell, 0.60, False, s) == "short"  # mild disagreement is not a veto
    assert trader.entry_side(buy, 0.25, False, s) is None
    assert trader.entry_side(buy, None, False, s) == "long"
    assert trader.entry_side(sell, 0.78, False, {**s, "model_veto_prob": 0}) == "short"  # 0 turns it off


def test_daily_loss_and_stop_count_limits(tsand):
    def stop_out(t, name, when):
        ev = t.on_scan({name: row("BUY")}, dt(f"2026-11-09 {when}"), model_ok=False)
        assert ev and ev[0]["type"] == "entry"
        assert t.on_prices({name: 98.0}, dt(f"2026-11-09 {when}:30"))[0]["pos"]["reason"] == "stop"

    t = trader.Trader(cfg_with(max_daily_loss_pct=2.0, max_stops_per_day=0))
    warm(t, ["A.NS", "B.NS", "C.NS"], "2026-11-09 10:00")
    stop_out(t, "A.NS", "10:05")  # -1.1% net
    stop_out(t, "B.NS", "10:10")  # -2.2% summed: limit reached
    assert t.on_scan({"C.NS": row("BUY")}, dt("2026-11-09 10:15"), model_ok=False) == []
    assert t.data["blocked"] == {"max_daily_loss_pct": 1}

    t = trader.Trader(cfg_with(max_daily_loss_pct=0, max_stops_per_day=1))
    warm(t, ["D.NS", "E.NS"], "2026-11-10 10:00")
    ev = t.on_scan({"D.NS": row("BUY")}, dt("2026-11-10 10:05"), model_ok=False)
    t.on_prices({"D.NS": 98.0}, dt("2026-11-10 10:06"))
    assert ev and t.on_scan({"E.NS": row("BUY")}, dt("2026-11-10 10:10"), model_ok=False) == []
    assert "max_stops_per_day" in t.data["blocked"]


def test_cost_model():
    c = trader.cost_breakdown({"trading": {}})
    # ₹1,00,000 a trade: ₹20 x 2 brokerage (0.04%), STT 0.025%, exchange 2 x 0.00297%, SEBI, stamp, 18% GST.
    assert c["brokerage"] == pytest.approx(0.04)
    assert c["charges"] == pytest.approx(0.04 + 0.025 + 0.00594 + 0.0002 + 0.003 + 0.18 * (0.04 + 0.00594 + 0.0002))
    assert c["total"] == pytest.approx(c["charges"] + 0.1)
    small = trader.cost_breakdown({"trading": {"costs": {"capital_per_trade": 20000}}})
    assert small["brokerage"] == pytest.approx(0.06)  # 0.03% cap is below ₹20 on ₹20,000
    assert trader.cost_pct(CFG) == pytest.approx(0.1)  # flat: tracking.cost_pct
    assert trader.cost_pct({"trading": {"costs": {"model": "flat"}}, "tracking": {"cost_pct": 0.25}}) == 0.25


def test_portfolio_rules_in_the_backtest():
    def tr(tk, side, t_in, t_out, net, reason="target", day="2026-11-06"):
        return {"session": day, "ticker": tk, "side": side, "entry_time": pd.Timestamp(f"{day} {t_in}", tz=IST),
                "exit_time": pd.Timestamp(f"{day} {t_out}", tz=IST), "net_pct": net, "gross_pct": net + 0.1,
                "reason": reason}
    s = trader.settings(cfg_with(max_open=3, max_same_side=2, max_daily_loss_pct=1.5, max_stops_per_day=0))
    trades = [tr("A", "short", "10:00", "10:30", -1.0, "stop"),
              tr("B", "short", "10:00", "10:20", -0.9, "stop"),
              tr("C", "short", "10:05", "11:00", 0.5),     # third short while A and B are open: skipped
              tr("D", "long", "10:05", "10:10", 0.3),
              tr("E", "long", "10:40", "11:00", 0.4),      # A, B closed: -1.9% summed -> daily loss limit
              tr("F", "long", "10:40", "11:00", 0.4, day="2026-11-07")]  # new day, fresh limits
    kept, skipped = trader.apply_portfolio_rules(trades, s)
    assert [t["ticker"] for t in kept] == ["A", "B", "D", "F"]
    assert skipped == {"max_same_side": 1, "max_daily_loss_pct": 1}


def test_backtest_runs_are_saved_and_compared(tsand, monkeypatch):
    monkeypatch.setattr(trader, "BACKTEST_FILE", tsand / "bt.json")
    res = {"trades": 10, "avg_net_pct": 0.05, "cost_pct": 0.18}
    assert trader.save_backtest(res, CFG, 20, dt("2026-11-09 16:00")) is None
    prev = trader.save_backtest({**res, "avg_net_pct": 0.08}, CFG, 20, dt("2026-11-09 16:05"))
    assert prev["result"]["avg_net_pct"] == 0.05 and prev["rules"]["max_same_side"] == 2
    for i in range(trader.BACKTEST_KEEP + 5):
        trader.save_backtest(res, CFG, 20)
    import json
    assert len(json.loads((tsand / "bt.json").read_text())["runs"]) == trader.BACKTEST_KEEP
