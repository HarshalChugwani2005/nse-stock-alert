import numpy as np
import pandas as pd

from src import verdict as vd

BULL = {"Close": 105.0, "vwap": 100.0, "ema9": 104.0, "ema21": 102.0, "macd_hist": 0.5, "rsi": 60,
        "vol_ratio": 1.2, "atr": 2.0}
BEAR = {"Close": 95.0, "vwap": 100.0, "ema9": 96.0, "ema21": 98.0, "macd_hist": -0.5, "rsi": 40,
        "vol_ratio": 1.2, "atr": 2.0}


def test_buy_with_stop_and_target():
    v = vd.decide(BULL, daily_trend_up=True, mins_since_open=60)
    assert v["action"] == "BUY" and v["score"] == 4
    assert v["stop"] == 102.0 and v["target"] == 110.0


def test_sell_targets_below_price():
    v = vd.decide(BEAR, daily_trend_up=False, mins_since_open=60)
    assert v["action"] == "SELL" and v["score"] == -4
    assert v["stop"] == 98.0 and v["target"] == 90.0


def test_mixed_signals_avoid():
    v = vd.decide({**BULL, "ema9": 101.0, "macd_hist": -0.2}, daily_trend_up=False, mins_since_open=60)
    assert v["action"] == "AVOID" and v["stop"] is None


def test_ml_counts_double_only_with_edge():
    bar = {**BULL, "macd_hist": -0.1}  # VWAP +1, EMA +1, MACD -1 -> +1
    ml = {"up_threshold": 0.62, "down_threshold": 0.38}
    assert vd.decide(bar, p_up=0.7, ml_ok=False, ml_cfg=ml)["action"] == "AVOID"
    assert vd.decide(bar, p_up=0.7, ml_ok=True, ml_cfg=ml)["action"] == "BUY"


def test_vetoes():
    assert vd.decide({**BULL, "rsi": 80}, daily_trend_up=True)["action"] == "AVOID"        # overbought
    assert vd.decide({**BEAR, "rsi": 20}, daily_trend_up=False)["action"] == "AVOID"       # oversold
    assert vd.decide({**BULL, "vol_ratio": 0.1}, daily_trend_up=True)["action"] == "AVOID"  # no volume
    late = vd.decide(BULL, daily_trend_up=True, mins_since_open=6 * 60)                    # 15:15
    assert late["action"] == "AVOID" and "too late" in late["reasons"][0]


def test_nan_inputs_are_ignored():
    v = vd.decide({**BULL, "vwap": np.nan, "atr": np.nan}, daily_trend_up=True)
    assert v["action"] == "BUY" and v["score"] == 3 and v["stop"] is None


def test_daily_trend_up():
    idx = pd.date_range("2026-01-01", periods=80, freq="B")
    assert vd.daily_trend_up(pd.DataFrame({"Close": np.linspace(100, 200, 80)}, index=idx)) is True
    assert vd.daily_trend_up(pd.DataFrame({"Close": np.linspace(200, 100, 80)}, index=idx)) is False
    assert vd.daily_trend_up(pd.DataFrame({"Close": [1.0] * 10}, index=idx[:10])) is None


def test_one_line():
    s = vd.one_line(vd.decide(BULL, daily_trend_up=True))
    assert s.startswith("🟢 <b>BUY</b> (+4)") and "SL ₹102.00" in s


def test_stop_has_a_minimum_distance():
    v = vd.decide({**BULL, "Close": 1000.0, "vwap": 990.0, "atr": 1.0}, daily_trend_up=True)
    assert v["stop"] == 995.0 and v["target"] == round(1000 + 5 * 2.5 / 1.5, 2)  # 0.5% risk


def _row(action, price=100.0):
    return {"price": price, "verdict": {"action": action, "score": 4 if action == "BUY" else -4,
                                        "reasons": ["x"], "stop": 99.0, "target": 102.0}}


def test_changes_alert_only_on_new_buy_or_sell():
    last = {}
    first = vd.changes({"A": _row("BUY"), "B": _row("AVOID")}, last)
    assert [(s["ticker"], s["direction"]) for s in first] == [("A", "up")] and "BUY NOW" in first[0]["message"]
    assert vd.changes({"A": _row("BUY"), "B": _row("AVOID")}, last) == []          # unchanged: silent
    flip = vd.changes({"A": _row("SELL"), "B": _row("AVOID")}, last)
    assert flip[0]["direction"] == "down" and "exit longs" in flip[0]["message"]
    assert flip[0]["key"] == "A|verdict|SELL|"
    assert vd.changes({"A": _row("BUY")}, {}, {"alert": False}) == []               # switched off


def test_trend_and_market_alignment_vetoes():
    # ML model votes +2, pushing score to +3 even in a daily downtrend -> vetoed when require_trend_align=True
    v = vd.decide(BULL, p_up=0.75, ml_ok=True, daily_trend_up=False)
    assert v["action"] == "AVOID" and "daily downtrend" in v["reasons"][0]
    # Allowed if require_trend_align is turned off
    v_off = vd.decide(BULL, p_up=0.75, ml_ok=True, daily_trend_up=False, cfg={"require_trend_align": False})
    assert v_off["action"] == "BUY"
    # Market (NIFTY) below VWAP vetoes BUY, above VWAP vetoes SELL
    assert vd.decide(BULL, daily_trend_up=True, market_up=False)["action"] == "AVOID"
    assert vd.decide(BEAR, daily_trend_up=False, market_up=True)["action"] == "AVOID"
    assert vd.decide(BULL, daily_trend_up=True, market_up=True)["action"] == "BUY"
