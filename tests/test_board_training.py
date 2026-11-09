"""Pinned live board (Telegram API mocked) and training on a wider universe."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src import model
from src.board import LiveBoard, format_board
from src.market import IST

from test_tracking_store_model import _synthetic  # tests/ is on sys.path under pytest


def dt(s):
    return datetime.fromisoformat(s).replace(tzinfo=IST)


SNAP = {"source": "upstox", "updated": "2026-11-05T11:40:03+05:30", "ltp_updated": "2026-11-05T11:42:05+05:30",
        "index": {"price": 24120.5, "day_chg_pct": 0.42},
        "stocks": {"TCS.NS": {"price": 3001.0, "day_chg_pct": -0.3},
                   "M&M.NS": {"price": 2950.5, "day_chg_pct": 1.25},
                   "HOT.NS": {"price": 110.0, "day_chg_pct": 10.0, "promoted": True}}}
SCAN = {"day": "2026-11-05", "label": "NIFTY 200", "breadth": {"advances": 120, "declines": 78, "unchanged": 2},
        "rows": [{"ticker": "HOT.NS", "hot": True, "direction": "up", "chg_pct": 10.0, "rvol": 6.0},
                 {"ticker": "ELSE.NS", "hot": True, "direction": "down", "chg_pct": -4.0, "rvol": 3.1}]}
PICKS = {"session": "2026-11-05", "picks": [
    {"ticker": "TCS.NS", "status": "target", "pnl_pct": 1.5, "exit_time": "2026-11-05T11:05:00+05:30"},
    {"ticker": "INFY.NS", "status": "open", "pnl_pct": 0.4, "price": 1500.0, "exit_time": None}]}


def test_board_text():
    t = format_board(SNAP, SCAN, PICKS, [], dt("2026-11-05 11:42"), cost=0.1)
    assert "Live board" in t and "live · Upstox" in t and "24,120.50" in t and "120↑ 78↓" in t
    assert "🎯 TCS +1.40% (target 11:05)" in t and "⏳ INFY +0.30%" in t and "Average +0.85%" in t
    pre = t.split("<pre>")[1].split("</pre>")[0]
    assert pre.index("HOT") < pre.index("M&amp;M") < pre.index("TCS")       # sorted by day change, escaped
    assert "ELSE" in t.split("Unusual elsewhere")[1] and "HOT" not in t.split("Unusual elsewhere")[1]
    stale = format_board(SNAP, {**SCAN, "day": "2026-11-04"}, {**PICKS, "session": "2026-11-04"},
                         ["Live prices stopped updating since 11:30"], dt("2026-11-05 11:42"))
    assert "NIFTY 200" not in stale and "Today's picks" not in stale and "⚠️ <b>Feed:</b>" in stale
    assert len(format_board({"stocks": {f"S{i}.NS": {"price": 1.0, "day_chg_pct": 0} for i in range(200)}},
                            None, None, [], dt("2026-11-05 11:42"))) < 4096


class FakeTG:
    def __init__(self):
        self.calls, self.next_id, self.edit_reply = [], 100, {"ok": True}

    def __call__(self, method, **p):
        self.calls.append((method, p))
        if method == "sendMessage":
            self.next_id += 1
            return {"ok": True, "result": {"message_id": self.next_id}}
        if method == "editMessageText":
            return self.edit_reply
        return {"ok": True}

    def methods(self):
        return [m for m, _ in self.calls]


def _board():
    state = {}
    tg = FakeTG()
    cfg = {"telegram": {"enabled": True, "bot_token": "t", "chat_id": "1"}, "board": {"every_seconds": 60}}
    b = LiveBoard(cfg, state.get, lambda k, v: state.__setitem__(k, v), call=tg)
    return b, tg, state


def test_board_posts_pins_then_edits_in_place():
    b, tg, state = _board()
    t0 = dt("2026-11-05 09:16")
    assert b.update("v1", t0)
    assert tg.methods() == ["sendMessage", "pinChatMessage"] and tg.calls[0][1]["disable_notification"]
    assert state["board"] == {"day": "2026-11-05", "id": 101, "closed": False}
    assert not b.due(t0 + timedelta(seconds=30)) and b.due(t0 + timedelta(seconds=61))
    b.update("v2", t0 + timedelta(minutes=1))
    b.update("v2", t0 + timedelta(minutes=2))                     # unchanged: no API call
    assert tg.methods()[2:] == ["editMessageText"] and tg.calls[2][1]["message_id"] == 101
    tg.edit_reply = {"ok": False, "description": "Bad Request: message is not modified"}
    assert b.update("v3", t0 + timedelta(minutes=3))
    tg.edit_reply = {"ok": False, "description": "Bad Request: message to edit not found"}  # user deleted it
    assert b.update("v4", t0 + timedelta(minutes=4))
    assert tg.methods()[-4:] == ["editMessageText", "unpinChatMessage", "sendMessage", "pinChatMessage"]
    assert state["board"]["id"] == 102
    assert b.needs_close(t0 + timedelta(hours=7))
    tg.edit_reply = {"ok": True}
    b.update("final", t0 + timedelta(hours=7), closed=True)
    assert not b.needs_close(t0 + timedelta(hours=7))


def test_board_new_day_starts_new_message():
    b, tg, state = _board()
    b.update("day1", dt("2026-11-05 09:16"))
    b.update("day2", dt("2026-11-06 09:16"))
    assert tg.methods() == ["sendMessage", "pinChatMessage", "unpinChatMessage", "sendMessage", "pinChatMessage"]
    assert state["board"]["day"] == "2026-11-06"
    off, tg2, _ = _board()
    off.cfg["board"]["enabled"] = False
    assert not off.enabled()


# ---------------------------------------------------------------- wider training universe
def test_watchlist_auc_reported_when_trained_on_more_stocks():
    df = _synthetic(tickers=8)
    m = model._evaluate(df, ["a", "b", "c"], "ret", focus=["T0", "T1"])
    assert m["universe_size"] == 8 and m["watchlist_test_rows"] < m["test_rows"]
    assert 0.55 < m["auc_watchlist"] < 1          # per-fold watchlist AUC needs >= 100 rows per fold
    assert model.edge_auc(m) == m["auc_watchlist"]
    only_wl = model._evaluate(df[df["ticker"].isin(["T0", "T1"])], ["a", "b", "c"], "ret", focus=["T0", "T1"])
    assert "auc_watchlist" not in only_wl and model.edge_auc(only_wl) == only_wl["auc"]
    assert model.edge_auc({"auc": 0.51, "auc_watchlist": np.nan}) == 0.51 and model.edge_auc(None) is None


def test_promotion_compares_on_the_watchlist(monkeypatch):
    cur = {"metrics": {"eval_method": model.EVAL_METHOD, "top_rel_pct": 0.01, "top_rel_pct_watchlist": 0.01},
           "features": ["a"]}
    monkeypatch.setattr(model, "load", lambda name: cur)
    # Trained on 200 stocks: the universe-wide number looks great, but what counts is the watchlist.
    ok, why = model._should_promote("intraday", {"top_rel_pct": 0.05, "top_rel_pct_watchlist": 0.0,
                                                 "features": ["a"]})
    assert not ok and "worse" in why
    assert model._should_promote("intraday", {"top_rel_pct": 0.0, "top_rel_pct_watchlist": 0.02,
                                               "features": ["a"]})[0]


def test_training_tickers(monkeypatch):
    from src import scanner
    monkeypatch.setattr(scanner, "load_universe", lambda name: [{"ticker": "TCS.NS"}, {"ticker": "ABB.NS"}])
    assert model.training_tickers({"watchlist": ["TCS.NS", "X.NS"], "training": {"universe": "nifty200"}}) == \
        ["TCS.NS", "X.NS", "ABB.NS"]
    assert model.training_tickers({"watchlist": ["X.NS"], "training": {"universe": "watchlist"}}) == ["X.NS"]

    def boom(name):
        raise RuntimeError("offline")
    monkeypatch.setattr(scanner, "load_universe", boom)
    assert model.training_tickers({"watchlist": ["X.NS"]}) == ["X.NS"]


def test_picks_edge_needs_profit_after_costs():
    from src.picks import model_edge
    cfg = {"daily_picks": {"min_test_auc": 0.52, "min_edge_net_pct": 0.0}}
    m = {"auc": 0.60, "picks_net_pct": -0.05, "all_net_pct": -0.10, "picks_win_rate": 0.45, "picks_trades": 900}
    ok, why = model_edge(m, cfg)                      # high AUC, but the picks lost money after costs
    assert not ok and "-0.050%" in why
    ok, why = model_edge({**m, "picks_net_pct": 0.04, "all_net_pct": 0.06}, cfg)
    assert not ok and "random" in why                 # profitable, but no better than all stocks
    assert model_edge({**m, "picks_net_pct": 0.08, "all_net_pct": 0.01}, cfg)[0]
    assert model_edge({"auc": 0.53, "auc_watchlist": 0.53}, cfg)[0]   # older model: AUC rule
    _ = pd  # keep pandas import used for fixtures shared with other tests
