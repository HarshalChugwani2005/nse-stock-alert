"""Log redaction, rate limiting, Telegram outbox, daily store, intraday backfill, price stream, config."""
import logging
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
import yaml

from src import alerts, config, data, logsafe, upstox
from src.market import IST

TOKEN = "1234567890:AAFakeTokenForTestsOnly_0123456789abc"


def dt(s):
    return datetime.fromisoformat(s).replace(tzinfo=IST)


# ---------------------------------------------------------------- secrets never reach the log
def test_redact_tokens_and_secrets():
    msg = f"Max retries exceeded with url: /bot{TOKEN}/sendMessage (Caused by …)"
    assert TOKEN not in logsafe.redact(msg) and "bot<redacted>/sendMessage" in logsafe.redact(msg)
    assert "abc.def" not in logsafe.redact("Authorization: Bearer abcdefghijklmnopqrstuvwxyz.abc.def")
    assert logsafe.redact("client_secret=SEC123&x=1") == "client_secret=<redacted>&x=1"


def test_filter_redacts_args_and_tracebacks(tmp_path):
    f = tmp_path / "app.log"
    h = logging.FileHandler(f, encoding="utf-8")
    logsafe.install([h])
    lg = logging.getLogger("redact-test")
    lg.addHandler(h)
    lg.propagate = False
    lg.warning("Telegram send failed: %s", f"https://api.telegram.org/bot{TOKEN}/sendMessage")
    try:
        raise RuntimeError(f"url /bot{TOKEN}/getUpdates")
    except RuntimeError:
        lg.exception("boom")
    h.close()
    text = f.read_text(encoding="utf-8")
    assert TOKEN not in text and text.count("bot<redacted>") == 2


def test_scrub_old_log_files(tmp_path):
    (tmp_path / "app.log.1").write_text(f"x /bot{TOKEN}/sendMessage y\n", encoding="utf-8")
    assert logsafe.scrub_files(tmp_path) == 1
    assert TOKEN not in (tmp_path / "app.log.1").read_text(encoding="utf-8")


# ---------------------------------------------------------------- shared rate limiter
def test_throttle_waits_when_a_window_is_full(monkeypatch):
    clock = {"t": 1000.0}
    slept = []
    monkeypatch.setattr(upstox.time, "time", lambda: clock["t"])

    def fake_sleep(s):
        slept.append(s)
        clock["t"] += s
    monkeypatch.setattr(upstox.time, "sleep", fake_sleep)
    monkeypatch.setattr(upstox, "_RL_TIMES", [])
    monkeypatch.setattr(upstox, "MIN_GAP_S", 0)
    monkeypatch.setitem(upstox.RATE_LIMITS, "live", ((1.0, 3), (60.0, 1000), (1800.0, 1000)))
    for _ in range(3):
        upstox._throttle()
    assert not slept                                  # 3 per second allowed
    upstox._throttle()
    assert slept and abs(sum(slept) - 1.0) < 1e-6     # 4th waits until the first is 1 s old


def test_background_budget_is_lower_and_carried_into_threads():
    seen = []
    with upstox.background():
        upstox.parallel(lambda x: seen.append(upstox._PRIORITY.level), [1, 2, 3], workers=3)
    assert seen == ["background"] * 3
    assert getattr(upstox._PRIORITY, "level", "live") == "live"
    for (w1, live), (w2, bg) in zip(upstox.RATE_LIMITS["live"], upstox.RATE_LIMITS["background"]):
        assert w1 == w2 and bg < live


# ---------------------------------------------------------------- Telegram outbox
CFG_TG = {"telegram": {"enabled": True, "bot_token": "t", "chat_id": "c"}}


@pytest.fixture
def outbox(tmp_path, monkeypatch):
    """Real send_telegram (no sandbox fake), outbox in a temp folder, no sleeping."""
    monkeypatch.setattr(alerts, "OUTBOX_FILE", tmp_path / "outbox.json")
    monkeypatch.setattr(alerts.time, "sleep", lambda s: None)
    monkeypatch.setattr(alerts, "now_ist", lambda: dt("2026-11-05 10:00"))
    return tmp_path


def test_outbox_keeps_messages_while_offline_and_sends_later(outbox, monkeypatch):
    online = {"v": False}
    posted = []

    def fake_post(token, chat, text, attempts=3):
        if not online["v"]:
            return None
        posted.append(text)
        return True
    monkeypatch.setattr(alerts, "_post", fake_post)
    assert alerts.send_telegram(CFG_TG, "first") is False
    assert alerts.send_telegram(CFG_TG, "second") is False
    assert [m["text"] for m in alerts._load_outbox()] == ["first", "second"]
    assert alerts.flush_outbox(CFG_TG) == 0                          # still offline: nothing lost
    online["v"] = True
    alerts.send_telegram(CFG_TG, "third")                             # queued behind the older ones
    assert len(posted) == 3 and "first" in posted[0] and "Delayed" in posted[0] and "third" in posted[2]
    assert alerts._load_outbox() == []
    assert alerts.send_telegram(CFG_TG, "fourth") is True and posted[-1] == "fourth"   # back to normal


def test_outbox_drops_stale_messages(outbox, monkeypatch):
    monkeypatch.setattr(alerts, "now_ist", lambda: dt("2026-11-05 15:00"))
    alerts._save_outbox([{"at": "2026-11-05T10:00:00+05:30", "text": "old"}])
    monkeypatch.setattr(alerts, "_post", lambda *a, **k: True)
    assert alerts.flush_outbox(CFG_TG) == 0 and alerts._load_outbox() == []


# ---------------------------------------------------------------- daily store
def _bars(days, close):
    idx = pd.DatetimeIndex(pd.to_datetime(days))
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)


def test_daily_store_tops_up_and_redownloads_after_a_split(sandbox, monkeypatch):
    monkeypatch.setattr(upstox, "instrument_map", lambda: {"RELIANCE": "NSE_EQ|X"})
    calls = []
    world = {"bars": _bars(["2026-10-01", "2026-10-02", "2026-10-05"], [10.0, 11.0, 12.0])}

    def fake_daily(self, t, frm, to):
        calls.append((frm, to))
        b = world["bars"]
        return b[(b.index >= pd.Timestamp(frm)) & (b.index <= pd.Timestamp(to))].copy()
    monkeypatch.setattr(upstox.Upstox, "daily", fake_daily)
    monkeypatch.setattr(upstox.Upstox, "today_bar", lambda self, t: _bars([], []))
    now = {"v": dt("2026-10-06 20:00")}
    monkeypatch.setattr(data, "datetime", type("D", (), {"now": staticmethod(lambda tz=None: now["v"]),
                                                       "fromtimestamp": staticmethod(datetime.fromtimestamp)}))

    d1 = data.get_daily(["RELIANCE.NS"], years=1, use_cache=False)["RELIANCE.NS"]
    assert list(d1["Close"]) == [10.0, 11.0, 12.0] and calls[-1][0] == date(2025, 10, 6)

    world["bars"] = _bars(["2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06"], [10.0, 11.0, 12.0, 13.0])
    d2 = data.get_daily(["RELIANCE.NS"], years=1, use_cache=False)["RELIANCE.NS"]
    assert list(d2["Close"]) == [10.0, 11.0, 12.0, 13.0]
    assert calls[-1][0] == date(2026, 9, 25)                      # only the last days were fetched

    world["bars"] = world["bars"].assign(Close=lambda x: x["Close"] / 2)   # 2:1 split re-adjusts history
    d3 = data.get_daily(["RELIANCE.NS"], years=1, use_cache=False)["RELIANCE.NS"]
    assert list(d3["Close"]) == [5.0, 5.5, 6.0, 6.5] and calls[-1][0] == date(2025, 10, 6)

    d4 = data.get_daily(["RELIANCE.NS"], years=8, use_cache=False)          # longer history wanted
    assert calls[-1][0] == date(2018, 10, 6) and "RELIANCE.NS" in d4


# ---------------------------------------------------------------- intraday backfill
def test_intraday_history_only_downloads_missing_ranges(sandbox, monkeypatch, bars):
    monkeypatch.setattr(upstox, "instrument_map", lambda: {"AAA": "NSE_EQ|A"})
    monkeypatch.setattr("src.market.now_ist", lambda: dt("2026-11-05 20:00"))
    from src import store
    store.save_intraday({"AAA.NS": pd.concat([bars("2026-11-02", [1.0] * 75), bars("2026-11-03", [1.0] * 75)])},
                        "5m")
    asked = []

    def fake_history(self, t, m, frm, to):
        asked.append((frm, to))
        return bars("2026-11-04", [2.0] * 75) if frm <= date(2026, 11, 4) <= to else bars("2026-11-04", [])
    monkeypatch.setattr(upstox.Upstox, "history", fake_history)
    out = data.get_intraday_history(["AAA.NS", "BAD.BO"], "5m", sessions=10)
    assert asked == [(date(2026, 10, 12), date(2026, 11, 1)), (date(2026, 11, 4), date(2026, 11, 4))]
    assert sorted(set(out["AAA.NS"].index.date)) == [date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)]
    out = data.get_intraday_history(["AAA.NS"], "5m", sessions=2)          # trimmed to the newest sessions
    assert sorted(set(out["AAA.NS"].index.date)) == [date(2026, 11, 3), date(2026, 11, 4)]


# ---------------------------------------------------------------- stream
def test_stream_decodes_prices_and_engine_prefers_it():
    from src import stream as st
    if not st.available():
        pytest.skip("upstox SDK not installed")
    from upstox_client.feeder.proto import MarketDataFeedV3_pb2 as pb
    s = st.PriceStream("tok", lambda t: {"A.NS": "NSE_EQ|A", "^NSEI": "NSE_INDEX|Nifty 50"}.get(t))
    s.set_tickers(["A.NS", "^NSEI", "X.BO"])
    r = pb.FeedResponse()
    r.feeds["NSE_EQ|A"].ltpc.ltp = 101.5
    r.feeds["NSE_EQ|A"].ltpc.cp = 100.0
    r.feeds["NSE_INDEX|Nifty 50"].fullFeed.indexFF.ltpc.ltp = 24000.0
    r.feeds["NSE_EQ|UNKNOWN"].ltpc.ltp = 1.0
    s.apply(pb.FeedResponse.FromString(r.SerializeToString()))
    px = s.prices(["A.NS", "^NSEI", "X.BO"])
    assert px["A.NS"]["price"] == 101.5 and px["A.NS"]["prev_close"] == 100.0
    assert px["^NSEI"]["price"] == 24000.0 and "X.BO" not in px

    from src import live
    eng = live.LiveEngine.__new__(live.LiveEngine)
    s._connected, s._last_msg = True, __import__("time").time()
    eng.stream = s

    class Client:
        asked = []

        def ltp(self, tickers):
            self.asked.append(list(tickers))
            return {t: {"price": 1.0, "prev_close": None, "ts": ""} for t in tickers}
    c = Client()
    got = eng._live_prices(c, ["A.NS", "^NSEI", "B.NS"])
    assert got["A.NS"]["price"] == 101.5 and c.asked == [["B.NS"]]      # REST only for what's missing
    s._connected = False
    eng._live_prices(c, ["A.NS"])
    assert c.asked[-1] == ["A.NS"]                                        # stream down: REST fallback


# ---------------------------------------------------------------- config keeps comments
def test_save_config_keeps_comments_and_quotes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    p = tmp_path / "config.yaml"
    p.write_text("# my notes\nwatchlist:\n- A.NS\n\n# reports section\nreports:\n  eod_at: '15:35'\n"
                 "telegram:\n  enabled: true\n", encoding="utf-8")
    cfg = config.load_config(p)
    cfg["watchlist"].append("B.NS")
    cfg["reports"]["brief_at"] = "16:05"
    config.save_config(cfg, p)
    text = p.read_text(encoding="utf-8")
    assert "# my notes" in text and "# reports section" in text
    assert text.index("# reports section") < text.index("reports:")
    back = yaml.safe_load(text)
    assert back["watchlist"] == ["A.NS", "B.NS"] and back["reports"]["brief_at"] == "16:05"
    assert back["reports"]["eod_at"] == "15:35" and "bot_token" not in back["telegram"]


def test_refusal_pauses_all_requests_then_recovers(monkeypatch):
    clock = {"t": 5000.0}
    monkeypatch.setattr(upstox.time, "time", lambda: clock["t"])
    monkeypatch.setattr(upstox.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    monkeypatch.setattr(upstox, "_RL_TIMES", [])
    monkeypatch.setattr(upstox, "_BLOCK", {"public": {"until": 0.0, "backoff": 0.0},
                                           "auth": {"until": 0.0, "backoff": 0.0}})
    answers = [429, 429, 200]

    class R:
        def __init__(self, code):
            self.status_code, self.headers, self.text = code, {}, "slow down"

        def json(self):
            return {"status": "success", "data": {"candles": []}}
    c = upstox.Upstox()
    c.s.get = lambda url, params=None, timeout=None: R(answers.pop(0))
    start = clock["t"]
    assert c._get("/x")["status"] == "success"
    assert clock["t"] - start >= 5 + 10                      # paused 5 s, then 10 s (doubling)
    assert upstox._BLOCK["public"]["backoff"] == 0.0          # reset after the success
    assert upstox._BLOCK["auth"]["until"] == 0.0              # logged-in requests were never paused
    c.s.get = lambda url, params=None, timeout=None: R(500)
    with pytest.raises(RuntimeError, match="last: HTTP 500"):
        c._get("/y", attempts=2)


# ---------------------------------------------------------------- trade-outcome and relative labels
def test_pick_trade_return_matches_the_pick_rules():
    from src.features import pick_trade_return
    idx = pd.DatetimeIndex(pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"]))
    d = pd.DataFrame({"Open": [100, 100, 100, 100, 100], "High": [101, 102, 100.5, 102, 101],
                      "Low": [99, 99.5, 98, 98, 99], "Close": [100, 101, 99, 101, 100.2],
                      "atr": [2.0] * 5}, index=idx, dtype=float)
    # ATR 2 x 0.6 = 1.2 intraday ATR: stop 1.2 below the open, target 1.8 above, cost 0.1%.
    r = pick_trade_return(d, {"stop_atr_mult": 1.0, "target_atr_mult": 1.5, "intraday_atr_factor": 0.6,
                              "cost_pct": 0.1}) * 100
    assert abs(r.iloc[0] - (1.8 - 0.1)) < 1e-9          # next day high 102 >= 101.8: target
    assert abs(r.iloc[1] - (-1.2 - 0.1)) < 1e-9         # next day low 98 <= 98.8: stop
    assert abs(r.iloc[2] - (-1.2 - 0.1)) < 1e-9         # touched both: counted as the stop
    assert abs(r.iloc[3] - (0.2 - 0.1)) < 1e-9          # neither: exit at the close
    assert np.isnan(r.iloc[4])                           # no next session yet


def test_intraday_label_is_beating_the_nifty(bars):
    from src.features import INTRADAY_HORIZON, intraday_features
    stock = bars("2026-11-04", [100 + 0.1 * i for i in range(75)])     # rises 0.1 per bar
    nifty = bars("2026-11-04", [100 + 0.2 * i for i in range(75)])     # rises faster
    f = intraday_features(stock, nifty)
    row = f.iloc[40]
    assert row["fwd_ret"] > 0 and row["rel_fwd_ret"] < 0 and row["target"] == 0.0   # up, but lagged the NIFTY
    assert f["target"].iloc[-INTRADAY_HORIZON:].isna().all()                         # no 30-min future left


def test_profit_metrics_rank_picks_per_day():
    from src.model import _profit_metrics
    days = pd.to_datetime(["2026-11-02"] * 3 + ["2026-11-03"] * 3)
    oos = pd.DataFrame({"p": [0.9, 0.5, 0.1, 0.2, 0.8, 0.6], "r": [0.02, 0.0, -0.03, -0.01, 0.01, 0.0],
                        "ticker": ["A", "B", "C", "A", "B", "C"], "fold": [0, 0, 0, 1, 1, 1]}, index=days)
    m = _profit_metrics(oos, "daily", ["A", "B", "C"], top_n=1)
    assert m["picks_trades"] == 2 and abs(m["picks_net_pct"] - 1.5) < 1e-9   # picked A (+2%) and B (+1%)
    assert abs(m["all_net_pct"] - (-0.1667)) < 1e-3 and m["picks_win_rate"] == 1.0
