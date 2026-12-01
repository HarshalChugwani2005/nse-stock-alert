"""End to end through the real LiveEngine with a fake Upstox client and a fake clock:
market scan -> promotion -> full scan includes the promoted stock -> a pick hits its target
-> the price feed fails -> stale-feed alarm -> recovery message."""
import copy
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src import alerts, live, scanner, upstox
from src.config import load_config
from src.market import IST

DAY = "2026-11-04"  # a Wednesday (trading day), in the past so no bar counts as "forming"


def at(hhmm_ss):
    return datetime.fromisoformat(f"{DAY} {hhmm_ss}").replace(tzinfo=IST)


class FakeUpstox:
    def __init__(self):
        self.px = {"TCS.NS": 100.0, "HOT.NS": 110.0, "^NSEI": 24000.0}
        self.fail = False

    def ltp(self, tickers):
        if self.fail:
            raise RuntimeError("connection reset")
        return {t: {"price": self.px[t], "prev_close": 100.0 if t != "^NSEI" else 24000.0, "ts": "x"}
                for t in tickers if t in self.px}

    def quotes(self, tickers):
        return {"HOT.NS": {"price": 110.0, "open": 101.0, "volume": 2_000_000, "prev_close": 100.0},
                "CALM.NS": {"price": 100.1, "open": 100.0, "volume": 100_000, "prev_close": 100.0}}


def _bars(n=40, base=100.0):
    idx = pd.date_range(f"{DAY} 09:15", periods=n, freq="5min", tz=IST)
    c = base + np.sin(np.arange(n) / 3)
    return pd.DataFrame({"Open": c, "High": c + 0.2, "Low": c - 0.2, "Close": c, "Volume": 1000.0}, index=idx)


def test_full_session(sandbox, monkeypatch):
    cfg = copy.deepcopy(load_config())
    cfg["watchlist"] = ["TCS.NS"]
    cfg["telegram"].update(enabled=True, bot_token="t", chat_id="1")
    cfg["daily_picks"]["enabled"] = False
    cfg["trading"]["enabled"] = False  # this test covers the "BUY NOW" verdict alerts (trading replaces them)
    cfg["signals"]["ml"]["enabled"] = False
    cfg["signals"]["price_levels"]["levels"] = []
    cfg["scanner"].update(enabled=True, max_promoted=5, alert=True)
    clock = {"now": at("11:00:00")}
    monkeypatch.setattr(live, "now_ist", lambda: clock["now"])
    monkeypatch.setattr(alerts, "now_ist", lambda: clock["now"])
    monkeypatch.setattr(live.mdl, "load", lambda name: None)
    fetched = []

    def fake_intraday(tickers, interval, days=5):
        fetched.append(list(tickers))
        live.LAST_SOURCE.update(source="upstox", delayed=False, by_ticker={t: "upstox" for t in tickers})
        return {t: _bars(base=110.0 if t == "HOT.NS" else 100.0) for t in tickers}
    monkeypatch.setattr(live, "get_intraday", fake_intraday)
    monkeypatch.setattr(scanner, "load_universe", lambda name: [{"ticker": t, "symbol": t[:-3], "name": t,
                                                                 "industry": "X"} for t in ("HOT.NS", "CALM.NS")])
    monkeypatch.setattr(scanner, "load_baseline", lambda tk, name, today: {
        t: {"prev_close": 100.0, "prev_high": 101.0, "prev_low": 99.0, "avg_vol": 1_000_000,
            "turnover_cr": 100.0, "atr_pct": 2.0} for t in tk})
    (sandbox["dir"] / f"picks_{DAY.replace('-', '')}.json").write_text(json.dumps(
        {"generated_at": f"{DAY}T09:35:00+05:30", "session": DAY, "mode": "live",
         "picks": [{"ticker": "TCS.NS", "entry": 100.0, "stop": 98.0, "target": 102.0}]}))

    eng = live.LiveEngine(cfg)
    eng.daily_date = clock["now"].date()   # skip the daily download
    client = FakeUpstox()
    sent = sandbox["sent"]

    # 1. market scan promotes HOT (+10%, volume 6x normal for 11:00) and announces it once
    assert eng.maybe_scan_market(clock["now"], client) == 1
    assert "Market scanner" in sent[-1] and "HOT" in sent[-1]
    assert eng.scan_list() == ["TCS.NS", "HOT.NS"]

    # 2. the bar scan now covers the promoted stock; the snapshot marks it
    eng.fast_tick(client)
    state = eng.tick()
    assert fetched[-1] == ["TCS.NS", "HOT.NS", "^NSEI"] and state["HOT.NS"]["promoted"] is True
    assert json.loads(live.LATEST_FILE.read_text())["stocks"]["HOT.NS"]["price"] == 110.0

    # 3. TCS reaches its target on a live price -> one pick message
    n = len(sent)
    clock["now"] = at("11:05:00")
    client.px["TCS.NS"] = 102.3
    eng.fast_tick(client)
    assert len(sent) == n + 1 and "Pick hit target: TCS" in sent[-1]
    eng.fast_tick(client)
    assert len(sent) == n + 1

    # 4. live prices fail: alarm only after stale_seconds, once; recovery message after
    eng.health._send = sent.append
    client.fail = True
    for s in range(0, 120, 5):
        clock["now"] = at("11:10:00") + timedelta(seconds=s)
        eng.fast_tick(client)
        eng.health.check(clock["now"])
    alarms = [m for m in sent if "Live prices stopped updating" in m]
    assert len(alarms) == 1 and "connection reset" in alarms[0]
    client.fail = False
    client.px["TCS.NS"] = 102.5
    eng.fast_tick(client)
    assert "Live prices are updating again" in sent[-1]

    # 5. Upstox login expires mid-session -> the auth alarm carries the login link
    def expired(tickers):
        raise upstox.UpstoxAuthError("expired")
    client.ltp = expired
    eng.fast_tick(client)
    eng.health.check(clock["now"])
    assert "Upstox not logged in" in sent[-1] and "api.upstox.com" in sent[-1]

    # 6. today's verdicts are saved: a restart later the same day (past the 30-min cooldown)
    #    doesn't re-announce every stock's current BUY/SELL
    monkeypatch.setattr(live.vd, "decide", lambda *a, **k: {"action": "BUY", "score": 4, "reasons": ["x"],
                                                           "stop": 99.0, "target": 103.0})
    clock["now"] = at("12:00:00")
    n = len(sent)
    eng.tick()
    assert any("BUY NOW" in m for m in sent[n:])                 # verdict changed AVOID -> BUY
    assert json.loads(live.ENGINE_STATE.read_text())["last_verdict"]["verdicts"]["TCS.NS"] == "BUY"
    eng.last_verdict.clear()                                      # = engine restarted
    clock["now"] = at("13:00:00")
    n = len(sent)
    eng.tick()
    assert not any("BUY NOW" in m for m in sent[n:])


def test_trade_signals_through_the_engine(sandbox, monkeypatch, tmp_path):
    """Verdict turns BUY at a scan -> entry message; live price hits the target -> exit message,
    sent even while alerts are muted, and recorded."""
    from src import trader
    cfg = copy.deepcopy(load_config())
    cfg["watchlist"] = ["TCS.NS"]
    cfg["telegram"].update(enabled=True, bot_token="t", chat_id="1")
    cfg["daily_picks"]["enabled"] = False
    cfg["signals"]["ml"]["enabled"] = False
    cfg["scanner"]["enabled"] = False
    clock = {"now": at("11:00:00")}
    monkeypatch.setattr(live, "now_ist", lambda: clock["now"])
    monkeypatch.setattr(alerts, "now_ist", lambda: clock["now"])
    monkeypatch.setattr(live.mdl, "load", lambda name: None)
    monkeypatch.setattr(live, "get_intraday", lambda tickers, interval, days=5: {t: _bars() for t in tickers})
    monkeypatch.setattr(live.vd, "decide", lambda bar, **k: {"action": "BUY", "score": 4, "reasons": ["x"],
                                                            "stop": bar["Close"] - 1, "target": bar["Close"] + 2})
    eng = live.LiveEngine(cfg)
    eng.daily_date = clock["now"].date()
    eng.set_state("mute_until", at("23:00:00").isoformat())
    sent = sandbox["sent"]
    eng.trader._day(clock["now"])["last_action"]["TCS.NS"] = "AVOID"  # an earlier scan: BUY is a fresh change
    eng.tick()
    entries = [m for m in sent if "<b>BUY TCS</b>" in m]
    assert len(entries) == 1 and "PAPER" in entries[0] and not any("BUY NOW" in m for m in sent)
    entry = eng.trader.open_positions(clock["now"])[0]["entry"]
    clock["now"] = at("11:01:00")
    client = FakeUpstox()
    client.px["TCS.NS"] = entry + 2.5
    eng.fast_tick(client)
    assert "SELL (exit long) TCS" in sent[-1] and "target hit" in sent[-1]
    assert len(trader.load_record()) == 1


def test_ping_heartbeat_reads_env_and_never_raises(sandbox, monkeypatch):
    from src import config
    cfg = copy.deepcopy(load_config())
    cfg["watchlist"] = ["TCS.NS"]
    cfg["signals"]["ml"]["enabled"] = False
    monkeypatch.setattr(live.mdl, "load", lambda name: None)

    called = []
    class _Resp:
        def read(self):
            return b"OK"
    def fake_urlopen(url, timeout=5):
        called.append(url)
        if "fail" in url:
            raise OSError("network down")
        return _Resp()

    monkeypatch.setattr(live.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("HEALTHCHECK_URL", "https://hc-ping.com/test-id")
    eng = live.LiveEngine(cfg)
    assert eng.maybe_ping_heartbeat(now_mono=100.0) is True
    assert eng.maybe_ping_heartbeat(now_mono=120.0) is False  # throttled within 60s
    assert eng.maybe_ping_heartbeat(now_mono=161.0) is True
    assert called == ["https://hc-ping.com/test-id", "https://hc-ping.com/test-id"]

    # Also reads from .env and swallows errors
    monkeypatch.delenv("HEALTHCHECK_URL")
    config.ENV_FILE.write_text("HEALTHCHECK_URL=https://hc-ping.com/fail\n", encoding="utf-8")
    live.ping_heartbeat()  # must not raise
    assert called[-1] == "https://hc-ping.com/fail"

    # Naive mute_until in state does not raise TypeError
    eng.set_state("mute_until", "2099-01-01T12:00:00")
    assert eng.muted_until().tzinfo is not None
