"""Upstox live-data layer, with HTTP mocked (no network, no real account)."""
from datetime import datetime, timedelta

import pandas as pd
import pytest

from src import data, live, upstox
from src.market import IST

CFG = {"upstox": {"api_key": "k", "api_secret": "s", "redirect_uri": "http://127.0.0.1:5055/upstox/callback"}}
KEYS = {"RELIANCE": "NSE_EQ|INE002A01018", "TCS": "NSE_EQ|INE467B01029"}


@pytest.fixture
def up(sandbox, monkeypatch):
    monkeypatch.setattr(upstox, "TOKEN_FILE", sandbox["dir"] / "upstox_token.json")
    monkeypatch.setattr(upstox, "instrument_map", lambda: KEYS)
    monkeypatch.setattr(upstox, "MIN_GAP_S", 0)
    upstox._PROVIDER_CACHE.clear()
    upstox._PUBLIC.clear()
    return sandbox


def dt(s):
    return datetime.fromisoformat(s).replace(tzinfo=IST)


def test_token_expiry_rule():
    assert upstox.token_expiry(dt("2026-11-04 08:00")) == dt("2026-11-05 03:30")
    assert upstox.token_expiry(dt("2026-11-04 20:00")) == dt("2026-11-05 03:30")
    assert upstox.token_expiry(dt("2026-11-04 02:30")) == dt("2026-11-04 03:30")


def test_extract_code_and_auth_url():
    assert upstox.extract_code("http://127.0.0.1:5055/upstox/callback?code=AbC123&state=x") == "AbC123"
    assert upstox.extract_code("/upstox/callback?code=Zz9&state=nse") == "Zz9"
    assert upstox.extract_code("AbC123") == "AbC123"
    assert upstox.extract_code("hello there") is None
    url = upstox.auth_url(CFG)
    assert url.startswith("https://api.upstox.com/v2/login/authorization/dialog?")
    assert "client_id=k" in url and "response_type=code" in url
    assert "redirect_uri=http%3A%2F%2F127.0.0.1%3A5055%2Fupstox%2Fcallback" in url


def test_provider_needs_keys_and_token(up):
    assert upstox.provider(CFG) is None                         # no token yet
    assert "Authorization" not in upstox.candles_client(CFG).s.headers  # public candles still work
    upstox.save_token("tok")
    assert isinstance(upstox.provider(CFG), upstox.Upstox)
    assert upstox.candles_client(CFG) is upstox.provider(CFG)
    assert upstox.provider({**CFG, "upstox": {}}) is None       # no keys


class FakeResp:
    def __init__(self, body, status=200):
        self._b, self.status_code, self.text = body, status, str(body)

    def json(self):
        return self._b


def test_ltp_matches_by_instrument_token(up):
    c = upstox.Upstox("tok")
    body = {"status": "success", "data": {
        "NSE_EQ:RELIANCE": {"instrument_token": "NSE_EQ|INE002A01018", "last_price": 1311.5, "cp": 1300.0},
        "NSE_EQ:TCS": {"instrument_token": "NSE_EQ|INE467B01029", "last_price": 3001.0, "cp": 3010.0}}}
    c.s.get = lambda url, params=None, timeout=None: FakeResp(body)
    px = c.ltp(["RELIANCE.NS", "TCS.NS", "XYZ.BO"])
    assert px["RELIANCE.NS"]["price"] == 1311.5 and px["RELIANCE.NS"]["prev_close"] == 1300.0
    assert px["TCS.NS"]["price"] == 3001.0 and "XYZ.BO" not in px


def test_401_clears_token(up):
    upstox.save_token("tok")
    c = upstox.Upstox("tok")
    c.s.get = lambda *a, **k: FakeResp({"status": "error"}, 401)
    with pytest.raises(upstox.UpstoxAuthError):
        c.ltp(["RELIANCE.NS"])
    assert upstox.load_token() is None


def _candles(day, n, start="09:15", price=100.0):
    idx = pd.date_range(f"{day} {start}", periods=n, freq="5min", tz=IST)
    return [[t.isoformat(), price, price + 1, price - 1, price + 0.5, 1000, 0] for t in idx][::-1]  # newest first


def test_intraday_combines_cached_history_with_today(up, monkeypatch):
    today = datetime.now(IST).date()
    yday = today - timedelta(days=1)
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        if "/intraday/" in url:
            return FakeResp({"status": "success", "data": {"candles": _candles(today, 10, price=110)}})
        return FakeResp({"status": "success", "data": {"candles": _candles(yday, 75)}})
    c = upstox.Upstox("tok")
    c.s.get = fake_get
    d1 = c.intraday(["RELIANCE.NS"], 5, days=5)["RELIANCE.NS"]
    d2 = c.intraday(["RELIANCE.NS"], 5, days=5)["RELIANCE.NS"]
    assert len(d1) == 85 and d1.index.is_monotonic_increasing and d1.index.tz is not None
    assert d1["Close"].iloc[-1] == 110.5
    assert sum("/intraday/" not in u for u in calls) == 1     # history fetched once per day
    assert sum("/intraday/" in u for u in calls) == 2         # today's bars every call
    assert d2.equals(d1)


def test_get_intraday_always_upstox(up, monkeypatch, bars):
    monkeypatch.setattr(upstox, "load_config", lambda: CFG)
    used = []

    def fake_intraday(self, t, m, d):
        used.append("token" if "Authorization" in self.s.headers else "public")
        return {x: bars("2026-11-04", [2.0] * 30) for x in t if upstox.key_for(x)}
    monkeypatch.setattr(upstox.Upstox, "intraday", fake_intraday)
    out = data.get_intraday(["RELIANCE.NS"], "5m", 5)               # not logged in: public candles
    assert used == ["public"] and out["RELIANCE.NS"]["Close"].iloc[0] == 2.0
    assert data.LAST_SOURCE["source"] == "upstox" and data.source_note() == "live · Upstox"
    upstox.save_token("tok")
    out = data.get_intraday(["RELIANCE.NS", "ABC.BO"], "5m", 59)    # logged in; BSE not supported
    assert used[-1] == "token" and "ABC.BO" not in out
    assert data.get_intraday([], "5m", 5) == {} and data.LAST_SOURCE["source"] is None


def test_history_is_fetched_in_one_month_windows(up):
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        return FakeResp({"status": "success", "data": {"candles": []}})
    c = upstox.Upstox()
    c.s.get = fake_get
    c.history("RELIANCE.NS", 5, datetime(2026, 8, 1).date(), datetime(2026, 11, 4).date())
    assert len(calls) == 4                                              # 96 days -> 28+28+28+12
    assert calls[0].endswith("/minutes/5/2026-08-28/2026-08-01") and calls[-1].endswith("/2026-11-04/2026-10-24")
    calls.clear()
    c.daily("RELIANCE.NS", datetime(2018, 11, 5).date(), datetime(2026, 11, 4).date())
    assert len(calls) == 1 and "/days/1/" in calls[0]


def test_get_daily_adds_todays_bar(up, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", up["dir"])
    monkeypatch.setattr(data, "datetime", type("D", (), {"now": staticmethod(lambda tz=None: dt("2026-11-05 12:00"))}))
    hist = pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1.0]},
                        index=pd.DatetimeIndex(["2026-11-04"]))
    today = hist.copy()
    today.index = pd.DatetimeIndex(["2026-11-05"])
    today["Close"] = 2.0
    monkeypatch.setattr(upstox.Upstox, "daily", lambda self, t, a, b: hist.copy())
    monkeypatch.setattr(upstox.Upstox, "today_bar", lambda self, t: today.copy())
    d = data.get_daily(["RELIANCE.NS", "XYZ.BO"], years=1)["RELIANCE.NS"]
    assert list(d["Close"]) == [1.0, 2.0] and str(d.index[-1].date()) == "2026-11-05"


def test_next_bar_close():
    assert live.next_bar_close(dt("2026-11-04 09:20:02"), 5, 3) == dt("2026-11-04 09:20:03")
    assert live.next_bar_close(dt("2026-11-04 09:20:04"), 5, 3) == dt("2026-11-04 09:25:03")
    assert live.next_bar_close(dt("2026-11-04 09:00:00"), 5, 3) == dt("2026-11-04 09:20:03")
    assert live.in_session(dt("2026-11-04 15:30:30")) and not live.in_session(dt("2026-11-04 15:32"))


def test_fast_tick_fires_level_alert_within_seconds(up):
    cfg = {"watchlist": ["RELIANCE.NS"], "market_index": "^NSEI", "live": {"alert_cooldown_minutes": 30},
           "telegram": {"enabled": True},
           "signals": {"price_levels": {"enabled": True, "levels": [{"ticker": "RELIANCE.NS", "above": 1310}]}}}
    eng = live.LiveEngine.__new__(live.LiveEngine)
    eng.cfg, eng.wl, eng.idx = cfg, cfg["watchlist"], "^NSEI"
    eng.prev_prices, eng.live_px, eng._state = {}, {}, {}
    import threading
    eng._lock = threading.Lock()
    from src.alerts import AlertManager
    from src.health import FeedMonitor
    from src.pickwatch import PickWatch
    from src.scanner import Scanner
    eng.alerts = AlertManager(cfg)
    eng.scanner, eng.pickwatch, eng.health = Scanner(cfg), PickWatch(cfg), FeedMonitor(cfg, send=up["sent"].append)

    class Client:
        def __init__(self):
            self.p = iter([1305.0, 1309.0, 1312.0, 1313.0])

        def ltp(self, tickers):
            return {"RELIANCE.NS": {"price": next(self.p), "prev_close": 1300.0, "ts": "x"}}
    c = Client()
    sent = [eng.fast_tick(c) for _ in range(4)]
    assert sent == [0, 0, 1, 0]                       # fires once, on the actual cross
    assert "live · Upstox" in up["sent"][0] and "1,310" in up["sent"][0]


def test_upstox_secrets_kept_out_of_yaml(sandbox, monkeypatch):
    import yaml
    from src import config
    for v in ("UPSTOX_API_KEY", "UPSTOX_API_SECRET", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(v, raising=False)
    path = sandbox["dir"] / "config.yaml"
    path.write_text(yaml.safe_dump({"watchlist": [], "telegram": {}, "upstox": {"redirect_uri": "http://x"}}))
    cfg = config.load_config(path)
    cfg["upstox"].update(api_key="KEY1", api_secret="SEC1")
    config.save_config(cfg, path)
    text = path.read_text()
    assert "KEY1" not in text and "SEC1" not in text and "http://x" in text
    env = config.ENV_FILE.read_text()
    assert "UPSTOX_API_KEY=KEY1" in env and "UPSTOX_API_SECRET=SEC1" in env
    assert config.load_config(path)["upstox"]["api_key"] == "KEY1"
