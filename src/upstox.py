"""All market data comes from the Upstox API.

Public (no login needed):
  * daily bars          /v3/historical-candle/…/days/1 (split/bonus adjusted, years of history)
  * intraday bars       /v3/historical-candle/…/minutes/N (<= 1 month per request, chunked)
                        + today's bars from /v3/historical-candle/intraday
Needs today's login (access token):
  * ltp()               last traded price for many stocks in one request (polled every few seconds)
  * quotes()            full market quote (day OHLC, volume, circuits) for the market scanner

Login: Upstox access tokens expire at 03:30 IST every day and cannot be refreshed, so you log in
once each morning. Three ways, all ending in the same token file:
  1. python app.py upstox-login      (opens the browser, catches the redirect locally)
  2. the engine's Telegram message -> tap the link, log in, and if the page fails to load
     (phone) copy its address and send:  /upstox <that address>
  3. dashboard Settings -> "Log in to Upstox" / paste the address

Credentials: UPSTOX_API_KEY / UPSTOX_API_SECRET in .env; redirect URI in config.yaml
(upstox.redirect_uri), which must exactly match the one registered in your Upstox app.
"""
from __future__ import annotations

import bisect
import contextlib
import gzip
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from datetime import time as dtime
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, quote, urlencode, urlparse

import pandas as pd
import requests

from .config import CACHE_DIR, STATE_DIR, load_config
from .market import IST, now_ist

log = logging.getLogger(__name__)

API = "https://api.upstox.com"
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/{exchange}.json.gz"
TOKEN_FILE = STATE_DIR / "upstox_token.json"
DEFAULT_REDIRECT = "http://127.0.0.1:5055/upstox/callback"
INDEX_KEYS = {"^NSEI": "NSE_INDEX|Nifty 50", "^NSEBANK": "NSE_INDEX|Nifty Bank", "^BSESN": "BSE_INDEX|SENSEX"}
MINUTE_CHUNK_DAYS = 28  # Upstox serves minute candles in windows of at most one month
DAY_CHUNK_DAYS = 3650   # and daily candles in windows of at most one decade
TOKEN_EXPIRY = dtime(3, 30)
LTP_CHUNK = 50          # instruments per LTP request (conservative)
QUOTE_CHUNK = 100       # instruments per full-quote request (Upstox allows 500)
MIN_GAP_S = 0.02        # minimum spacing between any two requests

# Upstox's published limits are 50/s, 500/min and 2000/30 min. Live work may use nearly all of
# it; background work (training backfills) stops earlier so live scans always have headroom.
# The no-login candle endpoints refuse bursts well below the published numbers, so background
# work goes slower still, and any refusal pauses everyone (see _note_refusal).
RATE_LIMITS = {"live": ((1.0, 40), (60.0, 450), (1800.0, 1850)),
               "background": ((1.0, 8), (60.0, 240), (1800.0, 1300))}
_RL_LOCK = threading.Lock()
_RL_TIMES: list[float] = []
_PRIORITY = threading.local()
# After a 429/5xx all requests of the same kind ("public" = no login, "auth") wait until "until";
# the pause doubles on repeated refusals (max 2 min) and resets after a success.
_BLOCK = {"public": {"until": 0.0, "backoff": 0.0}, "auth": {"until": 0.0, "backoff": 0.0}}
MAX_BACKOFF_S = 120.0


def _note_refusal(kind: str, status: int, retry_after: str | None = None):
    with _RL_LOCK:
        b = _BLOCK[kind]
        b["backoff"] = min(max(b["backoff"] * 2, 5.0), MAX_BACKOFF_S)
        try:
            pause = max(float(retry_after), b["backoff"]) if retry_after else b["backoff"]
        except ValueError:
            pause = b["backoff"]
        until = time.time() + pause
        if until > b["until"]:
            b["until"] = until
            log.warning("Upstox refused a request (%s, %s): pausing %s requests for %.0f s",
                        status, kind, kind, pause)


def _note_success(kind: str):
    b = _BLOCK[kind]
    if b["backoff"]:
        with _RL_LOCK:
            b["backoff"] = 0.0


def _wait_if_blocked(kind: str):
    while True:
        wait = _BLOCK[kind]["until"] - time.time()
        if wait <= 0:
            return
        time.sleep(min(wait, 5.0))


@contextlib.contextmanager
def background():
    """Requests made inside this block (in this thread) use the lower background budget."""
    old = getattr(_PRIORITY, "level", "live")
    _PRIORITY.level = "background"
    try:
        yield
    finally:
        _PRIORITY.level = old


def _throttle():
    """Blocks until one more request fits in every rate-limit window (shared by all clients)."""
    level = getattr(_PRIORITY, "level", "live")
    told = False
    while True:
        with _RL_LOCK:
            now = time.time()
            cut = bisect.bisect_left(_RL_TIMES, now - 1800.0)
            del _RL_TIMES[:cut]
            wait = MIN_GAP_S - (now - _RL_TIMES[-1]) if _RL_TIMES else 0.0
            for win, cap in RATE_LIMITS[level]:
                i = bisect.bisect_left(_RL_TIMES, now - win)
                if len(_RL_TIMES) - i >= cap:  # the window is full: wait until its oldest call ages out
                    wait = max(wait, _RL_TIMES[len(_RL_TIMES) - cap] + win - now)
            if wait <= 0:
                _RL_TIMES.append(now)
                return
        if wait > 10 and not told:
            log.info("Upstox rate limit (%s budget): waiting %.0f s", level, wait)
            told = True
        time.sleep(min(wait, 5.0))


def parallel(fn, items: list, workers: int = 6) -> list:
    """Runs fn over items in a few threads (each request still passes the shared rate limit).
    The caller's priority (live/background) is carried into the worker threads."""
    level = getattr(_PRIORITY, "level", "live")

    def run(x):
        _PRIORITY.level = level
        return fn(x)
    if len(items) <= 1:
        return [run(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(run, items))


class UpstoxAuthError(RuntimeError):
    """No valid access token (missing, expired at 03:30, or revoked)."""


# ---------------------------------------------------------------- credentials & token
def settings(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    u = cfg.get("upstox") or {}
    return {"api_key": u.get("api_key") or "", "api_secret": u.get("api_secret") or "",
            "redirect_uri": u.get("redirect_uri") or DEFAULT_REDIRECT}


def configured(cfg: dict | None = None) -> bool:
    s = settings(cfg)
    return bool(s["api_key"] and s["api_secret"])


def token_expiry(obtained: datetime) -> datetime:
    """Tokens lapse at the next 03:30 IST (a token made at 02:30 lapses at 03:30 the same day)."""
    cut = obtained.replace(hour=TOKEN_EXPIRY.hour, minute=TOKEN_EXPIRY.minute, second=0, microsecond=0)
    return cut if obtained < cut else cut + timedelta(days=1)


def load_token() -> dict | None:
    from .fsutil import read_json
    t = read_json(TOKEN_FILE)
    try:
        if t and datetime.fromisoformat(t["expires_at"]) > now_ist() and t.get("access_token"):
            return t
    except Exception:
        pass
    return None


def save_token(access_token: str, user: str | None = None) -> dict:
    from .fsutil import atomic_write_json
    now = now_ist()
    t = {"access_token": access_token, "obtained_at": now.isoformat(timespec="seconds"),
         "expires_at": token_expiry(now).isoformat(timespec="seconds"), "user": user}
    atomic_write_json(TOKEN_FILE, t)
    _PROVIDER_CACHE.clear()
    return t


def clear_token():
    TOKEN_FILE.unlink(missing_ok=True)
    _PROVIDER_CACHE.clear()


def auth_url(cfg: dict | None = None, state: str = "nse-alert") -> str:
    s = settings(cfg)
    q = urlencode({"response_type": "code", "client_id": s["api_key"], "redirect_uri": s["redirect_uri"],
                   "state": state}, quote_via=quote)
    return f"{API}/v2/login/authorization/dialog?{q}"


def extract_code(text: str) -> str | None:
    """Accepts the full redirect address (…?code=XYZ&state=…) or the bare code."""
    text = (text or "").strip()
    if not text:
        return None
    if "code=" in text:
        q = parse_qs(urlparse(text if "://" in text else f"http://x/?{text.split('?', 1)[-1]}").query)
        return (q.get("code") or [None])[0]
    return text if " " not in text and len(text) <= 64 else None


def exchange_code(code: str, cfg: dict | None = None) -> dict:
    """Trades the one-time authorization code for today's access token and saves it."""
    s = settings(cfg)
    if not (s["api_key"] and s["api_secret"]):
        raise UpstoxAuthError("Upstox API key/secret are not set (Settings or .env).")
    r = requests.post(f"{API}/v2/login/authorization/token",
                      headers={"accept": "application/json",
                               "Content-Type": "application/x-www-form-urlencoded"},
                      data={"code": code, "client_id": s["api_key"], "client_secret": s["api_secret"],
                            "redirect_uri": s["redirect_uri"], "grant_type": "authorization_code"},
                      timeout=20)
    body = {}
    try:
        body = r.json()
    except ValueError:
        pass
    if r.status_code != 200 or not body.get("access_token"):
        err = (body.get("errors") or [{}])[0].get("message") if isinstance(body.get("errors"), list) else None
        raise UpstoxAuthError(f"Upstox login failed ({r.status_code}): {err or r.text[:200]}. "
                              "The code works once and only for a few minutes: log in again.")
    t = save_token(body["access_token"], body.get("user_name") or body.get("user_id"))
    log.info("Upstox connected (user %s), token valid until %s", t.get("user"), t["expires_at"])
    return t


# ---------------------------------------------------------------- local redirect catcher
class _Callback(BaseHTTPRequestHandler):
    result: dict = {}

    def do_GET(self):  # noqa: N802 (http.server API)
        # Only the registered callback path with ?code=… counts (browsers also ask for /favicon.ico).
        u = urlparse(self.path)
        expected = urlparse(settings()["redirect_uri"]).path or "/"
        code = (parse_qs(u.query).get("code") or [None])[0]
        if u.path.rstrip("/") != expected.rstrip("/") or not code:
            self._page(404, "Not the Upstox login callback.")
            return
        try:
            t = exchange_code(code)
            _Callback.result = {"ok": True, "token": t}
            self._page(200, f"✅ Upstox connected. Live prices are on until {t['expires_at'][11:16]} "
                            "tomorrow. You can close this tab.")
        except Exception as e:
            _Callback.result = {"ok": False, "error": str(e)}
            self._page(400, f"❌ {e}")

    def _page(self, status, msg):
        html = (f"<html><head><meta charset='utf-8'><title>NSE Stock Alert</title></head>"
                f"<body style='font-family:sans-serif;padding:2em'><h3>{msg}</h3></body></html>")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))

    def log_message(self, *a):  # keep the console quiet
        pass


def _server_address(cfg: dict | None = None) -> tuple[str, int] | None:
    u = urlparse(settings(cfg)["redirect_uri"])
    if u.hostname not in ("127.0.0.1", "localhost"):
        return None  # a public redirect: we can't listen on it, use paste-the-address instead
    return (u.hostname, u.port or 80)


def start_callback_server(cfg: dict | None = None) -> HTTPServer | None:
    """Background listener for the login redirect (used by the engine). None if not possible."""
    addr = _server_address(cfg)
    if not addr:
        return None
    try:
        srv = HTTPServer(addr, _Callback)
    except OSError as e:
        log.warning("Upstox login listener could not start on %s:%s (%s)", *addr, e)
        return None
    threading.Thread(target=srv.serve_forever, name="upstox-callback", daemon=True).start()
    log.info("Upstox login listener on http://%s:%s", *addr)
    return srv


def wait_for_login(cfg: dict | None = None, timeout_s: int = 300) -> dict:
    """Blocking: listens for one redirect (CLI login)."""
    addr = _server_address(cfg)
    if not addr:
        raise UpstoxAuthError("redirect_uri is not a local address; paste the redirect address instead.")
    _Callback.result = {}
    srv = HTTPServer(addr, _Callback)
    srv.timeout = 1
    end = time.time() + timeout_s
    try:
        while time.time() < end and not _Callback.result:
            srv.handle_request()
    finally:
        srv.server_close()
    if not _Callback.result:
        raise UpstoxAuthError("No login received within the time limit.")
    if not _Callback.result.get("ok"):
        raise UpstoxAuthError(_Callback.result.get("error", "login failed"))
    return _Callback.result["token"]


# ---------------------------------------------------------------- instruments
_INSTR: dict = {}


def _download_instruments(exchange: str) -> list[dict]:
    r = requests.get(INSTRUMENTS_URL.format(exchange=exchange), timeout=60)
    r.raise_for_status()
    return json.loads(gzip.decompress(r.content))


def instrument_map() -> dict[str, str]:
    """Trading symbol -> instrument key. NSE: RELIANCE -> NSE_EQ|INE002A01018;
    BSE: "BSE:RELIANCE" -> BSE_EQ|INE002A01018; NSE indices: "INDEX:NIFTY 50". Cached daily."""
    today = now_ist().strftime("%Y%m%d")
    if _INSTR.get("day") == today:
        return _INSTR["map"]
    f = CACHE_DIR / f"upstox_instruments_v2_{today}.json"
    if f.exists():
        m = json.loads(f.read_text())
    else:
        rows = _download_instruments("NSE")
        m = {x["trading_symbol"]: x["instrument_key"] for x in rows
             if x.get("segment") == "NSE_EQ" and x.get("instrument_type") == "EQ"}
        for x in rows:
            if x.get("segment") == "NSE_INDEX" and x.get("name"):
                m[f"INDEX:{x['name'].upper()}"] = x["instrument_key"]
        try:
            for x in _download_instruments("BSE"):
                if x.get("segment") == "BSE_EQ" and x.get("trading_symbol"):
                    m[f"BSE:{x['trading_symbol']}"] = x["instrument_key"]
        except Exception as e:  # BSE list unavailable: NSE keeps working
            log.warning("Upstox BSE instrument list unavailable: %s", e)
        f.write_text(json.dumps(m))
        for old in CACHE_DIR.glob("upstox_instruments_*.json"):
            if old != f:
                old.unlink(missing_ok=True)
    _INSTR.update(day=today, map=m)
    return m


def key_for(ticker: str) -> str | None:
    if ticker in INDEX_KEYS:
        return INDEX_KEYS[ticker]
    if ticker.endswith(".NS"):
        return instrument_map().get(ticker[:-3])
    if ticker.endswith(".BO"):
        return instrument_map().get(f"BSE:{ticker[:-3]}")
    return None


# ---------------------------------------------------------------- client
def _f(v) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _candles_to_df(candles: list) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame([c[:6] for c in candles], columns=["ts", "Open", "High", "Low", "Close", "Volume"])
    idx = pd.to_datetime(df.pop("ts"), utc=True).dt.tz_convert(IST)
    df.index = pd.DatetimeIndex(idx, name=None)
    df = df.astype("float64")
    return df[~df.index.duplicated(keep="last")].sort_index()


class Upstox:
    def __init__(self, access_token: str | None = None):
        """With a token: everything. Without: the public candle endpoints only."""
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/json"})
        if access_token:
            self.s.headers["Authorization"] = f"Bearer {access_token}"
        self._lock = threading.Lock()
        self._hist: dict[tuple, pd.DataFrame] = {}   # (ticker, minutes, day) -> prior-days bars

    def _get(self, path: str, params: dict | None = None, attempts: int | None = None) -> dict:
        kind = "auth" if "Authorization" in self.s.headers else "public"
        if attempts is None:  # background downloads can afford to wait out a refusal
            attempts = 8 if getattr(_PRIORITY, "level", "live") == "background" else 3
        last = "no answer"
        for attempt in range(attempts):
            _wait_if_blocked(kind)
            _throttle()
            try:
                r = self.s.get(f"{API}{path}", params=params, timeout=15)
            except requests.RequestException as e:
                if attempt == attempts - 1:
                    raise
                log.warning("Upstox request failed (%s), retrying", e)
                time.sleep(1 + attempt)
                continue
            if r.status_code == 401:
                if "Authorization" in self.s.headers:
                    clear_token()
                raise UpstoxAuthError("Upstox token expired or revoked – log in again.")
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}: {r.text[:120]}"
                _note_refusal(kind, r.status_code, r.headers.get("Retry-After"))
                continue
            try:
                body = r.json()
            except ValueError:
                body = {"raw": r.text[:200]}
            if r.status_code != 200 or body.get("status") != "success":
                raise RuntimeError(f"Upstox {path} -> {r.status_code}: {str(body)[:200]}")
            _note_success(kind)
            return body
        raise RuntimeError(f"Upstox {path}: gave up after {attempts} attempts (last: {last})")

    # -- live prices
    def ltp(self, tickers: list[str]) -> dict[str, dict]:
        """{ticker: {"price", "prev_close", "ts"}}; responses are matched by instrument_token."""
        keys = {t: key_for(t) for t in tickers}
        by_key = {k: t for t, k in keys.items() if k}
        out: dict[str, dict] = {}
        ks = list(by_key)
        for i in range(0, len(ks), LTP_CHUNK):
            chunk = ks[i:i + LTP_CHUNK]
            body = self._get("/v3/market-quote/ltp", {"instrument_key": ",".join(chunk)})
            for name, q in (body.get("data") or {}).items():
                k = q.get("instrument_token") or name.replace(":", "|", 1)
                t = by_key.get(k)
                if t is None or q.get("last_price") is None:
                    continue
                out[t] = {"price": float(q["last_price"]),
                          "prev_close": float(q["cp"]) if q.get("cp") else None,
                          "ts": now_ist().isoformat(timespec="seconds")}
        return out

    def quotes(self, tickers: list[str]) -> dict[str, dict]:
        """Full market quote (day OHLC, volume, circuit limits) for many stocks: up to 500 per
        request (we use QUOTE_CHUNK). Used by the market scanner."""
        keys = {t: key_for(t) for t in tickers}
        by_key = {k: t for t, k in keys.items() if k}
        out: dict[str, dict] = {}
        ks = list(by_key)
        for i in range(0, len(ks), QUOTE_CHUNK):
            body = self._get("/v2/market-quote/quotes", {"instrument_key": ",".join(ks[i:i + QUOTE_CHUNK])})
            for name, q in (body.get("data") or {}).items():
                t = by_key.get(q.get("instrument_token") or name.replace(":", "|", 1))
                if t is None or q.get("last_price") is None:
                    continue
                o = q.get("ohlc") or {}
                px = float(q["last_price"])
                nc = q.get("net_change")
                out[t] = {"price": px, "open": _f(o.get("open")), "high": _f(o.get("high")),
                          "low": _f(o.get("low")), "volume": _f(q.get("volume")),
                          "prev_close": round(px - float(nc), 2) if nc is not None else None,
                          "upper_circuit": _f(q.get("upper_circuit_limit")),
                          "lower_circuit": _f(q.get("lower_circuit_limit"))}
        return out

    # -- candles
    def intraday_today(self, ticker: str, minutes: int) -> pd.DataFrame:
        k = key_for(ticker)
        body = self._get(f"/v3/historical-candle/intraday/{quote(k, safe='')}/minutes/{minutes}")
        return _candles_to_df(body["data"].get("candles", []))

    def _range(self, ticker: str, unit: str, n: int, from_day: date, to_day: date, chunk_days: int) -> pd.DataFrame:
        k = quote(key_for(ticker), safe="")
        parts, start = [], from_day
        while start <= to_day:
            end = min(to_day, start + timedelta(days=chunk_days - 1))
            body = self._get(f"/v3/historical-candle/{k}/{unit}/{n}/{end:%Y-%m-%d}/{start:%Y-%m-%d}")
            parts.append(_candles_to_df(body["data"].get("candles", [])))
            start = end + timedelta(days=1)
        parts = [p for p in parts if not p.empty]
        if not parts:
            return _candles_to_df([])
        df = pd.concat(parts)
        return df[~df.index.duplicated(keep="last")].sort_index()

    def history(self, ticker: str, minutes: int, from_day: date, to_day: date) -> pd.DataFrame:
        """Completed sessions' minute bars (any length; fetched in one-month windows)."""
        return self._range(ticker, "minutes", minutes, from_day, to_day, MINUTE_CHUNK_DAYS)

    def daily(self, ticker: str, from_day: date, to_day: date) -> pd.DataFrame:
        """Daily bars (split/bonus adjusted), index = tz-naive dates."""
        df = self._range(ticker, "days", 1, from_day, to_day, DAY_CHUNK_DAYS)
        if not df.empty:
            df.index = df.index.tz_localize(None).normalize()
        return df

    def today_bar(self, ticker: str) -> pd.DataFrame:
        """Today's day bar so far (empty before the open / on holidays), index = tz-naive date."""
        body = self._get(f"/v3/historical-candle/intraday/{quote(key_for(ticker), safe='')}/days/1")
        df = _candles_to_df(body["data"].get("candles", []))
        if not df.empty:
            df.index = df.index.tz_localize(None).normalize()
        return df

    def intraday(self, tickers: list[str], minutes: int, days: int) -> dict[str, pd.DataFrame]:
        """The last `days` sessions: prior sessions (fetched once per day) + today's bars (fresh)."""
        today = now_ist().date()
        frm = today - timedelta(days=max(int(days * 1.5) + 7, 7))  # calendar days: weekends, holidays
        with self._lock:
            self._hist = {k: v for k, v in self._hist.items() if k[2] == today}

        def one(t):
            if not key_for(t):
                return t, None
            try:
                hk = (t, minutes, today, days)
                with self._lock:
                    prior = self._hist.get(hk)
                if prior is None:
                    prior = self.history(t, minutes, frm, today - timedelta(days=1))
                    with self._lock:
                        self._hist[hk] = prior
                cur = self.intraday_today(t, minutes)
                df = pd.concat([prior, cur]) if not prior.empty else cur
                df = df[~df.index.duplicated(keep="last")].sort_index()
                sessions = sorted(set(df.index.date))[-days:]
                df = df[pd.Index(df.index.date).isin(sessions)]
                return t, df.between_time("09:15", "15:29")
            except UpstoxAuthError:
                raise
            except Exception as e:
                log.warning("Upstox candles failed for %s: %s", t, e)
                return t, None

        return {t: df for t, df in parallel(one, list(dict.fromkeys(tickers))) if df is not None}


_PROVIDER_CACHE: dict = {}
_PUBLIC: list = []


def public() -> Upstox:
    """Client for the public candle endpoints (no login needed)."""
    if not _PUBLIC:
        _PUBLIC.append(Upstox())
    return _PUBLIC[0]


def candles_client(cfg: dict | None = None) -> Upstox:
    """The logged-in client if there is one (shares its rate limit), else the public one."""
    try:
        return provider(cfg) or public()
    except Exception as e:
        log.warning("Upstox provider error (%s); using public candles", e)
        return public()


def provider(cfg: dict | None = None) -> Upstox | None:
    """The logged-in client (live LTP and quotes) if today's token is valid, else None."""
    cfg = cfg or load_config()
    if not configured(cfg):
        return None
    tok = load_token()
    if not tok:
        return None
    c = _PROVIDER_CACHE.get(tok["access_token"])
    if c is None:
        _PROVIDER_CACHE.clear()
        c = _PROVIDER_CACHE[tok["access_token"]] = Upstox(tok["access_token"])
    return c


def status(cfg: dict | None = None) -> dict:
    """For the dashboard / bot: what's connected and until when."""
    cfg = cfg or load_config()
    tok = load_token()
    return {"configured": configured(cfg), "connected": bool(tok and configured(cfg)),
            "expires_at": tok["expires_at"] if tok else None, "user": tok.get("user") if tok else None}
