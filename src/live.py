"""The live loop: runs every trading day, polls during NSE hours, sends alerts.

Daily schedule (IST, trading days):
  brief_at (09:05)   pre-market brief
  09:15–15:30        full scan at each bar close (Upstox candles, no login needed) + live prices
                     every ltp_seconds once logged in; market-wide scanner; daily picks at send_at,
                     then live tracking of those picks; stale-feed alarm
  eod_at (15:35)     archive today's bars, score today's picks, end-of-day summary,
                     weekly retrain
"""
from __future__ import annotations

import html
import json
import logging
import os
import threading
import time
import urllib.request
from datetime import datetime, timedelta
from datetime import time as dtime

import numpy as np

from . import model as mdl
from . import signals as sg
from . import upstox
from . import verdict as vd
from .alerts import AlertManager, alerts_today, flush_outbox, send_telegram
from .config import STATE_DIR, read_env_file
from .fsutil import atomic_write, atomic_write_json, read_json
from .data import (LAST_SOURCE, drop_incomplete_bar, get_daily, get_intraday, interval_minutes, resample_bars,
                   source_note)
from .board import LiveBoard, format_board
from .features import intraday_features
from .health import FeedMonitor
from .market import (CLOSE, IST, OPEN, holiday_calendar_ok, is_trading_day, market_status,
                     next_open, now_ist, session_finished_today)
from .picks import compute_picks, format_saved
from .version import CodeWatch, describe
from .pickwatch import PickWatch, format_event
from .scanner import Scanner
from .trader import Trader
from . import trader as trd

log = logging.getLogger(__name__)
ENGINE_STATE = STATE_DIR / "engine_state.json"
LATEST_FILE = STATE_DIR / "latest.json"
HEARTBEAT_FILE = STATE_DIR / "heartbeat"  # touched every loop (<= 5 min); the dashboard checks it


def _minutes_since_open(now: datetime) -> float:
    return (now.hour * 60 + now.minute + now.second / 60) - (OPEN.hour * 60 + OPEN.minute)


SCAN_UNTIL = dtime(15, 31)  # one scan just after 15:30 catches the 15:25 bar


def in_session(now: datetime) -> bool:
    """Market hours plus a minute after the close for the last bar."""
    return is_trading_day(now) and OPEN <= now.time() <= SCAN_UNTIL


def ping_heartbeat(timeout: int = 5) -> None:
    """Ping external dead-man's switch URL (HEALTHCHECK_URL in env or .env); never raises."""
    url = os.getenv("HEALTHCHECK_URL") or read_env_file().get("HEALTHCHECK_URL")
    if not url:
        return
    try:
        urllib.request.urlopen(url, timeout=timeout).read()
    except Exception:
        pass


def next_bar_close(now: datetime, bar_min: int, settle_s: float) -> datetime:
    """The next moment a bar has just completed (bars start at 09:15 + k*bar_min), plus settle time."""
    open_dt = now.replace(hour=OPEN.hour, minute=OPEN.minute, second=0, microsecond=0)
    k = int(max(0.0, (now - open_dt).total_seconds() - settle_s) // (bar_min * 60)) + 1
    return open_dt + timedelta(minutes=k * bar_min, seconds=settle_s)


def parse_hhmm(v, default: str) -> dtime:
    """'09:05' -> time(9, 5). Also accepts YAML's base-60 reading of unquoted 15:35 (= 935)."""
    if isinstance(v, int):
        return dtime(v // 60 % 24, v % 60)
    try:
        hh, mm = map(int, str(v).split(":"))
        return dtime(hh, mm)
    except (ValueError, TypeError):
        hh, mm = map(int, default.split(":"))
        return dtime(hh, mm)


class LiveEngine:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.wl = cfg["watchlist"]
        self.idx = cfg.get("market_index", "^NSEI")
        self.alerts = AlertManager(cfg)
        self.imodel = mdl.load("intraday")
        self.imodel_auc = mdl.edge_auc(self.imodel["metrics"]) if self.imodel else None
        if self.imodel is None:
            log.warning("Intraday model missing – training will start automatically.")
        self.daily, self.mkt, self.daily_date = {}, None, None
        self.prev_prices: dict[str, float] = {}
        self.last_verdict: dict[str, str] = {}  # ticker -> last BUY/SELL/AVOID, for verdict alerts
        self.live_px: dict[str, dict] = {}       # ticker -> {"price", "prev_close", "ts"} from Upstox LTP
        self._next_scan_at: datetime | None = None
        self._lock = threading.Lock()
        self._state = self._load_state()
        self.bot = None
        self._upstox_srv = None
        self.stream = None          # src.stream.PriceStream while logged in during the session
        self._stream_token = None
        self.scanner = Scanner(cfg)
        self.pickwatch = PickWatch(cfg)
        self.trader = Trader(cfg)
        self.health = FeedMonitor(cfg)
        self.board = LiveBoard(cfg, self.get_state, self.set_state)
        self.code = CodeWatch()
        self._next_heartbeat = 0.0

    def maybe_ping_heartbeat(self, now_mono: float | None = None) -> bool:
        t = time.monotonic() if now_mono is None else now_mono
        if t < self._next_heartbeat:
            return False
        self._next_heartbeat = t + 60.0
        ping_heartbeat()
        return True

    def scan_list(self) -> list[str]:
        """Watchlist + stocks the market scanner promoted (hot right now)."""
        return self.wl + [t for t in self.scanner.promoted_tickers() if t not in self.wl]

    # ------------------------------------------------------------ live data source
    def live_client(self):
        """The logged-in Upstox client (live LTP/quotes), else None (bars only)."""
        try:
            return upstox.provider(self.cfg)
        except Exception as e:
            log.warning("Upstox provider error: %s", e)
            return None

    def ensure_stream(self, client):
        """Starts (or restarts after a new login) the WebSocket price stream; None if unavailable."""
        if not (self.cfg.get("data") or {}).get("stream", True):
            return None
        tok = (upstox.load_token() or {}).get("access_token")
        if not tok:
            self.stop_stream()
            return None
        if self.stream is not None and self._stream_token == tok and not self.stream.auth_failed:
            self.stream.set_tickers(self.scan_list() + [self.idx])  # newly promoted stocks
            return self.stream
        self.stop_stream()
        from . import stream as st
        if not st.available():
            return None
        if self._stream_token == tok:  # this login was already rejected by the stream
            return None
        self._stream_token = tok
        try:
            self.stream = st.PriceStream(tok, upstox.key_for)
            self.stream.start(self.scan_list() + [self.idx])
        except Exception as e:
            log.warning("Price stream could not start: %s", e)
            self.stream = None
        return self.stream

    def stop_stream(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream = None

    def _live_prices(self, client, tickers: list[str]) -> dict[str, dict]:
        """Streamed prices when the stream is healthy; anything it lacks comes from one REST call."""
        s = getattr(self, "stream", None)
        px = s.prices(tickers) if s is not None and s.healthy() else {}
        missing = [t for t in tickers if t not in px]
        if missing:
            px.update(client.ltp(missing))
        return px

    def data_note(self) -> str:
        return source_note()

    # ------------------------------------------------------------ persisted state (thread-safe)
    @staticmethod
    def _load_state() -> dict:
        data = read_json(ENGINE_STATE, {})
        return data if isinstance(data, dict) else {}

    def get_state(self, key, default=None):
        with self._lock:
            return self._state.get(key, default)

    def set_state(self, key, value):
        with self._lock:
            if value is None:
                self._state.pop(key, None)
            else:
                self._state[key] = value
            try:
                atomic_write_json(ENGINE_STATE, self._state)
            except OSError as e:
                log.error("Could not save engine state: %s", e)

    def _done_today(self, what: str, today=None) -> bool:
        return self.get_state(what) == str(today or now_ist().date())

    def _mark_done(self, what: str, today=None):
        self.set_state(what, str(today or now_ist().date()))

    def muted_until(self) -> datetime | None:
        v = self.get_state("mute_until")
        if not v:
            return None
        until = datetime.fromisoformat(v)
        if until.tzinfo is None:
            until = until.replace(tzinfo=IST)
        if until <= now_ist():
            self.set_state("mute_until", None)
            return None
        return until

    # ------------------------------------------------------------ data
    def refresh_daily(self):
        today = now_ist().date()
        if self.daily_date == today:
            return
        d = get_daily(self.wl + [self.idx], years=self.cfg["history"]["daily_years"])
        self.mkt = d.pop(self.idx, None)
        self.daily, self.daily_date = d, today

    def prev_close(self, t: str):
        df = self.daily.get(t)
        if df is None or df.empty:
            return self.scanner.prev_close(t)  # promoted stocks: from the scanner's baseline
        past = df[df.index.date < now_ist().date()]
        return float(past["Close"].iloc[-1]) if not past.empty else None

    # ------------------------------------------------------------ one scan
    def _scan_ticker(self, t: str, raw, sc: dict, base_min: int, tf: str, tf_min: int, window_min: int,
                     today: str, levels_in_scan: bool = True, mkt=None, market_up: bool | None = None):
        """Returns (state row, raw signals for the dashboard, signals eligible to send).
        With live LTP, price levels are checked every few seconds in fast_tick() instead."""
        last_px = float(raw["Close"].iloc[-1])  # includes the forming bar (for price levels)
        lp = self.live_px.get(t)
        if lp:
            last_px = lp["price"]
        done = drop_incomplete_bar(raw, base_min)
        if len(done) < 30:
            return None, [], []
        f = intraday_features(done, mkt)
        if tf_min == base_min:
            ft = f
        else:
            ft_raw = drop_incomplete_bar(resample_bars(raw, tf_min), tf_min)
            ft = intraday_features(ft_raw) if len(ft_raw) >= 30 else ft_raw.iloc[0:0]
        pc = (lp or {}).get("prev_close") or self.prev_close(t)
        prob = None
        if self.imodel is not None:
            p = mdl.predict(self.imodel, f.iloc[[-1]])[0]
            prob = None if np.isnan(p) else float(p)

        tech, vol = sc["technical"], sc["volume"]
        fresh = []
        if tech["enabled"] and len(ft):
            fresh += sg.technical(t, ft, tech, tf)
        if vol["enabled"]:
            fresh += sg.volume_moves(t, f, pc, vol)
        if sc["price_levels"]["enabled"] and levels_in_scan:
            # Seed with the previous bar's close so a restart doesn't fire on levels crossed long ago.
            prev = self.prev_prices.get(t)
            if prev is None and len(raw) >= 2:
                prev = float(raw["Close"].iloc[-2])
            fresh += sg.price_levels(t, last_px, prev, sc["price_levels"].get("levels"), today)
            self.prev_prices[t] = last_px
        if sc["ml"]["enabled"]:
            fresh += sg.ml_signal(t, prob, last_px, sc["ml"], self.imodel_auc)

        conf = sc.get("confluence") or {}
        if conf.get("enabled"):
            # Signals from the previous bars inside the window can confirm a signal on the latest bar.
            recent = []
            for k in range(1, max(1, window_min // tf_min)):
                if tech["enabled"] and len(ft) > k + 30:
                    recent += sg.technical(t, ft.iloc[:-k], tech, tf)
            for k in range(1, max(1, window_min // base_min)):
                if vol["enabled"] and len(f) > k + 25:
                    recent += sg.volume_moves(t, f.iloc[:-k], None, vol)
            to_send = sg.confluence(t, fresh, recent, conf)
        else:
            to_send = fresh

        n = f.iloc[-1]
        row = {"price": last_px, "prev_close": pc,
               "day_chg_pct": (last_px / pc - 1) * 100 if pc else None,
               "rsi": float(n["rsi"]), "vwap": float(n["vwap"]),
               "vol_ratio": None if np.isnan(n["vol_ratio"]) else float(n["vol_ratio"]),
               "p_up_30m": prob, "bar_time": n.name.isoformat(),
               "signals": [s["message"] for s in fresh]}
        vcfg = self.cfg.get("verdict") or {}
        if vcfg.get("enabled", True):
            bar = {**n.to_dict(), "Close": last_px}
            ml_ok = self.imodel_auc is not None and self.imodel_auc >= sc["ml"].get("min_test_auc", 0.52)
            row["verdict"] = vd.decide(bar, p_up=prob, ml_ok=ml_ok, daily_trend_up=self._daily_trend(t),
                                       market_up=market_up, mins_since_open=_minutes_since_open(now_ist()),
                                       cfg=vcfg, ml_cfg=sc["ml"])
            for s in to_send:
                s["verdict"] = row["verdict"]
        return row, fresh, to_send

    def _daily_trend(self, t: str) -> bool | None:
        df = self.daily.get(t)
        if df is None or df.empty:
            return None
        return vd.daily_trend_up(df[df.index.date < now_ist().date()])

    def tick(self) -> dict:
        now = now_ist()
        today = now.date().isoformat()
        sc = self.cfg["signals"]
        base = self.cfg["history"]["intraday_interval"]
        base_min = interval_minutes(base)
        tf = sc["technical"].get("timeframe") or base
        tf_min = max(base_min, interval_minutes(tf))
        window_min = int((sc.get("confluence") or {}).get("window_minutes", 15))

        tickers = self.scan_list()
        promoted = set(tickers) - set(self.wl)
        intra = get_intraday(tickers + [self.idx], base, days=5)  # index: market-relative features
        mkt_bars = intra.get(self.idx)
        mkt_up = None
        if mkt_bars is not None and not mkt_bars.empty:
            mkt_done = drop_incomplete_bar(mkt_bars, base_min)
            if len(mkt_done) >= 30:
                mf = intraday_features(mkt_done)
                vw = float(mf["vwap"].iloc[-1])
                if not np.isnan(vw):
                    mkt_up = bool(float(mf["Close"].iloc[-1]) > vw)
        self._check_bars(intra, now, base_min)
        # Logged in: levels are handled every few seconds by fast_tick(), not here.
        levels_in_scan = self.live_client() is None
        state, all_raw, to_send = {}, [], []
        for t in tickers:
            raw = intra.get(t)
            if raw is None or raw.empty:
                log.warning("No intraday data for %s", t)
                continue
            row, fresh, send = self._scan_ticker(t, raw, sc, base_min, tf, tf_min, window_min, today,
                                                 levels_in_scan=levels_in_scan, mkt=mkt_bars, market_up=mkt_up)
            if row is None:
                continue
            if t in promoted:
                row["promoted"] = True
            state[t] = row
            all_raw += fresh
            to_send += send
        # Direct "BUY now" / "SELL now" alerts when a stock's verdict changes. Today's last verdicts
        # are kept on disk so a restart doesn't re-announce every stock's current call.
        if not self.last_verdict:
            saved = self.get_state("last_verdict") or {}
            if saved.get("day") == today:
                self.last_verdict.update(saved.get("verdicts", {}))
        before = dict(self.last_verdict)
        verdict_alerts = vd.changes(state, self.last_verdict, self.cfg.get("verdict"))
        if not self._trading_on():  # with trading on, entry/exit messages replace "BUY NOW" alerts
            to_send += verdict_alerts
        if self.last_verdict != before:
            self.set_state("last_verdict", {"day": today, "verdicts": dict(self.last_verdict)})

        quiet = float(sc.get("quiet_after_open_minutes", 0) or 0)
        if quiet and _minutes_since_open(now) < quiet:
            held = [s for s in to_send if s["kind"] != "level"]
            to_send = [s for s in to_send if s["kind"] == "level"]
            if held:
                log.info("Quiet period after the open: holding %d signal(s)", len(held))

        muted = self.muted_until() is not None
        sent = self.alerts.emit(to_send, muted=muted, note=self.data_note())
        self._latest = {"updated": now.isoformat(timespec="seconds"), "status": market_status(now),
                        "source": LAST_SOURCE.get("source"), "delayed": LAST_SOURCE.get("delayed"),
                        "stocks": state}
        self._write_latest()
        log.info("Scan %s [%s]: %d stocks, %d raw signals, %d eligible, %d new alerts %s",
                 now.strftime("%H:%M:%S"), LAST_SOURCE.get("source"), len(state), len(all_raw), len(to_send),
                 len(sent), "logged (muted)" if muted else "sent")
        self.health.ok("scan", now)
        self.trade(now, state=state, intra=intra)
        self.maybe_send_picks(now, intra)
        self.track_picks(now, intra=intra, prices={t: r["price"] for t, r in state.items()})
        return state

    # ------------------------------------------------------------ intraday trade signals
    def _trading_on(self) -> bool:
        tr = getattr(self, "trader", None)
        return tr is not None and tr.enabled()

    def model_ok(self) -> bool:
        ml = self.cfg["signals"]["ml"]
        return bool(ml.get("enabled", True) and self.imodel_auc is not None
                    and self.imodel_auc >= ml.get("min_test_auc", 0.52))

    def trade(self, now: datetime, state: dict | None = None, intra: dict | None = None,
              prices: dict | None = None):
        """Entry and exit signals -> Telegram (sent even when alerts are muted: they are trades)."""
        if not self._trading_on():
            return
        try:
            events = []
            if intra:
                events += self.trader.on_bars(intra, now)
            if state:
                events += self.trader.on_scan(state, now, self.model_ok(), self.cfg["signals"]["ml"])
                prices = {**{t: r["price"] for t, r in state.items()}, **(prices or {})}
            if prices:
                events += self.trader.on_prices(prices, now)
        except Exception as e:
            log.exception("Intraday trade tracking failed: %s", e)
            return
        cost = trd.cost_pct(self.cfg)
        for e in events:
            p = e["pos"]
            log.info("Trade %s: %s %s at %s%s", e["type"], p["side"], p["ticker"],
                     p.get("exit") or p["entry"], f" ({p['reason']}, {p['net_pct']:+.2f}% net)" if e["type"] == "exit" else "")
            send_telegram(self.cfg, trd.format_event(e, cost))

    # ------------------------------------------------------------ live pick tracking
    def track_picks(self, now: datetime, intra: dict | None = None, prices: dict | None = None):
        """Entries at the open, target/stop hits from bars and live prices -> Telegram."""
        try:
            self.pickwatch.sync(now)
            events = []
            if intra:
                events += self.pickwatch.on_bars(intra, now)
            if prices:
                events += self.pickwatch.on_prices(prices, now)
        except Exception as e:
            log.exception("Live pick tracking failed: %s", e)
            return
        for e in events:
            log.info("Pick %s: %s", e["type"], e["ticker"])
            if (self.cfg.get("tracking") or {}).get("live_alerts", True):
                send_telegram(self.cfg, format_event(e, self.pickwatch.cost))  # not muted: these are picks

    # ------------------------------------------------------------ feed health
    def _check_bars(self, intra: dict, now: datetime, bar_min: int):
        """Is the newest 5-minute bar as recent as the data source allows?"""
        if not intra:
            self.health.fail("bars", "no intraday data came back for any stock", now)
            return
        allowed = 2 * bar_min + float((self.cfg.get("health") or {}).get("bars_grace_minutes", 5))
        if _minutes_since_open(now) < allowed:
            return  # too early in the session for a verdict
        last = sorted(df.index[-1] for df in intra.values() if df is not None and not df.empty)
        if not last:
            self.health.fail("bars", "no intraday data came back for any stock", now)
            return
        newest = last[len(last) // 2]  # median stock
        lag = (now - newest.to_pydatetime()).total_seconds() / 60 - bar_min
        if lag > allowed:
            self.health.fail("bars", f"newest bar is from {newest:%d %b %H:%M} ({lag:.0f} min old)", now)
        else:
            self.health.ok("bars", now)

    def _write_latest(self):
        try:
            atomic_write_json(LATEST_FILE, self._latest)
        except OSError as e:
            log.error("Could not write latest.json: %s", e)

    def fast_tick(self, client) -> int:
        """Real-time LTP for the watchlist (one request): price-level alerts within seconds and
        live prices for the dashboard. Returns the number of alerts sent."""
        now = now_ist()
        try:
            px = self._live_prices(client, self.scan_list() + [self.idx])
        except upstox.UpstoxAuthError as e:
            log.warning("%s", e)
            self.live_px = {}
            self.health.fail("auth", self.upstox_login_text(), now)
            return 0
        except Exception as e:
            log.warning("LTP request failed: %s", e)
            self.health.fail("ltp", f"last error: {html.escape(str(e)[:150])}", now)
            return 0
        if not px:
            self.health.fail("ltp", "Upstox answered with no prices", now)
            return 0
        self.health.ok("auth", now)
        self.health.ok("ltp", now)
        self.health.prices({t: p["price"] for t, p in px.items()}, now)
        self.live_px.update(px)
        self.trade(now, prices={t: p["price"] for t, p in px.items()})
        self.track_picks(now, prices={t: p["price"] for t, p in px.items()})
        sc = self.cfg["signals"]
        sigs = []
        if sc["price_levels"]["enabled"]:
            levels = sc["price_levels"].get("levels")
            for t in self.wl:
                p = px.get(t)
                if not p:
                    continue
                prev = self.prev_prices.get(t)
                sigs += sg.price_levels(t, p["price"], prev, levels, now.date().isoformat())
                self.prev_prices[t] = p["price"]
        sent = self.alerts.emit(sigs, muted=self.muted_until() is not None, note="live · Upstox") if sigs else []
        # Refresh prices in the last scan's snapshot so the dashboard shows live LTP.
        snap = getattr(self, "_latest", None)
        if snap:
            for t, p in px.items():
                row = snap["stocks"].get(t)
                if row:
                    row["price"] = p["price"]
                    pc = p.get("prev_close") or row.get("prev_close")
                    row["prev_close"] = pc
                    row["day_chg_pct"] = (p["price"] / pc - 1) * 100 if pc else None
            idx = px.get(self.idx)
            if idx:
                snap["index"] = {"ticker": self.idx, **idx,
                                 "day_chg_pct": (idx["price"] / idx["prev_close"] - 1) * 100
                                 if idx.get("prev_close") else None}
            snap["ltp_updated"] = now.isoformat(timespec="seconds")
            self._write_latest()
        return len(sent)

    # ------------------------------------------------------------ scheduled messages
    def maybe_send_picks(self, now: datetime, intra: dict):
        pc = self.cfg["daily_picks"]
        if not pc["enabled"] or self._done_today("picks_sent_on", now.date()):
            return
        if now.time() < parse_hhmm(pc["send_at"], "09:35"):
            return
        try:
            compute_picks(self.cfg, self.daily, self.mkt, intra,
                          live_prices={t: p["price"] for t, p in self.live_px.items()})
            pj = json.loads((STATE_DIR / "picks_latest.json").read_text())
            send_telegram(self.cfg, format_saved(pj, self.cfg))
            log.info("Daily picks sent: %s", [p["ticker"] for p in pj["picks"]])
        except Exception as e:
            log.exception("Daily picks failed: %s", e)
        self._mark_done("picks_sent_on", now.date())

    def build_brief(self) -> str:
        from .reports import premarket_brief
        daily, mkt = self.daily, self.mkt
        if not daily:  # e.g. /brief before the first refresh
            d = get_daily(self.wl + [self.idx], years=self.cfg["history"]["daily_years"])
            mkt = d.pop(self.idx, None)
            daily = d
        return premarket_brief(self.cfg, daily, mkt, now_ist())

    def maybe_premarket_brief(self, now: datetime):
        rc = self.cfg.get("reports", {})
        if not rc.get("premarket_brief", True) or not is_trading_day(now):
            return
        at = parse_hhmm(rc.get("brief_at"), "09:05")
        # Send between brief_at and the open only; a brief at 13:00 would be stale.
        if not (at <= now.time() < OPEN) or self._done_today("brief_sent_on", now.date()):
            return
        self._mark_done("brief_sent_on", now.date())
        try:
            self.refresh_daily()
            send_telegram(self.cfg, self.build_brief())
            log.info("Pre-market brief sent.")
        except Exception as e:
            log.exception("Pre-market brief failed: %s", e)

    def maybe_end_of_day(self, now: datetime) -> bool:
        """Archive bars, score picks, send the summary. Returns True if it ran."""
        rc = self.cfg.get("reports", {})
        if not is_trading_day(now) or now.time() < parse_hhmm(rc.get("eod_at"), "15:35"):
            return False
        if self._done_today("summary_sent_on", now.date()):
            return False
        self._mark_done("summary_sent_on", now.date())
        interval = self.cfg["history"]["intraday_interval"]
        try:  # imports too: a broken module must not stop the archive or the rest of the loop
            from . import tracking
            from .reports import eod_summary
            from .store import save_intraday
            self.refresh_daily()
            intra = get_intraday(self.wl + [self.idx], interval, days=5)
            save_intraday(intra, interval)
            rows = tracking.evaluate_session(now.date(), intra, float(self.cfg["tracking"]["cost_pct"]))
            if rows:
                log.info("Picks scored: %s", [(r["ticker"], r.get("outcome"), r.get("net_ret_pct")) for r in rows])
            if rc.get("eod_summary", True):
                send_telegram(self.cfg, eod_summary(self.cfg, self.daily, self.mkt, intra, self.idx,
                                                    alerts_today(now.date()), rows, next_open(now),
                                                    trades_text=trd.format_session(self.trader.data, now)))
        except Exception as e:
            log.exception("End-of-day job failed: %s", e)
        return True

    def maybe_swing(self, now: datetime) -> bool:
        """After the close: record finished swing periods and rebalance the portfolio when due.
        Retries every 15 minutes if the day's final bars aren't in yet."""
        from . import swing
        try:
            s = swing.settings(self.cfg)
        except ValueError as e:
            log.error("%s", e)
            return False
        if not s["enabled"] or not session_finished_today(now) or now.time() < parse_hhmm(s["send_at"], "16:00"):
            return False
        if self._done_today("swing_on", now.date()):
            return False
        retry = getattr(self, "_swing_retry_at", None)
        if retry is not None and now < retry:
            return False
        try:
            daily, mkt = swing.load_universe_daily(self.cfg)
            closed = swing.update(self.cfg, daily, now.date())
            msg = swing.format_closed(closed) if closed else ""
            if swing.due(self.cfg, now):
                panel = swing.build(self.cfg, daily, mkt)
                bt = swing.cached_backtest(self.cfg, panel)
                ok, why = swing.edge(bt, self.cfg)
                if ok or not s["require_edge"]:
                    port = swing.rebalance(self.cfg, panel, now, bt)
                    msg = swing.format_rebalance(port, bt, closed,
                                                 capital=(self.cfg.get("swing") or {}).get("capital"))
                    self.set_state("swing_block_notice", None)
                    log.info("Swing portfolio rebalanced: %s", [x["ticker"] for x in port["holdings"]])
                elif self.get_state("swing_block_notice") != why:  # tell once, not every day
                    held = swing.load_portfolio()
                    msg = "\n".join(x for x in (msg, (
                        f"⚠️ <b>Swing strategy paused</b>: the back-test no longer shows an edge ({html.escape(why)})."
                        + (" Not rebalancing; consider selling the current holdings (/swing)." if held else ""))) if x)
                    self.set_state("swing_block_notice", why)
            if msg:
                send_telegram(self.cfg, msg)
            self._mark_done("swing_on", now.date())
            self._swing_retry_at = None
            return True
        except Exception as e:
            log.exception("Swing portfolio job failed (retrying in 15 min): %s", e)
            self._swing_retry_at = now + timedelta(minutes=15)
            return False

    def ensure_models(self, max_age_days: int = 7):
        """Trains on first run, and retrains when the last training run is over a week old."""
        from .model import train_all
        age = mdl.last_train_age_days()
        if age is not None and age < max_age_days and self.imodel is not None:
            return
        t = getattr(self, "_train_thread", None)
        if t is not None and t.is_alive():
            return
        log.info("Training models on real history (%s), in the background…",
                 "first run" if age is None else f"{age:.0f} days old")
        send_telegram(self.cfg, "🧠 Training models on the latest market history (in the background; "
                                "alerts keep running)…")
        self._train_thread = threading.Thread(target=self._train, args=(train_all,), name="training",
                                              daemon=True)
        self._train_thread.start()

    def _train(self, train_all):
        try:
            with upstox.background():  # leave Upstox rate headroom for the live scans
                res = train_all(self.cfg)
            self.imodel = mdl.load("intraday")
            self.imodel_auc = mdl.edge_auc(self.imodel["metrics"])
            lines = ["🧠 Training finished (walk-forward test, 0.50 = chance)."]
            for name in ("daily", "intraday"):
                m = res.get(name)
                if not m:
                    continue
                state = "updated" if m.get("promoted") else "kept the previous model"
                wl_auc = (f", {m['auc_watchlist']:.3f} on your watchlist (trained on {m['universe_size']} stocks)"
                          if m.get("auc_watchlist") is not None else "")
                lines.append(f"{name.capitalize()}: AUC {m['auc']:.3f}{wl_auc} – {state} "
                             f"({m.get('promotion_reason', '')})")
            send_telegram(self.cfg, "\n".join(lines))
        except Exception as e:
            log.exception("Training failed: %s", e)

    def reload_config_if_changed(self):
        from .config import ROOT, load_config
        from .market import _holidays
        try:
            m = (ROOT / "config.yaml").stat().st_mtime
        except OSError:
            return
        if getattr(self, "_cfg_mtime", None) is None:
            self._cfg_mtime = m
        elif m != self._cfg_mtime:
            self._cfg_mtime = m
            try:
                self.cfg = load_config()
            except Exception as e:
                log.error("Ignoring invalid config.yaml: %s", e)
                return
            self.alerts.cfg = self.cfg
            if (self.cfg.get("scanner") or {}).get("universe") != self.scanner.name:
                self.scanner._day = None  # new universe: reload list + baseline at the next scan
            self.scanner.cfg = self.pickwatch.cfg = self.health.cfg = self.board.cfg = self.trader.cfg = self.cfg
            _holidays.cache_clear()  # extra_holidays may have changed
            if self.cfg["watchlist"] != self.wl:
                self.wl, self.daily_date = self.cfg["watchlist"], None
            log.info("config.yaml changed – settings reloaded.")

    def _seconds_to_next_event(self, now: datetime) -> float:
        """While closed: sleep until the next open, brief or end-of-day job (max 5 min)."""
        rc = self.cfg.get("reports", {})
        targets = [next_open(now)]
        day = now.replace(second=0, microsecond=0)
        for t in (parse_hhmm(rc.get("brief_at"), "09:05"), parse_hhmm(rc.get("eod_at"), "15:35"),
                  parse_hhmm((self.cfg.get("upstox") or {}).get("login_reminder_at"), "08:30"),
                  parse_hhmm((self.cfg.get("swing") or {}).get("send_at"), "16:00")):
            cand = day.replace(hour=t.hour, minute=t.minute)
            if cand <= now:
                cand += timedelta(days=1)
            targets.append(cand)
        wait = min((t - now).total_seconds() for t in targets)
        return min(max(wait, 15), 300)

    # ------------------------------------------------------------ Upstox login reminder
    def upstox_login_text(self) -> str:
        url = upstox.auth_url(self.cfg).replace("&", "&amp;")  # Telegram HTML needs escaped &
        return ("🔑 <b>Upstox login needed for live prices</b> (tokens expire at 03:30 every day).\n"
                f'<a href="{url}">Tap here to log in</a>.\n'
                "On this PC the app catches the login by itself. On a phone the page after login won't "
                "load – copy its address and send it here as:\n<code>/upstox &lt;address&gt;</code>\n"
                "Until then scans still run on 5-minute bars, but price-level alerts wait for each bar "
                "close and the market scanner is slower.")

    def maybe_upstox_reminder(self, now: datetime, force: bool = False):
        """One Telegram reminder per trading day at login_reminder_at (and at startup if needed)."""
        u = self.cfg.get("upstox") or {}
        if not upstox.configured(self.cfg):
            return
        if upstox.load_token() or not is_trading_day(now) or now.time() > CLOSE:
            return
        if not force and now.time() < parse_hhmm(u.get("login_reminder_at"), "08:30"):
            return
        if self._done_today("upstox_reminded_on", now.date()):
            return
        self._mark_done("upstox_reminded_on", now.date())
        send_telegram(self.cfg, self.upstox_login_text())
        log.info("Upstox login reminder sent.")

    def _start_msg_data_line(self) -> str:
        if not upstox.configured(self.cfg):
            return ("\n⚠️ Data: Upstox 5-minute bars only. Add your Upstox API key/secret in Settings for "
                    "live prices every few seconds.")
        tok = upstox.load_token()
        if tok:
            return f"\nData: live via Upstox (login valid until {tok['expires_at'][11:16]} tomorrow)."
        return "\n⚠️ Data: Upstox not logged in today – 5-minute bars only until you do."

    def maybe_scan_market(self, now: datetime, client) -> int:
        """Tier 1: the whole index (every few seconds when logged in, every few minutes without).
        Newly hot stocks are announced and join the full scan. Returns alerts sent."""
        if not self.scanner.due(now, live=client is not None):
            return 0
        try:
            sigs = self.scanner.run(now, client, self.wl)
        except upstox.UpstoxAuthError as e:
            log.warning("%s", e)
            self.health.fail("auth", self.upstox_login_text(), now)
            return 0
        except Exception as e:
            log.warning("Market scan failed: %s", e)
            return 0
        if not sigs or not (self.cfg.get("scanner") or {}).get("alert", True):
            return 0
        note = "live · Upstox" if client is not None else "Upstox day bars"
        return len(self.alerts.emit(sigs, muted=self.muted_until() is not None, note=note))

    # ------------------------------------------------------------ live board (pinned message)
    def board_text(self, now: datetime, closed: bool = False) -> str:
        return format_board(getattr(self, "_latest", None), self.scanner.result, self.pickwatch.data,
                            self.health.summary(), now, self.pickwatch.cost, closed=closed,
                            trades=self.trader.data)

    def maybe_update_board(self, now: datetime, force_new: bool = False) -> bool:
        if not self.board.enabled() or not getattr(self, "_latest", None):
            return False
        if not force_new and not self.board.due(now):
            return False
        try:
            return self.board.update(self.board_text(now), now, force_new=force_new)
        except Exception as e:
            log.warning("Live board update failed: %s", e)
            return False

    def maybe_close_board(self, now: datetime):
        """After the session: one last edit with the final prices."""
        if not (is_trading_day(now) and now.time() > SCAN_UNTIL) or not self.board.needs_close(now):
            return
        try:
            self.board.update(self.board_text(now, closed=True), now, closed=True)
        except Exception as e:
            log.warning("Live board close failed: %s", e)

    def warm_up_scanner(self, now: datetime):
        """Before the open: download the index list and the daily baseline, so the first market
        scan at 09:20 doesn't wait 10-30 s for them."""
        if (not self.scanner.enabled() or not is_trading_day(now)
                or not (dtime(8, 0) <= now.time() < OPEN) or self.scanner._day == now.date()):
            return
        try:
            self.scanner.prepare(now.date())
        except Exception as e:
            log.warning("Scanner warm-up failed (will retry at the first scan): %s", e)
            self.scanner._day = now.date()  # don't hammer the download every loop
            self.scanner.universe = []

    def _upstox_expected(self) -> bool:
        return upstox.configured(self.cfg)

    def _session_loop(self):
        """Market hours: live LTP every few seconds + a full scan right after each bar closes."""
        d = self.cfg.get("data") or {}
        base_min = interval_minutes(self.cfg["history"]["intraday_interval"])
        settle = float(d.get("bar_settle_seconds", 3))
        now = now_ist()
        client = self.live_client()
        if client is None:  # not logged in: no LTP; bars (public candles) still scanned at each bar close
            if self._upstox_expected():
                self.health.fail("auth", self.upstox_login_text(), now)
            self.health.ok("ltp", now)
            self.health.ok("frozen", now)
            self.stop_stream()
        else:
            self.ensure_stream(client)
        if self._next_scan_at is None or now >= self._next_scan_at:
            self.refresh_daily()
            self.maybe_scan_market(now, client)  # may promote stocks into this scan
            if client is not None:
                self.fast_tick(client)      # fresh LTP first, so the scan uses it
            self.tick()
            self._next_scan_at = next_bar_close(now_ist(), base_min, settle)
        else:
            if client is not None:
                self.fast_tick(client)
            self.maybe_scan_market(now_ist(), client)
        self.health.check(now_ist())
        self.maybe_update_board(now_ist())
        self.maybe_ping_heartbeat()
        streaming = self.stream is not None and self.stream.healthy()
        step = (float(d.get("stream_tick_seconds", 1)) if streaming
                else float(d.get("ltp_seconds", 5)) if client is not None else 30.0)
        until_scan = (self._next_scan_at - now_ist()).total_seconds()
        time.sleep(max(0.5, min(step, until_scan)))

    def maybe_code_warning(self):
        """One Telegram message when the source files on disk no longer match the running code."""
        try:
            msg = self.code.check()
        except Exception as e:  # a check must never stop the engine
            log.warning("Code version check failed: %s", e)
            return
        if msg:
            send_telegram(self.cfg, msg)

    def run(self):
        from .bot import CommandBot
        log.info("Live engine started. Market: %s. Code: %s", market_status(), describe(self.code.running))
        # Fresh monitor = no known problems; overwrite health.json so the dashboard doesn't keep
        # showing a problem saved by the previous run (e.g. an outage before a restart).
        self.health._write(now_ist())
        if upstox.configured(self.cfg):
            self._upstox_srv = upstox.start_callback_server(self.cfg)
        self.ensure_models()
        if not self._done_today("started_msg_on"):
            warn = ""
            if not holiday_calendar_ok():
                warn = ("\n⚠️ NSE holiday list for this year looks incomplete – add holidays under "
                        "extra_holidays in config.yaml.")
            cmds = "\nSend /help for commands." if self.cfg["telegram"].get("commands", True) else ""
            send_telegram(self.cfg, f"✅ NSE alert bot started. Watching {len(self.wl)} stocks. "
                                    f"Market: {market_status()}{self._start_msg_data_line()}{warn}{cmds}"
                                    f"\nCode: {describe(self.code.running)}")
            self._mark_done("started_msg_on")
        else:
            log.info("Restarted (start message already sent today).")
        self.maybe_upstox_reminder(now_ist(), force=True)
        self.bot = CommandBot(self)
        self.bot.start()
        last_idle_log = 0.0
        while True:
            try:
                self.reload_config_if_changed()
                flush_outbox(self.cfg)  # alerts that failed while the network was down
                now = now_ist()
                atomic_write(HEARTBEAT_FILE, now.isoformat(timespec="seconds"))
                self.maybe_ping_heartbeat()
                self.maybe_code_warning()
                if in_session(now):
                    self.maybe_upstox_reminder(now)
                    self._session_loop()
                    continue
                self.health.reset(now)
                self.stop_stream()
                if is_trading_day(now) and now.time() > CLOSE and self.pickwatch.open_tickers():
                    self.pickwatch.end_session(now)
                for e in (self.trader.end_session(now) if self._trading_on() else []):
                    send_telegram(self.cfg, trd.format_event(e, trd.cost_pct(self.cfg)))
                self.maybe_close_board(now)
                self.warm_up_scanner(now)
                self.maybe_upstox_reminder(now)
                self.maybe_premarket_brief(now)
                if self.maybe_end_of_day(now):
                    self.ensure_models()
                self.maybe_swing(now)
                wait = self._seconds_to_next_event(now_ist())
                if time.time() - last_idle_log > 1800:  # heartbeat for the dashboard, not log spam
                    nxt = next_open()
                    log.info("Market %s. Next open %s (in %.1f h).", market_status(), nxt,
                             (nxt - now_ist()).total_seconds() / 3600)
                    last_idle_log = time.time()
                time.sleep(wait)
            except KeyboardInterrupt:
                log.info("Stopped by user.")
                break
            except Exception as e:
                log.exception("Tick failed (will retry): %s", e)
                now = now_ist()
                if in_session(now):
                    self.health.fail("scan", f"last error: {html.escape(str(e)[:150])}", now)
                    self.health.check(now)
                time.sleep(self.cfg["live"]["poll_seconds"])
        self.stop_stream()
        if self.bot:
            self.bot.stop()
        if self._upstox_srv:
            self._upstox_srv.shutdown()
