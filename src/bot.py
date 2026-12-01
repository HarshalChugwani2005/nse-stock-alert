"""Two-way Telegram commands, polled in a background thread by the live engine.

Only messages from the configured chat id are obeyed. Anyone else who finds the bot gets
told their own chat id (handy during setup) and nothing else.
"""
from __future__ import annotations

import html
import json
import logging
import re
import threading
import time
from datetime import datetime, timedelta

import requests

from .config import STATE_DIR, load_config, save_config
from .fsutil import atomic_write_json, read_json
from .market import market_status, next_open, now_ist
from .version import describe

log = logging.getLogger(__name__)
LAST_CHAT_FILE = STATE_DIR / "last_seen_chat.json"

HELP = """<b>Commands</b>
/status – engine, market and model status
/trades – intraday trades: open positions with live P&amp;L, today's exits, forward record
/movers – market scanner: unusual stocks across the index, breadth, top gainers/losers
/board – re-post the pinned live board at the bottom of the chat
/price SYMBOL – live price, day change, RSI, VWAP
/verdict [SYMBOL] – BUY / SELL / AVOID call for one stock, or all of them
/add SYMBOL · /remove SYMBOL – edit the watchlist
/level SYMBOL above|below PRICE [note] – add a price alert
/levels – list your price alerts · /unlevel SYMBOL – remove them
/mute 30m|2h|today · /unmute – pause alerts (trade signals and reports still arrive)
/picks · /swing · /track – daily picks and swing portfolio (off in intraday mode)
/brief – pre-market brief now
/version – which code the engine is running, and whether a restart is needed
/upstox – live-data login status and link · /upstox &lt;redirect address&gt; – finish the login"""


def _norm(sym: str) -> str:
    s = sym.strip().upper()
    return s if s.endswith((".NS", ".BO")) or s.startswith("^") else f"{s}.NS"


def _short(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "")


def parse_duration(arg: str, now: datetime) -> datetime | None:
    """'30m', '2h', '1d', 'today' -> mute-until time (IST)."""
    arg = (arg or "1h").strip().lower()
    if arg in ("today", "day", "eod"):
        return now.replace(hour=23, minute=59, second=0, microsecond=0)
    m = re.fullmatch(r"(\d+)\s*(m|min|h|hr|d)?", arg)
    if not m:
        return None
    n, unit = int(m.group(1)), (m.group(2) or "m")
    delta = {"m": timedelta(minutes=n), "min": timedelta(minutes=n), "h": timedelta(hours=n),
             "hr": timedelta(hours=n), "d": timedelta(days=n)}[unit]
    return now + delta


class CommandBot:
    def __init__(self, engine):
        self.engine = engine
        self.started = time.time()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._conflict_logged = False

    # ------------------------------------------------------------ plumbing
    @property
    def cfg(self) -> dict:
        return self.engine.cfg

    def start(self):
        tg = self.cfg.get("telegram", {})
        if not (tg.get("enabled", True) and tg.get("bot_token") and tg.get("chat_id")):
            log.info("Telegram commands off (Telegram not configured).")
            return
        if not tg.get("commands", True):
            log.info("Telegram commands disabled in config.")
            return
        self._thread = threading.Thread(target=self._loop, name="telegram-commands", daemon=True)
        self._thread.start()
        log.info("Telegram commands active. Send /help to your bot.")

    def stop(self):
        self._stop.set()

    def _api(self, method: str, **params):
        token = self.cfg["telegram"]["bot_token"]
        r = requests.post(f"https://api.telegram.org/bot{token}/{method}", data=params, timeout=40)
        return r

    def reply(self, chat_id, text: str):
        from .alerts import _split_message
        for part in _split_message(text):
            try:
                self._api("sendMessage", chat_id=chat_id, text=part, parse_mode="HTML",
                          disable_web_page_preview=True)
            except requests.RequestException as e:
                log.warning("Reply failed: %s", e)

    def _loop(self):
        offset = self.engine.get_state("tg_offset")
        while not self._stop.is_set():
            try:
                params = {"timeout": 25, "allowed_updates": json.dumps(["message"])}
                if offset is not None:
                    params["offset"] = offset
                r = self._api("getUpdates", **params)
                if r.status_code == 409:  # another process is polling this bot
                    if not self._conflict_logged:
                        log.error("Telegram commands: another program is reading this bot's messages "
                                  "(is a second copy of the engine running?). Retrying quietly.")
                        self._conflict_logged = True
                    time.sleep(30)
                    continue
                if r.status_code != 200:
                    time.sleep(10)
                    continue
                for upd in r.json().get("result", []):
                    offset = upd["update_id"] + 1
                    self.engine.set_state("tg_offset", offset)
                    self._handle_update(upd)
            except requests.RequestException:
                time.sleep(10)
            except Exception as e:  # never let a bad command kill the thread
                log.exception("Telegram command loop error: %s", e)
                time.sleep(5)

    def _handle_update(self, upd: dict):
        msg = upd.get("message") or {}
        chat = (msg.get("chat") or {}).get("id")
        text = (msg.get("text") or "").strip()
        if not chat or not text:
            return
        try:
            atomic_write_json(LAST_CHAT_FILE, {"chat_id": str(chat), "at": time.time()}, indent=None, default=None)
        except OSError:
            pass
        if msg.get("date", 0) < self.started - 120:
            return  # backlog from before this run (e.g. the setup "hi")
        if str(chat) != str(self.cfg["telegram"]["chat_id"]):
            self.reply(chat, f"This bot is private. Your chat id is <code>{chat}</code>.")
            return
        if not text.startswith("/"):
            self.reply(chat, "Send /help for the list of commands.")
            return
        cmd, *args = text.split()
        cmd = cmd[1:].split("@")[0].lower()
        handler = getattr(self, f"cmd_{cmd}", None)
        if handler is None:
            self.reply(chat, f"Unknown command /{cmd}. Send /help.")
            return
        try:
            self.reply(chat, handler(args))
        except Exception as e:
            log.exception("Command /%s failed", cmd)
            self.reply(chat, f"/{html.escape(cmd)} failed: {html.escape(str(e))}")

    # ------------------------------------------------------------ commands (return reply text)
    def cmd_help(self, args):
        return HELP

    cmd_start = cmd_help

    def cmd_status(self, args):
        from . import model as mdl
        from .alerts import alerts_today
        latest = STATE_DIR / "latest.json"
        st_latest = read_json(latest)
        last_scan = st_latest.get("updated", "?")[11:19] if isinstance(st_latest, dict) else "never"
        from . import upstox
        mute = self.engine.muted_until()
        us = upstox.status(self.cfg)
        if us["connected"]:
            data = f"Data: live via Upstox (login valid until {us['expires_at'][11:16]})"
        else:
            data = "Data: ⚠️ Upstox 5-minute bars only – " + ("send /upstox to log in for live prices"
                                                              if us["configured"] else "add Upstox API keys in Settings")
        promoted = getattr(getattr(self.engine, "scanner", None), "promoted", None) or {}
        extra = (f" · +{len(promoted)} hot from the market scanner ({', '.join(_short(t) for t in promoted)})"
                 if promoted else "")
        lines = [f"<b>Status</b> · {now_ist():%a %d %b %H:%M} IST",
                 f"Market: {market_status()} (next open {next_open():%a %d %b %H:%M})", data,
                 f"Watching {len(self.cfg['watchlist'])} stocks · last scan {last_scan}" + extra,
                 f"Alerts today: {alerts_today()}",
                 f"Alerts muted until {mute:%a %H:%M}" if mute else "Alerts: on",
                 f"Engine up {(time.time() - self.started) / 3600:.1f} h"]
        code = getattr(self.engine, "code", None)
        if code is not None:
            lines.append("Code: " + describe(code.running)
                         + (" · ⚠️ newer code on disk, restart to load it (/version)" if code.changed() else ""))
        hm = getattr(self.engine, "health", None)
        problems = hm.summary() if hm else []
        lines.insert(3, ("⚠️ Feed: " + "; ".join(problems)) if problems else "Feed: OK")
        for name in ("daily", "intraday"):
            b = mdl.load(name)
            if b:
                m = b["metrics"]
                lines.append(f"{name.capitalize()} model AUC {m['auc']:.3f} (trained {m['trained_at'][:10]})")
        return "\n".join(lines)

    def cmd_trades(self, args):
        from . import trader
        tr = getattr(self.engine, "trader", None)
        data = tr.data if tr is not None else None
        if data is None:
            data = read_json(trader.LIVE_FILE)
        return trader.format_status(data, self.cfg, now_ist())

    def cmd_picks(self, args):
        from .picks import format_saved
        f = STATE_DIR / "picks_latest.json"
        pj = read_json(f)
        if not pj:
            return "No picks generated yet."
        from .pickwatch import format_live, load_saved
        text = format_saved(pj, self.cfg)
        live = load_saved()
        if live and live.get("session") == str(now_ist().date()):
            block = format_live(live, float(self.cfg["tracking"]["cost_pct"]))
            if block:
                text += "\n\n" + block
        return text

    def cmd_swing(self, args):
        from . import swing
        cap = (self.cfg.get("swing") or {}).get("capital")
        if args:
            try:
                cap = float(args[0].replace(",", ""))
                if cap <= 0:
                    raise ValueError
            except ValueError:
                return "Usage: /swing [capital], e.g. /swing 500000"
        prices = {t: p["price"] for t, p in (getattr(self.engine, "live_px", None) or {}).items()}
        return swing.format_status(swing.load_portfolio(), swing.load_record(), prices, capital=cap)

    def cmd_movers(self, args):
        from .scanner import format_movers, load_saved
        sc = getattr(self.engine, "scanner", None)
        res = sc.result if sc is not None and sc.result else load_saved()
        if res and res.get("day") != str(now_ist().date()):
            return f"No market scan today yet. Last one was on {res['day']}.\n\n" + format_movers(res)
        return format_movers(res)

    cmd_scan = cmd_movers

    def cmd_board(self, args):
        from .live import in_session
        now = now_ist()
        eng = self.engine
        if not getattr(eng, "_latest", None):
            return "No live board yet: it starts with the first scan after 09:15 IST on trading days."
        if in_session(now) and eng.board.enabled():
            if eng.maybe_update_board(now, force_new=True):
                return "📌 Fresh live board posted above (and pinned). It keeps updating every minute."
            return "Couldn't post the board – see logs/app.log."
        return eng.board_text(now, closed=True)  # outside market hours: just show the last state

    def cmd_price(self, args):
        if not args:
            return "Usage: /price RELIANCE"
        t = _norm(args[0])
        latest = STATE_DIR / "latest.json"
        st = read_json(latest)
        if isinstance(st, dict) and st.get("updated"):
            row = st.get("stocks", {}).get(t)
            age = (now_ist() - datetime.fromisoformat(st["updated"])).total_seconds()
            if row and age < 600:
                chg = f"{row['day_chg_pct']:+.2f}%" if row.get("day_chg_pct") is not None else "n/a"
                p = f" · P(beats NIFTY 30m) {row['p_up_30m'] * 100:.0f}%" if row.get("p_up_30m") is not None else ""
                return (f"<b>{_short(t)}</b> ₹{row['price']:,.2f} ({chg})\n"
                        f"RSI(5m) {row['rsi']:.0f} · VWAP ₹{row['vwap']:,.2f}{p}")
        from .data import get_daily
        d = get_daily([t], years=1).get(t)
        if d is None or d.empty:
            return f"No data for {_short(t)}. Check the NSE symbol."
        c = d["Close"]
        return (f"<b>{_short(t)}</b> last close ₹{c.iloc[-1]:,.2f} ({(c.iloc[-1] / c.iloc[-2] - 1) * 100:+.2f}%) "
                f"on {d.index[-1]:%d %b}")

    def cmd_verdict(self, args):
        from .verdict import one_line
        latest = STATE_DIR / "latest.json"
        st = read_json(latest)
        if not isinstance(st, dict) or not st.get("updated"):
            return "No live scan yet. Verdicts are available during market hours."
        age = (now_ist() - datetime.fromisoformat(st["updated"])).total_seconds() / 60
        stocks = {t: r for t, r in st.get("stocks", {}).items() if r.get("verdict")}
        if args:
            t = _norm(args[0])
            if t not in stocks:
                return f"No verdict for {_short(t)}. It must be in the watchlist (/add {_short(t)})."
            stocks = {t: stocks[t]}
        if not stocks:
            return "No verdicts in the last scan."
        order = {"BUY": 0, "SELL": 1, "AVOID": 2}
        rows = sorted(stocks.items(), key=lambda kv: (order[kv[1]["verdict"]["action"]],
                                                      -abs(kv[1]["verdict"]["score"])))
        lines = [f"<b>Verdicts</b> · scan {datetime.fromisoformat(st['updated']):%H:%M} IST"
                 + (f" ({age:.0f} min old)" if age > 10 else "")
]
        for t, r in rows:
            if len(stocks) > 1 and r["verdict"]["action"] == "AVOID":
                continue
            lines.append(f"\n<b>{_short(t)}</b> ₹{r['price']:,.2f}\n{one_line(r['verdict'])}")
        avoid = [_short(t) for t, r in rows if r["verdict"]["action"] == "AVOID"]
        if len(stocks) > 1 and avoid:
            lines.append(f"\n⚪ AVOID: {', '.join(avoid)}")
        lines.append("\n<i>SELL = intraday short or exit a holding. Rule-based, not investment advice.</i>")
        return "\n".join(lines)

    def _edit_config(self, fn) -> str:
        cfg = load_config()
        msg = fn(cfg)
        save_config(cfg)
        return msg

    def cmd_add(self, args):
        if not args:
            return "Usage: /add TATASTEEL"
        from .data import get_daily
        t = _norm(args[0])
        d = get_daily([t], years=1).get(t)
        if d is None or d.empty:
            return f"Upstox has no data for {t}. Check the symbol (NSE: SYMBOL, BSE: SYMBOL.BO)."

        def fn(cfg):
            if t in cfg["watchlist"]:
                return f"{_short(t)} is already on the watchlist."
            cfg["watchlist"].append(t)
            return f"Added {_short(t)}. Watching {len(cfg['watchlist'])} stocks (from the next scan)."
        return self._edit_config(fn)

    def cmd_remove(self, args):
        if not args:
            return "Usage: /remove TATASTEEL"
        t = _norm(args[0])

        def fn(cfg):
            if t not in cfg["watchlist"]:
                return f"{_short(t)} is not on the watchlist."
            cfg["watchlist"].remove(t)
            return f"Removed {_short(t)}. Watching {len(cfg['watchlist'])} stocks."
        return self._edit_config(fn)

    def cmd_level(self, args):
        if len(args) < 3 or args[1].lower() not in ("above", "below"):
            return "Usage: /level SBIN above 850 [note]"
        t, side = _norm(args[0]), args[1].lower()
        try:
            price = float(args[2].replace(",", "").lstrip("₹"))
        except ValueError:
            return f"'{html.escape(args[2])}' is not a price."
        note = " ".join(args[3:])

        def fn(cfg):
            lv = cfg["signals"]["price_levels"].setdefault("levels", []) or []
            cfg["signals"]["price_levels"]["levels"] = lv
            item = {"ticker": t, side: price}
            if note:
                item["note"] = note
            lv.append(item)
            cfg["signals"]["price_levels"]["enabled"] = True
            warn = "" if t in cfg["watchlist"] else f"\n⚠️ {_short(t)} is not on the watchlist – /add it to get this alert."
            return f"OK: alert when {_short(t)} goes {side} ₹{price:,.2f}.{warn}"
        return self._edit_config(fn)

    def cmd_levels(self, args):
        lv = self.cfg["signals"]["price_levels"].get("levels") or []
        if not lv:
            return "No price levels set. Add one with /level SBIN above 850"
        out = ["<b>Your price levels</b>"]
        for x in lv:
            parts = [f"{s} ₹{x[s]:,}" for s in ("above", "below") if s in x]
            out.append(f"{_short(x['ticker'])}: {' / '.join(parts)}" + (f" ({x['note']})" if x.get("note") else ""))
        return "\n".join(out)

    def cmd_unlevel(self, args):
        if not args:
            return "Usage: /unlevel SBIN"
        t = _norm(args[0])

        def fn(cfg):
            lv = cfg["signals"]["price_levels"].get("levels") or []
            keep = [x for x in lv if x.get("ticker") != t]
            cfg["signals"]["price_levels"]["levels"] = keep
            n = len(lv) - len(keep)
            return f"Removed {n} level(s) for {_short(t)}." if n else f"No levels for {_short(t)}."
        return self._edit_config(fn)

    def cmd_mute(self, args):
        until = parse_duration(args[0] if args else "1h", now_ist())
        if until is None:
            return "Usage: /mute 30m | 2h | today"
        self.engine.set_state("mute_until", until.isoformat())
        return f"🔕 Alerts muted until {until:%a %H:%M} IST. Picks and reports still arrive. /unmute to resume."

    def cmd_unmute(self, args):
        self.engine.set_state("mute_until", None)
        return "🔔 Alerts on."

    def cmd_track(self, args):
        from . import tracking
        st = tracking.stats()
        if not st.get("trades"):
            return "No tracked picks yet. Picks are evaluated after each session's close."
        s20 = tracking.stats(last_sessions=20)
        return (f"<b>Picks paper-trading record</b> ({st['first']} to {st['last']})\n"
                f"{st['trades']} trades over {st['sessions']} sessions\n"
                f"Win rate {st['win_rate'] * 100:.0f}% · target hit {st['target_rate'] * 100:.0f}% · "
                f"stopped {st['stop_rate'] * 100:.0f}%\n"
                f"Avg {st['avg_net_pct']:+.2f}% net per trade · total {st['cum_net_pct']:+.1f}%\n"
                f"Last 20 sessions: win {s20['win_rate'] * 100:.0f}%, avg {s20['avg_net_pct']:+.2f}%")

    def cmd_version(self, args):
        code = getattr(self.engine, "code", None)
        if code is None:
            return "Version unknown: the engine has no code watch."
        return "<b>Code version</b>\n" + code.status_text()

    def cmd_brief(self, args):
        return self.engine.build_brief()

    def cmd_upstox(self, args):
        from . import upstox
        if not upstox.configured(self.cfg):
            return ("Upstox API key/secret are not set. Create an app at the Upstox developer console, "
                    "then enter them in the dashboard's Settings → Live data.")
        if args:
            code = upstox.extract_code(" ".join(args))
            if not code:
                return "That doesn't contain a login code. Send the full address of the page after login."
            t = upstox.exchange_code(code, self.cfg)
            return f"✅ Upstox connected. Live prices until {t['expires_at'][11:16]} on {t['expires_at'][:10]}."
        st = upstox.status(self.cfg)
        if st["connected"]:
            return f"✅ Upstox connected ({st.get('user') or 'ok'}), valid until {st['expires_at'][11:16]} on {st['expires_at'][:10]}."
        return self.engine.upstox_login_text()
