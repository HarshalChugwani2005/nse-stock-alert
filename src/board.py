"""Live board: one pinned Telegram message, edited in place during market hours.

Instead of scrolling through alerts to see where things stand, the pinned board shows the market,
today's picks with live P&L, the whole watchlist and what the market scanner found, refreshed
every `board.every_seconds` (60). Edits are silent; only the first post of the day is a new message
(sent without a notification sound). Alerts still arrive as separate messages.

/board in Telegram re-posts it at the bottom of the chat.
"""
from __future__ import annotations

import html
import logging
import threading
from datetime import datetime

import pandas as pd

log = logging.getLogger(__name__)
WL_ROWS_MAX = 30   # keep the message comfortably under Telegram's 4096 characters


def _short(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "")


def _pct(v) -> str:
    return f"{v:+.2f}%" if v is not None else "  n/a"


def format_board(snap: dict | None, scan: dict | None, picks: dict | None, problems: list[str],
                 now: datetime, cost: float = 0.1, closed: bool = False, trades: dict | None = None) -> str:
    snap = snap or {}
    stocks = snap.get("stocks") or {}
    src = snap.get("source")
    feed = "live · Upstox" if src == "upstox" else "no data yet"
    head = "📊 <b>Market closed</b> · final board" if closed else "📊 <b>Live board</b>"
    lines = [f"{head} · {now:%a %d %b %H:%M} IST · {feed}"]

    mkt = []
    ix = snap.get("index")
    if ix and ix.get("price"):
        mkt.append(f"NIFTY 50 <b>{ix['price']:,.2f}</b> {_pct(ix.get('day_chg_pct'))}")
    today = str(now.date())
    if scan and scan.get("day") == today and scan.get("breadth"):
        b = scan["breadth"]
        mkt.append(f"{scan.get('label', 'Index')}: {b['advances']}↑ {b['declines']}↓")
    if mkt:
        lines.append(" · ".join(mkt))
    if problems:
        lines.append("⚠️ <b>Feed:</b> " + html.escape("; ".join(problems)))

    if trades and trades.get("session") == today and (trades.get("open") or trades.get("closed")):
        lines.append("\n<b>Intraday trades</b> (after costs)")
        for p in trades.get("open", []):
            r = p.get("pnl_pct")
            lines.append(f"{'🟢' if p['side'] == 'long' else '🔴'} {html.escape(_short(p['ticker']))} "
                         f"{p['side']} {_pct(r - cost if r is not None else None)} · SL ₹{p['stop']:,.2f} · "
                         f"T ₹{p['target']:,.2f}")
        done = trades.get("closed", [])
        if done:
            wins = sum(1 for p in done if p["net_pct"] > 0)
            lines.append(f"Closed: {len(done)} ({wins} won) · summed {sum(p['net_pct'] for p in done):+.2f}%")

    if picks and picks.get("session") == today and picks.get("picks"):
        icon = {"open": "⏳", "waiting": "🕘", "target": "🎯", "stop": "🛑", "closed": "⏹"}
        lines.append("\n<b>Today's picks</b> (paper trade, after costs)")
        nets = []
        for p in picks["picks"]:
            t = html.escape(_short(p["ticker"]))
            if p["status"] == "waiting":
                lines.append(f"🕘 {t} waits for the open")
                continue
            r = p.get("pnl_pct")
            net = r - cost if r is not None else None
            if net is not None:
                nets.append(net)
            tail = (f" ({p['status']} {pd.Timestamp(p['exit_time']):%H:%M})" if p.get("exit_time")
                    else (f" · ₹{p['price']:,.2f}" if p.get("price") else ""))
            lines.append(f"{icon.get(p['status'], '•')} {t} {_pct(net)}{tail}")
        if nets:
            lines.append(f"Average {sum(nets) / len(nets):+.2f}%")

    rows = sorted(((t, r) for t, r in stocks.items() if r.get("price")),
                  key=lambda x: -(x[1].get("day_chg_pct") if x[1].get("day_chg_pct") is not None else -1e9))
    if rows:
        lines.append("\n<b>Watchlist</b>" + (" (🔥 = added by the scanner)" if any(r.get("promoted") for _, r in rows) else ""))
        tbl = []
        for t, r in rows[:WL_ROWS_MAX]:
            name = (_short(t) + ("🔥" if r.get("promoted") else ""))[:12]
            tbl.append(f"{name:<12} {r['price']:>10,.2f} {_pct(r.get('day_chg_pct')):>7}")
        if len(rows) > WL_ROWS_MAX:
            tbl.append(f"… and {len(rows) - WL_ROWS_MAX} more")
        lines.append("<pre>" + html.escape("\n".join(tbl)) + "</pre>")

    if scan and scan.get("day") == today:
        hot = [r for r in scan.get("rows", []) if r.get("hot") and r["ticker"] not in stocks][:5]
        if hot:
            lines.append("<b>🔥 Unusual elsewhere</b>")
            for r in hot:
                lines.append(f"{'🟢' if r['direction'] == 'up' else '🔴'} {html.escape(_short(r['ticker']))} "
                             f"{r['chg_pct']:+.2f}% · vol {r.get('rvol') or 0:.1f}×")

    stamp = snap.get("ltp_updated") or snap.get("updated")
    foot = f"prices at {pd.Timestamp(stamp):%H:%M:%S}" if stamp else "waiting for the first scan"
    lines.append(f"\n<i>{'Final prices of the day' if closed else 'Updates every minute'} · {foot} · "
                 "/board re-posts this</i>")
    return "\n".join(lines)


class LiveBoard:
    def __init__(self, cfg: dict, get_state, set_state, call=None):
        self.cfg = cfg
        self._get, self._set = get_state, set_state
        self._call = call
        self._lock = threading.Lock()
        self._last_text: str | None = None
        self._last_at: datetime | None = None

    @property
    def bc(self) -> dict:
        return self.cfg.get("board") or {}

    def enabled(self) -> bool:
        tg = self.cfg.get("telegram") or {}
        return bool(self.bc.get("enabled", True) and tg.get("enabled", True)
                    and tg.get("bot_token") and tg.get("chat_id"))

    def call(self, method: str, **params) -> dict | None:
        if self._call is not None:
            return self._call(method, **params)
        from .alerts import tg_call
        return tg_call(self.cfg, method, **params)

    def due(self, now: datetime) -> bool:
        every = float(self.bc.get("every_seconds", 60))
        return self._last_at is None or (now - self._last_at).total_seconds() >= every

    def _post_new(self, text: str, today: str) -> bool:
        old = (self._get("board") or {}).get("id")
        pin = bool(self.bc.get("pin", True))
        if old and pin:
            self.call("unpinChatMessage", message_id=old)
        r = self.call("sendMessage", text=text, parse_mode="HTML", disable_notification=True,
                      disable_web_page_preview=True)
        if not r or not r.get("ok"):
            log.warning("Live board could not be posted: %s", (r or {}).get("description"))
            return False
        mid = r["result"]["message_id"]
        self._set("board", {"day": today, "id": mid, "closed": False})
        if pin:
            p = self.call("pinChatMessage", message_id=mid, disable_notification=True)
            if p is not None and not p.get("ok"):
                log.info("Live board not pinned (%s) – it still updates in place.", p.get("description"))
        log.info("Live board posted (message %s)", mid)
        return True

    def update(self, text: str, now: datetime, force_new: bool = False, closed: bool = False) -> bool:
        with self._lock:
            today = str(now.date())
            st = self._get("board") or {}
            if force_new or st.get("day") != today or not st.get("id"):
                ok = self._post_new(text, today)
            elif text == self._last_text:
                ok = True
            else:
                r = self.call("editMessageText", message_id=st["id"], text=text, parse_mode="HTML",
                              disable_web_page_preview=True)
                desc = (r or {}).get("description", "") or ""
                ok = bool(r and (r.get("ok") or "not modified" in desc))
                if not ok and r is not None and ("not found" in desc or "can't be edited" in desc):
                    ok = self._post_new(text, today)  # the user deleted it: start a new one
                elif not ok:
                    log.warning("Live board edit failed: %s", desc or "no reply")
            if ok:
                self._last_text = text
            self._last_at = now
            if closed and ok:
                self._set("board", {**(self._get("board") or {}), "closed": True})
            return ok

    def needs_close(self, now: datetime) -> bool:
        st = self._get("board") or {}
        return st.get("day") == str(now.date()) and st.get("id") and not st.get("closed")
