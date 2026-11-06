"""Live tracking of today's picks: entry, live price, unrealised P&L, and a Telegram message
the moment a pick hits its target or stop.

Uses the same rules as the end-of-day paper-trade record (src/tracking.py) so the live view
and the official record agree:
  * picks made during the session are entered at the pick price;
  * picks made the evening before ("next_session") are entered at the session's open, with
    stop and target shifted by the same distance;
  * stop and target fill at their level; if one bar touches both, the stop counts first.
Live prices catch most hits within seconds; completed 5-minute bars (High/Low) catch spikes
that happen between two price checks.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

import pandas as pd

from .config import STATE_DIR
from .market import IST
from .tracking import picks_file

log = logging.getLogger(__name__)
LIVE_FILE = STATE_DIR / "picks_live.json"
OPEN_STATES = ("open",)
DONE_STATES = ("target", "stop", "closed")


def _short(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "")


def _ts(v) -> pd.Timestamp:
    t = pd.Timestamp(v)
    return t.tz_localize(IST) if t.tzinfo is None else t.tz_convert(IST)


class PickWatch:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        try:
            self.data = json.loads(LIVE_FILE.read_text())
        except Exception:
            self.data = None

    @property
    def cost(self) -> float:
        return float((self.cfg.get("tracking") or {}).get("cost_pct", 0.1))

    def _save(self):
        try:
            LIVE_FILE.write_text(json.dumps(self.data, indent=1, default=str))
        except OSError as e:
            log.error("Could not save picks_live.json: %s", e)

    def picks(self) -> list[dict]:
        return (self.data or {}).get("picks", [])

    def open_tickers(self) -> list[str]:
        return [p["ticker"] for p in self.picks() if p["status"] in ("open", "waiting")]

    # ------------------------------------------------------------ load today's picks
    def sync(self, now: datetime) -> bool:
        """Loads today's saved picks; rebuilds when the picks file was regenerated (e.g. the
        09:35 live picks replace last evening's next-session picks). Returns True if rebuilt."""
        today = now.date().isoformat()
        f = picks_file(now.date())
        if not f.exists():
            if self.data and self.data.get("session") != today:
                self.data = None
            return False
        try:
            pj = json.loads(f.read_text())
        except Exception:
            return False
        d = self.data
        if d and d.get("session") == today and d.get("generated_at") == pj.get("generated_at"):
            return False
        same_day = bool(d and d.get("session") == today)
        announced = d.get("announced", []) if same_day else []
        # Picks already entered (announced as live) are real positions: a regenerated picks file
        # (e.g. 09:35 live picks, possibly empty) must not drop them or reset their entry.
        entered = {p["ticker"]: p for p in (d.get("picks", []) if same_day else [])
                   if p.get("status") != "waiting"}
        mode = pj.get("mode", "live")
        rows = []
        for p in pj.get("picks", []):
            if p["ticker"] in entered:
                rows.append(entered.pop(p["ticker"]))
                continue
            live = mode == "live"
            rows.append({"ticker": p["ticker"], "ref_entry": float(p["entry"]),
                         "ref_stop": float(p["stop"]), "ref_target": float(p["target"]),
                         "entry": float(p["entry"]) if live else None,
                         "stop": float(p["stop"]) if live else None,
                         "target": float(p["target"]) if live else None,
                         "entry_time": pj["generated_at"] if live else None,
                         "status": "open" if live else "waiting",
                         "price": None, "pnl_pct": None, "exit": None, "exit_time": None})
        rows += entered.values()
        self.data = {"session": today, "generated_at": pj.get("generated_at"), "mode": mode,
                     "picks": rows, "announced": announced, "updated": now.isoformat(timespec="seconds")}
        self._save()
        log.info("Live pick tracking: %d pick(s) for %s (%s)", len(rows), today, mode)
        return True

    # ------------------------------------------------------------ updates
    def _close(self, p: dict, status: str, level: float, when, seen_price: float | None) -> dict:
        p.update(status=status, exit=round(level, 2), exit_time=_ts(when).isoformat(timespec="seconds"),
                 price=round(seen_price if seen_price is not None else level, 2))
        gross = (level / p["entry"] - 1) * 100
        p["pnl_pct"] = round(gross, 3)
        return {"type": status, "ticker": p["ticker"], "level": level, "seen": seen_price,
                "gross": gross, "net": gross - self.cost, "time": p["exit_time"], "pick": dict(p)}

    def on_bars(self, intra: dict, now: datetime) -> list[dict]:
        """Sets open-price entries for next-session picks and checks completed bars' High/Low."""
        if not self.data:
            return []
        events = []
        day = now.date()
        for p in self.picks():
            df = intra.get(p["ticker"])
            if df is None or df.empty:
                continue
            bars = df[pd.Index(df.index.date) == day]
            if bars.empty:
                continue
            if p["status"] == "waiting":
                entry = float(bars["Open"].iloc[0])
                shift = entry - p["ref_entry"]
                p.update(entry=round(entry, 2), stop=round(p["ref_stop"] + shift, 2),
                         target=round(p["ref_target"] + shift, 2),
                         entry_time=bars.index[0].isoformat(), status="open")
                events.append({"type": "entered", "ticker": p["ticker"], "pick": dict(p)})
            if p["status"] != "open":
                continue
            start = _ts(p["entry_time"]).floor("5min")
            done = bars[(bars.index > start) & (bars.index + pd.Timedelta(minutes=5) <= pd.Timestamp(now))]
            if p.get("bars_checked_to"):
                done = done[done.index > _ts(p["bars_checked_to"])]
            for ts, b in done.iterrows():
                if b["Low"] <= p["stop"]:
                    events.append(self._close(p, "stop", p["stop"], ts, float(b["Low"])))
                    break
                if b["High"] >= p["target"]:
                    events.append(self._close(p, "target", p["target"], ts, float(b["High"])))
                    break
            if p["status"] == "open" and not done.empty:
                p["bars_checked_to"] = done.index[-1].isoformat()
        return self._finish(events, now)

    def on_prices(self, prices: dict[str, float], now: datetime) -> list[dict]:
        """Live prices (every few seconds with Upstox)."""
        if not self.data:
            return []
        events = []
        for p in self.picks():
            px = prices.get(p["ticker"])
            if px is None or p["status"] != "open":
                continue
            if px <= p["stop"]:
                events.append(self._close(p, "stop", p["stop"], now, px))
            elif px >= p["target"]:
                events.append(self._close(p, "target", p["target"], now, px))
            else:
                p["price"] = round(px, 2)
                p["pnl_pct"] = round((px / p["entry"] - 1) * 100, 3)
        return self._finish(events, now)

    def end_session(self, now: datetime) -> None:
        """After the close: open picks are closed at their last price (as the record does)."""
        if not self.data:
            return
        for p in self.picks():
            if p["status"] == "open" and p.get("price"):
                p.update(status="closed", exit=p["price"], exit_time=now.isoformat(timespec="seconds"))
        self._finish([], now)

    def _finish(self, events: list[dict], now: datetime) -> list[dict]:
        if not self.data:
            return []
        self.data["updated"] = now.isoformat(timespec="seconds")
        ann = self.data.setdefault("announced", [])
        out = []
        for e in events:
            key = f"{e['ticker']}|{e['type']}"
            if key in ann:
                continue
            ann.append(key)
            out.append(e)
        self._save()
        return out


# ---------------------------------------------------------------- text
def format_event(e: dict, cost: float = 0.1) -> str:
    t = _short(e["ticker"])
    if e["type"] == "entered":
        p = e["pick"]
        return (f"▶️ <b>Pick live: {t}</b> entered at the open ₹{p['entry']:,.2f} · "
                f"SL ₹{p['stop']:,.2f} · Target ₹{p['target']:,.2f}")
    when = pd.Timestamp(e["time"])
    seen = f" (traded ₹{e['seen']:,.2f})" if e.get("seen") is not None and abs(e["seen"] - e["level"]) > 0.005 else ""
    if e["type"] == "target":
        head = f"🎯 <b>Pick hit target: {t}</b>"
    else:
        head = f"🛑 <b>Pick stopped out: {t}</b>"
    return (f"{head} at ₹{e['level']:,.2f}{seen}, {when:%H:%M} IST\n"
            f"Entry ₹{e['pick']['entry']:,.2f} → {e['gross']:+.2f}% gross, {e['net']:+.2f}% after costs "
            f"({cost:.2f}%). Paper trade.")


def format_live(data: dict | None, cost: float = 0.1) -> str:
    """Live status block for /picks and the dashboard."""
    if not data or not data.get("picks"):
        return ""
    icon = {"open": "⏳", "waiting": "🕘", "target": "🎯", "stop": "🛑", "closed": "⏹"}
    lines = [f"<b>Live tracking</b> · {pd.Timestamp(data['updated']):%H:%M:%S} IST"]
    pnl = []
    for p in data["picks"]:
        t = _short(p["ticker"])
        if p["status"] == "waiting":
            lines.append(f"{icon['waiting']} {t}: waits for the open (ref ₹{p['ref_entry']:,.2f})")
            continue
        r = p.get("pnl_pct")
        if r is not None:
            pnl.append(r - cost)
        rs = f"{r:+.2f}%" if r is not None else "no price yet"
        now_px = f" now ₹{p['price']:,.2f}" if p.get("price") else ""
        lines.append(f"{icon.get(p['status'], '•')} {t}: {rs}{now_px} · entry ₹{p['entry']:,.2f} · "
                     f"SL ₹{p['stop']:,.2f} · T ₹{p['target']:,.2f}"
                     + (f" ({p['status']} at {pd.Timestamp(p['exit_time']):%H:%M})" if p["status"] in DONE_STATES else ""))
    if pnl:
        lines.append(f"Average {sum(pnl) / len(pnl):+.2f}% per pick after costs (paper trade)")
    return "\n".join(lines)


def load_saved() -> dict | None:
    try:
        return json.loads(LIVE_FILE.read_text())
    except Exception:
        return None
