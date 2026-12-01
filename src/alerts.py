"""Telegram delivery, cooldown de-duplication and an alert log (CSV)."""
from __future__ import annotations

import csv
import html
import json
import re
import logging
import time
from datetime import datetime, timedelta

import requests

from .config import DATA_DIR, STATE_DIR
from .fsutil import atomic_write_json, read_json
from .market import now_ist
from .verdict import one_line

log = logging.getLogger(__name__)
ALERT_LOG = DATA_DIR / "alerts.csv"
COOLDOWN_FILE = STATE_DIR / "cooldown.json"
OUTBOX_FILE = STATE_DIR / "telegram_outbox.json"   # messages that couldn't be sent (network down)
OUTBOX_MAX_AGE = timedelta(hours=3)                # older queued messages are dropped, not sent late
FIELDS = ["time", "ticker", "kind", "direction", "price", "message"]


TG_MAX_CHARS = 4000  # Telegram's hard limit is 4096


def _split_message(text: str, limit: int = TG_MAX_CHARS) -> list[str]:
    """Splits on line boundaries so HTML tags are never cut in half."""
    parts, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:  # a single giant line: hard cut
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(line[:limit])
            line = line[limit:]
        if cur and len(cur) + 1 + len(line) > limit:
            parts.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        parts.append(cur)
    return parts


def plain_text(text: str) -> str:
    """HTML message -> plain text (tags removed, entities decoded), for when Telegram rejects the HTML."""
    return html.unescape(re.sub(r"</?(b|i|u|s|code|pre|a)(\s[^>]*)?>", "", text))


def _post(token: str, chat: str, text: str, attempts: int = 3) -> bool | None:
    """True = sent, False = Telegram refused it (retrying won't help), None = couldn't reach Telegram."""
    data = {"chat_id": chat, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True}
    for attempt in range(attempts):
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=15)
        except requests.RequestException as e:
            log.warning("Telegram send failed (attempt %d/%d): %s", attempt + 1, attempts, e)
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 200:
            return True
        if r.status_code == 429:  # rate limited: Telegram says how long to wait
            try:
                wait = int(r.json().get("parameters", {}).get("retry_after", 5))
            except ValueError:
                wait = 5
            log.warning("Telegram rate limit, waiting %ss", wait)
            time.sleep(min(wait, 60) + 1)
            continue
        if r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 400 and "parse entities" in r.text and "parse_mode" in data:
            log.warning("Telegram rejected the message's HTML (%s); re-sending as plain text", r.text[:120])
            data = {"chat_id": chat, "text": plain_text(text), "disable_web_page_preview": True}
            continue
        log.error("Telegram error %s: %s", r.status_code, r.text[:200])
        return False  # 4xx other than 429: retrying won't help
    log.error("Telegram send gave up after %d attempts; message kept in the outbox", attempts)
    return None


def tg_call(cfg: dict, method: str, **params) -> dict | None:
    """Any Bot API method (editMessageText, pinChatMessage, …) to the configured chat.
    Returns Telegram's JSON reply ({"ok": …}) or None if Telegram is off or unreachable."""
    tg = cfg.get("telegram", {})
    token, chat = tg.get("bot_token"), tg.get("chat_id")
    if not tg.get("enabled", True) or not token or not chat:
        return None
    for attempt in range(3):
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/{method}",
                              data={"chat_id": chat, **params}, timeout=15)
        except requests.RequestException as e:
            log.warning("Telegram %s failed: %s", method, e)
            time.sleep(2 * (attempt + 1))
            continue
        try:
            body = r.json()
        except ValueError:
            body = {"ok": False, "description": r.text[:200]}
        if r.status_code == 429:
            wait = int((body.get("parameters") or {}).get("retry_after", 5))
            time.sleep(min(wait, 30) + 1)
            continue
        if r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        return body
    return None


def send_telegram(cfg: dict, text: str) -> bool:
    tg = cfg.get("telegram", {})
    if not tg.get("enabled", True):
        return False
    token, chat = tg.get("bot_token"), tg.get("chat_id")
    if not token or not chat:
        log.warning("Telegram not configured; alert only logged: %s", text.replace("\n", " | "))
        return False
    parts = _split_message(text)
    if _load_outbox():  # earlier messages are still waiting: keep the order, queue behind them
        _queue(parts)
        flush_outbox(cfg)
        return False
    ok = True
    for i, part in enumerate(parts):
        if i:
            time.sleep(1.1)  # stay under ~1 message/second per chat
        res = _post(token, chat, part)
        if res is None:  # network down: keep this and the remaining parts for later
            _queue(parts[i:])
            return False
        ok = res and ok
    return ok


def _load_outbox() -> list[dict]:
    data = read_json(OUTBOX_FILE, [])
    return data if isinstance(data, list) else []


def _save_outbox(items: list[dict]):
    try:
        if items:
            atomic_write_json(OUTBOX_FILE, items, indent=None, default=None, ensure_ascii=False)
        else:
            OUTBOX_FILE.unlink(missing_ok=True)
    except OSError as e:
        log.error("Could not save the Telegram outbox: %s", e)


def _queue(parts: list[str]):
    items = _load_outbox()
    at = now_ist().isoformat(timespec="seconds")
    items += [{"at": at, "text": p} for p in parts]
    _save_outbox(items[-200:])  # never grows without bound
    log.warning("Telegram unreachable: %d message(s) waiting in the outbox", len(items))


def flush_outbox(cfg: dict) -> int:
    """Sends queued messages (oldest first) once Telegram is reachable again. Messages older than
    OUTBOX_MAX_AGE are dropped: a 3-hour-old price alert would only mislead. Returns how many were sent."""
    items = _load_outbox()
    if not items:
        return 0
    tg = cfg.get("telegram", {})
    token, chat = tg.get("bot_token"), tg.get("chat_id")
    if not tg.get("enabled", True) or not token or not chat:
        return 0
    now = now_ist()
    fresh = [m for m in items if now - datetime.fromisoformat(m["at"]) <= OUTBOX_MAX_AGE]
    if len(fresh) < len(items):
        log.warning("Dropped %d queued Telegram message(s) older than %s", len(items) - len(fresh), OUTBOX_MAX_AGE)
    sent = 0
    while fresh:
        m = fresh[0]
        res = _post(token, chat, f"⏱️ <i>Delayed – from {m['at'][11:16]} IST</i>\n{m['text']}", attempts=1)
        if res is None:
            break  # still offline: try again on the next loop
        fresh.pop(0)
        sent += bool(res)
        if fresh:
            time.sleep(1.1)
    _save_outbox(fresh)
    if sent:
        log.info("Sent %d delayed Telegram message(s) from the outbox", sent)
    return sent


class AlertManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        raw = read_json(COOLDOWN_FILE, {})
        try:
            self.sent = {k: datetime.fromisoformat(v) for k, v in (raw or {}).items()}
        except Exception:
            self.sent = {}

    @property
    def cooldown(self) -> timedelta:  # read live so a Settings change applies without restart
        return timedelta(minutes=self.cfg["live"].get("alert_cooldown_minutes", 30))

    def _save(self):
        # Entries older than both the cooldown and a day can never block anything again.
        horizon = now_ist() - max(self.cooldown, timedelta(days=1))
        self.sent = {k: v for k, v in self.sent.items() if v >= horizon}
        atomic_write_json(COOLDOWN_FILE, {k: v.isoformat() for k, v in self.sent.items()}, indent=None, default=None)

    def should_send(self, sig: dict, now: datetime) -> bool:
        last = self.sent.get(sig["key"])
        if last is None:
            return True
        if sig.get("once_per_day"):
            return last.date() != now.date()
        return now - last >= self.cooldown

    def emit(self, signals: list[dict], muted: bool = False, note: str = "") -> list[dict]:
        """Sends new signals as one Telegram message and logs them. When muted, they are
        only logged (marked [muted]) and still start their cooldown."""
        now = now_ist()
        fresh = [s for s in signals if self.should_send(s, now)]
        if not fresh:
            return []
        by_ticker: dict[str, list[dict]] = {}
        for s in fresh:
            by_ticker.setdefault(s["ticker"], []).append(s)
        # One Telegram message per scan (split only if it exceeds Telegram's size limit).
        blocks = [f"🔔 <b>{len(fresh)} alert{'s' if len(fresh) != 1 else ''}</b> · {now:%H:%M:%S} IST"
                  + (f" · {note}" if note else "")]
        for t, items in by_ticker.items():
            lines = [f"\n<b>{t.replace('.NS', '').replace('.BO', '')}</b> @ ₹{items[0]['price']:,.2f}"]
            lines += [f"{'🟢' if s['direction'] == 'up' else '🔴' if s['direction'] == 'down' else '⚪'} "
                      f"{s['message']}" for s in items]
            v = next((s["verdict"] for s in items if s.get("verdict")), None)
            if v and not any(s["kind"] == "verdict" for s in items):
                lines.append("➡️ " + one_line(v))
            blocks.append("\n".join(lines))
        if not muted:
            send_telegram(self.cfg, "\n".join(blocks))
        new_file = not ALERT_LOG.exists()
        with open(ALERT_LOG, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            for s in fresh:
                self.sent[s["key"]] = now
                w.writerow({"time": now.isoformat(timespec="seconds"), "ticker": s["ticker"],
                            "kind": s["kind"], "direction": s["direction"],
                            "price": round(s["price"], 2),
                            "message": ("[muted] " if muted else "") + s["message"]})
        self._save()
        return fresh


def alerts_today(day=None) -> int:
    day = day or now_ist().date()
    if not ALERT_LOG.exists():
        return 0
    try:
        import pandas as pd
        a = pd.read_csv(ALERT_LOG, usecols=["time"])
        return int((pd.to_datetime(a["time"]).dt.date == day).sum())
    except Exception:
        return 0
