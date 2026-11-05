"""Telegram delivery, cooldown de-duplication and an alert log (CSV)."""
from __future__ import annotations

import csv
import json
import logging
import time
from datetime import datetime, timedelta

import requests

from .config import DATA_DIR, STATE_DIR
from .market import IST, now_ist
from .verdict import one_line

log = logging.getLogger(__name__)
ALERT_LOG = DATA_DIR / "alerts.csv"
COOLDOWN_FILE = STATE_DIR / "cooldown.json"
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


def _post(token: str, chat: str, text: str, attempts: int = 3) -> bool:
    for attempt in range(attempts):
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                              data={"chat_id": chat, "text": text, "parse_mode": "HTML",
                                    "disable_web_page_preview": True}, timeout=15)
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
        log.error("Telegram error %s: %s", r.status_code, r.text[:200])
        return False  # 4xx other than 429: retrying won't help
    log.error("Telegram send gave up after %d attempts", attempts)
    return False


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
    ok = True
    for i, part in enumerate(_split_message(text)):
        if i:
            time.sleep(1.1)  # stay under ~1 message/second per chat
        ok = _post(token, chat, part) and ok
    return ok


class AlertManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        try:
            raw = json.loads(COOLDOWN_FILE.read_text())
            self.sent = {k: datetime.fromisoformat(v) for k, v in raw.items()}
        except Exception:
            self.sent = {}

    @property
    def cooldown(self) -> timedelta:  # read live so a Settings change applies without restart
        return timedelta(minutes=self.cfg["live"].get("alert_cooldown_minutes", 30))

    def _save(self):
        # Entries older than both the cooldown and a day can never block anything again.
        horizon = now_ist() - max(self.cooldown, timedelta(days=1))
        self.sent = {k: v for k, v in self.sent.items() if v >= horizon}
        COOLDOWN_FILE.write_text(json.dumps({k: v.isoformat() for k, v in self.sent.items()}))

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
