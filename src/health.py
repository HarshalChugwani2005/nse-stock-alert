"""Stale-feed alarm: during market hours, tell the user (once) when live data stops arriving,
and again when it is back. Silence is otherwise indistinguishable from a quiet market.

Problems tracked
  auth    Upstox login missing/expired while API keys are set (no live prices; scans continue
          on 5-minute bars)
  ltp     live-price requests failing for stale_seconds
  frozen  live prices answered but not one of them changed for frozen_minutes
  bars    the newest 5-minute bar is older than it should be
  scan    the scan itself keeps failing for scan_fail_minutes
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

from .config import STATE_DIR
from .fsutil import atomic_write_json, read_json

log = logging.getLogger(__name__)
HEALTH_FILE = STATE_DIR / "health.json"

TITLES = {"auth": "Upstox not logged in: live prices are off",
          "ltp": "Live prices stopped updating",
          "frozen": "Live prices are frozen",
          "bars": "Price bars are not updating",
          "scan": "Scans are failing"}
RECOVERED = {"auth": "Upstox connected again: live prices are back",
             "ltp": "Live prices are updating again",
             "frozen": "Live prices are moving again",
             "bars": "Price bars are updating again",
             "scan": "Scans are working again"}
CONSEQUENCE = {"auth": "Scans continue on 5-minute bars; live prices and instant level alerts are off.",
               "ltp": "Price-level alerts and live prices are paused until it recovers.",
               "frozen": "Either trading is halted or the data feed is stuck. Alerts may be missing.",
               "bars": "Signal alerts are working from old data.",
               "scan": "No signal alerts are being produced."}


class FeedMonitor:
    def __init__(self, cfg: dict, send=None):
        self.cfg = cfg
        self._send = send
        self.problems: dict[str, dict] = {}
        self._last_px: dict[str, float] = {}
        self._last_change: datetime | None = None

    @property
    def hc(self) -> dict:
        return self.cfg.get("health") or {}

    def enabled(self) -> bool:
        return bool(self.hc.get("enabled", True))

    def send(self, text: str):
        if self._send is not None:
            self._send(text)
        else:
            from .alerts import send_telegram
            send_telegram(self.cfg, text)

    def _threshold(self, name: str) -> float:
        h = self.hc
        return {"ltp": float(h.get("stale_seconds", 60)),
                "scan": float(h.get("scan_fail_minutes", 5)) * 60}.get(name, 0.0)

    # ------------------------------------------------------------ inputs
    def fail(self, name: str, detail: str, now: datetime, since: datetime | None = None):
        p = self.problems.get(name)
        if p is None:
            p = self.problems[name] = {"since": since or now, "alerted": False, "detail": detail}
            log.warning("Feed problem '%s': %s", name, detail)
            self._write(now)
        p["detail"] = detail

    def ok(self, name: str, now: datetime):
        p = self.problems.pop(name, None)
        if p is None:
            return
        mins = (now - p["since"]).total_seconds() / 60
        log.info("Feed problem '%s' cleared after %.1f min", name, mins)
        if p["alerted"] and self.enabled():
            self.send(f"✅ <b>{RECOVERED[name]}</b> ({now:%H:%M} IST, after {mins:.0f} min).")
        self._write(now)

    def prices(self, px: dict[str, float], now: datetime):
        """Feed the latest live prices; detects a feed that answers but never changes."""
        if not px:
            return
        changed = any(self._last_px.get(t) != p for t, p in px.items())
        self._last_px.update(px)
        if changed or self._last_change is None:
            self._last_change = now
            self.ok("frozen", now)
            return
        frozen_s = float(self.hc.get("frozen_minutes", 3)) * 60
        if (now - self._last_change).total_seconds() >= frozen_s:
            self.fail("frozen", f"no price has changed since {self._last_change:%H:%M:%S} "
                                f"({len(px)} instruments)", now, since=self._last_change)

    # ------------------------------------------------------------ alarm
    def check(self, now: datetime) -> list[str]:
        """Sends alarms for problems that have lasted long enough. Returns the names alerted."""
        sent = []
        for name, p in self.problems.items():
            if p["alerted"] or (now - p["since"]).total_seconds() < self._threshold(name):
                continue
            p["alerted"] = True
            if self.enabled():
                self.send(f"⚠️ <b>{TITLES[name]}</b> (since {p['since']:%H:%M} IST)\n"
                          f"{p.get('detail', '')}\n{CONSEQUENCE[name]}".replace("\n\n", "\n"))
            sent.append(name)
        if sent:
            self._write(now)
        return sent

    def reset(self, now: datetime | None = None):
        """End of session: forget everything silently (no 'recovered' messages overnight)."""
        if self.problems or self._last_change:
            self.problems, self._last_px, self._last_change = {}, {}, None
            self._write(now)

    def summary(self) -> list[str]:
        return [f"{TITLES[n]} since {p['since']:%H:%M}" for n, p in self.problems.items()]

    def _write(self, now: datetime | None = None):
        try:
            atomic_write_json(
                HEALTH_FILE,
                {"updated": now.isoformat(timespec="seconds") if now else None,
                 "problems": {n: {"title": TITLES[n], "since": p["since"].isoformat(timespec="seconds"),
                                  "detail": p.get("detail", ""), "alerted": p["alerted"]}
                              for n, p in self.problems.items()}},
                indent=1,
            )
        except OSError as e:
            log.error("Could not save health.json: %s", e)


def load_saved() -> dict | None:
    return read_json(HEALTH_FILE, None)
