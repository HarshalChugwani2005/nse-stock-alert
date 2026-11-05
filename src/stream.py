"""Real-time prices pushed by Upstox's market-data WebSocket (v3), instead of polling.

One connection streams the last traded price (mode "ltpc") of every subscribed stock the moment it
trades. The engine reads prices from memory every second, so price-level alerts fire within about a
second and no request is spent on polling. If the stream is down or silent, the engine falls back to
the REST LTP poll (src/upstox.py) by itself.

Messages are protobuf (FeedResponse); the generated decoder comes from the official upstox SDK.
TLS certificates are verified (the SDK's own streamer turns verification off, so it isn't used).
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid

log = logging.getLogger(__name__)
FEED_URL = "wss://api.upstox.com/v3/feed/market-data-feed"
SILENT_AFTER_S = 20.0     # no message for this long during market hours = not healthy


def _decoder():
    from upstox_client.feeder.proto import MarketDataFeedV3_pb2 as pb
    return pb.FeedResponse


def available() -> bool:
    try:
        import websocket  # noqa: F401
        _decoder()
        return True
    except Exception:
        return False


class PriceStream:
    def __init__(self, access_token: str, key_for):
        """key_for: ticker -> Upstox instrument key (None if unsupported)."""
        self.token = access_token
        self.key_for = key_for
        self._lock = threading.Lock()
        self._by_key: dict[str, str] = {}          # instrument key -> ticker
        self._px: dict[str, dict] = {}             # ticker -> {"price", "prev_close", "ts", "recv"}
        self._ws = None
        self._connected = False
        self._last_msg = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._decode = _decoder()
        self.auth_failed = False

    # ------------------------------------------------------------ public
    def start(self, tickers: list[str]):
        self.set_tickers(tickers)
        self._thread = threading.Thread(target=self._run, name="upstox-stream", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def set_tickers(self, tickers: list[str]):
        """Subscribes newly added tickers (promoted stocks) on the open connection."""
        want = {}
        for t in tickers:
            k = self.key_for(t)
            if k:
                want[k] = t
        with self._lock:
            new = [k for k in want if k not in self._by_key]
            self._by_key.update(want)
        if new and self._connected:
            self._send("sub", new)

    def healthy(self) -> bool:
        return self._connected and (time.time() - self._last_msg) < SILENT_AFTER_S

    def prices(self, tickers: list[str]) -> dict[str, dict]:
        with self._lock:
            return {t: dict(self._px[t]) for t in tickers if t in self._px}

    # ------------------------------------------------------------ connection
    def _run(self):
        import ssl

        import websocket
        backoff = 1.0
        while not self._stop.is_set():
            self._ws = websocket.WebSocketApp(
                FEED_URL, header={"Authorization": f"Bearer {self.token}", "Accept": "*/*"},
                on_open=self._on_open, on_message=self._on_message, on_error=self._on_error,
                on_close=self._on_close)
            started = time.time()
            try:
                self._ws.run_forever(sslopt={"cert_reqs": ssl.CERT_REQUIRED}, ping_interval=20, ping_timeout=10)
            except Exception as e:
                log.warning("Price stream error: %s", e)
            self._connected = False
            if self._stop.is_set() or self.auth_failed:
                break
            if time.time() - started > 60:
                backoff = 1.0  # it was up for a while: reconnect quickly
            log.info("Price stream disconnected; reconnecting in %.0f s", backoff)
            self._stop.wait(backoff)
            backoff = min(backoff * 2, 60.0)
        log.info("Price stream stopped.")

    def _send(self, method: str, keys: list[str]):
        msg = {"guid": uuid.uuid4().hex, "method": method, "data": {"mode": "ltpc", "instrumentKeys": keys}}
        try:
            import websocket
            self._ws.send(json.dumps(msg).encode("utf-8"), opcode=websocket.ABNF.OPCODE_BINARY)
        except Exception as e:
            log.warning("Price stream %s failed: %s", method, e)

    def _on_open(self, ws):
        self._connected = True
        self._last_msg = time.time()
        with self._lock:
            keys = list(self._by_key)
        log.info("Price stream connected (%d instruments).", len(keys))
        if keys:
            self._send("sub", keys)

    def _on_message(self, ws, message):
        self._last_msg = time.time()
        if isinstance(message, str):
            return
        try:
            resp = self._decode.FromString(message)
        except Exception as e:
            log.debug("Undecodable stream message: %s", e)
            return
        self.apply(resp)

    def apply(self, resp):
        """Stores the prices in one decoded FeedResponse (also used by tests)."""
        now = time.time()
        from .market import now_ist
        ts = now_ist().isoformat(timespec="seconds")
        with self._lock:
            for key, feed in resp.feeds.items():
                t = self._by_key.get(key)
                if t is None:
                    continue
                lt = feed.ltpc if feed.HasField("ltpc") else None
                if lt is None and feed.HasField("fullFeed"):
                    ff = feed.fullFeed
                    lt = ff.marketFF.ltpc if ff.HasField("marketFF") else ff.indexFF.ltpc
                if lt is None or not lt.ltp:
                    continue
                self._px[t] = {"price": float(lt.ltp), "prev_close": float(lt.cp) if lt.cp else None,
                               "ts": ts, "recv": now}

    def _on_error(self, ws, error):
        text = str(error)
        if "401" in text or "403" in text:
            self.auth_failed = True
            log.warning("Price stream rejected the Upstox login (%s)", text[:120])
        else:
            log.warning("Price stream error: %s", text[:200])

    def _on_close(self, ws, code, msg):
        self._connected = False
