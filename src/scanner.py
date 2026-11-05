"""Two-tier market scanner.

Tier 1 – every few seconds, one live snapshot of a whole NSE index (NIFTY 200 by default):
         price, day OHLC and volume for every stock (Upstox full quote: 2 requests for 200 stocks).
         Each stock is rated on its move vs. its own volatility (ATR) and on relative volume
         (today's volume vs. what it normally trades by this time of day).
Tier 2 – the hottest stocks that are not on your watchlist are "promoted": they join the full
         5-minute scan (technical signals, confluence, levels) for hold_minutes after they cool down.

Without today's Upstox login the snapshot is built from Upstox's public day candles
(one request per stock, so it runs only every no_login_every_minutes).

Index constituents come from NSE's published index files and are refreshed weekly.
The per-stock baseline (20-day average volume and turnover, ATR, yesterday's high/low/close)
is built once per day from Upstox daily bars.
"""
from __future__ import annotations

import io
import json
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

from .config import CACHE_DIR, STATE_DIR
from .market import IST, OPEN

log = logging.getLogger(__name__)
SCANNER_FILE = STATE_DIR / "scanner.json"
INDEX_FILES = {"nifty50": "ind_nifty50list.csv", "nifty100": "ind_nifty100list.csv",
               "nifty200": "ind_nifty200list.csv", "nifty500": "ind_nifty500list.csv"}
INDEX_LABEL = {"nifty50": "NIFTY 50", "nifty100": "NIFTY 100", "nifty200": "NIFTY 200", "nifty500": "NIFTY 500"}
SOURCES = ["https://www.niftyindices.com/IndexConstituent/{f}",
           "https://nsearchives.nseindia.com/content/indices/{f}"]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# Typical share of a day's NSE volume traded by N minutes after the open (U-shaped intraday
# volume: heavy first 15 minutes and last half hour). An approximation for relative volume.
_VOL_CURVE = [(0, 0.0), (5, 0.04), (15, 0.10), (30, 0.16), (60, 0.25), (120, 0.40), (180, 0.52),
              (240, 0.64), (300, 0.78), (345, 0.90), (375, 1.0)]


def cum_volume_fraction(minutes_since_open: float) -> float:
    xs, ys = zip(*_VOL_CURVE)
    return float(np.interp(minutes_since_open, xs, ys))


# ---------------------------------------------------------------- universe
def load_universe(name: str = "nifty200", max_age_days: int = 7) -> list[dict]:
    """[{ticker, symbol, name, industry}] for an NSE index. Cached; stale cache beats nothing."""
    name = name.lower().replace(" ", "")
    fname = INDEX_FILES.get(name)
    if not fname:
        raise ValueError(f"Unknown scanner universe '{name}'. Use one of: {', '.join(INDEX_FILES)}")
    cache = CACHE_DIR / f"universe_{name}.csv"
    fresh = cache.exists() and (datetime.now().timestamp() - cache.stat().st_mtime) < max_age_days * 86400
    text = cache.read_text(encoding="utf-8") if fresh else None
    if text is None:
        for src in SOURCES:
            try:
                r = requests.get(src.format(f=fname), headers=UA, timeout=20)
                if r.status_code == 200 and "Symbol" in r.text[:200]:
                    text = r.text
                    cache.write_text(text, encoding="utf-8")
                    break
            except requests.RequestException as e:
                log.warning("Index list download failed (%s): %s", src.split('/')[2], e)
        if text is None and cache.exists():
            log.warning("Using an older saved %s list (download failed).", name)
            text = cache.read_text(encoding="utf-8")
    if text is None:
        log.error("No %s constituent list available: market scanner is off.", name)
        return []
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip() for c in df.columns]
    if "Series" in df.columns:
        df = df[df["Series"].astype(str).str.strip() == "EQ"]
    return [{"ticker": f"{str(r['Symbol']).strip()}.NS", "symbol": str(r["Symbol"]).strip(),
             "name": str(r.get("Company Name", "")).strip(), "industry": str(r.get("Industry", "")).strip()}
            for _, r in df.iterrows()]


# ---------------------------------------------------------------- daily baseline
def compute_baseline(daily: dict[str, pd.DataFrame], today) -> dict[str, dict]:
    """Per stock, from completed daily bars before `today`."""
    out = {}
    for t, df in daily.items():
        if df is None or df.empty:
            continue
        d = df[pd.Index(df.index.date) < today].dropna(subset=["Close"])
        if len(d) < 15:
            continue
        c, h, lo, v = d["Close"], d["High"], d["Low"], d["Volume"]
        tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
        pc = float(c.iloc[-1])
        atr = float(tr.iloc[-14:].mean())
        out[t] = {"prev_close": pc, "prev_high": float(h.iloc[-1]), "prev_low": float(lo.iloc[-1]),
                  "avg_vol": float(v.iloc[-20:].mean()),
                  "turnover_cr": float((c * v).iloc[-20:].mean() / 1e7),
                  "atr_pct": atr / pc * 100 if pc else None}
    return out


def _upstox_daily(tickers: list[str], period_days: int) -> dict[str, pd.DataFrame]:
    from .data import get_daily
    days = get_daily(tickers, years=max(1, period_days // 365 + 1))
    return {t: df[df.index >= df.index[-1] - pd.Timedelta(days=period_days)] for t, df in days.items()
            if not df.empty}


def load_baseline(tickers: list[str], name: str, today) -> dict[str, dict]:
    f = CACHE_DIR / f"universe_base_{name}_{today:%Y%m%d}.json"
    if f.exists():
        return json.loads(f.read_text())
    log.info("Building the market-scanner baseline for %d stocks (once a day)…", len(tickers))
    base = compute_baseline(_upstox_daily(tickers, 92), today)
    f.write_text(json.dumps(base))
    for old in CACHE_DIR.glob(f"universe_base_{name}_*.json"):
        if old != f:
            old.unlink(missing_ok=True)
    return base


def candle_snapshot(tickers: list[str], today) -> dict[str, dict]:
    """Today's day bar for every stock from Upstox's public candles (no login, one request each)."""
    from . import upstox
    client = upstox.public()
    out = {}
    for t in tickers:
        if not upstox.key_for(t):
            continue
        try:
            df = client.today_bar(t)
        except Exception as e:
            log.warning("Day bar failed for %s: %s", t, e)
            continue
        if df.empty or df.index[-1].date() != today:
            continue
        r = df.iloc[-1]
        out[t] = {"price": float(r["Close"]), "open": float(r["Open"]), "high": float(r["High"]),
                  "low": float(r["Low"]), "volume": float(r["Volume"]), "prev_close": None,
                  "upper_circuit": None, "lower_circuit": None}
    return out


# ---------------------------------------------------------------- rating one stock
def evaluate(t: str, q: dict, b: dict, minutes_since_open: float, sc: dict, info: dict | None = None) -> dict | None:
    pc = q.get("prev_close") or b.get("prev_close")
    px = q.get("price")
    if not pc or not px:
        return None
    chg = (px / pc - 1) * 100
    frac = cum_volume_fraction(minutes_since_open)
    rvol = (q["volume"] / (b["avg_vol"] * frac)
            if q.get("volume") and b.get("avg_vol") and frac > 0 else None)
    atr_pct = b.get("atr_pct")
    move_atr = abs(chg) / atr_pct if atr_pct else None
    up = chg >= 0
    broke = None
    if b.get("prev_high") and px > b["prev_high"]:
        broke = "prev_high"
    elif b.get("prev_low") and px < b["prev_low"]:
        broke = "prev_low"
    at_circuit = bool((q.get("upper_circuit") and px >= q["upper_circuit"] * 0.999)
                      or (q.get("lower_circuit") and px <= q["lower_circuit"] * 1.001))
    liquid = (b.get("turnover_cr") or 0) >= float(sc.get("min_turnover_cr", 25))
    with_trend = (broke == "prev_high" and up) or (broke == "prev_low" and not up)
    score = min(rvol or 0.0, 6.0) * 0.5 + min(move_atr or 0.0, 4.0) + (0.5 if with_trend else 0.0)
    hot = bool(liquid and not at_circuit and rvol is not None and move_atr is not None
               and rvol >= float(sc.get("min_rvol", 2.0)) and move_atr >= float(sc.get("min_move_atr", 1.0)))
    info = info or {}
    return {"ticker": t, "name": info.get("name", ""), "industry": info.get("industry", ""),
            "price": round(px, 2), "prev_close": round(pc, 2), "chg_pct": round(chg, 2),
            "gap_pct": round((q["open"] / pc - 1) * 100, 2) if q.get("open") else None,
            "rvol": round(rvol, 2) if rvol is not None else None,
            "move_atr": round(move_atr, 2) if move_atr is not None else None,
            "broke": broke, "at_circuit": at_circuit, "liquid": liquid,
            "turnover_cr": round(b.get("turnover_cr") or 0, 1), "score": round(score, 3), "hot": hot,
            "direction": "up" if up else "down",
            "prev_high": b.get("prev_high"), "prev_low": b.get("prev_low")}


def _why(r: dict) -> str:
    bits = [f"{r['chg_pct']:+.2f}% today"]
    if r.get("move_atr") is not None:
        bits[0] += f" ({r['move_atr']:.1f}× its usual daily range)"
    if r.get("rvol") is not None:
        bits.append(f"volume {r['rvol']:.1f}× normal for this time")
    if r.get("broke") == "prev_high":
        bits.append(f"above yesterday's high ₹{r['prev_high']:,.2f}")
    elif r.get("broke") == "prev_low":
        bits.append(f"below yesterday's low ₹{r['prev_low']:,.2f}")
    return " · ".join(bits)


# ---------------------------------------------------------------- the scanner
class Scanner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.universe: list[dict] = []
        self.info: dict[str, dict] = {}
        self.base: dict[str, dict] = {}
        self._day = None
        self.promoted: dict[str, dict] = {}   # ticker -> {since, last_hot, why}
        self.last_run: datetime | None = None
        self.result: dict | None = None
        self._load_saved()

    @property
    def sc(self) -> dict:
        return self.cfg.get("scanner") or {}

    @property
    def name(self) -> str:
        return str(self.sc.get("universe", "nifty200")).lower()

    def enabled(self) -> bool:
        return bool(self.sc.get("enabled", True))

    def _load_saved(self):
        try:
            s = json.loads(SCANNER_FILE.read_text())
            if s.get("day") == str(datetime.now(IST).date()):
                self.result = s
                self.promoted = {t: {**p, "since": datetime.fromisoformat(p["since"]),
                                     "last_hot": datetime.fromisoformat(p["last_hot"])}
                                 for t, p in (s.get("promoted") or {}).items()}
        except Exception:
            pass

    def prepare(self, today):
        """Universe + baseline, once per day (~10–30 s of downloads the first time)."""
        if self._day == today and self.universe:
            return
        self.universe = load_universe(self.name)
        self.info = {u["ticker"]: u for u in self.universe}
        self.base = load_baseline(list(self.info), self.name, today) if self.universe else {}
        self._day = today
        if str(today) != (self.result or {}).get("day"):
            self.promoted, self.result = {}, None

    def due(self, now: datetime, live: bool) -> bool:
        if not self.enabled():
            return False
        mins = (now - now.replace(hour=OPEN.hour, minute=OPEN.minute, second=0, microsecond=0)).total_seconds() / 60
        if mins < float(self.sc.get("skip_first_minutes", 5)):
            return False  # relative volume in the first minutes is noise
        every = float(self.sc.get("every_seconds", 30)) if live else float(self.sc.get("no_login_every_minutes", 5)) * 60
        return self.last_run is None or (now - self.last_run).total_seconds() >= every

    def promoted_tickers(self) -> list[str]:
        return list(self.promoted)

    def prev_close(self, t: str) -> float | None:
        return (self.base.get(t) or {}).get("prev_close")

    def run(self, now: datetime, client=None, watchlist=()) -> list[dict]:
        """One scan of the whole universe. Returns alert signals for newly promoted stocks."""
        self.last_run = now
        self.prepare(now.date())
        if not self.universe:
            return []
        tickers = list(self.info)
        source = "upstox" if client is not None else "candles"
        quotes = client.quotes(tickers) if client is not None else candle_snapshot(tickers, now.date())
        mins = (now - now.replace(hour=OPEN.hour, minute=OPEN.minute, second=0, microsecond=0)).total_seconds() / 60
        rows = [r for t, q in quotes.items()
                if (r := evaluate(t, q, self.base.get(t, {}), mins, self.sc, self.info.get(t))) is not None]
        rows.sort(key=lambda r: -r["score"])
        wl = set(watchlist)
        hold = timedelta(minutes=float(self.sc.get("hold_minutes", 45)))
        max_p = int(self.sc.get("max_promoted", 10))
        today = now.date().isoformat()
        sigs = []
        for r in rows:
            if not r["hot"]:
                continue
            t = r["ticker"]
            r["in_watchlist"] = t in wl
            if t in wl:
                continue  # already fully scanned, and volume/day-move alerts cover it
            if t in self.promoted:
                self.promoted[t].update(last_hot=now, why=_why(r))
            elif len(self.promoted) < max_p:
                self.promoted[t] = {"since": now, "last_hot": now, "why": _why(r)}
                sigs.append({"ticker": t, "kind": "scanner", "direction": r["direction"], "price": r["price"],
                             "message": f"🔥 Market scanner: {_why(r)}. Added to the live scan.",
                             "key": f"{t}|scanner|{r['direction']}|{today}", "once_per_day": True})
        for t in [t for t, p in self.promoted.items() if now - p["last_hot"] > hold or t in wl]:
            del self.promoted[t]
        for r in rows:
            r["promoted"] = r["ticker"] in self.promoted
        adv = sum(r["chg_pct"] > 0 for r in rows)
        dec = sum(r["chg_pct"] < 0 for r in rows)
        self.result = {"day": today, "updated": now.isoformat(timespec="seconds"), "source": source,
                       "universe": self.name, "label": INDEX_LABEL.get(self.name, self.name),
                       "size": len(self.universe), "quoted": len(quotes),
                       "breadth": {"advances": adv, "declines": dec, "unchanged": len(rows) - adv - dec},
                       "rows": rows,
                       "promoted": {t: {**p, "since": p["since"].isoformat(timespec="seconds"),
                                        "last_hot": p["last_hot"].isoformat(timespec="seconds")}
                                    for t, p in self.promoted.items()}}
        try:
            SCANNER_FILE.write_text(json.dumps(self.result, indent=1, default=str))
        except OSError as e:
            log.error("Could not save scanner.json: %s", e)
        log.info("Market scan [%s]: %d/%d quoted, %d hot, %d promoted (%d new), breadth %d↑ %d↓",
                 source, len(quotes), len(self.universe), sum(r["hot"] for r in rows), len(self.promoted),
                 len(sigs), adv, dec)
        return sigs


def _short(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "")


def format_movers(res: dict | None, n: int = 5) -> str:
    """Telegram text for /movers."""
    if not res or not res.get("rows"):
        return "No market scan yet today (it runs during market hours, from 5 minutes after the open)."
    when = pd.Timestamp(res["updated"])
    src = "live · Upstox" if res["source"] == "upstox" else "Upstox day bars (log in for live quotes)"
    b = res["breadth"]
    rows = res["rows"]
    lines = [f"🔥 <b>Market scanner · {res['label']}</b> · {when:%H:%M:%S} IST · {src}",
             f"Breadth: {b['advances']} up · {b['declines']} down · {b['unchanged']} flat "
             f"({res['quoted']}/{res['size']} stocks)"]
    hot = [r for r in rows if r["hot"]][:10]
    if hot:
        lines.append("\n<b>Unusual now</b> (volume ≥ normal × min_rvol and a real move)")
        for r in hot:
            tag = " · watchlist" if r.get("in_watchlist") else (" · live-scanned" if r.get("promoted") else "")
            lines.append(f"{'🟢' if r['direction'] == 'up' else '🔴'} <b>{_short(r['ticker'])}</b> "
                         f"₹{r['price']:,.2f} {r['chg_pct']:+.2f}% · vol {r['rvol'] or 0:.1f}×{tag}")
    else:
        lines.append("\nNothing unusual right now.")
    liquid = [r for r in rows if r["liquid"]]
    g = sorted(liquid, key=lambda r: -r["chg_pct"])[:n]
    lo = sorted(liquid, key=lambda r: r["chg_pct"])[:n]
    lines.append("\n<b>Top gainers</b>: " + ", ".join(f"{_short(r['ticker'])} {r['chg_pct']:+.1f}%" for r in g))
    lines.append("<b>Top losers</b>: " + ", ".join(f"{_short(r['ticker'])} {r['chg_pct']:+.1f}%" for r in lo))
    return "\n".join(lines)


def load_saved() -> dict | None:
    try:
        return json.loads(SCANNER_FILE.read_text())
    except Exception:
        return None
