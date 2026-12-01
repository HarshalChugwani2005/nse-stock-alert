"""Intraday trade signals: one BUY/SHORT entry and one matching exit per trade, tracked as paper trades.

Entries (checked at every 5-minute scan, between start_after and no_new_after):
  * LONG  when a stock's verdict turns BUY  (src/verdict.py: VWAP, EMA9/21, MACD, daily trend, model)
  * SHORT when a stock's verdict turns SELL
  A signal has to be fresh: the verdict must have changed between two scans of the same session,
  so a stock that stays BUY all morning gives one trade, not one after every stop-out. The first
  time a stock is seen in a session (engine start or restart, a newly promoted stock) its verdict
  is only recorded: a BUY that was already there is stale, not a new signal. Verdicts are recorded
  from the first scan of the day, so a stock already BUY before start_after is not fresh at it.
  When the intraday model has a proven edge (signals.ml.min_test_auc) it must also agree
  (p >= 0.5 for a long, <= 0.5 for a short). model_veto_prob (off by default) lets a strong
  contrary reading veto an entry before the model has proven itself (p <= 1 - model_veto_prob for
  a long, >= model_veto_prob for a short); only worth turning on if the model's AUC is above 0.5.
  Limits: max_open positions at once, max_same_side of them in one direction (several shorts at
  once are one bet on the market falling), max_trades_per_day, and no new entries once the
  session's closed trades sum to -max_daily_loss_pct or max_stops_per_day stops have been hit.

Exits, whichever comes first:
  * stop-loss / target    from the verdict's ATR levels; live prices every second, and completed
                          5-minute bars' High/Low for spikes in between (stop first if a bar hits both)
  * signal reversed       the verdict flips to the other side (BUY -> SELL for a long)
  * model turned          the model (when it has an edge) crosses its threshold against the trade
  * square-off            every position is closed at square_off_at (15:15), like a broker's MIS

Costs (trading.costs): the Indian intraday equity charges (brokerage, STT on the sell leg,
exchange and SEBI fees, stamp duty on the buy leg, GST) for capital_per_trade, plus slippage on
both legs, as one round-trip %. costs.model: flat uses tracking.cost_pct instead.

Every closed trade goes to data/intraday_trades.csv. Signals say PAPER until that forward record
has at least live_min_sessions sessions and live_min_trades trades averaging at least
live_min_avg_net_pct after costs; if the record later drops below, they go back to PAPER.
None of this is investment advice, and nothing here places orders.

`backtest()` replays the same rules on the archived 5-minute bars (without the model, which was
trained on those bars), applies the portfolio limits across stocks, and saves each run to
data/backtest_intraday.json so a rule change can be compared with the run before it.
"""
from __future__ import annotations

import html
import json
import logging
from datetime import datetime
from datetime import time as dtime

import numpy as np
import pandas as pd

from .config import DATA_DIR, STATE_DIR
from .fsutil import atomic_write_csv, atomic_write_json, read_json
from .market import IST

log = logging.getLogger(__name__)
LIVE_FILE = STATE_DIR / "trades_live.json"
RECORD_FILE = DATA_DIR / "intraday_trades.csv"
BACKTEST_FILE = DATA_DIR / "backtest_intraday.json"
BACKTEST_KEEP = 20  # runs kept in BACKTEST_FILE
COLS = ["session", "ticker", "side", "entry_time", "entry", "stop", "target", "exit_time", "exit",
        "reason", "gross_pct", "net_pct", "mode", "score", "prob"]

# Indian intraday equity (MIS) charges, in % of the traded value unless named per order.
# Rates change: check your broker's charges page and edit trading.costs in config.yaml.
COST_DEFAULTS = {"model": "charges", "capital_per_trade": 100000, "brokerage_per_order": 20.0,
                 "brokerage_max_pct": 0.03, "stt_sell_pct": 0.025, "exchange_pct": 0.00297,
                 "sebi_pct": 0.0001, "stamp_buy_pct": 0.003, "gst_pct": 18.0,
                 "slippage_pct_per_side": 0.05}

DEFAULTS = {"enabled": True, "mode": "auto", "long": True, "short": True, "max_open": 5,
            "max_same_side": 2, "max_trades_per_day": 10, "max_daily_loss_pct": 1.5,
            "max_stops_per_day": 3, "start_after": "09:30", "no_new_after": "14:45",
            "square_off_at": "15:15", "exit_on_reverse": True, "exit_on_model": True,
            "require_model_agree": True, "model_veto_prob": 0, "live_min_sessions": 20,
            "live_min_trades": 40, "live_min_avg_net_pct": 0.05}

BLOCK_TEXT = {"max_open": "max_open positions already open", "max_same_side": "max_same_side reached",
              "max_trades_per_day": "max_trades_per_day reached",
              "max_daily_loss_pct": "daily loss limit hit", "max_stops_per_day": "daily stop-loss count hit"}

REASON_TEXT = {"stop": "stop-loss hit", "target": "target hit", "reverse": "signal reversed",
               "model": "model turned against the trade", "squareoff": "square-off time",
               "close": "session closed"}


def settings(cfg: dict) -> dict:
    t = cfg.get("trading") or {}
    return {**DEFAULTS, **t, "costs": {**COST_DEFAULTS, **(t.get("costs") or {})}}


def cost_breakdown(cfg: dict) -> dict:
    """Round-trip cost of one intraday trade in % of its value: {'charges', 'slippage', 'total', ...}.
    Both legs are valued at the entry price (a 1% move changes the charges by about 1% of themselves)."""
    c = settings(cfg)["costs"]
    if str(c.get("model", "charges")).lower() == "flat":
        flat = float((cfg.get("tracking") or {}).get("cost_pct", 0.1))
        return {"model": "flat", "charges": flat, "slippage": 0.0, "total": flat}
    cap = max(float(c["capital_per_trade"]), 1.0)
    per_order = min(float(c["brokerage_per_order"]), cap * float(c["brokerage_max_pct"]) / 100)
    brokerage = 2 * per_order / cap * 100
    exchange, sebi = 2 * float(c["exchange_pct"]), 2 * float(c["sebi_pct"])
    gst = float(c["gst_pct"]) / 100 * (brokerage + exchange + sebi)
    charges = brokerage + float(c["stt_sell_pct"]) + exchange + sebi + float(c["stamp_buy_pct"]) + gst
    slippage = 2 * float(c["slippage_pct_per_side"])
    return {"model": "charges", "brokerage": brokerage, "stt": float(c["stt_sell_pct"]), "exchange": exchange,
            "sebi": sebi, "stamp": float(c["stamp_buy_pct"]), "gst": gst, "charges": charges,
            "slippage": slippage, "total": charges + slippage}


def cost_pct(cfg: dict) -> float:
    """Round-trip cost in % deducted from every intraday trade (live record and back-test)."""
    return float(cost_breakdown(cfg)["total"])


def _hhmm(v, default: str) -> dtime:
    from .live import parse_hhmm
    return parse_hhmm(v, default)


def _short(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "")


def _ts(v) -> pd.Timestamp:
    t = pd.Timestamp(v)
    return t.tz_localize(IST) if t.tzinfo is None else t.tz_convert(IST)


# ---------------------------------------------------------------- pure trade rules
def gross_pct(side: str, entry: float, px: float) -> float:
    r = (px / entry - 1) * 100
    return r if side == "long" else -r


def level_hit(pos: dict, low: float, high: float) -> tuple[str, float] | None:
    """('stop'|'target', level) if a price range [low, high] reaches either level; stop first."""
    if pos["side"] == "long":
        if low <= pos["stop"]:
            return "stop", pos["stop"]
        if high >= pos["target"]:
            return "target", pos["target"]
    else:
        if high >= pos["stop"]:
            return "stop", pos["stop"]
        if low <= pos["target"]:
            return "target", pos["target"]
    return None


def entry_side(verdict: dict | None, prob: float | None, model_ok: bool, s: dict) -> str | None:
    """'long', 'short' or None for a verdict (already known to be fresh)."""
    if not verdict:
        return None
    side = {"BUY": "long", "SELL": "short"}.get(verdict.get("action"))
    if side is None or not s.get(side, True) or verdict.get("stop") is None:
        return None
    if prob is None:
        return side
    if model_ok and s.get("require_model_agree", True):
        if (side == "long" and prob < 0.5) or (side == "short" and prob > 0.5):
            return None
    veto = float(s.get("model_veto_prob") or 0)
    if veto > 0.5:  # a strong contrary reading blocks the entry even before the model has proven itself
        if (side == "long" and prob <= 1 - veto) or (side == "short" and prob >= veto):
            return None
    return side


def blocked(side: str, open_sides: list[str], closed_net: list[float], closed_reasons: list[str],
            trades_today: int, s: dict) -> str | None:
    """Which portfolio limit (a BLOCK_TEXT key) stops a new `side` entry right now, or None.
    Shared by the live engine and the back-test so both apply the same limits."""
    loss = float(s.get("max_daily_loss_pct") or 0)
    if loss > 0 and closed_net and sum(closed_net) <= -loss:
        return "max_daily_loss_pct"
    stops = int(s.get("max_stops_per_day") or 0)
    if stops > 0 and sum(1 for r in closed_reasons if r == "stop") >= stops:
        return "max_stops_per_day"
    if trades_today >= int(s["max_trades_per_day"]):
        return "max_trades_per_day"
    if len(open_sides) >= int(s["max_open"]):
        return "max_open"
    same = int(s.get("max_same_side") or 0)
    if same > 0 and sum(1 for x in open_sides if x == side) >= same:
        return "max_same_side"
    return None


def exit_reason(pos: dict, verdict: dict | None, prob: float | None, model_ok: bool, s: dict,
                ml_cfg: dict | None = None) -> str | None:
    """Signal-based exit for an open position at a scan ('reverse' | 'model' | None)."""
    ml_cfg = ml_cfg or {}
    act = (verdict or {}).get("action")
    if s.get("exit_on_reverse", True) and act == ("SELL" if pos["side"] == "long" else "BUY"):
        return "reverse"
    if s.get("exit_on_model", True) and model_ok and prob is not None:
        if pos["side"] == "long" and prob <= float(ml_cfg.get("down_threshold", 0.38)):
            return "model"
        if pos["side"] == "short" and prob >= float(ml_cfg.get("up_threshold", 0.62)):
            return "model"
    return None


# ---------------------------------------------------------------- forward record
def load_record() -> pd.DataFrame:
    if not RECORD_FILE.exists():
        return pd.DataFrame(columns=COLS)
    try:
        return pd.read_csv(RECORD_FILE)
    except Exception as e:
        log.error("Could not read %s: %s", RECORD_FILE.name, e)
        return pd.DataFrame(columns=COLS)


def append_record(rows: list[dict]) -> None:
    if not rows:
        return
    old = load_record()
    new = pd.DataFrame(rows, columns=COLS)
    out = pd.concat([old, new], ignore_index=True) if not old.empty else new
    # Re-running (e.g. a restart replaying the same closes) must not double-count a trade.
    out = out.drop_duplicates(["ticker", "entry_time", "side"], keep="last")
    atomic_write_csv(out.sort_values(["session", "entry_time"]), RECORD_FILE, index=False)


def stats(df: pd.DataFrame | None = None, last_sessions: int | None = None) -> dict:
    df = load_record() if df is None else df
    if df.empty:
        return {"trades": 0, "sessions": 0}
    if last_sessions:
        keep = sorted(df["session"].unique())[-last_sessions:]
        df = df[df["session"].isin(keep)]
    net = df["net_pct"].astype(float)
    daily = df.assign(net_pct=net).groupby("session")["net_pct"].mean()
    s_mean = float(daily.mean())
    s_se = float(daily.std(ddof=1) / np.sqrt(len(daily))) if len(daily) > 1 else 0.0
    out = {"trades": int(len(df)), "sessions": int(df["session"].nunique()),
           "avg_net_pct": float(net.mean()), "win_rate": float((net > 0).mean()),
           "sum_net_pct": float(net.sum()), "session_mean_pct": s_mean, "session_se_pct": s_se,
           "first": str(df["session"].min()), "last": str(df["session"].max()),
           "by_side": {}, "by_reason": {}}
    for side, g in df.groupby("side"):
        out["by_side"][side] = {"trades": int(len(g)), "avg_net_pct": float(g["net_pct"].mean()),
                                "win_rate": float((g["net_pct"] > 0).mean())}
    for r, g in df.groupby("reason"):
        out["by_reason"][r] = {"trades": int(len(g)), "avg_net_pct": float(g["net_pct"].mean())}
    return out


def proven(st: dict, s: dict, z: float = 1.64) -> tuple[bool, str]:
    """Has the forward record earned the LIVE label? Requires enough sessions/trades,
    mean >= live_min_avg_net_pct, and lower one-sided 95% bound of per-session mean > 0."""
    n, days = st.get("trades", 0), st.get("sessions", 0)
    need_d, need_n = int(s["live_min_sessions"]), int(s["live_min_trades"])
    if days < need_d or n < need_n:
        return False, f"{days}/{need_d} sessions, {n}/{need_n} trades recorded"
    avg = st["avg_net_pct"]
    if avg < float(s["live_min_avg_net_pct"]):
        return False, f"forward record {avg:+.3f}% per trade after costs (needs ≥ {float(s['live_min_avg_net_pct']):+.2f}%)"
    s_mean = float(st.get("session_mean_pct", avg))
    s_se = float(st.get("session_se_pct", 0.0))
    lcb = s_mean - float(z) * s_se
    if np.isnan(lcb) or lcb <= 0:
        return False, f"not statistically significant (95% LCB {lcb:+.3f}% <= 0)"
    return True, f"forward record {avg:+.3f}% per trade (95% LCB {lcb:+.3f}%) over {n} trades, {days} sessions"


def mode_label(cfg: dict) -> tuple[str, str]:
    """('PAPER'|'LIVE', why). mode: auto (LIVE once proven), paper (always), live (always)."""
    s = settings(cfg)
    m = str(s.get("mode", "auto")).lower()
    if m == "paper":
        return "PAPER", "trading.mode is paper"
    if m == "live":
        return "LIVE", "trading.mode is live"
    ok, why = proven(stats(), s)
    return ("LIVE" if ok else "PAPER"), why


# ---------------------------------------------------------------- live engine side
class Trader:
    def __init__(self, cfg: dict):
        from .data import interval_minutes
        self.cfg = cfg
        self.bar_min = interval_minutes((cfg.get("history") or {}).get("intraday_interval", "5m"))
        self.data = read_json(LIVE_FILE)
        self._mode_cache: tuple[str, tuple[str, str]] | None = None

    @property
    def s(self) -> dict:
        return settings(self.cfg)

    def enabled(self) -> bool:
        return bool(self.s.get("enabled", True))

    def mode(self, now: datetime) -> str:
        day = str(now.date())  # the label only changes when a session's trades are recorded
        if self._mode_cache is None or self._mode_cache[0] != day:
            self._mode_cache = (day, mode_label(self.cfg))
        return self._mode_cache[1][0]

    def _day(self, now: datetime) -> dict:
        today = str(now.date())
        if not self.data or self.data.get("session") != today:
            self.data = {"session": today, "open": [], "closed": [], "trades_today": 0, "last_action": {}}
        return self.data

    def _save(self, now: datetime):
        if not self.data:
            return
        self.data["updated"] = now.isoformat(timespec="seconds")
        try:
            atomic_write_json(LIVE_FILE, self.data, indent=1)
        except OSError as e:
            log.error("Could not save %s: %s", LIVE_FILE.name, e)

    def open_positions(self, now: datetime | None = None) -> list[dict]:
        d = self.data or {}
        if now is not None and d.get("session") != str(now.date()):
            return []
        return d.get("open", [])

    # ------------------------------------------------------------ events
    def _close(self, p: dict, reason: str, px: float, when, now: datetime) -> dict:
        d = self.data  # the position's own session (end_session may close yesterday's)
        g = gross_pct(p["side"], p["entry"], px)
        net = g - cost_pct(self.cfg)
        p.update(exit=round(px, 2), exit_time=_ts(when).isoformat(timespec="seconds"), reason=reason,
                 gross_pct=round(g, 3), net_pct=round(net, 3), price=round(px, 2), pnl_pct=round(g, 3))
        d["open"] = [x for x in d["open"] if x is not p]
        d["closed"].append(p)
        append_record([{**{k: p.get(k) for k in COLS}, "session": d["session"]}])
        self._mode_cache = None
        return {"type": "exit", "pos": dict(p)}

    def on_scan(self, state: dict, now: datetime, model_ok: bool, ml_cfg: dict | None = None) -> list[dict]:
        """state: {ticker: scan row with price, verdict, p_up_30m}. Signal exits, then new entries."""
        if not self.enabled():
            return []
        events = self.end_session(now)  # positions left over from an earlier session
        s, d = self.s, self._day(now)
        t_now = now.time()
        for p in list(d["open"]):
            row = state.get(p["ticker"])
            if not row:
                continue
            why = exit_reason(p, row.get("verdict"), row.get("p_up_30m"), model_ok, s, ml_cfg)
            if why:
                events.append(self._close(p, why, float(row["price"]), now, now))
        window = (_hhmm(s["start_after"], "09:30") <= t_now < _hhmm(s["no_new_after"], "14:45")
                  and t_now < _hhmm(s["square_off_at"], "15:15"))
        # Every scan records each stock's verdict, inside the entry window or not: a signal is
        # fresh only when it differs from this stock's previous scan in the same session.
        last = d.setdefault("last_action", {})
        held = {p["ticker"] for p in d["open"]}
        for t, row in state.items():
            v = row.get("verdict") or {}
            act, seen, prev = v.get("action"), t in last, last.get(t)
            last[t] = act
            if not window or not seen or act == prev or t in held:
                continue
            side = entry_side(v, row.get("p_up_30m"), model_ok, s)
            if side is None:
                continue
            why = blocked(side, [p["side"] for p in d["open"]], [float(p["net_pct"]) for p in d["closed"]],
                          [p["reason"] for p in d["closed"]], d["trades_today"], s)
            if why:
                counts = d.setdefault("blocked", {})
                if why not in counts:
                    log.info("Trade entries limited: %s (first skipped: %s %s)", BLOCK_TEXT[why], side, t)
                counts[why] = counts.get(why, 0) + 1
                continue
            px = float(row["price"])
            # The verdict was computed at this same price, so its levels apply as they are.
            risk = abs(px - float(v["stop"])) or px * 0.005
            reward = abs(float(v["target"]) - px) or risk
            sg = 1 if side == "long" else -1
            pos = {"ticker": t, "side": side, "entry": round(px, 2),
                   "stop": round(px - sg * risk, 2), "target": round(px + sg * reward, 2),
                   "entry_time": now.isoformat(timespec="seconds"), "score": v.get("score"),
                   "prob": row.get("p_up_30m"), "reasons": v.get("reasons", []),
                   "mode": self.mode(now), "price": round(px, 2), "pnl_pct": 0.0}
            d["open"].append(pos)
            d["trades_today"] += 1
            held.add(t)
            events.append({"type": "entry", "pos": dict(pos)})
        self._save(now)
        return events

    def on_bars(self, intra: dict, now: datetime) -> list[dict]:
        """Completed bars' High/Low since entry: catches stop/target touches between price checks."""
        events = []
        for p in list(self.open_positions(now)):
            df = intra.get(p["ticker"])
            if df is None or df.empty:
                continue
            start = _ts(p["entry_time"]).floor(f"{self.bar_min}min")
            done = df[(df.index > start) & (df.index + pd.Timedelta(minutes=self.bar_min) <= _ts(now))]
            if p.get("bars_checked_to"):
                done = done[done.index > _ts(p["bars_checked_to"])]
            for ts, b in done.iterrows():
                hit = level_hit(p, float(b["Low"]), float(b["High"]))
                if hit:
                    events.append(self._close(p, hit[0], hit[1], ts, now))
                    break
            else:
                if not done.empty:
                    p["bars_checked_to"] = done.index[-1].isoformat()
        if events or self.open_positions(now):
            self._save(now)
        return events

    def on_prices(self, prices: dict[str, float], now: datetime) -> list[dict]:
        """Live prices (every second with the stream): stops, targets and the 15:15 square-off."""
        opn = self.open_positions(now)
        if not opn:
            return []
        events = []
        sq = now.time() >= _hhmm(self.s["square_off_at"], "15:15")
        for p in list(opn):
            px = prices.get(p["ticker"])
            if px is None:
                if sq and p.get("price"):
                    events.append(self._close(p, "squareoff", float(p["price"]), now, now))
                continue
            hit = level_hit(p, px, px)
            if hit:
                events.append(self._close(p, hit[0], hit[1], now, now))
            elif sq:
                events.append(self._close(p, "squareoff", px, now, now))
            else:
                p["price"] = round(px, 2)
                p["price_time"] = now.isoformat(timespec="seconds")
                p["pnl_pct"] = round(gross_pct(p["side"], p["entry"], px), 3)
        self._save(now)
        return events

    def end_session(self, now: datetime) -> list[dict]:
        """After the close, or on a later day: anything still open (e.g. the engine was down at 15:15)
        closes at its last seen price."""
        from .market import CLOSE
        d = self.data or {}
        if not d.get("open"):
            return []
        if d.get("session") == str(now.date()) and now.time() <= CLOSE:
            return []
        events = [self._close(p, "close", float(p.get("price") or p["entry"]), p.get("price_time") or now, now)
                  for p in list(d["open"])]
        if events:
            self._save(now)
        return events


# ---------------------------------------------------------------- text
def _side_words(side: str) -> tuple[str, str]:
    return ("BUY", "SELL (exit long)") if side == "long" else ("SHORT SELL", "BUY TO COVER")


def format_event(e: dict, cost: float = 0.1) -> str:
    p = e["pos"]
    t = html.escape(_short(p["ticker"]))
    tag = "🧪 PAPER" if p.get("mode", "PAPER") == "PAPER" else "⚡ LIVE"
    open_w, close_w = _side_words(p["side"])
    if e["type"] == "entry":
        icon = "🟢" if p["side"] == "long" else "🔴"
        why = html.escape(", ".join(p.get("reasons") or []), quote=False)
        prob = f" · model {p['prob'] * 100:.0f}%" if p.get("prob") is not None else ""
        return (f"{icon} <b>{open_w} {t}</b> at ₹{p['entry']:,.2f} · {tag}\n"
                f"SL ₹{p['stop']:,.2f} · Target ₹{p['target']:,.2f} · square-off by 15:15\n"
                f"Why: {why}{prob}")
    icon = "✅" if p["net_pct"] > 0 else "❌"
    when = pd.Timestamp(p["exit_time"])
    return (f"{icon} <b>{close_w} {t}</b> at ₹{p['exit']:,.2f} · {tag}\n"
            f"{REASON_TEXT.get(p['reason'], p['reason'])} at {when:%H:%M} · entry ₹{p['entry']:,.2f} → "
            f"{p['gross_pct']:+.2f}% gross, <b>{p['net_pct']:+.2f}%</b> after costs ({cost:.2f}%)")


def format_status(data: dict | None, cfg: dict, now: datetime) -> str:
    """/trades: open positions, today's closed trades and the forward record."""
    cost = cost_pct(cfg)
    label, why = mode_label(cfg)
    lines = [f"<b>Intraday trades</b> · {'🧪 PAPER' if label == 'PAPER' else '⚡ LIVE'} ({html.escape(why)})"]
    today = data if data and data.get("session") == str(now.date()) else None
    opn, closed = (today or {}).get("open", []), (today or {}).get("closed", [])
    if opn:
        lines.append("\n<b>Open</b>")
        for p in opn:
            r = p.get("pnl_pct")
            lines.append(f"{'🟢 LONG' if p['side'] == 'long' else '🔴 SHORT'} {html.escape(_short(p['ticker']))} "
                         f"@ ₹{p['entry']:,.2f} · now {f'{r - cost:+.2f}%' if r is not None else 'n/a'} net · "
                         f"SL ₹{p['stop']:,.2f} · T ₹{p['target']:,.2f}")
    if closed:
        lines.append("\n<b>Closed today</b>")
        for p in closed:
            lines.append(f"{'✅' if p['net_pct'] > 0 else '❌'} {p['side']} {html.escape(_short(p['ticker']))} "
                         f"{p['net_pct']:+.2f}% ({REASON_TEXT.get(p['reason'], p['reason'])})")
        lines.append(f"Today: {sum(p['net_pct'] for p in closed):+.2f}% summed over {len(closed)} trade(s)")
    if not opn and not closed:
        lines.append("No trades today yet.")
    st = stats()
    if st["trades"]:
        lines.append(f"\n<b>Forward record</b> ({st['first']} to {st['last']}): {st['trades']} trades, "
                     f"{st['sessions']} sessions, {st['avg_net_pct']:+.3f}% per trade after costs, "
                     f"{st['win_rate'] * 100:.0f}% winners")
        for side, v in st["by_side"].items():
            lines.append(f"  {side}: {v['trades']} trades, {v['avg_net_pct']:+.3f}% per trade")
    return "\n".join(lines)


def format_session(data: dict | None, now: datetime) -> str:
    """End-of-day block for the summary."""
    if not data or data.get("session") != str(now.date()) or not data.get("closed"):
        return ""
    closed = data["closed"]
    wins = sum(1 for p in closed if p["net_pct"] > 0)
    lines = [f"<b>Today's intraday trades</b> ({wins}/{len(closed)} winners, after costs)"]
    for p in closed:
        lines.append(f"{'✅' if p['net_pct'] > 0 else '❌'} {p['side']} {html.escape(_short(p['ticker']))} "
                     f"{p['net_pct']:+.2f}% ({REASON_TEXT.get(p['reason'], p['reason'])})")
    lines.append(f"Summed: {sum(p['net_pct'] for p in closed):+.2f}%")
    return "\n".join(lines)


# ---------------------------------------------------------------- back-test on the archive
def verdict_frame(f: pd.DataFrame, trend_up: pd.Series | None, vcfg: dict | None = None,
                  market_up: pd.Series | None = None, bar_min: int = 5) -> pd.DataFrame:
    """Vectorised src.verdict.decide() for every bar of an intraday_features() frame, without the
    model vote. trend_up: daily EMA20>EMA50 per row (bool/NaN), from completed daily bars only.
    Returns action (BUY/SELL/AVOID), score, stop and target per row."""
    from .verdict import DEFAULTS as VD
    c = {**VD, **(vcfg or {})}
    px = f["Close"]

    def v(cond: pd.Series, valid: pd.Series) -> pd.Series:
        return np.where(valid, np.where(cond, 1, -1), 0)

    score = (v(px > f["vwap"], f["vwap"].notna())
             + v(f["ema9"] > f["ema21"], f["ema9"].notna() & f["ema21"].notna())
             + v(f["macd_hist"] > 0, f["macd_hist"].notna() & (f["macd_hist"] != 0)))
    tu = trend_up.reindex(f.index) if trend_up is not None else None
    if tu is not None:
        score = score + np.where(tu.isna(), 0, np.where(tu.fillna(False).astype(bool), 1, -1))
    need = int(c["min_score"])
    act = np.where(score >= need, "BUY", np.where(score <= -need, "SELL", "AVOID")).astype(object)
    if c.get("require_trend_align", True) and tu is not None:
        act[(act == "BUY") & (tu == False).fillna(False).to_numpy()] = "AVOID"   # noqa: E712
        act[(act == "SELL") & (tu == True).fillna(False).to_numpy()] = "AVOID"   # noqa: E712
    if c.get("require_market_align", True) and market_up is not None:
        mu = market_up.reindex(f.index)
        act[(act == "BUY") & (mu == False).fillna(False).to_numpy()] = "AVOID"   # noqa: E712
        act[(act == "SELL") & (mu == True).fillna(False).to_numpy()] = "AVOID"   # noqa: E712
    rsi, vr = f["rsi"], f["vol_ratio"]
    act[(act == "BUY") & (rsi >= 75).values] = "AVOID"
    act[(act == "SELL") & (rsi <= 25).values] = "AVOID"
    act[(act != "AVOID") & (vr < float(c["min_vol_ratio"])).fillna(False).values] = "AVOID"
    hh, mm = (int(x) for x in str(c["no_new_trades_after"]).split(":"))
    late = (f.index.hour * 60 + f.index.minute + bar_min) >= hh * 60 + mm  # bar close time
    act[(act != "AVOID") & late] = "AVOID"
    risk = np.maximum(c["stop_atr_mult"] * f["atr"], px * float(c["min_stop_pct"]) / 100)
    rr = c["target_atr_mult"] / c["stop_atr_mult"]
    return pd.DataFrame({"action": act, "score": score, "risk": risk, "reward": risk * rr}, index=f.index)


def simulate(f: pd.DataFrame, vf: pd.DataFrame, s: dict, cost: float, ticker: str = "",
             bar_min: int = 5) -> list[dict]:
    """Replays one stock. A signal at bar t's close enters at bar t+1's open; stops and targets fill
    at their level (stop first when one bar touches both, gaps fill at the open); a reversal exits
    at the signal bar's close; anything open is squared off at the close of the bar ending at
    square_off_at. Only one position at a time per stock."""
    start = _hhmm(s["start_after"], "09:30")
    cutoff = _hhmm(s["no_new_after"], "14:45")
    sq = _hhmm(s["square_off_at"], "15:15")
    trades = []
    o, h, l, c = (f[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    acts, risks, rewards = vf["action"].to_numpy(), vf["risk"].to_numpy(float), vf["reward"].to_numpy(float)
    idx = f.index
    days = pd.Index(idx.date)
    end_min = (idx.hour * 60 + idx.minute + bar_min).to_numpy()  # minute each bar closes
    sq_min, st_min, cut_min = sq.hour * 60 + sq.minute, start.hour * 60 + start.minute, cutoff.hour * 60 + cutoff.minute
    pos, pending, prev_act, prev_day = None, None, None, None

    def close(i, px, reason, when):
        nonlocal pos
        g = gross_pct(pos["side"], pos["entry"], px)
        trades.append({"session": str(days[i]), "ticker": ticker, "side": pos["side"],
                       "entry_time": pos["entry_time"], "entry": pos["entry"], "exit_time": when,
                       "exit": px, "reason": reason, "gross_pct": g, "net_pct": g - cost})
        pos = None

    for i in range(len(f)):
        d = days[i]
        first_bar = d != prev_day
        if first_bar:
            if pos is not None:  # data gap at the end of the previous day: close at its last bar
                close(i - 1, c[i - 1], "squareoff", idx[i - 1])
            pending, prev_act, prev_day = None, None, d
        if pending is not None and pos is None:  # enter at this bar's open
            sgn = 1 if pending["side"] == "long" else -1
            e = o[i]
            pos = {"side": pending["side"], "entry": e, "entry_time": idx[i],
                   "stop": e - sgn * pending["risk"], "target": e + sgn * pending["reward"]}
            pending = None
        if pos is not None:
            sgn = 1 if pos["side"] == "long" else -1
            # Gap through a level at the open fills at the open, not the level.
            if (sgn * (o[i] - pos["stop"])) <= 0:
                close(i, o[i], "stop", idx[i])
            elif (sgn * (o[i] - pos["target"])) >= 0:
                close(i, o[i], "target", idx[i])
            else:
                hit = level_hit(pos, l[i], h[i])
                if hit:
                    close(i, hit[1], hit[0], idx[i])
        act = acts[i]
        if pos is not None:
            if s.get("exit_on_reverse", True) and act == ("SELL" if pos["side"] == "long" else "BUY"):
                close(i, c[i], "reverse", idx[i])
            elif end_min[i] >= sq_min:
                close(i, c[i], "squareoff", idx[i])
        # As live: every bar records the verdict; the day's first bar is never a fresh signal.
        fresh = not first_bar and act != prev_act
        prev_act = act
        if st_min <= end_min[i] < min(cut_min, sq_min):
            if fresh and pos is None and pending is None and act in ("BUY", "SELL") and np.isfinite(risks[i]):
                side = "long" if act == "BUY" else "short"
                if s.get(side, True) and i + 1 < len(f) and days[i + 1] == d:
                    pending = {"side": side, "risk": risks[i], "reward": rewards[i]}
    if pos is not None:
        close(len(f) - 1, c[-1], "close", idx[-1])
    return trades


def apply_portfolio_rules(trades: list[dict], s: dict) -> tuple[list[dict], dict]:
    """Takes every stock's simulated trades and keeps the ones the live engine could have taken,
    in entry-time order, under the same limits (blocked()). A trade counts as open from its entry
    until strictly after its exit. Returns (kept trades, {limit: trades skipped}).
    Approximation: a skipped trade still kept its stock busy in simulate(), so a later signal on
    that stock during the skipped trade's lifetime is not replayed."""
    kept, skipped = [], {}
    order = sorted(trades, key=lambda t: (pd.Timestamp(t["entry_time"]), str(t.get("ticker", ""))))
    by_day: dict[str, list[dict]] = {}
    for t in order:
        by_day.setdefault(str(t["session"]), []).append(t)
    for day in sorted(by_day):
        live_: list[dict] = []
        done: list[dict] = []
        for t in by_day[day]:
            at = pd.Timestamp(t["entry_time"])
            still = []
            for x in live_:
                (done if pd.Timestamp(x["exit_time"]) < at else still).append(x)
            live_ = still
            why = blocked(t["side"], [x["side"] for x in live_], [float(x["net_pct"]) for x in done],
                          [x["reason"] for x in done], len(live_) + len(done), s)
            if why:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            live_.append(t)
            kept.append(t)
    return kept, skipped


def _daily_trend_by_bar(daily: pd.DataFrame | None, index: pd.DatetimeIndex) -> pd.Series | None:
    """Each intraday bar gets the EMA20>EMA50 state of the PREVIOUS completed daily bar."""
    if daily is None or len(daily) < 60:
        return None
    cl = daily["Close"]
    up = (cl.ewm(span=20, adjust=False).mean() > cl.ewm(span=50, adjust=False).mean()).shift(1)
    up.index = pd.Index([pd.Timestamp(x).date() for x in up.index])
    up = up[~up.index.duplicated(keep="last")]
    return pd.Series(pd.Index(index.date).map(up).values, index=index)


def backtest(cfg: dict, tickers: list[str] | None = None, sessions: int | None = None) -> dict:
    """Replays the trade rules over the local 5-minute archive. Changes nothing."""
    from .data import get_daily, get_intraday_history, interval_minutes
    from .features import intraday_features
    s = settings(cfg)
    cost = cost_pct(cfg)
    tickers = tickers or list(cfg["watchlist"])
    idx = cfg.get("market_index", "^NSEI")
    interval = cfg["history"]["intraday_interval"]
    bar_min = interval_minutes(interval)
    sessions = int(sessions or cfg["history"]["intraday_days"])
    intra = get_intraday_history(tickers + [idx], interval, sessions)
    mkt_df = intra.pop(idx, None)
    mkt_up = None
    if mkt_df is not None and len(mkt_df) >= 30:
        mf = intraday_features(mkt_df)
        mkt_up = (mf["Close"] > mf["vwap"]).where(mf["vwap"].notna())
    daily = get_daily(tickers, years=2)
    candidates = []
    for t, df in intra.items():
        if df is None or len(df) < 200:
            continue
        f = intraday_features(df)
        vf = verdict_frame(f, _daily_trend_by_bar(daily.get(t), f.index), cfg.get("verdict"),
                           market_up=mkt_up, bar_min=bar_min)
        candidates += simulate(f, vf, s, cost, t, bar_min=bar_min)
    trades, skipped = apply_portfolio_rules(candidates, s)
    if not trades:
        return {"trades": 0, "candidates": len(candidates), "skipped": skipped}
    tr = pd.DataFrame(trades)
    tr["session"] = tr["session"].astype(str)
    out = stats(tr)
    sess = sorted(tr["session"].unique())
    # Stability: first vs second half of the period, and per calendar month.
    half = sess[len(sess) // 2]
    out["first_half_avg_net_pct"] = float(tr[tr["session"] < half]["net_pct"].mean())
    out["second_half_avg_net_pct"] = float(tr[tr["session"] >= half]["net_pct"].mean())
    month = tr["session"].str[:7]
    out["by_month"] = {m: round(float(v), 4) for m, v in tr.groupby(month)["net_pct"].mean().items()}
    out["avg_gross_pct"] = float(tr["gross_pct"].mean())
    out["cost_pct"] = cost
    out["stocks"] = int(tr["ticker"].nunique())
    out["candidates"] = len(candidates)
    out["skipped"] = skipped
    daily_net = tr.groupby("session")["net_pct"].sum()
    out["worst_day_net_pct"] = float(daily_net.min())
    out["positive_days"] = float((daily_net > 0).mean())
    return out


RULE_KEYS = ("long", "short", "max_open", "max_same_side", "max_trades_per_day", "max_daily_loss_pct",
             "max_stops_per_day", "start_after", "no_new_after", "square_off_at", "exit_on_reverse")


def save_backtest(res: dict, cfg: dict, tickers: int, now: datetime | None = None) -> dict | None:
    """Appends this run to BACKTEST_FILE (last BACKTEST_KEEP runs) and returns the previous run, if any."""
    s = settings(cfg)
    run = {"at": (now or datetime.now(IST)).isoformat(timespec="seconds"), "tickers": int(tickers),
           "rules": {k: s.get(k) for k in RULE_KEYS}, "verdict": dict(cfg.get("verdict") or {}),
           "costs": cost_breakdown(cfg), "result": res}
    runs = (read_json(BACKTEST_FILE) or {}).get("runs", [])
    prev = runs[-1] if runs else None
    runs = (runs + [run])[-BACKTEST_KEEP:]
    try:
        atomic_write_json(BACKTEST_FILE, {"runs": runs}, indent=1)
    except OSError as e:
        log.error("Could not save %s: %s", BACKTEST_FILE.name, e)
    return prev


def format_backtest(r: dict, prev: dict | None = None) -> str:
    if not r.get("trades"):
        if r.get("candidates"):
            return f"Back-test: {r['candidates']} signals, all skipped by the limits: {r.get('skipped')}."
        return "Back-test: no trades (is the 5-minute archive empty? run `python app.py train` once)."
    lines = [f"Intraday rules back-test: {r['first']} to {r['last']}, {r['stocks']} stocks, {r['sessions']} sessions",
             f"  {r['trades']} trades · {r['avg_gross_pct']:+.3f}% gross, {r['avg_net_pct']:+.3f}% per trade after "
             f"{r['cost_pct']:.2f}% costs · {r['win_rate'] * 100:.0f}% winners",
             f"  first half {r['first_half_avg_net_pct']:+.3f}% · second half {r['second_half_avg_net_pct']:+.3f}%"]
    for side, v in r["by_side"].items():
        lines.append(f"  {side:<5}: {v['trades']} trades, {v['avg_net_pct']:+.3f}% per trade, "
                     f"{v['win_rate'] * 100:.0f}% winners")
    lines.append("  exits: " + ", ".join(f"{REASON_TEXT.get(k, k)} {v['trades']} ({v['avg_net_pct']:+.3f}%)"
                                         for k, v in r["by_reason"].items()))
    pos = sum(1 for v in r["by_month"].values() if v > 0)
    lines.append(f"  months with a positive average: {pos}/{len(r['by_month'])}")
    if "worst_day_net_pct" in r:
        lines.append(f"  days with a positive sum: {r['positive_days'] * 100:.0f}% · worst day "
                     f"{r['worst_day_net_pct']:+.2f}% summed")
    if r.get("candidates") is not None:
        sk = ", ".join(f"{BLOCK_TEXT.get(k, k)} {v}" for k, v in sorted(r.get("skipped", {}).items())) or "none"
        lines.append(f"  limits: {r['trades']} of {r['candidates']} signals taken · skipped: {sk}")
    if prev and (prev.get("result") or {}).get("trades"):
        p = prev["result"]
        lines.append(f"  vs previous run ({prev['at'][:16]}): {p['trades']} trades, {p['avg_net_pct']:+.3f}% "
                     f"per trade after {p.get('cost_pct', 0):.2f}% costs -> now {r['trades']} trades, "
                     f"{r['avg_net_pct']:+.3f}% after {r['cost_pct']:.2f}%")
    lines.append("  (no model vote or veto: the model was trained on these bars.)")
    return "\n".join(lines)
