"""BUY / SELL / AVOID call for one stock, from its latest completed intraday bar.

Each factor votes +1 (bullish) or -1 (bearish); the ML model votes with weight 2
when it has a proven edge. A clear majority gives BUY or SELL, anything else is
AVOID. Some conditions veto a trade outright (overbought for a buy, oversold for a
sell, too late in the session, dead volume).

SELL means an intraday short, or "exit if you hold it" - not a delivery short.
Stop-loss and target come from the stock's own 5-minute ATR, with the stop at least
min_stop_pct away.
"""
from __future__ import annotations

import html
import math

DEFAULTS = {"enabled": True, "min_score": 3, "stop_atr_mult": 1.5, "target_atr_mult": 2.5,
            "no_new_trades_after": "14:45", "min_vol_ratio": 0.3, "min_stop_pct": 0.5,
            "require_trend_align": True, "require_market_align": True, "alert": True}

ICON = {"BUY": "🟢", "SELL": "🔴", "AVOID": "⚪"}


def _num(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def decide(bar: dict, *, p_up: float | None = None, ml_ok: bool = False, daily_trend_up: bool | None = None,
           market_up: bool | None = None, mins_since_open: float | None = None,
           cfg: dict | None = None, ml_cfg: dict | None = None) -> dict:
    """bar: latest intraday feature row (Close, vwap, ema9, ema21, macd_hist, rsi, vol_ratio, atr).
    Returns {"action", "score", "reasons", "stop", "target"}."""
    c = {**DEFAULTS, **(cfg or {})}
    ml_cfg = ml_cfg or {}
    price = _num(bar.get("Close"))
    score, reasons = 0, []

    def vote(cond: bool | None, up: str, down: str, w: int = 1):
        nonlocal score
        if cond is None:
            return
        score += w if cond else -w
        reasons.append(up if cond else down)

    vwap, e9, e21 = _num(bar.get("vwap")), _num(bar.get("ema9")), _num(bar.get("ema21"))
    hist, rsi = _num(bar.get("macd_hist")), _num(bar.get("rsi"))
    vote(None if vwap is None or price is None else price > vwap, "above VWAP", "below VWAP")
    vote(None if e9 is None or e21 is None else e9 > e21, "EMA9 > EMA21", "EMA9 < EMA21")
    vote(None if hist is None or hist == 0 else hist > 0, "MACD rising", "MACD falling")
    vote(daily_trend_up, "daily uptrend", "daily downtrend")
    if p_up is not None and ml_ok:
        if p_up >= ml_cfg.get("up_threshold", 0.62):
            vote(True, f"model {p_up * 100:.0f}% beats NIFTY", "", w=2)
        elif p_up <= ml_cfg.get("down_threshold", 0.38):
            vote(False, "", f"model {(1 - p_up) * 100:.0f}% lags NIFTY", w=2)

    need = int(c["min_score"])
    action = "BUY" if score >= need else "SELL" if score <= -need else "AVOID"
    if action == "AVOID":
        reasons.insert(0, "signals mixed")

    # Vetoes: a direction the indicators favour can still be a bad entry.
    if c.get("require_trend_align", True) and daily_trend_up is not None:
        if action == "BUY" and not daily_trend_up:
            action, reasons = "AVOID", ["against daily downtrend"] + reasons
        elif action == "SELL" and daily_trend_up:
            action, reasons = "AVOID", ["against daily uptrend"] + reasons
    if c.get("require_market_align", True) and market_up is not None:
        if action == "BUY" and not market_up:
            action, reasons = "AVOID", ["market (NIFTY) is below VWAP"] + reasons
        elif action == "SELL" and market_up:
            action, reasons = "AVOID", ["market (NIFTY) is above VWAP"] + reasons
    if action == "BUY" and rsi is not None and rsi >= 75:
        action, reasons = "AVOID", [f"overbought (RSI {rsi:.0f}), don't chase"] + reasons
    elif action == "SELL" and rsi is not None and rsi <= 25:
        action, reasons = "AVOID", [f"oversold (RSI {rsi:.0f}), don't short"] + reasons
    vr = _num(bar.get("vol_ratio"))
    if action != "AVOID" and vr is not None and vr < float(c["min_vol_ratio"]):
        action, reasons = "AVOID", [f"volume dried up ({vr:.1f}× avg)"] + reasons
    cutoff = str(c["no_new_trades_after"])
    if action != "AVOID" and mins_since_open is not None and cutoff:
        hh, mm = (int(x) for x in cutoff.split(":"))
        if mins_since_open >= (hh * 60 + mm) - (9 * 60 + 15):
            action, reasons = "AVOID", [f"too late for a new intraday trade (after {cutoff})"] + reasons

    out = {"action": action, "score": score, "reasons": reasons, "stop": None, "target": None}
    atr = _num(bar.get("atr"))
    if action != "AVOID" and price and atr:
        sgn = 1 if action == "BUY" else -1
        # 5-minute ATR can be tiny; keep the stop at least min_stop_pct away, same reward:risk.
        risk = max(c["stop_atr_mult"] * atr, price * float(c["min_stop_pct"]) / 100)
        out["stop"] = round(price - sgn * risk, 2)
        out["target"] = round(price + sgn * risk * c["target_atr_mult"] / c["stop_atr_mult"], 2)
    return out


def daily_trend_up(df) -> bool | None:
    """EMA20 above EMA50 on completed daily bars (None when there's too little history)."""
    if df is None or len(df) < 60:
        return None
    c = df["Close"]
    return bool(c.ewm(span=20, adjust=False).mean().iloc[-1] > c.ewm(span=50, adjust=False).mean().iloc[-1])


def changes(state: dict, last: dict, cfg: dict | None = None) -> list[dict]:
    """Alert signals for stocks whose verdict just turned BUY or SELL.

    state: {ticker: scan row with "verdict"}; last: {ticker: previous action}, updated in place.
    The AlertManager cooldown (key per ticker+action) stops a flip-flopping stock from repeating.
    """
    c = {**DEFAULTS, **(cfg or {})}
    out = []
    for t, row in state.items():
        v = row.get("verdict")
        if not v:
            continue
        prev, last[t] = last.get(t), v["action"]
        if not c.get("alert", True) or v["action"] == "AVOID" or v["action"] == prev:
            continue
        msg = f"<b>{v['action']} NOW</b> ({v['score']:+d})"
        if v.get("stop") is not None:
            msg += f" · SL ₹{v['stop']:,.2f} · Target ₹{v['target']:,.2f}"
        if prev == "BUY" and v["action"] == "SELL":
            msg += " · <b>was BUY: exit longs</b>"
        if v.get("reasons"):
            msg += " · " + html.escape(", ".join(v["reasons"]), quote=False)
        out.append({"ticker": t, "kind": "verdict", "direction": "up" if v["action"] == "BUY" else "down",
                    "price": float(row["price"]), "message": msg, "verdict": v,
                    "key": f"{t}|verdict|{v['action']}|", "once_per_day": False})
    return out


def one_line(v: dict | None) -> str:
    """'🟢 BUY (+4) · SL ₹… · Target ₹… · above VWAP, …' for Telegram."""
    if not v:
        return ""
    s = f"{ICON[v['action']]} <b>{v['action']}</b> ({v['score']:+d})"
    if v.get("stop") is not None:
        s += f" · SL ₹{v['stop']:,.2f} · Target ₹{v['target']:,.2f}"
    if v.get("reasons"):
        s += " · " + html.escape(", ".join(v["reasons"]), quote=False)
    return s
