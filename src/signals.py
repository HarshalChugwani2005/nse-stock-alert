"""Turns the latest completed bars into alert signals.

Each signal is a dict: ticker, kind, direction (up/down/info), price, message, key.
`key` drives cooldown de-duplication in AlertManager; `once_per_day` signals are
sent at most once per key per day regardless of the cooldown.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Signals that are meaningful on their own and bypass confluence.
STANDALONE_KINDS = {"level", "day_move"}


def _crossed_up(a_prev, a_now, b_prev, b_now) -> bool:
    return a_prev <= b_prev and a_now > b_now


def _crossed_down(a_prev, a_now, b_prev, b_now) -> bool:
    return a_prev >= b_prev and a_now < b_now


def _sig(t, kind, direction, price, msg, key_extra="", once_per_day=False):
    return {"ticker": t, "kind": kind, "direction": direction, "price": float(price),
            "message": msg, "key": f"{t}|{kind}|{direction}|{key_extra}", "once_per_day": once_per_day}


def technical(t: str, f: pd.DataFrame, cfg: dict, tf: str = "5m") -> list[dict]:
    if len(f) < 30:
        return []
    p, n = f.iloc[-2], f.iloc[-1]
    price, out = n["Close"], []
    if cfg.get("rsi_cross", True):
        hi, lo = cfg["rsi_overbought"], cfg["rsi_oversold"]
        if p["rsi"] < hi <= n["rsi"]:
            out.append(_sig(t, "rsi", "down", price, f"RSI(14, {tf}) crossed above {hi} → overbought ({n['rsi']:.0f})"))
        if p["rsi"] > lo >= n["rsi"]:
            out.append(_sig(t, "rsi", "up", price, f"RSI(14, {tf}) crossed below {lo} → oversold ({n['rsi']:.0f})"))
    if cfg.get("macd_cross"):
        if _crossed_up(p["macd"], n["macd"], p["macd_sig"], n["macd_sig"]):
            out.append(_sig(t, "macd", "up", price, f"MACD bullish crossover ({tf})"))
        elif _crossed_down(p["macd"], n["macd"], p["macd_sig"], n["macd_sig"]):
            out.append(_sig(t, "macd", "down", price, f"MACD bearish crossover ({tf})"))
    if cfg.get("ema_cross"):
        if _crossed_up(p["ema9"], n["ema9"], p["ema21"], n["ema21"]):
            out.append(_sig(t, "ema", "up", price, f"EMA 9 crossed above EMA 21 ({tf})"))
        elif _crossed_down(p["ema9"], n["ema9"], p["ema21"], n["ema21"]):
            out.append(_sig(t, "ema", "down", price, f"EMA 9 crossed below EMA 21 ({tf})"))
    if cfg.get("bollinger_breakout") and not np.isnan(n["bb_up"]):
        if p["Close"] <= p["bb_up"] and n["Close"] > n["bb_up"]:
            out.append(_sig(t, "bollinger", "up", price, f"Closed above upper Bollinger band ({tf})"))
        elif p["Close"] >= p["bb_lo"] and n["Close"] < n["bb_lo"]:
            out.append(_sig(t, "bollinger", "down", price, f"Closed below lower Bollinger band ({tf})"))
    if cfg.get("vwap_cross") and "vwap" in f and n.name.date() == p.name.date():
        if _crossed_up(p["Close"], n["Close"], p["vwap"], n["vwap"]):
            out.append(_sig(t, "vwap", "up", price, f"Crossed above VWAP ₹{n['vwap']:,.2f} ({tf})"))
        elif _crossed_down(p["Close"], n["Close"], p["vwap"], n["vwap"]):
            out.append(_sig(t, "vwap", "down", price, f"Crossed below VWAP ₹{n['vwap']:,.2f} ({tf})"))
    return out


def volume_moves(t: str, f: pd.DataFrame, prev_close: float | None, cfg: dict) -> list[dict]:
    """Volume spike, fast 15-min move (5-minute bars) and big day move.

    Pass prev_close=None to skip the day-move check (used when re-scanning older bars).
    """
    if len(f) < 25:
        return []
    n = f.iloc[-1]
    price, out, today = n["Close"], [], n.name.date().isoformat()
    vr = n.get("vol_ratio", np.nan)
    if not np.isnan(vr) and vr >= cfg["spike_ratio"]:
        d = "up" if n["Close"] >= n["Open"] else "down"
        out.append(_sig(t, "volume", d, price, f"Volume spike {vr:.1f}× the 20-bar average"))
    # Fast move: only when the 15-min move first reaches the threshold, not on every bar it stays there.
    c = f["Close"]
    th = cfg["move_pct_15min"] / 100
    r3 = c.iloc[-1] / c.iloc[-4] - 1
    r3_prev = c.iloc[-2] / c.iloc[-5] - 1
    if abs(r3) >= th and (abs(r3_prev) < th or np.sign(r3_prev) != np.sign(r3)):
        out.append(_sig(t, "fast_move", "up" if r3 > 0 else "down", price,
                        f"Moved {r3 * 100:+.2f}% in the last 15 min"))
    if prev_close:
        dm = price / prev_close - 1
        if abs(dm) * 100 >= cfg["day_move_pct"]:
            out.append(_sig(t, "day_move", "up" if dm > 0 else "down", price,
                            f"{'Up' if dm > 0 else 'Down'} {abs(dm) * 100:.2f}% vs yesterday's close",
                            key_extra=today, once_per_day=True))
    return out


def price_levels(t: str, price: float, prev_price: float | None, levels: list[dict], today: str) -> list[dict]:
    """Fires only on an actual cross between the previous and the current price."""
    out = []
    if prev_price is None:
        return out
    for lv in levels or []:
        if lv.get("ticker") != t:
            continue
        note = f" ({lv['note']})" if lv.get("note") else ""
        if "above" in lv and price >= lv["above"] and prev_price < lv["above"]:
            out.append(_sig(t, "level", "up", price, f"Crossed above your level ₹{lv['above']:,}{note}",
                            key_extra=f"{lv['above']}|{today}"))
        if "below" in lv and price <= lv["below"] and prev_price > lv["below"]:
            out.append(_sig(t, "level", "down", price, f"Fell below your level ₹{lv['below']:,}{note}",
                            key_extra=f"{lv['below']}|{today}"))
    return out


def ml_signal(t: str, prob: float | None, price: float, cfg: dict, model_auc: float | None) -> list[dict]:
    if prob is None or (model_auc is not None and model_auc < cfg["min_test_auc"]):
        return []
    if prob >= cfg["up_threshold"]:
        return [_sig(t, "ml", "up", price, f"Model: {prob * 100:.0f}% chance to beat the NIFTY over 30 min")]
    if prob <= cfg["down_threshold"]:
        return [_sig(t, "ml", "down", price, f"Model: {(1 - prob) * 100:.0f}% chance to lag the NIFTY over 30 min")]
    return []


def confluence(t: str, fresh: list[dict], recent: list[dict], cfg: dict) -> list[dict]:
    """Keeps only signals confirmed by other signal types in the same direction.

    fresh  – signals on the latest completed bar
    recent – signals on the previous bars inside the confluence window
    Standalone kinds (your price levels, big day moves) always pass.
    Returns the signals to send; a confirmed group becomes one 'confluence' signal.
    """
    out = [s for s in fresh if s["kind"] in STANDALONE_KINDS]
    need = int(cfg.get("min_signals", 2))
    for direction in ("up", "down"):
        now = [s for s in fresh if s["direction"] == direction and s["kind"] not in STANDALONE_KINDS]
        if not now:
            continue  # nothing new on this bar -> nothing to announce
        pool = now + [s for s in recent if s["direction"] == direction and s["kind"] not in STANDALONE_KINDS]
        by_kind: dict[str, dict] = {}
        for s in pool:  # latest bar first, so its message wins per kind
            by_kind.setdefault(s["kind"], s)
        if len(by_kind) < need:
            continue
        msgs = " · ".join(s["message"] for s in by_kind.values())
        out.append({"ticker": t, "kind": "confluence", "direction": direction, "price": now[0]["price"],
                    "message": f"{len(by_kind)} signals agree: {msgs}",
                    "key": f"{t}|confluence|{direction}|", "once_per_day": False})
    return out
