"""Pre-market brief and end-of-day summary (Telegram HTML)."""
from __future__ import annotations

import pandas as pd

from . import tracking
from .indicators import ema, rsi


def _short(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "")


def _completed(df: pd.DataFrame | None, today) -> pd.DataFrame | None:
    if df is None or df.empty:
        return df
    return df[df.index.date < today]


def _movers(chg: dict[str, float], n: int = 3) -> list[str]:
    s = pd.Series(chg).dropna().sort_values(ascending=False)
    if s.empty:
        return []
    up = ", ".join(f"{_short(t)} {v:+.1f}%" for t, v in s.head(n).items() if v > 0)
    down = ", ".join(f"{_short(t)} {v:+.1f}%" for t, v in s.tail(n)[::-1].items() if v < 0)
    out = []
    if up:
        out.append(f"🟢 {up}")
    if down:
        out.append(f"🔴 {down}")
    return out


def _track_line(last_sessions: int = 20) -> str:
    st = tracking.stats(last_sessions=last_sessions)
    if not st.get("trades"):
        return ""
    return (f"📒 Picks track record (last {st['sessions']} sessions, {st['trades']} trades): "
            f"win rate {st['win_rate'] * 100:.0f}%, avg {st['avg_net_pct']:+.2f}% net, "
            f"total {st['cum_net_pct']:+.1f}%")


def premarket_brief(cfg: dict, daily: dict, mkt: pd.DataFrame | None, now) -> str:
    today = now.date()
    lines = [f"☀️ <b>Pre-market brief — {now:%a %d %b %Y}</b>"]
    m = _completed(mkt, today)
    if m is not None and len(m) > 60:
        c = m["Close"]
        trend = []
        for n in (20, 50):
            trend.append(f"{'above' if c.iloc[-1] > ema(c, n).iloc[-1] else 'below'} EMA{n}")
        lines.append(f"\n<b>NIFTY 50</b> {c.iloc[-1]:,.0f} · 1d {(c.iloc[-1] / c.iloc[-2] - 1) * 100:+.2f}% · "
                     f"5d {(c.iloc[-1] / c.iloc[-6] - 1) * 100:+.2f}% · {', '.join(trend)}")

    chg, hot, cold, last_close = {}, [], [], {}
    for t, df in daily.items():
        d = _completed(df, today)
        if d is None or len(d) < 20:
            continue
        c = d["Close"]
        last_close[t] = float(c.iloc[-1])
        chg[t] = (c.iloc[-1] / c.iloc[-2] - 1) * 100
        r = float(rsi(c).iloc[-1])
        if r >= 70:
            hot.append(f"{_short(t)} {r:.0f}")
        elif r <= 30:
            cold.append(f"{_short(t)} {r:.0f}")
    mv = _movers(chg)
    if mv:
        lines.append("\n<b>Last session's movers</b>")
        lines += mv
    if hot or cold:
        lines.append("\n<b>Daily RSI extremes</b>")
        if hot:
            lines.append(f"Overbought: {', '.join(hot)}")
        if cold:
            lines.append(f"Oversold: {', '.join(cold)}")

    near = []
    for lv in (cfg["signals"]["price_levels"].get("levels") or []):
        px = last_close.get(lv.get("ticker"))
        if not px:
            continue
        for side in ("above", "below"):
            if side in lv and abs(lv[side] / px - 1) <= 0.02:
                near.append(f"{_short(lv['ticker'])} {side} ₹{lv[side]:,} (last ₹{px:,.2f}, "
                            f"{(lv[side] / px - 1) * 100:+.1f}%)")
    if near:
        lines.append("\n<b>Your levels within 2%</b>")
        lines += near

    tl = _track_line()
    if tl:
        lines.append(f"\n{tl}")
    dp = cfg["daily_picks"]
    if dp.get("enabled"):
        lines.append(f"\nPicks arrive at {dp['send_at']} IST.")
    return "\n".join(lines)


def eod_summary(cfg: dict, daily: dict, mkt: pd.DataFrame | None, intra: dict, idx: str,
                n_alerts: int, pick_rows: list[dict], next_open_dt, trades_text: str = "") -> str:
    """intra must contain today's 5-minute bars for the watchlist (and ideally the index)."""
    now_day = next((df.index[-1].date() for df in intra.values() if df is not None and not df.empty), None)
    label = f" — {pd.Timestamp(now_day):%a %d %b}" if now_day else ""
    lines = [f"🔔 <b>Market closed{label}</b>"]

    def day_chg(t, prev_df):
        df = intra.get(t)
        p = _completed(prev_df, now_day) if now_day else None
        if df is None or df.empty or p is None or p.empty:
            return None
        today_bars = df[df.index.date == now_day]
        if today_bars.empty:
            return None
        return (float(today_bars["Close"].iloc[-1]) / float(p["Close"].iloc[-1]) - 1) * 100

    nifty = day_chg(idx, mkt)
    if nifty is not None:
        lines.append(f"NIFTY 50 {nifty:+.2f}%")
    chg = {t: day_chg(t, df) for t, df in daily.items()}
    mv = _movers({k: v for k, v in chg.items() if v is not None})
    if mv:
        lines.append("\n<b>Watchlist movers</b>")
        lines += mv
    lines.append(f"\n{n_alerts} alert{'s' if n_alerts != 1 else ''} sent today.")
    if trades_text:
        lines.append("\n" + trades_text)
    ps = tracking.format_session(pick_rows)
    if ps:
        lines.append(f"\n{ps}")
    tl = _track_line()
    if tl:
        lines.append(f"\n{tl}")
    lines.append(f"\nBack at {next_open_dt:%a %d %b, %H:%M} IST.")
    return "\n".join(lines)
