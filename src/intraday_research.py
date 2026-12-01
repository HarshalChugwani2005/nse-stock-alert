"""Intraday setup research: which entry signals have an edge on the 5-minute archive?

`python app.py research --intraday` (add --universe for the NIFTY 200) replays several well-known
intraday setups, plus the app's current verdict rules and a plain "buy at 09:30" baseline, on the
same bars with the same fills and costs, and ranks them.

Setups (each long and short, signal at a bar's close, entry at the next bar's open):
  verdict           the current trade rules (src/trader.py), for comparison
  long 09:30        buy every stock at 09:30: the market's own drift, the bar to beat
  ORB 15m / 30m     first close beyond the opening range (first 15 / 30 minutes), before 12:00
  gap and go        gap of 1%+ that keeps going in the first 15 minutes: follow it (at 09:30)
  gap fade          gap of 1%+ that reverses in the first 15 minutes: trade the reversal
  rel. strength     at 10:15, 1%+ ahead of (behind) the NIFTY since the open and above (below) VWAP
  volume spike      a bar with 3x normal volume moving 1+ ATR: follow it / fade it
  VWAP pullback     uptrend (EMA9 > EMA21, 6 bars above VWAP) dips to VWAP and closes back above

Exits: "ATR" = the verdict's stop and target (1.5 / 2.5 ATR, stop at least 0.5%); "60m" = the same
stop, no target, out at the close of the 12th bar. Everything is squared off at square_off_at.

How a setup is judged: sessions are split into four equal periods in time. Setups are ranked on
P1-P3; P4 is never used for ranking, only to confirm. The t-statistic is over daily average net
returns (trades on the same day are not independent). Nothing here is fitted, but testing ~17
variants means one can reach t = 2 by luck: call a setup promising only if P1-P3 is clearly positive
(t >= 2) AND P4 is positive after costs too. One position per stock at a time; the portfolio
limits (max_open etc.) are not applied here, so judge the edge per trade, then run `backtest`.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .market import IST

log = logging.getLogger(__name__)
RESULTS_FILE = DATA_DIR / "research_intraday.json"
PERIODS = 4
GAP_PCT = 1.0          # gap setups: |open / previous close - 1| >= 1%
REL_PCT = 1.0          # relative strength: 1% ahead of / behind the NIFTY
SPIKE_VOL, SPIKE_ATR = 3.0, 1.0
HOLD_BARS = 12         # "60m" exit on 5-minute bars


# ---------------------------------------------------------------- fills
def run_events(f: pd.DataFrame, sig: np.ndarray, risk: np.ndarray, reward: np.ndarray, cost: float,
               sq_min: int, hold_bars: int | None = None, ticker: str = "", bar_min: int = 5) -> list[dict]:
    """Fills signals the way trader.simulate() does: a signal (+1 long / -1 short) at bar i's close
    enters at bar i+1's open (same day only); a bar opening through the stop or target fills at the
    open; otherwise a bar touching the stop (checked first) or target fills at that level; after
    hold_bars bars the trade exits at that bar's close; the bar ending at sq_min (minutes after
    midnight) squares off at its close. One position at a time: signals while in a trade are skipped."""
    o, h, l, c = (f[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    idx = f.index
    day = pd.factorize(pd.Index(idx.date))[0]
    end_min = (idx.hour * 60 + idx.minute + bar_min).to_numpy()
    n, trades, free = len(f), [], 0
    for i in np.flatnonzero(sig):
        if i < free or i + 1 >= n or day[i + 1] != day[i]:
            continue
        r = risk[i]
        if not np.isfinite(r) or r <= 0:
            continue
        side, j = int(np.sign(sig[i])), i + 1
        e = o[j]
        stop, tgt = e - side * r, e + side * reward[i]
        k, px, why = j, None, None
        while k < n and day[k] == day[j]:
            if side * (o[k] - stop) <= 0:
                px, why = o[k], "stop"
            elif np.isfinite(tgt) and side * (o[k] - tgt) >= 0:
                px, why = o[k], "target"
            elif (l[k] <= stop) if side > 0 else (h[k] >= stop):
                px, why = stop, "stop"
            elif np.isfinite(tgt) and ((h[k] >= tgt) if side > 0 else (l[k] <= tgt)):
                px, why = tgt, "target"
            elif hold_bars and k - j + 1 >= hold_bars:
                px, why = c[k], "time"
            elif end_min[k] >= sq_min:
                px, why = c[k], "squareoff"
            if why:
                break
            k += 1
        if why is None:  # the day's data ended first
            k -= 1
            px, why = c[k], "squareoff"
        g = (px / e - 1) * 100 * side
        trades.append({"session": str(idx[i].date()), "ticker": ticker, "side": "long" if side > 0 else "short",
                       "entry_time": idx[j], "exit_time": idx[k], "entry": e, "exit": px, "reason": why,
                       "gross_pct": g, "net_pct": g - cost})
        free = k  # a signal on the exit bar may enter at the next open, as in simulate()
    return trades


# ---------------------------------------------------------------- signals
def _day_parts(f: pd.DataFrame, bar_min: int = 5):
    day = pd.Index(f.index.date)
    bar_no = pd.Series(1, index=f.index).groupby(day).cumsum().to_numpy() - 1
    end_min = (f.index.hour * 60 + f.index.minute + bar_min).to_numpy()  # each bar's close, minutes
    return day, bar_no, end_min


def _first_per_day(cond: np.ndarray, day) -> np.ndarray:
    s = pd.Series(cond.astype(int))
    return cond & (s.groupby(np.asarray(day)).cumsum().to_numpy() == 1)


def signals(f: pd.DataFrame, start_min: int, cut_min: int, bar_min: int = 5) -> dict[str, np.ndarray]:
    """{setup name: +1 / -1 / 0 per bar} for an intraday_features() frame (with market columns)."""
    day, bar_no, end_min = _day_parts(f, bar_min=bar_min)
    c, o, v = f["Close"].to_numpy(float), f["Open"].to_numpy(float), f["vol_ratio"].to_numpy(float)
    atr, vwap = f["atr"].to_numpy(float), f["vwap"].to_numpy(float)
    win = (end_min >= start_min) & (end_min <= cut_min)
    out: dict[str, np.ndarray] = {}

    def both(up, dn):
        return np.where(up, 1, np.where(dn, -1, 0))

    out["long 09:30"] = np.where(end_min == 9 * 60 + 30, 1, 0)

    for mins in (15, 30):
        nb = mins // 5
        in_or = pd.Series(bar_no < nb, index=f.index)
        orh = f["High"].where(in_or).groupby(day).transform("max").to_numpy(float)
        orl = f["Low"].where(in_or).groupby(day).transform("min").to_numpy(float)
        ok = win & (bar_no >= nb) & (end_min <= 12 * 60)
        up, dn = ok & (c > orh), ok & (c < orl)
        first = _first_per_day(up | dn, day)
        out[f"ORB {mins}m"] = both(first & up, first & dn)

    gap = f["gap_pct"].to_numpy(float) * 100
    at930 = end_min == 9 * 60 + 30
    first15 = f["day_ret"].to_numpy(float)
    out["gap and go"] = both(at930 & (gap >= GAP_PCT) & (first15 > 0), at930 & (gap <= -GAP_PCT) & (first15 < 0))
    out["gap fade"] = both(at930 & (gap <= -GAP_PCT) & (first15 > 0), at930 & (gap >= GAP_PCT) & (first15 < 0))

    rel = (f["day_ret"] - f["mkt_day_ret"]).to_numpy(float) * 100
    at1015 = end_min == 10 * 60 + 15
    out["rel. strength"] = both(at1015 & (rel >= REL_PCT) & (c > vwap), at1015 & (rel <= -REL_PCT) & (c < vwap))

    move = (c - o) / np.where(atr > 0, atr, np.nan)
    spike = win & (v >= SPIKE_VOL)
    out["volume spike follow"] = both(spike & (move >= SPIKE_ATR), spike & (move <= -SPIKE_ATR))
    out["volume spike fade"] = -out["volume spike follow"]

    e9, e21 = f["ema9"].to_numpy(float), f["ema21"].to_numpy(float)
    above = pd.Series(c > vwap, index=f.index).groupby(day)
    below = pd.Series(c < vwap, index=f.index).groupby(day)
    all_above = above.transform(lambda s: s.shift(1).rolling(6).sum() == 6).to_numpy(bool)
    all_below = below.transform(lambda s: s.shift(1).rolling(6).sum() == 6).to_numpy(bool)
    lo, hi = f["Low"].to_numpy(float), f["High"].to_numpy(float)
    out["VWAP pullback"] = both(win & (e9 > e21) & all_above & (lo <= vwap) & (c > vwap),
                                win & (e9 < e21) & all_below & (hi >= vwap) & (c < vwap))
    return {k: np.where(np.isnan(atr), 0, s) for k, s in out.items()}


# ---------------------------------------------------------------- scoring
def _block(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return {"trades": 0}
    daily = tr.groupby("session")["net_pct"].mean()
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else float("nan")
    t = float(daily.mean() / sd * np.sqrt(len(daily))) if sd and np.isfinite(sd) and sd > 0 else float("nan")
    return {"trades": int(len(tr)), "days": int(len(daily)), "gross_pct": round(float(tr["gross_pct"].mean()), 4),
            "net_pct": round(float(tr["net_pct"].mean()), 4), "win_rate": round(float((tr["net_pct"] > 0).mean()), 3),
            "t_daily": round(t, 2) if np.isfinite(t) else None}


def score(trades: pd.DataFrame, sessions: list[str]) -> dict:
    """Overall, P1-P3 ("select") and P4 ("confirm") stats, plus net % per trade in each period."""
    bounds = np.array_split(np.array(sorted(sessions)), PERIODS)
    period_of = {s: k for k, chunk in enumerate(bounds) for s in chunk}
    tr = trades.assign(period=trades["session"].map(period_of))
    by_period = []
    for k in range(PERIODS):
        part = tr.loc[tr["period"] == k, "net_pct"]
        by_period.append(round(float(part.mean()), 4) if len(part) else None)
    sel, conf = _block(tr[tr["period"] < PERIODS - 1]), _block(tr[tr["period"] == PERIODS - 1])
    promising = bool(sel.get("trades") and (sel.get("t_daily") or 0) >= 2 and sel["net_pct"] > 0
                     and conf.get("trades") and conf["net_pct"] > 0)
    return {"all": _block(tr), "select": sel, "confirm": conf, "by_period_net_pct": by_period,
            "promising": promising}


def run(cfg: dict, tickers: list[str] | None = None, sessions: int | None = None, save: bool = True) -> dict:
    """Replays every setup on the local 5-minute archive. Changes nothing but RESULTS_FILE."""
    from . import trader
    from .data import get_daily, get_intraday_history, interval_minutes
    from .features import intraday_features
    from .verdict import DEFAULTS as VD

    t0 = time.time()
    s = trader.settings(cfg)
    cost = trader.cost_pct(cfg)
    vc = {**VD, **(cfg.get("verdict") or {})}
    rr = float(vc["target_atr_mult"]) / float(vc["stop_atr_mult"])
    tickers = tickers or list(cfg["watchlist"])
    idx_t = cfg.get("market_index", "^NSEI")
    interval = cfg["history"]["intraday_interval"]
    bar_min = interval_minutes(interval)
    hold_bars = max(1, 60 // bar_min)
    sessions = int(sessions or cfg["history"]["intraday_days"])
    intra = get_intraday_history(tickers + [idx_t], interval, sessions)
    mkt = intra.pop(idx_t, None)
    daily = get_daily(tickers, years=2)
    sq = trader._hhmm(s["square_off_at"], "15:15")
    cut = trader._hhmm(s["no_new_after"], "14:45")
    sq_min, cut_min = sq.hour * 60 + sq.minute, cut.hour * 60 + cut.minute
    start_min = 9 * 60 + 25  # signals from the 09:20 bar's close: the setups decide their own times

    found: dict[str, list[dict]] = {}
    all_sessions: set[str] = set()
    for t, df in intra.items():
        if df is None or len(df) < 200:
            continue
        f = intraday_features(df, mkt)
        all_sessions.update(str(d) for d in pd.Index(f.index.date).unique())
        px = f["Close"].to_numpy(float)
        risk = np.maximum(float(vc["stop_atr_mult"]) * f["atr"].to_numpy(float), px * float(vc["min_stop_pct"]) / 100)
        reward = risk * rr
        no_target = np.full_like(risk, np.inf)
        for name, sig in signals(f, start_min, cut_min, bar_min=bar_min).items():
            found.setdefault(f"{name}, ATR", []).extend(
                run_events(f, sig, risk, reward, cost, sq_min, None, t, bar_min=bar_min))
            found.setdefault(f"{name}, 60m", []).extend(
                run_events(f, sig, risk, no_target, cost, sq_min, hold_bars, t, bar_min=bar_min))
        vf = trader.verdict_frame(f, trader._daily_trend_by_bar(daily.get(t), f.index),
                                  cfg.get("verdict"), bar_min=bar_min)
        found.setdefault("verdict (current rules), ATR", []).extend(
            trader.simulate(f, vf, s, cost, t, bar_min=bar_min))

    sess = sorted(all_sessions)
    rows = []
    for name, tr in found.items():
        if not tr:
            continue
        df = pd.DataFrame(tr)
        df["session"] = df["session"].astype(str)
        rows.append({"setup": name, **score(df, sess),
                     "long_net_pct": round(float(df.loc[df["side"] == "long", "net_pct"].mean()), 4)
                     if (df["side"] == "long").any() else None,
                     "short_net_pct": round(float(df.loc[df["side"] == "short", "net_pct"].mean()), 4)
                     if (df["side"] == "short").any() else None})
    rows.sort(key=lambda r: r["select"].get("net_pct", -99), reverse=True)
    res = {"generated_at": datetime.now(IST).isoformat(timespec="seconds"), "stocks": len(intra),
           "sessions": len(sess), "span": f"{sess[0]} to {sess[-1]}" if sess else "",
           "cost_pct": round(cost, 4), "periods": [f"{c[0]} to {c[-1]}" for c in np.array_split(np.array(sess), PERIODS)
                                                  if len(c)] if sess else [],
           "seconds": round(time.time() - t0), "ranked": rows}
    if save:
        try:
            RESULTS_FILE.write_text(json.dumps(res, indent=1, default=str))
        except OSError as e:
            log.error("Could not save %s: %s", RESULTS_FILE.name, e)
    return res


def format_results(res: dict) -> str:
    if not res.get("ranked"):
        return "Intraday research: no trades (is the 5-minute archive empty? run `python app.py train` once)."
    def f(x, spec="+.3f"):
        return "   n/a" if x is None else format(x, spec)
    lines = [f"Intraday setups, {res['span']} ({res['sessions']} sessions, {res['stocks']} stocks), "
             f"after {res['cost_pct']:.2f}% round-trip costs.",
             "Ranked on P1-P3 net % per trade. P4 = latest quarter, never used to rank. "
             "t = t-statistic of the daily average (>= 2 needed).",
             "",
             f"{'setup':<34}{'trades':>7}{'gross':>8}{'net':>8}{'win':>5}{'t':>6} | {'P4 net':>7}{'P4 n':>6} | "
             f"{'long':>7}{'short':>7} | net per period"]
    for r in res["ranked"]:
        s, c = r["select"], r["confirm"]
        flag = "  <- promising" if r["promising"] else ""
        lines.append(f"{r['setup'][:33]:<34}{s.get('trades', 0):>7}{f(s.get('gross_pct')):>8}{f(s.get('net_pct')):>8}"
                     f"{(s.get('win_rate') or 0) * 100:>4.0f}%{f(s.get('t_daily'), '.1f'):>6} | "
                     f"{f(c.get('net_pct')):>7}{c.get('trades', 0):>6} | "
                     f"{f(r['long_net_pct']):>7}{f(r['short_net_pct']):>7} | "
                     + " ".join(f(x, '+.2f') for x in r["by_period_net_pct"]) + flag)
    good = [r["setup"] for r in res["ranked"] if r["promising"]]
    lines.append("")
    lines.append("Promising (t >= 2 on P1-P3, positive after costs in P1-P3 and P4): "
                 + (", ".join(good) if good else "none."))
    lines.append("With ~17 variants tested, one can pass by luck: confirm on more stocks (--universe) and in "
                 "paper trading before trusting it.")
    return "\n".join(lines)
