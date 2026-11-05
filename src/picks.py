"""Daily intraday buy candidates.

Score = daily model's P(today closes above today's open), computed from data
up to yesterday's close, then filtered with what the first minutes of today
show (trading above VWAP, not gapping up too far) and ranked.
Entry, stop-loss and target come from the stock's own volatility (ATR).

When run outside market hours the picks are for the NEXT session: after today's
close the final daily bar for today is included, and entry/stop/target are
reference levels from the last close (re-check them at the open).
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import model as mdl
from .config import STATE_DIR
from .features import daily_features, intraday_features
from .market import CLOSE, is_market_open, is_trading_day, next_open, now_ist, session_finished_today

log = logging.getLogger(__name__)


def target_session(now):
    """The session the picks are for: today until the close, otherwise the next trading day."""
    if is_market_open(now) or (is_trading_day(now) and now.time() < CLOSE):
        return now.date()
    return next_open(now).date()


def completed_daily(df: pd.DataFrame, today) -> pd.DataFrame:
    """Drop today's still-forming daily bar so features reflect yesterday's close."""
    return df[df.index.date < today] if not df.empty else df


def compute_picks(cfg: dict, daily: dict, mkt: pd.DataFrame | None,
                  intra: dict | None = None, live_prices: dict | None = None) -> list[dict]:
    """live_prices: {ticker: last traded price} (Upstox) – used as the entry when available."""
    live_prices = live_prices or {}
    pc = cfg["daily_picks"]
    bundle, ibundle = mdl.load("daily"), mdl.load("intraday")
    if bundle is None:
        raise RuntimeError("Daily model not found. Run:  python app.py train")
    now = now_ist()
    today = now.date()
    live = is_market_open(now)
    if not live and is_trading_day(now) and now.time() > CLOSE and not session_finished_today(now):
        raise RuntimeError("Today's daily bars are still settling. Picks for the next session are "
                           "available from 15:45 IST.")
    include_today = session_finished_today(now)  # today's bar is final -> score the next session
    session = target_session(now)

    def usable(df):
        if df is None or df.empty:
            return df
        if include_today:
            return df[df.index.date <= today]
        return completed_daily(df, today)

    mkt_c = usable(mkt) if mkt is not None else None
    if include_today and mkt_c is not None and not mkt_c.empty and mkt_c.index[-1].date() != today:
        log.warning("Market index has no bar for today yet; market features use the previous day.")
    rows = []
    for t, df in daily.items():
        d = usable(df)
        if len(d) < 220:
            continue
        if include_today and d.index[-1].date() != today:
            log.warning("Skipping %s: Upstox has no final daily bar for today yet", t)
            continue
        f = daily_features(d, mkt_c)
        last = f.iloc[[-1]]
        prob = float(mdl.predict(bundle, last)[0])
        r = last.iloc[0]
        row = {"ticker": t, "prob": prob, "prev_close": float(r["Close"]), "atr": float(r["atr"]),
               "rsi_daily": float(r["rsi"]), "trend_up": bool(r["ema20"] > r["ema50"]),
               "price": float(r["Close"]), "gap_pct": np.nan, "above_vwap": None, "p30": None}
        if live and intra and t in intra and not intra[t].empty:
            idf = intra[t][intra[t].index.date == today]
            if not idf.empty:
                fi = intraday_features(intra[t], intra.get(cfg.get("market_index", "^NSEI"))).loc[idf.index]
                lr = fi.iloc[-1]
                row["price"] = float(live_prices.get(t) or lr["Close"])
                row["gap_pct"] = float(idf["Open"].iloc[0] / r["Close"] - 1) * 100
                row["above_vwap"] = bool(lr["Close"] > lr["vwap"])
                if ibundle is not None:
                    row["p30"] = float(mdl.predict(ibundle, fi.iloc[[-1]])[0])
        rows.append(row)

    picks = []
    for r in rows:
        score = r["prob"]
        if r["trend_up"]:
            score += 0.02
        if r["above_vwap"] is True:
            score += 0.02
        if r["above_vwap"] is False:
            score -= 0.03
        if r["rsi_daily"] > 75:
            score -= 0.03
        if not np.isnan(r["gap_pct"]) and r["gap_pct"] > 2.0:
            score -= 0.03  # chasing big gap-ups is risky
        r["score"] = round(score, 4)
        if score >= pc["min_score"]:
            atr_i = r["atr"] * pc["intraday_atr_factor"]
            r["entry"] = round(r["price"], 2)
            r["stop"] = round(r["price"] - pc["stop_atr_mult"] * atr_i, 2)
            r["target"] = round(r["price"] + pc["target_atr_mult"] * atr_i, 2)
            picks.append(r)
    picks.sort(key=lambda x: -x["score"])
    picks = picks[: pc["top_n"]]
    blocked = None
    edge_ok, edge_why = model_edge(bundle["metrics"], cfg)
    if not edge_ok and pc.get("require_model_edge", False):
        blocked, picks = edge_why, []
    out = {"generated_at": now_ist().isoformat(timespec="seconds"), "blocked_reason": blocked,
           "model_edge_ok": edge_ok, "model_edge": edge_why,
           "session": session.isoformat(), "mode": "live" if live else "next_session",
           "model_metrics": bundle["metrics"], "picks": picks,
           "all_scored": sorted(rows, key=lambda x: -x.get("score", x["prob"]))}
    for p in picks:
        p["session"], p["mode"] = out["session"], out["mode"]
    (STATE_DIR / f"picks_{session:%Y%m%d}.json").write_text(json.dumps(out, indent=2, default=str))
    (STATE_DIR / "picks_latest.json").write_text(json.dumps(out, indent=2, default=str))
    return picks


def model_edge(metrics: dict | None, cfg: dict) -> tuple[bool, str]:
    """Would the model's picks have made money in the walk-forward test? Returns (ok, explanation).
    Needs: its top picks' average net return (after costs) >= min_edge_net_pct AND better than
    simply taking every watchlist stock. Models from before the profit test fall back to AUC."""
    dp = cfg["daily_picks"]
    if not metrics:
        return False, "no model metrics"
    net = metrics.get("picks_net_pct")
    if net is None:  # older model: AUC rule
        min_auc = float(dp.get("min_test_auc", 0.52))
        auc = mdl.edge_auc(metrics) or 0.0
        if not auc >= min_auc:
            return False, f"daily model test AUC {auc:.3f} is below {min_auc:.2f}"
        return True, f"daily model test AUC {auc:.3f}"
    base = metrics.get("all_net_pct")
    min_net = float(dp.get("min_edge_net_pct", 0.0))
    detail = (f"in the walk-forward test its top {metrics.get('top_n', 5)} picks averaged {net:+.3f}% "
              f"per trade after costs (win rate {metrics.get('picks_win_rate', 0) * 100:.0f}%, "
              f"{metrics.get('picks_trades', 0)} trades) vs {base:+.3f}% for all watchlist stocks")
    if net < min_net:
        return False, f"{detail}; needs ≥ {min_net:+.2f}%"
    if base is not None and net <= base:
        return False, f"{detail}; no better than picking at random"
    return True, detail


def format_picks(picks: list[dict], metrics: dict | None = None, *, when=None, session=None,
                 mode: str | None = None, cfg: dict | None = None, blocked_reason: str | None = None) -> str:
    """Telegram text. Defaults describe 'now'; pass when/session/mode to render saved picks."""
    when = when or now_ist()
    live = (mode == "live") if mode else is_market_open(when)
    session = pd.Timestamp(session).date() if session else target_session(when)
    edge_ok, edge_why = model_edge(metrics, cfg) if (cfg and metrics) else (True, "")
    if not picks:
        why = (f"No picks: {blocked_reason}." if blocked_reason
               else "No stock cleared the score threshold. Sitting out is a valid decision.")
        return f"📋 <b>Intraday picks for {session:%a %d %b %Y}</b>\n{why}"
    if live:
        lines = [f"📋 <b>Intraday buy candidates — {when:%d %b %Y, %H:%M} IST</b>"]
    else:
        lines = [f"📋 <b>Intraday buy candidates for {session:%a %d %b %Y}</b>",
                 f"<i>Computed {when:%d %b %H:%M} IST, outside market hours. Levels are based on the last "
                 f"close: re-check at the open and skip a stock that gaps up more than 2%.</i>"]
    if not edge_ok:
        lines.append(f"⚠️ <b>No proven model edge</b> ({edge_why}). Treat these as a rule-based "
                     f"watchlist (trend, VWAP, RSI filters), not as predictions.")
    entry_label = "Entry" if live else "Ref"
    for i, p in enumerate(picks, 1):
        extra = f", P(beats NIFTY 30m) {p['p30'] * 100:.0f}%" if p.get("p30") is not None else ""
        lines.append(f"{i}. <b>{p['ticker'].replace('.NS', '')}</b>  score {p['score'] * 100:.0f}%{extra}\n"
                     f"   {entry_label} ₹{p['entry']:,.2f} | SL ₹{p['stop']:,.2f} | "
                     f"Target ₹{p['target']:,.2f}")
    if metrics:
        lines.append(f"\n<i>Model back-test (unseen data {metrics['test_period']}): top-20% picks closed green "
                     f"{metrics['up_rate_top20pct'] * 100:.0f}% of the time vs {metrics['up_rate_all'] * 100:.0f}% "
                     f"for all stocks.</i>")
    lines.append("<i>Probabilities, not guarantees. Always use the stop-loss. Not investment advice.</i>")
    return "\n".join(lines)


def format_saved(pj: dict, cfg: dict | None = None) -> str:
    """Renders a picks_*.json file (for the /picks command)."""
    return format_picks(pj.get("picks", []), pj.get("model_metrics"), when=pd.Timestamp(pj["generated_at"]),
                        session=pj.get("session"), mode=pj.get("mode"), cfg=cfg,
                        blocked_reason=pj.get("blocked_reason"))
