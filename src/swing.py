"""Swing portfolio: monthly 12-1 month momentum on the training universe (NIFTY 200).

Chosen with `python app.py research`. Of the ML models and rule-based strategies tested on the
same walk-forward data, it was the one that beat the equal-weight universe on almost every
rebalance calendar; the ML models' best results depended on which day the rebalance fell.

How it works
  * after the close, every `hold_days` sessions (default 20, about a month), every universe
    stock is ranked by its return from 12 months ago to 1 month ago (the last month is
    skipped: it tends to reverse);
  * the top `top_n` (default 10) are bought at the next open, equal weight, and held until
    the next rebalance. Stocks still in the top N are simply kept; the rest are swapped;
  * the back-test charges `cost_pct` (delivery round trip) on the swapped part.

Every period is recorded in data/swing_record.csv against the equal-weight universe, so the
forward (paper) result can be compared with the back-test.

Paper-trade it first: the back-test uses today's index members (survivorship bias, which flatters
momentum), and momentum can drop sharply when the market turns. Not investment advice.
"""
from __future__ import annotations

import csv
import html
import json
import logging
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from . import research
from .config import DATA_DIR, STATE_DIR
from .fsutil import atomic_write_json, read_json
from .market import IST, is_trading_day, now_ist, session_finished_today

log = logging.getLogger(__name__)
PORTFOLIO_FILE = STATE_DIR / "swing_portfolio.json"
BACKTEST_FILE = STATE_DIR / "swing_backtest.json"
RECORD_FILE = DATA_DIR / "swing_record.csv"
RECORD_FIELDS = ["entry_session", "exit_session", "strategy", "stocks", "turnover", "gross_pct", "net_pct",
                 "bench_pct", "best", "worst"]
DEFAULTS = {"enabled": True, "strategy": "momentum 12-1m", "hold_days": 20, "top_n": 10, "cost_pct": 0.3,
            "send_at": "16:00", "require_edge": True, "min_calendar_share": 0.6,
            "buffer_n": 20, "regime_filter": False, "below_ma_exposure": 0.5, "score": "raw",
            "universe_mode": "index", "turnover_top_n": 100, "turnover_window_days": 126,
            "tax_rate": 0.20, "regime_mode": "rebalance", "capital": None}
BACKTEST_MAX_AGE_DAYS = 7


def settings(cfg: dict) -> dict:
    s = {**DEFAULTS, **(cfg.get("swing") or {})}
    if s["strategy"] not in research.RULES:
        raise ValueError(f"Unknown swing strategy '{s['strategy']}'. Use one of: {', '.join(research.RULES)}")
    if s["buffer_n"] is None:
        s["buffer_n"] = int(s["top_n"])
    if s["score"] not in ("raw", "vol_scaled"):
        raise ValueError(f"Unknown swing.score '{s['score']}'. Use 'raw' or 'vol_scaled'.")
    if s["universe_mode"] not in ("index", "turnover"):
        raise ValueError(f"Unknown swing.universe_mode '{s['universe_mode']}'. Use 'index' or 'turnover'.")
    if s["regime_mode"] not in ("rebalance", "daily"):
        raise ValueError(f"Unknown swing.regime_mode '{s['regime_mode']}'. Use 'rebalance' or 'daily'.")
    return s


def select_holdings(ranked: list[str], prev: list[str], top_n: int = 10, buffer_n: int = 20) -> list[str]:
    """Keep a holding while it stays within buffer_n; fill the rest from the top."""
    top_n = int(top_n)
    buffer_n = max(int(buffer_n), top_n)
    rank_pos = {t: i for i, t in enumerate(ranked)}
    top_buf = set(ranked[:buffer_n])
    keep = [t for t in prev if t in top_buf]
    keep = sorted(keep, key=lambda t: rank_pos[t])[:top_n]
    for t in ranked:
        if len(keep) >= top_n:
            break
        if t not in keep:
            keep.append(t)
    return keep


def regime_exposure(index_close: pd.Series, ma: int = 200, below_ma_exposure: float = 0.5) -> float:
    """1.0 when the index is above its moving average, otherwise reduced."""
    cl = pd.to_numeric(index_close, errors="coerce").dropna()
    if len(cl) < ma:
        return 1.0
    return 1.0 if float(cl.iloc[-1]) > float(cl.rolling(ma).mean().iloc[-1]) else float(below_ma_exposure)


def vol_scaled_score(close: pd.DataFrame, skip: int = 21, lookback: int = 252, vol_window: int = 63) -> pd.DataFrame:
    """12-1m momentum divided by annualized realized volatility."""
    mom = close.shift(skip) / close.shift(lookback) - 1
    vol = close.pct_change().rolling(vol_window).std() * (252 ** 0.5)
    return mom / vol.replace(0, np.nan)


def _short(t: str) -> str:
    return html.escape(t.replace(".NS", "").replace(".BO", ""))


# ---------------------------------------------------------------- trading calendar
def _is_session(d: date) -> bool:
    return is_trading_day(datetime(d.year, d.month, d.day, 12, tzinfo=IST))


def session_after(d: date, n: int = 1) -> date:
    """The n-th trading session after d."""
    while n > 0:
        d += timedelta(days=1)
        if _is_session(d):
            n -= 1
    return d


# ---------------------------------------------------------------- data
def load_universe_daily(cfg: dict, years: int = 8) -> tuple[dict, pd.DataFrame | None]:
    """Daily bars for the universe + index, from the local store (only new days are downloaded)."""
    from . import model as mdl
    from . import upstox
    from .data import get_daily
    idx = cfg.get("market_index", "^NSEI")
    with upstox.background():  # leave Upstox rate headroom for anything live
        d = get_daily(mdl.training_tickers(cfg) + [idx], years=years)
    return d, d.pop(idx, None)


def completed(daily: dict, now: datetime) -> dict:
    """Drops today's bar while it is still forming (before the daily bar is final)."""
    if session_finished_today(now):
        return daily
    today = now.date()
    return {t: df[df.index.date < today] for t, df in daily.items()}


def build(cfg: dict, daily: dict, mkt: pd.DataFrame | None) -> pd.DataFrame:
    """Feature panel (every stock, every day) with the forward return of a hold_days hold."""
    from . import model as mdl
    s = settings(cfg)
    return research.build_panel(daily, mkt, mdl.sector_map(cfg), horizons=(int(s["hold_days"]),),
                                adv_window=int(s["turnover_window_days"]))


def _score_panel(panel: pd.DataFrame, s: dict) -> pd.Series:
    sc = research.RULES[s["strategy"]](panel)
    if s.get("score") == "vol_scaled" and "vol_60" in panel.columns:
        sc = sc / panel["vol_60"].replace(0, np.nan)
    return sc


def latest(cfg: dict, panel: pd.DataFrame) -> pd.DataFrame:
    """Today's ranking: the newest day's rows, best score first."""
    s = settings(cfg)
    day = panel[panel.index == panel.index.max()].copy()
    if s["universe_mode"] == "turnover" and "adv" in day.columns:
        day = day[day["adv"].notna()].nlargest(int(s["turnover_top_n"]), "adv")
    day["score"] = _score_panel(day, s).to_numpy()
    return day.dropna(subset=["score"]).sort_values("score", ascending=False)


def _backtest_daily_regime(panel: pd.DataFrame, scored: pd.DataFrame, mkt: pd.DataFrame,
                           dates: np.ndarray, h: int, n: int, buf: int, utop: int | None,
                           s: dict) -> list[pd.DataFrame]:
    """Daily-return backtest for regime_mode='daily': index close below 200-DMA scales exposure
    to below_ma_exposure from the next session until it closes above again (0% on cash)."""
    cl_m = pd.to_numeric(mkt["Close"], errors="coerce")
    ma_m = cl_m.rolling(200).mean()
    below = float(s["below_ma_exposure"])
    # Shift by 1 so today's close determines tomorrow's exposure.
    exp_daily = pd.Series(np.where(ma_m.isna() | (cl_m > ma_m), 1.0, below), index=mkt.index).shift(1).fillna(1.0)
    open_mat = panel.pivot(columns="ticker", values="Open")
    close_mat = panel.pivot(columns="ticker", values="Close")
    all_days = list(open_mat.index)
    day_pos = {d: i for i, d in enumerate(all_days)}
    by_day = {d: g for d, g in scored.groupby(level=0, sort=True)}
    cost = float(s["cost_pct"]) / 100
    fwd = f"fwd_{h}"
    runs = []
    for off in range(0, h, max(1, h // 10)):
        sub_days = [d for d in sorted(by_day) if d >= dates[off]]
        out, prev = [], []
        for d in sub_days[::h]:
            i0 = day_pos.get(d)
            if i0 is None or i0 + h + 1 >= len(all_days):
                continue
            day = by_day[d]
            day = day[day[fwd].notna() & day["score"].notna()]
            if utop is not None and "adv" in day.columns:
                day = day[day["adv"].notna()].nlargest(int(utop), "adv")
            if len(day) < 4 * n:
                continue
            if buf > n:
                ranked = day.sort_values("score", ascending=False)["ticker"].astype(str).tolist()
                names = select_holdings(ranked, prev, top_n=n, buffer_n=buf)
            else:
                names = day.nlargest(n, "score")["ticker"].astype(str).tolist()
            # Daily portfolio returns from next open (i0+1) to exit open (i0+h+1)
            eq = 1.0
            for j in range(i0 + 1, i0 + h + 2):
                dt = all_days[j]
                if j == i0 + 1:
                    r_j = (close_mat.iloc[j][names] / open_mat.iloc[j][names] - 1).mean()
                elif j == i0 + h + 1:
                    r_j = (open_mat.iloc[j][names] / close_mat.iloc[j - 1][names] - 1).mean()
                else:
                    r_j = (close_mat.iloc[j][names] / close_mat.iloc[j - 1][names] - 1).mean()
                if pd.notna(r_j):
                    eq *= 1.0 + float(r_j) * float(exp_daily.get(dt, 1.0))
            gross = eq - 1.0
            turnover = len(set(names) - set(prev)) / n
            net = gross - cost * turnover
            out.append({"date": d, "fold": 0, "gross": gross, "net": net,
                        "after_tax_net": net, "bench": float(day[fwd].mean()), "turnover": turnover})
            prev = names
        if out:
            runs.append(pd.DataFrame(out))
    return runs


# ---------------------------------------------------------------- back-test
def backtest(cfg: dict, panel: pd.DataFrame, mkt: pd.DataFrame | None = None) -> dict:
    """The rule over the whole history, once for every possible rebalance day (so no lucky
    calendar), split at the date research.py's test span starts: the part before it was not
    used to choose this strategy."""
    s = settings(cfg)
    h, n = int(s["hold_days"]), int(s["top_n"])
    buf = int(s["buffer_n"])
    utop = int(s["turnover_top_n"]) if s["universe_mode"] == "turnover" else None
    fwd = f"fwd_{h}"
    cols = ["ticker", fwd] + (["adv"] if "adv" in panel.columns else [])
    scored = panel[cols].assign(score=_score_panel(panel, s).to_numpy(), fold=0)
    scored = scored[scored["score"].notna()]
    exp_map = None
    if s.get("regime_filter") and mkt is not None and len(mkt) >= 200:
        cl = pd.to_numeric(mkt["Close"], errors="coerce")
        ma = cl.rolling(200).mean()
        below = float(s["below_ma_exposure"])
        exp_s = pd.Series(np.where(ma.isna() | (cl > ma), 1.0, below), index=mkt.index)
        exp_map = exp_s.to_dict()
    dates = np.sort(panel.index.unique())
    split = pd.Timestamp(dates[int(len(dates) * 0.6)])
    if s.get("regime_filter") and s.get("regime_mode") == "daily" and mkt is not None and len(mkt) >= 200:
        runs = _backtest_daily_regime(panel, scored, mkt, dates, h, n, buf, utop, s)
    else:
        runs = [research._portfolio(scored[scored.index >= dates[off]], h, n, cost_pct=float(s["cost_pct"]),
                                    buffer_n=buf if buf > n else None, exposure=exp_map,
                                    universe_top_n=utop, tax_rate=float(s["tax_rate"]))
                for off in range(0, h, max(1, h // 10))]
    runs = [r for r in runs if not r.empty]
    if not runs:
        raise RuntimeError("Not enough history for a swing back-test.")
    per_year = 250 / h

    def span(sel) -> dict:
        grosses, nets, after_taxes, benches, dds, worst, count, first, last = [], [], [], [], [], [], 0, None, None
        for pf in runs:
            x = pf[sel(pf)]
            if x.empty:
                continue
            # compounded (CAGR), not mean x periods: honest when monthly returns swing a lot
            grosses.append((1 + x["gross"]).prod() ** (per_year / len(x)) - 1)
            nets.append((1 + x["net"]).prod() ** (per_year / len(x)) - 1)
            at_col = x["after_tax_net"] if "after_tax_net" in x.columns else x["net"]
            after_taxes.append((1 + at_col).prod() ** (per_year / len(x)) - 1)
            benches.append((1 + x["bench"]).prod() ** (per_year / len(x)) - 1)
            eq = (1 + x["net"]).cumprod()
            dds.append(float((eq / eq.cummax() - 1).min()))
            worst.append(float(x["net"].min()))
            count = max(count, len(x))
            first = min(first or x["date"].min(), x["date"].min())
            last = max(last or x["date"].max(), x["date"].max())
        if not nets:
            return {}
        nets, benches = np.array(nets), np.array(benches)
        return {"from": f"{first:%Y-%m-%d}", "to": f"{last:%Y-%m-%d}", "periods": int(count),
                "gross_pct_per_year": round(float(np.mean(grosses) * 100), 1),
                "net_pct_per_year": round(float(nets.mean() * 100), 1),
                "after_tax_pct_per_year": round(float(np.mean(after_taxes) * 100), 1),
                "bench_pct_per_year": round(float(benches.mean() * 100), 1),
                "calendars_beating_bench": round(float((nets > benches).mean()), 2),
                "max_drawdown_pct": round(float(np.median(dds) * 100), 1),
                "worst_period_pct": round(float(min(worst) * 100), 1)}

    years = sorted({d.year for pf in runs for d in pf["date"]})
    by_year = {}
    for y in years:
        st = span(lambda pf, y=y: pf["date"].dt.year == y)
        if st:
            by_year[str(y)] = {k: st[k] for k in ("net_pct_per_year", "bench_pct_per_year")}
    return {"computed_at": datetime.now().isoformat(timespec="seconds"), "strategy": s["strategy"],
            "hold_days": h, "top_n": n, "cost_pct": float(s["cost_pct"]),
            "buffer_n": int(s["buffer_n"]), "regime_filter": bool(s["regime_filter"]),
            "below_ma_exposure": float(s["below_ma_exposure"]), "score": s["score"],
            "universe_size": int(panel["ticker"].nunique()), "calendars": len(runs),
            "split": f"{split:%Y-%m-%d}",
            "turnover": round(float(np.mean([r["turnover"].iloc[1:].mean() for r in runs if len(r) > 1])), 2),
            "before": span(lambda pf: pf["date"] < split), "after": span(lambda pf: pf["date"] >= split),
            "all": span(lambda pf: pf["date"] == pf["date"]), "by_year": by_year}


def cached_backtest(cfg: dict, panel: pd.DataFrame, mkt: pd.DataFrame | None = None) -> dict:
    """Recomputed weekly, or when the strategy settings change."""
    s = settings(cfg)
    bt = read_json(BACKTEST_FILE)
    try:
        age = (datetime.now() - datetime.fromisoformat(bt["computed_at"])).days
        same = (bt["strategy"], bt["hold_days"], bt["top_n"], bt["cost_pct"],
                bt.get("buffer_n", bt["top_n"]), bt.get("regime_filter", False),
                bt.get("below_ma_exposure", 0.5), bt.get("score", "raw")) == \
            (s["strategy"], int(s["hold_days"]), int(s["top_n"]), float(s["cost_pct"]),
             int(s["buffer_n"]), bool(s["regime_filter"]),
             float(s["below_ma_exposure"]), s["score"])
        if same and age < BACKTEST_MAX_AGE_DAYS:
            return bt
    except Exception:
        pass
    bt = backtest(cfg, panel, mkt=mkt)
    atomic_write_json(BACKTEST_FILE, bt)
    return bt


def edge(bt: dict, cfg: dict) -> tuple[bool, str]:
    """Beat the equal-weight universe after costs both before and after the split, on most
    rebalance calendars."""
    need = float(settings(cfg)["min_calendar_share"])
    for name, label in (("before", "before " + bt["split"][:4]), ("after", "since " + bt["split"][:4])):
        x = bt.get(name) or {}
        if not x:
            return False, f"no back-test data {label}"
        if x["net_pct_per_year"] <= x["bench_pct_per_year"] or x["calendars_beating_bench"] < need:
            return False, (f"{label}: {x['net_pct_per_year']:+.1f}%/yr vs {x['bench_pct_per_year']:+.1f}%/yr for "
                           f"all stocks, beat them on {x['calendars_beating_bench'] * 100:.0f}% of calendars")
    a = bt["after"]
    return True, (f"since {bt['split'][:4]}: {a['net_pct_per_year']:+.1f}%/yr vs {a['bench_pct_per_year']:+.1f}%/yr "
                  f"for all stocks")


# ---------------------------------------------------------------- portfolio state
def load_portfolio() -> dict | None:
    return read_json(PORTFOLIO_FILE)


def _save(port: dict | None):
    if port is None:
        PORTFOLIO_FILE.unlink(missing_ok=True)
    else:
        atomic_write_json(PORTFOLIO_FILE, port)


def due(cfg: dict, now: datetime) -> bool:
    """Rebalance after today's close? (first run, schedule reached, or settings changed)"""
    if not session_finished_today(now):
        return False
    port, s = load_portfolio(), settings(cfg)
    if port is None:
        return True
    if (port.get("strategy"), port.get("hold_days"), port.get("top_n")) != \
            (s["strategy"], int(s["hold_days"]), int(s["top_n"])):
        return True
    return now.date() >= date.fromisoformat(port["next_signal"])


def rebalance(cfg: dict, panel: pd.DataFrame, now: datetime, bt: dict, mkt: pd.DataFrame | None = None) -> dict:
    """New portfolio from today's close. The previous one closes at the next open."""
    from . import model as mdl
    s = settings(cfg)
    h, n, buf = int(s["hold_days"]), int(s["top_n"]), int(s["buffer_n"])
    today = now.date()
    day = latest(cfg, panel)
    if day.empty or day.index.max().date() != today:
        raise RuntimeError("Today's final daily bars aren't in yet; the swing portfolio waits.")
    edge_ok, edge_why = edge(bt, cfg)
    prev = load_portfolio()
    prev_names = [x["ticker"] for x in prev["holdings"]] if prev else []
    if buf > n and prev_names:
        ranked = day["ticker"].astype(str).tolist()
        names = select_holdings(ranked, prev_names, top_n=n, buffer_n=buf)
        top = day.set_index("ticker").loc[names].reset_index()
    else:
        top = day.head(n)
        names = top["ticker"].astype(str).tolist()
    exp = regime_exposure(mkt["Close"], below_ma_exposure=float(s["below_ma_exposure"])) if (
        s.get("regime_filter") and mkt is not None and "Close" in mkt.columns) else 1.0
    entry = session_after(today, 1)
    sectors = mdl.sector_map(cfg)
    port = {"generated_at": now.isoformat(timespec="seconds"), "strategy": s["strategy"], "hold_days": h,
            "top_n": n, "cost_pct": float(s["cost_pct"]), "exposure": exp, "signal_session": today.isoformat(),
            "entry_session": entry.isoformat(), "exit_session": session_after(entry, h).isoformat(),
            "next_signal": session_after(today, h).isoformat(),
            "holdings": [{"ticker": str(r["ticker"]), "score": round(float(r["score"]), 4),
                          "ref_close": round(float(r["Close"]), 2), "sector": sectors.get(str(r["ticker"]), ""),
                          "entry": None, "last": round(float(r["Close"]), 2), "last_date": today.isoformat()}
                         for _, r in top.iterrows()],
            "bought": [t for t in names if t not in prev_names], "sold": [t for t in prev_names if t not in names],
            "kept": [t for t in names if t in prev_names],
            "edge_ok": edge_ok, "edge_why": edge_why}
    port["turnover"] = round(len(port["bought"]) / n, 2) if prev else 1.0
    if prev:
        prev.pop("closing", None)
        prev["exit_session"] = entry.isoformat()  # sold (or rolled over) at the new portfolio's entry open
        port["closing"] = prev
    _save(port)
    return port


def _bar(daily: dict, t: str, d: date):
    df = daily.get(t)
    if df is None or df.empty:
        return None
    rows = df[df.index.date == d]
    return rows.iloc[0] if not rows.empty else None


def update(cfg: dict, daily: dict, today: date | None = None) -> list[dict]:
    """Fills entry prices at the entry open, marks holdings to the latest close, and records a
    finished period (once its exit open is known). Returns the periods closed now."""
    port = load_portfolio()
    if not port:
        return []
    today = today or now_ist().date()
    entry_d = date.fromisoformat(port["entry_session"])
    for x in port["holdings"]:
        if x["entry"] is None and today >= entry_d:
            b = _bar(daily, x["ticker"], entry_d)
            if b is not None:
                x["entry"] = round(float(b["Open"]), 2)
        df = daily.get(x["ticker"])
        if df is not None and not df.empty:
            past = df[df.index.date <= today]
            if not past.empty:
                x["last"], x["last_date"] = round(float(past["Close"].iloc[-1]), 2), f"{past.index[-1]:%Y-%m-%d}"
    closed = []
    c = port.get("closing")
    if c and today >= date.fromisoformat(c["exit_session"]):
        rec = _close_period(c, daily, today)
        if rec is not None:
            closed.append(rec)
            port.pop("closing")
    _save(port)
    return closed


def _close_period(c: dict, daily: dict, today: date) -> dict | None:
    ex, en = date.fromisoformat(c["exit_session"]), date.fromisoformat(c["entry_session"])
    rets = {}
    for x in c["holdings"]:
        b = _bar(daily, x["ticker"], ex)
        entry = x.get("entry")
        if b is None and today < session_after(ex, 3):
            return None  # wait a few sessions for a missing bar before falling back to the last close
        exit_px = float(b["Open"]) if b is not None else x.get("last")
        if entry and exit_px:
            rets[x["ticker"]] = exit_px / float(entry) - 1
    if not rets:
        log.warning("Swing period %s -> %s had no prices; not recorded.", en, ex)
        return {}
    bench = []
    for t in daily:
        a, b = _bar(daily, t, en), _bar(daily, t, ex)
        if a is not None and b is not None and a["Open"] > 0:
            bench.append(float(b["Open"]) / float(a["Open"]) - 1)
    gross = float(np.mean(list(rets.values())))
    net = gross - float(c.get("cost_pct", 0.3)) / 100 * float(c.get("turnover", 1.0))
    best, worst = max(rets, key=rets.get), min(rets, key=rets.get)
    rec = {"entry_session": en.isoformat(), "exit_session": ex.isoformat(), "strategy": c["strategy"],
           "stocks": " ".join(t.replace(".NS", "") for t in rets), "turnover": c.get("turnover", 1.0),
           "gross_pct": round(gross * 100, 3), "net_pct": round(net * 100, 3),
           "bench_pct": round(float(np.mean(bench)) * 100, 3) if bench else "",
           "best": f"{best.replace('.NS', '')} {rets[best] * 100:+.1f}%",
           "worst": f"{worst.replace('.NS', '')} {rets[worst] * 100:+.1f}%"}
    new = not RECORD_FILE.exists()
    with open(RECORD_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RECORD_FIELDS)
        if new:
            w.writeheader()
        w.writerow(rec)
    return rec


def load_record() -> pd.DataFrame:
    try:
        return pd.read_csv(RECORD_FILE)
    except Exception:
        return pd.DataFrame(columns=RECORD_FIELDS)


def market_regime(mkt: pd.DataFrame | None) -> tuple[bool | None, str]:
    """(above_200dma, summary) for the market index (completed daily bars)."""
    if mkt is None or len(mkt) < 200 or "Close" not in mkt.columns:
        return None, ""
    cl = pd.to_numeric(mkt["Close"], errors="coerce").dropna()
    if len(cl) < 200:
        return None, ""
    px = float(cl.iloc[-1])
    sma200 = float(cl.rolling(200).mean().iloc[-1])
    if px >= sma200:
        return True, f"NIFTY above 200-DMA ({px:,.0f} vs {sma200:,.0f}): trend supportive"
    return False, f"NIFTY below 200-DMA ({px:,.0f} vs {sma200:,.0f}): caution - consider half size or cash"


def preview(cfg: dict, now: datetime | None = None) -> str:
    """Today's ranking and the back-test, without saving or sending anything
    (the engine owns the rebalance schedule)."""
    from . import model as mdl
    now = now or now_ist()
    s = settings(cfg)
    daily, mkt = load_universe_daily(cfg)
    idx_name = cfg.get("market_index", "^NSEI")
    mkt_done = completed({idx_name: mkt}, now).get(idx_name) if mkt is not None else None
    panel = build(cfg, completed(daily, now), mkt)
    bt = cached_backtest(cfg, panel, mkt=mkt_done)
    day = latest(cfg, panel).head(int(s["top_n"]))
    ok, why = edge(bt, cfg)
    reg_ok, reg_msg = market_regime(mkt_done)
    sectors = mdl.sector_map(cfg)
    lines = [f"📈 <b>Swing preview — {html.escape(s['strategy'])}</b>: top {s['top_n']} at the close of "
             f"{panel.index.max():%a %d %b %Y} (preview only: the engine rebalances on its schedule)"]
    for i, (_, r) in enumerate(day.iterrows(), 1):
        sector = sectors.get(str(r["ticker"]), "")
        lines.append(f"{i}. <b>{_short(str(r['ticker']))}</b> {r['score'] * 100:+.0f}% · ₹{float(r['Close']):,.2f}"
                     + (f" · {html.escape(sector)}" if sector else ""))
    port = load_portfolio()
    if port:
        lines.append(f"Current portfolio: held since {_d(port['entry_session'])}, next rebalance after the close "
                     f"of {_d(port['next_signal'])}.")
    if reg_msg:
        lines.append(("🟢 " if reg_ok else "⚠️ ") + html.escape(reg_msg))
    lines.append(("✅ Back-test edge: " if ok else "⚠️ No proven edge: ") + html.escape(why))
    lines.append(format_backtest(bt))
    return "\n".join(lines)


# ---------------------------------------------------------------- messages
def _d(s: str) -> str:
    return f"{date.fromisoformat(s):%a %d %b}"


def format_backtest(bt: dict) -> str:
    b, a = bt.get("before") or {}, bt.get("after") or {}
    lines = [f"<i>Back-test: top {bt['top_n']} of {bt['universe_size']} stocks, {bt['cost_pct']}% costs, "
             f"averaged over {bt['calendars']} rebalance calendars.</i>"]
    def m(s: str) -> str:
        return f"{pd.Timestamp(s):%b %Y}" if s else "?"
    for x, label in ((b, f"{m(b.get('from', ''))} – {m(bt['split'])} (not used to choose it)"),
                     (a, f"{m(bt['split'])} – {m(a.get('to', ''))}")):
        if x:
            lines.append(f"<i>{label}: {x['net_pct_per_year']:+.1f}%/yr vs {x['bench_pct_per_year']:+.1f}%/yr for "
                         f"all stocks · beat them on {x['calendars_beating_bench'] * 100:.0f}% of calendars · "
                         f"max drawdown {x['max_drawdown_pct']:.0f}% · worst month {x['worst_period_pct']:+.1f}%</i>")
    return "\n".join(lines)


def format_closed(rows: list[dict]) -> str:
    out = []
    for r in rows:
        if not r:
            continue
        bench = f" vs {float(r['bench_pct']):+.2f}% for all stocks" if r.get("bench_pct") != "" else ""
        out.append(f"✅ <b>Swing period closed</b> {_d(r['entry_session'])} → {_d(r['exit_session'])}: "
                   f"<b>{float(r['net_pct']):+.2f}%</b> after costs{bench} · best {html.escape(r['best'])} · "
                   f"worst {html.escape(r['worst'])}")
    return "\n".join(out)


def _share_plan(holdings: list[dict], capital: float, price_fn=None, exposure: float = 1.0) -> tuple[dict[str, int], float]:
    """Equal-weight whole-share allocation for a given capital; returns ({ticker: qty}, cash_left)."""
    if not holdings or capital <= 0:
        return {}, float(capital or 0.0)
    per_stock = float(capital) * float(exposure) / len(holdings)
    shares: dict[str, int] = {}
    spent = 0.0
    for x in holdings:
        px = float(price_fn(x) if price_fn else (x.get("ref_close") or 0))
        qty = int(per_stock // px) if px > 0 else 0
        shares[x["ticker"]] = qty
        spent += qty * px
    return shares, round(float(capital) - spent, 2)


def format_rebalance(port: dict, bt: dict, closed: list[dict] | None = None,
                     capital: float | None = None) -> str:
    s_name = html.escape(port["strategy"])
    lines = [f"📈 <b>Swing portfolio — {s_name}</b> (top {port['top_n']}, rebalanced every "
             f"{port['hold_days']} sessions)",
             f"Signal from the close of {_d(port['signal_session'])}. <b>Buy at the open on "
             f"{_d(port['entry_session'])}</b>, equal amounts; next rebalance after the close of "
             f"{_d(port['next_signal'])}."]
    if not port.get("edge_ok", True):
        lines.append(f"⚠️ <b>No proven edge</b> ({html.escape(port.get('edge_why', ''))}). Paper only.")
    if port.get("closing") or port.get("kept") is not None:
        sold_s = ", ".join(_short(t) for t in port.get("sold") or []) or "none"
        bought_s = ", ".join(_short(t) for t in port.get("bought") or []) or "none"
        kept_s = ", ".join(_short(t) for t in port.get("kept") or []) or "none"
        lines.append(f"Changes: <b>sell</b> {sold_s} · <b>buy</b> {bought_s} · <b>keep</b> {kept_s}")
    cap = float(capital) if capital and float(capital) > 0 else None
    shares, cash_left = _share_plan(port["holdings"], cap, exposure=float(port.get("exposure", 1.0))) if cap else ({}, 0.0)
    mom = port["strategy"].startswith("momentum")
    for i, x in enumerate(port["holdings"], 1):
        score = f"{x['score'] * 100:+.0f}% (12-1m)" if port["strategy"] == "momentum 12-1m" else (
            f"{x['score'] * 100:+.0f}%" if mom else f"score {x['score']:.3f}")
        sector = f" · {html.escape(x['sector'])}" if x.get("sector") else ""
        sh = f" · <b>{shares[x['ticker']]} sh</b> (₹{shares[x['ticker']] * x['ref_close']:,.0f})" if cap else ""
        lines.append(f"{i}. <b>{_short(x['ticker'])}</b> {score} · ref ₹{x['ref_close']:,.2f}{sh}{sector}")
    if cap:
        lines.append(f"Capital ₹{cap:,.0f} · invested ₹{cap - cash_left:,.0f} · cash left ₹{cash_left:,.0f}")
    if closed:
        lines.append(format_closed(closed))
    lines.append(format_backtest(bt))
    lines.append("<i>The back-test uses today's index members (survivorship bias: it flatters momentum) and "
                 "momentum can fall hard when the market turns. Paper-trade it first. Not investment advice.</i>")
    return "\n".join(x for x in lines if x)


def format_status(port: dict | None, record: pd.DataFrame, live_prices: dict | None = None,
                  capital: float | None = None) -> str:
    """/swing: current holdings with P&L since entry, plus the forward record."""
    if not port:
        return "No swing portfolio yet. The engine builds one after the close (16:00 IST) on a trading day."
    live_prices = live_prices or {}
    cap = float(capital) if capital and float(capital) > 0 else None
    shares, cash_left = (_share_plan(
        port["holdings"], cap,
        price_fn=lambda x: live_prices.get(x["ticker"]) or x.get("last") or x.get("ref_close") or 0,
        exposure=float(port.get("exposure", 1.0)),
    ) if cap else ({}, 0.0))
    lines = [f"📈 <b>Swing portfolio — {html.escape(port['strategy'])}</b> · held since "
             f"{_d(port['entry_session'])} · next rebalance after the close of {_d(port['next_signal'])}"]
    pnls = []
    for x in port["holdings"]:
        px = live_prices.get(x["ticker"]) or x.get("last")
        sh = f" · <b>{shares[x['ticker']]} sh</b>" if cap else ""
        if x.get("entry") and px:
            p = (px / x["entry"] - 1) * 100
            pnls.append(p)
            lines.append(f"{'🟢' if p >= 0 else '🔴'} {_short(x['ticker'])} ₹{x['entry']:,.2f} → ₹{px:,.2f} ({p:+.1f}%){sh}")
        else:
            lines.append(f"⏳ {_short(x['ticker'])} buy at the open on {_d(port['entry_session'])} "
                         f"(ref ₹{x['ref_close']:,.2f}){sh}")
    if cap:
        lines.append(f"Capital ₹{cap:,.0f} · invested ₹{cap - cash_left:,.0f} · cash left ₹{cash_left:,.0f}")
    if pnls:
        lines.append(f"Average: <b>{np.mean(pnls):+.2f}%</b> before costs")
    if not record.empty:
        net = pd.to_numeric(record["net_pct"], errors="coerce")
        bench = pd.to_numeric(record["bench_pct"], errors="coerce")
        lines.append(f"\nForward record: {len(record)} period(s), {net.mean():+.2f}% per period after costs "
                     f"vs {bench.mean():+.2f}% for all stocks; beat them in {(net > bench).sum()}/{len(record)}.")
    return "\n".join(lines)
