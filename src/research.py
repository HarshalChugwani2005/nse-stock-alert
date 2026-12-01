"""Strategy research: which prediction algorithm and holding period actually make money?

Compares ML algorithms and classic rule-based factor strategies on the SAME walk-forward
test, using only the local daily archive (data/history/1d): nothing is downloaded and
nothing in models/ is touched.

Every strategy, for holding period H sessions:
  * at the close of a rebalance day, scores every stock in the universe using only data
    up to that close (rebalance every H sessions);
  * buys the top N at the next open, equal weight. H=1 is an intraday trade (sell at that
    session's close); otherwise the stocks are held and sold at the open H sessions later;
  * pays the round-trip cost on the part of the portfolio that changes (all of it for H=1).
Benchmark: every universe stock, equal weight, same periods, no cost.

Protocol: the test span (last 40% of dates) is split into 4 periods. ML models are
retrained before each period on everything before it (expanding window, with a gap so no
training label overlaps the test). Strategies are RANKED on periods 1-3; period 4 is a
confirmation the ranking never saw.

Caveat: the universe is TODAY's index constituents, so stocks that fell out of the index
over the years are missing (survivorship bias). That flatters the past, momentum most;
the most recent period is affected least.
"""
from __future__ import annotations

import gc
import json
import logging
import time
from datetime import datetime

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .features import (DAILY_FEATURES, DAILY_MODEL_FEATURES, SLOW_FEATURES, add_cross_sectional, add_slow_features,
                       daily_features)

log = logging.getLogger(__name__)
RESULTS_FILE = DATA_DIR / "research_results.json"

INTRADAY_COST_PCT = 0.10   # round trip, intraday (tracking.cost_pct)
DELIVERY_COST_PCT = 0.30   # round trip, delivery: STT 0.1% each side, stamp duty, charges, slippage
HORIZONS = (1, 5, 20)
TOP_N = 10

EXTRA = SLOW_FEATURES
EXTRA_XS = [f"xs_{c}" for c in EXTRA]
ML_FEATURES = DAILY_MODEL_FEATURES + EXTRA + EXTRA_XS

# Rule-based factor scores (higher = buy). No training, nothing to overfit.
RULES = {
    "momentum 12-1m": lambda p: p["mom_252_21"],
    "momentum 6-1m": lambda p: p["mom_126_21"],
    "reversal 5d": lambda p: -p["ret5"],
    "low volatility": lambda p: -p["vol_60"],
    "momentum + low vol": lambda p: (p.groupby(level=0)["mom_252_21"].rank(pct=True)
                                     + (-p["vol_60"]).groupby(level=0).rank(pct=True)),
}


def _fwd_col(h: int) -> str:
    return "fwd_1i" if h == 1 else f"fwd_{h}"


def build_panel(daily: dict[str, pd.DataFrame], mkt: pd.DataFrame | None,
                sectors: dict[str, str] | None, horizons=HORIZONS, adv_window: int = 126) -> pd.DataFrame:
    """Leak-free features at each close + forward returns of the trade that follows."""
    keep = DAILY_FEATURES + EXTRA  # cross-sectional columns are added once all stocks are in
    frames = []
    for t, df in daily.items():
        if len(df) < 320:
            continue
        f = add_slow_features(daily_features(df, mkt))
        c, o = f["Close"], f["Open"]
        f["adv"] = (c * f["Volume"]).rolling(adv_window, min_periods=min(adv_window, 20)).mean()
        f["fwd_1i"] = c.shift(-1) / o.shift(-1) - 1              # next session, open -> close
        for h in horizons:
            if h > 1:
                f[f"fwd_{h}"] = o.shift(-(h + 1)) / o.shift(-1) - 1  # next open -> open h sessions later
        f = f.iloc[260:][keep + ["Open", "Close", "adv", "fwd_1i"] + [f"fwd_{h}" for h in horizons if h > 1]
                         ].astype("float32")
        f["ticker"] = t
        frames.append(f)
    if not frames:
        raise RuntimeError("No usable daily history in data/history/1d. Run: python app.py train")
    panel = pd.concat(frames).sort_index()
    del frames
    add_cross_sectional(panel, sectors)
    g = panel.groupby(level=0)
    for col in EXTRA:
        panel[f"xs_{col}"] = g[col].rank(pct=True).astype("float32")
    return panel


def _folds(dates: np.ndarray, test_frac=0.4, n=4) -> list[tuple]:
    start = int(len(dates) * (1 - test_frac))
    b = np.linspace(start, len(dates), n + 1).astype(int)
    return [(b[i], b[i + 1]) for i in range(n) if b[i + 1] > b[i]]


def _lgbm_params():
    from .model import PARAMS
    return {**PARAMS, "n_jobs": 4}  # leave CPU for a running live engine


def _fit_predict(kind: str, tr: pd.DataFrame, te: pd.DataFrame, fwd: str) -> np.ndarray:
    from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
    feats = ML_FEATURES
    tr = tr[tr[fwd].notna()]
    rank = tr.groupby(level=0)[fwd].rank(pct=True)
    if kind == "LightGBM classifier":
        y = (rank > 0.5).astype(int)
        return LGBMClassifier(**_lgbm_params()).fit(tr[feats], y).predict_proba(te[feats])[:, 1]
    if kind == "LightGBM regressor":
        return LGBMRegressor(**_lgbm_params()).fit(tr[feats], rank).predict(te[feats])
    if kind == "LightGBM ranker":
        rel = (rank * 5).clip(upper=4.999).astype(int)
        groups = tr.groupby(level=0, sort=True).size().to_numpy()
        params = {**_lgbm_params(), "subsample": 1.0, "subsample_freq": 0}
        return LGBMRanker(objective="lambdarank", **params).fit(tr[feats], rel, group=groups).predict(te[feats])
    if kind == "Linear (ridge on ranks)":
        from sklearn.linear_model import Ridge
        stock_feats = [f for f in feats if not f.startswith("mkt_") and f != "dow"]

        def ranks(df):
            return df.groupby(level=0)[stock_feats].rank(pct=True).fillna(0.5).to_numpy("float32")
        return Ridge(alpha=10.0).fit(ranks(tr), rank.to_numpy()).predict(ranks(te))
    raise ValueError(kind)


ML_MODELS = ("LightGBM classifier", "LightGBM regressor", "LightGBM ranker", "Linear (ridge on ranks)")


def _portfolio(scored: pd.DataFrame, h: int, n: int, cost_pct: float | None = None,
               buffer_n: int | None = None, exposure: dict | None = None,
               universe_top_n: int | None = None, tax_rate: float = 0.0) -> pd.DataFrame:
    """scored: test rows with 'score', fwd return, 'fold'. One row per rebalance period."""
    fwd = _fwd_col(h)
    if cost_pct is None:
        cost_pct = INTRADAY_COST_PCT if h == 1 else DELIVERY_COST_PCT
    cost = cost_pct / 100
    out, prev = [], []
    basis: dict[str, float] = {}
    val: dict[str, float] = {}
    by_day = {d: g for d, g in scored.groupby(level=0, sort=True)}
    days = sorted(by_day)
    for d in days[::h]:
        day = by_day[d]
        day = day[day[fwd].notna() & day["score"].notna()]
        if universe_top_n is not None and "adv" in day.columns:
            day = day[day["adv"].notna()].nlargest(int(universe_top_n), "adv")
        if len(day) < 4 * n:
            continue
        if buffer_n is not None and buffer_n > n:
            day_sorted = day.sort_values("score", ascending=False)
            ranked = day_sorted["ticker"].astype(str).tolist()
            rank_pos = {t: i for i, t in enumerate(ranked)}
            top_buf = set(ranked[:buffer_n])
            keep = sorted([t for t in prev if t in top_buf], key=lambda t: rank_pos[t])[:n]
            for t in ranked:
                if len(keep) >= n:
                    break
                if t not in keep:
                    keep.append(t)
            top = day_sorted[day_sorted["ticker"].astype(str).isin(keep)]
            names = list(keep)
        else:
            top = day.nlargest(n, "score")
            names = top["ticker"].astype(str).tolist()
        sold = [t for t in prev if t not in names]
        bought = [t for t in names if t not in prev]
        turnover = 1.0 if h == 1 else len(bought) / n
        exp = float(exposure.get(d, 1.0)) if exposure is not None else 1.0
        gross = float(top[fwd].mean()) * exp
        net = gross - cost * turnover * exp
        # Realised STCG tax on positions exited at this rebalance (using accumulated value vs basis).
        realised = sum(val.get(t, 1.0) - basis.get(t, 1.0) for t in sold) / n
        tax = max(0.0, realised) * float(tax_rate) * exp if tax_rate else 0.0
        for t in sold:
            basis.pop(t, None)
            val.pop(t, None)
        for t in bought:
            basis[t] = 1.0
            val[t] = 1.0
        ret_map = dict(zip(top["ticker"].astype(str), top[fwd].astype(float)))
        for t in names:
            val[t] = val.get(t, 1.0) * (1.0 + ret_map.get(t, 0.0) * exp)
        out.append({"date": d, "fold": int(day["fold"].iloc[0]), "gross": gross,
                    "net": net, "after_tax_net": net - tax, "bench": float(day[fwd].mean()),
                    "turnover": turnover})
        prev = names
    return pd.DataFrame(out)


def _summary(pf: pd.DataFrame, h: int) -> dict:
    per_year = 250 / h

    def stats(x: pd.DataFrame) -> dict:
        if x.empty:
            return {}
        ex = x["net"] - x["bench"]
        return {"periods": int(len(x)),
                "net_pct_per_trade_period": round(float(x["net"].mean() * 100), 4),
                "net_pct_per_year": round(float(x["net"].mean() * per_year * 100), 2),
                "excess_pct_per_year": round(float(ex.mean() * per_year * 100), 2),
                "bench_pct_per_year": round(float(x["bench"].mean() * per_year * 100), 2),
                "beat_bench_rate": round(float((ex > 0).mean()), 3),
                "t_stat_excess": round(float(ex.mean() / (ex.std() or np.nan) * np.sqrt(len(ex))), 2),
                "turnover": round(float(x["turnover"].mean()), 3)}
    folds = sorted(pf["fold"].unique())
    return {"all": stats(pf), "select": stats(pf[pf["fold"] < folds[-1]]), "confirm": stats(pf[pf["fold"] == folds[-1]]),
            "by_period_net_pct_per_year": [round(float(pf[pf["fold"] == f]["net"].mean() * per_year * 100), 2)
                                           for f in folds],
            "periods": [f"{pf[pf['fold'] == f]['date'].min():%Y-%m-%d} to {pf[pf['fold'] == f]['date'].max():%Y-%m-%d}"
                        for f in folds]}


def run(cfg: dict, top_n: int = TOP_N, horizons=HORIZONS, models=ML_MODELS) -> dict:
    from . import model as mdl
    from .data import _daily_path
    t0 = time.time()
    tickers = mdl.training_tickers(cfg)
    daily = {}
    for t in tickers:
        p = _daily_path(t)
        if p.exists():
            daily[t] = pd.read_parquet(p)
    idx = cfg.get("market_index", "^NSEI")
    mp = _daily_path(idx)
    mkt = pd.read_parquet(mp) if mp.exists() else None
    log.info("Research: %d stocks from the local archive", len(daily))
    panel = build_panel(daily, mkt, mdl.sector_map(cfg))
    del daily
    gc.collect()
    dates = np.sort(panel.index.unique())
    folds = _folds(dates)
    test_dates = dates[folds[0][0]:]
    test = panel[panel.index >= test_dates[0]].copy()
    fold_of = pd.Series(np.searchsorted([dates[a] for a, _ in folds], test.index, side="right") - 1,
                        index=test.index)
    test["fold"] = fold_of.to_numpy()
    results = {}

    def record(name, h, scores):
        sc = test[["ticker", "fold", _fwd_col(h)]].assign(score=scores)
        results[f"{name} | hold {h}d"] = {"strategy": name, "hold_days": h, **_summary(_portfolio(sc, h, top_n), h)}
        log.info("Research: %-26s hold %2dd done (%.0f s)", name, h, time.time() - t0)

    for h in horizons:
        for name, rule in RULES.items():
            record(name, h, rule(test).to_numpy())
        for kind in models:
            fwd = _fwd_col(h)
            preds = np.full(len(test), np.nan)
            for i, (a, b) in enumerate(folds):
                train_end = dates[max(a - (h + 2), 1)]   # labels look h+1 sessions ahead: no overlap
                tr = panel[panel.index < train_end]
                te_mask = (test["fold"] == i).to_numpy()
                preds[te_mask] = _fit_predict(kind, tr, test[te_mask], fwd)
                del tr
                gc.collect()
            record(kind, h, preds)

    ranked = sorted(results.values(), key=lambda r: -(r["select"].get("net_pct_per_year") or -1e9))
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "top_n": top_n,
           "universe_size": int(panel["ticker"].nunique()),
           "costs_pct_round_trip": {"intraday": INTRADAY_COST_PCT, "delivery": DELIVERY_COST_PCT},
           "test_span": f"{pd.Timestamp(test_dates[0]):%Y-%m-%d} to {pd.Timestamp(test_dates[-1]):%Y-%m-%d}",
           "seconds": round(time.time() - t0), "ranked": ranked}
    RESULTS_FILE.write_text(json.dumps(out, indent=2, default=str))
    return out


def format_results(res: dict) -> str:
    def v(d, k):
        x = d.get(k)
        return float("nan") if x is None else x
    lines = [f"Walk-forward test {res['test_span']}, top {res['top_n']} of {res['universe_size']} stocks, "
             f"costs {res['costs_pct_round_trip']['intraday']}% intraday / "
             f"{res['costs_pct_round_trip']['delivery']}% delivery round trip.",
             "Ranked on periods 1-3 by net % per year after costs. P4 = the latest period, never used to rank.",
             "bench = every stock, equal weight, no costs. t = t-statistic of the excess over bench (>2 = convincing).",
             "Caveat: the universe is today's index members (survivorship bias), which flatters the past, "
             "momentum most. Treat a strategy as proven only if P4 holds up and t > 2.",
             "",
             f"{'strategy':<25}{'hold':>5} | {'net/yr':>7}{'bench':>7}{'t':>6} | {'P4 net':>7}{'bench':>7}"
             f" | net/yr per period"]
    for r in res["ranked"]:
        s, c = r["select"], r["confirm"]
        lines.append(f"{r['strategy']:<25}{r['hold_days']:>4}d | {v(s, 'net_pct_per_year'):>6.1f}%"
                     f"{v(s, 'bench_pct_per_year'):>6.1f}%{v(s, 't_stat_excess'):>6.1f} | "
                     f"{v(c, 'net_pct_per_year'):>6.1f}%{v(c, 'bench_pct_per_year'):>6.1f}% | "
                     f"{r['by_period_net_pct_per_year']}")
    return "\n".join(lines)
