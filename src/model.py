"""Model training with an honest, time-ordered evaluation.

Two LightGBM classifiers, pooled across the watchlist plus the training universe (NIFTY 200 by
default, so ~10x more examples). They're judged on the watchlist stocks, which is what they're used on:
  * daily    : P(the next session's pick trade makes money after costs)  -> morning buy picks
               (buy at the open, the picks' stop/target, else exit at the close)
  * intraday : P(the stock beats the NIFTY over the next 30 minutes)      -> live ML alerts

Evaluation is walk-forward: the most recent 40% of history is cut into 4 consecutive
folds; each fold is predicted by a model trained only on data before it (with a gap).
All out-of-sample predictions are pooled for the headline metrics, and the per-fold
numbers show how stable any edge is.

What counts is money, not AUC:
  * daily    : the average net return (after costs) of the model's top-N picks per day on your
               watchlist, compared with taking every watchlist stock ("picks_net_pct" vs "all_net_pct")
  * intraday : how much the stocks it ranks in its top 20% at each moment beat the NIFTY over the
               next 30 minutes ("top_rel_pct")
A retrained model only replaces the current one if that number is not worse (within a small
tolerance). Otherwise the old model stays and the candidate's metrics are saved next to it.
"""
from __future__ import annotations

import gc
import json
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from .config import MODEL_DIR
from .features import (DAILY_MODEL_FEATURES, INTRADAY_FEATURES, add_cross_sectional, daily_features,
                       intraday_features, relative_label)

log = logging.getLogger(__name__)

PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              random_state=42, verbose=-1)
EVAL_METHOD = "walk_forward_v2_profit"
# Accept a new model unless its profit metric is this much worse (percentage points per trade).
PROMOTE_TOLERANCE = {"daily": 0.02, "intraday": 0.002}
TRAIN_STAMP = MODEL_DIR / "last_train.json"


def _make_model():
    return LGBMClassifier(**PARAMS)


def _safe_auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def edge_auc(metrics: dict | None) -> float | None:
    """The AUC that decides things: on your watchlist stocks when the model was trained on a
    wider universe (that's what picks and alerts are used on), else the overall AUC."""
    if not metrics:
        return None
    v = metrics.get("auc_watchlist")
    return float(v) if v is not None and not np.isnan(v) else float(metrics.get("auc", float("nan")))


def profit_score(metrics: dict | None) -> float | None:
    """The number that decides promotion and the picks' edge: daily = net % per pick on your
    watchlist, intraday = how much its top-ranked stocks beat the NIFTY (% per 30 minutes)."""
    if not metrics:
        return None
    for k in ("picks_net_pct", "top_rel_pct_watchlist", "top_rel_pct"):
        v = metrics.get(k)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return float(v)
    return None


def _profit_metrics(oos: pd.DataFrame, kind: str, focus: list[str] | None, top_n: int) -> dict:
    """oos: out-of-sample rows with p (prediction), r (realised return), ticker; index = time."""
    out: dict = {}
    if oos.empty:
        return out
    if kind == "daily":
        # Picks are made from your watchlist: the model's top_n per day, one trade each.
        w = oos[oos["ticker"].isin(focus)] if focus else oos
        if w.empty:
            return out
        day = pd.Index(w.index).normalize() if hasattr(w.index, "normalize") else w.index
        w = w.assign(_day=day)
        picks = w.sort_values("p", ascending=False).groupby("_day").head(top_n)
        out.update({"picks_net_pct": round(float(picks["r"].mean() * 100), 4),
                    "picks_win_rate": round(float((picks["r"] > 0).mean()), 4),
                    "picks_trades": int(len(picks)), "picks_days": int(picks["_day"].nunique()),
                    "all_net_pct": round(float(w["r"].mean() * 100), 4),
                    "top_n": int(top_n)})
        by_fold = picks.groupby("fold")["r"].mean() * 100
        out["picks_net_pct_by_fold"] = [round(float(v), 4) for v in by_fold.values]
    else:
        # At each moment, rank the stocks; the top 20% should beat the NIFTY (r = relative return).
        def top_mean(frame):
            t = frame.groupby(level=0)["p"].transform(lambda s: s >= s.quantile(0.8) if len(s) >= 5 else s > 2)
            sel = frame[t.astype(bool)]
            return float(sel["r"].mean() * 100) if len(sel) else float("nan")
        out["top_rel_pct"] = round(top_mean(oos), 5)
        out["all_rel_pct"] = round(float(oos["r"].mean() * 100), 5)
        if focus:
            w = oos[oos["ticker"].isin(focus)]
            if len(w) >= 200:
                out["top_rel_pct_watchlist"] = round(top_mean(w), 5)
        out["top_rel_pct_by_fold"] = [round(top_mean(g), 5) for _, g in oos.groupby("fold")]
    return out


def _evaluate(df: pd.DataFrame, feats: list[str], ret_col: str, test_frac=0.4, folds=4, gap=8,
              focus: list[str] | None = None, kind: str = "daily", top_n: int = 5) -> dict:
    # gap (in timestamps) must exceed the label horizon: intraday labels look 6 bars ahead.
    times = np.sort(df.index.unique())
    start = int(len(times) * (1 - test_frac))
    bounds = np.linspace(start, len(times), folds + 1).astype(int)
    preds, fold_info = [], []
    for i in range(folds):
        a, b = bounds[i], bounds[i + 1]
        if b <= a:
            continue
        train_end, test_start = times[max(a - gap, 1)], times[a]
        test_end = times[b - 1]
        tr = df[df.index < train_end]
        te = df[(df.index >= test_start) & (df.index <= test_end)]
        if len(tr) < 500 or te.empty:
            continue
        m = _make_model().fit(tr[feats], tr["target"])
        p = m.predict_proba(te[feats])[:, 1]
        preds.append(pd.DataFrame({"p": p, "y": te["target"].values, "r": te[ret_col].values,
                                   "fold": i, "ticker": te["ticker"].astype(str).values if "ticker" in te else ""},
                                  index=te.index))
        info = {"period": f"{pd.Timestamp(test_start):%Y-%m-%d} to {pd.Timestamp(test_end):%Y-%m-%d}",
                "rows": int(len(te)), "auc": round(_safe_auc(te["target"].values, p), 4)}
        if focus and "ticker" in te:
            m = te["ticker"].isin(focus).values
            if m.sum() >= 100:
                info["auc_watchlist"] = round(_safe_auc(te["target"].values[m], p[m]), 4)
        fold_info.append(info)
    if not preds:
        raise RuntimeError("Not enough history for a walk-forward evaluation.")
    oos = pd.concat(preds)
    p, y, r = oos["p"].values, oos["y"].values, oos["r"].values
    # Top/bottom 20% within each fold, so a fold with generally higher scores doesn't dominate.
    top = oos.groupby("fold")["p"].transform(lambda s: s >= s.quantile(0.8)).values.astype(bool)
    bottom = oos.groupby("fold")["p"].transform(lambda s: s <= s.quantile(0.2)).values.astype(bool)
    base = max(y.mean(), 1 - y.mean())
    aucs = [f["auc"] for f in fold_info if not np.isnan(f["auc"])]
    extra = {}
    if focus:
        m = oos["ticker"].isin(focus).values
        tickers = set(oos["ticker"])
        # Only meaningful when the model also learned from stocks outside the watchlist.
        if m.sum() >= 200 and not tickers <= set(focus):
            extra = {"auc_watchlist": round(_safe_auc(y[m], p[m]), 4), "watchlist_test_rows": int(m.sum()),
                     "universe_size": len(tickers)}
    return {
        **extra,
        **_profit_metrics(oos, kind, focus, top_n),
        "eval_method": EVAL_METHOD,
        "train_rows": int((df.index < times[bounds[0]]).sum()), "test_rows": int(len(oos)),
        "test_period": f"{pd.Timestamp(oos.index.min()):%Y-%m-%d} to {pd.Timestamp(oos.index.max()):%Y-%m-%d}",
        "folds": fold_info,
        "auc_fold_min": round(float(min(aucs)), 4) if aucs else None,
        "auc_fold_std": round(float(np.std(aucs)), 4) if aucs else None,
        "accuracy": round(float(accuracy_score(y, p >= 0.5)), 4),
        "baseline_accuracy": round(float(base), 4),
        "auc": round(_safe_auc(y, p), 4),
        "up_rate_all": round(float(y.mean()), 4),
        "up_rate_top20pct": round(float(y[top].mean()), 4),
        "up_rate_bottom20pct": round(float(y[bottom].mean()), 4),
        "avg_ret_all_pct": round(float(r.mean() * 100), 4),
        "avg_ret_top20pct_pct": round(float(r[top].mean() * 100), 4),
        "avg_ret_bottom20pct_pct": round(float(r[bottom].mean() * 100), 4),
    }


def build_daily_dataset(daily: dict[str, pd.DataFrame], mkt: pd.DataFrame | None,
                        trade: dict | None = None, sectors: dict[str, str] | None = None) -> pd.DataFrame:
    from .features import DAILY_FEATURES
    keep = DAILY_FEATURES + ["trade_net_ret"]
    frames = []
    for t, df in daily.items():
        if len(df) < 260:
            log.warning("Skipping %s: only %d daily bars", t, len(df))
            continue
        f = daily_features(df, mkt, trade).iloc[200:][keep].astype("float32")  # warm-up for EMA200
        f["ticker"] = t
        frames.append(f)
    if not frames:
        raise RuntimeError("No usable daily data to train on.")
    panel = pd.concat(frames).sort_index()
    add_cross_sectional(panel, sectors)
    panel["target"] = relative_label(panel)  # beat the day's median stock, not "made money"
    return panel


def build_intraday_dataset(intra: dict[str, pd.DataFrame], mkt: pd.DataFrame | None = None) -> pd.DataFrame:
    frames = []
    keep = INTRADAY_FEATURES + ["target", "fwd_ret", "rel_fwd_ret"]
    for t, df in intra.items():
        if len(df) < 500:
            log.warning("Skipping %s: only %d intraday bars", t, len(df))
            continue
        f = intraday_features(df, mkt).iloc[30:][keep].astype("float32")  # ~1/4 of the memory
        f["ticker"] = t
        frames.append(f)
    if not frames:
        raise RuntimeError("No usable intraday data to train on.")
    out = pd.concat(frames)
    frames.clear()
    out["ticker"] = out["ticker"].astype("category")
    return out.sort_index()


def _should_promote(name: str, new: dict) -> tuple[bool, str]:
    cur = load(name)
    if cur is None:
        return True, "no current model"
    old = cur["metrics"]
    if old.get("eval_method") != EVAL_METHOD:
        return True, "current model was evaluated with an older method"
    changed = set(cur.get("features", [])) != set(new.get("features", []))
    # A new feature set is NOT a reason to accept a worse model: it is held to the same bar.
    # Judged on money (see profit_score), on the watchlist stocks when available: a model trained
    # on 200 stocks must do better on the stocks you actually trade.
    new_s, old_s = profit_score(new), profit_score(old)
    what = "net return per pick" if name == "daily" else "top-20% return vs NIFTY"
    if new_s is None:
        return False, f"new {what} undefined"
    note = " (new feature set)" if changed else ""
    if old_s is None:
        return True, f"{what} {new_s:+.4f}% (current model has no profit metric){note}"
    tol = PROMOTE_TOLERANCE.get(name, 0.01) if isinstance(PROMOTE_TOLERANCE, dict) else PROMOTE_TOLERANCE
    if new_s >= old_s - tol:
        return True, f"{what} {new_s:+.4f}% vs current {old_s:+.4f}%{note}"
    return False, f"{what} {new_s:+.4f}% is worse than current {old_s:+.4f}%{note}"


def train(name: str, data: pd.DataFrame, feats: list[str], ret_col: str, focus: list[str] | None = None,
          top_n: int = 5) -> dict:
    cols = feats + ["target", ret_col]
    ok = np.isfinite(data[cols].to_numpy(dtype="float32")).all(axis=1)  # drops NaN and ±inf rows
    data = data[ok]
    del ok
    log.info("%s: %d training rows, walk-forward test ...", name, len(data))
    metrics = _evaluate(data, feats, ret_col, focus=focus, kind=name, top_n=top_n)
    metrics["label"] = ("pick trade beats the day's median stock" if name == "daily"
                        else "beats the NIFTY over 30 minutes")
    log.info("%s: refitting on all rows ...", name)
    model = _make_model().fit(data[feats], data["target"])  # refit on everything
    imp = sorted(zip(feats, model.feature_importances_.tolist()), key=lambda x: -x[1])
    metrics.update({
        "model": name, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "rows_total": int(len(data)), "tickers": sorted(map(str, data["ticker"].unique())),
        "data_start": f"{pd.Timestamp(data.index.min()):%Y-%m-%d}",
        "data_end": f"{pd.Timestamp(data.index.max()):%Y-%m-%d}",
        "top_features": imp[:8], "features": feats,
    })
    promote, why = _should_promote(name, metrics)
    metrics["promoted"], metrics["promotion_reason"] = promote, why
    if promote:
        joblib.dump({"model": model, "features": feats, "metrics": metrics}, MODEL_DIR / f"{name}.joblib")
        with open(MODEL_DIR / f"{name}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        (MODEL_DIR / f"{name}_candidate_metrics.json").unlink(missing_ok=True)
        log.info("%s model saved (%s)", name, why)
    else:
        with open(MODEL_DIR / f"{name}_candidate_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        log.warning("%s model NOT replaced: %s. Candidate metrics in %s_candidate_metrics.json",
                    name, why, name)
    return metrics


def load(name: str) -> dict | None:
    p = MODEL_DIR / f"{name}.joblib"
    return joblib.load(p) if p.exists() else None


def predict(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    X = X[bundle["features"]].replace([np.inf, -np.inf], np.nan)
    return bundle["model"].predict_proba(X)[:, 1]


def last_train_age_days() -> float | None:
    """Days since the last training run (whether or not it replaced the model)."""
    try:
        ts = json.loads(TRAIN_STAMP.read_text())["at"]
        return (datetime.now() - datetime.fromisoformat(ts)).total_seconds() / 86400
    except Exception:
        p = MODEL_DIR / "intraday.joblib"
        return (datetime.now().timestamp() - p.stat().st_mtime) / 86400 if p.exists() else None


def training_tickers(cfg: dict) -> list[str]:
    """Watchlist + the training universe (training.universe: nifty50|100|200|500, or 'watchlist').
    More stocks = many more examples of the same patterns; the model isn't tied to any one stock."""
    wl = list(cfg["watchlist"])
    uni = str((cfg.get("training") or {}).get("universe", "nifty200")).lower()
    if uni in ("", "none", "watchlist"):
        return wl
    from .scanner import load_universe
    try:
        extra = [u["ticker"] for u in load_universe(uni)]
    except Exception as e:
        log.warning("Training universe '%s' unavailable (%s); training on the watchlist only.", uni, e)
        extra = []
    return list(dict.fromkeys(wl + extra))


def sector_map(cfg: dict) -> dict[str, str]:
    """{ticker: industry} from the training universe's constituent list (empty if unavailable)."""
    uni = str((cfg.get("training") or {}).get("universe", "nifty200")).lower()
    if uni in ("", "none", "watchlist"):
        uni = "nifty200"
    from .scanner import load_universe
    try:
        return {u["ticker"]: str(u.get("industry") or "other") for u in load_universe(uni)}
    except Exception as e:
        log.warning("No sector list (%s); sector-relative features fall back to the whole universe.", e)
        return {}


def train_all(cfg: dict) -> dict:
    from .data import get_daily, get_intraday_history

    wl = cfg["watchlist"]
    tickers = training_tickers(cfg)
    idx = cfg.get("market_index", "^NSEI")
    interval = cfg["history"]["intraday_interval"]
    log.info("Downloading %d years of daily data for %d stocks + %s ...",
             cfg["history"]["daily_years"], len(tickers), idx)
    daily = get_daily(tickers + [idx], years=cfg["history"]["daily_years"])
    mkt = daily.pop(idx, None)
    from .features import trade_params
    out = {}
    # The daily (next-session picks) model is only trained while daily picks are on.
    if (cfg.get("daily_picks") or {}).get("enabled", True):
        out["daily"] = train("daily", build_daily_dataset(daily, mkt, trade_params(cfg), sector_map(cfg)),
                             DAILY_MODEL_FEATURES,
                             "trade_net_ret", focus=wl, top_n=int(cfg["daily_picks"].get("top_n", 5)))
    else:
        log.info("Daily picks are off: skipping the daily model.")
    del daily, mkt
    gc.collect()

    sessions = int(cfg["history"]["intraday_days"])
    log.info("Loading %d sessions of %s bars for %d stocks + %s (archive + new downloads) ...",
             sessions, interval, len(tickers), idx)
    full = get_intraday_history(tickers + [idx], interval, sessions)
    mkt_i = full.pop(idx, None)
    n_days = len({d for df in full.values() for d in df.index.date})
    log.info("Intraday training set: %d sessions", n_days)
    data = build_intraday_dataset(full, mkt_i)
    del full, mkt_i  # raw bars aren't needed any more: free them before the model copies
    gc.collect()
    out["intraday"] = train("intraday", data, INTRADAY_FEATURES, "rel_fwd_ret", focus=wl)
    del data
    TRAIN_STAMP.write_text(json.dumps({"at": datetime.now().isoformat(timespec="seconds")}))
    return out
