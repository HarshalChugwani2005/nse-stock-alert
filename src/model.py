"""Model training with an honest, time-ordered evaluation.

Two LightGBM classifiers, pooled across the watchlist plus the training universe (NIFTY 200 by
default, so ~10x more examples). They're judged on the watchlist stocks, which is what they're used on:
  * daily    : P(next session closes above its open)  -> morning buy picks
  * intraday : P(price higher 30 minutes from now)    -> live ML alerts

Evaluation is walk-forward: the most recent 40% of history is cut into 4 consecutive
folds; each fold is predicted by a model trained only on data before it (with a gap).
All out-of-sample predictions are pooled for the headline metrics, and the per-fold
AUCs show how stable any edge is.

A retrained model only replaces the current one if its walk-forward AUC is not worse
(within a small tolerance). Otherwise the old model stays and the candidate's
metrics are saved next to it for inspection.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from .config import MODEL_DIR
from .features import DAILY_FEATURES, INTRADAY_FEATURES, daily_features, intraday_features

log = logging.getLogger(__name__)

PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              random_state=42, verbose=-1)
EVAL_METHOD = "walk_forward_v1"
PROMOTE_TOLERANCE = 0.005  # accept a new model unless its AUC is this much worse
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


def _evaluate(df: pd.DataFrame, feats: list[str], ret_col: str, test_frac=0.4, folds=4, gap=8,
              focus: list[str] | None = None) -> dict:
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
                                   "fold": i, "ticker": te["ticker"].values if "ticker" in te else ""},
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


def build_daily_dataset(daily: dict[str, pd.DataFrame], mkt: pd.DataFrame | None) -> pd.DataFrame:
    frames = []
    for t, df in daily.items():
        if len(df) < 260:
            log.warning("Skipping %s: only %d daily bars", t, len(df))
            continue
        f = daily_features(df, mkt).iloc[200:]  # warm-up for EMA200
        f["ticker"] = t
        frames.append(f)
    if not frames:
        raise RuntimeError("No usable daily data to train on.")
    return pd.concat(frames).sort_index()


def build_intraday_dataset(intra: dict[str, pd.DataFrame], mkt: pd.DataFrame | None = None) -> pd.DataFrame:
    frames = []
    keep = INTRADAY_FEATURES + ["target", "fwd_ret"]
    for t, df in intra.items():
        if len(df) < 500:
            log.warning("Skipping %s: only %d intraday bars", t, len(df))
            continue
        f = intraday_features(df, mkt).iloc[30:][keep].astype("float32")  # ~1/4 of the memory
        f["ticker"] = t
        frames.append(f)
    if not frames:
        raise RuntimeError("No usable intraday data to train on.")
    return pd.concat(frames).sort_index()


def _should_promote(name: str, new: dict) -> tuple[bool, str]:
    cur = load(name)
    if cur is None:
        return True, "no current model"
    old = cur["metrics"]
    if old.get("eval_method") != EVAL_METHOD:
        return True, "current model was evaluated with an older method"
    changed = set(cur.get("features", [])) != set(new.get("features", []))
    # A new feature set is NOT a reason to accept a worse model: it is held to the same bar.
    # Compared on the watchlist stocks when available: a model trained on 200 stocks must beat
    # the current one on the stocks you actually trade, not on an easier/different test set.
    new_auc, old_auc = edge_auc(new), edge_auc(old)
    where = " on your watchlist stocks" if new.get("auc_watchlist") is not None else ""
    if new_auc is None or np.isnan(new_auc):
        return False, "new AUC undefined"
    note = " (new feature set)" if changed else ""
    if new_auc >= old_auc - PROMOTE_TOLERANCE:
        return True, f"AUC{where} {new_auc:.4f} vs current {old_auc:.4f}{note}"
    return False, f"AUC{where} {new_auc:.4f} is worse than current {old_auc:.4f}{note}"


def train(name: str, data: pd.DataFrame, feats: list[str], ret_col: str, focus: list[str] | None = None) -> dict:
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=feats + ["target", ret_col])
    metrics = _evaluate(data, feats, ret_col, focus=focus)
    model = _make_model().fit(data[feats], data["target"])  # refit on everything
    imp = sorted(zip(feats, model.feature_importances_.tolist()), key=lambda x: -x[1])
    metrics.update({
        "model": name, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "rows_total": int(len(data)), "tickers": sorted(data["ticker"].unique().tolist()),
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
    out = {"daily": train("daily", build_daily_dataset(daily, mkt), DAILY_FEATURES, "next_intraday_ret",
                          focus=wl)}

    sessions = int(cfg["history"]["intraday_days"])
    log.info("Loading %d sessions of %s bars for %d stocks + %s (archive + new downloads) ...",
             sessions, interval, len(tickers), idx)
    full = get_intraday_history(tickers + [idx], interval, sessions)
    mkt_i = full.pop(idx, None)
    n_days = len({d for df in full.values() for d in df.index.date})
    log.info("Intraday training set: %d sessions", n_days)
    out["intraday"] = train("intraday", build_intraday_dataset(full, mkt_i), INTRADAY_FEATURES, "fwd_ret",
                            focus=wl)
    TRAIN_STAMP.write_text(json.dumps({"at": datetime.now().isoformat(timespec="seconds")}))
    return out
