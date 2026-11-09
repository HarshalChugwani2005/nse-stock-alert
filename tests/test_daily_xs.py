"""Cross-sectional daily features and the relative label; live picks must compute exactly
the features the model was trained on."""
import copy
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src import model as mdl
from src import picks
from src.config import load_config
from src.features import DAILY_MODEL_FEATURES, add_cross_sectional, relative_label
from src.market import IST


def _daily(seed, n=400, end="2026-11-04"):
    r = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n).tz_localize(IST)
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.015, n)))
    o = c * (1 + r.normal(0, 0.003, n))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.01, "Low": np.minimum(o, c) * 0.99,
                         "Close": c, "Volume": r.integers(10_000, 50_000, n).astype(float)}, index=idx)


def test_ranks_sector_relative_and_label():
    day = pd.Timestamp("2026-11-04", tz=IST)
    p = pd.DataFrame({"ticker": ["A", "B", "C", "D"], "ret1": [0.01, 0.02, 0.03, 0.04],
                      "ret5": [0.1, 0.2, 0.3, 0.4], "ret20": [0.0] * 4, "trade_net_ret": [-0.01, 0.0, 0.02, 0.03]},
                     index=[day] * 4)
    for c in ("ret5_atr", "vol_ratio", "atr_pct", "dist_ema50", "rsi", "dist_hi252"):
        p[c] = p["ret1"]
    add_cross_sectional(p, {"A": "bank", "B": "bank", "C": "it", "D": "it"})
    assert p["xs_ret5"].tolist() == [0.25, 0.5, 0.75, 1.0]
    assert p["sec_rel_ret5"].round(4).tolist() == [-0.05, 0.05, -0.05, 0.05]
    assert relative_label(p).tolist() == [0.0, 0.0, 1.0, 1.0]      # median 0.01: beat it or not


def test_live_picks_use_the_training_features(monkeypatch, tmp_path):
    cfg = copy.deepcopy(load_config())
    wl = ["W1.NS", "W2.NS"]
    cfg["watchlist"] = wl
    stocks = {t: _daily(i) for i, t in enumerate(wl + [f"U{i}.NS" for i in range(8)])}
    mkt = _daily(99)
    sectors = {t: ("a" if i % 2 else "b") for i, t in enumerate(stocks)}
    train_set = mdl.build_daily_dataset(stocks, mkt, sectors=sectors)
    last_day = train_set.index.max()
    expected = train_set[train_set.index == last_day].set_index("ticker")[DAILY_MODEL_FEATURES]

    seen = {}

    def fake_predict(bundle, X):
        seen["X"] = X.set_index("ticker")[DAILY_MODEL_FEATURES]
        return np.full(len(X), 0.6)
    bundle = {"features": DAILY_MODEL_FEATURES, "metrics": {"picks_net_pct": 0.1, "all_net_pct": 0.0,
                                                             "eval_method": mdl.EVAL_METHOD}}
    monkeypatch.setattr(picks.mdl, "load", lambda name: bundle if name == "daily" else None)
    monkeypatch.setattr(picks.mdl, "predict", fake_predict)
    monkeypatch.setattr(picks.mdl, "sector_map", lambda cfg: sectors)
    monkeypatch.setattr(picks, "universe_daily", lambda cfg, have: {t: d for t, d in stocks.items() if t not in have})
    monkeypatch.setattr(picks, "STATE_DIR", tmp_path)
    now = datetime(2026, 11, 5, 10, 0, tzinfo=IST)               # Thursday, market open
    monkeypatch.setattr(picks, "now_ist", lambda: now)
    monkeypatch.setattr(picks, "is_market_open", lambda t: True)

    out = picks.compute_picks(cfg, {t: stocks[t] for t in wl}, mkt)
    got = seen["X"]
    assert sorted(got.index) == wl
    pd.testing.assert_frame_equal(got.sort_index().astype(float), expected.loc[wl].sort_index().astype(float),
                                  check_exact=False, rtol=1e-6)
    assert {p["ticker"] for p in out} <= set(wl)
