import json

import numpy as np
import pandas as pd

from src import model, store, tracking
from src.market import IST

PICK = {"ticker": "X.NS", "entry": 100.0, "stop": 99.0, "target": 101.5, "score": 0.6, "prob": 0.55}
GEN = pd.Timestamp("2026-11-04 09:35", tz=IST)


def test_pick_hits_target(bars):
    b = bars("2026-11-04", np.linspace(100, 102, 75))
    r = tracking.evaluate_pick(PICK, b, "live", GEN, cost_pct=0.1)
    assert r["outcome"] == "target" and r["exit"] == 101.5
    assert abs(r["net_ret_pct"] - (1.5 - 0.1)) < 1e-6
    assert pd.Timestamp(r["exit_time"]) > GEN


def test_pick_stopped_and_stop_first_when_both_touched(bars):
    b = bars("2026-11-04", np.linspace(100, 97, 75))
    assert tracking.evaluate_pick(PICK, b, "live", GEN, 0.1)["outcome"] == "stop"
    wide = bars("2026-11-04", np.full(75, 100.0), spread=3.0)   # every bar touches both
    assert tracking.evaluate_pick(PICK, wide, "live", GEN, 0.1)["outcome"] == "stop"


def test_pick_exits_at_close_and_ignores_bars_before_pick(bars):
    close = np.r_[np.full(4, 90.0), np.full(71, 100.2)]          # early bars below the stop
    r = tracking.evaluate_pick(PICK, bars("2026-11-04", close), "live", GEN, 0.1)
    assert r["outcome"] == "close" and r["exit"] == 100.2


def test_next_session_pick_enters_at_open(bars):
    b = bars("2026-11-05", np.full(75, 110.0))
    r = tracking.evaluate_pick(PICK, b, "next_session", GEN, 0.0)
    assert r["entry"] == 110.0 and r["stop"] == 109.0 and r["target"] == 111.5 and r["outcome"] == "close"


def test_evaluate_session_records_once(sandbox, bars):
    (sandbox["dir"] / "picks_20261104.json").write_text(json.dumps(
        {"generated_at": GEN.isoformat(), "mode": "live", "picks": [PICK]}))
    intra = {"X.NS": bars("2026-11-04", np.linspace(100, 102, 75))}
    tracking.evaluate_session("2026-11-04", intra, 0.1)
    tracking.evaluate_session("2026-11-04", intra, 0.1)          # re-run replaces, doesn't duplicate
    df = tracking.load()
    assert len(df) == 1 and df["outcome"].iloc[0] == "target"
    st = tracking.stats()
    assert st["trades"] == 1 and st["win_rate"] == 1.0


def test_store_merges_and_dedupes(sandbox, bars):
    d1 = bars("2026-11-02", np.full(75, 1.0))
    d2 = bars("2026-11-03", np.full(75, 2.0))
    assert store.save_intraday({"X.NS": pd.concat([d1, d2])}, "5m") == 150
    assert store.save_intraday({"X.NS": d2}, "5m") == 0         # nothing new
    merged = store.merged_history({"X.NS": bars("2026-11-03", np.full(75, 3.0))}, "5m")["X.NS"]
    assert len(merged) == 150 and merged["Close"].iloc[-1] == 3.0   # fresh wins on overlap
    assert store.archive_summary("5m")["sessions"] == 2


def _synthetic(n_days=400, tickers=4, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    idx = pd.bdate_range("2023-01-02", periods=n_days)
    for t in range(tickers):
        x = rng.normal(size=(n_days, 3))
        y = (x[:, 0] + rng.normal(scale=2, size=n_days) > 0).astype(float)
        frames.append(pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "target": y,
                                    "ret": (y - 0.5) / 100, "ticker": f"T{t}"}, index=idx))
    return pd.concat(frames).sort_index()


def test_walk_forward_finds_real_signal_and_reports_folds():
    m = model._evaluate(_synthetic(), ["a", "b", "c"], "ret")
    assert m["eval_method"] == model.EVAL_METHOD and len(m["folds"]) == 4
    assert m["auc"] > 0.6                       # feature 'a' really predicts the target
    assert m["up_rate_top20pct"] > m["up_rate_bottom20pct"]


def test_promotion_rule(monkeypatch):
    cur = {"metrics": {"eval_method": model.EVAL_METHOD, "picks_net_pct": 0.10}, "features": ["a"]}
    monkeypatch.setattr(model, "load", lambda name: cur)
    assert model._should_promote("daily", {"picks_net_pct": 0.11, "features": ["a"]})[0]
    assert model._should_promote("daily", {"picks_net_pct": 0.085, "features": ["a"]})[0]  # within tolerance
    assert not model._should_promote("daily", {"picks_net_pct": 0.05, "features": ["a"]})[0]
    assert not model._should_promote("daily", {"picks_net_pct": 0.0, "features": ["b"]})[0]  # new features, worse
    ok, why = model._should_promote("daily", {"picks_net_pct": 0.12, "features": ["b"]})
    assert ok and "new feature set" in why                                           # new features and as good
    assert not model._should_promote("daily", {"auc": 0.6, "features": ["a"]})[0]    # no profit metric
    cur["metrics"]["eval_method"] = "old"
    assert model._should_promote("daily", {"picks_net_pct": -1.0, "features": ["a"]})[0]  # old method: replace


def test_intraday_training_end_to_end_on_synthetic_bars(tmp_path, monkeypatch):
    """build_intraday_dataset -> train(): categorical tickers, inf/NaN filtering, metrics and save."""
    from src import model as mdl
    monkeypatch.setattr(mdl, "MODEL_DIR", tmp_path)
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2026-06-01", periods=40)
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=15 + 5 * i) for d in days for i in range(75)]
                           ).tz_localize(IST)

    def bars(seed):
        r = np.random.default_rng(seed)
        c = 100 * np.exp(np.cumsum(r.normal(0, 0.002, len(idx))))
        return pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c,
                             "Volume": r.integers(1_000, 5_000, len(idx)).astype(float)}, index=idx)

    data = mdl.build_intraday_dataset({f"S{i}.NS": bars(i) for i in range(4)}, bars(99))
    assert str(data["ticker"].dtype) == "category"
    data.iloc[0, 0] = np.inf                                      # must be filtered, not crash LightGBM
    m = mdl.train("intraday", data, mdl.INTRADAY_FEATURES, "rel_fwd_ret", focus=["S0.NS", "S1.NS"])
    assert m["promoted"] and (tmp_path / "intraday.joblib").exists()
    assert m["tickers"] == ["S0.NS", "S1.NS", "S2.NS", "S3.NS"] and m["rows_total"] < len(data)
    assert 0.0 <= m["auc"] <= 1.0
