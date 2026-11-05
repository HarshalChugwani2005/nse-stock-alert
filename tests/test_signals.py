import numpy as np

from src import signals as sg

VCFG = {"spike_ratio": 3.0, "move_pct_15min": 1.0, "day_move_pct": 3.0}


def _with_vol_ratio(df, ratio=1.0):
    df = df.copy()
    df["vol_ratio"] = ratio
    return df


def test_fast_move_fires_once_while_move_continues(bars):
    close = np.r_[np.full(34, 100.0), [100.5, 101.2, 101.4, 101.6, 101.8, 102.0]]
    f = _with_vol_ratio(bars("2026-11-04", close))
    fires = [sum(s["kind"] == "fast_move" for s in sg.volume_moves("X", f.iloc[:n], None, VCFG))
             for n in range(36, 41)]
    assert fires == [1, 0, 0, 0, 0]


def test_day_move_is_once_per_day(bars):
    f = _with_vol_ratio(bars("2026-11-04", np.full(30, 104.0)))
    out = [s for s in sg.volume_moves("X", f, 100.0, VCFG) if s["kind"] == "day_move"]
    assert len(out) == 1 and out[0]["once_per_day"] and out[0]["key"].endswith("2026-11-04")


def test_volume_spike(bars):
    f = _with_vol_ratio(bars("2026-11-04", np.full(30, 100.0)), ratio=4.0)
    assert any(s["kind"] == "volume" for s in sg.volume_moves("X", f, None, VCFG))


def test_price_levels_need_a_real_cross():
    lv = [{"ticker": "X", "above": 100, "below": 90}]
    assert sg.price_levels("X", 105, None, lv, "d") == []          # no previous price: no alert
    assert sg.price_levels("X", 105, 104, lv, "d") == []           # already above: no alert
    assert len(sg.price_levels("X", 101, 99, lv, "d")) == 1        # crossed up
    assert sg.price_levels("X", 89, 91, lv, "d")[0]["direction"] == "down"
    assert sg.price_levels("Y", 101, 99, lv, "d") == []            # other ticker


def _s(kind, d):
    return sg._sig("X", kind, d, 100, kind)


def test_confluence_rules():
    c = {"min_signals": 2}
    assert sg.confluence("X", [_s("vwap", "up")], [], c) == []
    r = sg.confluence("X", [_s("vwap", "up")], [_s("volume", "up")], c)
    assert len(r) == 1 and r[0]["kind"] == "confluence" and "2 signals agree" in r[0]["message"]
    assert sg.confluence("X", [_s("vwap", "up")], [_s("volume", "down")], c) == []
    assert sg.confluence("X", [], [_s("vwap", "up"), _s("volume", "up")], c) == []
    assert sg.confluence("X", [_s("vwap", "up")], [_s("vwap", "up")], c) == []  # same kind twice ≠ 2 kinds
    assert [s["kind"] for s in sg.confluence("X", [_s("level", "up")], [], c)] == ["level"]
    assert [s["kind"] for s in sg.confluence("X", [_s("day_move", "down")], [], c)] == ["day_move"]


def test_ml_signal_muted_when_model_has_no_skill():
    cfg = {"up_threshold": 0.6, "down_threshold": 0.4, "min_test_auc": 0.52}
    assert sg.ml_signal("X", 0.7, 100, cfg, model_auc=0.51) == []
    assert sg.ml_signal("X", 0.7, 100, cfg, model_auc=0.55)[0]["direction"] == "up"
    assert sg.ml_signal("X", 0.3, 100, cfg, model_auc=0.55)[0]["direction"] == "down"
