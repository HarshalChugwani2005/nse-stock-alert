import os
import pandas as pd
import pytest

from src.fsutil import atomic_write, atomic_write_csv, atomic_write_json, read_json


def test_atomic_write_json_and_read_json(tmp_path):
    p = tmp_path / "state.json"
    atomic_write_json(p, {"ok": True, "n": 42})
    assert read_json(p) == {"ok": True, "n": 42}
    assert read_json(tmp_path / "missing.json", {"fallback": 1}) == {"fallback": 1}

    # Truncated / corrupt JSON returns default instead of raising
    p.write_text('{"ok": true, "n": ', encoding="utf-8")
    assert read_json(p, {"fallback": 2}) == {"fallback": 2}


def test_atomic_write_preserves_previous_file_on_partial_write_failure(tmp_path, monkeypatch):
    p = tmp_path / "state.json"
    atomic_write_json(p, {"version": 1})

    def fail_replace(src, dst):
        raise OSError("simulated crash before replace")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated crash"):
        atomic_write(p, '{"version": 2}')

    assert read_json(p) == {"version": 1}
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_write_csv(tmp_path):
    p = tmp_path / "trades.csv"
    df = pd.DataFrame([{"ticker": "TCS.NS", "net_pct": 0.5}])
    atomic_write_csv(df, p, index=False)
    loaded = pd.read_csv(p)
    assert len(loaded) == 1 and loaded.iloc[0]["ticker"] == "TCS.NS"
