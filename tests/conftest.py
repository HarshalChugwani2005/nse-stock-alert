"""Shared fixtures. Tests never touch the network or your real data/, models/ or .env files."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.market import IST  # noqa: E402


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Redirects every file the code writes into a temp folder and captures Telegram sends."""
    from src import alerts, bot, config, data, health, live, pickwatch, scanner, store, tracking, trader
    monkeypatch.setattr(data, "DAILY_DIR", tmp_path / "history" / "1d")
    monkeypatch.setattr(alerts, "ALERT_LOG", tmp_path / "alerts.csv")
    monkeypatch.setattr(live, "LATEST_FILE", tmp_path / "latest.json")
    monkeypatch.setattr(live, "HEARTBEAT_FILE", tmp_path / "heartbeat")
    monkeypatch.setattr(scanner, "SCANNER_FILE", tmp_path / "scanner.json")
    monkeypatch.setattr(scanner, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(pickwatch, "LIVE_FILE", tmp_path / "picks_live.json")
    monkeypatch.setattr(health, "HEALTH_FILE", tmp_path / "health.json")
    monkeypatch.setattr(alerts, "COOLDOWN_FILE", tmp_path / "cooldown.json")
    monkeypatch.setattr(alerts, "OUTBOX_FILE", tmp_path / "telegram_outbox.json")
    monkeypatch.setattr(tracking, "TRACK_FILE", tmp_path / "track_record.csv")
    monkeypatch.setattr(tracking, "STATE_DIR", tmp_path)
    monkeypatch.setattr(store, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(live, "ENGINE_STATE", tmp_path / "engine_state.json")
    monkeypatch.setattr(bot, "LAST_CHAT_FILE", tmp_path / "last_seen_chat.json")
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(trader, "LIVE_FILE", tmp_path / "trades_live.json")
    monkeypatch.setattr(trader, "RECORD_FILE", tmp_path / "trades.csv")
    monkeypatch.setattr(trader, "BACKTEST_FILE", tmp_path / "backtest_intraday.json")
    sent = []

    def fake_send(cfg, text):
        sent.append(text)
        return True
    monkeypatch.setattr(alerts, "send_telegram", fake_send)
    monkeypatch.setattr(live, "send_telegram", fake_send)
    return {"dir": tmp_path, "sent": sent}


def make_bars(day: str, closes, start="09:15", freq="5min", spread=0.1, volume=1000.0):
    closes = np.asarray(closes, dtype=float)
    idx = pd.date_range(f"{day} {start}", periods=len(closes), freq=freq, tz=IST)
    return pd.DataFrame({"Open": closes, "High": closes + spread, "Low": closes - spread, "Close": closes,
                         "Volume": volume}, index=idx)


@pytest.fixture
def bars():
    return make_bars
