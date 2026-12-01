from datetime import datetime, time

import pandas as pd
import yaml

from src import config
from src.data import interval_minutes, resample_bars
from src.live import parse_hhmm
from src.market import IST, _holidays, is_market_open, is_trading_day, next_open, session_finished_today
from src.picks import target_session


def dt(s):
    return datetime.fromisoformat(s).replace(tzinfo=IST)


def test_holidays_and_sessions():
    assert len(_holidays(2026)) >= 12
    assert not is_trading_day(dt("2026-11-10 10:00"))          # NSE holiday
    assert not is_trading_day(dt("2026-11-07 10:00"))          # Saturday
    assert is_market_open(dt("2026-11-04 10:00"))
    assert not is_market_open(dt("2026-11-04 15:31"))
    assert next_open(dt("2026-11-09 16:00")) == dt("2026-11-11 09:15")
    assert session_finished_today(dt("2026-11-04 16:00"))
    assert not session_finished_today(dt("2026-11-04 15:40"))


def test_target_session():
    assert target_session(dt("2026-11-04 08:00")).isoformat() == "2026-11-04"
    assert target_session(dt("2026-11-04 11:00")).isoformat() == "2026-11-04"
    assert target_session(dt("2026-11-04 21:00")).isoformat() == "2026-11-05"
    assert target_session(dt("2026-11-09 21:00")).isoformat() == "2026-11-11"   # skips the holiday


def test_parse_hhmm_handles_yaml_base60():
    assert parse_hhmm("09:05", "00:00") == time(9, 5)
    assert parse_hhmm(935, "00:00") == time(15, 35)   # YAML 1.1 reads unquoted 15:35 as 935
    assert parse_hhmm("junk", "15:35") == time(15, 35)


def test_resample_15m_aligned(bars):
    a = bars("2026-11-03", [1.0] * 75)
    b = bars("2026-11-04", [2.0] * 10)
    r = resample_bars(pd.concat([a, b]), 15)
    assert r.index[0].strftime("%H:%M") == "09:15" and r["Volume"].iloc[0] == 3000
    assert len(r) == 25 + 4
    assert interval_minutes("15m") == 15 and interval_minutes("1h") == 60


def test_secrets_go_to_env_not_yaml(sandbox, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    path = sandbox["dir"] / "config.yaml"
    path.write_text(yaml.safe_dump({"watchlist": ["X.NS"], "telegram": {"enabled": True,
                                    "bot_token": "123:ABC", "chat_id": "42"}}))
    cfg = config.load_config(path)                       # migrates the secrets
    assert cfg["telegram"]["bot_token"] == "123:ABC" and cfg["telegram"]["chat_id"] == "42"
    assert "123:ABC" not in path.read_text()
    assert "TELEGRAM_BOT_TOKEN=123:ABC" in config.ENV_FILE.read_text()
    cfg["telegram"]["chat_id"] = "99"
    config.save_config(cfg, path)
    assert "99" not in path.read_text() and "TELEGRAM_CHAT_ID=99" in config.ENV_FILE.read_text()
    assert cfg["signals"]["confluence"]["min_signals"] == 2   # defaults merged


def test_load_config_copies_example_when_missing(sandbox, monkeypatch):
    cfg_path = sandbox["dir"] / "config.yaml"
    ex_path = sandbox["dir"] / "config.example.yaml"
    ex_path.write_text(yaml.safe_dump({"watchlist": ["INFY.NS"]}), encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_FILE", cfg_path)
    monkeypatch.setattr(config, "EXAMPLE_CONFIG_FILE", ex_path)
    assert not cfg_path.exists()
    cfg = config.load_config()
    assert cfg_path.exists()
    assert cfg["watchlist"] == ["INFY.NS"]
    assert cfg["trading"]["max_open"] == 5


def test_validate_config_catches_bad_values(sandbox):
    import pytest

    path = sandbox["dir"] / "config.yaml"
    path.write_text(yaml.safe_dump({"watchlist": ["TCS.NS"], "trading": {"max_open": -1, "mode": "bogus"},
                                    "reports": {"brief_at": "25:99"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid config.yaml"):
        config.load_config(path)

    with pytest.raises(ValueError, match="Invalid config.yaml"):
        config.save_config({"watchlist": ["BAD TICKER"]}, path)

    assert config.validate_config({"watchlist": ["TCS.NS"], "trading": {"start_after": 570}}) == []
