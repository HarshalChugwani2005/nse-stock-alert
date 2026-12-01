"""Loads config.yaml (+ secrets from .env) and exposes project paths.

Secrets (Telegram bot token and chat id) live in `.env`, never in config.yaml,
so config.yaml can be shared or committed safely.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

from .fsutil import atomic_write

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
STATE_DIR = DATA_DIR / "state"
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"
CONFIG_FILE = ROOT / "config.yaml"
EXAMPLE_CONFIG_FILE = ROOT / "config.example.yaml"
ENV_FILE = ROOT / ".env"
# (config section, key) -> environment / .env variable
SECRET_KEYS = {("telegram", "bot_token"): "TELEGRAM_BOT_TOKEN", ("telegram", "chat_id"): "TELEGRAM_CHAT_ID",
               ("upstox", "api_key"): "UPSTOX_API_KEY", ("upstox", "api_secret"): "UPSTOX_API_SECRET"}

for d in (DATA_DIR, CACHE_DIR, STATE_DIR, MODEL_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


def read_env_file(path: Path | None = None) -> dict[str, str]:
    """Minimal KEY=VALUE parser (no extra dependency)."""
    path = path or ENV_FILE
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def write_env_file(values: dict[str, str], path: Path | None = None) -> None:
    """Updates the given keys in .env, keeping any other lines."""
    path = path or ENV_FILE
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    remaining = dict(values)
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in remaining:
            out.append(f"{key}={remaining.pop(key)}")
        else:
            out.append(line)
    out += [f"{k}={v}" for k, v in remaining.items()]
    atomic_write(path, "\n".join(out) + "\n")


def _migrate_secrets(path: Path) -> None:
    """One-time move of a token/chat id found in config.yaml into .env."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    found = {env: str((cfg.get(sec) or {})[k]) for (sec, k), env in SECRET_KEYS.items()
             if (cfg.get(sec) or {}).get(k)}
    if not found:
        return
    existing = read_env_file()
    write_env_file({k: v for k, v in found.items() if not existing.get(k)})
    for sec, k in SECRET_KEYS:
        (cfg.get(sec) or {}).pop(k, None)
    _write_yaml(path, cfg)


_KEY_LINE = re.compile(r"^( *)([^\s#\-'\"][^:#]*?|'[^']*'|\"[^\"]*\"):(?:\s|$)")


def _key_paths(lines: list[str]):
    """Yields (line index, key path) for every 'key:' line of block-style YAML."""
    stack: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        m = _KEY_LINE.match(line)
        if not m:
            continue
        ind, key = len(m.group(1)), m.group(2).strip().strip("'\"")
        while stack and stack[-1][0] >= ind:
            stack.pop()
        stack.append((ind, key))
        yield i, tuple(k for _, k in stack)


def _comment_blocks(text: str) -> tuple[dict[tuple, list[str]], list[str]]:
    """Full-line comments (with their blank lines) found directly above each key, and at the end."""
    lines = text.splitlines()
    keyed = dict(_key_paths(lines))
    blocks, pending = {}, []
    for i, line in enumerate(lines):
        st = line.strip()
        if not st or st.startswith("#"):
            pending.append(line.rstrip())
            continue
        if i in keyed and any(x.strip() for x in pending):
            blocks[keyed[i]] = pending
        pending = []
    tail = pending if any(x.strip() for x in pending) else []
    return blocks, tail


def _write_yaml(path: Path, data: dict) -> None:
    """Writes config.yaml with PyYAML, then puts every full-line comment back above the key it
    was above before (comments at the end of a value line are not kept)."""
    out = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    try:
        blocks, tail = _comment_blocks(path.read_text(encoding="utf-8")) if path.exists() else ({}, [])
    except OSError:
        blocks, tail = {}, []
    if blocks or tail:
        lines = out.splitlines()
        at = dict(_key_paths(lines))
        merged = []
        for i, line in enumerate(lines):
            merged += blocks.get(at.get(i), [])
            merged.append(line)
        out = "\n".join(merged + tail) + "\n"
    atomic_write(path, out)


# Defaults for settings added after the first release, so older config.yaml files keep working.
DEFAULTS = {
    "extra_holidays": [],
    "telegram": {"commands": True},
    # All data comes from Upstox: bars need no login; live prices (LTP) need today's login.
    # stream: real-time prices over Upstox's WebSocket (falls back to polling every ltp_seconds).
    "data": {"ltp_seconds": 5, "bar_settle_seconds": 3, "stream": True, "stream_tick_seconds": 1},
    "upstox": {"redirect_uri": "http://127.0.0.1:5055/upstox/callback", "login_reminder_at": "08:30"},
    "reports": {"premarket_brief": True, "brief_at": "09:05", "eod_summary": True, "eod_at": "15:35"},
    "tracking": {"cost_pct": 0.1, "live_alerts": True},
    # Models learn from the watchlist + this index (more examples); judged on the watchlist.
    "training": {"universe": "nifty200"},
    # One pinned Telegram message, edited in place during the session.
    "board": {"enabled": True, "every_seconds": 60, "pin": True},
    # Market-wide scanner: live snapshot of a whole NSE index, hot stocks join the full scan.
    "scanner": {"enabled": True, "universe": "nifty200", "every_seconds": 30, "no_login_every_minutes": 5,
                "min_turnover_cr": 25, "min_rvol": 2.0, "min_move_atr": 1.0, "max_promoted": 10,
                "hold_minutes": 45, "skip_first_minutes": 5, "alert": True},
    # Stale-feed alarm: tells you when live data stops arriving during market hours.
    "health": {"enabled": True, "stale_seconds": 60, "frozen_minutes": 3, "bars_grace_minutes": 5,
               "scan_fail_minutes": 5},
    # BUY / SELL / AVOID call per stock (dashboard, alerts, /verdict).
    "verdict": {"enabled": True, "min_score": 3, "stop_atr_mult": 1.5, "target_atr_mult": 2.5,
                "no_new_trades_after": "14:45", "min_vol_ratio": 0.3, "min_stop_pct": 0.5,
                "require_trend_align": True, "require_market_align": True, "alert": True},
    # Intraday trade signals (src/trader.py): entries, exits and a paper-trade forward record.
    # Limits: max_same_side open in one direction; no new entries after -max_daily_loss_pct summed or
    # max_stops_per_day stops. model_veto_prob: a contrary model reading this strong blocks an entry (0 = off).
    "trading": {"enabled": True, "mode": "auto", "long": True, "short": True, "max_open": 5,
                "max_same_side": 2, "max_trades_per_day": 10, "max_daily_loss_pct": 1.5,
                "max_stops_per_day": 3, "start_after": "09:30", "no_new_after": "14:45",
                "square_off_at": "15:15", "exit_on_reverse": True, "exit_on_model": True,
                "require_model_agree": True, "model_veto_prob": 0, "live_min_sessions": 20,
                "live_min_trades": 40, "live_min_avg_net_pct": 0.05,
                # Round-trip cost of an intraday trade (src/trader.py cost_breakdown); model: flat
                # uses tracking.cost_pct instead.
                "costs": {"model": "charges", "capital_per_trade": 100000, "brokerage_per_order": 20.0,
                          "brokerage_max_pct": 0.03, "stt_sell_pct": 0.025, "exchange_pct": 0.00297,
                          "sebi_pct": 0.0001, "stamp_buy_pct": 0.003, "gst_pct": 18.0,
                          "slippage_pct_per_side": 0.05}},
    # Picks need a proven edge: top picks' net return per trade (walk-forward, after costs) >= this %.
    "daily_picks": {"min_test_auc": 0.52, "require_model_edge": True, "min_edge_net_pct": 0.0},
    # Monthly momentum swing portfolio (src/swing.py): delivery trades, cost_pct = round trip.
    # buffer_n: keep existing holdings while ranked within top buffer_n (20 cuts turnover vs hard top-10 cut).
    "swing": {"enabled": True, "strategy": "momentum 12-1m", "hold_days": 20, "top_n": 10, "cost_pct": 0.3,
              "send_at": "16:00", "require_edge": True, "min_calendar_share": 0.6,
              "buffer_n": 20, "regime_filter": False, "below_ma_exposure": 0.5, "score": "raw",
              "universe_mode": "index", "turnover_top_n": 100, "turnover_window_days": 126,
              # Short-term capital gains tax rate (verify current Indian STCG rate; all holds treated as <12m).
              "tax_rate": 0.20, "regime_mode": "rebalance"},
    "signals": {
        "quiet_after_open_minutes": 15,
        "confluence": {"enabled": True, "min_signals": 2, "window_minutes": 15},
        "technical": {"timeframe": "5m", "rsi_cross": True},
    },
}


def _merge_defaults(cfg: dict, defaults: dict) -> dict:
    for k, v in defaults.items():
        if isinstance(v, dict):
            node = cfg.get(k)
            if not isinstance(node, dict):
                node = cfg[k] = {}
            _merge_defaults(node, v)
        else:
            cfg.setdefault(k, v)
    return cfg


def _is_valid_hhmm(val) -> bool:
    """True for 'HH:MM' strings (00:00..23:59) or YAML 1.1 base-60 ints (0..1439)."""
    if isinstance(val, int) and not isinstance(val, bool):
        return 0 <= val < 24 * 60
    if isinstance(val, str) and re.fullmatch(r"\d{1,2}:\d{2}", val.strip()):
        h, m = map(int, val.strip().split(":"))
        return 0 <= h < 24 and 0 <= m < 60
    return False


def validate_config(cfg: dict) -> list[str]:
    """Returns a list of validation error strings for cfg (empty list means valid)."""
    if not isinstance(cfg, dict):
        return ["config root must be a YAML mapping"]
    errors: list[str] = []

    wl = cfg.get("watchlist")
    if wl is not None:
        if not isinstance(wl, list) or any(not isinstance(s, str) or not s.strip() or " " in s.strip() for s in wl):
            errors.append("watchlist must be a list of ticker strings without spaces (e.g. RELIANCE.NS)")

    for sec, key, lo in (
        ("history", "daily_years", 1),
        ("history", "intraday_days", 1),
        ("live", "poll_seconds", 1),
        ("live", "alert_cooldown_minutes", 0),
        ("data", "ltp_seconds", 1),
        ("data", "bar_settle_seconds", 0),
        ("data", "stream_tick_seconds", 1),
        ("tracking", "cost_pct", 0),
        ("trading", "max_open", 0),
        ("trading", "max_same_side", 0),
        ("trading", "max_trades_per_day", 0),
        ("trading", "max_daily_loss_pct", 0),
        ("trading", "max_stops_per_day", 0),
        ("verdict", "min_score", 1),
    ):
        node = cfg.get(sec)
        if isinstance(node, dict) and key in node and node[key] is not None:
            v = node[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < lo:
                errors.append(f"{sec}.{key} must be a number >= {lo} (got {v!r})")

    for sec, key, allowed in (
        ("scanner", "universe", {"nifty50", "nifty100", "nifty200", "nifty500"}),
        ("training", "universe", {"nifty50", "nifty100", "nifty200", "nifty500", "watchlist"}),
        ("trading", "mode", {"auto", "paper", "live"}),
    ):
        node = cfg.get(sec)
        if isinstance(node, dict) and node.get(key) is not None:
            v = str(node[key]).lower()
            if v not in allowed:
                errors.append(f"{sec}.{key} must be one of {sorted(allowed)} (got {node[key]!r})")

    tf = ((cfg.get("signals") or {}).get("technical") or {}).get("timeframe")
    if tf is not None and str(tf) not in {"5m", "15m", "30m", "1h"}:
        errors.append(f"signals.technical.timeframe must be 5m/15m/30m/1h (got {tf!r})")

    for sec, key in (
        ("reports", "brief_at"),
        ("reports", "eod_at"),
        ("upstox", "login_reminder_at"),
        ("trading", "start_after"),
        ("trading", "no_new_after"),
        ("trading", "square_off_at"),
        ("verdict", "no_new_trades_after"),
        ("swing", "send_at"),
    ):
        node = cfg.get(sec)
        if isinstance(node, dict) and node.get(key) is not None and not _is_valid_hhmm(node[key]):
            errors.append(f"{sec}.{key} must be 'HH:MM' (got {node[key]!r})")

    return errors


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else CONFIG_FILE
    if path == CONFIG_FILE and not path.exists() and EXAMPLE_CONFIG_FILE.exists():
        path.write_text(EXAMPLE_CONFIG_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    _migrate_secrets(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    _merge_defaults(cfg, DEFAULTS)
    errors = validate_config(cfg)
    if errors:
        raise ValueError("Invalid config.yaml: " + "; ".join(errors))

    env = read_env_file()
    for (sec, k), name in SECRET_KEYS.items():
        if not isinstance(cfg.get(sec), dict):
            cfg[sec] = {}
        cfg[sec][k] =str(os.getenv(name) or env.get(name) or "")
    return cfg


def save_config(cfg: dict, path: str | Path | None = None) -> None:
    """Writes config.yaml without secrets; tokens/keys go to .env."""
    errors = validate_config(cfg)
    if errors:
        raise ValueError("Invalid config.yaml: " + "; ".join(errors))
    path = Path(path) if path else CONFIG_FILE
    secrets = {name: str((cfg.get(sec) or {}).get(k) or "") for (sec, k), name in SECRET_KEYS.items()}
    # Only persist secrets that didn't come from real environment variables.
    to_file = {name: v for name, v in secrets.items() if os.getenv(name) != v}
    if to_file:
        write_env_file(to_file)
    clean = dict(cfg)
    for sec in {s for s, _ in SECRET_KEYS}:
        if isinstance(cfg.get(sec), dict):
            clean[sec] = {k: v for k, v in cfg[sec].items() if (sec, k) not in SECRET_KEYS}
    _write_yaml(path, clean)
