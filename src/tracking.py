"""Paper-trading track record for the daily picks.

For each session's picks, the real 5-minute bars after the pick are replayed:
  * the stop is hit first  -> exit at the stop
  * the target is hit first -> exit at the target
  * neither                -> exit at the session's last close
If one bar touches both, the stop is assumed first (conservative).
Picks made outside market hours ("next_session") are entered at that session's open.
Net return subtracts a round-trip cost (brokerage, STT, charges, slippage).
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from .config import DATA_DIR, STATE_DIR
from .market import IST

log = logging.getLogger(__name__)
TRACK_FILE = DATA_DIR / "track_record.csv"
COLS = ["session", "ticker", "mode", "generated_at", "score", "prob", "entry_time", "entry", "stop",
        "target", "outcome", "exit_time", "exit", "ret_pct", "net_ret_pct"]


def picks_file(session) -> "Path":  # noqa: F821
    return STATE_DIR / f"picks_{pd.Timestamp(session):%Y%m%d}.json"


def evaluate_pick(p: dict, bars: pd.DataFrame, mode: str, generated_at: pd.Timestamp,
                  cost_pct: float) -> dict:
    """Replays one pick over that session's 5-minute bars."""
    row = {k: p.get(k) for k in ("ticker", "score", "prob")}
    row.update(mode=mode, generated_at=generated_at.isoformat())
    if bars is None or bars.empty:
        return {**row, "outcome": "no_data"}
    if mode == "live":
        # Bars that start after the pick was made; the bar in progress at that moment is skipped.
        after = bars[bars.index > generated_at.floor("5min")]
        entry, stop, target = float(p["entry"]), float(p["stop"]), float(p["target"])
        entry_time = generated_at
    else:
        # Next-session pick: enter at the open, keep the same risk distances from the reference price.
        after = bars
        entry = float(bars["Open"].iloc[0])
        shift = entry - float(p["entry"])
        stop, target = float(p["stop"]) + shift, float(p["target"]) + shift
        entry_time = bars.index[0]
    if after.empty:
        return {**row, "outcome": "no_data"}
    outcome, exit_px, exit_time = "close", float(after["Close"].iloc[-1]), after.index[-1]
    for ts, b in after.iterrows():
        if b["Low"] <= stop:
            outcome, exit_px, exit_time = "stop", stop, ts
            break
        if b["High"] >= target:
            outcome, exit_px, exit_time = "target", target, ts
            break
    ret = (exit_px / entry - 1) * 100
    return {**row, "entry_time": pd.Timestamp(entry_time).isoformat(), "entry": round(entry, 2),
            "stop": round(stop, 2), "target": round(target, 2), "outcome": outcome,
            "exit_time": pd.Timestamp(exit_time).isoformat(), "exit": round(exit_px, 2),
            "ret_pct": round(ret, 3), "net_ret_pct": round(ret - cost_pct, 3)}


def evaluate_session(session, intra: dict[str, pd.DataFrame], cost_pct: float = 0.1) -> list[dict]:
    """Evaluates the saved picks for one session and records them. Returns the rows."""
    f = picks_file(session)
    if not f.exists():
        return []
    pj = json.loads(f.read_text())
    day = pd.Timestamp(session).date()
    mode = pj.get("mode", "live")
    gen = pd.Timestamp(pj["generated_at"])
    gen = gen.tz_localize(IST) if gen.tzinfo is None else gen.tz_convert(IST)
    rows = []
    for p in pj.get("picks", []):
        df = intra.get(p["ticker"])
        bars = df[df.index.date == day] if df is not None and not df.empty else None
        r = evaluate_pick(p, bars, mode, gen, cost_pct)
        r["session"] = day.isoformat()
        rows.append(r)
    record(rows, day.isoformat())
    return rows


def record(rows: list[dict], session: str) -> None:
    """Replaces this session's rows in the track record (re-running is safe)."""
    old = load()
    if not old.empty:
        old = old[old["session"] != session]
    new = pd.DataFrame(rows, columns=COLS) if rows else pd.DataFrame(columns=COLS)
    out = pd.concat([old, new], ignore_index=True) if not old.empty else new
    out.sort_values(["session", "ticker"]).to_csv(TRACK_FILE, index=False)


def load() -> pd.DataFrame:
    if not TRACK_FILE.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(TRACK_FILE)


def stats(df: pd.DataFrame | None = None, last_sessions: int | None = None) -> dict:
    df = load() if df is None else df
    df = df[df["outcome"].isin(["stop", "target", "close"])] if not df.empty else df
    if last_sessions and not df.empty:
        keep = sorted(df["session"].unique())[-last_sessions:]
        df = df[df["session"].isin(keep)]
    if df.empty:
        return {"trades": 0}
    net = df["net_ret_pct"].astype(float)
    per_session = df.groupby("session")["net_ret_pct"].mean()
    return {"trades": int(len(df)), "sessions": int(df["session"].nunique()),
            "win_rate": float((net > 0).mean()), "target_rate": float((df["outcome"] == "target").mean()),
            "stop_rate": float((df["outcome"] == "stop").mean()), "avg_net_pct": float(net.mean()),
            "cum_net_pct": float(per_session.sum()), "best_pct": float(net.max()),
            "worst_pct": float(net.min()),
            "first": str(df["session"].min()), "last": str(df["session"].max())}


def format_session(rows: list[dict]) -> str:
    done = [r for r in rows if r.get("outcome") in ("stop", "target", "close")]
    if not done:
        return ""
    icon = {"target": "🎯", "stop": "🛑", "close": "⏹"}
    lines = ["<b>Today's picks (paper trade)</b>"]
    for r in done:
        lines.append(f"{icon[r['outcome']]} {r['ticker'].replace('.NS', '')}: {r['outcome']} "
                     f"{r['net_ret_pct']:+.2f}% net")
    avg = np.mean([r["net_ret_pct"] for r in done])
    lines.append(f"Average {avg:+.2f}% per pick after costs")
    return "\n".join(lines)
