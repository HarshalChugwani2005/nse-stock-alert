"""Web dashboard:  streamlit run dashboard.py"""
from __future__ import annotations

import json
import os

os.environ.setdefault("NSE_ALERT_ROLE", "dashboard")

import numpy as np  # noqa: E402
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import logsafe
from src import model as mdl
from src import verdict as vd
from src.alerts import ALERT_LOG
from src.config import MODEL_DIR, STATE_DIR, load_config
from src.data import get_daily, get_intraday
from src.features import intraday_features
from src.indicators import add_all
from src.market import is_market_open, market_status, next_open, now_ist

logsafe.install()
st.set_page_config(page_title="NSE Stock Alert", page_icon="📈", layout="wide")
cfg = load_config()
WL = cfg["watchlist"]
IDX = cfg.get("market_index", "^NSEI")
UP, DOWN, MUTED, LINE = "#16a34a", "#dc2626", "#64748b", "#3b82f6"
LATEST = STATE_DIR / "latest.json"
HEARTBEAT = STATE_DIR / "heartbeat"


def _bucket() -> int:
    """Cache key: a new one every minute while the market is open, every 30 min when closed."""
    import time
    return int(time.time() // (60 if is_market_open() else 1800))


@st.cache_data(ttl=1800, max_entries=16, show_spinner="Fetching prices from Upstox…")
def _intraday(tickers: tuple, days: int, bucket: int):
    return get_intraday(list(tickers), cfg["history"]["intraday_interval"], days)


def intraday(tickers: tuple, days: int = 5):
    return _intraday(tickers, days, _bucket())


def engine_snapshot(max_age_s: int = 420) -> dict | None:
    """The engine's latest scan (+ live LTP refreshes), if fresh – avoids a second download.
    With Upstox, scans run every 5 min and prices refresh every few seconds."""
    try:
        snap = json.loads(LATEST.read_text())
        last = max(pd.Timestamp(snap["updated"]), pd.Timestamp(snap.get("ltp_updated") or snap["updated"]))
        return snap if (now_ist() - last).total_seconds() <= max_age_s else None
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner="Fetching daily history…")
def daily(tickers: tuple):
    return get_daily(list(tickers), years=cfg["history"]["daily_years"])


@st.cache_resource
def _models(stamp):
    return mdl.load("intraday"), mdl.load("daily")


def models():
    f = MODEL_DIR / "intraday.joblib"
    return _models(f.stat().st_mtime if f.exists() else 0)  # reloads after retraining


def short(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "")


# ---------------------------------------------------------------- header
now = now_ist()
status = market_status(now)
c1, c2, c3 = st.columns([3, 2, 2])
c1.title("📈 NSE Stock Alert")
c2.metric("Market", status, f"Next open {next_open(now):%a %d %b %H:%M}" if status != "Open" else None,
          delta_color="off")
c3.metric("Time (IST)", f"{now:%H:%M:%S}", f"{now:%a %d %b %Y}", delta_color="off")

imodel, dmodel = models()
if imodel is None or dmodel is None:
    st.warning("Models are being trained on real market history (first run takes a few minutes). "
               "Refresh this page when the alert window says training is done.")

# Is the alert engine alive?  It touches data/state/heartbeat every loop (at most 5 min apart).
_hb = HEARTBEAT.stat().st_mtime if HEARTBEAT.exists() else 0
# time.time(), not pd.Timestamp.now().timestamp(): pandas treats the naive local time as UTC,
# which made the heartbeat look 5.5 h old in IST and the engine always "not running".
_age = (__import__("time").time() - _hb) / 60
_tg_ok = cfg["telegram"].get("enabled", True) and cfg["telegram"].get("bot_token") and cfg["telegram"].get("chat_id")
if _age < 10:
    _mute = None
    try:
        _mu = json.loads((STATE_DIR / "engine_state.json").read_text()).get("mute_until")
        _mute = pd.Timestamp(_mu) if _mu and pd.Timestamp(_mu) > now else None
    except Exception:
        pass
    st.success(f"Alert engine running · Telegram {'connected' if _tg_ok else 'off / not set up (see Settings)'}"
               + (f" · alerts muted until {_mute:%a %H:%M}" if _mute is not None else ""), icon="✅")
else:
    st.error("Alert engine is not running. Start it with start.bat (Windows) or ./start.sh (Mac/Linux); "
             "on a server:  sudo systemctl start nse-engine  (logs: journalctl -u nse-engine).",
             icon="⚠️")

from src import upstox as _up  # noqa: E402
_us = _up.status(cfg)
if _us["connected"]:
    st.caption(f"🟢 Live data: Upstox, real-time (login valid until {_us['expires_at'][11:16]} on "
               f"{_us['expires_at'][:10]})")
else:
    st.warning("Prices are Upstox **5-minute bars** (no live prices every few seconds). "
               + ("Log in to Upstox (Settings → Live data, or /upstox in Telegram) for real-time prices."
                  if _us["configured"] else "Add your Upstox API key in Settings → Live data for real-time prices."),
               icon="⏱️")

from src.health import load_saved as _health  # noqa: E402

_hs = _health() or {}
if _hs.get("problems") and is_market_open(now) and _age < 10:
    for _p in _hs["problems"].values():
        st.error(f"**{_p['title']}** since {pd.Timestamp(_p['since']):%H:%M} IST",
                 icon="📡")

tab_trades, tab_live, tab_scan, tab_chart, tab_picks, tab_track, tab_alerts, tab_model, tab_settings = st.tabs(
    ["📈 Intraday trades", "Live watchlist", "🔥 Market scanner", "Charts", "Daily picks (off)", "Picks record",
     "Alert history", "Model performance", "⚙️ Settings"])


# ---------------------------------------------------------------- intraday trades
with tab_trades:
    from src import trader as _trd
    _cost = _trd.cost_pct(cfg)
    _label, _why = _trd.mode_label(cfg)
    st.subheader("Intraday trade signals")
    st.caption("Entry when a stock's verdict turns BUY (long) or SELL (short); exit at the stop-loss, target, "
               "a reversed signal, the model turning, or the square-off time, whichever comes first. "
               f"Net = after {_cost:.2f}% round-trip costs. Nothing here places orders.")
    if _label == "PAPER":
        st.warning(f"Signals are **paper trades** until the forward record proves itself: {_why}.", icon="🧪")
    else:
        st.success(f"Signals are marked LIVE: {_why}. Still your decision; not investment advice.", icon="⚡")
    try:
        _td = json.loads(_trd.LIVE_FILE.read_text())
    except Exception:
        _td = None
    _today = _td if _td and _td.get("session") == str(now.date()) else {}
    _opn, _cls = _today.get("open", []), _today.get("closed", [])
    if _opn:
        st.markdown("**Open positions**")
        _o = pd.DataFrame(_opn)
        _o["ticker"] = _o["ticker"].map(short)
        _o["net now %"] = _o["pnl_pct"] - _cost
        _o["entry_time"] = pd.to_datetime(_o["entry_time"]).dt.strftime("%H:%M")
        st.dataframe(_o[["ticker", "side", "entry_time", "entry", "price", "stop", "target", "net now %"]]
                     .rename(columns={"ticker": "Stock", "side": "Side", "entry_time": "Entered", "entry": "Entry ₹",
                                      "price": "Now ₹", "stop": "Stop ₹", "target": "Target ₹"}),
                     hide_index=True, width="stretch",
                     column_config={"net now %": st.column_config.NumberColumn(format="%+.2f")})
    if _cls:
        st.markdown("**Closed today**")
        _c = pd.DataFrame(_cls)
        _c["ticker"] = _c["ticker"].map(short)
        _c["reason"] = _c["reason"].map(lambda r: _trd.REASON_TEXT.get(r, r))
        for col in ("entry_time", "exit_time"):
            _c[col] = pd.to_datetime(_c[col]).dt.strftime("%H:%M")
        st.dataframe(_c[["ticker", "side", "entry_time", "entry", "exit_time", "exit", "reason", "net_pct"]]
                     .rename(columns={"ticker": "Stock", "side": "Side", "entry_time": "In", "entry": "Entry ₹",
                                      "exit_time": "Out", "exit": "Exit ₹", "reason": "Exit reason",
                                      "net_pct": "Net %"}),
                     hide_index=True, width="stretch",
                     column_config={"Net %": st.column_config.NumberColumn(format="%+.2f")})
    if not _opn and not _cls:
        st.info("No trades today yet. Entries are taken between "
                f"{_trd.settings(cfg)['start_after']} and {_trd.settings(cfg)['no_new_after']} IST.")
    _rec = _trd.load_record()
    st.markdown("**Forward record**")
    if _rec.empty:
        st.caption("No closed trades yet. Check the rules on past data first with `python app.py backtest`.")
    else:
        _st = _trd.stats(_rec)
        k = st.columns(4)
        k[0].metric("Trades", f"{_st['trades']}", f"{_st['sessions']} sessions", delta_color="off")
        k[1].metric("Avg per trade, net", f"{_st['avg_net_pct']:+.3f}%")
        k[2].metric("Winners", f"{_st['win_rate'] * 100:.0f}%")
        k[3].metric("Total, net", f"{_st['sum_net_pct']:+.1f}%", help="Sum of every trade's net return.")
        _cum = _rec.sort_values("exit_time").assign(cum=lambda d: d["net_pct"].astype(float).cumsum())
        fig = go.Figure(go.Scatter(x=list(range(1, len(_cum) + 1)), y=_cum["cum"], mode="lines",
                                   line=dict(color=LINE, width=2),
                                   hovertemplate="Trade %{x}<br>Cumulative %{y:+.2f}% net<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_layout(title="Cumulative net return (% per trade, summed)", height=320,
                          margin=dict(l=10, r=10, t=50, b=10), showlegend=False,
                          yaxis=dict(ticksuffix="%", gridcolor="rgba(128,128,128,0.15)"),
                          xaxis=dict(title="trade #", showgrid=False))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.DataFrame([{"Side": k, "Trades": v["trades"], "Avg net %": v["avg_net_pct"],
                                    "Winners %": v["win_rate"] * 100} for k, v in _st["by_side"].items()]),
                     hide_index=True, column_config={"Avg net %": st.column_config.NumberColumn(format="%+.3f"),
                                                     "Winners %": st.column_config.NumberColumn(format="%.0f")})


# ---------------------------------------------------------------- live table
_VICON = {"BUY": "🟢", "SELL": "🔴", "AVOID": "⚪"}

def _rows_from_snapshot(snap: dict) -> list[dict]:
    rows = []
    extra = [t for t, r in snap["stocks"].items() if r.get("promoted") and t not in WL]
    for t in WL + extra:
        r = snap["stocks"].get(t)
        if not r:
            continue
        v = r.get("verdict") or {}
        rows.append({"Stock": short(t) + (" 🔥" if t in extra else ""),
                     "Verdict": f"{_VICON.get(v.get('action'), '')} {v.get('action', '–')}".strip(),
                     "SL ₹": v.get("stop"), "Target ₹": v.get("target"),
                     "Why": ", ".join(v.get("reasons") or []),
                     "Price ₹": r["price"], "Day %": r.get("day_chg_pct"),
                     "vs VWAP %": (r["price"] / r["vwap"] - 1) * 100 if r.get("vwap") else np.nan,
                     "RSI (5m)": r["rsi"], "Vol ×avg": r.get("vol_ratio"), "P(beats NIFTY 30m)": r.get("p_up_30m"),
                     "Last bar": pd.Timestamp(r["bar_time"]).strftime("%d %b %H:%M"),
                     "Signals now": " · ".join(r.get("signals") or [])})
    return rows


def _rows_from_bars() -> list[dict]:
    return _rows_from_bars_cached(tuple(WL), _bucket(), imodel)


@st.cache_data(ttl=1800, max_entries=4, show_spinner=False)
def _rows_from_bars_cached(_wl: tuple, bucket: int, _imodel) -> list[dict]:
    data = intraday(tuple(WL) + (IDX,))
    dd = daily(tuple(WL))
    today = now_ist().date()
    rows = []
    for t in WL:
        df = data.get(t)
        if df is None or df.empty:
            continue
        f = intraday_features(df, data.get(IDX))
        n = f.iloc[-1]
        d = dd.get(t)
        prev = float(d[d.index.date < today]["Close"].iloc[-1]) if d is not None and len(d) else np.nan
        p = float(mdl.predict(imodel, f.iloc[[-1]])[0]) if imodel is not None else np.nan
        auc = mdl.edge_auc(imodel["metrics"]) if imodel is not None else None
        now = now_ist()
        v = vd.decide(n.to_dict(), p_up=None if np.isnan(p) else p,
                      ml_ok=auc is not None and auc >= cfg["signals"]["ml"].get("min_test_auc", 0.52),
                      daily_trend_up=vd.daily_trend_up(d[d.index.date < today]) if d is not None else None,
                      mins_since_open=(now.hour * 60 + now.minute) - (9 * 60 + 15) if is_market_open(now) else None,
                      cfg=cfg.get("verdict"), ml_cfg=cfg["signals"]["ml"])
        rows.append({"Stock": short(t), "Verdict": f"{_VICON[v['action']]} {v['action']}",
                     "SL ₹": v["stop"], "Target ₹": v["target"], "Why": ", ".join(v["reasons"]),
                     "Price ₹": n["Close"], "Day %": (n["Close"] / prev - 1) * 100,
                     "vs VWAP %": n["dist_vwap"] * 100, "RSI (5m)": n["rsi"],
                     "Vol ×avg": n["vol_ratio"], "P(beats NIFTY 30m)": p, "Last bar": n.name.strftime("%d %b %H:%M")})
    return rows


@st.fragment(run_every=5)
def live_table():
    snap = engine_snapshot()
    try:
        rows = _rows_from_snapshot(snap) if snap else _rows_from_bars()
    except Exception as e:
        st.error(f"Could not reach Upstox: {e}")
        return
    if not rows:
        st.info("No data returned.")
        return
    if snap and snap.get("index"):
        ix = snap["index"]
        st.metric("NIFTY 50", f"{ix['price']:,.2f}",
                  f"{ix['day_chg_pct']:+.2f}%" if ix.get("day_chg_pct") is not None else None)
    tbl = pd.DataFrame(rows).sort_values("Day %", ascending=False)
    if "Verdict" in tbl and not tbl["Verdict"].str.contains("BUY|SELL|AVOID").any():
        st.info("No Buy / Sell / Avoid verdicts yet: the alert engine is running older code. "
                "Restart it (start.bat on the PC, or  bash deploy/update.sh --restart  on a server).")
    elif "Verdict" in tbl:
        counts = tbl["Verdict"].str.split().str[-1].value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("🟢 Buy", int(counts.get("BUY", 0)))
        c2.metric("🔴 Sell", int(counts.get("SELL", 0)))
        c3.metric("⚪ Avoid", int(counts.get("AVOID", 0)))
        show = st.segmented_control("Show", ["All", "BUY", "SELL", "AVOID"], default="All", key="verdict_filter")
        if show and show != "All":
            tbl = tbl[tbl["Verdict"].str.endswith(show)]
        tbl = tbl.assign(_o=tbl["Verdict"].str.split().str[-1].map({"BUY": 0, "SELL": 1, "AVOID": 2}))
        tbl = tbl.sort_values(["_o", "Day %"], ascending=[True, False]).drop(columns="_o")
    if snap and snap.get("ltp_updated"):
        ltp = pd.Timestamp(snap["ltp_updated"])
        src = (f"🟢 real-time Upstox prices at {ltp:%H:%M:%S} · indicators from the "
               f"{pd.Timestamp(snap['updated']):%H:%M:%S} bar scan")
    elif snap:
        src = f"Upstox 5-minute bars, engine scan at {pd.Timestamp(snap['updated']):%H:%M:%S}"
    else:
        src = "Upstox 5-minute bars, fetched by the dashboard"
    if any(r["Stock"].endswith("🔥") for r in rows):
        src += " · 🔥 = added by the market scanner"
    st.caption(f"{src} · updated {now_ist():%H:%M:%S} IST · Verdict: BUY / SELL (intraday short or exit) / "
               "AVOID from VWAP, EMA, MACD, daily trend and the ML model. Rule-based, not investment advice.")
    st.dataframe(
        tbl, hide_index=True, width="stretch", height=min(38 * (len(tbl) + 1), 800),
        column_config={
            "Price ₹": st.column_config.NumberColumn(format="%.2f"),
            "SL ₹": st.column_config.NumberColumn(format="%.2f"),
            "Target ₹": st.column_config.NumberColumn(format="%.2f"),
            "Why": st.column_config.TextColumn(width="medium"),
            "Day %": st.column_config.NumberColumn(format="%+.2f"),
            "vs VWAP %": st.column_config.NumberColumn(format="%+.2f"),
            "RSI (5m)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
            "Vol ×avg": st.column_config.NumberColumn(format="%.1f"),
            "P(beats NIFTY 30m)": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        })


with tab_live:
    live_table()


# ---------------------------------------------------------------- market scanner
@st.fragment(run_every=10)
def scanner_view():
    from src.scanner import load_saved as _scan
    res = _scan()
    sc = cfg.get("scanner") or {}
    if not sc.get("enabled", True):
        st.info("The market scanner is off (Settings → Market scanner).")
        return
    if not res or not res.get("rows"):
        st.info("No market scan yet. It runs during market hours, starting "
                f"{sc.get('skip_first_minutes', 5)} minutes after the open.")
        return
    upd = pd.Timestamp(res["updated"])
    live = res["source"] == "upstox"
    st.caption(f"{'🟢 live · Upstox' if live else '⏱️ Upstox day bars (log in for live quotes)'} · {res['label']} · "
               f"{res['quoted']}/{res['size']} stocks · scanned {upd:%d %b %H:%M:%S} IST"
               + ("" if res["day"] == str(now_ist().date()) else " · ⚠️ not from today"))
    b = res["breadth"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Advancing", b["advances"])
    m2.metric("Declining", b["declines"])
    m3.metric("Unusual now", sum(r["hot"] for r in res["rows"]))
    m4.metric("Added to live scan", len(res.get("promoted") or {}))
    df = pd.DataFrame(res["rows"])
    df["Stock"] = df["ticker"].map(short)
    df["Status"] = np.where(df["promoted"], "🔥 live-scanned",
                            np.where(df["ticker"].isin(WL), "watchlist",
                                     np.where(df["hot"], "unusual", "")))
    cols = {"Stock": "Stock", "price": "Price ₹", "chg_pct": "Day %", "gap_pct": "Gap %", "rvol": "Vol × normal",
            "move_atr": "Move ÷ ATR", "score": "Score", "Status": "Status", "industry": "Industry",
            "turnover_cr": "Avg turnover ₹cr"}
    cfmt = {"Price ₹": st.column_config.NumberColumn(format="%.2f"),
            "Day %": st.column_config.NumberColumn(format="%+.2f"),
            "Gap %": st.column_config.NumberColumn(format="%+.2f"),
            "Vol × normal": st.column_config.NumberColumn(format="%.1f"),
            "Move ÷ ATR": st.column_config.NumberColumn(format="%.1f"),
            "Score": st.column_config.NumberColumn(format="%.2f"),
            "Avg turnover ₹cr": st.column_config.NumberColumn(format="%.0f")}
    hot = df[df["hot"]]
    st.markdown(f"**Unusual right now** — volume ≥ {sc.get('min_rvol', 2.0)}× normal for this time of day "
                f"and a move ≥ {sc.get('min_move_atr', 1.0)}× the stock's ATR, liquid stocks only")
    if hot.empty:
        st.info("Nothing unusual right now.")
    else:
        st.dataframe(hot[list(cols)].rename(columns=cols), hide_index=True, width="stretch", column_config=cfmt)
    view = st.radio("All stocks", ["Top gainers", "Top losers", "Highest volume", "Everything"],
                    horizontal=True, key="scan_view")
    liq = df[df["liquid"]]
    pick = {"Top gainers": liq.sort_values("chg_pct", ascending=False).head(25),
            "Top losers": liq.sort_values("chg_pct").head(25),
            "Highest volume": liq.sort_values("rvol", ascending=False).head(25),
            "Everything": df.sort_values("score", ascending=False)}[view]
    st.dataframe(pick[list(cols)].rename(columns=cols), hide_index=True, width="stretch", column_config=cfmt,
                 height=min(38 * (len(pick) + 1), 700))
    st.caption("Vol × normal compares today's volume so far with the stock's 20-day average, scaled by how "
               "much of a day's volume usually trades by this time. It's an estimate, most reliable after "
               "the first 15 minutes.")


with tab_scan:
    scanner_view()


# ---------------------------------------------------------------- charts
with tab_chart:
    sel = st.selectbox("Stock", WL, format_func=short)
    view = st.radio("Timeframe", ["Intraday (5m, 5 days)", "Daily (2 years)"], horizontal=True)
    try:
        if view.startswith("Intraday"):
            df = intraday((sel,)).get(sel)  # just the selected stock, not the whole watchlist
            f = add_all(df, intraday=True) if df is not None else None
            overlays = [("vwap", "VWAP", "#f59e0b"), ("ema9", "EMA 9", "#3b82f6"), ("ema21", "EMA 21", "#8b5cf6")]
        else:
            df = daily(tuple(WL)).get(sel)
            df = df.iloc[-500:] if df is not None else None
            f = add_all(df) if df is not None else None
            overlays = [("ema20", "EMA 20", "#3b82f6"), ("ema50", "EMA 50", "#8b5cf6"),
                        ("ema200", "EMA 200", "#f59e0b")]
        if f is None or f.empty:
            st.info("No data for this stock.")
        else:
            x = f.index.strftime("%d %b %H:%M") if view.startswith("Intraday") else f.index
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2],
                                vertical_spacing=0.03)
            fig.add_trace(go.Candlestick(x=x, open=f["Open"], high=f["High"], low=f["Low"], close=f["Close"],
                                         name=short(sel), increasing_line_color=UP,
                                         decreasing_line_color=DOWN), 1, 1)
            for col, name, color in overlays:
                fig.add_trace(go.Scatter(x=x, y=f[col], name=name, line=dict(width=1.2, color=color)), 1, 1)
            fig.add_trace(go.Scatter(x=x, y=f["bb_up"], name="Bollinger", line=dict(width=0.8, color=MUTED,
                                     dash="dot")), 1, 1)
            fig.add_trace(go.Scatter(x=x, y=f["bb_lo"], showlegend=False, line=dict(width=0.8, color=MUTED,
                                     dash="dot")), 1, 1)
            colors = np.where(f["Close"] >= f["Open"], UP, DOWN)
            fig.add_trace(go.Bar(x=x, y=f["Volume"], marker_color=colors, name="Volume", opacity=0.6), 2, 1)
            fig.add_trace(go.Scatter(x=x, y=f["rsi"], name="RSI", line=dict(color="#0ea5e9", width=1.2)), 3, 1)
            for lvl in (30, 70):
                fig.add_hline(y=lvl, line=dict(color=MUTED, width=0.8, dash="dash"), row=3, col=1)
            fig.update_layout(height=720, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h", y=1.04))
            if view.startswith("Intraday"):
                fig.update_xaxes(type="category", nticks=10)
            st.plotly_chart(fig, width="stretch")
    except Exception as e:
        st.error(f"Chart failed: {e}")


# ---------------------------------------------------------------- picks
with tab_picks:
    st.subheader("Intraday buy candidates")
    st.caption(f"Sent to Telegram automatically at {cfg['daily_picks']['send_at']} IST by the live engine. "
               "Probabilities, not guarantees — always use the stop-loss.")
    if st.button("Recompute now"):
        from src.picks import compute_picks
        try:
            # Not the hour-cached copy: after the close we need today's final daily bar.
            dd = dict(get_daily(WL + [IDX], years=cfg["history"]["daily_years"]))
            mkt = dd.pop(IDX, None)
            compute_picks(cfg, dd, mkt, intraday(tuple(WL)))
            st.success("Updated.")
        except Exception as e:
            st.error(str(e))
    @st.fragment(run_every=5)
    def live_picks():
        from src.pickwatch import load_saved as _pw
        lv = _pw()
        if not lv or lv.get("session") != str(now_ist().date()) or not lv.get("picks"):
            return
        cost = float(cfg["tracking"]["cost_pct"])
        st.markdown(f"**Live tracking (paper trade)** · updated {pd.Timestamp(lv['updated']):%H:%M:%S} IST")
        icon = {"open": "⏳ open", "waiting": "🕘 waits for open", "target": "🎯 target hit",
                "stop": "🛑 stopped", "closed": "⏹ closed"}
        rows = [{"Stock": short(p["ticker"]), "Status": icon.get(p["status"], p["status"]),
                 "Entry ₹": p.get("entry"), "Now ₹": p.get("price"), "Stop ₹": p.get("stop"),
                 "Target ₹": p.get("target"),
                 "P&L % (net)": (p["pnl_pct"] - cost) if p.get("pnl_pct") is not None else None,
                 "Exit": pd.Timestamp(p["exit_time"]).strftime("%H:%M") if p.get("exit_time") else ""}
                for p in lv["picks"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f")
                                    for k in ("Entry ₹", "Now ₹", "Stop ₹", "Target ₹")}
                     | {"P&L % (net)": st.column_config.NumberColumn(format="%+.2f")})
        nets = [r["P&L % (net)"] for r in rows if r["P&L % (net)"] is not None]
        if nets:
            st.caption(f"Average {np.mean(nets):+.2f}% per pick after {cost:.2f}% costs. Target/stop fills are "
                       "assumed at the level, same rules as the Track record tab.")

    live_picks()
    pf = STATE_DIR / "picks_latest.json"
    if pf.exists():
        pj = json.loads(pf.read_text())
        line = f"Generated {pd.Timestamp(pj['generated_at']):%d %b %Y %H:%M} IST"
        if pj.get("session"):
            line += f" · for the session on **{pd.Timestamp(pj['session']):%a %d %b %Y}**"
        st.write(line)
        if pj.get("mode") == "next_session":
            st.caption("Computed outside market hours: entry is the last close. Re-check at the open and "
                       "skip stocks that gap up more than 2%.")
        if pj.get("model_edge_ok") is False:
            st.warning(f"No proven model edge ({pj.get('model_edge')}). These are a rule-based watchlist "
                       "(trend, VWAP, RSI filters), not predictions. Check the Track record tab.", icon="⚠️")
        if pj.get("blocked_reason"):
            st.info(f"No picks sent: {pj['blocked_reason']} (Settings → 'Only send picks when the model has an edge').")
        if pj["picks"]:
            pt = pd.DataFrame(pj["picks"])
            pt["Stock"] = pt["ticker"].map(short)
            pt["R:R"] = (pt["target"] - pt["entry"]) / (pt["entry"] - pt["stop"])
            st.dataframe(pt[["Stock", "score", "prob", "p30", "entry", "stop", "target", "R:R", "gap_pct"]]
                         .rename(columns={"score": "Score", "prob": "P(beats median stock)", "p30": "P(beats NIFTY 30m)",
                                          "entry": "Entry ₹", "stop": "Stop ₹", "target": "Target ₹",
                                          "gap_pct": "Gap %"}),
                         hide_index=True, width="stretch")
        else:
            st.info("No stock cleared the threshold. Sitting out is a valid decision.")
        with st.expander("All stocks, scored"):
            st.dataframe(pd.DataFrame(pj["all_scored"]), hide_index=True, width="stretch")
    else:
        st.info("No picks generated yet today.")

    # ------------------------------------------------------------ swing portfolio
    st.divider()
    from src import research as _research
    from src import swing as _swing
    sw_cfg = cfg.get("swing") or {}
    st.subheader(f"Swing portfolio ({sw_cfg.get('strategy', 'momentum 12-1m')})")
    st.caption(f"Every {sw_cfg.get('hold_days', 20)} sessions, after the close, the engine ranks the training "
               f"universe and posts the top {sw_cfg.get('top_n', 10)} to Telegram: buy at the next open, equal "
               "amounts, hold until the next rebalance (delivery trades). Chosen with `python app.py research`. "
               "Paper-trade it first; not investment advice.")
    sw_port = _swing.load_portfolio()
    if sw_port:
        st.write(f"Held since **{pd.Timestamp(sw_port['entry_session']):%a %d %b %Y}** · next rebalance after "
                 f"the close of **{pd.Timestamp(sw_port['next_signal']):%a %d %b %Y}**")
        if not sw_port.get("edge_ok", True):
            st.warning(f"No proven back-test edge ({sw_port.get('edge_why')}).", icon="⚠️")
        mom = str(sw_port.get("strategy", "")).startswith("momentum")
        rows = [{"Stock": short(x["ticker"]), "Sector": x.get("sector", ""),
                 ("Momentum %" if mom else "Score"): x["score"] * 100 if mom else x["score"],
                 "Entry ₹": x.get("entry"), "Last close ₹": x.get("last"),
                 "P&L % (before costs)": ((x["last"] / x["entry"] - 1) * 100) if x.get("entry") and x.get("last")
                 else None}
                for x in sw_port["holdings"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Entry ₹": st.column_config.NumberColumn(format="%.2f"),
                                    "Last close ₹": st.column_config.NumberColumn(format="%.2f"),
                                    "Momentum %": st.column_config.NumberColumn(format="%+.0f"),
                                    "P&L % (before costs)": st.column_config.NumberColumn(format="%+.2f")})
        if any(x.get("entry") is None for x in sw_port["holdings"]):
            st.caption("Entry prices fill in from the entry session's opening prices after its close.")
    else:
        st.info("No swing portfolio yet: the engine builds one after the close (16:00 IST) on a trading day. "
                "Preview today's ranking with `python app.py swing`.")
    sw_rec = _swing.load_record()
    if not sw_rec.empty:
        net = pd.to_numeric(sw_rec["net_pct"], errors="coerce")
        bench = pd.to_numeric(sw_rec["bench_pct"], errors="coerce")
        st.markdown(f"**Forward record (paper):** {len(sw_rec)} period(s), {net.mean():+.2f}% per period after "
                    f"costs vs {bench.mean():+.2f}% for all stocks; beat them in {(net > bench).sum()}/{len(sw_rec)}.")
        st.dataframe(sw_rec, hide_index=True, width="stretch")
    try:
        sw_bt = json.loads(_swing.BACKTEST_FILE.read_text())
    except Exception:
        sw_bt = None
    if sw_bt:
        spans = [(f"{sw_bt['before'].get('from', '')[:7]} to {sw_bt['split'][:7]} (not used to choose it)",
                  sw_bt["before"]), (f"{sw_bt['split'][:7]} to {sw_bt['after'].get('to', '')[:7]}", sw_bt["after"])]
        st.markdown(f"**Back-test** (top {sw_bt['top_n']} of {sw_bt['universe_size']} stocks, {sw_bt['cost_pct']}% "
                    f"round-trip costs, averaged over {sw_bt['calendars']} rebalance calendars, computed "
                    f"{pd.Timestamp(sw_bt['computed_at']):%d %b %Y})")
        st.dataframe(pd.DataFrame([{"Period": name, "Strategy %/yr": x.get("net_pct_per_year"),
                                    "All stocks %/yr": x.get("bench_pct_per_year"),
                                    "Calendars beating all stocks": x.get("calendars_beating_bench"),
                                    "Max drawdown %": x.get("max_drawdown_pct"),
                                    "Worst period %": x.get("worst_period_pct")} for name, x in spans if x]),
                     hide_index=True, width="stretch")
        by_year = pd.DataFrame(sw_bt.get("by_year", {})).T.rename(
            columns={"net_pct_per_year": "Strategy %/yr", "bench_pct_per_year": "All stocks %/yr"})
        if not by_year.empty:
            st.bar_chart(by_year, stack=False)
        st.caption("Compounded yearly returns. The universe is today's index members, so stocks that fell out of the "
                   "index are missing (survivorship bias): the back-test flatters both columns, momentum most. "
                   "Momentum can also fall hard when the market turns (see the worst period).")
    if _research.RESULTS_FILE.exists():
        with st.expander("Strategy research: every algorithm on the same test (`python app.py research`)"):
            rr = json.loads(_research.RESULTS_FILE.read_text())
            st.caption(f"Walk-forward test {rr['test_span']}, top {rr['top_n']} of {rr['universe_size']} stocks, "
                       f"costs {rr['costs_pct_round_trip']}. Ranked on periods 1-3; P4 never used to rank. "
                       f"Run {pd.Timestamp(rr['generated_at']):%d %b %Y %H:%M}.")
            st.dataframe(pd.DataFrame([{"Strategy": r["strategy"], "Hold (days)": r["hold_days"],
                                        "Net %/yr P1-3": r["select"].get("net_pct_per_year"),
                                        "All stocks %/yr P1-3": r["select"].get("bench_pct_per_year"),
                                        "t (excess)": r["select"].get("t_stat_excess"),
                                        "Net %/yr P4": r["confirm"].get("net_pct_per_year"),
                                        "All stocks %/yr P4": r["confirm"].get("bench_pct_per_year")}
                                       for r in rr["ranked"]]), hide_index=True, width="stretch")


# ---------------------------------------------------------------- track record
with tab_track:
    from src import tracking
    st.subheader("Picks paper-trading record")
    st.caption("Each session's picks replayed on real 5-minute bars after the close: exit at the stop or "
               "target (whichever is touched first; stop assumed first if one bar touches both), otherwise "
               f"at the session close. Net = after {cfg['tracking']['cost_pct']:.2f}% round-trip costs. "
               "Picks made outside market hours are entered at the next open.")
    tr = tracking.load()
    done = tr[tr["outcome"].isin(["stop", "target", "close"])] if not tr.empty else tr
    if done.empty:
        st.info("Nothing tracked yet. Picks are scored automatically after each session closes, or run "
                "`python app.py track` to score saved picks from the last ~60 days.")
    else:
        stt = tracking.stats(tr)
        k = st.columns(5)
        k[0].metric("Trades", f"{stt['trades']}", f"{stt['sessions']} sessions", delta_color="off")
        k[1].metric("Win rate (net > 0)", f"{stt['win_rate'] * 100:.0f}%")
        k[2].metric("Target / stop hit", f"{stt['target_rate'] * 100:.0f}% / {stt['stop_rate'] * 100:.0f}%")
        k[3].metric("Avg per trade, net", f"{stt['avg_net_pct']:+.2f}%")
        k[4].metric("Total, net", f"{stt['cum_net_pct']:+.1f}%",
                    help="Sum of each session's average pick return (equal money per session).")
        per = (done.groupby("session")["net_ret_pct"].mean().sort_index().cumsum().reset_index()
               .rename(columns={"net_ret_pct": "cum"}))
        per["session"] = pd.to_datetime(per["session"])
        fig = go.Figure(go.Scatter(x=per["session"], y=per["cum"], mode="lines+markers",
                                   line=dict(color=LINE, width=2), marker=dict(size=8, color=LINE),
                                   hovertemplate="%{x|%a %d %b %Y}<br>Cumulative %{y:+.2f}% net<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_layout(title="Cumulative net return of the picks (% per session, summed)", height=340,
                          margin=dict(l=10, r=10, t=50, b=10), showlegend=False, hovermode="x unified",
                          yaxis=dict(ticksuffix="%", gridcolor="rgba(128,128,128,0.15)"),
                          xaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch")
        show = done.sort_values(["session", "ticker"], ascending=[False, True]).copy()
        show["ticker"] = show["ticker"].map(short)
        st.dataframe(show[["session", "ticker", "mode", "score", "entry", "stop", "target", "outcome", "exit",
                           "ret_pct", "net_ret_pct"]]
                     .rename(columns={"session": "Session", "ticker": "Stock", "mode": "Mode", "score": "Score",
                                      "entry": "Entry ₹", "stop": "Stop ₹", "target": "Target ₹",
                                      "outcome": "Outcome", "exit": "Exit ₹", "ret_pct": "Gross %",
                                      "net_ret_pct": "Net %"}),
                     hide_index=True, width="stretch",
                     column_config={"Gross %": st.column_config.NumberColumn(format="%+.2f"),
                                    "Net %": st.column_config.NumberColumn(format="%+.2f"),
                                    "Score": st.column_config.NumberColumn(format="%.3f")})
        if stt["sessions"] < 20:
            st.caption(f"Only {stt['sessions']} sessions so far – too few to judge. Give it at least a month.")


# ---------------------------------------------------------------- alerts
with tab_alerts:
    if ALERT_LOG.exists():
        a = pd.read_csv(ALERT_LOG)
        a["time"] = pd.to_datetime(a["time"])
        a = a.sort_values("time", ascending=False)
        c1, c2 = st.columns(2)
        kinds = c1.multiselect("Type", sorted(a["kind"].unique()), default=sorted(a["kind"].unique()))
        days = c2.slider("Last N days", 1, 60, 5)
        a = a[a["kind"].isin(kinds) & (a["time"] >= pd.Timestamp(now_ist() - pd.Timedelta(days=days)))]
        a["ticker"] = a["ticker"].map(short)
        st.dataframe(a, hide_index=True, width="stretch")
    else:
        st.info("No alerts yet. Start the engine with `python app.py live`.")


# ---------------------------------------------------------------- model
with tab_model:
    st.caption("Walk-forward test: the most recent 40% of history is split into 4 periods, and each is "
               "predicted by a model trained only on data before it. Models are judged on money: the daily "
               "model by what its top picks would have earned after costs, the intraday model by how much "
               "its top-ranked stocks beat the NIFTY. A retrained model only replaces the current one if that "
               "isn't worse. AUC (0.50 = no skill) is shown for reference.")
    from src.store import archive_summary
    _arch = archive_summary(cfg["history"]["intraday_interval"])
    if _arch["sessions"]:
        st.caption(f"Local intraday archive: {_arch['sessions']} sessions ({_arch['first']} to {_arch['last']}) "
                   f"for {_arch['tickers']} stocks – grows every trading day.")
    for name, label in (("daily", "Daily model — P(the pick trade makes money after costs)"),
                        ("intraday", "Intraday model — P(the stock beats the NIFTY over 30 min)")):
        p = MODEL_DIR / f"{name}_metrics.json"
        st.markdown(f"**{label}**")
        if not p.exists():
            st.info("Not trained yet.")
            continue
        m = json.loads(p.read_text())
        k = st.columns(4)
        k[0].metric("Test accuracy", f"{m['accuracy'] * 100:.1f}%",
                    f"{(m['accuracy'] - m['baseline_accuracy']) * 100:+.1f} pts vs baseline")
        if m.get("auc_watchlist") is not None:
            k[1].metric("AUC on your watchlist", f"{m['auc_watchlist']:.3f}",
                        f"all {m.get('universe_size', '?')} stocks: {m['auc']:.3f}", delta_color="off")
        else:
            k[1].metric("AUC", f"{m['auc']:.3f}")
        k[2].metric("Up-rate, top 20% predictions", f"{m['up_rate_top20pct'] * 100:.1f}%",
                    f"{(m['up_rate_top20pct'] - m['up_rate_all']) * 100:+.1f} pts vs all")
        k[3].metric("Avg return, top 20%", f"{m['avg_ret_top20pct_pct']:+.3f}%",
                    f"all: {m['avg_ret_all_pct']:+.3f}%", delta_color="off")
        if m.get("picks_net_pct") is not None:
            q = st.columns(3)
            q[0].metric(f"Top {m['top_n']} picks/day: net per trade", f"{m['picks_net_pct']:+.3f}%",
                        f"{m['picks_net_pct'] - m['all_net_pct']:+.3f} pts vs all watchlist stocks")
            q[1].metric("Pick win rate", f"{m['picks_win_rate'] * 100:.0f}%", f"{m['picks_trades']} test trades",
                        delta_color="off")
            q[2].metric("All watchlist stocks: net per trade", f"{m['all_net_pct']:+.3f}%", delta_color="off")
        if m.get("top_rel_pct") is not None:
            q = st.columns(2)
            q[0].metric("Top 20%: beat the NIFTY by (per 30 min)", f"{m['top_rel_pct']:+.4f}%",
                        f"all stocks {m['all_rel_pct']:+.4f}%", delta_color="off")
            if m.get("top_rel_pct_watchlist") is not None:
                q[1].metric("Same, on your watchlist", f"{m['top_rel_pct_watchlist']:+.4f}%")
        st.caption(f"Test period {m['test_period']} · {m['test_rows']:,} test rows · trained {m['trained_at']}")
        if m.get("folds"):
            st.write("AUC per test period: " + " · ".join(
                f"{f['period']}: **{f['auc']:.3f}**"
                + (f" (watchlist {f['auc_watchlist']:.3f})" if f.get("auc_watchlist") is not None else "")
                for f in m["folds"]))
        st.write("Most important features:", ", ".join(f[0] for f in m["top_features"]))
        cp = MODEL_DIR / f"{name}_candidate_metrics.json"
        if cp.exists():
            c = json.loads(cp.read_text())
            st.info(f"Last retrain ({c['trained_at'][:10]}) was not used: {c.get('promotion_reason')}.")
        st.divider()


# ---------------------------------------------------------------- settings
with tab_settings:
    from src.alerts import send_telegram
    from src.config import load_config as _reload
    from src.setup_wizard import check_token, find_chat_id, save_config

    st.caption("Changes are saved to config.yaml and picked up by the running alert engine within a minute.")
    s = _reload()

    st.subheader("Telegram")
    tg = s["telegram"]
    c1, c2 = st.columns(2)
    token = c1.text_input("Bot token (from @BotFather)", tg.get("bot_token", ""), type="password")
    chat = c2.text_input("Chat id", tg.get("chat_id", ""),
                         help="Send any message to your bot, then click 'Find my chat id'.")
    b1, b2, b3 = st.columns(3)
    if b1.button("Find my chat id"):
        name = check_token(token)
        if not name:
            st.error("Token is not valid.")
        else:
            with st.spinner(f"Send any message to @{name} in Telegram now…"):
                cid = find_chat_id(token, wait_seconds=60)
            if cid:
                s["telegram"].update(enabled=True, bot_token=token, chat_id=cid)
                save_config(s)
                st.success(f"Found chat id {cid} and saved.")
                st.rerun()
            else:
                st.error(f"No message received. Open https://t.me/{name}, send 'hi', then try again.")
    if b2.button("Save Telegram"):
        s["telegram"].update(bot_token=token.strip(), chat_id=chat.strip())
        save_config(s)
        st.success("Saved.")
    if b3.button("Send test message"):
        ok = send_telegram(_reload(), "👋 Test message from your NSE stock alert dashboard.")
        st.success("Sent ✅") if ok else st.error("Failed – check token and chat id.")

    st.divider()
    st.subheader("Live data (Upstox)")
    from src import upstox
    st.caption("Price bars come from Upstox without a login. For real-time prices every few seconds: "
               "create an app at the Upstox developer console (account → Apps), set its redirect URL to "
               "the one below exactly, and paste the API key and secret here. Upstox logins expire at "
               "03:30 every day, so you log in once each morning (Telegram reminds you).")
    us = s["upstox"]
    c1, c2 = st.columns(2)
    up_key = c1.text_input("API key", us.get("api_key", ""), type="password")
    up_secret = c2.text_input("API secret", us.get("api_secret", ""), type="password")
    up_redirect = st.text_input("Redirect URL (register exactly this in your Upstox app)",
                                us.get("redirect_uri") or upstox.DEFAULT_REDIRECT)
    ust = upstox.status(s)
    if ust["connected"]:
        st.success(f"Connected{' as ' + ust['user'] if ust.get('user') else ''} · valid until "
                   f"{ust['expires_at'][11:16]} on {ust['expires_at'][:10]}")
    b1, b2, b3 = st.columns(3)
    if b1.button("Save Upstox keys"):
        s["upstox"].update(api_key=up_key.strip(), api_secret=up_secret.strip(), redirect_uri=up_redirect.strip())
        save_config(s)
        st.success("Saved. Now log in.")
        st.rerun()
    if upstox.configured(s):
        b2.link_button("Log in to Upstox", upstox.auth_url(s))
        st.caption("If the engine is running on this PC it catches the login automatically. Otherwise (or on "
                   "a phone) paste the address of the page you land on after login:")
        pasted = st.text_input("Address after login (…?code=…)", key="upstox_paste")
        if b3.button("Connect with pasted address") and pasted:
            code = upstox.extract_code(pasted)
            try:
                t = upstox.exchange_code(code, s) if code else None
                st.success(f"Connected. Live prices until {t['expires_at']}.") if t else st.error("No code found.")
            except Exception as e:
                st.error(str(e))

    st.divider()
    st.subheader("Watchlist")
    wl_text = st.text_area("One NSE symbol per line (e.g. RELIANCE, TATASTEEL). '.NS' is added for you.",
                           "\n".join(short(t) for t in s["watchlist"]), height=220)

    st.subheader("Your price levels")
    lv = pd.DataFrame(s["signals"]["price_levels"].get("levels") or [],
                      columns=["ticker", "above", "below", "note"])
    lv["ticker"] = lv["ticker"].map(lambda x: short(x) if isinstance(x, str) else x)
    lv_edit = st.data_editor(lv, num_rows="dynamic", width="stretch", hide_index=True,
                             column_config={"ticker": "Stock", "above": st.column_config.NumberColumn("Alert above ₹"),
                                            "below": st.column_config.NumberColumn("Alert below ₹"),
                                            "note": "Note"})

    st.subheader("Alert types")
    sg = s["signals"]
    c1, c2, c3, c4 = st.columns(4)
    sg["technical"]["enabled"] = c1.toggle("Technical", sg["technical"]["enabled"])
    sg["volume"]["enabled"] = c2.toggle("Volume & fast moves", sg["volume"]["enabled"])
    sg["ml"]["enabled"] = c3.toggle("ML predictions", sg["ml"]["enabled"])
    sg["price_levels"]["enabled"] = c4.toggle("Price levels", sg["price_levels"]["enabled"])

    st.markdown("**Technical signals**")
    tc = sg["technical"]
    c1, c2, c3, c4, c5 = st.columns(5)
    tc["rsi_cross"] = c1.toggle("RSI 70/30", bool(tc.get("rsi_cross", True)))
    tc["vwap_cross"] = c2.toggle("VWAP cross", bool(tc.get("vwap_cross")))
    tc["bollinger_breakout"] = c3.toggle("Bollinger", bool(tc.get("bollinger_breakout")))
    tc["macd_cross"] = c4.toggle("MACD cross", bool(tc.get("macd_cross")), help="Frequent on short bars")
    tc["ema_cross"] = c5.toggle("EMA 9/21 cross", bool(tc.get("ema_cross")), help="Frequent on short bars")
    tf_opts = ["5m", "15m"]
    tc["timeframe"] = st.radio("Technical signal timeframe", tf_opts, horizontal=True,
                               index=tf_opts.index(tc.get("timeframe", "5m")) if tc.get("timeframe", "5m") in tf_opts else 0,
                               help="15m bars give fewer, more reliable crosses. Volume and ML stay on 5m.")

    st.markdown("**Noise control**")
    cf = sg.setdefault("confluence", {"enabled": True, "min_signals": 2, "window_minutes": 15})
    c1, c2, c3, c4 = st.columns(4)
    cf["enabled"] = c1.toggle("Confluence only", bool(cf.get("enabled", True)),
                              help="Send an alert only when several different signals agree in the same "
                                   "direction. Your price levels and big day moves are always sent.")
    cf["min_signals"] = c2.number_input("Signals that must agree", 2, 5, int(cf.get("min_signals", 2)))
    cf["window_minutes"] = c3.number_input("Within (minutes)", 5, 60, int(cf.get("window_minutes", 15)), 5)
    sg["quiet_after_open_minutes"] = c4.number_input("Quiet after 09:15 (min)", 0, 60,
                                                     int(sg.get("quiet_after_open_minutes", 15)), 5,
                                                     help="No alerts in the noisy first minutes, except your price levels.")
    with st.expander("Thresholds"):
        c1, c2, c3 = st.columns(3)
        sg["technical"]["rsi_overbought"] = c1.number_input("RSI overbought", 50, 95, int(sg["technical"]["rsi_overbought"]))
        sg["technical"]["rsi_oversold"] = c1.number_input("RSI oversold", 5, 50, int(sg["technical"]["rsi_oversold"]))
        sg["volume"]["spike_ratio"] = c2.number_input("Volume spike (× avg)", 1.5, 20.0, float(sg["volume"]["spike_ratio"]), 0.5)
        sg["volume"]["move_pct_15min"] = c2.number_input("15-min move %", 0.2, 10.0, float(sg["volume"]["move_pct_15min"]), 0.1)
        sg["volume"]["day_move_pct"] = c2.number_input("Day move %", 0.5, 20.0, float(sg["volume"]["day_move_pct"]), 0.5)
        sg["ml"]["up_threshold"] = c3.slider("ML 'up' alert at P ≥", 0.50, 0.90, float(sg["ml"]["up_threshold"]), 0.01)
        sg["ml"]["down_threshold"] = c3.slider("ML 'down' alert at P ≤", 0.10, 0.50, float(sg["ml"]["down_threshold"]), 0.01)
        s["live"]["alert_cooldown_minutes"] = c3.number_input("Repeat cooldown (min)", 5, 240,
                                                              int(s["live"]["alert_cooldown_minutes"]), 5)

    st.subheader("Daily buy picks")
    dp = s["daily_picks"]
    c1, c2, c3 = st.columns(3)
    dp["enabled"] = c1.toggle("Send daily picks", dp["enabled"])
    dp["send_at"] = c2.text_input("Send at (HH:MM IST)", str(dp["send_at"]))
    dp["top_n"] = c3.number_input("How many", 1, 20, int(dp["top_n"]))
    with st.expander("Pick scoring and risk"):
        c1, c2, c3 = st.columns(3)
        dp["min_score"] = c1.slider("Minimum score", 0.40, 0.80, float(dp["min_score"]), 0.01)
        dp["stop_atr_mult"] = c2.number_input("Stop = entry − k × ATR", 0.2, 5.0, float(dp["stop_atr_mult"]), 0.1)
        dp["target_atr_mult"] = c3.number_input("Target = entry + k × ATR", 0.2, 10.0, float(dp["target_atr_mult"]), 0.1)
        c1, c2, c3 = st.columns(3)
        dp["min_edge_net_pct"] = c1.slider("Model has an edge if its test picks earned ≥ (% per trade, "
                                           "after costs)", -0.2, 0.5, float(dp.get("min_edge_net_pct", 0.0)), 0.01)
        dp["require_model_edge"] = c2.toggle("Only send picks when the model has an edge",
                                             bool(dp.get("require_model_edge", False)),
                                             help="Off: picks are sent with a warning when the model shows no edge.")
        s["tracking"]["cost_pct"] = c3.number_input("Round-trip cost for the track record (%)", 0.0, 1.0,
                                                    float(s["tracking"]["cost_pct"]), 0.01,
                                                    help="Brokerage + STT + exchange charges + GST + stamp duty + slippage.")

        s["tracking"]["live_alerts"] = c1.toggle("Telegram message when a pick hits target or stop",
                                                 bool(s["tracking"].get("live_alerts", True)))

    st.subheader("Market scanner")
    scn = s["scanner"]
    c1, c2, c3 = st.columns(3)
    scn["enabled"] = c1.toggle("Scan the whole index", bool(scn.get("enabled", True)),
                               help="Hot stocks outside your watchlist join the full live scan for a while.")
    _unis = ["nifty50", "nifty100", "nifty200", "nifty500"]
    scn["universe"] = c2.selectbox("Index", _unis, _unis.index(scn.get("universe", "nifty200"))
                                   if scn.get("universe") in _unis else 2,
                                   format_func=lambda x: x.upper().replace("NIFTY", "NIFTY "))
    scn["alert"] = c3.toggle("Alert when a stock is added", bool(scn.get("alert", True)))
    with st.expander("Scanner thresholds"):
        c1, c2, c3 = st.columns(3)
        scn["min_rvol"] = c1.number_input("Volume ≥ × normal for this time", 1.0, 10.0,
                                          float(scn.get("min_rvol", 2.0)), 0.25)
        scn["min_move_atr"] = c2.number_input("Move ≥ × ATR", 0.25, 5.0, float(scn.get("min_move_atr", 1.0)), 0.25)
        scn["min_turnover_cr"] = c3.number_input("Min avg turnover (₹ crore/day)", 0, 1000,
                                                 int(scn.get("min_turnover_cr", 25)), 5)
        c1, c2, c3 = st.columns(3)
        scn["max_promoted"] = c1.number_input("Max stocks added to the live scan", 0, 30,
                                              int(scn.get("max_promoted", 10)))
        scn["hold_minutes"] = c2.number_input("Keep them for (min after cooling down)", 5, 375,
                                              int(scn.get("hold_minutes", 45)), 5)
        scn["every_seconds"] = c3.number_input("Scan every (s, with Upstox)", 10, 300,
                                               int(scn.get("every_seconds", 30)), 5)

    st.subheader("Reports and engine")
    rc = s["reports"]
    c1, c2, c3, c4 = st.columns(4)
    rc["premarket_brief"] = c1.toggle("Pre-market brief", bool(rc.get("premarket_brief", True)))
    rc["brief_at"] = c2.text_input("Brief at (HH:MM)", str(rc.get("brief_at", "09:05")))
    rc["eod_summary"] = c3.toggle("End-of-day summary", bool(rc.get("eod_summary", True)))
    rc["eod_at"] = c4.text_input("Summary at (HH:MM)", str(rc.get("eod_at", "15:35")))
    c1, c2, c3 = st.columns(3)
    s["live"]["poll_seconds"] = c1.number_input("Scan every (seconds)", 30, 600, int(s["live"]["poll_seconds"]), 15)
    s["telegram"]["enabled"] = c2.toggle("Send to Telegram", bool(s["telegram"].get("enabled", True)))
    s["telegram"]["commands"] = c3.toggle("Telegram commands (/help)", bool(s["telegram"].get("commands", True)),
                                          help="Needs an engine restart to switch on or off.")
    s["health"]["enabled"] = c1.toggle("Alarm when live data stops", bool(s["health"].get("enabled", True)),
                                       help="Telegram message (once) if prices stop updating during market "
                                            "hours, and again when they're back.")
    s["board"]["enabled"] = c2.toggle("Pinned live board in Telegram", bool(s["board"].get("enabled", True)),
                                      help="One message, edited every minute: market, picks P&L, watchlist, "
                                           "scanner. /board re-posts it.")
    s["training"]["universe"] = c3.selectbox(
        "Train models on", ["nifty200", "nifty100", "nifty50", "nifty500", "watchlist"],
        ["nifty200", "nifty100", "nifty50", "nifty500", "watchlist"].index(s["training"].get("universe", "nifty200"))
        if s["training"].get("universe") in ("nifty200", "nifty100", "nifty50", "nifty500", "watchlist") else 0,
        format_func=lambda x: "watchlist only" if x == "watchlist" else f"watchlist + {x.upper()}",
        help="More stocks = more examples to learn from. Models are always judged on your watchlist stocks. "
             "Applies at the next weekly retrain (or python app.py train).")

    if st.button("💾 Save settings", type="primary"):
        from src.live import parse_hhmm
        for label, v in (("Send at", dp["send_at"]), ("Brief at", rc["brief_at"]), ("Summary at", rc["eod_at"])):
            try:
                hh, mm = map(int, str(v).split(":"))
                assert 0 <= hh < 24 and 0 <= mm < 60
            except Exception:
                st.error(f"'{label}' must look like 09:35")
                st.stop()
        if parse_hhmm(rc["eod_at"], "15:35") < parse_hhmm("15:31", "15:31"):
            st.error("'Summary at' must be after the 15:30 close.")
            st.stop()
        syms = [x.strip().upper() for x in wl_text.replace(",", "\n").splitlines() if x.strip()]
        s["watchlist"] = [x if x.endswith((".NS", ".BO")) else f"{x}.NS" for x in dict.fromkeys(syms)]
        levels = []
        for _, r in lv_edit.iterrows():
            if not isinstance(r["ticker"], str) or not r["ticker"].strip():
                continue
            t = r["ticker"].strip().upper()
            item = {"ticker": t if t.endswith((".NS", ".BO")) else f"{t}.NS"}
            for k in ("above", "below"):
                if pd.notna(r[k]):
                    item[k] = float(r[k])
            if isinstance(r["note"], str) and r["note"]:
                item["note"] = r["note"]
            if len(item) > 1:
                levels.append(item)
        sg["price_levels"]["levels"] = levels
        new =[t for t in s["watchlist"] if t not in cfg["watchlist"]]
        save_config(s)
        st.success("Saved. The alert engine will use these within a minute.")
        if new:
            st.info(f"New stocks added ({', '.join(short(t) for t in new)}). They're scanned right away, "
                    "and the ML model works for them too since it isn't tied to specific stocks.")
        st.cache_data.clear()
