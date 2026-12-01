"""NSE Stock Alert – command line entry point.

    python app.py start           # ONE command: setup (first time), train, bot + dashboard
    python app.py setup           # connect Telegram (auto-detects your chat id)
    python app.py train           # download real history, train + evaluate models
    python app.py backtest        # replay the intraday trade rules on the 5-minute archive (--universe: NIFTY 200)
    python app.py research        # compare daily strategies; --intraday: rank intraday entry setups
    python app.py live            # run all day: polls during market hours, sends alerts
    python app.py picks           # compute intraday buy candidates now (next session after the close)
    python app.py track           # score saved picks against real prices (paper-trading record)
    python app.py brief           # send the pre-market brief now
    python app.py once            # run a single live scan now (good for testing)
    python app.py scan            # one market-wide scan now (NIFTY 200 by default), prints the movers
    python app.py test-telegram   # send a test message to your Telegram
    python app.py dashboard       # open the web dashboard only
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import webbrowser
from logging.handlers import RotatingFileHandler

from src.config import LOG_DIR, load_config

DASHBOARD_URL = "http://localhost:8501"


def setup_logging():
    handlers: list[logging.Handler] = [
        RotatingFileHandler(LOG_DIR / "app.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")]
    if sys.stdout is not None:  # None under pythonw.exe (autostart, no console window)
        handlers.append(logging.StreamHandler(sys.stdout))
    from src import logsafe
    logsafe.install(handlers)  # bot tokens / secrets never reach the log file
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers)
    if logsafe.scrub_files(LOG_DIR):
        logging.getLogger(__name__).info("Removed secrets from old log files.")
    for noisy in ("urllib3",):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def say(msg: str = ""):
    if sys.stdout is not None:
        print(msg)


def launch_dashboard(open_browser: bool = True):
    import subprocess
    from pathlib import Path
    here = Path(__file__).resolve().parent
    env = {**os.environ, "NSE_ALERT_ROLE": "dashboard"}
    kw = {}
    if os.name == "nt" and sys.stdout is None:
        kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW when started hidden
    return subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(here / "dashboard.py"),
                             "--server.address", "127.0.0.1",
                             "--server.headless", "false" if open_browser else "true",
                             "--browser.gatherUsageStats", "false"],
                            cwd=here, env=env, **kw)


def _strip_html(msg: str) -> str:
    for tag in ("<b>", "</b>", "<i>", "</i>", "<code>", "</code>"):
        msg = msg.replace(tag, "")
    return msg


def main():
    ap = argparse.ArgumentParser(description="NSE stock analysis, prediction and alerts")
    ap.add_argument("command", choices=["start", "setup", "train", "live", "picks", "track", "brief", "once",
                                        "scan", "test-telegram", "dashboard", "upstox-login", "live-check",
                                        "research", "swing", "backtest"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-browser", action="store_true", help="start: don't open the browser (autostart)")
    ap.add_argument("--date", default=None, help="track: only this session (YYYY-MM-DD)")
    ap.add_argument("--universe", action="store_true",
                    help="backtest / research --intraday: all training-universe stocks (NIFTY 200), "
                         "not just the watchlist")
    ap.add_argument("--intraday", action="store_true",
                    help="research: rank intraday entry setups on the 5-minute archive instead")
    args = ap.parse_args()
    # Process role (engine vs. one-off commands), used in logs.
    os.environ.setdefault("NSE_ALERT_ROLE", args.command.replace("-", "_"))
    setup_logging()
    cfg = load_config(args.config)

    if args.command in ("start", "live"):
        from src.lock import InstanceLock
        lock = InstanceLock()
        if not lock.acquire():
            say("The alert engine is already running (another window or the autostart task).")
            if args.command == "start" and not args.no_browser:
                say(f"Opening the dashboard: {DASHBOARD_URL}")
                webbrowser.open(DASHBOARD_URL)
            logging.getLogger("app").info("Second start ignored: engine already running.")
            return

    if args.command == "setup":
        from src.setup_wizard import run
        run()

    elif args.command == "dashboard":
        launch_dashboard().wait()

    elif args.command == "start":
        from src.setup_wizard import is_configured, run
        if (not is_configured(cfg) and cfg["telegram"].get("enabled", True)
                and sys.stdin is not None and sys.stdin.isatty()):
            run()
            cfg = load_config(args.config)
        dash = launch_dashboard(open_browser=not args.no_browser)
        say(f"\nDashboard: {DASHBOARD_URL}" + ("" if args.no_browser else "  (opens in your browser)"))
        say("Alert engine running. Leave this window open. Press Ctrl+C to stop.\n")
        from src.live import LiveEngine
        try:
            LiveEngine(cfg).run()
        finally:
            dash.terminate()

    elif args.command == "swing":
        # Today's swing ranking + back-test; saves and sends nothing (the engine rebalances on schedule).
        from src.swing import preview
        print(_strip_html(preview(cfg)))

    elif args.command == "backtest":
        # Replays the intraday trade rules on the local 5-minute archive; changes nothing.
        from src import trader
        from src.model import training_tickers
        from src import upstox
        tickers = training_tickers(cfg) if args.universe else None
        with upstox.background():  # new days only; gentle on Upstox's limits if the engine is running
            res = trader.backtest(cfg, tickers)
        prev = trader.save_backtest(res, cfg, len(tickers or cfg["watchlist"])) if res.get("trades") else None
        print(trader.format_backtest(res, prev))

    elif args.command == "research" and args.intraday:
        # Ranks intraday entry setups on the 5-minute archive; saves data/research_intraday.json only.
        from src import intraday_research, upstox
        from src.model import training_tickers
        tickers = training_tickers(cfg) if args.universe else None
        with upstox.background():
            res = intraday_research.run(cfg, tickers)
        print(intraday_research.format_results(res))

    elif args.command == "research":
        # Compares algorithms and holding periods on the local archive; changes no model.
        from src.research import format_results, run
        print(format_results(run(cfg)))

    elif args.command == "train":
        from src import upstox
        from src.model import train_all
        try:
            with upstox.background():  # gentle on Upstox's limits (an engine may be running too)
                res = train_all(cfg)
        except BaseException as e:  # incl. MemoryError / Ctrl+C: leave the reason in app.log, not just the console
            logging.getLogger("train").exception("Training failed: %r", e)
            raise
        for name, m in res.items():
            print(f"\n=== {name} model (walk-forward test on unseen period {m['test_period']}) ===")
            print(f"  {'REPLACED current model' if m.get('promoted') else 'KEPT current model'}: "
                  f"{m.get('promotion_reason', '')}")
            print(f"  label: {m.get('label', '?')}")
            if m.get("picks_net_pct") is not None:
                print(f"  MONEY: top {m['top_n']} picks/day on your watchlist averaged {m['picks_net_pct']:+.3f}% "
                      f"per trade after costs (win rate {m['picks_win_rate'] * 100:.0f}%, {m['picks_trades']} trades)"
                      f" vs {m['all_net_pct']:+.3f}% for all watchlist stocks")
                print("  per test period: " + ", ".join(f"{v:+.3f}%" for v in m.get("picks_net_pct_by_fold", [])))
            if m.get("top_rel_pct") is not None:
                wl = (f" | watchlist {m['top_rel_pct_watchlist']:+.4f}%"
                      if m.get("top_rel_pct_watchlist") is not None else "")
                print(f"  MONEY: its top-20% stocks beat the NIFTY by {m['top_rel_pct']:+.4f}% per 30 min{wl}"
                      f" (all stocks {m['all_rel_pct']:+.4f}%)")
                print("  per test period: " + ", ".join(f"{v:+.4f}%" for v in m.get("top_rel_pct_by_fold", [])))
            if m.get("folds"):
                print("  per-fold AUC: " + ", ".join(f"{f['auc']:.3f}" for f in m["folds"]))
            print(f"  accuracy {m['accuracy']:.3f}  vs always-guess-majority {m['baseline_accuracy']:.3f}")
            print(f"  AUC {m['auc']:.3f}  (0.50 = no skill)")
            if m.get("auc_watchlist") is not None:
                print(f"  AUC on your watchlist stocks {m['auc_watchlist']:.3f}  (trained on {m['universe_size']} "
                      f"stocks; used for the ML-alert gate)")
            print(f"  'up' rate: top-20% predictions {m['up_rate_top20pct']:.3f} | all {m['up_rate_all']:.3f}"
                  f" | bottom-20% {m['up_rate_bottom20pct']:.3f}")
            print(f"  avg return: top-20% {m['avg_ret_top20pct_pct']:+.3f}% | all {m['avg_ret_all_pct']:+.3f}%"
                  f" | bottom-20% {m['avg_ret_bottom20pct_pct']:+.3f}%")
        print("\nModels in ./models. Full metrics in models/*_metrics.json")

    elif args.command == "live":
        from src.live import LiveEngine
        LiveEngine(cfg).run()

    elif args.command == "once":
        from src.live import LiveEngine
        eng = LiveEngine(cfg)
        eng.refresh_daily()
        state = eng.tick()
        print(json.dumps(state, indent=2, default=str))

    elif args.command == "scan":
        from src import upstox
        from src.market import is_market_open, now_ist
        from src.scanner import Scanner, format_movers
        if not is_market_open():
            print("Market is closed: the scan needs today's prices (it works 09:15-15:30 IST on trading days).")
        sc = Scanner(cfg)
        client = upstox.provider(cfg)
        print(f"Scanning {sc.name.upper()} via {'Upstox (live quotes)' if client else 'Upstox day bars (not logged in)'}…")
        sc.run(now_ist(), client, cfg["watchlist"])
        print(_strip_html(format_movers(sc.result)))

    elif args.command == "picks":
        from src.alerts import send_telegram
        from src.config import STATE_DIR
        from src.data import get_daily, get_intraday
        from src.picks import compute_picks, format_saved
        idx = cfg.get("market_index", "^NSEI")
        daily = get_daily(cfg["watchlist"] + [idx], years=cfg["history"]["daily_years"])
        mkt = daily.pop(idx, None)
        intra = get_intraday(cfg["watchlist"], cfg["history"]["intraday_interval"], days=5)
        compute_picks(cfg, daily, mkt, intra)
        msg = format_saved(json.loads((STATE_DIR / "picks_latest.json").read_text()), cfg)
        print(_strip_html(msg))
        send_telegram(cfg, msg)

    elif args.command == "track":
        import pandas as pd
        from src import tracking
        from src.config import STATE_DIR
        from src.data import get_intraday
        from src.market import now_ist, session_finished_today
        today = now_ist().date()
        if args.date:
            sessions = [pd.Timestamp(args.date).date()]
        else:  # every saved picks file from the last ~60 days
            sessions = sorted(pd.Timestamp(f.stem.split("_")[1]).date() for f in STATE_DIR.glob("picks_2*.json"))
        sessions = [s for s in sessions if s < today or (s == today and session_finished_today())]
        if not sessions:
            print("No finished sessions with saved picks to score.")
            return
        days = min(59, (today - sessions[0]).days + 3)
        intra = get_intraday(cfg["watchlist"], cfg["history"]["intraday_interval"], days=days)
        for s in sessions:
            rows = tracking.evaluate_session(s, intra, float(cfg["tracking"]["cost_pct"]))
            for r in rows:
                res = (f"{r['net_ret_pct']:+.2f}% net" if r.get("net_ret_pct") is not None
                       else "(no price bars after the pick)")
                print(f"{s}  {r['ticker']:<14} {r.get('outcome', ''):<8} {res}")
        st = tracking.stats()
        if st.get("trades"):
            print(f"\nRecord: {st['trades']} trades, win rate {st['win_rate'] * 100:.0f}%, "
                  f"avg {st['avg_net_pct']:+.2f}% net, total {st['cum_net_pct']:+.1f}%  ({tracking.TRACK_FILE})")

    elif args.command == "brief":
        from src.alerts import send_telegram
        from src.live import LiveEngine
        eng = LiveEngine(cfg)
        eng.refresh_daily()
        msg = eng.build_brief()
        print(_strip_html(msg))
        send_telegram(cfg, msg)

    elif args.command == "upstox-login":
        from src import upstox
        if not upstox.configured(cfg):
            print("Set your Upstox API key and secret first (dashboard Settings → Live data, or in .env:\n"
                  "  UPSTOX_API_KEY=...\n  UPSTOX_API_SECRET=...)\n"
                  f"and register this redirect URL in your Upstox app: {upstox.settings(cfg)['redirect_uri']}")
            return
        url = upstox.auth_url(cfg)
        print(f"Opening the Upstox login page…\n{url}\n")
        webbrowser.open(url)
        try:
            t = upstox.wait_for_login(cfg, timeout_s=300)
        except OSError:
            # The running engine already listens on the redirect port and will catch the login itself.
            print("The alert engine is running and will catch the login. Finish it in the browser.")
            return
        except upstox.UpstoxAuthError as e:
            print(f"{e}\nIf the page after login didn't load, paste its full address here:")
            code = upstox.extract_code(input("> ")) if sys.stdin and sys.stdin.isatty() else None
            if not code:
                return
            t = upstox.exchange_code(code, cfg)
        print(f"✅ Upstox connected. Live prices until {t['expires_at']}.")

    elif args.command == "live-check":
        import time as _t
        from src import upstox
        from src.data import LAST_SOURCE, get_intraday
        st = upstox.status(cfg)
        print(f"Upstox keys set: {st['configured']} | "
              f"logged in: {st['connected']} (until {st['expires_at']})")
        c = upstox.provider(cfg)
        if c is None:
            print("Not logged in: 5-minute bars only, no live prices. Run  python app.py upstox-login  first.")
            intra = get_intraday(cfg["watchlist"][:3], cfg["history"]["intraday_interval"], days=2)
            for t, df in intra.items():
                print(f"  {t}: last 5m bar {df.index[-1]:%d %b %H:%M} ({LAST_SOURCE['by_ticker'].get(t)})")
            return
        t0 = _t.time()
        px = c.ltp(cfg["watchlist"] + [cfg.get("market_index", "^NSEI")])
        print(f"\nLTP for {len(px)} instruments in {(_t.time() - t0) * 1000:.0f} ms:")
        for t, p in px.items():
            chg = f"{(p['price'] / p['prev_close'] - 1) * 100:+.2f}%" if p.get("prev_close") else ""
            print(f"  {t:<16} ₹{p['price']:>10,.2f}  {chg}")
        intra = get_intraday(cfg["watchlist"][:3], cfg["history"]["intraday_interval"], days=2)
        for t, df in intra.items():
            print(f"  {t}: last 5m bar {df.index[-1]:%d %b %H:%M} ({LAST_SOURCE['by_ticker'].get(t)})")

    elif args.command == "test-telegram":
        from src.alerts import send_telegram
        ok = send_telegram(cfg, "👋 Test message from your NSE stock alert bot.")
        print("Sent ✅" if ok else "Failed ❌ – check the token / chat id (python app.py setup)")


if __name__ == "__main__":
    main()
