# NSE Stock Alert

Analyses real NSE stock history, predicts short-term moves during market hours (9:15–15:30 IST),
and sends alerts to Telegram, with a live web dashboard.

All prices come from the Upstox API. There is no sample or simulated data anywhere in the code:
if Upstox returns nothing for a stock, it is retried, then skipped and logged.

## What it does

| Feature | How |
|---|---|
| **Intraday trade signals** (main mode) | A BUY or SHORT SELL message when a stock's verdict turns, with stop-loss and target, then a matching SELL / BUY TO COVER when the trade ends: stop, target, signal reversed, model turned, or the 15:15 square-off. Every trade is recorded after costs and marked 🧪 PAPER until the forward record earns it (`/trades`, dashboard). `python app.py backtest` replays the same rules on the 5-minute archive |
| Historical analysis | ~8 years of daily bars + 5-minute bars for every stock in your watchlist, plus the NIFTY 50 index as market context. 5-minute bars are archived locally every day, so the training history keeps growing |
| Predictions | Two LightGBM models: **daily** (will this stock's pick trade beat the median stock's tomorrow? ranked against the whole NIFTY 200) and **intraday** (will it beat the NIFTY over the next 30 minutes?), tested walk-forward on data they never saw |
| Swing portfolio | The strategy that held up best in testing: every 20 sessions, after the close, the top 10 NIFTY 200 stocks by 12-1 month momentum, to buy at the next open and hold. Paper-tracked against the whole index (`/swing`, dashboard) |
| Strategy research | `python app.py research` tests ML models (LightGBM classifier / regressor / ranker, linear) and rule-based strategies (momentum, reversal, low volatility) with 1-, 5- and 20-day holds on the same walk-forward data, after costs |
| Live scanning | NSE hours 09:15–15:30 IST, holidays handled. A full scan ~3 s after each 5-minute bar closes; once logged in to Upstox, also real-time prices every 5 s |
| Alerts | Technical (RSI, VWAP, Bollinger; MACD/EMA optional), volume spikes and fast moves, your own price levels, ML predictions. By default only sent when 2+ signals agree, as one message per scan |
| Market scanner | The whole NIFTY 200 (or 50/100/500) every 30 s (logged in): stocks with unusual volume *and* a real move are announced and join the full live scan. Breadth, gainers, losers in `/movers` and the dashboard |
| Daily buy picks | At 09:35 IST: top intraday long candidates with entry, stop-loss and target |
| Live pick tracking | Live P&L for today's picks, and a Telegram message the moment one hits its target or stop |
| Track record | After each close, the day's picks are replayed on real 5-minute bars (target / stop / close, after costs) |
| Live board | One pinned Telegram message, edited every minute: NIFTY, breadth, picks P&L, your watchlist, unusual stocks. `/board` re-posts it |
| Stale-feed alarm | A Telegram message if live prices stop, freeze, or the Upstox login lapses during market hours, and another when they're back |
| Reports | Pre-market brief at 09:05, end-of-day summary at 15:35 |
| Buy / Sell / Avoid | Every scanned stock gets a verdict from VWAP, EMA 9/21, MACD, the daily trend (1 vote each) and the ML model (2 votes, only when it has a proven edge). ≥ +3 → BUY, ≤ −3 → SELL (intraday short or exit), otherwise AVOID. Vetoed when overbought/oversold, volume has dried up, or after 14:45. Comes with a stop-loss and target, and shows in the dashboard, in every alert and via `/verdict`. Tune it under `verdict:` in `config.yaml` |
| Telegram commands | `/status`, `/picks`, `/price`, `/add`, `/level`, `/mute` … from your phone |
| Dashboard | Live watchlist, market scanner, charts, picks (with live P&L), track record, alert history, model performance, settings |

## Quick start (3 steps)

1. **Install Python 3.13** from https://www.python.org/downloads/ (the pinned package versions need a
   recent Python; 3.13 is what this is tested with). Windows: tick **"Add Python to PATH"** during install.
2. **Unzip** this folder anywhere.
3. **Start it:**
   - Windows: double-click **`start.bat`**
   - Mac/Linux: open a terminal in the folder and run **`./start.sh`**

The first start does everything for you:

- installs the packages (a few minutes; again only when `requirements.txt` changes)
- asks for your Telegram bot token. To get one, open **@BotFather** in Telegram, send `/newbot`
  and follow the prompts. Then send your new bot any message and the setup finds your chat ID by
  itself. (Press Enter to skip Telegram; alerts still show on the dashboard.)
- downloads real market history and trains the models (a few minutes)
- opens the dashboard at **http://localhost:8501** and starts the alert engine

It sleeps outside market hours and on NSE holidays, wakes for the 09:05 brief and the 9:15 open,
and retrains itself every week.

### Market data (Upstox)

All data comes from Upstox. Price bars (8 years of daily bars, 5-minute bars, today's bars) are
public and need no login. Live prices need an Upstox app and a daily login:

| | Logged in to Upstox | Not logged in |
|---|---|---|
| Live prices (dashboard, `/price`, pick entries) | streamed, ~1 s (5 s polling if the stream drops) | last 5-minute bar |
| Your price-level alerts | within ~1 s of the cross | at each 5-minute bar close |
| Technical / volume / ML alerts | ~3 s after each 5-minute bar closes | same |
| Market scanner | every 30 s (live quotes) | every 5 min (day bars, one request per stock) |

One-time setup:
1. Log in to Upstox and open the developer apps page (Upstox account → Apps / developer console),
   create a new app, and set its **Redirect URL** to exactly
   `http://127.0.0.1:5055/upstox/callback`.
2. Copy the app's **API key** and **API secret** into the dashboard: **⚙️ Settings → Live data
   (Upstox)** → *Save Upstox keys* (they're stored in `.env`, never in `config.yaml`).

Every trading day (Upstox logins expire at 03:30 and can't be refreshed):
- At 08:30 the bot sends a Telegram message with a login link. **On this PC**, tap/click it and log in;
  the engine catches the login by itself. **On a phone**, the page after login won't load: copy its
  address and send it to the bot as `/upstox <address>`.
- Or run `python app.py upstox-login`, or use *Log in to Upstox* in Settings.

Until you log in, everything keeps working on 5-minute bars; only the live-price features wait.
Once logged in, prices arrive over Upstox's WebSocket feed (`data.stream`, on by default); if the
stream drops, the engine polls every `data.ltp_seconds` until it reconnects.

The app stays under Upstox's request limits (50/s, 500/min, 2000/30 min) by itself. Background work
such as a training download uses a smaller share, so live scans never wait for it.
Check the connection any time with `python app.py live-check` or `/status`.

### Run it automatically (Windows, recommended)

Double-click **`install_autostart.bat`** once. The engine then starts hidden (no window) when you log
on, and again every weekday at 08:50 in case it stopped. Only one copy ever runs: starting
`start.bat` while it's running just opens the dashboard. Logs are in `logs/app.log`.
To stop running automatically, double-click **`uninstall_autostart.bat`**.

Your computer must be on (not asleep) and online during market hours.

## Telegram commands

Send these to your bot (only your own chat id is obeyed):

| Command | What it does |
|---|---|
| `/status` | market, data feed health, last scan, stocks added by the scanner, alerts today, mute state, model AUCs |
| `/trades` | intraday trades: open positions with live P&L, today's exits, the forward record and whether signals are PAPER or LIVE |
| `/picks` | latest daily picks, with live P&L and target/stop status during the session (daily picks are off in intraday mode) |
| `/swing` | the monthly momentum swing portfolio: holdings, P&L since entry, next rebalance, forward record |
| `/movers` (or `/scan`) | market scanner: unusual stocks across the index, breadth, top gainers and losers |
| `/board` | re-post the pinned live board at the bottom of the chat (after hours: show the final one) |
| `/price INFY` | price, day change, RSI, VWAP, model P(up) |
| `/verdict` · `/verdict INFY` | BUY / SELL calls with stop-loss and target (AVOIDs listed by name), or one stock in detail |
| `/add TATASTEEL`, `/remove TATASTEEL` | edit the watchlist |
| `/level SBIN above 850 breakout` | add a price alert (`below` works too) |
| `/levels`, `/unlevel SBIN` | list / remove price alerts |
| `/mute 30m`, `/mute 2h`, `/mute today`, `/unmute` | pause alerts (picks and reports still arrive) |
| `/track` | the picks' paper-trading record |
| `/brief` | pre-market brief now |
| `/version` | which code the engine is running, and whether newer code on disk needs a restart |
| `/upstox`, `/upstox <address>` | live-data login status / link; finish the login from a phone |

## Changing settings

Use the dashboard's **⚙️ Settings** tab to add or remove stocks, set price levels, switch alert types
and noise control (confluence, quiet period, 5m/15m), change picks (time, count, score, stop/target,
the model-edge rule), reports, scan interval and Telegram. Changes apply within a minute; there's no
need to restart (except for switching Telegram commands on or off).

## Commands (optional, for advanced use)

```bash
python app.py start           # what start.bat runs: setup if needed + engine + dashboard
python app.py start --no-browser
python app.py setup           # (re)connect Telegram
python app.py train           # retrain now and print the walk-forward test results
python app.py backtest        # replay the intraday trade rules on the 5-minute archive (--universe: NIFTY 200)
python app.py once            # one scan right now, prints the state
python app.py scan            # one market-wide scan right now, prints the movers
python app.py picks           # compute and send buy candidates now (next session after 15:45)
python app.py track           # score all saved picks from the last ~60 days
python app.py swing           # today's swing ranking + back-test (preview: saves and sends nothing)
python app.py research        # compare algorithms and holding periods on the local history (~10 min)
python app.py research --intraday [--universe]  # rank intraday entry setups on the 5-minute archive
python app.py brief           # send the pre-market brief now
python app.py live            # engine only, no dashboard
python app.py dashboard       # dashboard only
python app.py test-telegram   # send a test message
python app.py upstox-login    # log in to Upstox for today's real-time data
python app.py live-check      # show the data source and live prices right now
python -m pytest              # run the tests (pip install -r requirements-dev.txt first)
NSE_LIVE_TESTS=1 python -m pytest -m live   # also check the real Upstox API (no login needed)
```

On Mac/Linux, run these with `.venv/bin/python` instead of `python`. On Windows, use `.venv\Scripts\python`.

## config.yaml

Everything in the Settings tab is stored in `config.yaml`, which you can also edit by hand:

- `watchlist` – NSE stocks as `SYMBOL.NS`, BSE stocks as `SYMBOL.BO`.
- `market_index` – `^NSEI` (NIFTY 50, default), `^NSEBANK` or `^BSESN` (SENSEX).
- `history.intraday_days` – sessions of 5-minute bars the intraday model trains on (default 250, about
  a year). The first download takes 30–60 minutes because of Upstox's limits; it runs in the background
  and later runs fetch only the new days.
- `signals.*` – thresholds for each alert type, or `enabled: false` to switch one off.
- `signals.technical.*` – individual crosses (`rsi_cross`, `vwap_cross`, `bollinger_breakout`,
  `macd_cross`, `ema_cross`; MACD and EMA are off by default because they fire very often on short bars)
  and `timeframe: 5m | 15m`.
- `signals.confluence` – when enabled (default), an alert is sent only if `min_signals` different signal types
  agree in the same direction within `window_minutes`. Your price levels and big day moves are always sent.
- `signals.quiet_after_open_minutes` – no alerts in the first minutes after 09:15 (price levels excepted).
- `signals.price_levels.levels` – your own breakout / stop-loss levels.
- `daily_picks` – send time, number of picks, minimum score, stop/target sizing; `min_test_auc` and
  `require_model_edge` (see below).
- `reports` – pre-market brief and end-of-day summary on/off and times. Write times in quotes
  (`'15:35'`): unquoted, YAML reads some times as numbers.
- `tracking.cost_pct` – round-trip cost used for the track record (default 0.1%).
  `tracking.live_alerts` – Telegram message when a pick hits its target or stop (default on).
- `scanner` – the market-wide scan: `universe` (`nifty50 | nifty100 | nifty200 | nifty500`), how often
  (`every_seconds` when logged in, `no_login_every_minutes` without), what counts as unusual (`min_rvol`,
  `min_move_atr`, `min_turnover_cr`), and `max_promoted` / `hold_minutes` for stocks added to the live scan.
- `board` – the pinned live board: `enabled`, `every_seconds` (60), `pin`.
- `swing` – monthly momentum portfolio: `strategy`, `hold_days` (20), `top_n` (10), `buffer_n` (20 — keep existing holdings while in the top `buffer_n` to reduce churn), `regime_filter` (`false` — when `true`, scale exposure to `below_ma_exposure` [0.5] if NIFTY is below its 200-DMA), `score` (`raw` | `vol_scaled`), `cost_pct` (0.3), `send_at` (`'16:00'`), `require_edge`.
- `training.universe` – which index the models also learn from (`nifty50 | nifty100 | nifty200 | nifty500 | watchlist`).
- `health` – the stale-feed alarm: `stale_seconds` (failed price requests), `frozen_minutes` (no price
  changed at all), `bars_grace_minutes`, `scan_fail_minutes`.
- `telegram.commands` – Telegram commands on/off.
- `live.alert_cooldown_minutes` – stops the same alert repeating. "Day move" alerts are sent once per day.
- `extra_holidays` – NSE holidays to add by hand (e.g. `["2027-01-26"]`) if the holiday calendar package
  doesn't know the year yet; the bot warns in the log and on Telegram when it looks incomplete.

Saving from the dashboard keeps the comment lines in `config.yaml` (a comment at the end of a value
line is not kept).

**Secrets:** the Telegram bot token and chat id are stored in `.env` (git-ignored), not in `config.yaml`,
so `config.yaml` is safe to share. Environment variables `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` override `.env`.

## How the picks are scored

1. The daily model gives each stock P(its pick trade beats the median stock's that session), using only
   completed daily bars and ranking it against the whole training universe on the same day
   (percentile ranks of momentum, volume, volatility and trend, plus its return relative to its sector).
2. Small adjustments from what today shows so far: trading above VWAP (+), daily trend up (+),
   overbought daily RSI (−), gap-up over 2% (−).
3. Stocks above `min_score` are ranked; the top N are sent with
   entry = current price, stop = entry − 1.0 × intraday ATR, target = entry + 1.5 × intraday ATR.

If the daily model's test AUC is below `daily_picks.min_test_auc` (0.52), picks are sent with a
**"no proven model edge"** warning: they're then a rule-based watchlist, not predictions. Set
`require_model_edge: true` to send nothing in that case.

Outside market hours (after 15:45 IST or on weekends), `python app.py picks` scores the *next* session
using today's final daily bar; levels are reference prices from the last close, so re-check them at the open.

## Market scanner

Your watchlist gets the full treatment (technical signals, confluence, picks). The scanner covers the
rest of the market cheaply:

1. **Every 30 s** (logged in) it takes one snapshot of every stock in the index: price, day high/low/open,
   volume (2 requests for 200 stocks). Not logged in, it reads each stock's day bar every 5 minutes instead.
2. Each stock is rated on two things measured against **its own** history:
   - **relative volume**: today's volume so far ÷ what it normally trades by this time of day
     (20-day average × the usual share of a day's volume traded by now);
   - **move ÷ ATR**: today's change from yesterday's close ÷ its average daily range.
3. A stock is **unusual** when both are high (default: volume ≥ 2× normal *and* a move ≥ 1 ATR), it trades
   at least ₹25 crore a day, and it isn't locked at its circuit limit.
4. Unusual stocks that aren't on your watchlist are **added to the live scan** (up to 10) and announced once
   with "🔥 Market scanner". They stay for 45 minutes after they stop being unusual.

Replayed on 28 Oct – 3 Nov 2026 (whole-day numbers), this flagged 7–10 of the NIFTY 200 per day.
The scanner finds stocks that are *moving unusually*; it does not predict where they go next. Relative
volume uses a typical NSE intraday volume curve, so it's an estimate, least reliable in the first 15 minutes.

## Intraday trade signals

The app's main job (`trading:` in `config.yaml`; daily picks and the swing portfolio are switched off).

* **Entry**, at a 5-minute scan between `start_after` (09:30) and `no_new_after` (14:45): a stock's
  verdict *turns* BUY (long) or SELL (short) between two scans of the same session. The first scan
  after a start or restart only records verdicts, so a stock that was already BUY is not a new signal.
  When the intraday model has a proven edge it must agree. `model_veto_prob` (off by default, e.g. 0.7)
  lets a strong contrary model reading block an entry before then; leave it off while the intraday
  model's AUC is below 0.5, because its readings are noise.
* **Limits**: at most `max_open` positions, `max_same_side` (2) of them in one direction (four shorts at
  once are one bet on the market falling), `max_trades_per_day` trades, and no new entries once the
  day's closed trades sum to −`max_daily_loss_pct` (1.5%) or `max_stops_per_day` (3) stops are hit.
  Set a limit to 0 to turn it off. Open positions keep running to their own exits.
* **Exit**, whichever comes first: the stop-loss or target (live prices every second, plus completed
  bars' High/Low), the verdict flipping to the other side, the model turning against the trade, or
  `square_off_at` (15:15).
* **Costs** (`trading.costs`): the NSE intraday charges for `capital_per_trade` (₹20 or 0.03% brokerage per
  order, STT 0.025% on the sell leg, exchange and SEBI fees, stamp duty 0.003% on the buy leg, 18% GST)
  plus `slippage_pct_per_side` (0.05%): about 0.18% a round trip on ₹1 lakh. Check your broker's current
  rates. `costs.model: flat` uses `tracking.cost_pct` instead.
* **Record**: every closed trade goes to `data/intraday_trades.csv` with its net return after
  those costs. With `mode: auto`, signals are marked 🧪 PAPER until the record has
  `live_min_sessions` sessions and `live_min_trades` trades averaging at least `live_min_avg_net_pct`,
  and go back to PAPER if it drops below. The app never places orders.
* **Back-test**: `python app.py backtest` replays the same rules on the archive (entering at the next
  bar's open, without the model vote, since the model was trained on those bars), applies the same
  limits across all stocks, and saves each run to `data/backtest_intraday.json` (last 20) so the
  output shows how a rule change compares with the previous run.

### Intraday setup research

`python app.py research --intraday` (add `--universe` for the NIFTY 200, about 3 minutes) replays
well-known intraday setups on the same bars, fills and costs as the back-test: opening range breakout
(15 / 30 min), gap-and-go and gap fade, relative strength against the NIFTY at 10:15, volume spikes
(follow and fade), VWAP pullbacks, the current verdict rules, and a plain "buy at 09:30" baseline.
Each runs with the verdict's ATR stop and target, and with a 60-minute time exit. The year is split into
four periods; setups are ranked on the first three, and the last one only confirms. Results are saved
to `data/research_intraday.json`.

Result on 6 Nov 2025 – 8 Nov 2026 (NIFTY 200, 250 sessions): **no setup clears the ~0.18% round-trip
cost.** The best ones make +0.02% to +0.06% per trade before costs, and every one loses 0.13–0.22% per
trade after them, in every period. Five-minute setups on liquid large caps move too little per trade to
pay for intraday costs; an edge has to come from bigger moves per trade (longer holds, fewer trades)
or much lower costs.

## Live pick tracking

From the moment picks are sent, each one is followed live: entry, current price, P&L after costs, and
⏳ open / 🎯 target / 🛑 stop. A Telegram message arrives the moment a pick hits its target or stop
(within ~5 s with Upstox; completed 5-minute bars also catch spikes between two price checks). Picks
computed the evening before are entered at the open, with stop and target shifted by the same amount.
The rules are the same as the end-of-day track record, so the live view and the record agree.

## Stale-feed alarm

During market hours a quiet chat can mean a quiet market, or a broken feed. The bot tells you (once)
when:
- the Upstox login is missing or expired (scans continue on 5-minute bars; the message has the login link),
- live price requests fail for 60 s,
- prices come back but none has changed for 3 minutes (halt or stuck feed),
- the newest 5-minute bar is older than it should be,
- scans keep failing for 5 minutes,

and again with ✅ when it recovers. Short blips stay silent, and nothing is sent outside market hours.
`/status` and the dashboard show current problems.

## Track record

After each close, every pick is replayed on that day's real 5-minute bars: exit at the stop or target,
whichever is touched first (the stop is assumed first if one bar touches both), otherwise at the close.
Picks made outside market hours are entered at the next open. Results, after `tracking.cost_pct`, are in
`data/track_record.csv`, the dashboard's **Track record** tab, `/track`, and the daily summary.
This is the number that matters: judge the picks on at least a month of it.

## Swing portfolio (monthly momentum)

`python app.py research` compared every approach above on the same walk-forward data, after costs.
Two findings shaped this feature:

- **Intraday trades lost money with every algorithm.** Buying NIFTY 200 stocks at the open and selling at
  the close has lost about 0.17% per trade on average over 8 years once costs are paid; better stock
  selection shrank the loss but never turned it into a profit.
- **Multi-week holds were the only profitable ones, and the simplest rule was the robust one.** The ML
  models' best 20-day results depended on which day the monthly rebalance fell; 12-1 month momentum
  beat the equal-weight index on 8-10 of 10 rebalance calendars, in every calendar year, including
  2019-2023, which was not used to choose it.

How it runs: on a rebalance day the engine ranks the universe after the close (16:00 IST) by the return
from 12 months ago to 1 month ago (`score: raw`, or divided by 63-day volatility with `score: vol_scaled`),
and sends the top 10 to Telegram: buy at the next open, equal amounts, hold until the next rebalance 20
sessions later. Existing holdings that remain in the top `buffer_n` (default 20) are kept to cut churn;
the rest are swapped. Entry prices fill in from the next open, and every finished period is recorded in
`data/swing_record.csv` against the equal-weight universe. Settings: `swing:` in `config.yaml`
(`strategy`, `hold_days`, `top_n`, `buffer_n`, `regime_filter`, `below_ma_exposure`, `score`, `cost_pct`,
`require_edge`).

Benchmark across 10 rebalance calendars (NIFTY 200, 0.3% delivery costs; **absolute returns are inflated
by survivorship bias** because today's index members are used):

| Variant | Dec 2019 – Feb 2024 | Feb 2024 – Oct 2026 | Max DD (all) | Worst month | Turnover |
|---|---|---|---|---|---|
| Baseline (`buffer_n=10`, `raw`) | +73.0%/yr | +18.8%/yr | -32.9% | -41.7% | 0.27 |
| `buffer_n=15` | +75.1%/yr | +22.5%/yr | -33.3% | -39.6% | 0.16 |
| `buffer_n=20` | +75.1%/yr | +27.6%/yr | -31.9% | -35.2% | 0.13 |
| `regime_filter=true` (`0.5`) | +65.0%/yr | +16.8%/yr | -28.6% | -41.7% | 0.27 |
| `buffer_n=20` + `regime_filter=true` | +64.7%/yr | +23.8%/yr | -26.4% | -35.2% | 0.13 |
| `score=vol_scaled` | +60.0%/yr | +16.0%/yr | -28.6% | -37.2% | 0.32 |

**Read the back-test with care.** The universe is today's index members, so stocks that dropped out of the
index are missing (survivorship bias): it flatters both the strategy and the benchmark, momentum most, so
real returns will be lower. Momentum also falls hard when the market turns: the worst back-tested month
lost over 40% (March 2020). Tax (short-term capital gains) is not included. Paper-trade it for a few
months and compare the forward record with the back-test before using real money.

## How the models are tested and updated

- **Walk-forward:** the most recent 40% of history is split into 4 periods; each is predicted by a model
  trained only on data before it. The dashboard shows the AUC per period, so you can see whether any
  edge is stable.
- **No silent downgrades:** a weekly retrain only replaces the current model if its walk-forward AUC is
  not worse (within 0.005). Otherwise the old model stays and the candidate's metrics are saved as
  `models/*_candidate_metrics.json`.
- **Trained on many stocks, judged on yours:** the models learn from your watchlist plus the
  `training.universe` index (NIFTY 200 by default, ~10× more examples), but the AUC that decides
  promotion, the picks' edge warning and the ML-alert gate is measured **on your watchlist stocks only**.
  Set `training.universe: watchlist` to train on the watchlist alone.
- **Stored history:** daily bars live in `data/history/1d/` and 5-minute bars in `data/history/5m/`.
  Only new days are downloaded; if Upstox re-adjusts a stock's past prices (split, bonus), that stock's
  history is downloaded again. The intraday model trains on the newest `history.intraday_days` sessions.
- **Training runs in the background** in the engine, so alerts keep working during the weekly retrain.
- **Picks need an edge:** `daily_picks.require_model_edge` is on by default, so no picks are sent while
  the daily model's walk-forward AUC on your watchlist is below `min_test_auc`.

## Run it on a server (24/7, without your PC)

The engine only needs a small always-on Linux machine; Telegram, `/upstox` and the dashboard work
from your phone. Files for this are in `deploy/`.

**1. Get a server.** Ubuntu 24.04, 4 GB RAM recommended (2 GB works: the nightly model training
peaks at about 1.3 GB on top of the engine, and setup adds swap), about 10 GB of disk, in India (Mumbai / Hyderabad / Bangalore) for the lowest delay
to Upstox. For example AWS Lightsail, DigitalOcean, or Oracle Cloud's Always Free tier (ARM). Note its
public IP and log in with `ssh root@<ip>`, then create a normal user for the app:

```bash
adduser nse && usermod -aG sudo nse && su - nse
```

**2. Give the server read access to the (private) repository** with a deploy key:

```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 && cat ~/.ssh/id_ed25519.pub
```

Copy the printed line into a file `server.pub` on your PC, then on the PC:
`gh repo deploy-key add server.pub --title "nse server"` (read-only). Back on the server:

```bash
git clone git@github.com:HarshalChugwani2005/nse-stock-alert.git && cd nse-stock-alert
```

**3. Move your data from the PC** (history, models, trade record, Telegram/Upstox keys), so nothing has to be
downloaded or retrained. On the PC, **stop the engine first** (two engines send every alert twice):
close any `start.bat` window and run `uninstall_autostart.bat` (removes the autostart and stops a hidden
engine). Then in PowerShell in the project folder:

```powershell
tar -czf nse-data.tgz data models .env
scp nse-data.tgz nse@<ip>:~/nse-stock-alert/
```

On the server: `cd ~/nse-stock-alert && tar -xzf nse-data.tgz && rm nse-data.tgz`

**4. Install and start** (Python 3.13, packages, IST clock, swap on small machines, two services that
start at boot and restart after a crash; the tests run first):

```bash
bash deploy/setup.sh
```

Telegram gets "NSE alert bot started … Code: <commit>". Check any time with `systemctl status nse-engine`
or `tail -f logs/app.log`.

**Daily Upstox login from the phone:** tap the link in the 08:30 reminder, log in; the page after login
won't load (it points at 127.0.0.1) – copy its address and send `/upstox <address>` to the bot.

**Dashboard.** It has no password and can change settings, so it is never on a public address:
- from a PC: `ssh -L 8501:127.0.0.1:8501 nse@<ip>`, then open http://localhost:8501;
- from the phone: install [Tailscale](https://tailscale.com) on the server (`curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up`)
  and the phone, then `DASHBOARD_ADDRESS=$(tailscale ip -4) bash deploy/setup.sh` and open
  `http://<tailscale ip>:8501` on the phone.

**Updating** after you merge to `main`: `bash deploy/update.sh` on the server. It pulls, installs new
packages, runs the tests and restarts only if they pass; settings you changed in the dashboard are kept.
The bot also tells you when code on disk is newer than what's running (`/version`).

## Honest limitations

- **Without the daily Upstox login there are no live prices**, only 5-minute bars. Daily history is
  adjusted for splits and bonuses, not for dividends.
- If Telegram can't be reached, messages wait in `data/state/telegram_outbox.json` and are sent (marked
  "Delayed") when it's back. Messages more than 3 hours old are dropped instead.
- Secrets (bot token, Upstox tokens) are removed from every log line before it is written.
- **Short-term price direction is close to a coin flip.** Expect walk-forward AUC around 0.50–0.54.
  A model with a small edge can still lose money after brokerage, STT and slippage. ML alerts mute
  themselves if the intraday model's test AUC is below `signals.ml.min_test_auc`.
- The last 5-minute bar of the day (15:25) nearly always shows a volume spike from closing trades.
- This is an analysis and alerting tool, **not investment advice**. Paper-trade it (the Track record
  does this for you) before risking money, and always use the stop-loss.

## Project layout

```
start.bat, start.sh          one-click launchers (reinstall packages when requirements.txt changes)
install_autostart.bat        run hidden at logon + weekday mornings (Windows Task Scheduler)
uninstall_autostart.bat      remove that
app.py                       CLI: start / setup / train / live / once / picks / swing / research / track / brief / dashboard
dashboard.py                 Streamlit dashboard
config.yaml                  watchlist, thresholds, schedule (no secrets)
src/config.py                config + .env loading, defaults
src/data.py                  daily/intraday bars from Upstox, cache (IST timestamps)
src/upstox.py                Upstox login, live LTP/quotes, public candles, rate limiter
src/stream.py                Upstox WebSocket price stream
src/logsafe.py               removes secrets from log lines
src/store.py                 local 5-minute bar archive
src/market.py                NSE hours and holidays
src/indicators.py            RSI, MACD, EMA, Bollinger, ATR, VWAP
src/features.py              model features (no look-ahead)
src/model.py                 training, walk-forward evaluation, promotion rule
src/signals.py               alert rules + confluence
src/alerts.py                Telegram delivery, cooldown, alert log
src/scanner.py               market-wide scanner (index list, baseline, rating, promotion)
src/research.py              strategy research: algorithms x holding periods, walk-forward, after costs
src/swing.py                 monthly momentum swing portfolio: ranking, rebalance, record, back-test
src/trader.py                intraday trade signals: entries, exits, square-off, forward record, back-test
src/intraday_research.py     intraday setup research: ORB, gaps, relative strength, volume spikes, VWAP pullbacks
src/version.py               which code is running; warns when the code on disk changed (restart needed)
deploy/setup.sh              one-time Linux server setup: Python 3.13, packages, IST clock, systemd services
deploy/update.sh             pull, test, restart on the server
deploy/*.service             systemd units for the engine and the dashboard
src/picks.py                 daily buy candidates
src/pickwatch.py             live tracking of today's picks (target/stop messages)
src/tracking.py              picks paper-trading record
src/health.py                stale-feed alarm
src/board.py                 pinned live board in Telegram
src/reports.py               pre-market brief, end-of-day summary
src/bot.py                   Telegram commands
src/lock.py                  single-instance lock
src/live.py                  the engine loop and daily schedule
src/setup_wizard.py          Telegram setup with chat-id auto-detect
tests/                       pytest suite (no network)
```

Generated at runtime: `data/` (cache, history, alerts.csv, track_record.csv, state), `models/`,
`logs/app.log` (rotated at 5 MB), `.env` (Telegram secrets).
