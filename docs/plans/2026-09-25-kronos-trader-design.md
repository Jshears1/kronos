# Kronos Crypto Trader: Design

> **Status (Dec 2026):** historical. This plan came from an earlier local experiment. The repo went with plain scripts (signals.py, backtest.py, validate.py, app.py) instead of Freqtrade. The staged gates (forecast, then backtest/paper trade, then live only after passing) still apply.

Date: 2026-09-25
Owner: Jesse
Build tool: Claude Code (run on the machine that will host the bot)

## Goal

A: See Kronos forecasts for BTC and ETH.
B: Backtest and paper trade a Kronos-based strategy.
C: Trade live on Kraken, only after B passes its gates.

Kronos only forecasts price candles. It does not trade and it does not guarantee returns. The trading edge has to show up in the tests below, not on faith.

## Decisions

| Area | Decision |
|---|---|
| Exchange | Kraken spot. US-accessible and officially supported by Freqtrade |
| Framework | Freqtrade (backtesting, dry-run and live all run the same strategy code) |
| Model | Kronos-small (Kronos-mini if the CPU is too slow). CPU-only PyTorch build |
| Pairs | BTC/USD and ETH/USD to start |
| Timeframe | 4h candles |
| Direction | Long-only, spot, no leverage, no shorting |
| Alerts | Freqtrade Telegram bot |
| Live host | Small always-on VPS (a laptop that sleeps is not acceptable for stage C) |

## Architecture

```
Kraken OHLCV ─> Freqtrade data store ─> Forecast step (Kronos) ─> forecast cache (feather/parquet)
                                                                        │
                                           KronosStrategy.populate_indicators reads the cache
                                                                        │
                                  entry/exit signals ─> Freqtrade: backtest | dry-run | live
```

Components:

1. `forecaster/`: a wrapper around Kronos. Input: the last N candles (lookback 400 or less, within Kronos's context limit). Output: predicted close for the next H candles (H = 6, which is 24h on 4h candles), plus a spread across several sampled paths as an uncertainty measure.
2. `forecaster/precompute.py`: builds the forecast cache for backtesting using a rolling window. Each forecast uses only candles up to time t. Running Kronos inside every backtest is too slow on a CPU, so forecasts are computed once and cached.
3. `user_data/strategies/KronosStrategy.py`: the Freqtrade strategy. It reads the cache in backtests and calls the forecaster live on each new closed candle.
4. `dashboard/`: stage A. A chart per pair showing history, the forecast path and the uncertainty band.

## Signal logic (v1, deliberately simple)

- `exp_ret = predicted_close[t+H] / close[t] - 1`
- Enter long if `exp_ret > entry_threshold` AND the uncertainty is below a cap. The threshold must be larger than round-trip fees plus slippage plus a buffer.
- Exit if `exp_ret < exit_threshold`, the stoploss is hit, or the position has been held longer than H candles.
- Stoploss runs on the exchange (Kraken supports this), so it still fires if the bot goes down.
- Tune thresholds on the training period only.

## Data

- The Kraken API returns only 720 historical candles. That is enough for dry-run and live trading but not for backtesting.
- For backtesting, use Freqtrade's `--dl-trades` and/or Kraken's quarterly trade CSV files, then run `freqtrade convert-trade-data --exchange kraken --format-from kraken_csv --format-to feather` (see the Freqtrade exchange notes).
- Split the data: train/tune on the older portion, and hold out at least the most recent 12 months for the out-of-sample test.

## Gates (hard stops)

| Gate | Pass criteria |
|---|---|
| A to B | Forecasts render. Directional hit rate on the held-out data is reported honestly, whatever it is |
| B backtest to paper | On the held-out period, after fees: beats buy-and-hold OR has a clearly better risk-adjusted return, with max drawdown within the limit Jesse sets in advance. At least 30 trades |
| Paper to live | 4 to 8 weeks of dry-run. Results roughly match the backtest's expectation. No crashes, no missed candles |
| Live scaling | Start with capital Jesse can afford to lose completely. Only scale after 3 months of live results in line with paper |

If a gate fails: stop and redesign. Do not loosen the gate.

## Risk controls (live)

- Kraken API key: query and trade permissions only. **Withdrawals disabled.**
- Keys stored in `.env` / Freqtrade config outside git, and listed in `.gitignore`.
- Freqtrade protections: MaxDrawdown, StoplossGuard, CooldownPeriod.
- Hard daily loss limit and a manual kill switch (Telegram `/stop`).
- `max_open_trades` = 2 and a fixed stake per trade.
- Raise the rateLimit (the delay between requests, in ms) if Kraken returns "Rate limit exceeded".

## Error handling

- If Kronos throws an error or times out, emit no signal. Never trade on a missing forecast.
- If data is stale (last candle older than 1 timeframe), emit no signal and send a Telegram alert.
- Log every forecast next to its signal so decisions can be audited.

## Testing

- Unit test: the forecaster returns the right shape, and there is no lookahead (the forecast at t must be unchanged when data after t is deleted).
- Backtest reproducibility: fixed seeds and a fixed forecast cache.
- Compare the strategy against a baseline with no model (for example a simple moving-average crossover). If Kronos can't beat a trivial baseline, it adds no value.

## Out of scope for v1

Leverage, futures, shorting, altcoins, running more than one model, minute-level timeframes, fine-tuning Kronos.

---

## Kickoff prompt for Claude Code

Existing install (checked 2026-09-25): `~/Kronos` is a clone of shiyu-coder/Kronos with a `.venv` (Python 3.12, torch 2.14.0+cpu), `fetch_data.py` (pulls from Yahoo), `backtest.py` (a walk-forward forecast test against a naive baseline) and a working web UI. That's sound, so reuse it.

Run from `~/Kronos` (`cd ~/Kronos && claude`):

```
Read docs/plans/2026-09-25-kronos-trader-design.md. Do Stage A gate only, then stop and report.
1. Commit the current work in ~/Kronos to a new branch "jesse-local" (exclude data/ and webui/prediction_results/ via .gitignore).
2. Fetch BTC-USD and ETH-USD at 1h for 730d with fetch_data.py, then resample to 4h (add a --resample option).
3. Run backtest.py on each 4h file: --model small --pred-len 6 --origins 60 --stride 6 --samples 5.
   Also run the same on the 1d files with --origins 60.
4. Report in a table: MAPE vs naive, skill vs naive, direction hit %, wins/origins, runtime per forecast.
5. Add a unit test proving no lookahead (deleting data after t doesn't change the forecast at t).
Do not install Freqtrade, write strategy code, or ask for API keys yet.
```

Gate A passes only if Kronos beats naive persistence (positive skill AND wins > 60% of origins) on at least one pair and timeframe. If it doesn't, stop the project there.
