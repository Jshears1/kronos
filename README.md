# Kronos Trading

Automated trading system using [Kronos](https://github.com/shiyu-coder/Kronos) -- a foundation model for financial candlestick (K-line) forecasting.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Quick Test

```bash
python test_kronos.py
```

## Models

Models are downloaded automatically from HuggingFace on first run:

| Model | Params | Context |
|---|---|---|
| Kronos-mini | 4.1M | 2048 |
| Kronos-small | 24.7M | 512 |
| Kronos-base | 102.3M | 512 |

## Credits

- Kronos model: [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) (MIT License)
- Paper: [arXiv:2508.02739](https://arxiv.org/abs/2508.02739) (AAAI 2026)

## Data

All scripts get candles from `market_data.py`. It tries Binance, then Bitstamp, Bitfinex and Kraken
(USDT pairs map to USD on USD-quoted exchanges), walks forward from a start date to pull years of
history, and caches bars to `data/<exchange>_<pair>_<timeframe>.csv`. Later runs only download new bars.
Binance blocks US IPs; from the US the fetch falls through to Bitstamp. Force one with `--exchange`.

## Validating the signal

```bash
# BTC 4h, forecast 6 bars (24h) ahead, one forecast every 6 bars, from 2025-09-01
# (after Kronos was released, so the model cannot have seen it) to now
python validate.py

# Re-score saved forecasts with other costs or thresholds in seconds, no model needed
python validate.py --evaluate-only --fee-bps 25 --sweep
```

Forecasts are saved to `results/` and the run resumes where it stopped. The report scores
direction against chance, rank correlation, and long/flat and long/short returns net of fees and
slippage (default 10 + 5 bps per side) against buy-and-hold, a momentum rule, and shuffled signals,
then prints a VIABLE / NOT VIABLE verdict. `backtest.py` and the Streamlit app also take fee and
slippage settings.
