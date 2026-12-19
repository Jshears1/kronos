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

## Dashboard

```bash
./run_dashboard.sh   # Streamlit at http://localhost:8501
```

## Long history for validation

Kraken only serves the latest 720 candles. Download a longer history from Coinbase,
optionally resampled to 4h, then validate on that file:

```bash
python data.py --exchange coinbase --symbol BTC/USD --timeframe 1h --since 2023-01-01 --resample 4h -o btc_4h.csv
python validate.py --csv btc_4h.csv --seed 0
```

The validation report compares forecast error against naive persistence ("price stays
flat"). If skill vs naive is not positive, the forecasts carry no edge over doing nothing.

## Tests

```bash
pip install pytest
python -m pytest tests/
```

`tests/test_no_lookahead.py` checks that a forecast at bar t uses only bars before t,
using a tiny offline model, so it runs in seconds with no download.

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
