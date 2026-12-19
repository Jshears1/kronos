"""Shared OHLCV data sources: ccxt exchanges (Kraken, Coinbase) and CSV files.

Kraken's public OHLC endpoint only returns the most recent 720 candles, so it
suits live signals. For long-history backtests use Coinbase (paginated) or a CSV.
"""
import sys
import time
import pandas as pd

OHLCV_COLS = ["timestamps", "open", "high", "low", "close", "volume", "amount"]

# Max candles each exchange returns per request.
PAGE_LIMITS = {"kraken": 720, "coinbase": 300}


def _to_frame(bars):
    df = pd.DataFrame(bars, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    df["timestamps"] = pd.to_datetime(df["timestamp"], unit="ms")
    df["amount"] = df["volume"] * df["close"]
    return df[OHLCV_COLS].reset_index(drop=True)


def _make_exchange(exchange_id):
    try:
        import ccxt
    except ImportError:
        print("ccxt not installed. Run: pip install ccxt")
        sys.exit(1)
    return getattr(ccxt, exchange_id)({"enableRateLimit": True})


def fetch_ohlcv(symbol="BTC/USD", timeframe="1h", limit=500, exchange_id="kraken"):
    """Fetch the most recent `limit` candles, paginating backwards from now if needed."""
    exchange = _make_exchange(exchange_id)
    page = PAGE_LIMITS.get(exchange_id, 500)

    if limit <= page:
        return _to_frame(exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)).tail(limit).reset_index(drop=True)

    if exchange_id == "kraken":
        print(f"Warning: Kraken only serves the latest {page} candles; use --exchange coinbase or --csv for more.")
        return _to_frame(exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=page))

    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    since = exchange.milliseconds() - limit * tf_ms
    return fetch_ohlcv_range(symbol, timeframe, since, exchange_id=exchange_id, exchange=exchange).tail(limit).reset_index(drop=True)


def fetch_ohlcv_range(symbol, timeframe, since_ms, until_ms=None, exchange_id="coinbase", exchange=None):
    """Page forward from `since_ms` until `until_ms` (default: now)."""
    exchange = exchange or _make_exchange(exchange_id)
    page = PAGE_LIMITS.get(exchange_id, 500)
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    until_ms = until_ms or exchange.milliseconds()

    bars = []
    cursor = since_ms
    while cursor < until_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=page)
        if not batch:
            # Gap in exchange data (e.g. pair not listed yet): skip ahead one page.
            cursor += page * tf_ms
            continue
        bars.extend(b for b in batch if b[0] < until_ms)
        next_cursor = batch[-1][0] + tf_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        print(f"  fetched {len(bars)} candles (up to {pd.to_datetime(batch[-1][0], unit='ms')})", end="\r")
        time.sleep(exchange.rateLimit / 1000)
    print()
    return _to_frame(bars)


def resample(df, rule):
    """Aggregate bars to a coarser timeframe (e.g. 1h -> 4h).

    Bins that are missing source bars (a gap in the data, or the still-forming last
    candle) would be fake candles, so only bins holding the full count are kept.
    """
    from pandas.tseries.frequencies import to_offset

    step_s = df["timestamps"].diff().dropna().dt.total_seconds().mode().iloc[0]
    full = int(to_offset(rule).nanos / 1e9 // step_s)
    g = df.set_index("timestamps").resample(rule, label="left", closed="left")
    out = g.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "amount": "sum"})
    out = out[g["close"].count() == full].dropna()
    return out.reset_index()[OHLCV_COLS]


def load_csv(path):
    """Load OHLCV data from a CSV file.

    Expected columns: timestamps (or timestamp/date/datetime/time), open, high, low, close, volume.
    'amount' is computed as volume * close if missing.
    """
    df = pd.read_csv(path)

    ts_col = None
    for col in ["timestamps", "timestamp", "date", "datetime", "time"]:
        if col in df.columns:
            ts_col = col
            break
    if ts_col is None:
        print("CSV must have a timestamps/date/datetime column.")
        sys.exit(1)

    ts = df[ts_col]
    # Epoch milliseconds (e.g. a ccxt dump) vs. date strings.
    df["timestamps"] = pd.to_datetime(ts, unit="ms") if pd.api.types.is_numeric_dtype(ts) else pd.to_datetime(ts)
    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            print(f"CSV missing required column: {col}")
            sys.exit(1)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    if "amount" not in df.columns:
        df["amount"] = df["volume"] * df["close"]
    return df[OHLCV_COLS].sort_values("timestamps").reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download OHLCV history to CSV")
    parser.add_argument("--exchange", default="coinbase", choices=["coinbase", "kraken"])
    parser.add_argument("--symbol", default="BTC/USD")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--since", default="2023-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--until", default=None, help="End date (YYYY-MM-DD, default: now)")
    parser.add_argument("--resample", default=None, help="Aggregate to a coarser bar after download, e.g. 4h")
    parser.add_argument("-o", "--out", default="btc_usd_1h.csv")
    args = parser.parse_args()

    since = int(pd.Timestamp(args.since, tz="UTC").timestamp() * 1000)
    until = int(pd.Timestamp(args.until, tz="UTC").timestamp() * 1000) if args.until else None
    df = fetch_ohlcv_range(args.symbol, args.timeframe, since, until, exchange_id=args.exchange)
    if args.resample:
        df = resample(df, args.resample)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} candles ({df['timestamps'].iloc[0]} -> {df['timestamps'].iloc[-1]}) to {args.out}")
