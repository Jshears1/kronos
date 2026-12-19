"""Shared market-data helpers: exchange fetch with CSV cache, CSV loading, demo data.

Every script (signals.py, backtest.py, validate.py, app.py) gets its candles from here.

Fetching walks forward from a start date in pages, so it can pull years of history
from exchanges that allow it (Binance, Bitstamp, Bitfinex). Results are cached to
data/<exchange>_<BASE>-<QUOTE>_<timeframe>.csv and only the missing tail is
re-downloaded on later runs.
"""
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

COLUMNS = ["timestamps", "open", "high", "low", "close", "volume", "amount"]

TIMEFRAME_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "12h": 43_200_000, "1d": 86_400_000,
}

# Exchanges with deep public OHLCV history, in order of preference.
# Binance first (deepest, most liquid BTC/USDT book; blocked from US IPs).
# Bitstamp and Bitfinex have BTC/USD 4h history back to the mid 2010s and work from the US.
# Kraken last: its public OHLC endpoint only returns the latest 720 candles.
DEFAULT_EXCHANGES = ["binance", "bitstamp", "bitfinex", "kraken"]

# Exchanges that quote BTC against USD, not USDT.
USD_QUOTED = {"bitstamp", "bitfinex", "kraken", "coinbase"}

DEFAULT_CACHE_DIR = "data"


def _symbol_for(exchange_id, symbol):
    base, quote = symbol.split("/")
    if exchange_id in USD_QUOTED and quote == "USDT":
        quote = "USD"
    return f"{base}/{quote}"


def _cache_path(cache_dir, exchange_id, symbol, timeframe):
    return os.path.join(cache_dir, f"{exchange_id}_{symbol.replace('/', '-')}_{timeframe}.csv")


def _to_ms(when):
    if when is None:
        return None
    ts = pd.Timestamp(when)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp() * 1000)


def _bars_to_df(bars):
    df = pd.DataFrame(bars, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamps"] = pd.to_datetime(df["timestamp"], unit="ms")
    df["amount"] = df["volume"] * df["close"]
    return df[COLUMNS]


def _clean(df):
    df = df.drop_duplicates(subset="timestamps", keep="last")
    return df.sort_values("timestamps").reset_index(drop=True)


def _paginate(exchange, symbol, timeframe, since_ms, until_ms, batch, log):
    """Walk forward from since_ms until until_ms or the exchange runs out of data."""
    candle_ms = TIMEFRAME_MS[timeframe]
    out = []
    cursor = since_ms
    retries = 0
    while cursor < until_ms:
        try:
            bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=batch)
        except Exception as e:  # network hiccup or rate limit: back off, then give up
            retries += 1
            if retries > 4:
                log(f"  giving up after repeated errors: {type(e).__name__}: {str(e)[:120]}")
                break
            time.sleep(2 ** retries)
            continue
        retries = 0
        bars = [b for b in bars if b[0] >= cursor]
        if not bars:
            break
        out.extend(bars)
        last = bars[-1][0]
        if last + candle_ms <= cursor:
            break  # no forward progress
        cursor = last + candle_ms
        if len(out) % (batch * 5) < len(bars):
            log(f"  ...{len(out)} bars, up to {pd.to_datetime(last, unit='ms')}")
    return out


def fetch_ohlcv(symbol="BTC/USDT", timeframe="4h", start=None, end=None, limit=None,
                exchange_id=None, cache_dir=DEFAULT_CACHE_DIR, use_cache=True, verbose=True):
    """Return an OHLCV DataFrame with columns COLUMNS.

    symbol:      ccxt symbol; USDT is mapped to USD on USD-quoted exchanges.
    start/end:   anything pd.Timestamp accepts (UTC). If start is None, `limit`
                 bars back from end are fetched (default 500).
    exchange_id: force one exchange; otherwise DEFAULT_EXCHANGES are tried in order.
    cache_dir:   bars are cached here and only missing bars are downloaded.

    The chosen exchange is stored in df.attrs["exchange"] and df.attrs["symbol"].
    """
    try:
        import ccxt
    except ImportError as e:
        raise RuntimeError("ccxt is required for live data: pip install ccxt") from e

    log = print if verbose else (lambda *a, **k: None)
    if timeframe not in TIMEFRAME_MS:
        raise ValueError(f"Unsupported timeframe {timeframe}; use one of {list(TIMEFRAME_MS)}")
    candle_ms = TIMEFRAME_MS[timeframe]

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    end_ms = min(_to_ms(end) if end is not None else now_ms, now_ms)
    if start is not None:
        start_ms = _to_ms(start)
    else:
        start_ms = end_ms - ((limit or 500) + 2) * candle_ms

    exchanges = [exchange_id] if exchange_id else DEFAULT_EXCHANGES
    errors = []
    for eid in exchanges:
        ex_class = getattr(ccxt, eid, None)
        if ex_class is None:
            errors.append(f"{eid}: not in this ccxt version")
            continue
        ex_symbol = _symbol_for(eid, symbol)
        try:
            exchange = ex_class({"enableRateLimit": True})
            probe = exchange.fetch_ohlcv(ex_symbol, timeframe=timeframe, limit=5)
            if not probe:
                raise RuntimeError("empty response")
        except Exception as e:
            errors.append(f"{eid}: {type(e).__name__}: {str(e)[:100]}")
            log(f"  {eid}: unavailable ({type(e).__name__})")
            continue

        path = _cache_path(cache_dir, eid, ex_symbol, timeframe)
        cached = None
        if use_cache and os.path.exists(path):
            cached = pd.read_csv(path, parse_dates=["timestamps"])
            log(f"Cache: {path} ({len(cached)} bars, {cached['timestamps'].iloc[0]} to {cached['timestamps'].iloc[-1]})")

        batch = 1000
        pieces = [] if cached is None else [cached]
        if cached is None or cached.empty:
            log(f"Fetching {ex_symbol} {timeframe} from {eid} since {pd.to_datetime(start_ms, unit='ms')}...")
            pieces.append(_bars_to_df(_paginate(exchange, ex_symbol, timeframe, start_ms, end_ms, batch, log)))
        else:
            c_first = _to_ms(cached["timestamps"].iloc[0])
            c_last = _to_ms(cached["timestamps"].iloc[-1])
            if start_ms < c_first - candle_ms:
                log(f"Fetching older bars from {eid}...")
                pieces.append(_bars_to_df(_paginate(exchange, ex_symbol, timeframe, start_ms, c_first, batch, log)))
            if end_ms > c_last + candle_ms:
                log(f"Fetching newer bars from {eid}...")
                pieces.append(_bars_to_df(_paginate(exchange, ex_symbol, timeframe, c_last + candle_ms, end_ms, batch, log)))

        df = _clean(pd.concat([p for p in pieces if p is not None and len(p)], ignore_index=True))
        if df.empty:
            errors.append(f"{eid}: no bars returned")
            continue

        # Drop the still-forming candle so cached data never holds a partial bar.
        df = df[_ts_ms(df["timestamps"]) + candle_ms <= now_ms].reset_index(drop=True)

        if use_cache:
            os.makedirs(cache_dir, exist_ok=True)
            df.to_csv(path, index=False)

        out = df[(_ts_ms(df["timestamps"]) >= start_ms) & (_ts_ms(df["timestamps"]) <= end_ms)].reset_index(drop=True)
        if start is None and limit:
            out = out.iloc[-limit:].reset_index(drop=True)
        if out.empty:
            errors.append(f"{eid}: no bars in requested range")
            continue

        first_ms = _to_ms(out["timestamps"].iloc[0])
        if start is not None and first_ms > start_ms + 30 * candle_ms:
            log(f"  note: {eid} history only starts at {out['timestamps'].iloc[0]} (asked for {pd.to_datetime(start_ms, unit='ms')})")

        gaps = count_gaps(out, timeframe)
        log(f"Using {eid} {ex_symbol}: {len(out)} bars, {out['timestamps'].iloc[0]} to {out['timestamps'].iloc[-1]}"
            + (f", {gaps} missing candles" if gaps else ""))
        out.attrs["exchange"] = eid
        out.attrs["symbol"] = ex_symbol
        return out

    raise RuntimeError("All exchanges failed:\n  " + "\n  ".join(errors)
                       + "\nOptions: pick one with --exchange, or load a CSV with --csv.")


def _ts_ms(series):
    """Epoch milliseconds of a timestamp column, whatever its datetime unit."""
    return pd.to_datetime(series).astype("datetime64[ms]").astype("int64")


def count_gaps(df, timeframe):
    """Number of candles missing between the first and last timestamp."""
    if len(df) < 2:
        return 0
    expected = int((df["timestamps"].iloc[-1] - df["timestamps"].iloc[0]) / pd.Timedelta(milliseconds=TIMEFRAME_MS[timeframe])) + 1
    return max(0, expected - len(df))


def load_csv(path):
    """Load OHLCV from a CSV with a timestamps/timestamp/date/datetime/time column."""
    df = pd.read_csv(path)
    for col in ["timestamps", "timestamp", "date", "datetime", "time"]:
        if col in df.columns:
            df["timestamps"] = pd.to_datetime(df[col])
            break
    else:
        raise ValueError("CSV must have a timestamps/timestamp/date/datetime/time column.")
    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            raise ValueError(f"CSV missing required column: {col}")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    if "amount" not in df.columns:
        df["amount"] = df["volume"] * df["close"]
    return _clean(df[COLUMNS])


def generate_demo_data(n_bars=800, freq="1h", seed=42):
    """Synthetic BTC-like OHLCV data for offline testing."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(end=datetime.now().replace(minute=0, second=0, microsecond=0), periods=n_bars, freq=freq)
    close = 60000 + np.cumsum(rng.standard_normal(n_bars) * 100)
    high = close + np.abs(rng.standard_normal(n_bars) * 200)
    low = close - np.abs(rng.standard_normal(n_bars) * 200)
    open_ = close + rng.standard_normal(n_bars) * 50
    volume = np.abs(rng.standard_normal(n_bars) * 1000 + 5000)
    return pd.DataFrame({
        "timestamps": timestamps, "open": open_, "high": high, "low": low,
        "close": close, "volume": volume, "amount": volume * close,
    })


def infer_freq(df):
    """Pandas frequency string of the candles, from the most common spacing."""
    if len(df) < 2:
        return "1h"
    seconds = int(df["timestamps"].diff().dropna().mode().iloc[0].total_seconds())
    return {60: "1min", 300: "5min", 900: "15min", 1800: "30min", 3600: "1h", 7200: "2h",
            14400: "4h", 21600: "6h", 43200: "12h", 86400: "1D"}.get(seconds, f"{seconds}s")


def get_signal(current_price, pred_df, threshold=0.5):
    """BUY/SELL/HOLD from the mean forecast close vs the current price (threshold in %)."""
    pct = (pred_df["close"].mean() - current_price) / current_price * 100
    if pct > threshold:
        return "BUY", pct
    if pct < -threshold:
        return "SELL", pct
    return "HOLD", pct


def future_timestamps(last_ts, periods, freq):
    return pd.Series(pd.date_range(start=last_ts + pd.Timedelta(freq), periods=periods, freq=freq))
