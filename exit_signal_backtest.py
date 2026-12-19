"""Test Kronos as an exit/re-entry overlay on buy-and-hold.

The strategy starts fully in the asset. It only acts on Kronos signals:
  - in the asset and Kronos says SELL  -> go to cash
  - in cash and Kronos says BUY        -> buy back in
  - anything else                      -> keep the current position
It is compared with plain buy-and-hold over the same dates, with fees on every
trade, and with a random-timing control that is out of the market for the same
amount of time with the same number of trades. Beating buy-and-hold is not
enough: the overlay has to beat random exits too, or Kronos adds nothing.

Two phases, so the slow part runs once:
  1. predict: walk forward one bar at a time and save Kronos's forecast of the
     average close over the next --horizon bars, as a % change from today's close.
     Each forecast uses only the --lookback bars up to and including that day.
  2. simulate: turn the saved forecasts into trades for a grid of thresholds and
     fee levels, and print the comparison. Fast, rerun freely.

Trades fill at the NEXT bar's open (the signal is known only after the close).

Usage:
    python exit_signal_backtest.py fetch --symbol BTC-USD --out data/BTC_USD_1d_max.csv
    python exit_signal_backtest.py predict --csv data/BTC_USD_1d_max.csv --out preds.csv
    python exit_signal_backtest.py simulate --csv data/BTC_USD_1d_max.csv --preds preds.csv
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]


# ---------------------------------------------------------------- data

def fetch(symbol, out):
    import yfinance as yf
    df = yf.Ticker(symbol).history(period="max", interval="1d", auto_adjust=True)
    if df.empty:
        raise SystemExit(f"No data for {symbol}")
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
    df.insert(0, "timestamps", idx.normalize())
    df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
    df = df.reset_index(drop=True)
    # Drop today's still-forming candle.
    if df["timestamps"].iloc[-1] >= pd.Timestamp.now("UTC").tz_localize(None).normalize():
        df = df.iloc[:-1]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} bars {df.timestamps.iloc[0].date()} -> {df.timestamps.iloc[-1].date()} to {out}")


def load(path):
    df = pd.read_csv(path)
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    if "amount" not in df.columns:
        df["amount"] = df["volume"] * df["close"]
    return df.sort_values("timestamps").reset_index(drop=True)


# ---------------------------------------------------------------- phase 1

def predict(csv, out, model_name, lookback, horizon, samples, batch, seed, model_dir):
    import torch
    sys.path.insert(0, model_dir or HERE)
    from model import Kronos, KronosTokenizer, KronosPredictor

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(os.cpu_count())

    models = {
        "mini": ("NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-mini", 2048),
        "small": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-small", 512),
        "base": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-base", 512),
    }
    tok_name, mdl_name, ctx = models[model_name]
    if lookback > ctx:
        raise SystemExit(f"--lookback {lookback} exceeds {model_name} context {ctx}")
    model = Kronos.from_pretrained(mdl_name).eval()
    tokenizer = KronosTokenizer.from_pretrained(tok_name).eval()
    predictor = KronosPredictor(model, tokenizer,
                                device="cpu", max_context=ctx)

    df = load(csv)
    step = df["timestamps"].diff().mode().iloc[0]

    done = set()
    if os.path.exists(out):
        done = set(pd.read_csv(out, parse_dates=["timestamps"])["timestamps"])
        print(f"Resuming: {len(done)} forecasts already in {out}")
    else:
        pd.DataFrame(columns=["timestamps", "close", "pred_pct"]).to_csv(out, index=False)

    # Forecast at every bar from `lookback` onward (the last bar too: it has no
    # fill, but is harmless).
    todo = [i for i in range(lookback - 1, len(df)) if df["timestamps"].iloc[i] not in done]
    print(f"{len(todo)} forecasts to make ({model_name}, lookback {lookback}, horizon {horizon}, samples {samples})")
    t0 = time.time()
    for b in range(0, len(todo), batch):
        idxs = todo[b:b + batch]
        dfs, xts, yts = [], [], []
        for i in idxs:
            w = df.iloc[i - lookback + 1:i + 1]
            dfs.append(w[PRICE_COLS].reset_index(drop=True))
            xts.append(w["timestamps"].reset_index(drop=True))
            last = w["timestamps"].iloc[-1]
            yts.append(pd.Series(pd.date_range(last + step, periods=horizon, freq=step)))
        preds = predictor.predict_batch(dfs, xts, yts, pred_len=horizon, T=1.0, top_p=0.9,
                                        sample_count=samples, verbose=False)
        rows = []
        for i, p in zip(idxs, preds):
            c = df["close"].iloc[i]
            rows.append({"timestamps": df["timestamps"].iloc[i], "close": c,
                         "pred_pct": (p["close"].mean() - c) / c * 100})
        pd.DataFrame(rows).to_csv(out, mode="a", header=False, index=False)
        n = b + len(idxs)
        rate = n / (time.time() - t0)
        print(f"  {n}/{len(todo)}  {rate:.2f}/s  ETA {(len(todo) - n) / rate / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- phase 2

def stats(equity, dates, n_trades, in_mkt):
    r = equity.pct_change().dropna()
    years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    total = equity.iloc[-1] / equity.iloc[0] - 1
    dd = (equity / equity.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0.0
    return {"total_%": total * 100, "cagr_%": ((1 + total) ** (1 / years) - 1) * 100,
            "max_dd_%": dd * 100, "sharpe": sharpe, "trades": n_trades,
            "in_mkt_%": in_mkt * 100}


def run_positions(df, pos, cost):
    """pos[t] = 1 if holding during bar t (entered at bar t's open).
    Equity is marked at each close. cost = fraction lost per side."""
    o, c = df["open"].values, df["close"].values
    eq = np.empty(len(df))
    cash, units, prev = 1.0, 0.0, 0
    trades = 0
    for t in range(len(df)):
        if pos[t] != prev:
            if pos[t] == 1:
                units = cash * (1 - cost) / o[t]
                cash = 0.0
            else:
                cash = units * o[t] * (1 - cost)
                units = 0.0
            trades += 1
            prev = pos[t]
        eq[t] = cash + units * c[t]
    return pd.Series(eq), trades


def signal_positions(pred_pct, sell_th, buy_th):
    """Position for bar t+1 from the forecast made at bar t's close. Starts invested."""
    pos = np.empty(len(pred_pct) + 1, dtype=int)
    pos[0] = 1
    for t, p in enumerate(pred_pct):
        cur = pos[t]
        if cur == 1 and p < -sell_th:
            cur = 0
        elif cur == 0 and p > buy_th:
            cur = 1
        pos[t + 1] = cur
    return pos


def random_control(pos, n_sims, rng):
    """Same number of cash spells with the same lengths, placed at random."""
    n = len(pos)
    spells, t = [], 0
    while t < n:
        if pos[t] == 0:
            s = t
            while t < n and pos[t] == 0:
                t += 1
            spells.append(t - s)
        else:
            t += 1
    out = []
    for _ in range(n_sims):
        p = np.ones(n, dtype=int)
        cash_total = sum(spells)
        gaps = rng.multinomial(n - cash_total - 1, np.ones(len(spells) + 1) / (len(spells) + 1)) if spells else [n]
        t = 1 + gaps[0]  # stay invested on bar 0 like the strategy
        order = rng.permutation(spells)
        for k, ln in enumerate(order):
            p[t:t + ln] = 0
            t += ln + (gaps[k + 1] if k + 1 < len(gaps) else 0)
        out.append(p[:n])
    return out


def simulate(csv, preds_path, thresholds, fees, n_sims, seed, start, end):
    df = load(csv)
    pr = pd.read_csv(preds_path, parse_dates=["timestamps"]).drop_duplicates("timestamps")
    m = df.merge(pr[["timestamps", "pred_pct"]], on="timestamps", how="inner")
    if start:
        m = m[m.timestamps >= pd.Timestamp(start)]
    if end:
        m = m[m.timestamps <= pd.Timestamp(end)]
    m = m.reset_index(drop=True)
    # Trading window = bars 1..N-1 of m (bar 0's forecast sets bar 1's position).
    sim = m.iloc[1:].reset_index(drop=True)
    preds = m["pred_pct"].values[:-1]
    rng = np.random.default_rng(seed)

    print(f"\nWindow {sim.timestamps.iloc[0].date()} -> {sim.timestamps.iloc[-1].date()} "
          f"({len(sim)} bars). Fills at next open. Fee = cost per side incl. slippage.")
    print(f"Kronos forecast: mean {preds.mean():+.2f}%, sd {preds.std():.2f}%")

    rows = []
    for fee in fees:
        # Both start by buying at the first open, paying one entry fee.
        bh_eq, _ = run_positions(sim, np.ones(len(sim), dtype=int), fee)
        bh = stats(bh_eq, sim.timestamps, 1, 1.0)
        rows.append({"fee_%": fee * 100, "rule": "buy & hold", **bh, "beats_random_%": np.nan})
        for th in thresholds:
            pos = signal_positions(preds, th, th)[1:]  # pos[k] = holding during sim bar k
            eq, n = run_positions(sim, pos, fee)
            s = stats(eq, sim.timestamps, n, pos.mean())
            ctrl = [stats(run_positions(sim, p, fee)[0], sim.timestamps, 0, p.mean())["total_%"]
                    for p in random_control(pos, n_sims, rng)]
            beat = float(np.mean(np.array(ctrl) < s["total_%"]) * 100)
            rows.append({"fee_%": fee * 100, "rule": f"Kronos ±{th}%", **s,
                         "beats_random_%": beat, "random_median_total_%": float(np.median(ctrl))})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch")
    f.add_argument("--symbol", default="BTC-USD")
    f.add_argument("--out", default="data/BTC_USD_1d_max.csv")

    p = sub.add_parser("predict")
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="small", choices=["mini", "small", "base"])
    p.add_argument("--lookback", type=int, default=400)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-dir", default=None, help="Folder containing the model/ package")

    s = sub.add_parser("simulate")
    s.add_argument("--csv", required=True)
    s.add_argument("--preds", required=True)
    s.add_argument("--thresholds", default="0,0.5,1,2,3")
    s.add_argument("--fees", default="0.001,0.0026", help="Cost per side as a fraction")
    s.add_argument("--sims", type=int, default=500)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--start")
    s.add_argument("--end")
    s.add_argument("--save")

    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.symbol, a.out)
    elif a.cmd == "predict":
        predict(a.csv, a.out, a.model, a.lookback, a.horizon, a.samples, a.batch, a.seed, a.model_dir)
    else:
        res = simulate(a.csv, a.preds, [float(x) for x in a.thresholds.split(",")],
                       [float(x) for x in a.fees.split(",")], a.sims, a.seed, a.start, a.end)
        if a.save:
            res.to_csv(a.save, index=False)


if __name__ == "__main__":
    main()
