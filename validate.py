"""Out-of-sample validation of Kronos trading signals, net of fees and slippage.

Two phases:
  1. PREDICT: walk forward through the test period, one Kronos forecast per step,
     and save each forecast to a predictions CSV (resumable; re-runs skip done rows).
  2. EVALUATE: from the saved predictions alone (seconds, no model), measure
     directional accuracy, rank correlation, and trading returns net of costs vs
     buy-and-hold, a momentum baseline, and a shuffled-signal permutation test.

Steps are spaced exactly one forecast horizon apart, so every forecast is scored
on a separate, non-overlapping window and the trading periods tile the test span.

Usage:
    # Default: BTC 4h, test from 2025-09-01 (after Kronos was released) to now
    python validate.py

    # Another period / pair
    python validate.py --start 2024-01-01 --end 2025-08-31
    python validate.py --symbol ETH/USDT

    # Re-evaluate saved predictions with other costs or thresholds, no model needed
    python validate.py --evaluate-only --fee-bps 25 --sweep

    # Offline smoke test with synthetic data and a fake predictor
    python validate.py --demo
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import market_data as md

PRED_COLUMNS = ["time", "price", "pred_mean_pct", "pred_last_pct", "actual_pct", "past_pct"]


# ── Phase 1: predictions ──────────────────────────────────────────────────────

def load_predictor(model_name, seed):
    import torch
    from model import Kronos, KronosTokenizer, KronosPredictor
    torch.manual_seed(seed)
    np.random.seed(seed)
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained(model_name)
    return KronosPredictor(model, tokenizer, max_context=512)


class DemoPredictor:
    """Stand-in for KronosPredictor: noisy random-walk forecasts. For offline testing only."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def predict_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len, **_):
        out = []
        for df, y_ts in zip(df_list, y_timestamp_list):
            last = df["close"].iloc[-1]
            path = last * np.exp(np.cumsum(self.rng.normal(0, 0.01, pred_len)))
            out.append(pd.DataFrame({"open": path, "high": path, "low": path, "close": path,
                                     "volume": 0.0, "amount": 0.0}, index=y_ts))
        return out


def decision_indices(df, test_start, lookback, horizon, step):
    """Bar indices i where a forecast is made using bars [i-lookback, i) and scored at i-1+horizon."""
    first = int(df.index[df["timestamps"] >= pd.Timestamp(test_start)][0]) if test_start else lookback
    first = max(first, lookback, horizon + 1)
    # The decision is taken at the close of bar i-1; the realised outcome is close[i-1+horizon].
    return list(range(first, len(df) - horizon + 1, step))


def run_predictions(df, predictor, idxs, lookback, horizon, samples, batch, out_path, log=print):
    freq = md.infer_freq(df)
    done = set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path, parse_dates=["time"])
        done = set(prev["time"])
        log(f"Resuming: {len(done)} predictions already in {out_path}")
    todo = [i for i in idxs if df["timestamps"].iloc[i - 1] not in done]
    log(f"{len(todo)} forecasts to run ({len(idxs)} total), batch {batch}, samples {samples}")

    closes = df["close"].values
    for b in range(0, len(todo), batch):
        chunk = todo[b:b + batch]
        windows = [df.iloc[i - lookback:i].reset_index(drop=True) for i in chunk]
        x_list = [w[["open", "high", "low", "close", "volume", "amount"]] for w in windows]
        xt_list = [w["timestamps"] for w in windows]
        yt_list = [md.future_timestamps(w["timestamps"].iloc[-1], horizon, freq) for w in windows]
        preds = predictor.predict_batch(x_list, xt_list, yt_list, pred_len=horizon,
                                        T=1.0, top_p=0.9, sample_count=samples, verbose=False)
        rows = []
        for i, w, p in zip(chunk, windows, preds):
            price = closes[i - 1]
            rows.append({
                "time": w["timestamps"].iloc[-1],
                "price": price,
                "pred_mean_pct": (p["close"].mean() / price - 1) * 100,
                "pred_last_pct": (p["close"].iloc[-1] / price - 1) * 100,
                "actual_pct": (closes[i - 1 + horizon] / price - 1) * 100,
                "past_pct": (price / closes[i - 1 - horizon] - 1) * 100,
            })
        pd.DataFrame(rows, columns=PRED_COLUMNS).to_csv(
            out_path, mode="a", header=not os.path.exists(out_path), index=False)
        log(f"  {min(b + batch, len(todo))}/{len(todo)} done (last: {rows[-1]['time']})")


def load_predictions(path, start=None, end=None):
    p = pd.read_csv(path, parse_dates=["time"]).drop_duplicates("time").sort_values("time")
    if start:
        p = p[p["time"] >= pd.Timestamp(start)]
    if end:
        p = p[p["time"] <= pd.Timestamp(end)]
    return p.reset_index(drop=True)


# ── Phase 2: evaluation ───────────────────────────────────────────────────────

def positions_from_signal(pred_pct, threshold, mode):
    """BUY -> long, SELL -> flat (long_flat) or short (long_short), HOLD -> keep previous."""
    pos = np.zeros(len(pred_pct))
    cur = 0.0
    low = -1.0 if mode == "long_short" else 0.0
    for k, x in enumerate(pred_pct):
        if x > threshold:
            cur = 1.0
        elif x < -threshold:
            cur = low
        pos[k] = cur
    return pos


def simulate(pos, actual_pct, cost):
    """Per-period net returns. cost = fee + slippage per side, as a fraction.
    A position change of size d costs d * cost; the final position is closed at the end."""
    r = actual_pct / 100.0
    prev = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev)
    net = pos * r - turnover * cost
    net[-1] -= abs(pos[-1]) * cost
    return net, int((turnover > 0).sum())


def perf(net, periods_per_year):
    equity = np.cumprod(1 + net)
    total = equity[-1] - 1
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))
    dd = (1 - np.concatenate([[1.0], equity]) / peak).max()
    sd = net.std(ddof=1) if len(net) > 1 else 0.0
    sharpe = net.mean() / sd * math.sqrt(periods_per_year) if sd > 0 else 0.0
    years = len(net) / periods_per_year
    cagr = (equity[-1]) ** (1 / years) - 1 if years > 0 and equity[-1] > 0 else -1.0
    return {"total": total * 100, "cagr": cagr * 100, "sharpe": sharpe, "max_dd": dd * 100}


def binom_sf(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p), exact."""
    if n == 0:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
            + j * math.log(p) + (n - j) * math.log(1 - p) for j in range(k, n + 1)]
    m = max(logs)
    return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))


def spearman(a, b):
    ra = pd.Series(a).rank().values
    rb = pd.Series(b).rank().values
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate(p, threshold, fee_bps, slippage_bps, horizon_hours, permutations, seed=0, signal_col="pred_mean_pct"):
    cost = (fee_bps + slippage_bps) / 1e4
    ppy = 365 * 24 / horizon_hours
    pred = p[signal_col].values
    act = p["actual_pct"].values
    n = len(p)

    # Directional accuracy on BUY/SELL calls, against a random caller with the same call mix
    mask = np.abs(pred) > threshold
    calls = int(mask.sum())
    hits = int((np.sign(pred[mask]) == np.sign(act[mask])).sum())
    up_rate = float((act > 0).mean())
    buy_share = float((pred[mask] > 0).mean()) if calls else 0.0
    chance = buy_share * up_rate + (1 - buy_share) * (1 - up_rate)
    acc = {
        "calls": calls, "buys": int((pred[mask] > 0).sum()), "sells": int((pred[mask] < 0).sum()),
        "hits": hits, "accuracy": hits / calls * 100 if calls else 0.0,
        "chance": chance * 100, "p_vs_chance": binom_sf(hits, calls, chance) if calls else 1.0,
        "p_vs_50": binom_sf(hits, calls, 0.5) if calls else 1.0, "up_rate": up_rate * 100,
    }
    ic = spearman(pred, act) if n > 2 else 0.0
    ic_t = ic * math.sqrt((n - 2) / max(1e-12, 1 - ic ** 2)) if n > 2 else 0.0

    # Buy and hold over the same span, one round trip of costs
    bh = np.ones(n)
    bh_net, _ = simulate(bh, act, cost)
    out = {"n": n, "acc": acc, "ic": ic, "ic_t": ic_t, "bh": perf(bh_net, ppy), "strategies": {}}

    for mode in ["long_flat", "long_short"]:
        pos = positions_from_signal(pred, threshold, mode)
        net, changes = simulate(pos, act, cost)
        gross, _ = simulate(pos, act, 0.0)
        res = perf(net, ppy)
        res.update({"gross_total": perf(gross, ppy)["total"], "changes": changes,
                    "exposure": float(np.abs(pos).mean() * 100)})

        # Permutation test: shuffle which period got which forecast; same call mix, no timing
        rng = np.random.default_rng(seed)
        beats = 0
        for _ in range(permutations):
            sp = positions_from_signal(rng.permutation(pred), threshold, mode)
            if np.prod(1 + simulate(sp, act, cost)[0]) - 1 >= res["total"] / 100:
                beats += 1
        res["perm_p"] = (beats + 1) / (permutations + 1)

        mom = positions_from_signal(p["past_pct"].values, threshold, mode)
        mres = perf(simulate(mom, act, cost)[0], ppy)
        res["momentum_total"] = mres["total"]
        res["momentum_sharpe"] = mres["sharpe"]
        out["strategies"][mode] = res
    return out


def verdict(ev, min_calls=100):
    lf = ev["strategies"]["long_flat"]
    acc = ev["acc"]
    checks = [
        (f"At least {min_calls} BUY/SELL calls", acc["calls"] >= min_calls, f"{acc['calls']}"),
        ("Direction beats chance (p < 0.05)", acc["p_vs_chance"] < 0.05,
         f"{acc['accuracy']:.1f}% vs {acc['chance']:.1f}% chance, p={acc['p_vs_chance']:.3f}"),
        ("Timing beats shuffled signals (p < 0.05)", lf["perm_p"] < 0.05, f"p={lf['perm_p']:.3f}"),
        ("Beats buy-and-hold net of costs (return or Sharpe)",
         lf["total"] > ev["bh"]["total"] or lf["sharpe"] > ev["bh"]["sharpe"],
         f"{lf['total']:+.1f}% / Sharpe {lf['sharpe']:.2f} vs {ev['bh']['total']:+.1f}% / {ev['bh']['sharpe']:.2f}"),
        ("Beats a simple momentum rule", lf["total"] > lf["momentum_total"],
         f"{lf['total']:+.1f}% vs {lf['momentum_total']:+.1f}%"),
    ]
    if acc["calls"] < min_calls:
        label = "INCONCLUSIVE (too few signals)"
    elif all(ok for _, ok, _ in checks):
        label = "VIABLE"
    else:
        label = "NOT VIABLE"
    return label, checks


def print_report(ev, args, p, label, checks):
    a = ev["acc"]
    print("\n" + "=" * 74)
    print("  KRONOS OUT-OF-SAMPLE VALIDATION (net of costs)")
    print("=" * 74)
    print(f"  Test span:          {p['time'].iloc[0]} to {p['time'].iloc[-1]}  ({ev['n']} forecasts)")
    print(f"  Horizon / step:     {args.horizon} bars   Threshold: {args.threshold}%   Signal: {args.signal}")
    print(f"  Costs per side:     fee {args.fee_bps} bps + slippage {args.slippage_bps} bps")
    print(f"\n  SIGNAL QUALITY")
    print(f"  BUY/SELL calls:     {a['calls']}  ({a['buys']} buy / {a['sells']} sell), up-window rate {a['up_rate']:.1f}%")
    print(f"  Direction hit rate: {a['accuracy']:.1f}%  (chance for this call mix {a['chance']:.1f}%, p={a['p_vs_chance']:.3f}; vs 50% p={a['p_vs_50']:.3f})")
    print(f"  Rank corr (IC):     {ev['ic']:+.3f}  (t={ev['ic_t']:+.2f}; |t|>2 is roughly significant)")
    print(f"\n  RETURNS              {'Total':>9} {'CAGR':>8} {'Sharpe':>7} {'MaxDD':>7} {'Trades':>7} {'Expo':>6} {'Perm p':>7}")
    b = ev["bh"]
    print(f"  Buy & hold           {b['total']:>+8.1f}% {b['cagr']:>+7.1f}% {b['sharpe']:>7.2f} {b['max_dd']:>6.1f}% {1:>7} {100:>5.0f}%")
    for mode, s in ev["strategies"].items():
        name = "Kronos long/flat" if mode == "long_flat" else "Kronos long/short"
        print(f"  {name:<20} {s['total']:>+8.1f}% {s['cagr']:>+7.1f}% {s['sharpe']:>7.2f} {s['max_dd']:>6.1f}% {s['changes']:>7} {s['exposure']:>5.0f}% {s['perm_p']:>7.3f}")
        print(f"    {'(before costs)':<18} {s['gross_total']:>+8.1f}%   momentum rule: {s['momentum_total']:+.1f}% (Sharpe {s['momentum_sharpe']:.2f})")
    print("\n" + "-" * 74)
    print(f"  VERDICT: {label}   (long/flat, threshold {args.threshold}%, fixed before testing)")
    for name, ok, detail in checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print("  Caveats: shorts ignore funding/borrow; fills at bar close; one asset, one period.")
    print("=" * 74 + "\n")


def print_sweep(p, args):
    print("  THRESHOLD SWEEP (from saved predictions; do not pick the best one after the fact)")
    print(f"  {'Thresh':>7} {'Calls':>6} {'Hit%':>6} {'Chance':>7} {'LF ret':>8} {'LF Shp':>7} {'B&H':>8} {'Perm p':>7}")
    for t in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        ev = evaluate(p, t, args.fee_bps, args.slippage_bps, args.horizon_hours, min(args.permutations, 500),
                      signal_col=args.signal)
        s = ev["strategies"]["long_flat"]
        print(f"  {t:>6.2f}% {ev['acc']['calls']:>6} {ev['acc']['accuracy']:>5.1f}% {ev['acc']['chance']:>6.1f}% "
              f"{s['total']:>+7.1f}% {s['sharpe']:>7.2f} {ev['bh']['total']:>+7.1f}% {s['perm_p']:>7.3f}")
    print()


def main():
    ap = argparse.ArgumentParser(description="Kronos out-of-sample validator")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--timeframe", default="4h")
    ap.add_argument("--exchange", default=None, help="Force an exchange (binance, bitstamp, bitfinex, kraken)")
    ap.add_argument("--csv", help="Use an OHLCV CSV instead of fetching")
    ap.add_argument("--start", default="2025-09-01", help="Test period start (UTC). Default is after Kronos's release")
    ap.add_argument("--end", default=None, help="Test period end (UTC), default now")
    ap.add_argument("--lookback", type=int, default=400, help="Context bars per forecast (max 512)")
    ap.add_argument("--horizon", type=int, default=6, help="Bars forecast ahead; also the step between forecasts")
    ap.add_argument("--samples", type=int, default=5, help="Forecast paths averaged per step")
    ap.add_argument("--batch", type=int, default=8, help="Forecasts per model call")
    ap.add_argument("--model", default="NeoQuasar/Kronos-small")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.5, help="Signal threshold in %% (fixed before testing)")
    ap.add_argument("--signal", default="pred_mean_pct", choices=["pred_mean_pct", "pred_last_pct"])
    ap.add_argument("--fee-bps", type=float, default=10, help="Fee per side in bps (Binance spot taker is 10)")
    ap.add_argument("--slippage-bps", type=float, default=5, help="Slippage per side in bps")
    ap.add_argument("--permutations", type=int, default=2000)
    ap.add_argument("--predictions", default=None, help="Predictions CSV path (default under results/)")
    ap.add_argument("--evaluate-only", action="store_true", help="Skip the model; evaluate saved predictions")
    ap.add_argument("--sweep", action="store_true", help="Also print a threshold sweep")
    ap.add_argument("--demo", action="store_true", help="Synthetic data + fake predictor (offline smoke test)")
    args = ap.parse_args()

    if args.lookback > 512:
        ap.error("--lookback must be <= 512 (Kronos context limit)")
    tf_ms = md.TIMEFRAME_MS.get(args.timeframe)
    if tf_ms is None:
        ap.error(f"--timeframe must be one of {list(md.TIMEFRAME_MS)}")
    args.horizon_hours = args.horizon * tf_ms / 3_600_000

    tag = "demo" if args.demo else f"{args.symbol.replace('/', '-')}_{args.timeframe}"
    model_tag = "fake" if args.demo else args.model.split("/")[-1]
    args.predictions = args.predictions or os.path.join(
        "results", f"predictions_{tag}_{model_tag}_L{args.lookback}_H{args.horizon}_S{args.samples}.csv")
    os.makedirs(os.path.dirname(args.predictions) or ".", exist_ok=True)

    if not args.evaluate_only:
        if args.demo:
            df = md.generate_demo_data(3000, freq="4h", seed=args.seed)
            test_start = df["timestamps"].iloc[1000]
            predictor = DemoPredictor(args.seed)
        else:
            if args.csv:
                df = md.load_csv(args.csv)
            else:
                # Fetch lookback + horizon bars of warm-up before the test start
                warm = pd.Timestamp(args.start) - pd.Timedelta(milliseconds=tf_ms * (args.lookback + args.horizon + 10))
                df = md.fetch_ohlcv(args.symbol, args.timeframe, start=warm, end=args.end, exchange_id=args.exchange)
            test_start = args.start
            print("Loading Kronos model...")
            predictor = load_predictor(args.model, args.seed)
        idxs = decision_indices(df, test_start, args.lookback, args.horizon, args.horizon)
        if not idxs:
            sys.exit("No forecast points in the test period; check --start/--end and data coverage.")
        run_predictions(df, predictor, idxs, args.lookback, args.horizon, args.samples, args.batch, args.predictions)

    if not os.path.exists(args.predictions):
        sys.exit(f"No predictions file at {args.predictions}; run without --evaluate-only first.")
    p = load_predictions(args.predictions, None if args.demo else args.start, args.end)
    if len(p) < 10:
        sys.exit(f"Only {len(p)} predictions in range; need more data.")

    ev = evaluate(p, args.threshold, args.fee_bps, args.slippage_bps, args.horizon_hours, args.permutations,
                  seed=args.seed, signal_col=args.signal)
    label, checks = verdict(ev)
    print_report(ev, args, p, label, checks)
    if args.sweep:
        print_sweep(p, args)


if __name__ == "__main__":
    main()
