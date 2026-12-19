"""Point-in-time Kronos forecast: uses only the bars before t, never anything after.

Ported from the earlier local Kronos experiment (Sep 25 2026).
"""
import random

import numpy as np
import pandas as pd
import torch

BASE_COLS = ["open", "high", "low", "close", "volume"]


def future_timestamps(ts, pred_len):
    """Next pred_len bar times, extrapolated from the history's typical bar spacing.

    Taken from the calendar rather than from later rows, so a forecast never depends on
    which bars came next (or whether any exist yet). The mode spacing ignores isolated gaps.
    """
    ts = pd.Series(ts).reset_index(drop=True)
    step = ts.diff().dropna().mode().iloc[0]
    return pd.Series([ts.iloc[-1] + step * (i + 1) for i in range(pred_len)])


def forecast_at(predictor, df, t, lookback, pred_len, samples=1, T=1.0, top_p=0.9, seed=0):
    """Forecast pred_len bars following row t, from rows [t - lookback, t) only.

    Sampling is stochastic, so the RNGs are reseeded on every call: the same inputs
    always give the same forecast, which makes backtests reproducible.
    """
    if t < lookback:
        raise ValueError(f"t={t} leaves fewer than lookback={lookback} rows of history.")
    ctx = df.iloc[t - lookback : t].reset_index(drop=True)
    cols = BASE_COLS + (["amount"] if "amount" in ctx.columns else [])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    return predictor.predict(
        df=ctx[cols],
        x_timestamp=ctx["timestamps"],
        y_timestamp=future_timestamps(ctx["timestamps"], pred_len),
        pred_len=pred_len,
        T=T,
        top_p=top_p,
        sample_count=samples,
        verbose=False,
    )
