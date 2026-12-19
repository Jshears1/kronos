"""A forecast at bar t must depend only on bars before t.

Uses a tiny randomly initialised Kronos so it runs offline in seconds. The property
under test is about which rows reach the model, so the weights don't matter.

Run: python -m pytest tests/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from forecast import forecast_at, future_timestamps  # noqa: E402
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

LOOKBACK = 64
PRED_LEN = 6
T_ORIGIN = 300


@pytest.fixture(scope="module")
def predictor():
    torch.manual_seed(0)
    tokenizer = KronosTokenizer(
        d_in=6, d_model=32, n_heads=2, ff_dim=64, n_enc_layers=1, n_dec_layers=1,
        ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0,
        s1_bits=4, s2_bits=4, beta=0.05, gamma0=1.0, gamma=1.1, zeta=0.05, group_size=4,
    )
    model = Kronos(
        s1_bits=4, s2_bits=4, n_layers=1, d_model=32, n_heads=2, ff_dim=64,
        ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0, token_dropout_p=0.0, learn_te=True,
    )
    tokenizer.eval()
    model.eval()
    return KronosPredictor(model, tokenizer, device="cpu", max_context=512)


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(42)
    n = 400
    close = 60000 + np.cumsum(rng.normal(0, 100, n))
    return pd.DataFrame({
        "timestamps": pd.date_range("2026-01-01", periods=n, freq="4h"),
        "open": close + rng.normal(0, 50, n),
        "high": close + np.abs(rng.normal(0, 200, n)),
        "low": close - np.abs(rng.normal(0, 200, n)),
        "close": close,
        "volume": np.abs(rng.normal(5000, 1000, n)),
        "amount": np.abs(rng.normal(5000, 1000, n)) * close,
    })


def run(predictor, data):
    return forecast_at(predictor, data, T_ORIGIN, LOOKBACK, PRED_LEN, samples=2, seed=7)


def test_same_inputs_give_same_forecast(predictor, df):
    np.testing.assert_array_equal(run(predictor, df).to_numpy(), run(predictor, df).to_numpy())


def test_deleting_future_rows_leaves_forecast_unchanged(predictor, df):
    full = run(predictor, df)
    truncated = run(predictor, df.iloc[:T_ORIGIN].copy())
    assert full.shape[0] == PRED_LEN
    np.testing.assert_array_equal(full.to_numpy(), truncated.to_numpy())
    assert list(full.index) == list(truncated.index)


def test_corrupting_future_rows_leaves_forecast_unchanged(predictor, df):
    corrupted = df.copy()
    corrupted.loc[T_ORIGIN:, ["open", "high", "low", "close"]] *= 10
    np.testing.assert_array_equal(run(predictor, df).to_numpy(), run(predictor, corrupted).to_numpy())


def test_changing_history_does_change_forecast(predictor, df):
    # Control: without this, the tests above would also pass if the inputs were ignored.
    shifted = df.copy()
    shifted.loc[T_ORIGIN - 1, ["open", "high", "low", "close"]] *= 1.5
    assert not np.array_equal(run(predictor, df).to_numpy(), run(predictor, shifted).to_numpy())


def test_future_timestamps_follow_bar_spacing(df):
    ts = future_timestamps(df["timestamps"].iloc[:T_ORIGIN], 3)
    last = df["timestamps"].iloc[T_ORIGIN - 1]
    assert list(ts) == [last + pd.Timedelta(hours=4 * k) for k in (1, 2, 3)]
