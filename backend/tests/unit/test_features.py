"""The vectorised feature pipeline must equal the obvious pandas rolling-window definition."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from app.ml.data import synthetic
from app.ml.features import MEAN_WINDOWS, SLOPE_WINDOWS, STD_WINDOW, Preprocessor, feature_names, tabular, windows


def reference_tabular(norm: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    units, t = norm["unit"], norm["cycle"].astype(float)
    out = {"cycle": t}

    def roll(s: pd.Series, w: int, mp: int = 1) -> pd.core.window.Rolling:  # type: ignore[name-defined]
        return s.groupby(units).rolling(w, min_periods=mp)

    for s in sensors:
        x = norm[s]
        out[s] = x
        for w in MEAN_WINDOWS:
            out[f"{s}_mean{w}"] = roll(x, w).mean().reset_index(level=0, drop=True)
        out[f"{s}_std{STD_WINDOW}"] = roll(x, STD_WINDOW, 2).std().reset_index(level=0, drop=True).fillna(0.0)
        for w in SLOPE_WINDOWS:
            m = lambda v, w=w: roll(v, w, 2).mean().reset_index(level=0, drop=True)  # noqa: E731
            var = m(t * t) - m(t) ** 2
            out[f"{s}_slope{w}"] = ((m(x * t) - m(x) * m(t)) / var.where(var > 1e-9)).fillna(0.0)
    return pd.DataFrame(out)


@pytest.fixture(scope="module")
def data() -> tuple[Preprocessor, pd.DataFrame]:
    sp = synthetic(n_train=12, n_test=4, seed=3)
    pre = Preprocessor.fit(sp.train)
    return pre, pre.normalise(sp.train)


def test_tabular_matches_pandas_definition(data: tuple[Preprocessor, pd.DataFrame]) -> None:
    pre, norm = data
    fast = tabular(norm, pre.sensors)
    ref = reference_tabular(norm, pre.sensors)
    cols = [c for c in feature_names(pre.sensors) if c in ref]
    np.testing.assert_allclose(fast[cols].to_numpy(), ref[cols].to_numpy(), rtol=1e-6, atol=1e-6)


def test_features_only_look_backwards(data: tuple[Preprocessor, pd.DataFrame]) -> None:
    pre, norm = data
    full = tabular(norm, pre.sensors)
    cut = norm[norm["cycle"] <= 60].reset_index(drop=True)
    part = tabular(cut, pre.sensors)
    a = full[norm["cycle"] <= 60].reset_index(drop=True)
    np.testing.assert_allclose(part[feature_names(pre.sensors)], a[feature_names(pre.sensors)], atol=1e-9)


def test_single_engine_is_fast(data: tuple[Preprocessor, pd.DataFrame]) -> None:
    pre, norm = data
    one = norm[norm["unit"] == norm["unit"].iloc[0]]
    t0 = time.perf_counter()
    for _ in range(50):
        tabular(one, pre.sensors)
    assert (time.perf_counter() - t0) / 50 < 0.02


def test_windows_pad_short_engines(data: tuple[Preprocessor, pd.DataFrame]) -> None:
    pre, norm = data
    short = norm[norm["cycle"] <= 10]
    x, idx = windows(short, pre.sensors, 30, last_only=True)
    assert x.shape == (short["unit"].nunique(), 30, len(pre.sensors))
    assert np.allclose(x[:, 0], x[:, 19])  # padded with the first cycle
    assert (short.iloc[idx]["cycle"] == 10).all()


def test_preprocessor_round_trip(data: tuple[Preprocessor, pd.DataFrame]) -> None:
    pre, _ = data
    again = Preprocessor.from_dict(pre.to_dict())
    assert again.sensors == pre.sensors and len(again.centers) == 1
