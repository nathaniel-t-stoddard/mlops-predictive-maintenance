from __future__ import annotations

from pathlib import Path

import numpy as np

from app.ml.bundle import Bundle
from app.ml.data import add_rul, synthetic
from app.ml.features import Preprocessor, feature_names, tabular
from app.ml.train import fit_linear


def linear_bundle(tmp_path: Path) -> tuple[Bundle, object]:
    sp = synthetic(n_train=20, n_test=5, seed=4)
    pre = Preprocessor.fit(sp.train)
    norm = pre.normalise(sp.train)
    x = tabular(norm, pre.sensors)[feature_names(pre.sensors)].to_numpy(float)
    y = add_rul(norm[["unit", "cycle"]])["rul"].to_numpy(float)
    b = Bundle(kind="linear", name="t", dataset="synthetic", preprocessor=pre, linear=fit_linear(x, y))
    b.save(tmp_path / "b")
    return Bundle.load(tmp_path / "b"), sp


def test_round_trip_predicts_the_same(tmp_path: Path) -> None:
    b, sp = linear_bundle(tmp_path)
    p = b.predict(sp.test)
    assert len(p) == sp.test["unit"].nunique()
    assert p["rul"].between(0, 125).all()
    again = Bundle.load(tmp_path / "b").predict(sp.test)
    assert np.allclose(p["rul"], again["rul"])


def test_linear_explanation_adds_up(tmp_path: Path) -> None:
    b, sp = linear_bundle(tmp_path)
    one = sp.test[sp.test["unit"] == 1]
    parts = b.explain(one, top=10_000)
    raw = sum(float(p["contribution"]) for p in parts)
    pred = float(b.predict(one)["rul"].iloc[0])
    assert abs(min(max(raw, 0), 125) - pred) < 1e-6


def test_per_cycle_and_last_cycle_agree(tmp_path: Path) -> None:
    b, sp = linear_bundle(tmp_path)
    every = b.predict(sp.test, last_only=False).groupby("unit").tail(1).reset_index(drop=True)
    last = b.predict(sp.test, last_only=True)
    assert np.allclose(every["rul"], last["rul"])


def test_truncated_explanation_still_adds_up(tmp_path: Path) -> None:
    """The UI shows the top few effects; 'other' carries the rest so the total still equals the estimate."""
    b, sp = linear_bundle(tmp_path)
    one = sp.test[sp.test["unit"] == 2]
    parts = b.explain(one, top=3)
    assert [p["feature"] for p in parts][-2:] == ["other", "baseline"] and len(parts) == 5
    assert parts[-2]["value"] == len(b.features) - 3
    raw = sum(float(p["contribution"]) for p in parts)
    assert abs(min(max(raw, 0), 125) - float(b.predict(one)["rul"].iloc[0])) < 1e-6
