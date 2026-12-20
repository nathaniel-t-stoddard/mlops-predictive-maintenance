"""Scoring a bundle on engines it never saw.

The gate set: held-out training engines (run to failure) cut at random points, several per engine, so
every model is scored on the same engines at the same moments in their lives. Truth there is capped at the
RUL cap like the training target: far from failure every model predicts "healthy" by design.

The official test sets (CMAPSS test_FD00x + RUL_FD00x) are scored only in the eval report, with uncapped
truth as the literature does, and are never used for tuning or gating.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from app.ml.bundle import Bundle
from app.ml.data import Split
from app.ml.metrics import late_share, nasa_score, rmse

MIN_HISTORY = 30
LATE_HORIZON = 60  # gate counts late predictions only within this many cycles of failure (2 x planning window)


def condition_key(raw: pd.DataFrame) -> npt.NDArray[np.str_]:
    """Operating condition of each row from its settings alone (the same grid the preprocessor uses), so two
    models with different preprocessors are compared on the same groups."""
    grid = np.round(raw[["setting1", "setting2", "setting3"]].to_numpy(float) * np.array([1.0, 100.0, 1.0])) + 0.0
    # (+ 0.0 turns -0.0 into 0.0: settings jitter around zero in single-condition data and "-0" != "0")
    return np.array(["/".join(f"{v:g}" for v in row) for row in grid])


def cut_points(raw: pd.DataFrame, per_engine: int, seed: int, cap: int) -> pd.DataFrame:
    """(unit, cycle, rul_true) for random cut points in each held-out engine's life."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit, life in raw.groupby("unit")["cycle"].max().items():
        lo = min(MIN_HISTORY, int(life) // 2)
        cuts = rng.choice(np.arange(lo, int(life)), size=min(per_engine, int(life) - lo), replace=False)
        rows += [(int(cast("int", unit)), int(c), min(int(life) - int(c), cap)) for c in cuts]
    return pd.DataFrame(rows, columns=["unit", "cycle", "rul_true"])


def _summary(
    y: np.ndarray, p: np.ndarray, regime: np.ndarray | None, cap: int, horizon: float | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": len(y),
        "rmse": rmse(y, p),
        "nasa_score": nasa_score(y, p),
        "late_share": late_share(y, p, horizon=horizon),
        "sane": bool(np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= cap),
        "rmse_by_regime": {},
    }
    if regime is not None and len(np.unique(regime)) > 1:
        out["rmse_by_regime"] = {
            str(r): rmse(y[regime == r], p[regime == r]) for r in np.unique(regime) if (regime == r).sum() >= 10
        }
    return out


def score_cuts(bundle: Bundle, raw: pd.DataFrame, cuts: pd.DataFrame) -> dict[str, Any]:
    """Features only look backwards, so predicting every cycle and reading the cut rows equals cutting first."""
    pred = bundle.predict(raw, last_only=False)
    m = cuts.merge(pred, on=["unit", "cycle"], how="left")
    regime = condition_key(cuts[["unit", "cycle"]].merge(raw, on=["unit", "cycle"], how="left"))
    return _summary(m["rul_true"].to_numpy(float), m["rul"].to_numpy(float), regime, bundle.cap, LATE_HORIZON)


def score_test(bundle: Bundle, split: Split) -> dict[str, Any]:
    """Official protocol: predict at each test engine's last cycle, compare with the true (uncapped) RUL."""
    pred = bundle.predict(split.test, last_only=True).set_index("unit")["rul"]
    truth = split.test_rul.loc[pred.index].to_numpy(float)
    last = split.test.sort_values("cycle").groupby("unit").tail(1).set_index("unit").loc[pred.index].reset_index()
    out = _summary(truth, pred.to_numpy(float), None, bundle.cap)
    out["engines"] = [
        {"unit": int(u), "true": int(t), "pred": round(float(p), 1)}
        for u, t, p in zip(pred.index, truth, pred.to_numpy(), strict=True)
    ]
    out["regimes_seen"] = len(np.unique(bundle.preprocessor.regimes(last)))
    return out
