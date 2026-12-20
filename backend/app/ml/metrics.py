"""RUL metrics: RMSE and the asymmetric score from the PHM08 challenge, which punishes late predictions
(predicting more life than is left) harder than early ones."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def rmse(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    t, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def nasa_score(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Sum over engines of exp(-d/13) - 1 for early predictions and exp(d/10) - 1 for late ones, d = pred - true."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def late_share(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike, margin: float = 10.0, horizon: float | None = None
) -> float:
    """Share of predictions with more than `margin` cycles of life the engine doesn't have.

    With `horizon`, only predictions made within that many cycles of failure count: being late matters when it
    can let an engine run past its shop visit, not when it still has 100 cycles left."""
    t, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    if horizon is not None:
        keep = t <= horizon
        t, p = t[keep], p[keep]
    if len(t) == 0:
        return 0.0
    return float(np.mean(p - t > margin))
