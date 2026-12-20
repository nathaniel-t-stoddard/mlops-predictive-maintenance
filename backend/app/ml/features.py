"""Feature pipeline shared by training and serving.

`Preprocessor` is fitted on training engines only and saved with the model, so serving normalises a live
engine exactly as training did. Two views come out of it:

- tabular features for gradient boosting: each sensor's value, rolling means, rolling spread and slopes
  over recent cycles, computed from the engine's own history up to that cycle;
- fixed-length windows (cycles x sensors) for the 1D CNN.

Both are computed per engine and only look backwards, so the feature for cycle t is identical whether it is
computed in a batch over a whole training set or online from one engine's history.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from app.ml.data import SENSORS, SETTINGS

MEAN_WINDOWS = (5, 15, 30)
STD_WINDOW = 15
SLOPE_WINDOWS = (15, 30)
CNN_WINDOW = 30
MIN_STD = 1e-4
MIN_DISTINCT = 20


@dataclass
class Preprocessor:
    sensors: list[str] = field(default_factory=list)  # informative sensors kept
    centers: list[list[float]] = field(default_factory=list)  # operating regimes (setting1..3)
    scales: list[float] = field(default_factory=list)  # per-setting scale for regime assignment
    mean: dict[str, list[float]] = field(default_factory=dict)  # sensor -> per-regime mean
    std: dict[str, list[float]] = field(default_factory=dict)

    # --- fitting -------------------------------------------------------------------------------------------
    @classmethod
    def fit(cls, train: pd.DataFrame, max_regimes: int = 6) -> Preprocessor:
        settings = train[SETTINGS].to_numpy(float)
        # Operating conditions in CMAPSS sit on a few discrete points (altitude, Mach, throttle). Round onto
        # an absolute grid (noise in single-condition data rounds away), keep the common points as regime
        # centres, and assign rows to the nearest centre on a per-setting scale.
        grid = np.round(settings * np.array([1.0, 100.0, 1.0])) / np.array([1.0, 100.0, 1.0])
        keys, counts = np.unique(grid, axis=0, return_counts=True)
        order = np.argsort(-counts)[:max_regimes]
        keep = order[counts[order] >= 0.02 * len(train)]
        centers = keys[keep] if len(keep) else keys[order[:1]]
        spread = np.ptp(centers, axis=0) if len(centers) > 1 else np.ones(3)
        scales = np.where(spread > 0, spread, 1.0)
        pre = cls(centers=centers.tolist(), scales=scales.tolist())
        regime = pre.regimes(train)
        for s in SENSORS:
            values = train[s].to_numpy(float)
            means, stds, distinct = [], [], []
            for r in range(len(pre.centers)):
                v = values[regime == r]
                means.append(float(v.mean()) if len(v) else 0.0)
                stds.append(float(v.std()) if len(v) else 0.0)
                distinct.append(len(np.unique(v)))
            # Keep a sensor only if it is a continuous signal within a regime. Quantised near-constants
            # (a handful of distinct readings) carry no degradation signal and blow up when standardised.
            if max(stds) > MIN_STD and float(np.median(distinct)) >= MIN_DISTINCT:
                pre.sensors.append(s)
                pre.mean[s] = means
                pre.std[s] = [max(x, MIN_STD) for x in stds]
        return pre

    def regimes(self, df: pd.DataFrame) -> npt.NDArray[np.int64]:
        x = df[SETTINGS].to_numpy(float) / np.asarray(self.scales)
        c = np.asarray(self.centers) / np.asarray(self.scales)
        dist = ((x[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        return np.asarray(dist.argmin(axis=1), dtype=np.int64)

    def normalise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sensor values standardised within each operating regime; sorted by unit and cycle."""
        df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
        r = self.regimes(df)
        out = df[["unit", "cycle"]].copy()
        out["regime"] = r
        for s in self.sensors:
            m = np.asarray(self.mean[s])[r]
            sd = np.asarray(self.std[s])[r]
            out[s] = (df[s].to_numpy(float) - m) / sd
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Preprocessor:
        return cls(**d)


def _window_sums(
    v: npt.NDArray[np.float64], pos: npt.NDArray[np.int64], w: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Sum of the last min(pos+1, w) values of v within each engine (rows sorted by unit, cycle), and the count.

    One cumulative sum over the whole frame; subtracting the sum w rows back is valid only when that row
    belongs to the same engine, which pos >= w guarantees."""
    cs = np.cumsum(v)
    back = np.zeros_like(cs)
    has = pos >= w
    idx = np.nonzero(has)[0]
    back[idx] = cs[idx - w]
    # rows whose engine started before the frame did: subtract the sum before the engine's first row
    start = np.nonzero(~has)[0]
    first = start - pos[start]
    back[start] = np.where(first > 0, cs[np.maximum(first - 1, 0)], 0.0)
    return cs - back, np.minimum(pos + 1, w).astype(float)


def tabular(norm: pd.DataFrame, sensors: list[str], n_regimes: int = 1) -> pd.DataFrame:
    """One row per (unit, cycle): backward-looking features from that engine's history.

    Vectorised with cumulative sums (no per-engine Python loops), so scoring one engine's history takes about a
    millisecond and a training set a fraction of a second. `norm` must be sorted by unit then cycle, as
    `Preprocessor.normalise` returns it."""
    units = norm["unit"].to_numpy()
    new_unit = np.r_[True, units[1:] != units[:-1]]
    starts = np.nonzero(new_unit)[0]
    pos = np.arange(len(units)) - np.repeat(starts, np.diff(np.r_[starts, len(units)]))
    t = norm["cycle"].to_numpy(float)
    feats: dict[str, npt.NDArray[np.float64]] = {"cycle": t}
    if n_regimes > 1:
        # How hard the engine has been flown so far: share of its cycles in each operating regime.
        reg = norm["regime"].to_numpy()
        for r in range(n_regimes):
            hits, n = _window_sums((reg == r).astype(float), pos, len(units) + 1)
            feats[f"regime{r}_share"] = hits / t
    slope_t = {w: _window_sums(t, pos, w) for w in SLOPE_WINDOWS}
    slope_tt = {w: _window_sums(t * t, pos, w)[0] for w in SLOPE_WINDOWS}
    for s in sensors:
        x = norm[s].to_numpy(float)
        feats[s] = x
        for w in MEAN_WINDOWS:
            sx, n = _window_sums(x, pos, w)
            feats[f"{s}_mean{w}"] = sx / n
        sx, n = _window_sums(x, pos, STD_WINDOW)
        sxx, _ = _window_sums(x * x, pos, STD_WINDOW)
        with np.errstate(invalid="ignore", divide="ignore"):
            var = (sxx - sx * sx / n) / (n - 1)
        feats[f"{s}_std{STD_WINDOW}"] = np.where(n >= 2, np.sqrt(np.clip(var, 0, None)), 0.0)
        for w in SLOPE_WINDOWS:
            sx, n = _window_sums(x, pos, w)
            sxt, _ = _window_sums(x * t, pos, w)
            st, stt = slope_t[w][0], slope_tt[w]
            mx, mt = sx / n, st / n
            v = stt / n - mt * mt
            with np.errstate(invalid="ignore", divide="ignore"):
                slope = (sxt / n - mx * mt) / v
            feats[f"{s}_slope{w}"] = np.where((n >= 2) & (v > 1e-9), slope, 0.0)
    out = pd.DataFrame(feats, index=norm.index)
    out.insert(0, "unit", units)
    return out


def feature_names(sensors: list[str], n_regimes: int = 1) -> list[str]:
    names = ["cycle"]
    if n_regimes > 1:
        names += [f"regime{r}_share" for r in range(n_regimes)]
    for s in sensors:
        names += [s, *(f"{s}_mean{w}" for w in MEAN_WINDOWS), f"{s}_std{STD_WINDOW}"]
        names += [f"{s}_slope{w}" for w in SLOPE_WINDOWS]
    return names


def windows(
    norm: pd.DataFrame, sensors: list[str], window: int = CNN_WINDOW, last_only: bool = False
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """(n, window, sensors) arrays ending at each cycle (or only each engine's last cycle), with row indices.

    Engines with fewer cycles than the window are padded at the start by repeating their first cycle."""
    xs: list[npt.NDArray[np.float32]] = []
    idx: list[int] = []
    values = norm[sensors].to_numpy(np.float32)
    for _, rows in norm.groupby("unit", sort=False).indices.items():
        rows = np.sort(rows)
        v = values[rows]
        if len(v) < window:
            v = np.concatenate([np.repeat(v[:1], window - len(v), axis=0), v])
            offset = window - len(rows)
        else:
            offset = 0
        ends = [len(v) - 1] if last_only else range(window - 1, len(v))
        for e in ends:
            xs.append(v[e - window + 1 : e + 1])
            idx.append(int(rows[e - offset]))
        if not last_only and offset == 0:
            # early cycles of long engines: pad their history too, so every training row has a window
            for e in range(min(window - 1, len(v))):
                pad = np.concatenate([np.repeat(v[:1], window - 1 - e, axis=0), v[: e + 1]])
                xs.append(pad)
                idx.append(int(rows[e]))
    return np.stack(xs), np.asarray(idx, dtype=np.int64)
