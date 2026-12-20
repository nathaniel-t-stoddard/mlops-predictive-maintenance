"""Drift statistics shared by training (which stores the reference) and monitoring (which compares to it).

Per sensor, on regime-normalised values:
- PSI (population stability index) over ten quantile bins of the training distribution;
- the two-sample Kolmogorov-Smirnov test against a stored sample of training values.

Both compare like with like: the training reference is reweighted to the age mix (cycles flown) of the window
being checked. Degradation moves the sensors, and a fleet of mostly young engines reads "healthier" than
run-to-failure training data without anything having drifted; comparing raw distributions flags every
degradation sensor on a perfectly normal fleet. Age is a counter, not a sensor, so a sensor fault cannot
hide by changing it.

Thresholds are calibrated, not textbook. Cycles in a window come in clusters (one engine's cycles share its
build variation), so a window of a few dozen engines varies far more than independent rows would, and the
usual PSI 0.1/0.25 cut-offs alarm on healthy fleets. Training simulates no-drift windows from held-out
engines (`calibrate`) and stores each sensor's 95th and 99th percentile PSI and KS statistic; the monitor
warns above the first and alerts above the second (never below the textbook values).
Plus the operating envelope: the share of recent cycles flown at settings training never saw. A model
trained on one flight condition and fed six is the classic CMAPSS failure, and PSI alone can miss it
because per-regime normalisation hides the shift; the envelope check does not.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from app.ml.data import SETTINGS

N_BINS = 10
SAMPLE_PER_AGE = 200
EPS = 1e-4
AGE_EDGES = [25, 50, 75, 100, 125, 150, 175, 200, 250, 300]  # cycles flown; bins below/between/above these


def age_bins(cycles: npt.ArrayLike) -> npt.NDArray[np.int64]:
    return np.searchsorted(np.asarray(AGE_EDGES), np.asarray(cycles, float), side="right").astype(np.int64)


def reference(raw: pd.DataFrame, norm: pd.DataFrame, sensors: list[str], seed: int = 0) -> dict[str, Any]:
    """Per sensor: value-bin edges, value-bin counts within each age bin, per-age means and samples."""
    rng = np.random.default_rng(seed)
    ages = age_bins(norm["cycle"].to_numpy())
    n_age = len(AGE_EDGES) + 1
    out: dict[str, Any] = {"age_edges": AGE_EDGES, "sensors": {}, "envelope": {}}
    for s in sensors:
        v = norm[s].to_numpy(float)
        edges = np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1]))
        vb = np.searchsorted(edges, v, side="right")
        counts, means, samples = [], [], []
        for a in range(n_age):
            hit = ages == a
            counts.append(np.bincount(vb[hit], minlength=len(edges) + 1).tolist())
            means.append(float(v[hit].mean()) if hit.any() else None)
            pick = v[hit]
            if len(pick) > SAMPLE_PER_AGE:
                pick = rng.choice(pick, size=SAMPLE_PER_AGE, replace=False)
            samples.append(np.sort(pick).round(4).tolist())
        out["sensors"][s] = {
            "edges": edges.round(5).tolist(),
            "counts": counts,
            "means": means,
            "samples": samples,
            "mean": float(v.mean()),
            "std": float(v.std()),
        }
    for c in SETTINGS:
        v = raw[c].to_numpy(float)
        lo, hi = float(v.min()), float(v.max())
        pad = max(0.05 * (hi - lo), 1e-3 * max(abs(lo), abs(hi), 1.0))
        out["envelope"][c] = [lo - pad, hi + pad]
    return out


def age_weights(ref: dict[str, Any], cycles: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Share of the window in each age bin, over the bins training covers."""
    n_age = len(ref["age_edges"]) + 1
    w = np.bincount(age_bins(cycles), minlength=n_age).astype(float)
    return w / w.sum() if w.sum() else w


def expected_props(r: dict[str, Any], w: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    counts = np.asarray(r["counts"], float)
    totals = counts.sum(axis=1, keepdims=True)
    cond = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    covered = totals[:, 0] > 0
    ww = np.where(covered, w, 0.0)
    return (ww[:, None] * cond).sum(axis=0) / max(ww.sum(), EPS)


def psi(edges: npt.ArrayLike, expected: npt.ArrayLike, current: npt.ArrayLike) -> float:
    e = np.asarray(edges, float)
    p = np.asarray(expected, float)
    v = np.asarray(current, float)
    q = np.bincount(np.searchsorted(e, v, side="right"), minlength=len(p)) / max(len(v), 1)
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def ks(r: dict[str, Any], w: npt.NDArray[np.float64], current: npt.ArrayLike, n: int = 1000) -> tuple[float, float]:
    """KS against a reference sample drawn from each age bin in proportion to the window's age mix."""
    parts = []
    for a, samples in enumerate(r["samples"]):
        k = round(w[a] * n)
        if k and samples:
            idx = np.linspace(0, len(samples) - 1, k).round().astype(int)  # deterministic quantile draw
            parts.append(np.asarray(samples, float)[idx])
    if not parts:
        return 0.0, 1.0
    res = stats.ks_2samp(np.concatenate(parts), np.asarray(current, float))
    return float(res.statistic), float(res.pvalue)


def calibrate(
    ref: dict[str, Any],
    held_out_raw: pd.DataFrame,
    held_out_norm: pd.DataFrame,
    *,
    engines: int = 20,
    windows: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-sensor warn/alert thresholds: 95th/99th percentiles of PSI and KS over simulated no-drift windows.

    Each window: `engines` held-out engines drawn with replacement, each cut at a random point in its life
    (a fleet holds engines of every age), full history up to the cut."""
    rng = np.random.default_rng(seed)
    groups = {int(cast("int", u)): g.index.to_numpy() for u, g in held_out_norm.groupby("unit")}
    units = np.array(sorted(groups))
    psis: dict[str, list[float]] = {s: [] for s in ref["sensors"]}
    kss: dict[str, list[float]] = {s: [] for s in ref["sensors"]}
    for _ in range(windows):
        idx = []
        for u in rng.choice(units, size=engines, replace=True):
            rows = groups[u]
            idx.append(rows[: max(10, int(len(rows) * rng.uniform(0.3, 1.0)))])
        win = held_out_norm.loc[np.concatenate(idx)]
        w = age_weights(ref, win["cycle"].to_numpy())
        for s, r in ref["sensors"].items():
            v = win[s].to_numpy(float)
            psis[s].append(psi(r["edges"], expected_props(r, w), v))
            kss[s].append(ks(r, w, v)[0])
    return {
        s: {
            "psi_warn": float(np.quantile(psis[s], 0.95)),
            "psi_alert": float(np.quantile(psis[s], 0.99)),
            "ks_warn": float(np.quantile(kss[s], 0.95)),
            "ks_alert": float(np.quantile(kss[s], 0.99)),
        }
        for s in ref["sensors"]
    } | {"_meta": {"engines": engines, "windows": windows}}


def outside_envelope(ref: dict[str, Any], raw: pd.DataFrame) -> float:
    bad = np.zeros(len(raw), dtype=bool)
    for c, (lo, hi) in ref["envelope"].items():
        v = raw[c].to_numpy(float)
        bad |= (v < lo) | (v > hi)
    return float(bad.mean()) if len(raw) else 0.0


def compare(
    ref: dict[str, Any],
    raw: pd.DataFrame,
    norm: pd.DataFrame,
    *,
    psi_warn: float,
    psi_alert: float,
    ks_alpha: float,
    envelope_alert: float,
) -> dict[str, Any]:
    """Drift report for a window of recent cycles. Status: ok, warn or alert."""
    sensors = []
    w = age_weights(ref, norm["cycle"].to_numpy())
    for s, r in ref["sensors"].items():
        if s not in norm:
            continue
        v = norm[s].to_numpy(float)
        p = psi(r["edges"], expected_props(r, w), v)
        stat, pval = ks(r, w, v)
        means = np.array([m if m is not None else 0.0 for m in r["means"]])
        covered = np.array([m is not None for m in r["means"]])
        ww = np.where(covered, w, 0.0)
        expected_mean = float((ww * means).sum() / max(ww.sum(), EPS))
        t = ref.get("thresholds", {}).get(s, {})
        warn_at, alert_at = max(psi_warn, t.get("psi_warn", 0.0)), max(psi_alert, t.get("psi_alert", 0.0))
        ks_warn_at, ks_alert_at = t.get("ks_warn", 1.0), t.get("ks_alert", 1.0)
        if p >= alert_at or stat >= ks_alert_at * 1.25:
            status = "alert"
        elif p >= warn_at or stat >= ks_warn_at or (not t and pval < ks_alpha):
            status = "warn"
        else:
            status = "ok"
        sensors.append(
            {
                "sensor": s,
                "psi": round(p, 4),
                "ks": round(stat, 4),
                "ks_p": pval,
                "mean_shift": round(float(v.mean()) - expected_mean, 3),
                "status": status,
                "psi_warn": round(warn_at, 4),
                "psi_alert": round(alert_at, 4),
            }
        )
    env = outside_envelope(ref, raw)
    worst = max((x["psi"] for x in sensors), default=0.0)
    n_alert = sum(x["status"] == "alert" for x in sensors)
    status = (
        "alert" if env >= envelope_alert or n_alert else "warn" if any(x["status"] == "warn" for x in sensors) else "ok"
    )
    return {
        "status": status,
        "rows": len(raw),
        "outside_envelope": round(env, 4),
        "max_psi": worst,
        "alerting_sensors": n_alert,
        "sensors": sorted(sensors, key=lambda x: -x["psi"]),
    }
