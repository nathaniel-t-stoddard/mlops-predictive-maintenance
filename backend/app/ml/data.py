"""Turbofan run-to-failure data: NASA CMAPSS (FD001-FD004) and a synthetic generator with the same shape.

Each row is one flight cycle of one engine: unit, cycle, three operating settings and 21 sensors. Training
engines run until failure; test engines stop early and the true remaining useful life (RUL) at their last
cycle is given separately. Labels use the usual piecewise-linear target: RUL is capped (125 cycles),
because early in life an engine shows no degradation to learn from.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
CMAPSS_DIR = REPO_ROOT / "data/public/cmapss"
SETTINGS = ["setting1", "setting2", "setting3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]
RUL_CAP = 125
DATASETS = ("FD001", "FD002", "FD003", "FD004")


@dataclass
class Split:
    """Training engines (run to failure) and test engines (truncated, with true RUL at the last cycle)."""

    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: pd.Series  # indexed by unit


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS, engine="python")
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return df


def load_cmapss(name: str, root: Path = CMAPSS_DIR) -> Split:
    if name not in DATASETS:
        raise ValueError(f"unknown CMAPSS subset {name}")
    if not (root / f"train_{name}.txt").exists():
        raise FileNotFoundError(f"{root / f'train_{name}.txt'} not found: run `make data-public` first")
    train = _read(root / f"train_{name}.txt")
    test = _read(root / f"test_{name}.txt")
    rul = pd.read_csv(root / f"RUL_{name}.txt", header=None, names=["rul"])["rul"].astype(int)
    rul.index = pd.RangeIndex(1, len(rul) + 1, name="unit")
    return Split(name, train, test, rul)


def add_rul(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Training target: cycles left until the engine's last recorded cycle, capped."""
    last = df.groupby("unit")["cycle"].transform("max")
    out = df.copy()
    rul = last - df["cycle"]
    out["rul"] = rul.clip(upper=cap) if cap else rul
    return out


def split_units(df: pd.DataFrame, holdout: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by engine, never by row, so no engine's later cycles leak into training."""
    units = np.array(sorted(df["unit"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    n = max(1, round(len(units) * holdout))
    held = set(units[:n].tolist())
    return df[~df["unit"].isin(held)].copy(), df[df["unit"].isin(held)].copy()


# --- synthetic generator --------------------------------------------------------------------------------
# Follows the damage model the CMAPSS paper describes: each engine starts with unknown initial wear, health
# falls along an exponential curve until a threshold, and sensors respond to lost health with their own
# sensitivity and noise. Small and fast, for tests, CI and the demo without the NASA download.

SYN_SENSITIVITY = {  # sensor: (baseline, response to full degradation, noise sd)
    "s2": (642.5, 2.0, 0.5),
    "s3": (1590.0, 18.0, 6.0),
    "s4": (1408.0, 25.0, 8.0),
    "s7": (553.5, -3.0, 0.9),
    "s8": (2388.05, 0.15, 0.07),
    "s9": (9065.0, 40.0, 20.0),
    "s11": (47.45, 0.9, 0.25),
    "s12": (521.6, -2.4, 0.7),
    "s13": (2388.05, 0.15, 0.07),
    "s14": (8140.0, 25.0, 18.0),
    "s15": (8.42, 0.1, 0.035),
    "s17": (392.5, 4.0, 1.5),
    "s20": (38.9, -0.6, 0.18),
    "s21": (23.34, -0.36, 0.11),
}
SYN_CONSTANT = {"s1": 518.67, "s5": 14.62, "s6": 21.61, "s10": 1.3, "s16": 0.03, "s18": 2388.0, "s19": 100.0}


def synthetic_engine(
    rng: np.random.Generator,
    unit: int,
    life: int,
    condition: tuple[float, float, float] = (0, 0, 100),
    baseline_scale: float = 1.0,
) -> pd.DataFrame:
    t = np.arange(1, life + 1)
    wear0 = rng.uniform(0.0, 0.15)
    shape = rng.uniform(1.6, 2.4)
    damage = wear0 + (1 - wear0) * (t / life) ** shape  # reaches 1.0 at failure
    data: dict[str, np.ndarray] = {
        "unit": np.full(life, unit),
        "cycle": t,
        "setting1": condition[0] + rng.normal(0, 0.002, life),
        "setting2": condition[1] + rng.normal(0, 0.0003, life),
        "setting3": np.full(life, float(condition[2])),
    }
    for s, base in SYN_CONSTANT.items():
        data[s] = np.full(life, base * baseline_scale)
    for s, (base, resp, sd) in SYN_SENSITIVITY.items():
        data[s] = base * baseline_scale + resp * damage + rng.normal(0, sd, life)
    return pd.DataFrame(data)[COLUMNS]


def synthetic(n_train: int = 80, n_test: int = 40, seed: int = 7) -> Split:
    rng = np.random.default_rng(seed)
    train = pd.concat(
        [synthetic_engine(rng, u, int(rng.integers(130, 330))) for u in range(1, n_train + 1)], ignore_index=True
    )
    tests, rul = [], {}
    for u in range(1, n_test + 1):
        life = int(rng.integers(130, 330))
        full = synthetic_engine(rng, u, life)
        stop = int(rng.integers(30, life - 5))
        tests.append(full[full["cycle"] <= stop])
        rul[u] = life - stop
    test = pd.concat(tests, ignore_index=True)
    test_rul = pd.Series(rul, name="rul")
    test_rul.index.name = "unit"
    return Split("synthetic", train, test, test_rul)


def synthetic_shifted(n: int = 20, seed: int = 99) -> pd.DataFrame:
    """Run-to-failure synthetic engines flown at a different operating condition (higher altitude and Mach):
    sensor baselines move, degradation physics stay the same. The 'new routes' drift scenario for the
    synthetic fleet."""
    rng = np.random.default_rng(seed)
    return pd.concat(
        [
            synthetic_engine(rng, u, int(rng.integers(130, 330)), condition=(35.0, 0.84, 100.0), baseline_scale=0.93)
            for u in range(1, n + 1)
        ],
        ignore_index=True,
    )


def load(name: str) -> Split:
    return synthetic() if name == "synthetic" else load_cmapss(name)
