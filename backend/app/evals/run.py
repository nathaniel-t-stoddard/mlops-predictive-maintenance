"""Evaluation report (pdm-eval): writes docs/eval/latest.json and docs/eval/latest.md.

1. Accuracy on the official C-MAPSS test sets. For each subset, the same pipeline `pdm-train` uses (preprocessor,
   features, candidates, tuning) is fitted on that subset's training engines only, then scored the official way:
   one prediction per test engine at its last recorded cycle against the true RUL in RUL_FD00x.txt (uncapped).
   The test sets are never used for tuning or gating.
2. Drift detection on windows built from test engines (not the held-out engines the thresholds were calibrated
   on): false alarm rate on clean windows, detection rate for injected sensor bias of several sizes, and for
   windows where a share of cycles comes from engines flown at other operating conditions.

Gates (exit 1 on failure): every model beats the naive baseline on every subset; LightGBM RMSE on FD001 below 16;
drift false alarm rate at most 5%; 3-sigma bias and 25% new-condition windows detected at least 90% of the time.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.ml import drift
from app.ml.bundle import Bundle
from app.ml.data import CMAPSS_DIR, DATASETS, Split, add_rul, load, split_units, synthetic_shifted
from app.ml.evaluate import score_test
from app.ml.features import Preprocessor, feature_names
from app.ml.metrics import late_share, nasa_score, rmse
from app.ml.train import Config, Prepared, build

KW = {"psi_warn": 0.10, "psi_alert": 0.25, "ks_alpha": 0.01, "envelope_alert": 0.05}
# Published results on the same test sets, as tabulated in Peng et al. (2021), "A Remaining Useful Life Prognosis
# of Turbofan Engine Using Temporal and Spatial Feature Fusion", Sensors 21(2):418, Tables 7 and 8 (RUL capped at
# 125, as here). Checked against the article text on 2026-12-20. FD002/FD004 are not in those tables.
LITERATURE = {
    "source": "Peng et al. 2021, Sensors 21(2):418, Tables 7-8 (https://doi.org/10.3390/s21020418)",
    "rows": [
        {"method": "DCNN (Li, Ding & Sun 2018)", "dataset": "FD001", "rmse": 12.61, "nasa_score": 274},
        {"method": "DCNN (Li, Ding & Sun 2018)", "dataset": "FD003", "rmse": 12.64, "nasa_score": 284},
        {"method": "LSTM (Zheng et al. 2017)", "dataset": "FD001", "rmse": 16.14, "nasa_score": 338},
        {"method": "LSTM (Zheng et al. 2017)", "dataset": "FD003", "rmse": 16.18, "nasa_score": 852},
        {"method": "Random forest (as reported there)", "dataset": "FD001", "rmse": 17.91, "nasa_score": 480},
    ],
}
BIAS_SIGMAS = (0.5, 1.0, 2.0, 3.0)
MIX_SHARES = (0.05, 0.10, 0.25, 0.50)
BIAS_SENSORS = ("s11", "s4", "s9")


def train_subset(split: Split, kinds: tuple[str, ...], trials: int, seed: int) -> tuple[dict[str, Bundle], Any]:
    settings = get_settings()
    fit_raw, held_raw = split_units(split.train, settings.gate_holdout, settings.gate_seed)
    pre = Preprocessor.fit(fit_raw)
    norm = pre.normalise(fit_raw)
    target = add_rul(norm[["unit", "cycle"]], settings.rul_cap)["rul"].to_numpy(float)
    prepared = Prepared(norm, target, feature_names(pre.sensors, len(pre.centers)), len(pre.centers))
    cfg = Config(split.name, kinds, trials=trials, seed=seed, tune_minutes=6, cnn_minutes=8)
    out: dict[str, Bundle] = {}
    timings: dict[str, float] = {}
    for kind in kinds:
        t0 = time.monotonic()
        bundle, _, _ = build(
            kind,
            pre,
            prepared,
            cfg,
            Path(tempfile.mkdtemp(prefix=f"eval-{kind}-")),
            name=f"eval-{split.name}",
            cap=settings.rul_cap,
        )
        timings[kind] = round(time.monotonic() - t0, 1)
        out[kind] = bundle
    ref = drift.reference(fit_raw, norm, pre.sensors, seed=seed)
    ref["thresholds"] = drift.calibrate(ref, held_raw, pre.normalise(held_raw), seed=seed)
    return out, {
        "timings": timings,
        "reference": ref,
        "preprocessor": pre,
        "fit_engines": int(fit_raw["unit"].nunique()),
        "regimes": len(pre.centers),
        "sensors": pre.sensors,
    }


def accuracy(split: Split, bundles: dict[str, Bundle]) -> dict[str, Any]:
    truth = split.test_rul.to_numpy(float)
    naive = np.full(len(truth), float(np.mean(np.minimum(truth, get_settings().rul_cap))))
    rows = {
        "naive": {
            "rmse": rmse(truth, naive),
            "nasa_score": nasa_score(truth, naive),
            "late_share": late_share(truth, naive),
        }
    }
    for kind, b in bundles.items():
        s = score_test(b, split)
        rows[kind] = {k: s[k] for k in ("rmse", "nasa_score", "late_share")} | {"engines": s["n"]}
    return rows


def fleet_windows(test: pd.DataFrame, rng: np.random.Generator, n: int, engines: int) -> list[pd.DataFrame]:
    """Windows of `engines` test engines (with replacement), each with its recorded history."""
    units = np.array(sorted(test["unit"].unique()))
    by = {u: g for u, g in test.groupby("unit")}
    out = []
    for _ in range(n):
        pick = rng.choice(units, size=engines, replace=True)
        parts = []
        for i, u in enumerate(pick):
            g = by[u].copy()
            g["unit"] = i + 1
            parts.append(g)
        out.append(pd.concat(parts, ignore_index=True))
    return out


def detection(split: Split, info: dict[str, Any], windows: int, seed: int) -> dict[str, Any]:
    ref, pre = info["reference"], info["preprocessor"]
    rng = np.random.default_rng(seed)
    clean = fleet_windows(split.test, rng, windows, engines=20)

    def status(w: pd.DataFrame) -> dict[str, Any]:
        return drift.compare(ref, w, pre.normalise(w), **KW)

    base = [status(w) for w in clean]
    out: dict[str, Any] = {
        "windows": windows,
        "engines_per_window": 20,
        "clean": {
            "alert_rate": float(np.mean([r["status"] == "alert" for r in base])),
            "warn_or_alert_rate": float(np.mean([r["status"] != "ok" for r in base])),
        },
        "bias": {},
        "new_conditions": {},
    }
    raw_sd = {s: float(split.train[s].std()) for s in BIAS_SENSORS}
    for sigma in BIAS_SIGMAS:
        hits = []
        for w in clean:
            w = w.copy()
            sensor = BIAS_SENSORS[int(rng.integers(len(BIAS_SENSORS)))]
            faulty = rng.choice(w["unit"].unique(), size=6, replace=False)  # 30% of the window's engines
            w.loc[w["unit"].isin(faulty), sensor] += sigma * raw_sd[sensor]
            r = status(w)
            hits.append(
                r["status"] == "alert" and any(s["sensor"] == sensor and s["status"] == "alert" for s in r["sensors"])
            )
        out["bias"][f"{sigma:g}"] = float(np.mean(hits))
    other = (
        synthetic_shifted(60, seed=seed)
        if split.name == "synthetic"
        else load("FD002" if split.name in ("FD001", "FD003") else "FD001").train
    )
    other_units = np.array(sorted(other["unit"].unique()))
    for share in MIX_SHARES:
        hits = []
        for w in clean:
            k = round(len(w) * share / (1 - share))
            donor = other[other["unit"] == rng.choice(other_units)]
            while len(donor) < k:
                donor = pd.concat([donor, other[other["unit"] == rng.choice(other_units)]])
            mixed = pd.concat([w, donor.iloc[:k].assign(unit=999)], ignore_index=True)
            r = status(mixed)
            hits.append(r["status"] == "alert")
        out["new_conditions"][f"{share:g}"] = float(np.mean(hits))
    return out


def write_md(report: dict[str, Any], path: Path) -> None:
    lines = [
        f"# Evaluation report\n\nGenerated {report['generated_at']} by `{report['command']}` on "
        f"{report['hardware']}. Every number below comes from this run.\n",
        "## Accuracy on the official C-MAPSS test sets\n",
        "One prediction per test engine at its last recorded cycle, against the true RUL (uncapped). "
        "Models were fitted on each subset's training engines only.\n",
        "| Subset | Engines | Model | RMSE | NASA score | Late > 10 cycles |",
        "|---|---|---|---|---|---|",
    ]
    for name, sub in report["accuracy"].items():
        for kind, m in sub["models"].items():
            lines.append(
                f"| {name} | {sub['test_engines']} | {kind} | {m['rmse']:.2f} | {m['nasa_score']:.0f} | "
                f"{m['late_share']:.1%} |"
            )
    lit = report.get("literature")
    if lit and any(r["dataset"] in report["accuracy"] for r in lit["rows"]):
        lines += [
            "",
            f"Published results on the same test sets, for context ({lit['source']}). Different papers "
            "differ in preprocessing and in how many runs they average, so read this as a range, not "
            "a leaderboard.\n",
            "| Method | Subset | RMSE | NASA score |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {r['method']} | {r['dataset']} | {r['rmse']} | {r['nasa_score']} |"
            for r in lit["rows"]
            if r["dataset"] in report["accuracy"]
        ]
    d = report.get("drift")
    if d:
        lines += [
            "",
            f"## Drift detection ({d['dataset']}, {d['windows']} windows of {d['engines_per_window']} test engines)\n",
            f"- Clean windows raising an alert (false alarms): **{d['clean']['alert_rate']:.1%}**",
            f"- Clean windows at warn or alert: {d['clean']['warn_or_alert_rate']:.1%}",
            "",
            "| Injected sensor bias (training SDs, on 30% of engines) | Detected |",
            "|---|---|",
        ]
        lines += [f"| {k} | {v:.0%} |" for k, v in d["bias"].items()]
        lines += ["", "| Share of cycles from engines at other operating conditions | Detected |", "|---|---|"]
        lines += [f"| {float(k):.0%} | {v:.0%} |" for k, v in d["new_conditions"].items()]
    lines += ["", "## Gates\n"] + [
        f"- {'PASS' if g['passed'] else 'FAIL'}: {g['name']} ({g['detail']})" for g in report["gates"]
    ]
    path.write_text("\n".join(lines) + "\n")


def rerender(path: Path) -> None:
    """Rewrite latest.md from latest.json (after a report-format change, without retraining)."""
    report = json.loads(path.read_text())
    report["literature"] = LITERATURE
    path.write_text(json.dumps(report, indent=1, default=float))
    write_md(report, path.with_suffix(".md"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="auto", help="comma list, or auto: FD001-FD004 if downloaded, else synthetic")
    ap.add_argument("--models", default="linear,lgbm,cnn")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=get_settings().reports_dir)
    a = ap.parse_args()
    if a.datasets == "auto":
        names = list(DATASETS) if (CMAPSS_DIR / "train_FD001.txt").exists() else ["synthetic"]
    else:
        names = [d.strip() for d in a.datasets.split(",")]
    kinds = tuple(a.models.split(","))
    t0 = time.monotonic()
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": " ".join(["pdm-eval", *sys.argv[1:]]),
        "hardware": f"{platform.machine()}, {os.cpu_count()} cores, {platform.system()}",
        "data": "synthetic (app.ml.data.synthetic)" if names == ["synthetic"] else "NASA C-MAPSS",
        "accuracy": {},
        "drift": None,
        "gates": [],
        "literature": LITERATURE,
    }
    for name in names:
        split = load(name)
        bundles, info = train_subset(split, kinds, a.trials, a.seed)
        report["accuracy"][name] = {
            "test_engines": int(split.test["unit"].nunique()),
            "fit_engines": info["fit_engines"],
            "regimes": info["regimes"],
            "sensors": info["sensors"],
            "train_seconds": info["timings"],
            "models": accuracy(split, bundles),
        }
        print(
            f"{name}: " + ", ".join(f"{k} {v['rmse']:.2f}" for k, v in report["accuracy"][name]["models"].items()),
            flush=True,
        )
        if report["drift"] is None and name in ("FD001", "synthetic"):
            d = {"dataset": name} | detection(split, info, a.windows, a.seed)
            report["drift"] = d
            print(
                f"drift: {d['clean']} bias {d['bias']} new {d['new_conditions']}",
                flush=True,
            )
    gates = []
    for name, sub in report["accuracy"].items():
        naive = sub["models"]["naive"]["rmse"]
        worst = max(m["rmse"] for k, m in sub["models"].items() if k != "naive")
        gates.append(
            {
                "name": f"{name}: every model beats the naive baseline",
                "passed": worst < naive,
                "detail": f"worst {worst:.2f} vs naive {naive:.2f}",
            }
        )
    if "FD001" in report["accuracy"] and "lgbm" in kinds:
        v = report["accuracy"]["FD001"]["models"]["lgbm"]["rmse"]
        gates.append({"name": "FD001 LightGBM RMSE below 16", "passed": v < 16, "detail": f"{v:.2f}"})
    if report["drift"]:
        d = report["drift"]
        gates += [
            {
                "name": "drift false alarm rate at most 5%",
                "passed": d["clean"]["alert_rate"] <= 0.05,
                "detail": f"{d['clean']['alert_rate']:.1%}",
            },
            {
                "name": "3-SD sensor bias detected in at least 90% of windows",
                "passed": d["bias"]["3"] >= 0.9,
                "detail": f"{d['bias']['3']:.0%}",
            },
            {
                "name": "25% new-condition cycles detected in at least 90% of windows",
                "passed": d["new_conditions"]["0.25"] >= 0.9,
                "detail": f"{d['new_conditions']['0.25']:.0%}",
            },
        ]
    report["gates"] = gates
    report["seconds"] = round(time.monotonic() - t0, 1)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "latest.json").write_text(json.dumps(report, indent=1, default=float))
    write_md(report, a.out / "latest.md")
    failed = [g for g in gates if not g["passed"]]
    print(f"wrote {a.out / 'latest.json'} in {report['seconds']}s; gates: {len(gates) - len(failed)}/{len(gates)} pass")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
