"""Train RUL candidates, log them to MLflow, register them and run the promotion gate.

    pdm-train --dataset FD001 --models linear,lgbm,cnn [--promote] [--trials 25]

1. Split the training engines by engine: ~80% to fit, ~20% to the gate set (fixed seed, so every run and the
   champion are judged on the same engines).
2. Fit the preprocessor on the fit engines only; build tabular features and CNN windows.
3. Candidates: ridge regression on the tabular features (baseline); LightGBM tuned with Optuna on grouped
   folds of the fit engines; a 1D CNN with early stopping on a slice of the fit engines, exported to ONNX.
4. Score each on the gate set; log params, metrics, the bundle and a model card to an MLflow run; register a
   version; gate it against the current champion (re-scored on the same gate set) or, with no champion, the
   naive baseline.
5. The best candidate of the run becomes the challenger (scored in shadow). With --promote, and only if it
   passed the gate, it becomes the champion instead.
6. Copy champion and challenger bundles and a registry snapshot to models/ for serving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import numpy.typing as npt
import pandas as pd

from app.core.config import get_settings
from app.ml.bundle import Bundle
from app.ml.data import Split, add_rul, load, split_units
from app.ml.drift import calibrate, reference
from app.ml.evaluate import cut_points, score_cuts
from app.ml.features import CNN_WINDOW, Preprocessor, feature_names, tabular, windows
from app.ml.gate import GateResult, evaluate_gate, naive_reference

KINDS = ("linear", "lgbm", "cnn")


@dataclass
class Config:
    dataset: str
    models: tuple[str, ...]
    trials: int = 25
    seed: int = 7
    promote: bool = False
    tune_minutes: float = 8.0
    cnn_minutes: float = 10.0
    extra_train: Path | None = None  # newly ingested run-to-failure engines (retraining)
    trigger: str = "manual"


def data_fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()[:16]


# --- candidates ------------------------------------------------------------------------------------------
def fit_linear(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], alpha: float = 10.0) -> dict[str, Any]:
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    z = (x - mu) / sd
    intercept = float(y.mean())
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - intercept))
    return {"coef": coef.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "intercept": intercept, "alpha": alpha}


def tune_lgbm(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    groups: npt.NDArray[np.int64],
    *,
    trials: int,
    seed: int,
    minutes: float,
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    import lightgbm as lgb
    import optuna
    from sklearn.model_selection import GroupKFold

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = list(GroupKFold(n_splits=3).split(x, y, groups))
    base = {
        "objective": "regression",
        "verbosity": -1,
        "seed": seed,
        "deterministic": True,
        "num_threads": 4,
        "bagging_freq": 1,
    }

    def objective(trial: optuna.Trial) -> float:
        params = base | {
            "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 300, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        }
        scores, rounds = [], []
        for tr, va in folds:
            booster = lgb.train(
                params,
                lgb.Dataset(x[tr], y[tr]),
                num_boost_round=3000,
                valid_sets=[lgb.Dataset(x[va], y[va])],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            scores.append(booster.best_score["valid_0"]["l2"] ** 0.5)
            rounds.append(booster.best_iteration)
        trial.set_user_attr("rounds", int(np.mean(rounds)))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials, timeout=minutes * 60)
    best = study.best_trial
    info = {"trials": len(study.trials), "cv_rmse": best.value, "cv_folds": 3}
    return base | best.params, int(best.user_attrs["rounds"]), info


@dataclass
class Prepared:
    """Normalised fit engines with their capped RUL target and feature names."""

    norm: pd.DataFrame
    target: npt.NDArray[np.float64]
    names: list[str]
    n_regimes: int


def build(
    kind: str, pre: Preprocessor, data: Prepared, cfg: Config, workdir: Path, *, name: str, cap: int
) -> tuple[Bundle, dict[str, Any], dict[str, Any]]:
    """Fit one candidate on prepared engines and return its bundle (saved under workdir), params and training info."""
    bundle = Bundle(kind=kind, name=name, dataset=cfg.dataset, preprocessor=pre, cap=cap)
    params: dict[str, Any] = {
        "kind": kind,
        "features": len(data.names),
        "regimes": data.n_regimes,
        "sensors": ",".join(pre.sensors),
    }
    info: dict[str, Any] = {}
    groups = data.norm["unit"].to_numpy(np.int64)
    if kind in ("linear", "lgbm"):
        x_tab = tabular(data.norm, pre.sensors, data.n_regimes)[data.names].to_numpy(float)
    if kind == "linear":
        bundle.linear = fit_linear(x_tab, data.target)
        params["alpha"] = bundle.linear["alpha"]
    elif kind == "lgbm":
        import lightgbm as lgb

        lgb_params, rounds, info = tune_lgbm(
            x_tab, data.target, groups, trials=cfg.trials, seed=cfg.seed, minutes=cfg.tune_minutes
        )
        bundle._booster = lgb.train(
            lgb_params, lgb.Dataset(x_tab, data.target, feature_name=data.names), num_boost_round=rounds
        )
        params |= {k: v for k, v in lgb_params.items() if k != "verbosity"} | {"rounds": rounds}
    elif kind == "cnn":
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        from app.ml.cnn_job import train_and_export

        xw, idx = windows(data.norm, pre.sensors, CNN_WINDOW)
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
            info = pool.submit(
                train_and_export,
                xw,
                data.target[idx],
                groups[idx],
                float(cap),
                cfg.seed,
                cfg.cnn_minutes * 60,
                str(workdir / "model.onnx"),
            ).result()
        params |= {"window": CNN_WINDOW, "epochs": info["epochs"]}
    else:
        raise ValueError(f"unknown model kind {kind}")
    bundle.params = params
    bundle.save(workdir)
    return Bundle.load(workdir), params, info


# --- scoring ---------------------------------------------------------------------------------------------
def gate_metrics(
    bundle: Bundle, gate_raw: pd.DataFrame, cuts: pd.DataFrame, latency_engine: pd.DataFrame
) -> dict[str, Any]:
    m = score_cuts(bundle, gate_raw, cuts)
    lat = bundle.latency_ms(latency_engine, n=100)
    m["latency_p50_ms"], m["latency_p95_ms"] = lat["p50"], lat["p95"]
    return m


def flat_metrics(m: dict[str, Any]) -> dict[str, float]:
    out = {k: float(m[k]) for k in ("rmse", "nasa_score", "late_share", "latency_p50_ms", "latency_p95_ms")}
    out |= {f"rmse_regime_{r}": float(v) for r, v in m.get("rmse_by_regime", {}).items()}
    return out


def model_card(bundle: Bundle, m: dict[str, Any], gate: GateResult, cfg: Config, info: dict[str, Any]) -> str:
    rows = "\n".join(
        f"| {c.name} | {'pass' if c.passed else 'fail'} | {c.candidate:.4g} | "
        f"{'' if c.reference is None else f'{c.reference:.4g}'} | {c.detail} |"
        for c in gate.checks
    )
    data_note = (
        "synthetic degradation data from app.ml.data.synthetic (not real engines)"
        if cfg.dataset == "synthetic"
        else f"NASA C-MAPSS {cfg.dataset} (simulated turbofan run-to-failure data, Saxena et al., PHM08)"
    )
    return f"""# Model card: {bundle.name}

**Kind:** {bundle.kind}  |  **Dataset:** {cfg.dataset}  |
**Trained:** {info["trained_at"]}  |  **Trigger:** {cfg.trigger}

## Intended use
Remaining-useful-life (RUL) estimate, in cycles, for one turbofan engine from its sensor history, to rank
engines for maintenance planning. A decision aid for planners, not a replacement for inspection limits or
manufacturer guidance. Predictions are capped at {bundle.cap} cycles: above that the model says only "healthy".

## Data
{data_note}. Engines split by engine: {info["fit_engines"]} to fit, {info["gate_engines"]} held out for the gate.
Preprocessing: {len(bundle.preprocessor.centers)} operating regime(s) detected from settings; sensors
standardised per regime; {len(bundle.preprocessor.sensors)} informative sensors kept
({", ".join(bundle.preprocessor.sensors)}).

## Gate-set results ({m["n"]} cut points on held-out engines, truth capped at {bundle.cap})
RMSE {m["rmse"]:.2f}  |  NASA score {m["nasa_score"]:.1f}  |  late > 10 cycles {m["late_share"]:.1%}  |
p95 single-engine latency {m["latency_p95_ms"]:.1f} ms

## Promotion gate (against {gate.against})
| Check | Result | Candidate | Reference | Rule |
|---|---|---|---|---|
{rows}

## Limitations
- C-MAPSS is simulated. Real fleets have maintenance actions, sensor faults and censored histories this
  model has never seen.
- Out of its training operating envelope (new flight conditions) the model is unreliable; the drift monitor
  flags this.
- Early in an engine's life the model has little signal; trust estimates below ~{bundle.cap} cycles more.
"""


# --- the run ---------------------------------------------------------------------------------------------
def run(cfg: Config) -> dict[str, Any]:
    from app.ml.registry import Registry

    settings = get_settings()
    t_start = time.monotonic()
    split: Split = load(cfg.dataset)
    train_all = split.train
    if cfg.extra_train is not None:
        extra = pd.read_parquet(cfg.extra_train)
        extra["unit"] = extra["unit"] + int(train_all["unit"].max()) + 1000
        train_all = pd.concat([train_all, extra[train_all.columns]], ignore_index=True)
    fit_raw, gate_raw = split_units(train_all, settings.gate_holdout, settings.gate_seed)
    cuts = cut_points(gate_raw, settings.gate_points_per_engine, settings.gate_seed, settings.rul_cap)
    longest = gate_raw.groupby("unit")["cycle"].max().idxmax()
    latency_engine = gate_raw[gate_raw["unit"] == longest]

    pre = Preprocessor.fit(fit_raw)
    norm = pre.normalise(fit_raw)
    target = add_rul(norm[["unit", "cycle"]], settings.rul_cap)["rul"].to_numpy(float)
    n_regimes = len(pre.centers)
    names = feature_names(pre.sensors, n_regimes)
    ref = reference(fit_raw, norm, pre.sensors, seed=cfg.seed)
    ref["thresholds"] = calibrate(ref, gate_raw, pre.normalise(gate_raw), seed=cfg.seed)
    fingerprint = data_fingerprint(train_all)
    name = f"turbofan-rul-{cfg.dataset.lower()}"
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    info = {
        "trained_at": trained_at,
        "fit_engines": int(fit_raw["unit"].nunique()),
        "gate_engines": int(gate_raw["unit"].nunique()),
    }

    reg = Registry(settings.mlflow_tracking_uri, settings.mlflow_artifact_root)
    exp_id = reg.experiment(name)
    reg.ensure_model(
        name, f"Remaining useful life for the {cfg.dataset} fleet. Aliases: champion serves, challenger runs in shadow."
    )

    # The bar: the champion re-scored on today's gate set, or the naive baseline if there is none.
    cache = Path(tempfile.mkdtemp(prefix="pdm-reg-"))
    champ_version = reg.alias(name, "champion")
    if champ_version:
        champ = reg.load(name, champ_version, cache)
        ref_metrics = score_cuts(champ, gate_raw, cuts)
        against = f"champion v{champ_version} ({champ.kind})"
    else:
        ref_metrics = naive_reference(cuts["rul_true"].to_numpy(float), settings.rul_cap)
        against = "naive baseline (predict the mean)"

    prepared = Prepared(norm, target, names, n_regimes)

    import mlflow

    results: list[dict[str, Any]] = []
    for kind in cfg.models:
        t0 = time.monotonic()
        workdir = Path(tempfile.mkdtemp(prefix=f"pdm-{kind}-"))
        bundle, params, extra_info = build(kind, pre, prepared, cfg, workdir, name=name, cap=settings.rul_cap)
        bundle.reference = ref
        params |= {
            "gate_seed": settings.gate_seed,
            "gate_points": len(cuts),
            "data_fingerprint": fingerprint,
            "trigger": cfg.trigger,
        }
        train_seconds = time.monotonic() - t0
        bundle.params = params
        m = gate_metrics(bundle, gate_raw, cuts, latency_engine)
        gate = evaluate_gate(m, ref_metrics, against=against, latency_budget_ms=settings.latency_budget_ms)
        bundle.metrics = flat_metrics(m)
        bundle.params = params
        bundle.save(workdir)

        with mlflow.start_run(experiment_id=exp_id, run_name=f"{kind}-{trained_at}") as run:
            mlflow.log_params({k: (str(v)[:500]) for k, v in params.items()})
            mlflow.log_metrics(
                flat_metrics(m)
                | {"train_seconds": train_seconds}
                | {k: float(v) for k, v in extra_info.items() if isinstance(v, int | float)}
            )
            mlflow.set_tags({"kind": kind, "dataset": cfg.dataset, "gate_passed": str(gate.passed)})
            mlflow.log_artifacts(str(workdir), artifact_path="bundle")
            mlflow.log_dict(gate.as_dict(), "gate.json")
            mlflow.log_text(model_card(bundle, m, gate, cfg, info), "model_card.md")
            if extra_info:
                mlflow.log_dict(extra_info, "training.json")
            run_id = run.info.run_id
        version = reg.register(
            name,
            run_id,
            {
                "kind": kind,
                "dataset": cfg.dataset,
                "gate_passed": str(gate.passed),
                "metrics": json.dumps({k: round(v, 4) for k, v in flat_metrics(m).items()}),
                "gate": json.dumps(gate.as_dict(), default=float),
                "trained_on": fingerprint,
                "trigger": cfg.trigger,
                "gate_against_version": champ_version or "none",
            },
        )
        results.append(
            {
                "kind": kind,
                "version": version,
                "run_id": run_id,
                "metrics": m,
                "gate": gate.as_dict(),
                "train_seconds": round(train_seconds, 1),
                **({"training": extra_info} if extra_info else {}),
            }
        )
        print(
            f"[{kind}] v{version}  rmse={m['rmse']:.2f} nasa={m['nasa_score']:.1f} "
            f"late={m['late_share']:.1%} p95={m['latency_p95_ms']:.1f}ms  gate={'PASS' if gate.passed else 'FAIL'}"
            f"  ({train_seconds:.0f}s)",
            flush=True,
        )

    best = min(results, key=lambda r: (not r["metrics"]["sane"], r["metrics"]["rmse"]))
    action = "none"
    if cfg.promote and best["gate"]["passed"]:
        reg.set_alias(name, "champion", best["version"])
        reg.tag(name, best["version"], "promoted_at", datetime.now(UTC).isoformat(timespec="seconds"))
        if reg.alias(name, "challenger") == best["version"]:
            reg.clear_alias(name, "challenger")
        action = f"promoted v{best['version']} to champion"
    else:
        reg.set_alias(name, "challenger", best["version"])
        action = f"v{best['version']} is the challenger (shadow)" + (
            "" if best["gate"]["passed"] else "; it failed the gate, so it cannot be promoted"
        )
    snap = reg.export(name, settings.models_dir)
    summary = {
        "dataset": cfg.dataset,
        "model": name,
        "trained_at": trained_at,
        "against": against,
        "reference": ref_metrics,
        "candidates": results,
        "action": action,
        "aliases": snap["aliases"],
        "seconds": round(time.monotonic() - t_start, 1),
    }
    print(f"{action}. aliases: {snap['aliases']}  ({summary['seconds']}s)", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=get_settings().dataset)
    ap.add_argument("--models", default="linear,lgbm,cnn")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--tune-minutes", type=float, default=8.0)
    ap.add_argument("--cnn-minutes", type=float, default=10.0)
    ap.add_argument("--promote", action="store_true", help="make the best candidate champion if it passes the gate")
    ap.add_argument("--extra-train", type=Path, help="parquet of extra run-to-failure engines (retraining)")
    ap.add_argument("--trigger", default="manual")
    ap.add_argument("--summary", type=Path, help="write the run summary as JSON here")
    a = ap.parse_args()
    models = tuple(m.strip() for m in a.models.split(",") if m.strip())
    bad = [m for m in models if m not in KINDS]
    if bad:
        ap.error(f"unknown model kinds {bad}; choose from {KINDS}")
    summary = run(
        Config(
            a.dataset,
            models,
            a.trials,
            promote=a.promote,
            tune_minutes=a.tune_minutes,
            cnn_minutes=a.cnn_minutes,
            extra_train=a.extra_train,
            trigger=a.trigger,
        )
    )
    if a.summary:
        a.summary.parent.mkdir(parents=True, exist_ok=True)
        a.summary.write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
