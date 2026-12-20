"""A model bundle: everything serving needs to score an engine, in one directory.

    meta.json   kind, name, version, dataset, preprocessor, feature names, RUL cap, metrics, drift reference
    model.txt   LightGBM booster (kind = lgbm)
    model.onnx  1D CNN exported from PyTorch (kind = cnn)
    (linear models keep their coefficients in meta.json)

Training logs a bundle to MLflow as the model version's artifacts; serving downloads the champion's and
challenger's bundles (or reads them from disk in the hosted demo) and never imports the training stack.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from app.ml.data import RUL_CAP
from app.ml.features import CNN_WINDOW, Preprocessor, feature_names, tabular, windows


@dataclass
class Bundle:
    kind: str  # linear | lgbm | cnn
    name: str
    dataset: str
    preprocessor: Preprocessor
    cap: int = RUL_CAP
    version: str = "local"
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    reference: dict[str, Any] = field(default_factory=dict)  # drift reference distributions
    linear: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None
    _booster: Any = None
    _session: Any = None

    @property
    def n_regimes(self) -> int:
        return len(self.preprocessor.centers)

    @property
    def features(self) -> list[str]:
        return feature_names(self.preprocessor.sensors, self.n_regimes)

    # --- persistence ---------------------------------------------------------------------------------------
    def meta(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "dataset": self.dataset,
            "version": self.version,
            "cap": self.cap,
            "params": self.params,
            "metrics": self.metrics,
            "reference": self.reference,
            "linear": self.linear,
            "preprocessor": self.preprocessor.to_dict(),
        }

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "meta.json").write_text(json.dumps(self.meta(), indent=1, default=float))
        if self.kind == "lgbm" and self._booster is not None:
            self._booster.save_model(str(directory / "model.txt"))
        self.path = directory
        return directory

    @classmethod
    def load(cls, directory: Path) -> Bundle:
        meta = json.loads((directory / "meta.json").read_text())
        b = cls(
            kind=meta["kind"],
            name=meta["name"],
            dataset=meta["dataset"],
            version=str(meta.get("version", "local")),
            cap=int(meta.get("cap", RUL_CAP)),
            params=meta.get("params", {}),
            metrics=meta.get("metrics", {}),
            reference=meta.get("reference", {}),
            linear=meta.get("linear", {}),
            preprocessor=Preprocessor.from_dict(meta["preprocessor"]),
            path=directory,
        )
        if b.kind == "lgbm":
            import lightgbm as lgb

            b._booster = lgb.Booster(model_file=str(directory / "model.txt"))
        elif b.kind == "cnn":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            b._session = ort.InferenceSession(str(directory / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        return b

    # --- scoring -------------------------------------------------------------------------------------------
    def _raw(self, norm: pd.DataFrame, last_only: bool) -> tuple[npt.NDArray[np.float64], pd.DataFrame]:
        if self.kind == "cnn":
            x, idx = windows(norm, self.preprocessor.sensors, CNN_WINDOW, last_only=last_only)
            out = self._session.run(None, {"x": x})[0].reshape(-1).astype(float)
            return out, norm.iloc[idx][["unit", "cycle"]]
        feats = tabular(norm, self.preprocessor.sensors, self.n_regimes)
        if last_only:
            feats = feats.groupby("unit", sort=False).tail(1)
        keys = norm.loc[feats.index, ["unit", "cycle"]]
        x = feats[self.features].to_numpy(float)
        if self.kind == "lgbm":
            return np.asarray(self._booster.predict(x), float), keys
        coef = np.asarray(self.linear["coef"])
        mu, sd = np.asarray(self.linear["mu"]), np.asarray(self.linear["sd"])
        return ((x - mu) / sd) @ coef + float(self.linear["intercept"]), keys

    def predict(self, raw: pd.DataFrame, last_only: bool = True) -> pd.DataFrame:
        """RUL per engine (its last cycle) or per cycle, from raw sensor rows."""
        norm = self.preprocessor.normalise(raw)
        values, keys = self._raw(norm, last_only)
        out = keys.reset_index(drop=True).copy()
        out["rul"] = np.clip(values, 0, self.cap)
        return out

    def explain(self, raw: pd.DataFrame, top: int = 8) -> list[dict[str, object]]:
        """Per-feature contributions to one engine's latest prediction, plus the baseline they add to.

        LightGBM: exact SHAP values from the tree paths (pred_contrib). Linear: coefficient x standardised value.
        The CNN has no cheap faithful attribution, so it returns nothing rather than something misleading."""
        if self.kind not in ("lgbm", "linear"):
            return []
        norm = self.preprocessor.normalise(raw)
        feats = tabular(norm, self.preprocessor.sensors, self.n_regimes).groupby("unit").tail(1)
        x = feats[self.features].to_numpy(float)
        if self.kind == "lgbm":
            contrib = np.asarray(self._booster.predict(x, pred_contrib=True))[0]
            values, base = contrib[:-1], float(contrib[-1])
        else:
            z = (x[0] - np.asarray(self.linear["mu"])) / np.asarray(self.linear["sd"])
            values, base = z * np.asarray(self.linear["coef"]), float(self.linear["intercept"])
        ranked = sorted(zip(self.features, values, x[0], strict=True), key=lambda p: -abs(p[1]))
        pairs, rest = ranked[:top], ranked[top:]
        # "other" carries the remaining features' sum, so baseline + every item = the model's raw estimate exactly
        return [{"feature": f, "contribution": float(c), "value": float(v)} for f, c, v in pairs] + [
            {"feature": "other", "contribution": float(sum(c for _, c, _ in rest)), "value": float(len(rest))},
            {"feature": "baseline", "contribution": base, "value": 0.0},
        ]

    def latency_ms(self, raw_engine: pd.DataFrame, n: int = 200) -> dict[str, float]:
        """Single-engine scoring latency, p50 and p95 over n calls (the promotion gate's budget)."""
        self.predict(raw_engine)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.predict(raw_engine)
            times.append((time.perf_counter() - t0) * 1000)
        return {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95))}
