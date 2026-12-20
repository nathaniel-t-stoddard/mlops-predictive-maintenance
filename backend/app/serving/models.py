"""The models serving runs: champion (answers) and challenger (shadow), loaded from models/<registered name>/.

Training and promotion write bundles and a registry snapshot there (`Registry.export`); this store notices a
new snapshot and swaps both models in one assignment, so a request never sees half of a promotion.

Promotion goes through MLflow when it is running (registry_mode = mlflow). The hosted demo has no MLflow
server and serves a baked snapshot read-only (registry_mode = snapshot).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import structlog

from app.core.config import Settings
from app.core.metrics import MODEL_INFO, PREDICT_SECONDS, PREDICTIONS
from app.ml.bundle import Bundle

log = structlog.get_logger("models")


class PromotionError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Loaded:
    champion: Bundle | None
    challenger: Bundle | None
    registry: dict[str, Any] = field(default_factory=dict)
    signature: float = 0.0


class ModelStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.base = settings.models_dir / settings.model_name
        self._loaded = Loaded(None, None)
        self._lock = threading.Lock()
        self._checked = 0.0

    # --- loading -------------------------------------------------------------------------------------------
    def _signature(self) -> float:
        p = self.base / "registry.json"
        return p.stat().st_mtime if p.exists() else 0.0

    def load(self) -> Loaded:
        sig = self._signature()
        registry = json.loads((self.base / "registry.json").read_text()) if sig else {}

        def one(alias: str) -> Bundle | None:
            d = self.base / alias
            if not (d / "meta.json").exists():
                return None
            b = Bundle.load(d)
            MODEL_INFO.labels(alias, b.kind).set(float(b.version) if b.version.isdigit() else 0)
            return b

        loaded = Loaded(one("champion"), one("challenger"), registry, sig)
        self._loaded = loaded
        log.info(
            "models_loaded",
            champion=loaded.champion and loaded.champion.version,
            challenger=loaded.challenger and loaded.challenger.version,
        )
        return loaded

    def current(self) -> Loaded:
        """The loaded models, reloading first if a newer registry snapshot has been written."""
        now = time.monotonic()
        if now - self._checked >= self.settings.model_reload_s:
            self._checked = now
            if self._signature() != self._loaded.signature:
                with self._lock:
                    if self._signature() != self._loaded.signature:
                        self.load()
        return self._loaded

    # --- scoring -------------------------------------------------------------------------------------------
    def score(self, raw: pd.DataFrame, *, last_only: bool, path: str) -> dict[str, pd.DataFrame]:
        """Champion and (if loaded) challenger predictions for the same rows: unit, cycle, rul, latency_ms."""
        loaded = self.current()
        out: dict[str, pd.DataFrame] = {}
        for alias, bundle in (("champion", loaded.champion), ("challenger", loaded.challenger)):
            if bundle is None:
                continue
            t0 = time.perf_counter()
            pred = bundle.predict(raw, last_only=last_only)
            elapsed = time.perf_counter() - t0
            PREDICT_SECONDS.labels(alias, path).observe(elapsed)
            PREDICTIONS.labels(alias, bundle.kind, path).inc(len(pred))
            pred["latency_ms"] = elapsed * 1000
            pred.attrs.update(version=bundle.version, kind=bundle.kind)
            out[alias] = pred
        return out

    # --- promotion -----------------------------------------------------------------------------------------
    def promote(self, version: str, actor: str) -> dict[str, Any]:
        """Make the challenger the champion, if it passed the gate against the champion that is serving now."""
        if self.settings.registry_mode != "mlflow":
            raise PromotionError(
                409,
                "This deployment serves a read-only registry snapshot (the hosted demo). "
                "Run the compose stack to promote models through MLflow.",
            )
        from app.ml.registry import Registry

        reg = Registry(self.settings.mlflow_tracking_uri, self.settings.mlflow_artifact_root)
        name = self.settings.model_name
        snap = reg.snapshot(name)
        entry = next((v for v in snap["versions"] if v["version"] == version), None)
        if entry is None:
            raise PromotionError(404, f"{name} has no version {version}")
        if snap["aliases"].get("challenger") != version:
            raise PromotionError(409, f"v{version} is not the challenger; only the challenger can be promoted")
        gate = entry.get("gate") or {}
        if not gate.get("passed"):
            raise PromotionError(409, f"v{version} failed the promotion gate")
        mv = reg.client.get_model_version(name, version)
        against = mv.tags.get("gate_against_version", "none")
        champion = snap["aliases"].get("champion") or "none"
        if against != champion:
            raise PromotionError(
                409,
                f"v{version} was gated against {'no champion' if against == 'none' else 'v' + against}"
                f", but v{champion} is serving now. Retrain or re-gate before promoting.",
            )
        reg.set_alias(name, "champion", version)
        reg.clear_alias(name, "challenger")
        now = datetime.now(UTC).isoformat(timespec="seconds")
        reg.tag(name, version, "promoted_at", now)
        reg.tag(name, version, "promoted_by", actor)
        reg.export(name, self.settings.models_dir)
        with self._lock:
            self.load()
        return {"promoted": version, "previous_champion": None if champion == "none" else champion, "at": now}
