"""MLflow model registry, from the training side (needs mlflow).

One registered model per fleet: turbofan-rul-<dataset>. Every trained candidate becomes a version tagged with
its kind, gate-set metrics and gate result. Aliases mark what serving runs:
    champion    answers requests
    challenger  scored in shadow next to the champion; promoted only through the gate
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from app.ml.bundle import Bundle

ALIASES = ("champion", "challenger")


class Registry:
    def __init__(self, tracking_uri: str, artifact_root: str | None = None):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        if tracking_uri.startswith("sqlite:///"):
            Path(tracking_uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.tracking_uri = tracking_uri
        self.artifact_root = artifact_root if tracking_uri.startswith("sqlite") else None
        self.client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    def experiment(self, name: str) -> str:
        exp = self.client.get_experiment_by_name(name)
        if exp:
            return str(exp.experiment_id)
        location = None
        if self.artifact_root:
            Path(self.artifact_root).mkdir(parents=True, exist_ok=True)
            location = Path(self.artifact_root, name).resolve().as_uri()
        return str(self.client.create_experiment(name, artifact_location=location))

    def ensure_model(self, name: str, description: str) -> None:
        try:
            self.client.get_registered_model(name)
        except MlflowException:
            self.client.create_registered_model(name, description=description)

    def register(self, name: str, run_id: str, tags: dict[str, str]) -> str:
        run = self.client.get_run(run_id)
        mv = self.client.create_model_version(name, f"{run.info.artifact_uri}/bundle", run_id=run_id, tags=tags)
        return str(mv.version)

    def alias(self, name: str, alias: str) -> str | None:
        try:
            return str(self.client.get_model_version_by_alias(name, alias).version)
        except MlflowException:
            return None

    def set_alias(self, name: str, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(name, alias, version)

    def clear_alias(self, name: str, alias: str) -> None:
        with contextlib.suppress(MlflowException):  # already unset
            self.client.delete_registered_model_alias(name, alias)

    def tag(self, name: str, version: str, key: str, value: str) -> None:
        self.client.set_model_version_tag(name, version, key, value)

    def download(self, name: str, version: str, dst: Path) -> Path:
        mv = self.client.get_model_version(name, version)
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(mlflow.artifacts.download_artifacts(artifact_uri=mv.source, dst_path=str(dst.parent / ".dl")))
        shutil.move(str(tmp), dst)
        shutil.rmtree(dst.parent / ".dl", ignore_errors=True)
        return dst

    def load(self, name: str, version: str, cache: Path) -> Bundle:
        b = Bundle.load(self.download(name, version, cache / f"v{version}"))
        b.version = version
        return b

    def snapshot(self, name: str) -> dict[str, Any]:
        """Versions, aliases and gate results, as served by /registry when MLflow is not running (hosted demo)."""
        rm = self.client.get_registered_model(name)
        aliases = {a: self.alias(name, a) for a in ALIASES}
        versions = []
        for mv in sorted(self.client.search_model_versions(f"name='{name}'"), key=lambda m: int(m.version)):
            tags = dict(mv.tags)
            versions.append(
                {
                    "version": str(mv.version),
                    "run_id": mv.run_id,
                    "created_at": mv.creation_timestamp,
                    "kind": tags.get("kind"),
                    "stage": next((a for a, v in aliases.items() if v == str(mv.version)), None),
                    "metrics": json.loads(tags.get("metrics", "{}")),
                    "gate": json.loads(tags.get("gate", "null")),
                    "promoted_at": tags.get("promoted_at"),
                    "trained_on": tags.get("trained_on"),
                }
            )
        return {"name": name, "description": rm.description, "aliases": aliases, "versions": versions}

    def export(self, name: str, models_dir: Path) -> dict[str, Any]:
        """Copy champion and challenger bundles plus a registry snapshot to models/<dataset>/ for serving."""
        base = models_dir / name
        base.mkdir(parents=True, exist_ok=True)
        snap = self.snapshot(name)
        for alias in ALIASES:
            version = snap["aliases"][alias]
            target = base / alias
            if version is None:
                shutil.rmtree(target, ignore_errors=True)
                continue
            self.download(name, version, target)
            meta = json.loads((target / "meta.json").read_text())
            meta["version"] = version
            (target / "meta.json").write_text(json.dumps(meta, indent=1))
        (base / "registry.json").write_text(json.dumps(snap, indent=1))
        return snap
