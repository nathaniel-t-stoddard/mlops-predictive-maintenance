"""Re-export the serving snapshot (pdm-export): champion and challenger bundles plus registry.json, from the
MLflow registry to MODELS_DIR. Training and promotion already do this; run it after changing aliases in the
MLflow UI, or before building the hosted image (docker build --build-arg MODELS=models ...)."""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from app.core.config import get_settings
from app.ml.registry import Registry


def main() -> None:
    settings = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=settings.dataset)
    a = ap.parse_args()
    name = f"turbofan-rul-{a.dataset.lower()}"
    reg = Registry(settings.mlflow_tracking_uri, settings.mlflow_artifact_root)
    snap = reg.export(name, settings.models_dir)
    print(
        f"exported {name} to {settings.models_dir / name}: aliases {snap['aliases']}, {len(snap['versions'])} versions"
    )


if __name__ == "__main__":
    main()
