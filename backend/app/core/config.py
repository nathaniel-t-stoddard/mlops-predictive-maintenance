from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]
DEV_JWT_SECRET = "dev-only-change-me-0123456789abcdef"  # noqa: S105 - documented local-only default


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: Literal["local", "test", "demo", "production"] = "local"
    database_url: str = "postgresql+asyncpg://pdm_app:pdm_app@localhost:5405/pdm"
    database_owner_url: str = "postgresql+asyncpg://pdm_owner:pdm_owner@localhost:5405/pdm"
    jwt_secret: SecretStr = SecretStr(DEV_JWT_SECRET)
    jwt_ttl_minutes: int = 240
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3105"])

    # Registry: MLflow is the source of truth; models/ holds the bundles serving loads (synced by pdm-export,
    # baked into the image for the hosted demo).
    mlflow_tracking_uri: str = f"sqlite:///{REPO_ROOT / '.mlflow/mlflow.db'}"
    mlflow_artifact_root: str = str(REPO_ROOT / ".mlflow/artifacts")
    mlflow_ui_url: str = "http://localhost:9501"
    models_dir: Path = REPO_ROOT / "models"
    dataset: str = "FD001"  # the fleet this deployment serves
    rul_cap: int = 125

    # Promotion gate
    gate_holdout: float = 0.2
    gate_seed: int = 20261220
    gate_points_per_engine: int = 5
    latency_budget_ms: float = 50.0

    # Monitoring
    drift_window_cycles: int = 2000  # most recent cycles compared with the training reference
    psi_alert: float = 0.25
    psi_warn: float = 0.10
    ks_alpha: float = 0.01
    envelope_alert: float = 0.05  # share of cycles outside the training operating envelope
    monitor_interval_s: float = 30.0
    maintenance_threshold: int = 30  # cycles: schedule maintenance below this

    registry_mode: Literal["mlflow", "snapshot"] = "mlflow"  # snapshot: read-only, from models/ (hosted demo)
    telemetry_token: SecretStr = SecretStr("dev-telemetry-token-change-me-0123")
    auto_retrain: bool = True
    model_reload_s: float = 5.0

    reports_dir: Path = REPO_ROOT / "docs/eval"
    rate_limit_per_minute: int = 1200
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check(self) -> Settings:
        if len(self.jwt_secret.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET must be at least 32 characters")
        if len(self.telemetry_token.get_secret_value()) < 24:
            raise ValueError("TELEMETRY_TOKEN must be at least 24 characters")
        if self.environment == "production" and (
            self.jwt_secret.get_secret_value() == DEV_JWT_SECRET
            or self.telemetry_token.get_secret_value().startswith("dev-")
        ):
            raise ValueError("JWT_SECRET and TELEMETRY_TOKEN must be set to private values in production")
        return self

    @property
    def model_name(self) -> str:
        return f"turbofan-rul-{self.dataset.lower()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
