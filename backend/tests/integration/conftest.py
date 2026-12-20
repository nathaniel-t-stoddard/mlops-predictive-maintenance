"""Integration fixtures: a throwaway Postgres database with the real schema and roles, a throwaway MLflow
registry trained on synthetic engines (baseline champion, LightGBM challenger), and the demo fleet loaded
through the real ingest path.

Requires Postgres (`docker compose up -d db`); tests are skipped when it is unreachable.
`TEST_DATABASE_ADMIN_URL` is a superuser connection used only to create and drop `pdm_test`; the roles come
from infra/db/init-roles.sh.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

ADMIN_URL = os.environ.get("TEST_DATABASE_ADMIN_URL", "postgresql+asyncpg://postgres:postgres@localhost:5405/postgres")
TEST_DB = "pdm_test"
HOST = ADMIN_URL.split("@", 1)[1].rsplit("/", 1)[0]
OWNER_PW = os.environ.get("PDM_OWNER_PASSWORD", "pdm_owner")
APP_PW = os.environ.get("PDM_APP_PASSWORD", "pdm_app")
TELEMETRY = "test-telemetry-token-0123456789"


async def _recreate_db() -> bool:
    engine = create_async_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            roles = {r[0] for r in await conn.execute(text("SELECT rolname FROM pg_roles WHERE rolname LIKE 'pdm_%'"))}
            if not {"pdm_owner", "pdm_app"} <= roles:
                pytest.fail("Database roles missing: run infra/db/init-roles.sh against this server")
            await conn.execute(text(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)"))
            await conn.execute(text(f"CREATE DATABASE {TEST_DB} OWNER pdm_owner"))
        db = create_async_engine(ADMIN_URL.rsplit("/", 1)[0] + f"/{TEST_DB}", isolation_level="AUTOCOMMIT")
        async with db.connect() as conn:
            for stmt in (
                f"REVOKE ALL ON DATABASE {TEST_DB} FROM PUBLIC",
                f"GRANT CONNECT ON DATABASE {TEST_DB} TO pdm_owner, pdm_app",
                "REVOKE CREATE ON SCHEMA public FROM PUBLIC",
                "ALTER SCHEMA public OWNER TO pdm_owner",
            ):
                await conn.execute(text(stmt))
        await db.dispose()
        return True
    except OSError:
        return False
    finally:
        await engine.dispose()


def clear_caches() -> None:
    from app.core.config import get_settings
    from app.db.session import get_engine

    get_settings.cache_clear()
    get_engine.cache_clear()


@pytest.fixture(scope="session")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not asyncio.run(_recreate_db()):
        pytest.skip("Postgres not reachable; run `docker compose up -d db`")
    tmp = tmp_path_factory.mktemp("pdm")
    os.environ.update(
        DATABASE_URL=f"postgresql+asyncpg://pdm_app:{APP_PW}@{HOST}/{TEST_DB}",
        DATABASE_OWNER_URL=f"postgresql+asyncpg://pdm_owner:{OWNER_PW}@{HOST}/{TEST_DB}",
        MLFLOW_TRACKING_URI=f"sqlite:///{tmp / 'mlflow.db'}",
        MLFLOW_ARTIFACT_ROOT=str(tmp / "artifacts"),
        MODELS_DIR=str(tmp / "models"),
        REPORTS_DIR=str(tmp / "reports"),
        DATASET="synthetic",
        TELEMETRY_TOKEN=TELEMETRY,
        RATE_LIMIT_PER_MINUTE="100000",
        MODEL_RELOAD_S="0",
        # The simulator runs out of synthetic engines after ~600 cycles; a window that size keeps a scenario's
        # cycles from being diluted by the seeded history (the demo default is 2000).
        DRIFT_WINDOW_CYCLES="600",
        ENVIRONMENT="test",
    )
    clear_caches()
    from app.ml.train import Config, run

    run(Config("synthetic", ("linear",), promote=True))
    run(Config("synthetic", ("lgbm",), trials=3, tune_minutes=0.5))
    backend = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=backend, check=True, capture_output=True)

    async def load() -> None:
        from app.db.session import dispose_engine
        from app.seed import seed

        try:
            await seed()
        finally:
            await dispose_engine()

    asyncio.run(load())
    clear_caches()
    return tmp


@pytest.fixture
async def engines(stack: Path) -> AsyncIterator[None]:
    """Fresh database engines per test: asyncpg connections can't cross the event loops pytest creates."""
    from app.db.session import dispose_engine

    clear_caches()
    yield
    await dispose_engine()
    clear_caches()


@pytest.fixture
async def app(engines: None):  # type: ignore[no-untyped-def]
    from app.main import create_app

    application = create_app()
    application.state.models.load()
    return application


@pytest.fixture
async def client(app) -> AsyncIterator[httpx.AsyncClient]:  # type: ignore[no-untyped-def]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def login(client: httpx.AsyncClient, username: str) -> dict[str, str]:
    r = await client.post("/api/auth/token", json={"username": username})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}
