from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.api.routes import api, auth
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.metrics import HTTP_REQUESTS
from app.db.session import dispose_engine, transaction
from app.serving.models import ModelStore

log = structlog.get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.environment != "local")
    loaded = app.state.models.load()
    log.info(
        "startup",
        dataset=settings.dataset,
        registry_mode=settings.registry_mode,
        champion=loaded.champion and loaded.champion.version,
        challenger=loaded.challenger and loaded.challenger.version,
    )
    yield
    await dispose_engine()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Predictive Maintenance API",
        version="1.0.0",
        description="Remaining-useful-life scoring for a turbofan fleet: champion/challenger serving with shadow "
        "mode, MLflow registry with a promotion gate, drift monitoring and retraining.",
        lifespan=lifespan,
    )
    app.state.models = ModelStore(settings)
    hits: dict[str, deque[float]] = defaultdict(deque)

    @app.middleware("http")
    async def observe(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        structlog.contextvars.bind_contextvars(request_id=request_id)
        if (
            request.method != "OPTIONS"
            and request.url.path.startswith("/api/")
            and not request.url.path.startswith("/api/telemetry/")
        ):
            client = request.client.host if request.client else "unknown"
            now = time.monotonic()
            window = hits[client]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= settings.rate_limit_per_minute:
                return JSONResponse({"detail": "Too many requests"}, status_code=429, headers={"retry-after": "60"})
            window.append(now)
            if len(hits) > 10_000:
                for key in [k for k, w in hits.items() if not w or now - w[-1] > 60]:
                    del hits[key]
        response = await call_next(request)
        route = request.scope.get("route")
        HTTP_REQUESTS.labels(request.method, getattr(route, "path", "unmatched"), response.status_code).inc()
        response.headers["x-request-id"] = request_id
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["referrer-policy"] = "no-referrer"
        response.headers["x-frame-options"] = "DENY"
        structlog.contextvars.clear_contextvars()
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["authorization", "content-type", "x-request-id"],
    )

    @app.exception_handler(DBAPIError)
    async def db_error(request: Request, exc: DBAPIError) -> JSONResponse:
        log.error("database_error", error=str(exc.orig)[:300])
        return JSONResponse({"detail": "Database unavailable or rejected the request"}, status_code=503)

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, object]:
        async with transaction() as conn:
            await conn.execute(text("SELECT 1"))
        loaded = app.state.models.current()
        return {
            "status": "ok",
            "champion": loaded.champion and loaded.champion.version,
            "challenger": loaded.challenger and loaded.challenger.version,
        }

    @app.get("/metrics", tags=["ops"])
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(auth)
    app.include_router(api)
    return app


app = create_app()
