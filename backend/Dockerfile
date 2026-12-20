# syntax=docker/dockerfile:1.7
# Two images from one Dockerfile, built from the repository root:
#   serve  (default)  API, drift monitor, seeder, simulator. numpy/pandas/LightGBM/onnxruntime and the skinny
#                     MLflow client; no torch, no Optuna, no MLflow server.
#   train             adds the training stack (torch CPU, Optuna, MLflow, ONNX) for pdm-train, the retraining
#                     worker and the compose bootstrap.

FROM ghcr.io/astral-sh/uv:0.13.15 AS uv

FROM python:3.12-slim AS base
# libgomp1: LightGBM's OpenMP runtime. Upgrade picks up Debian security fixes newer than the base image.
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
 && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app && mkdir -p /app/models && chown -R app:app /app
WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1

FROM base AS build-serve
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
COPY pyproject.toml uv.lock ./
COPY backend/pyproject.toml backend/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-workspace --package pdm-api
COPY backend backend
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --package pdm-api \
 && find /app -name tests -type d -prune -exec rm -rf {} +

FROM build-serve AS build-train
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --package pdm-api --extra train

FROM base AS train
COPY --from=build-train --chown=app:app /app /app
COPY --chown=app:app docs/eval docs/eval
USER app
CMD ["pdm-retrain"]

FROM base AS serve
COPY --from=build-serve --chown=app:app /app /app
# Committed evaluation and benchmark reports, so the Evaluation page works in a deployed image.
COPY --chown=app:app docs/eval docs/eval
# Hosted demo: bake a registry snapshot in with --build-arg MODELS=models (compose mounts a volume instead).
ARG MODELS=infra/empty-models
COPY --chown=app:app ${MODELS} /app/models
# ...and the C-MAPSS files the seeder reads, with --build-arg DATA=data/public/cmapss (compose mounts them).
ARG DATA=infra/empty-data
COPY --chown=app:app ${DATA} /app/data/public/cmapss
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)" || exit 1
CMD ["uvicorn", "app.main:app", "--app-dir", "/app/backend", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
