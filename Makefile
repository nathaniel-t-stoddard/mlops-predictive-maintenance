# Predictive maintenance MLOps: common tasks. `make help` lists them.
SHELL := /bin/bash
.DEFAULT_GOAL := help
UV := uv run --frozen
WEB := pnpm --dir frontend
DATASET ?= FD001
OWNER_URL := postgresql+asyncpg://pdm_owner:pdm_owner@localhost:5405/pdm

.PHONY: help
help: ## List targets
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*##/ {printf "  \033[1m%-17s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# --- setup -----------------------------------------------------------------------------------------
.PHONY: install data-public
install: ## Install Python (uv workspace, with the training extra) and Node dependencies
	uv sync --all-packages --all-extras --frozen
	$(WEB) install --frozen-lockfile
data-public: ## Download NASA C-MAPSS (12 MB) into data/public/cmapss (not committed)
	$(UV) python data/fetch_public.py

# --- run -------------------------------------------------------------------------------------------
.PHONY: up down reset logs simulate drift-demo
up: ## Build and start everything with Docker Compose (first start trains the models: a few minutes)
	DATASET=$(DATASET) docker compose up --build -d
	@echo "web http://localhost:3105   api http://localhost:8105/docs   mlflow http://localhost:9501"
down: ## Stop the stack (keeps volumes)
	docker compose down
reset: ## Start from scratch: empty database, empty registry, retrain
	docker compose down -v
	$(MAKE) up
logs: ## Follow logs from the running stack
	docker compose logs -f api monitor retrain bootstrap
simulate: ## Stream telemetry for the rest of the fleet's recorded life (compose stack)
	docker compose --profile sim run --rm simulator --scenario none --interval 0.5
drift-demo: ## New routes: engines at unseen operating conditions join the fleet -> envelope alert -> retraining
	docker compose --profile sim run --rm simulator --scenario new_conditions --interval 0.2

# --- local development (Postgres in Docker, everything else on the host) ----------------------------
.PHONY: db migrate train seed dev-api dev-web monitor retrain dev-reset
db: ## Start only Postgres
	docker compose up -d db
migrate: ## Apply database migrations (as the owner role)
	cd backend && DATABASE_OWNER_URL=$(OWNER_URL) $(UV) alembic upgrade head
train: ## Train and register: baseline -> champion, LightGBM -> champion if it passes the gate, CNN -> challenger
	$(UV) pdm-train --dataset $(DATASET) --models linear --promote
	$(UV) pdm-train --dataset $(DATASET) --models lgbm --promote
	$(UV) pdm-train --dataset $(DATASET) --models cnn
seed: migrate ## Load the demo fleet through the ingest path (idempotent)
	DATASET=$(DATASET) $(UV) pdm-seed
dev-api: ## API with reload on :8105
	$(UV) uvicorn app.main:app --app-dir backend --reload --port 8105
dev-web: ## Web app with hot reload on :3105
	$(WEB) dev
monitor: ## Drift monitor loop
	$(UV) pdm-monitor
retrain: ## Retraining worker: process one queued request
	$(UV) pdm-retrain --once
dev-reset: ## Delete the local registry, exported models and database volume (asks first)
	@read -p "Delete .mlflow/, models/ and the pdm Postgres volume? [y/N] " ok; [ "$$ok" = "y" ] && \
	  rm -rf .mlflow models && docker compose down -v && docker compose up -d db

# --- quality ---------------------------------------------------------------------------------------
.PHONY: lint typecheck test test-unit test-integration test-web e2e check
lint: ## Ruff and Biome
	$(UV) ruff check .
	$(UV) ruff format --check .
	$(WEB) lint
typecheck: ## mypy (strict) and TypeScript
	$(UV) mypy
	$(WEB) typecheck
test-unit: ## Python unit tests (no database)
	$(UV) pytest -q backend/tests/unit
test-integration: db ## API, ingest, shadow, drift, promotion and retraining against a throwaway database
	$(UV) pytest -q backend/tests/integration
test-web: ## Frontend unit tests
	$(WEB) test
test: test-unit test-integration test-web ## All unit and integration tests
e2e: ## Playwright smoke tests against a running stack
	$(WEB) e2e
check: lint typecheck test ## Everything CI runs before building images

# --- measurements ----------------------------------------------------------------------------------
.PHONY: eval bench screenshots secrets
eval: ## Accuracy on the official test sets + drift detection -> docs/eval/latest.{json,md} (30-40 min on C-MAPSS)
	$(UV) pdm-eval
bench: ## Scoring latency, HTTP and ingest throughput against the running API -> docs/benchmarks.md
	$(UV) pdm-bench
screenshots: ## Capture README screenshots from the running web app
	node frontend/scripts/screenshots.mjs
secrets: ## Scan the repository for committed secrets
	gitleaks detect --no-banner --redact
