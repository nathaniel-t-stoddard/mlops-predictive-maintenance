# Agent guide: mlops-predictive-maintenance

This file is for an AI coding agent (or a new engineer) picking this repository up cold. Read it fully
before changing anything. The [README](README.md) is the product overview; this is the working manual.

## What this is, in one paragraph

A model lifecycle around one prediction: the remaining useful life (RUL, in flight cycles) of turbofan
engines from NASA's C-MAPSS simulations. `pdm-train` fits candidates (ridge, LightGBM, 1D CNN), gates
them against the current champion on held-out training engines, and registers them in MLflow with
`champion`/`challenger` aliases. The FastAPI service serves an exported snapshot of those aliases, scores
every ingested cycle with both models (the challenger in shadow), raises alerts, and exposes fleet, engine,
registry, shadow, drift and audit views to a Next.js app. A monitor computes drift; an operating-envelope
breach queues retraining, which registers a new challenger. People promote, never the system.

## Repository map

```
backend/app/
  core/        config.py (all settings, env-driven), security.py (JWT personas, telemetry token), metrics.py (Prometheus), logging.py
  db/          session.py: async engine, transaction(), audit() (hash-chained audit_log via SQL function audit_append)
  ml/          data.py (C-MAPSS loader, synthetic generator), features.py (Preprocessor + vectorised rolling features),
               bundle.py (one servable model: preprocess + predict + explain + save/load), train.py (pdm-train),
               gate.py (promotion rules), evaluate.py (cut points, gate metrics, test scoring, condition_key),
               metrics.py (RMSE, NASA score, late share), drift.py (reference, calibration, PSI/KS, envelope),
               registry.py (MLflow wrapper + snapshot export), cnn.py / cnn_job.py (torch, spawned subprocess),
               retrain_worker.py (pdm-retrain), export.py (pdm-export)
  serving/     models.py (ModelStore: loads models/, hot reload, scoring, promote()), fleet.py (ingest, alerts, fleet and engine views, shadow report)
  monitoring/  drift_job.py (run_check, request_retrain), worker.py (pdm-monitor)
  api/         routes.py (every HTTP route and request schema)
  main.py      app factory, middleware (rate limit, security headers), /health, /metrics
  seed.py      pdm-seed: loads the demo fleet through the real ingest path
  simulator.py pdm-simulate: streams cycles over HTTP (scenarios: none, sensor_bias, new_conditions)
  evals/run.py pdm-eval -> docs/eval/latest.{json,md}
  bench.py     pdm-bench -> docs/eval/bench.json, docs/benchmarks.md
backend/alembic/versions/0001_initial.py   the whole schema, roles' grants, audit triggers
backend/tests/unit, backend/tests/integration (needs Postgres; trains a throwaway synthetic registry)
frontend/      Next.js 16 App Router; pages in app/, charts in components/charts, API client lib/api.ts, types lib/types.ts
               DESIGN.md = the visual system (read before touching UI)
infra/db/init-roles.sh       creates pdm_owner / pdm_app roles and the pdm database
infra/terraform/             Cloud Run hosted demo (snapshot mode)
docs/                        architecture, ADRs, model card, runbook, security, committed eval + bench reports
```

## Commands

Everything goes through the Makefile (`make help`). The ones you will use:

| Goal | Command |
|---|---|
| Install | `make install` (uv workspace with training extras + pnpm) |
| C-MAPSS data (12 MB, not committed) | `make data-public` |
| Full stack | `make up` (compose; first start trains), `make reset`, `make logs` |
| Local dev | `make db migrate train seed`, then `make dev-api` and `make dev-web` |
| Checks | `make lint typecheck test` (or `make check`), `make e2e` with the app running |
| Measurements | `make eval` (~15-40 min on C-MAPSS), `make bench` (API must be running) |

Ports: web 3105, API 8105, Postgres 5405, MLflow 9501. Local runs without compose use a SQLite MLflow under
`.mlflow/` and export to `models/` (both git-ignored).

## Invariants: do not break these

1. **Numbers come from commands.** Every metric in README/docs comes from `make eval` or `make bench`
   and is committed in `docs/eval/` and `docs/benchmarks.md`. If you change the model, features, gate or
   drift logic, rerun them and update the README tables from the new reports. Never type a number by hand.
2. **The official test sets are read only by `pdm-eval`.** No tuning, gating or threshold-setting on them
   (ADR 0001). The gate uses 20% of training engines held out with `gate_seed`.
3. **Promotion is a human decision.** Training promotes only with `--promote` (bootstrap); retraining and
   the monitor never promote. `ModelStore.promote` requires: challenger, gate passed, and
   `gate_against_version` equal to the current champion.
4. **Sensor drift never triggers retraining**; only an operating-envelope breach does (ADR 0004).
5. **torch must never load in the same process as LightGBM.** Their OpenMP runtimes deadlock or segfault
   (macOS). The CNN trains in a `spawn` subprocess (`cnn_job.py`), imports torch only inside functions, and
   tests check for torch with `importlib.util.find_spec`, never `import` / `pytest.importorskip` (ADR 0005).
6. **Serving never needs MLflow.** The API reads `models/<name>/{champion,challenger}` + `registry.json`;
   call `Registry.export` (or `pdm-export`) after any alias change.
7. **Explanations add up.** `Bundle.explain` returns the top features, an `other` item and the `baseline`;
   their sum equals the raw estimate (tested). Keep it that way if you change it.
8. **Audit log is append-only and chained.** Write through `app.db.session.audit()` only.
9. **Feature code assumes rows sorted by (unit, cycle).** `tabular()` uses cumulative sums per engine.
10. **Secrets only via environment.** Production refuses the dev JWT secret and telemetry token.

## Conventions

- Python 3.12, ruff (line length 120) and mypy `--strict` must pass; SQL is `sqlalchemy.text` with bound
  parameters. Column lists built from module constants carry a `# noqa: S608` with that reason.
- Settings live in `core/config.py` (pydantic-settings, env var = upper-case field name).
- Frontend: TypeScript strict, Biome, TanStack Query, Tailwind v4 tokens from `app/globals.css`;
  user-facing copy is plain sentence case and says what things do. Follow `frontend/DESIGN.md`.
- Personas (demo auth): `dwhitfield` planner, `praman` reliability engineer, `tortega` ML engineer,
  `kmorgan` admin. Roles are enforced in `api/routes.py`, not in the UI.
- Commit messages: imperative summary line, body explaining why.

## Gotchas found the hard way

- **PSI false alarms.** A young fleet looks "drifted" against run-to-failure training data, and 20-engine
  windows are noisy. That is why the reference is age-matched and thresholds are calibrated per sensor
  (`drift.reference`, `drift.calibrate`). Don't revert to textbook 0.1/0.25.
- **`-0.0` vs `0.0`.** Operating settings jitter around zero; `evaluate.condition_key` adds `0.0` so
  single-condition data is not split into fake groups (this once failed the gate for no reason).
- **Late share is measured near failure** (within 60 cycles) in the gate; the eval report counts all
  test engines. Both are labelled.
- **asyncpg + `RETURNING` + executemany** does not work; batch inserts use one `unnest()` statement.
- **Integration tests** set env vars and clear `get_settings`/`get_engine` caches; asyncpg connections
  cannot cross pytest event loops, hence the per-test `engines` fixture.
- **Ignore rules are anchored.** `/models/` (exported models) once also matched `frontend/app/models/`, so
  the Models page was never committed and only CI noticed. Anchor new ignore patterns to their folder.
- **Next.js** in this repo is newer than most training data: read `frontend/AGENTS.md` and
  `node_modules/next/dist/docs/` before using an unfamiliar API.

## Current state (2026-12-20)

Done and verified locally: training, registry and gate, serving with shadow mode, drift monitor and
retraining worker, web app (Fleet, Engine, Models, Monitoring, Evaluation), 34 Python tests (83% coverage
on ml/serving/monitoring/api), 5 Vitest, 5 Playwright, eval on FD001-FD004 (8/8 gates), bench, Terraform
validated, compose images built. CI passes on GitHub (every job); keep it green.

Not done / known gaps:

- Not deployed. The hosted path is documented in `docs/runbook.md`; it needs a GCP project and Postgres.
- Multi-condition subsets (FD002/FD004) trail published results; ideas: condition-aware features,
  per-regime models, or the CNN with regime embeddings. Gate and eval will tell you if it helps.
- Drift monitor misses biases below ~2 SD with 20-engine windows (documented trade-off).
- OpenAPI-generated frontend types (`pnpm gen:api`) are not wired in; `lib/types.ts` is hand-written.

## How to verify a change

1. `make lint typecheck test-unit`
2. `make db && make test-integration` (Postgres on 5405)
3. If you touched UI: `make dev-api dev-web`, look at the page, `make e2e`
4. If you touched ML or drift: `make eval`, compare with the committed `docs/eval/latest.md`, update README
5. If you touched serving: `make bench`
