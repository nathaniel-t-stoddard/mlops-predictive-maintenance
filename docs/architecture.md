# Architecture

## Context

```mermaid
flowchart LR
  sim["Telemetry senders<br/>(simulator; a real fleet's<br/>data pipeline)"] -->|"cycles<br/>X-Telemetry-Token"| api
  planner["Maintenance planner"] --> web
  reliab["Reliability engineer"] --> web
  mle["ML engineer"] --> web
  web["Web app<br/>Next.js"] -->|"JWT, per persona"| api["API<br/>FastAPI"]
  api --> db[("Postgres<br/>cycles, predictions,<br/>alerts, audit")]
  api -->|"reads"| snap["models/<br/>serving snapshot"]
  mon["Drift monitor"] --> db
  mon -->|"queues"| rq["retrain_requests"]
  rq --> rt["Retraining worker"]
  rt -->|"log, register,<br/>alias"| mlflow["MLflow<br/>tracking + registry"]
  train["pdm-train"] --> mlflow
  mlflow -->|"export on<br/>alias change"| snap
```

## Containers (compose)

| Service | Image | What it does |
|---|---|---|
| `db` | postgres:16 | Fleet state. Two roles: `pdm_owner` (migrations) and `pdm_app` (everything else, no DDL, no audit updates). |
| `mlflow` | mlflow 3 | Tracking server and model registry, SQLite backend, artifacts proxied (`--serve-artifacts`). |
| `bootstrap` | train | One shot: migrate, train baseline then LightGBM then CNN if there is no champion, seed the fleet. |
| `api` | serve | Scoring, fleet views, promotion, drift reports, audit. Reloads models when `registry.json` changes. |
| `monitor` | serve | Drift check every 20 s: PSI/KS per sensor against the champion's reference, operating envelope. |
| `retrain` | train | Claims queued retraining requests (`FOR UPDATE SKIP LOCKED`), retrains with new failures, registers a challenger. |
| `web` | web | Next.js app. |
| `simulator` | serve (profile `sim`) | Streams the rest of each engine's recorded life, or a drift scenario. |

The serve image has no torch, Optuna or MLflow server: LightGBM, ONNX Runtime and the MLflow client only.

## Model lifecycle

```mermaid
sequenceDiagram
  participant T as pdm-train / retrain worker
  participant G as Promotion gate
  participant R as MLflow registry
  participant S as models/ snapshot
  participant A as API
  T->>T: fit preprocessor, features, candidates (Optuna CV on fit engines)
  T->>G: score each candidate on held-out engines, 5 cut points each
  G-->>T: pass/fail vs champion (RMSE, NASA, late share, conditions, p95 latency)
  T->>R: log run, register version, tags: gate, gate_against_version
  alt passed and --promote
    T->>R: alias champion
  else
    T->>R: alias challenger (shadow)
  end
  R->>S: export bundles + registry.json
  A->>S: reload on change
  Note over A: every cycle scored by champion and challenger
  A->>R: promote challenger (ML engineer, gate passed, gated against current champion)
```

## Data model

- `engines`: one row per installed engine (aircraft, position, status, last cycle, removal and failure cycles).
- `cycles`: one row per engine per flight cycle: 3 operating settings, 21 sensors. Primary key (engine, cycle)
  makes ingest idempotent.
- `predictions`: (engine, cycle, alias, version) unique; champion and challenger side by side.
- `drift_reports`, `alerts` (one open low-RUL alert per engine, enforced by a partial unique index),
  `retrain_requests` (at most one pending or running, also a partial unique index), `maintenance_actions`.
- `audit_log`: hash-chained (each row's hash covers the previous one), append-only via triggers; written
  through `audit_append()` under an advisory lock so concurrent writers keep one chain.

## Scoring path

1. `POST /api/telemetry/cycles` inserts new cycles with one `unnest()` statement (duplicates ignored).
2. For each touched engine, its full history is scored by both models; predictions for the new cycles are
   inserted in one statement.
3. Engines below the planning threshold get a low-RUL alert (idempotent).

Features are computed with cumulative sums, so one engine's full history costs one vectorised pass (about
4 ms with LightGBM, see `docs/benchmarks.md`).

## Hosted demo

Cloud Run runs the serve image with a registry snapshot and the C-MAPSS files baked in
(`REGISTRY_MODE=snapshot`): fleet views, engine detail, shadow report, drift reports and evaluation work;
promotion, retraining and the simulator are compose-only. A Cloud Run job seeds the fleet; Cloud Scheduler
runs the drift check every 15 minutes. Terraform in `infra/terraform`.
