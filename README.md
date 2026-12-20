# Predictive maintenance MLOps: turbofan remaining useful life

[![ci](https://github.com/nathaniel-t-stoddard/mlops-predictive-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/nathaniel-t-stoddard/mlops-predictive-maintenance/actions/workflows/ci.yml)

A complete model lifecycle around one prediction: **how many more flights can this engine make before it
needs a shop visit?** Telemetry streams in, two models score every flight cycle (the champion decides, the
challenger runs in shadow), a monitor watches for drift, retraining is queued when the fleet flies somewhere
the model has never seen, and nothing reaches the champion slot without passing a promotion gate.

Built on NASA's C-MAPSS turbofan simulations (public domain). The engines are simulations, not real
aircraft; tail numbers are made up.

![Fleet view: every in-service engine placed by its remaining life](docs/images/fleet.png)

## Results

All numbers come from `make eval` and `make bench` and are committed in [`docs/eval/latest.md`](docs/eval/latest.md)
and [`docs/benchmarks.md`](docs/benchmarks.md) with the date, hardware and command.

**Accuracy on the official C-MAPSS test sets** (one estimate per test engine at its last recorded cycle,
true RUL uncapped; models fitted on each subset's training engines only, test sets never used for tuning or
gating):

| Subset | Conditions | Naive (mean) | Ridge baseline | **LightGBM** | 1D CNN |
|---|---|---|---|---|---|
| FD001 | 1 | 41.57 | 17.34 | **13.18** | 15.36 |
| FD002 | 6 | 54.30 | 28.51 | **25.54** | 28.00 |
| FD003 | 1 | 41.43 | 18.07 | **13.57** | 15.84 |
| FD004 | 6 | 55.21 | 31.47 | **27.07** | 27.94 |

RMSE in cycles, lower is better. For context, published results on the same test sets as tabulated in
Peng et al. (2021, Sensors 21(2):418, Tables 7-8): a deep CNN (Li, Ding & Sun 2018) reports 12.61 on FD001
and 12.64 on FD003, an LSTM (Zheng et al. 2017) 16.14 and 16.18. LightGBM here sits between them on the
single-condition subsets. It is clearly behind the best published numbers on the multi-condition subsets.

**Drift detection**, measured on 200 monitoring windows of 20 FD001 *test* engines (the thresholds were
calibrated on held-out *training* engines):

| | Rate |
|---|---|
| False alarms on clean windows | 5.0% |
| Sensor bias of 3 training SDs on 30% of engines, detected | 97% |
| Sensor bias of 2 SDs | 67% |
| Sensor bias of 1 SD | 2% |
| 10% of cycles flown at unseen operating conditions, detected | 100% |
| 5% of cycles at unseen conditions | 8% |

**Serving** (Apple M3 Pro, one uvicorn worker):

| Path | p50 | p95 |
|---|---|---|
| Score one engine's full history (327 cycles), LightGBM champion | 3.5 ms | 4.3 ms |
| `POST /api/predict` over HTTP, champion plus shadow challenger | 10.0 ms | 12.1 ms |
| Ingest one cycle for each of 70 engines, both models, alerts | 147 ms | 198 ms |

117 requests/s with 8 concurrent clients; about 480 cycles/s through ingest.

## What it does

| | |
|---|---|
| **Fleet** | Every in-service engine on one tape by estimated remaining life, with the planning window marked. Planners schedule shop visits; the model version and estimate at decision time are recorded. |
| **Engine detail** | Estimate history cycle by cycle, against the truth for engines that have left service; sensor trends; *why this estimate* (exact SHAP values from the trees, adding up to the estimate). |
| **Models** | Champion and challenger with their gate results, the shadow report (both models scored on engines that left service), version history, promotion for ML engineers. |
| **Monitoring** | PSI per sensor against an age-matched training reference, operating-envelope share, alerts, retraining requests. |
| **Evaluation** | The committed eval and bench reports. |

Four demo personas (planner, reliability engineer, ML engineer, admin) with permissions enforced by the API.

| ![Engine detail](docs/images/engine.png) | ![Models and promotion gate](docs/images/models.png) |
|---|---|
| ![Drift monitoring](docs/images/monitoring.png) | ![Evaluation](docs/images/evaluation.png) |

## How it works

```mermaid
flowchart LR
  sim["Simulator"] -->|"cycles"| api["FastAPI"]
  web["Next.js"] --> api
  api --> db[("Postgres")]
  api -->|"reads"| snap["models/ snapshot"]
  mon["Drift monitor"] --> db
  mon -->|"envelope breach"| rt["Retraining worker"]
  rt --> mlflow["MLflow registry"]
  train["pdm-train"] --> mlflow
  mlflow -->|"export on alias change"| snap
```

- **Features.** Operating regimes are detected from the settings and each sensor is standardised per
  regime. Rolling means (5, 15 and 30 cycles), spread (15) and slopes (15, 30) are computed with cumulative
  sums, so one engine's full history costs one vectorised pass.
- **Candidates.** A ridge baseline, LightGBM tuned with Optuna (grouped cross-validation, so an engine is
  never in both training and validation), and a 1D CNN over 30-cycle windows, exported to ONNX.
- **Promotion gate** on 20% of training engines held out, 5 cut points each. The candidate must beat the
  champion on RMSE, NASA score no worse, dangerously-late estimates no more often within 60 cycles of
  failure, no operating condition more than 10% worse, and p95 latency under 50 ms. Results are tagged on
  the MLflow version, and promotion also requires that the gate ran against the champion now serving.
- **Shadow mode.** Both models score every cycle; only the champion drives decisions. When an engine
  leaves service with a known failure point, both are scored on everything it flew.
- **Drift policy.** An operating-envelope breach queues retraining automatically, since new conditions are
  something to learn. Sensor drift inside the envelope goes to a reliability engineer instead, because
  retraining on a faulty sensor would teach the model the fault.

More in [architecture](docs/architecture.md), [model card](docs/model-card.md) and the decision records:
[gating on held-out engines](docs/adr/0001-gate-on-held-out-engines.md),
[registry and serving snapshot](docs/adr/0002-registry-aliases-and-serving-snapshot.md),
[shadow scoring](docs/adr/0003-shadow-scoring-against-outcomes.md),
[drift policy and calibration](docs/adr/0004-drift-response-policy.md),
[CNN training and ONNX serving](docs/adr/0005-cnn-in-a-subprocess-served-by-onnx.md).

## Run it

Requires Docker (Colima works) and, for C-MAPSS, a one-time 12 MB download.

```bash
make data-public
```

```bash
make up
```

The first start trains and registers the baseline, LightGBM and CNN (a few minutes), then loads a 100-engine
fleet. Web on http://localhost:3105, API docs on http://localhost:8105/docs, MLflow on http://localhost:9501.

```bash
make simulate
```

```bash
make drift-demo
```

The first streams the rest of each engine's recorded life. The second brings engines from FD002, flown at
six operating conditions, into a fleet trained on one: watch the envelope alert, the queued retraining run
and the new challenger appear. `DATASET=synthetic make up` needs no download.

Local development without containers (Postgres in Docker, the rest on the host): `make install db train seed`,
then `make dev-api` and `make dev-web`. `make help` lists every target.

## Quality

- `make check`: ruff, mypy (strict), Biome, TypeScript, 34 Python tests (unit, plus integration against a
  throwaway Postgres and MLflow: ingest idempotency, shadow scoring, both drift scenarios, the retraining
  worker, promotion rules, the audit chain) with an 80% coverage floor, and Vitest.
- `make e2e`: Playwright smoke tests against the running stack.
- CI runs all of that, the eval gate on synthetic engines, image builds with a Trivy scan, the compose stack
  end to end, `terraform validate` and gitleaks.

## Deploying

`infra/terraform` deploys the API to Cloud Run with a registry snapshot and the C-MAPSS files baked into the
image, Postgres on any managed provider, a seed job and a drift check every 15 minutes. The hosted
demo is read-only: promotion, retraining and the simulator are compose-only. See the [runbook](docs/runbook.md).

## Limitations

- **Simulated engines.** C-MAPSS is a simulation with clean run-to-failure labels. Real fleets have
  maintenance resets, censored histories and far fewer failures.
- **Multi-condition accuracy.** On FD002 and FD004 the models trail published deep-learning results by a
  wide margin; per-regime normalisation alone does not close it.
- **Small biases go unnoticed.** With 20-engine windows the monitor misses biases under about 2 SDs. That is
  the trade for a 5% false alarm rate. The false alarm rate sits exactly at the gate's limit.
- **Test sets seen once.** While the feature set was being built, the test sets were looked at early on,
  before the rule in ADR 0001 existed. Nothing was tuned on them afterwards.
- **Shadow outcomes need retirements.** The shadow report only judges the challenger on engines that have
  left service.
- **Single-node services.** One API process, one SQLite-backed MLflow. Fine for a demo, not for a fleet
  operator's scale.

## Working on this repo

New to the codebase, or an AI agent picking it up? Start with [AGENTS.md](AGENTS.md): the repository map,
commands, the invariants that must not break, gotchas, current state and how to verify a change.

## License

MIT. C-MAPSS data: NASA Prognostics Center of Excellence (Saxena, Goebel, Simon & Eklund, 2008), public domain.
