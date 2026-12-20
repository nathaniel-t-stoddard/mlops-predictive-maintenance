# 2. MLflow registry with aliases; serving reads an exported snapshot

Status: accepted, 2026-12-20

## Context

The registry is the source of truth for which version is champion and which is challenger. Serving needs
to answer in milliseconds and keep answering when the MLflow server is down or, in the hosted demo, does
not exist.

## Decision

- Every candidate is logged as an MLflow run (params, metrics, gate result, model card, the model bundle)
  and registered as a version of `turbofan-rul-<subset>`, tagged with its gate result and the version it
  was gated against. `champion` and `challenger` are MLflow aliases.
- Whenever aliases change, `Registry.export` writes both bundles and a `registry.json` snapshot to
  `models/`. The API watches the snapshot's modification time and reloads in place.
- `REGISTRY_MODE=snapshot` serves the exported directory read-only (hosted demo: baked into the image,
  promotion refused).

## Consequences

- Serving depends on a directory, not on a network service; a registry outage freezes promotions but
  never stops predictions.
- The snapshot can lag the registry if someone edits aliases in the MLflow UI; `pdm-export` re-syncs it.
