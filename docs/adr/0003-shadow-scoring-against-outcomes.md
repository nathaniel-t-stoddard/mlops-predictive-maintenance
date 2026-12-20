# 3. Score the challenger in shadow on every cycle, and judge it on engines that left service

Status: accepted, 2026-12-20

## Context

A gate on held-out data says a model *should* be better. Before it decides shop visits it should be seen
on the live fleet, with the same inputs as the champion.

## Decision

- Every ingested cycle is scored by the champion and the challenger; both predictions are stored with
  their version.
- Only the champion's estimate drives bands, alerts and planning. The challenger is visible to reliability
  and ML engineers only.
- When an engine leaves service with a known failure cycle, the shadow report scores both models on every
  cycle it flew: RMSE, RMSE in the last 60 cycles, share of dangerously late estimates, NASA score at removal.
- Promotion needs a passed gate *and* a gate run against the current champion (`gate_against_version`), so
  a challenger cannot be promoted over a champion it was never compared with.

## Consequences

- Twice the scoring cost per cycle (still a few milliseconds per engine, see benchmarks).
- Outcomes arrive slowly on a real fleet; until enough engines retire the report says how many it is based on.
