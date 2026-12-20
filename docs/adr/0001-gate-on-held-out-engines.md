# 1. Gate on held-out training engines; keep the official test sets for the report

Status: accepted, 2026-12-20

## Context

C-MAPSS ships a training set (engines run to failure) and a test set (histories cut short, with the true
remaining life in a separate file). Most published work tunes and reports on the test set, which makes its
numbers optimistic. A promotion gate that looks at the test set would leak it into every model decision.

## Decision

- 20% of training engines (fixed seed) are held out per subset. Each held-out engine is scored at 5
  random cut points, so the gate sees early, middle and late life, the way the fleet does.
- Optuna tunes LightGBM with grouped cross-validation on the remaining engines only (an engine never
  appears in both a training and a validation fold).
- The official test sets are read by exactly one command, `pdm-eval`, which refits each subset from its
  training engines and scores the official way (last cycle, true RUL uncapped).

## Consequences

- Gate numbers and report numbers differ (the gate's cut points include very late life, where errors are
  small). Both are reported and labelled.
- Disclosed: while building the feature set the test sets were looked at once, early on, before this rule
  was in place. Nothing was tuned on them afterwards.
