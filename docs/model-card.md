# Model card: turbofan remaining useful life (FD001 champion)

Every registered version also gets its own generated card, logged with its MLflow run (`model_card.md`).
This page describes the champion of the default demo (`turbofan-rul-fd001`).

## Intended use

Estimate how many more flight cycles a turbofan engine can fly before failure, from its sensor history, to
rank engines for shop-visit planning. A planner makes the decision; the estimate and model version are
recorded with it. Not for airworthiness decisions: the training data are simulations.

## Model

- **Kind:** LightGBM regressor on rolling features of 13 informative sensors, tuned with Optuna (25 trials,
  3-fold cross-validation grouped by engine, early stopping).
- **Target:** remaining cycles capped at 125 (piecewise-linear degradation, the common convention for
  C-MAPSS; an engine early in life is "healthy", not "300 cycles left").
- **Inputs:** an engine's full history (3 operating settings, 21 sensors per cycle). Constant and
  quantised sensors are dropped automatically at fit time.
- **Explanations:** exact per-feature SHAP values from the tree paths, shown with the estimate.

## Data

NASA C-MAPSS FD001 (Saxena et al. 2008): 100 simulated engines run to failure at one operating condition,
one fault mode (HPC degradation). 80 engines fit the model; 20 are held out for the promotion gate.

## Performance

| Where | RMSE | NASA score | Late > 10 cycles | Source |
|---|---|---|---|---|
| Promotion gate: 20 held-out engines, 5 cut points each | 14.84 | 487 | 18.2% (within 60 cycles of failure) | registry tags, v2 |
| Official FD001 test set, last cycle of 100 engines | 13.18 | 242 | 19% | `docs/eval/latest.md` |

The test-set row comes from `pdm-eval`, which refits the same pipeline on all of FD001's training engines.
p95 scoring latency for one engine's full history: 4.3 ms (`docs/benchmarks.md`).

## Limitations and risks

- **Late estimates are the dangerous error.** About one in five estimates is more than 10 cycles too
  optimistic. The planning threshold (30 cycles) leaves margin for that, and the gate refuses any
  challenger that is late more often near failure.
- **Out-of-envelope inputs.** At operating conditions outside the training range the model extrapolates.
  The monitor flags this (envelope alert) and queues retraining.
- **Sensor faults** shift features the same way degradation does. Sensor drift alerts go to a reliability
  engineer rather than into retraining.
- **One fault mode.** FD001 has only HPC degradation; other failure modes would be missed or mis-timed.
