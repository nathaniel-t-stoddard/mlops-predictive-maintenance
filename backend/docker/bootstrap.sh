#!/bin/sh
# One-shot compose job (train image): migrate, train and register the first models if the registry has no
# champion yet, then load the demo fleet. Safe to re-run: every step skips work already done.
#   1. linear baseline            -> champion (gated against the naive baseline)
#   2. LightGBM (Optuna-tuned)    -> champion if it beats the baseline champion on the gate
#   3. 1D CNN                     -> challenger, scored in shadow next to the champion
set -eu
cd /app/backend
alembic upgrade head
name="turbofan-rul-$(echo "${DATASET:-FD001}" | tr '[:upper:]' '[:lower:]')"
if [ ! -f "/app/models/${name}/champion/meta.json" ]; then
  pdm-train --models linear --promote --summary /app/models/train-1.json
  pdm-train --models lgbm --promote --trials "${TRIALS:-25}" --summary /app/models/train-2.json
  pdm-train --models cnn --summary /app/models/train-3.json
fi
pdm-seed
