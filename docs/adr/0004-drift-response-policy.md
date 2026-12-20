# 4. Two kinds of drift, two responses; thresholds calibrated on held-out windows

Status: accepted, 2026-12-20

## Context

Textbook PSI thresholds (0.1 warn, 0.25 alert) fired on a perfectly normal fleet, for two reasons found
while building this:

1. **Life stage.** A fleet early in life has different sensor distributions from the run-to-failure
   training data. Every degradation sensor looked shifted by about a third of a standard deviation.
2. **Engine clustering.** A monitoring window holds a few dozen engines, not thousands of independent
   rows, so sampling noise alone pushed PSI past 0.4.

And retraining is the wrong answer to some drift: a biased sensor would teach the model the fault.

## Decision

- **Age-matched reference.** The training reference is reweighted to the window's mix of cycles flown
  before comparing.
- **Calibrated thresholds.** At training time, 200 no-drift windows of 20 held-out engines are scored; the
  95th/99th percentile PSI and KS per sensor become warn/alert, never below the textbook values.
- **Operating envelope check.** The share of cycles flown outside the training settings range (alert at 5%).
- **Response.** Envelope breach: alert and queue a retraining run automatically (new conditions are
  something to learn). Sensor drift inside the envelope: alert a reliability engineer, no retraining
  (likely a sensor or a real fleet change, a person decides).

## Consequences

- `make eval` measures the policy on test engines it was not calibrated on: false alarm rate, and
  detection rate by bias size and by share of new-condition cycles. Small biases (1 SD on 30% of engines)
  are mostly missed; that is the price of a low false alarm rate on 20-engine windows.
- Retraining adds the failed engines seen in service to the training data and registers the result as a
  challenger; it never promotes on its own.
