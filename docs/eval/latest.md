# Evaluation report

Generated 2026-12-20T16:15:20+00:00 by `pdm-eval` on arm64, 11 cores, Darwin. Every number below comes from this run.

## Accuracy on the official C-MAPSS test sets

One prediction per test engine at its last recorded cycle, against the true RUL (uncapped). Models were fitted on each subset's training engines only.

| Subset | Engines | Model | RMSE | NASA score | Late > 10 cycles |
|---|---|---|---|---|---|
| FD001 | 100 | naive | 41.57 | 11291 | 40.0% |
| FD001 | 100 | linear | 17.34 | 443 | 29.0% |
| FD001 | 100 | lgbm | 13.18 | 242 | 19.0% |
| FD001 | 100 | cnn | 15.36 | 384 | 19.0% |
| FD002 | 259 | naive | 54.30 | 138229 | 40.9% |
| FD002 | 259 | linear | 28.51 | 11768 | 25.5% |
| FD002 | 259 | lgbm | 25.54 | 7131 | 17.8% |
| FD002 | 259 | cnn | 28.00 | 11353 | 17.4% |
| FD003 | 100 | naive | 41.43 | 10600 | 42.0% |
| FD003 | 100 | linear | 18.07 | 548 | 37.0% |
| FD003 | 100 | lgbm | 13.57 | 280 | 16.0% |
| FD003 | 100 | cnn | 15.84 | 577 | 18.0% |
| FD004 | 248 | naive | 55.21 | 119071 | 38.3% |
| FD004 | 248 | linear | 31.47 | 9164 | 34.3% |
| FD004 | 248 | lgbm | 27.07 | 5461 | 19.8% |
| FD004 | 248 | cnn | 27.94 | 5601 | 31.9% |

Published results on the same test sets, for context (Peng et al. 2021, Sensors 21(2):418, Tables 7-8 (https://doi.org/10.3390/s21020418)). Different papers differ in preprocessing and in how many runs they average, so read this as a range, not a leaderboard.

| Method | Subset | RMSE | NASA score |
|---|---|---|---|
| DCNN (Li, Ding & Sun 2018) | FD001 | 12.61 | 274 |
| DCNN (Li, Ding & Sun 2018) | FD003 | 12.64 | 284 |
| LSTM (Zheng et al. 2017) | FD001 | 16.14 | 338 |
| LSTM (Zheng et al. 2017) | FD003 | 16.18 | 852 |
| Random forest (as reported there) | FD001 | 17.91 | 480 |

## Drift detection (FD001, 200 windows of 20 test engines)

- Clean windows raising an alert (false alarms): **5.0%**
- Clean windows at warn or alert: 28.0%

| Injected sensor bias (training SDs, on 30% of engines) | Detected |
|---|---|
| 0.5 | 0% |
| 1 | 2% |
| 2 | 67% |
| 3 | 97% |

| Share of cycles from engines at other operating conditions | Detected |
|---|---|
| 5% | 8% |
| 10% | 100% |
| 25% | 100% |
| 50% | 100% |

## Gates

- PASS: FD001: every model beats the naive baseline (worst 17.34 vs naive 41.57)
- PASS: FD002: every model beats the naive baseline (worst 28.51 vs naive 54.30)
- PASS: FD003: every model beats the naive baseline (worst 18.07 vs naive 41.43)
- PASS: FD004: every model beats the naive baseline (worst 31.47 vs naive 55.21)
- PASS: FD001 LightGBM RMSE below 16 (13.18)
- PASS: drift false alarm rate at most 5% (5.0%)
- PASS: 3-SD sensor bias detected in at least 90% of windows (97%)
- PASS: 25% new-condition cycles detected in at least 90% of windows (100%)
