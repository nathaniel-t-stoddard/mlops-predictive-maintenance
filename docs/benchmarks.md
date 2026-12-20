# Benchmarks

Generated 2026-12-20T17:45:31+00:00 by `pdm-bench` on arm64, 11 cores, Darwin. Every number below comes from this run; rerun with `make bench`.

## Model scoring, in process

| Model | One engine, p50 | p95 | p99 | 100-engine batch | Engines/s |
|---|---|---|---|---|---|
| champion v2 (lgbm) | 3.54 ms | 4.28 ms | 4.89 ms | 0.024 s | 4147.2 |
| challenger v3 (cnn) | 1.69 ms | 1.8 ms | 1.94 ms | 0.006 s | 15687.9 |

One engine = its full history (327 cycles) to one estimate, features included.

## HTTP: POST /api/predict

Champion answers and the challenger is scored in shadow on every request; histories average 220.5 cycles.

- Sequential: p50 10.03 ms, p95 12.11 ms, p99 13.39 ms (300 requests)
- 8 concurrent clients: 116.6 requests/s (one uvicorn worker)

## Telemetry ingest

A 70-engine fleet advancing one cycle per tick (50 ticks): p50 146.63 ms, p95 197.98 ms per tick, 476.7 cycles/s. Each tick stores one cycle per engine and scores champion and challenger on it; rolled back afterwards.
