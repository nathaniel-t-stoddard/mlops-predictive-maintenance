# 5. Train the CNN in a spawned process; serve it with ONNX Runtime

Status: accepted, 2026-12-20

## Context

The first training run hung for over ten minutes. Sampling showed PyTorch stuck in an OpenMP barrier
after LightGBM had initialised its own OpenMP runtime in the same process (macOS, both libraries using
their bundled runtimes). Separately, torch is a large dependency for a serving image that only needs
inference.

## Decision

- `cnn_job.train_and_export` runs in a `spawn`-context subprocess that imports torch only inside the child.
- The trained network is exported to ONNX (opset 17, dynamic batch) and served with ONNX Runtime; the
  serve image has no torch, Optuna or MLflow server.

## Consequences

- Training is robust to the runtime clash and the serve image stays small.
- ONNX export is checked in tests by comparing ONNX Runtime output with the torch model on the same inputs.
