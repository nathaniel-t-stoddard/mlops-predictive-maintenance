"""Entry point for training the CNN in a spawned process.

LightGBM and torch each bring their own OpenMP runtime on macOS; used in one process they can stall each
other indefinitely. Training imports this module (no torch at import time) and runs `train_and_export` in a
fresh process, so torch only ever loads there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


def train_and_export(
    x: npt.NDArray[np.float32],
    y: npt.NDArray[np.float64],
    groups: npt.NDArray[np.int64],
    cap: float,
    seed: int,
    max_seconds: float,
    path: str,
) -> dict[str, Any]:
    import torch

    from app.ml.cnn import export_onnx, fit

    torch.set_num_threads(4)
    model, info = fit(x, y, groups, cap=cap, seed=seed, max_seconds=max_seconds)
    export_onnx(model, x.shape[2], Path(path))
    return info
