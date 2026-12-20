"""A small 1D CNN over the last 30 cycles of normalised sensors (training stack only: needs torch).

Exported to ONNX so serving runs it with onnxruntime and never imports torch.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from app.ml.features import CNN_WINDOW


class RulCNN(nn.Module):
    def __init__(self, n_sensors: int, cap: float, window: int = CNN_WINDOW, width: int = 32, dropout: float = 0.2):
        super().__init__()
        self.cap = cap
        self.conv = nn.Sequential(
            nn.Conv1d(n_sensors, width, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(width, width * 2, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(width * 2, width * 2, 3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(width * 2 * window, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (n, window, sensors)
        out: torch.Tensor = self.head(self.conv(x.transpose(1, 2))).squeeze(-1) * self.cap
        return out


def fit(
    x: npt.NDArray[np.float32],
    y: npt.NDArray[np.float64],
    groups: npt.NDArray[np.int64],
    *,
    cap: float,
    seed: int,
    max_epochs: int = 80,
    patience: int = 12,
    batch: int = 256,
    lr: float = 5e-4,
    max_seconds: float = 600,
) -> tuple[RulCNN, dict[str, Any]]:
    """Train with early stopping on 15% of the training engines (split by engine)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    units = np.unique(groups)
    val_units = rng.choice(units, size=max(1, round(0.15 * len(units))), replace=False)
    val = np.isin(groups, val_units)
    xt, yt = torch.from_numpy(x[~val]), torch.from_numpy(y[~val].astype(np.float32))
    xv, yv = torch.from_numpy(x[val]), torch.from_numpy(y[val].astype(np.float32))
    model = RulCNN(x.shape[2], cap)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, best_state, bad, history = float("inf"), None, 0, []
    t0 = time.monotonic()
    for epoch in range(max_epochs):  # noqa: B007 - read after the loop (epochs trained)
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), batch):
            idx = perm[i : i + batch]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(xt[idx]), yt[idx])
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(torch.sqrt(nn.functional.mse_loss(model(xv), yv)))
        history.append(round(v, 3))
        sched.step(v)
        if v < best - 1e-3:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        if bad >= patience or time.monotonic() - t0 > max_seconds:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        "epochs": epoch + 1,
        "val_rmse": best,
        "val_history": history,
        "train_seconds": round(time.monotonic() - t0, 1),
    }


def export_onnx(model: RulCNN, n_sensors: int, path: Path) -> Path:
    dummy = torch.zeros(2, CNN_WINDOW, n_sensors)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["x"],
        output_names=["rul"],
        dynamic_axes={"x": {0: "n"}, "rul": {0: "n"}},
        dynamo=False,
        opset_version=17,
    )
    return path
