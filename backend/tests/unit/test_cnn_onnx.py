"""The served CNN (ONNX Runtime) must give the same answers as the trained torch network.

Runs in a spawned process, as training does: torch and LightGBM's OpenMP runtimes can stall each other when
both are loaded in one process (ADR 0005)."""

from __future__ import annotations

import importlib.util
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

# find_spec, not importorskip: importing torch here would load its OpenMP runtime into the test process,
# which is exactly the clash with LightGBM this test's subprocess avoids.
pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")


def export_and_compare(path: str) -> float:
    import numpy as np
    import onnxruntime as ort
    import torch

    from app.ml.cnn import CNN_WINDOW, RulCNN, export_onnx

    torch.manual_seed(0)
    model = RulCNN(n_sensors=13, cap=125.0).eval()
    export_onnx(model, 13, Path(path))
    x = np.random.default_rng(0).normal(size=(7, CNN_WINDOW, 13)).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy().reshape(-1)
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(["rul"], {"x": x})[0].reshape(-1)
    return float(np.max(np.abs(expected - got)))


def test_onnx_matches_torch(tmp_path: Path) -> None:
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        diff = pool.submit(export_and_compare, str(tmp_path / "m.onnx")).result(timeout=120)
    assert diff < 1e-3
