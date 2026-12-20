from __future__ import annotations

import math

import numpy as np

from app.ml.gate import evaluate_gate, naive_reference
from app.ml.metrics import late_share, nasa_score, rmse


def test_nasa_score_punishes_late_more_than_early() -> None:
    early = nasa_score([50], [40])  # predicted 10 cycles too few
    late = nasa_score([50], [60])  # predicted 10 cycles too many
    assert math.isclose(early, math.exp(10 / 13) - 1)
    assert math.isclose(late, math.e - 1)
    assert late > early


def test_rmse_and_late_share() -> None:
    assert rmse([0, 0], [3, 4]) == math.sqrt(12.5)
    assert late_share([10, 10, 10, 10], [5, 21, 20, 40]) == 0.5


def metrics(
    rmse_: float, nasa: float = 100, late: float = 0.1, p95: float = 5, regimes: dict | None = None, sane: bool = True
) -> dict:
    return {
        "rmse": rmse_,
        "nasa_score": nasa,
        "late_share": late,
        "latency_p95_ms": p95,
        "rmse_by_regime": regimes or {},
        "sane": sane,
    }


def test_gate_passes_only_when_every_rule_holds() -> None:
    ref = metrics(15)
    assert evaluate_gate(metrics(14), ref, against="v1", latency_budget_ms=50).passed
    failing = {
        "rmse": metrics(15.5),
        "nasa_score": metrics(14, nasa=101),
        "late_share": metrics(14, late=0.2),
        "latency_p95_ms": metrics(14, p95=60),
        "sanity": metrics(14, sane=False),
    }
    for rule, cand in failing.items():
        result = evaluate_gate(cand, ref, against="v1", latency_budget_ms=50)
        assert not result.passed
        assert [c.name for c in result.checks if not c.passed] == [rule]


def test_gate_regime_rule_catches_one_bad_condition() -> None:
    ref = metrics(15, regimes={"0": 10, "1": 20})
    cand = metrics(14, regimes={"0": 11.5, "1": 15})  # better overall, 15% worse in regime 0
    result = evaluate_gate(cand, ref, against="v1", latency_budget_ms=50)
    assert not result.passed and result.as_dict()["checks"][3]["name"] == "regimes"


def test_naive_reference_predicts_the_mean() -> None:
    y = np.array([10.0, 20.0, 30.0, 200.0])
    ref = naive_reference(y, cap=125)
    assert math.isclose(ref["rmse"], rmse(y, np.full(4, (10 + 20 + 30 + 125) / 4)))
