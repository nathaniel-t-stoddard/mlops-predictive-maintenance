"""The promotion gate: a candidate replaces the champion only if it is better where it matters.

Rules, all evaluated on the same held-out engines for both models:
1. Lower RMSE than the champion.
2. A NASA score no worse than the champion's (late predictions cost more than early ones).
3. No more predictions dangerously late than the champion: > 10 cycles more life than the engine has, counted
   within 60 cycles of failure, where lateness can let an engine run past its shop visit.
4. No operating condition gets more than 10% worse (conditions from the settings, so both models are grouped
   the same way; multi-condition data only).
5. Single-engine scoring p95 latency within budget.
6. Sanity: every prediction finite and within [0, cap].
With no champion yet, rules 1-4 compare against the naive baseline the gate set provides.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class Check:
    name: str
    passed: bool
    candidate: float
    reference: float | None
    detail: str


@dataclass
class GateResult:
    passed: bool
    checks: list[Check] = field(default_factory=list)
    against: str = "baseline"

    def as_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "against": self.against, "checks": [asdict(c) for c in self.checks]}


def evaluate_gate(
    cand: dict[str, Any], ref: dict[str, Any], *, against: str, latency_budget_ms: float, regime_tolerance: float = 0.10
) -> GateResult:
    checks = [
        Check("rmse", cand["rmse"] < ref["rmse"], cand["rmse"], ref["rmse"], "lower RMSE on held-out engines"),
        Check(
            "nasa_score",
            cand["nasa_score"] <= ref["nasa_score"],
            cand["nasa_score"],
            ref["nasa_score"],
            "NASA score no worse",
        ),
        Check(
            "late_share",
            cand["late_share"] <= ref["late_share"] + 1e-9,
            cand["late_share"],
            ref["late_share"],
            "no more predictions > 10 cycles late within 60 cycles of failure",
        ),
    ]
    worst = 0.0
    for r, v in cand.get("rmse_by_regime", {}).items():
        base = ref.get("rmse_by_regime", {}).get(r)
        if base:
            worst = max(worst, v / base - 1)
    # a condition the reference never saw counts as a pass for the candidate (nothing to be worse than)
    if cand.get("rmse_by_regime") and len(cand["rmse_by_regime"]) > 1:
        checks.append(
            Check(
                "regimes",
                worst <= regime_tolerance,
                worst,
                regime_tolerance,
                f"no operating condition more than {regime_tolerance:.0%} worse",
            )
        )
    checks.append(
        Check(
            "latency_p95_ms",
            cand["latency_p95_ms"] <= latency_budget_ms,
            cand["latency_p95_ms"],
            latency_budget_ms,
            "single-engine p95 within budget",
        )
    )
    checks.append(Check("sanity", bool(cand["sane"]), float(cand["sane"]), None, "predictions finite and in range"))
    return GateResult(all(c.passed for c in checks), checks, against)


def naive_reference(y_true: np.ndarray, cap: int) -> dict[str, Any]:
    """What 'predict the average' would score: the bar a first model must clear."""
    from app.ml.evaluate import LATE_HORIZON
    from app.ml.metrics import late_share, nasa_score, rmse

    guess = np.full(len(y_true), float(np.mean(np.minimum(y_true, cap))))
    return {
        "rmse": rmse(y_true, guess),
        "nasa_score": nasa_score(y_true, guess),
        "late_share": late_share(y_true, guess, horizon=LATE_HORIZON),
        "rmse_by_regime": {},
    }
