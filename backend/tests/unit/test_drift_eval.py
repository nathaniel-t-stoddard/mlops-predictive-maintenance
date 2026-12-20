from __future__ import annotations

import numpy as np
import pandas as pd

from app.ml import drift
from app.ml.data import synthetic, synthetic_shifted
from app.ml.evaluate import cut_points
from app.ml.features import Preprocessor

KW = {"psi_warn": 0.1, "psi_alert": 0.25, "ks_alpha": 0.01, "envelope_alert": 0.05}


def setup() -> tuple[Preprocessor, pd.DataFrame, dict]:
    sp = synthetic(n_train=30, n_test=10, seed=1)
    pre = Preprocessor.fit(sp.train)
    norm = pre.normalise(sp.train)
    return pre, sp.test, drift.reference(sp.train, norm, pre.sensors)


def test_same_distribution_is_quiet() -> None:
    pre, test, ref = setup()
    rep = drift.compare(ref, test, pre.normalise(test), **KW)
    assert rep["outside_envelope"] == 0
    assert rep["max_psi"] < 0.25


def test_sensor_bias_alerts_on_that_sensor() -> None:
    pre, test, ref = setup()
    biased = test.copy()
    biased["s11"] += 0.8
    rep = drift.compare(ref, biased, pre.normalise(biased), **KW)
    assert rep["status"] == "alert" and rep["outside_envelope"] == 0
    assert rep["sensors"][0]["sensor"] == "s11"


def test_new_operating_conditions_breach_the_envelope() -> None:
    pre, _, ref = setup()
    shifted = synthetic_shifted(n=5)
    rep = drift.compare(ref, shifted, pre.normalise(shifted), **KW)
    assert rep["outside_envelope"] == 1.0 and rep["status"] == "alert"


def test_psi_is_zero_for_identical_proportions() -> None:
    assert abs(drift.psi([0.0], [0.5, 0.5], np.array([-1.0, 1.0]))) < 1e-12


def test_young_fleet_is_not_drift() -> None:
    """Engines early in life read healthier than run-to-failure training data; age matching absorbs that."""
    pre, _, ref = setup()
    sp = synthetic(n_train=30, n_test=10, seed=8)
    young = sp.train[sp.train["cycle"] <= 80]
    rep = drift.compare(ref, young, pre.normalise(young), **KW)
    assert rep["status"] != "alert", rep["sensors"][:2]


def test_cut_points_are_inside_each_life() -> None:
    sp = synthetic(n_train=10, n_test=2, seed=2)
    cuts = cut_points(sp.train, per_engine=5, seed=0, cap=125)
    life = sp.train.groupby("unit")["cycle"].max()
    assert len(cuts) == 50
    assert (cuts["cycle"] < cuts["unit"].map(life)).all()
    assert ((life[cuts["unit"]].to_numpy() - cuts["cycle"]).clip(upper=125) == cuts["rul_true"]).all()


def test_condition_key_groups_by_settings() -> None:
    import pandas as pd

    from app.ml.evaluate import condition_key

    rng = np.random.default_rng(0)
    n = 500
    jitter = pd.DataFrame(
        {"setting1": rng.normal(0, 0.002, n), "setting2": rng.normal(0, 0.0003, n), "setting3": np.full(n, 100.0)}
    )
    # single-condition data jitters around zero; -0.0 must not split it into two groups
    assert len(set(condition_key(jitter))) == 1
    other = jitter.assign(setting1=35.0 + jitter["setting1"], setting2=0.84 + jitter["setting2"])
    assert len(set(condition_key(pd.concat([jitter, other])))) == 2
