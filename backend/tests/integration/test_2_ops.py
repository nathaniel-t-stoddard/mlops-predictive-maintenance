"""Operations: shadow scoring against outcomes, drift scenarios and the response policy, retraining, audit."""

from __future__ import annotations

import httpx
import pytest
from sqlalchemy import text

from app.core.config import get_settings
from app.simulator import simulate
from tests.integration.conftest import TELEMETRY, login

pytestmark = pytest.mark.integration


async def test_shadow_report_scores_both_models_on_outcomes(client: httpx.AsyncClient) -> None:
    rep = (await client.get("/api/shadow", headers=await login(client, "tortega"))).json()
    pair = next(p for p in rep["pairs"] if p["challenger"] == "2")
    assert pair["engines"] >= 40 and pair["outcomes"]["engines"] == 12
    for side in ("champion", "challenger"):
        assert pair["outcomes"][side]["rmse"] > 0


async def test_sensor_bias_alerts_without_retraining(client: httpx.AsyncClient, app) -> None:  # type: ignore[no-untyped-def]
    out = await simulate(
        "http://test", TELEMETRY, "sensor_bias", 0, 60, 0, seed=3, transport=httpx.ASGITransport(app=app)
    )
    assert out["cycles"] > 0
    r = await client.post("/api/drift/run", headers=await login(client, "praman"))
    rep = r.json()
    assert rep["status"] == "alert" and rep["cause"] == "sensors", rep["sensors"][:3]
    assert {"s11", "s4"} & {s["sensor"] for s in rep["sensors"] if s["status"] == "alert"}
    assert "retrain_request" not in rep
    alerts = (await client.get("/api/alerts", headers=await login(client, "praman"))).json()
    assert any(a["kind"] == "drift" for a in alerts)


async def test_new_conditions_breach_envelope_and_queue_retraining(client: httpx.AsyncClient, app) -> None:  # type: ignore[no-untyped-def]
    await simulate(
        "http://test", TELEMETRY, "new_conditions", 0, 400, 8, seed=4, transport=httpx.ASGITransport(app=app)
    )
    rep = (await client.post("/api/drift/run", headers=await login(client, "tortega"))).json()
    assert rep["cause"] == "envelope" and rep["outside_envelope"] > 0.05
    assert isinstance(rep["retrain_request"], int)
    # one active retraining at a time
    again = await client.post("/api/retrain", json={"reason": "manual"}, headers=await login(client, "tortega"))
    assert again.status_code == 409
    fleet = (await client.get("/api/fleet", headers=await login(client, "tortega"))).json()
    assert sum(e["status"] == "failed" and e["source"] == "synthetic-shifted" for e in fleet["engines"]) == 8


async def test_retraining_worker_registers_a_challenger(engines: None) -> None:
    from app.ml.retrain_worker import claim, process

    req = await claim()
    assert req is not None
    await process(req, ("linear",))
    from app.db.session import transaction

    async with transaction() as conn:
        row = (
            (await conn.execute(text("SELECT status, result FROM retrain_requests WHERE id = :i"), {"i": req["id"]}))
            .mappings()
            .one()
        )
    assert row["status"] == "done", row["result"]
    assert row["result"]["extra_engines"] == 8
    assert row["result"]["aliases"]["challenger"] == row["result"]["candidates"][0]["version"]
    snap = (get_settings().models_dir / get_settings().model_name / "registry.json").read_text()
    assert f'"challenger": "{row["result"]["candidates"][0]["version"]}"' in snap


async def test_audit_log_is_chained_and_append_only(engines: None) -> None:
    from sqlalchemy.exc import DBAPIError

    from app.db.session import transaction

    async with transaction() as conn:
        rows = (await conn.execute(text("SELECT prev_hash, hash, action FROM audit_log ORDER BY id"))).all()
    assert len(rows) > 5 and rows[0][0] == "genesis"
    assert all(rows[i][0] == rows[i - 1][1] for i in range(1, len(rows)))
    assert {"engine_outcome", "drift_alert", "retrain_requested", "retrain_done"} <= {r[2] for r in rows}
    with pytest.raises(DBAPIError):
        async with transaction() as conn:
            await conn.execute(text("UPDATE audit_log SET actor = 'x'"))
