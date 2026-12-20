"""API behaviour on the seeded synthetic fleet: auth, fleet views, scoring, ingest, maintenance roles."""

from __future__ import annotations

import httpx
import pytest
from sqlalchemy import text

from app.ml.data import SENSORS, synthetic
from tests.integration.conftest import TELEMETRY, login

pytestmark = pytest.mark.integration


async def test_health_and_auth(client: httpx.AsyncClient) -> None:
    h = (await client.get("/health")).json()
    assert h["status"] == "ok" and h["champion"] == "1" and h["challenger"] == "2"
    assert (await client.get("/api/fleet")).status_code == 401
    assert (await client.get("/api/fleet", headers={"Authorization": "Bearer nope"})).status_code == 401
    assert (await client.get("/api/telemetry/engines")).status_code == 401
    bad = await client.get("/api/telemetry/engines", headers={"x-telemetry-token": "wrong-token-of-some-length"})
    assert bad.status_code == 401
    # a person's token is not a telemetry credential
    assert (await client.get("/api/telemetry/engines", headers=await login(client, "kmorgan"))).status_code == 401


async def test_seeded_fleet(client: httpx.AsyncClient) -> None:
    fleet = (await client.get("/api/fleet", headers=await login(client, "dwhitfield"))).json()
    assert len(fleet["engines"]) == 40 and fleet["retired"] == 12 and fleet["in_service"] == 28
    active = [e for e in fleet["engines"] if e["status"] == "in_service"]
    assert all(e["rul"] is not None and e["challenger_rul"] is not None for e in active)
    assert all(0 <= e["rul"] <= 125 for e in active)
    assert sum(fleet["counts"].values()) == 28


async def test_engine_detail_has_both_models_and_an_explanation(client: httpx.AsyncClient) -> None:
    h = await login(client, "praman")
    fleet = (await client.get("/api/fleet", headers=h)).json()
    eid = next(e["id"] for e in fleet["engines"] if e["status"] == "removed")
    d = (await client.get(f"/api/engines/{eid}", headers=h)).json()
    cycles = len(d["history"]["cycle"])
    assert {p["alias"] for p in d["predictions"]} == {"champion", "challenger"}
    assert sum(p["alias"] == "champion" for p in d["predictions"]) == cycles  # every cycle scored
    assert d["truth"] is not None and len(d["truth"]) == cycles
    assert d["explained_by"] == "linear" and d["explanation"][-1]["feature"] == "baseline"
    assert (await client.get("/api/engines/ESN-00000", headers=h)).status_code == 404


async def test_predict_hides_the_shadow_from_non_ml_roles(client: httpx.AsyncClient) -> None:
    eng = synthetic(n_train=1, n_test=1, seed=5).train
    body = {
        "engines": [
            {
                "engine_id": "x",
                "readings": [
                    {
                        "cycle": int(r["cycle"]),
                        "setting1": r["setting1"],
                        "setting2": r["setting2"],
                        "setting3": r["setting3"],
                        "sensors": [float(r[s]) for s in SENSORS],
                    }
                    for r in eng.to_dict("records")
                ],
            }
        ]
    }
    planner = (await client.post("/api/predict", json=body, headers=await login(client, "dwhitfield"))).json()
    ml = (await client.post("/api/predict", json=body, headers=await login(client, "tortega"))).json()
    assert "shadow" not in planner and ml["shadow"]["version"] == "2"
    assert planner["predictions"][0]["cycle"] == len(eng)
    assert planner["predictions"][0]["rul"] == ml["predictions"][0]["rul"]
    bad = {
        "engines": [
            {
                "engine_id": "x",
                "readings": [{"cycle": 1, "setting1": 0, "setting2": 0, "setting3": 100, "sensors": [1.0] * 20}],
            }
        ]
    }
    assert (await client.post("/api/predict", json=bad, headers=await login(client, "tortega"))).status_code == 422


async def test_ingest_is_idempotent(client: httpx.AsyncClient) -> None:
    eng = synthetic(n_train=1, n_test=1, seed=6).train.head(40)
    batch = {
        "engines": [
            {
                "engine_id": "ESN-95001",
                "source": "synthetic",
                "unit": 5001,
                "readings": [
                    {
                        "cycle": int(r["cycle"]),
                        "setting1": r["setting1"],
                        "setting2": r["setting2"],
                        "setting3": r["setting3"],
                        "sensors": [float(r[s]) for s in SENSORS],
                    }
                    for r in eng.to_dict("records")
                ],
            }
        ]
    }
    h = {"x-telemetry-token": TELEMETRY}
    first = (await client.post("/api/telemetry/cycles", json=batch, headers=h)).json()
    again = (await client.post("/api/telemetry/cycles", json=batch, headers=h)).json()
    assert first["inserted"] == 40 and again["inserted"] == 0
    from app.db.session import transaction

    async with transaction() as conn:
        n = (await conn.execute(text("SELECT count(*) FROM predictions WHERE engine_id = 'ESN-95001'"))).scalar_one()
    assert n == 80  # 40 cycles x champion + challenger, once


async def test_only_planners_schedule_shop_visits(client: httpx.AsyncClient) -> None:
    planner, reliability = await login(client, "dwhitfield"), await login(client, "praman")
    fleet = (await client.get("/api/fleet", headers=planner)).json()
    e = min((x for x in fleet["engines"] if x["status"] == "in_service"), key=lambda x: x["rul"])
    url = f"/api/engines/{e['id']}/maintenance"
    body = {"action": "schedule", "planned_cycle": e["last_cycle"] + 5, "note": "borescope findings"}
    assert (await client.post(url, json=body, headers=reliability)).status_code == 403
    assert (await client.post(url, json={**body, "planned_cycle": 1}, headers=planner)).status_code == 422
    assert (await client.post(url, json=body, headers=planner)).json()["status"] == "maintenance_scheduled"
    assert (await client.post(url, json=body, headers=planner)).status_code == 409
    d = (await client.get(f"/api/engines/{e['id']}", headers=planner)).json()
    assert d["actions"][0]["rul_at_decision"] == pytest.approx(e["rul"], abs=0.1)
    assert d["actions"][0]["model_version"] == "1"
    assert (await client.post(url, json={"action": "cancel"}, headers=planner)).json()["status"] == "in_service"


async def test_promotion_rules(client: httpx.AsyncClient, app) -> None:  # type: ignore[no-untyped-def]
    ml, planner = await login(client, "tortega"), await login(client, "dwhitfield")
    assert (await client.post("/api/registry/promote", json={"version": "2"}, headers=planner)).status_code == 403
    r = await client.post("/api/registry/promote", json={"version": "1"}, headers=ml)
    assert r.status_code == 409 and "not the challenger" in r.json()["detail"]
    reg = (await client.get("/api/registry", headers=ml)).json()
    v2 = next(v for v in reg["versions"] if v["version"] == "2")
    r = await client.post("/api/registry/promote", json={"version": "2"}, headers=ml)
    if v2["gate"]["passed"]:
        assert r.status_code == 200, r.text
        assert app.state.models.current().champion.version == "2"
        assert app.state.models.current().challenger is None
    else:
        assert r.status_code == 409 and "failed the promotion gate" in r.json()["detail"]
