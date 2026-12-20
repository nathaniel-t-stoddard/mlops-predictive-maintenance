"""HTTP API. Auth: persona bearer tokens for people, a telemetry token for the engine data feed."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text

from app.core.config import Settings, get_settings
from app.core.security import PERSONAS, CurrentUser, Telemetry, issue_token, require
from app.db.session import audit, transaction
from app.ml.data import COLUMNS, SENSORS
from app.monitoring.drift_job import request_retrain, run_check
from app.serving import fleet as fleet_svc
from app.serving.models import ModelStore, PromotionError

auth = APIRouter(prefix="/api/auth", tags=["auth"])
api = APIRouter(prefix="/api", tags=["fleet"])
SettingsDep = Annotated[Settings, Depends(get_settings)]

MAX_BATCH_CYCLES = 20_000
MAX_ENGINE_CYCLES = 2_000


def store_of(request: Request) -> ModelStore:
    return request.app.state.models  # type: ignore[no-any-return]


Store = Annotated[ModelStore, Depends(store_of)]


# --- schemas ---------------------------------------------------------------------------------------------
class Reading(BaseModel):
    cycle: int = Field(ge=1, le=100_000)
    setting1: float
    setting2: float
    setting3: float
    sensors: list[float] = Field(min_length=21, max_length=21, description="s1..s21 in C-MAPSS order")

    @field_validator("sensors")
    @classmethod
    def finite(cls, v: list[float]) -> list[float]:
        if any(x != x or x in (float("inf"), float("-inf")) for x in v):
            raise ValueError("sensor values must be finite")
        return v


class EngineCycles(BaseModel):
    engine_id: str = Field(pattern=r"^ESN-\d{5}$")
    source: str = Field(pattern=r"^(FD00[1-4]|synthetic|synthetic-shifted)$")
    unit: int = Field(ge=1, le=9999)
    readings: list[Reading] = Field(min_length=1, max_length=MAX_ENGINE_CYCLES)


class IngestBatch(BaseModel):
    engines: list[EngineCycles] = Field(min_length=1, max_length=500)


class EngineHistory(BaseModel):
    engine_id: str = Field(min_length=1, max_length=64)
    readings: list[Reading] = Field(min_length=1, max_length=MAX_ENGINE_CYCLES)


class PredictRequest(BaseModel):
    engines: list[EngineHistory] = Field(min_length=1, max_length=500)


class Outcome(BaseModel):
    removed_cycle: int = Field(ge=1)
    failure_cycle: int | None = Field(default=None, ge=1)


class MaintenanceIn(BaseModel):
    action: str = Field(pattern=r"^(schedule|cancel)$")
    planned_cycle: int | None = Field(default=None, ge=1)
    note: str = Field(default="", max_length=500)


class PromoteIn(BaseModel):
    version: str = Field(pattern=r"^\d{1,6}$")


class RetrainIn(BaseModel):
    reason: str = Field(min_length=3, max_length=300)


def _rows(engines: list[EngineCycles]) -> list[dict[str, Any]]:
    rows = []
    for e in engines:
        for r in e.readings:
            row: dict[str, Any] = {
                "engine_id": e.engine_id,
                "source": e.source,
                "unit": e.unit,
                "cycle": r.cycle,
                "setting1": r.setting1,
                "setting2": r.setting2,
                "setting3": r.setting3,
            }
            row.update(zip(SENSORS, r.sensors, strict=True))
            rows.append(row)
    return rows


def _frame(engines: list[EngineHistory]) -> pd.DataFrame:
    recs = []
    for i, e in enumerate(engines, start=1):
        for r in e.readings:
            recs.append([i, r.cycle, r.setting1, r.setting2, r.setting3, *r.sensors])
    return pd.DataFrame(recs, columns=COLUMNS)


# --- auth ------------------------------------------------------------------------------------------------
@auth.get("/personas")
async def personas() -> list[dict[str, Any]]:
    return [p.model_dump() for p in PERSONAS.values()]


class TokenIn(BaseModel):
    username: str


@auth.post("/token")
async def token(body: TokenIn, settings: SettingsDep) -> dict[str, Any]:
    """Demo sign-in: pick a persona. A real deployment puts an identity provider here (docs/security.md)."""
    user = PERSONAS.get(body.username)
    if user is None:
        raise HTTPException(404, "Unknown persona")
    return {"access_token": issue_token(user, settings), "token_type": "bearer", "user": user.model_dump()}


@api.get("/me")
async def me(user: CurrentUser) -> dict[str, Any]:
    return user.model_dump()


# --- telemetry -------------------------------------------------------------------------------------------
@api.post("/telemetry/cycles", tags=["telemetry"])
async def ingest(body: IngestBatch, _: Telemetry, store: Store, settings: SettingsDep) -> dict[str, Any]:
    rows = _rows(body.engines)
    if len(rows) > MAX_BATCH_CYCLES:
        raise HTTPException(413, f"At most {MAX_BATCH_CYCLES} cycles per batch")
    if store.current().champion is None:
        raise HTTPException(503, "No champion model is loaded: train and promote one first (make train)")
    async with transaction() as conn:
        return await fleet_svc.ingest(conn, rows, store, settings)


@api.get("/telemetry/engines", tags=["telemetry"])
async def telemetry_engines(_: Telemetry) -> list[dict[str, Any]]:
    async with transaction() as conn:
        rows = (
            (await conn.execute(text("SELECT id, source, source_unit, status, last_cycle FROM engines ORDER BY id")))
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


@api.post("/telemetry/engines/{engine_id}/outcome", tags=["telemetry"])
async def outcome(engine_id: str, body: Outcome, _: Telemetry) -> dict[str, Any]:
    async with transaction() as conn:
        try:
            return await fleet_svc.record_outcome(conn, engine_id, body.removed_cycle, body.failure_cycle, "telemetry")
        except KeyError as exc:
            raise HTTPException(404, "Unknown engine") from exc


# --- scoring (stateless) ---------------------------------------------------------------------------------
@api.post("/predict", tags=["scoring"])
async def predict(body: PredictRequest, user: CurrentUser, store: Store) -> dict[str, Any]:
    """Score engine histories sent in the request (nothing stored). Champion answers; the challenger is
    scored in shadow and returned only to ML engineers."""
    raw = _frame(body.engines)
    if len(raw) > MAX_BATCH_CYCLES:
        raise HTTPException(413, f"At most {MAX_BATCH_CYCLES} cycles per request")
    scores = store.score(raw, last_only=True, path="predict")
    if "champion" not in scores:
        raise HTTPException(503, "No champion model is loaded")
    champ = scores["champion"]
    out: dict[str, Any] = {
        "model": {"version": champ.attrs["version"], "kind": champ.attrs["kind"]},
        "predictions": [
            {"engine_id": body.engines[int(u) - 1].engine_id, "cycle": int(c), "rul": round(float(r), 2)}
            for u, c, r in zip(champ["unit"], champ["cycle"], champ["rul"], strict=True)
        ],
        "latency_ms": round(float(champ["latency_ms"].iloc[0]), 2),
    }
    if "challenger" in scores and user.has("ml_engineer"):
        ch = scores["challenger"]
        out["shadow"] = {
            "version": ch.attrs["version"],
            "kind": ch.attrs["kind"],
            "rul": [round(float(r), 2) for r in ch["rul"]],
        }
    return out


# --- fleet views -----------------------------------------------------------------------------------------
@api.get("/fleet")
async def get_fleet(user: CurrentUser, settings: SettingsDep) -> dict[str, Any]:
    async with transaction() as conn:
        return await fleet_svc.fleet(conn, settings)


@api.get("/engines/{engine_id}")
async def get_engine(engine_id: str, user: CurrentUser, store: Store, settings: SettingsDep) -> dict[str, Any]:
    async with transaction() as conn:
        detail = await fleet_svc.engine_detail(conn, engine_id, store, settings)
    if detail is None:
        raise HTTPException(404, "Unknown engine")
    return detail


@api.post("/engines/{engine_id}/maintenance")
async def maintenance(engine_id: str, body: MaintenanceIn, user: CurrentUser, store: Store) -> dict[str, Any]:
    require(user, "planner")
    async with transaction() as conn:
        e = (
            (
                await conn.execute(
                    text("SELECT status, last_cycle FROM engines WHERE id = :e FOR UPDATE"), {"e": engine_id}
                )
            )
            .mappings()
            .first()
        )
        if e is None:
            raise HTTPException(404, "Unknown engine")
        if body.action == "schedule" and e["status"] != "in_service":
            raise HTTPException(409, f"Engine is {e['status'].replace('_', ' ')}")
        if body.action == "cancel" and e["status"] != "maintenance_scheduled":
            raise HTTPException(409, "No maintenance is scheduled for this engine")
        if body.action == "schedule" and body.planned_cycle is not None and body.planned_cycle <= e["last_cycle"]:
            raise HTTPException(422, "Planned cycle must be after the engine's latest cycle")
        latest = (
            (
                await conn.execute(
                    text(
                        "SELECT rul, model_version FROM predictions WHERE engine_id = :e AND alias = 'champion' "
                        "ORDER BY cycle DESC LIMIT 1"
                    ),
                    {"e": engine_id},
                )
            )
            .mappings()
            .first()
        )
        status = "maintenance_scheduled" if body.action == "schedule" else "in_service"
        await conn.execute(
            text("UPDATE engines SET status = :s, updated_at = now() WHERE id = :e"), {"s": status, "e": engine_id}
        )
        await conn.execute(
            text(
                "INSERT INTO maintenance_actions (engine_id, action, planned_cycle, note, rul_at_decision, "
                "model_version, "
                "actor) VALUES (:e, :a, :p, :n, :r, :v, :u)"
            ),
            {
                "e": engine_id,
                "a": body.action,
                "p": body.planned_cycle,
                "n": body.note,
                "r": latest["rul"] if latest else None,
                "v": latest["model_version"] if latest else None,
                "u": user.username,
            },
        )
        if body.action == "schedule":
            await conn.execute(
                text(
                    "UPDATE alerts SET acknowledged_by = :u, acknowledged_at = now() "
                    "WHERE engine_id = :e AND kind = 'low_rul' AND acknowledged_at IS NULL"
                ),
                {"u": user.username, "e": engine_id},
            )
        await audit(conn, user.username, f"maintenance_{body.action}", engine_id, body.model_dump())
    return {"engine_id": engine_id, "status": status}


@api.get("/alerts")
async def alerts(user: CurrentUser, open_only: bool = True, limit: int = 100) -> list[dict[str, Any]]:
    async with transaction() as conn:
        rows = (
            (
                await conn.execute(
                    text("SELECT * FROM alerts WHERE (:all OR acknowledged_at IS NULL) ORDER BY id DESC LIMIT :n"),
                    {"all": not open_only, "n": min(max(limit, 1), 500)},
                )
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


@api.post("/alerts/{alert_id}/ack")
async def ack(alert_id: int, user: CurrentUser) -> dict[str, Any]:
    async with transaction() as conn:
        row = (await conn.execute(text("SELECT kind FROM alerts WHERE id = :i"), {"i": alert_id})).first()
        if row is None:
            raise HTTPException(404, "Unknown alert")
        who = {
            "low_rul": ("planner",),
            "drift": ("reliability", "ml_engineer"),
            "envelope": ("ml_engineer",),
            "retrain": ("ml_engineer",),
            "promotion": ("ml_engineer",),
        }[row[0]]
        require(user, *who)
        await conn.execute(
            text(
                "UPDATE alerts SET acknowledged_by = :u, acknowledged_at = now() WHERE id = :i AND "
                "acknowledged_at IS NULL"
            ),
            {"u": user.username, "i": alert_id},
        )
        await audit(conn, user.username, "alert_ack", f"alert:{alert_id}")
    return {"id": alert_id, "acknowledged_by": user.username}


# --- models ----------------------------------------------------------------------------------------------
@api.get("/registry")
async def registry(user: CurrentUser, store: Store, settings: SettingsDep) -> dict[str, Any]:
    loaded = store.current()
    snap = dict(loaded.registry)
    snap["mode"] = settings.registry_mode
    snap["mlflow_ui"] = settings.mlflow_ui_url if settings.registry_mode == "mlflow" else None
    snap["serving"] = {
        a: (
            b
            and {
                "version": b.version,
                "kind": b.kind,
                "sensors": b.preprocessor.sensors,
                "regimes": len(b.preprocessor.centers),
            }
        )
        for a, b in (("champion", loaded.champion), ("challenger", loaded.challenger))
    }
    snap["latency_budget_ms"] = settings.latency_budget_ms
    return snap


@api.post("/registry/promote")
async def promote(body: PromoteIn, user: CurrentUser, store: Store) -> dict[str, Any]:
    require(user, "ml_engineer")
    try:
        result = await asyncio.to_thread(store.promote, body.version, user.username)
    except PromotionError as exc:
        raise HTTPException(exc.status, exc.message) from exc
    async with transaction() as conn:
        await audit(conn, user.username, "model_promoted", f"model:{store.settings.model_name}", result)
        await conn.execute(
            text(
                "INSERT INTO alerts (kind, severity, title, details) VALUES ('promotion', 'info', :t, CAST(:d "
                "AS jsonb))"
            ),
            {"t": f"v{result['promoted']} promoted to champion by {user.display_name}", "d": json.dumps(result)},
        )
    return result


@api.get("/shadow")
async def shadow(user: CurrentUser, settings: SettingsDep) -> dict[str, Any]:
    async with transaction() as conn:
        return await fleet_svc.shadow_report(conn, settings)


@api.get("/drift")
async def drift_reports(user: CurrentUser, limit: int = 50) -> dict[str, Any]:
    async with transaction() as conn:
        rows = (
            (
                await conn.execute(
                    text(
                        "SELECT id, created_at, model_version, status, rows, max_psi, outside_envelope FROM "
                        "drift_reports "
                        "ORDER BY id DESC LIMIT :n"
                    ),
                    {"n": min(max(limit, 1), 500)},
                )
            )
            .mappings()
            .all()
        )
        latest = (
            await conn.execute(text("SELECT report FROM drift_reports ORDER BY id DESC LIMIT 1"))
        ).scalar_one_or_none()
    return {"history": [dict(r) for r in reversed(rows)], "latest": latest}


@api.post("/drift/run")
async def drift_now(user: CurrentUser, store: Store, settings: SettingsDep) -> dict[str, Any]:
    require(user, "reliability", "ml_engineer")
    async with transaction() as conn:
        report = await run_check(conn, store, settings, actor=user.username)
    if report is None:
        raise HTTPException(409, "Not enough recent data, or no champion with a drift reference")
    return report


@api.get("/retrain")
async def retrain_list(user: CurrentUser) -> list[dict[str, Any]]:
    async with transaction() as conn:
        rows = (await conn.execute(text("SELECT * FROM retrain_requests ORDER BY id DESC LIMIT 50"))).mappings().all()
    return [dict(r) for r in rows]


@api.post("/retrain")
async def retrain(body: RetrainIn, user: CurrentUser) -> dict[str, Any]:
    require(user, "ml_engineer")
    async with transaction() as conn:
        rid = await request_retrain(conn, user.username, body.reason)
    if rid is None:
        raise HTTPException(409, "A retraining run is already queued or running")
    return {"id": rid, "status": "pending"}


@api.get("/audit")
async def audit_log(user: CurrentUser, limit: int = 100) -> list[dict[str, Any]]:
    require(user, "ml_engineer", "reliability")
    async with transaction() as conn:
        rows = (
            (
                await conn.execute(
                    text("SELECT id, at, actor, action, subject, details FROM audit_log ORDER BY id DESC LIMIT :n"),
                    {"n": min(max(limit, 1), 500)},
                )
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


@api.get("/evaluation")
async def evaluation(user: CurrentUser, settings: SettingsDep) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("latest", "bench"):
        p = settings.reports_dir / f"{name}.json"
        out[name] = json.loads(p.read_text()) if p.exists() else None
    return out
