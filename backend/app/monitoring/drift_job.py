"""One drift check: the most recent cycles across the fleet against the champion's training reference.

Response policy (docs/adr/0004):
- Operating envelope breached (the fleet is flying conditions the model never saw): open an envelope alert
  and queue retraining, because the fix is training data from those conditions.
- Individual sensors drifting inside the envelope: open a drift alert for a reliability engineer, and do not
  retrain. A biased or failing sensor is a data-quality problem; retraining on it would teach the model the fault.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection

from app.core.config import Settings
from app.core.metrics import DRIFT_STATUS, ENVELOPE
from app.db.session import audit
from app.ml import drift
from app.ml.data import COLUMNS
from app.serving.fleet import READING_COLUMNS
from app.serving.models import ModelStore


async def recent_cycles(conn: AsyncConnection, limit: int) -> Any:
    import pandas as pd

    res = await conn.execute(
        text(
            f"SELECT engine_id, cycle, {', '.join(READING_COLUMNS)} FROM cycles "  # noqa: S608 - column names are module constants; values are bound parameters
            "ORDER BY received_at DESC, engine_id, cycle DESC LIMIT :n"
        ),
        {"n": limit},
    )
    df = pd.DataFrame(res.fetchall(), columns=["engine_id", "cycle", *READING_COLUMNS])
    df.insert(0, "unit", df["engine_id"].astype("category").cat.codes.astype(int) + 1)
    return df


async def run_check(
    conn: AsyncConnection, store: ModelStore, settings: Settings, actor: str = "drift-monitor"
) -> dict[str, Any] | None:
    champ = store.current().champion
    if champ is None or not champ.reference:
        return None
    raw = await recent_cycles(conn, settings.drift_window_cycles)
    if len(raw) < 200:
        return None
    norm = champ.preprocessor.normalise(raw[["unit", *COLUMNS[1:]]])
    report = drift.compare(
        champ.reference,
        raw,
        norm,
        psi_warn=settings.psi_warn,
        psi_alert=settings.psi_alert,
        ks_alpha=settings.ks_alpha,
        envelope_alert=settings.envelope_alert,
    )
    report["engines"] = int(raw["engine_id"].nunique())
    DRIFT_STATUS.set(report["max_psi"])
    ENVELOPE.set(report["outside_envelope"])
    prev = (
        (
            await conn.execute(
                text("SELECT status, report->>'cause' AS cause FROM drift_reports ORDER BY id DESC LIMIT 1")
            )
        )
        .mappings()
        .first()
    )
    envelope = report["outside_envelope"] >= settings.envelope_alert
    report["cause"] = "envelope" if envelope else "sensors" if report["status"] == "alert" else None
    rid = (
        await conn.execute(
            text(
                "INSERT INTO drift_reports (model_version, status, rows, max_psi, outside_envelope, report) "
                "VALUES (:v, :s, :r, :p, :o, CAST(:rep AS jsonb)) RETURNING id"
            ),
            {
                "v": champ.version,
                "s": report["status"],
                "r": report["rows"],
                "p": report["max_psi"],
                "o": report["outside_envelope"],
                "rep": json.dumps(report),
            },
        )
    ).scalar_one()
    report["id"] = rid
    newly = report["status"] == "alert" and (
        prev is None or prev["status"] != "alert" or prev["cause"] != report["cause"]
    )
    if not newly:
        return report
    if envelope:
        await conn.execute(
            text(
                "INSERT INTO alerts (kind, severity, title, details) VALUES ('envelope', 'critical', :t, "
                "CAST(:d AS jsonb))"
            ),
            {
                "t": f"{report['outside_envelope']:.0%} of recent cycles flown outside the model's training conditions",
                "d": json.dumps({"report_id": rid, "model_version": champ.version}),
            },
        )
        if settings.auto_retrain:
            report["retrain_request"] = await request_retrain(
                conn,
                actor,
                f"drift report #{rid}: {report['outside_envelope']:.0%} of recent cycles outside the "
                "training operating envelope",
            )
    else:
        top = [s["sensor"] for s in report["sensors"] if s["status"] == "alert"][:4]
        await conn.execute(
            text(
                "INSERT INTO alerts (kind, severity, title, details) VALUES ('drift', 'warning', :t, CAST(:d AS jsonb))"
            ),
            {
                "t": f"Sensor drift on {', '.join(top)}: check calibration before trusting estimates",
                "d": json.dumps({"report_id": rid, "sensors": top, "model_version": champ.version}),
            },
        )
    await audit(conn, actor, "drift_alert", f"drift_report:{rid}", {"cause": report["cause"]})
    return report


async def request_retrain(conn: AsyncConnection, actor: str, reason: str) -> int | None:
    """Queue a retraining run unless one is already queued or running (a partial unique index enforces it)."""
    try:
        async with conn.begin_nested():
            rid = (
                await conn.execute(
                    text("INSERT INTO retrain_requests (requested_by, reason) VALUES (:a, :r) RETURNING id"),
                    {"a": actor, "r": reason},
                )
            ).scalar_one()
    except IntegrityError:
        return None
    await audit(conn, actor, "retrain_requested", f"retrain:{rid}", {"reason": reason})
    return int(rid)
