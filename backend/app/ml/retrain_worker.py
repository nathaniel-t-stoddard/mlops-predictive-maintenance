"""Retraining worker (pdm-retrain): takes queued retraining requests and runs the training pipeline.

New labelled data is the full history of every engine that ran to failure in service (status = failed):
those are the only fleet engines whose RUL at every cycle is known. Engines removed early are right-censored
and left out. The result is registered as a new version and set as challenger; promotion stays a human
decision, behind the gate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import structlog
from sqlalchemy import text

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import audit, dispose_engine, transaction
from app.serving.fleet import READING_COLUMNS

log = structlog.get_logger("retrain")


async def claim() -> dict[str, Any] | None:
    async with transaction() as conn:
        row = (
            (
                await conn.execute(
                    text(
                        "UPDATE retrain_requests SET status = 'running', started_at = now() WHERE id = ("
                        "SELECT id FROM retrain_requests WHERE status = 'pending' ORDER BY id FOR UPDATE SKIP "
                        "LOCKED LIMIT 1) "
                        "RETURNING id, reason, requested_by"
                    )
                )
            )
            .mappings()
            .first()
        )
        return dict(row) if row else None


READING_SQL = ", ".join("c." + col for col in READING_COLUMNS)


async def failed_engines(path: Path) -> int:
    async with transaction() as conn:
        res = await conn.execute(
            text(
                f"SELECT c.engine_id, c.cycle, {READING_SQL} FROM cycles c "  # noqa: S608 - constant column names
                "JOIN engines e ON e.id = c.engine_id "
                "WHERE e.status = 'failed' ORDER BY c.engine_id, c.cycle"
            )
        )
        df = pd.DataFrame(res.fetchall(), columns=["engine_id", "cycle", *READING_COLUMNS])
    if df.empty:
        return 0
    df.insert(0, "unit", df["engine_id"].astype("category").cat.codes.astype(int) + 1)
    df.drop(columns=["engine_id"]).to_parquet(path)
    return int(df["unit"].nunique())


async def process(req: dict[str, Any], models: tuple[str, ...]) -> None:
    from app.ml.train import Config, run

    settings = get_settings()
    work = Path(tempfile.mkdtemp(prefix="pdm-retrain-"))
    extra = work / "failed_engines.parquet"
    try:
        n_extra = await failed_engines(extra)
        cfg = Config(
            settings.dataset,
            models,
            trials=15,
            tune_minutes=5,
            extra_train=extra if n_extra else None,
            trigger=f"retrain #{req['id']}: {req['reason']}"[:240],
        )
        summary = await asyncio.to_thread(run, cfg)
        result = {
            "extra_engines": n_extra,
            "action": summary["action"],
            "aliases": summary["aliases"],
            "candidates": [
                {
                    "kind": c["kind"],
                    "version": c["version"],
                    "rmse": c["metrics"]["rmse"],
                    "gate_passed": c["gate"]["passed"],
                }
                for c in summary["candidates"]
            ],
        }
        status = "done"
    except Exception as exc:  # report the failure on the request instead of crashing the worker
        log.exception("retrain_failed", request=req["id"])
        result, status = {"error": f"{type(exc).__name__}: {exc}"[:500]}, "failed"
    async with transaction() as conn:
        await conn.execute(
            text(
                "UPDATE retrain_requests SET status = :s, finished_at = now(), result = CAST(:r AS jsonb) WHERE id = :i"
            ),
            {"s": status, "r": json.dumps(result, default=float), "i": req["id"]},
        )
        severity = "info" if status == "done" else "warning"
        title = (
            f"Retraining #{req['id']} finished: {result.get('action')}"
            if status == "done"
            else f"Retraining #{req['id']} failed"
        )
        await conn.execute(
            text("INSERT INTO alerts (kind, severity, title, details) VALUES ('retrain', :sev, :t, CAST(:d AS jsonb))"),
            {"sev": severity, "t": title[:300], "d": json.dumps(result, default=float)},
        )
        await audit(conn, "retrain-worker", f"retrain_{status}", f"retrain:{req['id']}", result)
    log.info("retrain_finished", request=req["id"], status=status, result=result)


async def loop(once: bool, models: tuple[str, ...], interval: float) -> None:
    try:
        while True:
            req = await claim()
            if req:
                await process(req, models)
            if once:
                return
            if not req:
                await asyncio.sleep(interval)
    finally:
        await dispose_engine()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--once", action="store_true", help="process at most one request, then exit")
    ap.add_argument("--models", default="lgbm")
    ap.add_argument("--interval", type=float, default=10.0)
    a = ap.parse_args()
    configure_logging(get_settings().log_level, json_logs=get_settings().environment != "local")
    asyncio.run(loop(a.once, tuple(a.models.split(",")), a.interval))
