"""Drift monitor: runs a drift check every MONITOR_INTERVAL_S seconds (pdm-monitor), or once (--once)."""

from __future__ import annotations

import argparse
import asyncio

import structlog

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import dispose_engine, transaction
from app.monitoring.drift_job import run_check
from app.serving.models import ModelStore

log = structlog.get_logger("monitor")


async def loop(once: bool) -> None:
    settings = get_settings()
    store = ModelStore(settings)
    store.load()
    try:
        while True:
            try:
                async with transaction() as conn:
                    report = await run_check(conn, store, settings)
                log.info(
                    "drift_check",
                    status=report and report["status"],
                    max_psi=report and report["max_psi"],
                    outside_envelope=report and report["outside_envelope"],
                )
            except Exception:  # keep monitoring through transient database errors
                log.exception("drift_check_failed")
                if once:
                    raise
            if once:
                return
            await asyncio.sleep(settings.monitor_interval_s)
    finally:
        await dispose_engine()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    configure_logging(get_settings().log_level, json_logs=get_settings().environment != "local")
    asyncio.run(loop(a.once))
