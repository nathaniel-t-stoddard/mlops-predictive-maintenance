"""Load the demo fleet (pdm-seed): the dataset's test engines become the in-service fleet.

- ~30% of engines are already retired: their full recorded history is loaded, then their removal and the
  failure cycle (last recorded cycle + true RUL from the RUL file, as a teardown estimate) are recorded. These
  are the engines with known outcomes that the shadow report scores both models on.
- The rest are in service, with the first 60-100% of their recorded history loaded; the simulator streams the
  remainder (pdm-simulate).

Every cycle goes through the same ingest code the API uses, so the predictions in the database are what
the serving path computes. Idempotent: does nothing if engines are already loaded.
"""

from __future__ import annotations

import argparse
import asyncio

import numpy as np
from sqlalchemy import text

from app.core.config import get_settings
from app.db.session import dispose_engine, transaction
from app.ml.data import SENSORS, load
from app.monitoring.drift_job import run_check
from app.serving import fleet
from app.serving.models import ModelStore

RETIRED_SHARE = 0.3
CHUNK = 20


def plan(dataset: str, seed: int = 11) -> tuple[dict[int, int], set[int]]:
    """Cycles to preload per test unit, and which units are retired. Deterministic, shared with the simulator."""
    split = load(dataset)
    rng = np.random.default_rng(seed)
    lengths = split.test.groupby("unit")["cycle"].max()
    units = np.array(sorted(lengths.index))
    retired = set(rng.choice(units, size=round(len(units) * RETIRED_SHARE), replace=False).tolist())
    cut = {}
    for u in units:
        n = int(lengths[u])
        cut[int(u)] = n if u in retired else max(min(20, n), int(n * rng.uniform(0.6, 1.0)))
    return cut, retired


def rows_for(dataset: str, df: object, unit: int, lo: int, hi: int) -> list[dict[str, object]]:
    import pandas as pd

    assert isinstance(df, pd.DataFrame)
    part = df[(df["unit"] == unit) & (df["cycle"] > lo) & (df["cycle"] <= hi)]
    eid = fleet.engine_id(dataset, unit)
    out = []
    for rec in part.to_dict("records"):
        row: dict[str, object] = {
            "engine_id": eid,
            "source": dataset,
            "unit": unit,
            "cycle": int(rec["cycle"]),
            "setting1": rec["setting1"],
            "setting2": rec["setting2"],
            "setting3": rec["setting3"],
        }
        row.update({s: float(rec[s]) for s in SENSORS})
        out.append(row)
    return out


async def seed() -> None:
    settings = get_settings()
    store = ModelStore(settings)
    if store.load().champion is None:
        raise SystemExit(f"No champion in {store.base}: run `make train` first")
    async with transaction() as conn:
        n = (await conn.execute(text("SELECT count(*) FROM engines"))).scalar_one()
    if n:
        print(f"{n} engines already loaded; nothing to do")
        return
    split = load(settings.dataset)
    cut, retired = plan(settings.dataset)
    units = sorted(cut)
    for i in range(0, len(units), CHUNK):
        rows = [r for u in units[i : i + CHUNK] for r in rows_for(settings.dataset, split.test, u, 0, cut[u])]
        async with transaction() as conn:
            await fleet.ingest(conn, rows, store, settings, actor="seed")
        print(f"loaded engines {i + 1}-{min(i + CHUNK, len(units))} of {len(units)}", flush=True)
    async with transaction() as conn:
        for u in sorted(retired):
            last = cut[u]
            await fleet.record_outcome(
                conn, fleet.engine_id(settings.dataset, u), last, last + int(split.test_rul[u]), "seed"
            )
        report = await run_check(conn, store, settings, actor="seed")
    print(
        f"{len(units)} engines ({len(retired)} retired with known outcomes); drift check: {report and report['status']}"
    )


async def _run() -> None:
    try:
        await seed()
    finally:
        await dispose_engine()


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    asyncio.run(_run())
