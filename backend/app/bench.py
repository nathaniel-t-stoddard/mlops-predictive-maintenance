"""Latency and throughput benchmark (pdm-bench): writes docs/eval/bench.json and docs/benchmarks.md.

1. Model scoring in-process, for each serving bundle (champion and challenger from models/): one engine's full
   history to one estimate (p50/p95/p99 over many calls), and a 100-engine batch (engines per second).
2. HTTP: POST /api/predict on a running API, one engine per request, sequential (latency) and with concurrent
   clients (throughput).
3. Ingest: the telemetry path (store cycles, score champion and challenger on every new cycle, alerts) for a
   70-engine fleet advancing one cycle per tick, inside a transaction that is rolled back, so the demo database
   is left untouched.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.db.session import dispose_engine, get_engine
from app.ml.bundle import Bundle
from app.ml.data import SENSORS, synthetic
from app.serving import fleet
from app.serving.models import ModelStore


def pct(times: list[float]) -> dict[str, float]:
    a = np.asarray(times) * 1000
    return {
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "p99_ms": round(float(np.percentile(a, 99)), 2),
        "n": len(a),
    }


def model_bench(bundle: Bundle, engines: pd.DataFrame, n: int) -> dict[str, Any]:
    one = engines[engines["unit"] == engines.groupby("unit")["cycle"].max().idxmax()]
    bundle.predict(one)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        bundle.predict(one)
        times.append(time.perf_counter() - t0)
    batch = engines[engines["unit"] <= 100]
    t0 = time.perf_counter()
    reps = 5
    for _ in range(reps):
        bundle.predict(batch)
    per = (time.perf_counter() - t0) / reps
    return {
        "version": bundle.version,
        "kind": bundle.kind,
        "history_cycles": len(one),
        "single_engine": pct(times),
        "batch_100": {
            "seconds": round(per, 3),
            "engines_per_s": round(batch["unit"].nunique() / per, 1),
            "cycles": len(batch),
        },
    }


def payload(engine: pd.DataFrame, eid: str) -> dict[str, Any]:
    return {
        "engine_id": eid,
        "readings": [
            {
                "cycle": int(r["cycle"]),
                "setting1": float(r["setting1"]),
                "setting2": float(r["setting2"]),
                "setting3": float(r["setting3"]),
                "sensors": [float(r[s]) for s in SENSORS],
            }
            for r in engine.to_dict("records")
        ],
    }


async def http_bench(api: str, engines: pd.DataFrame, n: int, concurrency: int) -> dict[str, Any]:
    async with httpx.AsyncClient(base_url=api, timeout=30) as client:
        tok = (await client.post("/api/auth/token", json={"username": "tortega"})).raise_for_status().json()
        client.headers["Authorization"] = f"Bearer {tok['access_token']}"
        units = sorted(engines["unit"].unique())
        bodies = [{"engines": [payload(engines[engines["unit"] == u], f"bench-{u}")]} for u in units]
        await client.post("/api/predict", json=bodies[0])
        times = []
        for i in range(n):
            t0 = time.perf_counter()
            (await client.post("/api/predict", json=bodies[i % len(bodies)])).raise_for_status()
            times.append(time.perf_counter() - t0)
        sem = asyncio.Semaphore(concurrency)
        done = 0

        async def one(i: int) -> None:
            nonlocal done
            async with sem:
                (await client.post("/api/predict", json=bodies[i % len(bodies)])).raise_for_status()
                done += 1

        t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(n)))
        wall = time.perf_counter() - t0
    mean_cycles = float(engines.groupby("unit").size().mean())
    return {
        "sequential": pct(times),
        "concurrent": {"clients": concurrency, "requests": done, "requests_per_s": round(done / wall, 1)},
        "mean_history_cycles": round(mean_cycles, 1),
    }


async def ingest_bench(engines: pd.DataFrame, ticks: int, fleet_size: int) -> dict[str, Any]:
    settings = get_settings()
    store = ModelStore(settings)
    store.load()
    units = sorted(engines["unit"].unique())[:fleet_size]
    by = {u: engines[engines["unit"] == u].sort_values("cycle").to_dict("records") for u in units}
    warm = 30  # history each engine already has before timing starts
    times, cycles = [], 0
    async with get_engine().connect() as conn:
        trans = await conn.begin()
        try:
            rows = [_row(u, r) for u in units for r in by[u][:warm]]
            await fleet.ingest(conn, rows, store, settings, actor="bench")
            for t in range(warm, warm + ticks):
                rows = [_row(u, by[u][t]) for u in units if t < len(by[u])]
                t0 = time.perf_counter()
                await fleet.ingest(conn, rows, store, settings, actor="bench")
                times.append(time.perf_counter() - t0)
                cycles += len(rows)
        finally:
            await trans.rollback()
    return {
        "fleet": len(units),
        "ticks": len(times),
        "per_tick": pct(times),
        "cycles_per_s": round(cycles / sum(times), 1),
        "note": "each tick stores one cycle per engine and scores champion and challenger on it",
    }


def _row(unit: int, r: dict[str, Any]) -> dict[str, Any]:
    row = {
        "engine_id": fleet.engine_id("synthetic", int(unit)),
        "source": "synthetic",
        "unit": int(unit),
        "cycle": int(r["cycle"]),
        "setting1": r["setting1"],
        "setting2": r["setting2"],
        "setting3": r["setting3"],
    }
    row.update({s: float(r[s]) for s in SENSORS})
    return row


def write_md(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Benchmarks\n",
        f"Generated {report['generated_at']} by `{report['command']}` on {report['hardware']}. "
        "Every number below comes from this run; rerun with `make bench`.\n",
        "## Model scoring, in process\n",
        "| Model | One engine, p50 | p95 | p99 | 100-engine batch | Engines/s |",
        "|---|---|---|---|---|---|",
    ]
    for alias, m in report["models"].items():
        s = m["single_engine"]
        lines.append(
            f"| {alias} v{m['version']} ({m['kind']}) | {s['p50_ms']} ms | {s['p95_ms']} ms | "
            f"{s['p99_ms']} ms | {m['batch_100']['seconds']} s | {m['batch_100']['engines_per_s']} |"
        )
    lines.append(
        f"\nOne engine = its full history ({next(iter(report['models'].values()))['history_cycles']} cycles) "
        "to one estimate, features included.\n"
    )
    h = report.get("http")
    if h:
        lines += [
            "## HTTP: POST /api/predict\n",
            f"Champion answers and the challenger is scored in shadow on every request; histories average "
            f"{h['mean_history_cycles']} cycles.\n",
            f"- Sequential: p50 {h['sequential']['p50_ms']} ms, p95 {h['sequential']['p95_ms']} ms, "
            f"p99 {h['sequential']['p99_ms']} ms ({h['sequential']['n']} requests)",
            f"- {h['concurrent']['clients']} concurrent clients: {h['concurrent']['requests_per_s']} requests/s "
            "(one uvicorn worker)\n",
        ]
    g = report.get("ingest")
    if g:
        lines += [
            "## Telemetry ingest\n",
            f"A {g['fleet']}-engine fleet advancing one cycle per tick ({g['ticks']} ticks): "
            f"p50 {g['per_tick']['p50_ms']} ms, p95 {g['per_tick']['p95_ms']} ms per tick, "
            f"{g['cycles_per_s']} cycles/s. {g['note'].capitalize()}; rolled back afterwards.\n",
        ]
    path.write_text("\n".join(lines))


async def run(a: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    engines = synthetic(n_train=120, n_test=10, seed=11).train
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": " ".join(["pdm-bench", *sys.argv[1:]]),
        "hardware": f"{platform.machine()}, {os.cpu_count()} cores, {platform.system()}",
        "models": {},
    }
    base = settings.models_dir / settings.model_name
    for alias in ("champion", "challenger"):
        if (base / alias / "meta.json").exists():
            report["models"][alias] = model_bench(Bundle.load(base / alias), engines, a.n)
            print(alias, report["models"][alias]["single_engine"], flush=True)
    if not a.skip_http:
        report["http"] = await http_bench(a.api, engines, a.n, a.concurrency)
        print("http", report["http"]["sequential"], report["http"]["concurrent"], flush=True)
    if not a.skip_ingest:
        try:
            report["ingest"] = await ingest_bench(engines, a.ticks, 70)
            print("ingest", report["ingest"]["per_tick"], report["ingest"]["cycles_per_s"], flush=True)
        finally:
            await dispose_engine()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default=os.environ.get("API_URL", "http://localhost:8105"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--ticks", type=int, default=50)
    ap.add_argument("--skip-http", action="store_true")
    ap.add_argument("--skip-ingest", action="store_true")
    a = ap.parse_args()
    report = asyncio.run(run(a))
    out = get_settings().reports_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(report, indent=1))
    write_md(report, out.parent / "benchmarks.md")
    print(f"wrote {out / 'bench.json'} and {out.parent / 'benchmarks.md'}")
