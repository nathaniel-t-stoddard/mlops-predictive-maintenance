"""Engine telemetry simulator (pdm-simulate): streams the rest of each in-service engine's recorded history
to the API, one cycle per engine per tick, the way an engine health feed would.

When an engine's recorded data runs out it is removed for a shop visit, and the failure cycle (last cycle +
true RUL from the dataset's RUL file) is reported as the teardown estimate.

Scenarios:
  none            the fleet as recorded
  sensor_bias     a calibration fault: s11 and s4 read high on 30% of engines from now on
  new_conditions  new routes: engines flown at operating conditions the champion never saw join the fleet and
                  run to failure (C-MAPSS FD002 training engines for a C-MAPSS fleet; shifted synthetic
                  engines for the synthetic fleet)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from typing import Any, cast

import httpx
import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.ml.data import SENSORS, load, synthetic_shifted
from app.serving.fleet import engine_id

BIAS = {"s11": 0.8, "s4": 15.0}  # about 3 and 1.6 training standard deviations


def new_engines(dataset: str, n: int) -> tuple[str, pd.DataFrame]:
    if dataset == "synthetic":
        return "synthetic-shifted", synthetic_shifted(n)
    other = load("FD002").train
    keep = sorted(other["unit"].unique())[:n]
    return "FD002", other[other["unit"].isin(keep)]


def reading(rec: dict[str, Any], bias: bool) -> dict[str, Any]:
    sensors = [float(rec[s]) + (BIAS.get(s, 0.0) if bias else 0.0) for s in SENSORS]
    return {
        "cycle": int(rec["cycle"]),
        "setting1": float(rec["setting1"]),
        "setting2": float(rec["setting2"]),
        "setting3": float(rec["setting3"]),
        "sensors": sensors,
    }


async def simulate(
    api: str,
    token: str,
    scenario: str,
    interval: float,
    max_ticks: int,
    n_new: int,
    seed: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    dataset = settings.dataset
    split = load(dataset)
    headers = {"x-telemetry-token": token}
    rng = np.random.default_rng(seed)
    async with httpx.AsyncClient(base_url=api, headers=headers, timeout=60, transport=transport) as client:
        known = {e["id"]: e for e in (await client.get("/api/telemetry/engines")).raise_for_status().json()}
        streams: dict[str, dict[str, Any]] = {}
        for u, g in split.test.groupby("unit"):
            eid = engine_id(dataset, int(cast("int", u)))
            e = known.get(eid)
            if e is None or e["status"] not in ("in_service", "maintenance_scheduled"):
                continue
            rest = g[g["cycle"] > e["last_cycle"]].sort_values("cycle").to_dict("records")
            if rest:
                streams[eid] = {
                    "source": dataset,
                    "unit": int(cast("int", u)),
                    "rows": rest,
                    "i": 0,
                    "bias": False,
                    "failure": int(g["cycle"].max()) + int(split.test_rul[u]),
                }
        if scenario == "sensor_bias":
            for eid in rng.choice(sorted(streams), size=max(1, round(0.3 * len(streams))), replace=False):
                streams[str(eid)]["bias"] = True
        if scenario == "new_conditions":
            source, df = new_engines(dataset, n_new)
            for u, g in df.groupby("unit"):
                eid = engine_id(source, int(cast("int", u)))
                done = known.get(eid, {}).get("last_cycle", 0)
                rest = g[g["cycle"] > done].sort_values("cycle").to_dict("records")
                if rest:
                    streams[eid] = {
                        "source": source,
                        "unit": int(cast("int", u)),
                        "rows": rest,
                        "i": 0,
                        "bias": False,
                        "failure": int(g["cycle"].max()),
                    }
        sent, removed, t0 = 0, 0, time.monotonic()
        for tick in range(max_ticks):
            batch, finished = [], []
            for eid, s in streams.items():
                if s["i"] >= len(s["rows"]):
                    continue
                rec = s["rows"][s["i"]]
                s["i"] += 1
                batch.append(
                    {"engine_id": eid, "source": s["source"], "unit": s["unit"], "readings": [reading(rec, s["bias"])]}
                )
                if s["i"] == len(s["rows"]):
                    finished.append(eid)
            if not batch:
                break
            for i in range(0, len(batch), 500):
                (await client.post("/api/telemetry/cycles", json={"engines": batch[i : i + 500]})).raise_for_status()
            sent += len(batch)
            for eid in finished:
                last = int(streams[eid]["rows"][-1]["cycle"])
                await client.post(
                    f"/api/telemetry/engines/{eid}/outcome",
                    json={"removed_cycle": last, "failure_cycle": streams[eid]["failure"]},
                )
                removed += 1
            if tick % 25 == 0:
                print(f"tick {tick}: {sent} cycles sent, {removed} engines removed", flush=True)
            await asyncio.sleep(interval)
    return {"cycles": sent, "removed": removed, "seconds": round(time.monotonic() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default=os.environ.get("API_URL", "http://localhost:8105"))
    ap.add_argument("--scenario", choices=["none", "sensor_bias", "new_conditions"], default="none")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between ticks")
    ap.add_argument("--max-ticks", type=int, default=400)
    ap.add_argument("--new-engines", type=int, default=20)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    token = get_settings().telemetry_token.get_secret_value()
    print(asyncio.run(simulate(a.api, token, a.scenario, a.interval, a.max_ticks, a.new_engines, a.seed)))
