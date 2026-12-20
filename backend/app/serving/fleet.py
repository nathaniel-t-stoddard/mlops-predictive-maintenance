"""Fleet state: ingesting sensor cycles, scoring them (champion + shadow challenger), alerts, and the views
the planner, reliability engineer and ML engineer work from."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.core.config import Settings
from app.core.metrics import CYCLES_INGESTED
from app.db.session import audit
from app.ml.data import COLUMNS, SENSORS, SETTINGS
from app.ml.metrics import late_share, nasa_score, rmse
from app.serving.models import ModelStore

SOURCE_PREFIX = {"FD001": 1, "FD002": 2, "FD003": 3, "FD004": 4, "synthetic": 9, "synthetic-shifted": 8}
READING_COLUMNS = [*SETTINGS, *SENSORS]


def engine_id(source: str, unit: int) -> str:
    return f"ESN-{SOURCE_PREFIX[source]}{unit:04d}"


def aircraft_for(source: str, unit: int) -> tuple[str, int]:
    """Twin-engine aircraft: two consecutive engines share a tail number."""
    return f"N{SOURCE_PREFIX[source]}{(unit - 1) // 2 + 101:03d}PM", (unit - 1) % 2 + 1


def risk_band(rul: float | None, threshold: int) -> str:
    if rul is None:
        return "unknown"
    if rul <= threshold / 2:
        return "critical"
    if rul <= threshold:
        return "plan"
    if rul <= threshold * 2:
        return "watch"
    return "healthy"


# --- ingest ----------------------------------------------------------------------------------------------
async def ensure_engines(conn: AsyncConnection, engines: Sequence[tuple[str, str, int]]) -> None:
    """(engine_id, source, unit): create engines seen for the first time."""
    rows = []
    for eid, source, unit in engines:
        tail, pos = aircraft_for(source, unit)
        rows.append({"id": eid, "unit": unit, "source": source, "aircraft": tail, "position": pos})
    if rows:
        await conn.execute(
            text(
                "INSERT INTO engines (id, source_unit, source, aircraft, position) "
                "VALUES (:id, :unit, :source, :aircraft, :position) ON CONFLICT (id) DO NOTHING"
            ),
            rows,
        )


async def history(conn: AsyncConnection, ids: Sequence[str]) -> pd.DataFrame:
    """Full sensor history of the given engines, as the raw frame the models expect (unit = engine index)."""
    res = await conn.execute(
        text(
            f"SELECT engine_id, cycle, {', '.join(READING_COLUMNS)} FROM cycles "  # noqa: S608 - column names are module constants; values are bound parameters
            "WHERE engine_id = ANY(:ids) ORDER BY engine_id, cycle"
        ),
        {"ids": list(ids)},
    )
    df = pd.DataFrame(res.fetchall(), columns=["engine_id", "cycle", *READING_COLUMNS])
    codes = {e: i + 1 for i, e in enumerate(sorted(set(df["engine_id"])))}
    df.insert(0, "unit", df["engine_id"].map(codes).astype(int))
    return df


async def ingest(
    conn: AsyncConnection, rows: list[dict[str, Any]], store: ModelStore, settings: Settings, actor: str = "telemetry"
) -> dict[str, Any]:
    """Store new cycles (idempotent on engine + cycle), score them with champion and challenger, raise alerts."""
    if not rows:
        return {"inserted": 0, "engines": []}
    await ensure_engines(conn, sorted({(r["engine_id"], r["source"], int(r["unit"])) for r in rows}))
    # One statement for the whole batch: unnest() turns column arrays into rows (asyncpg sends arrays natively).
    cols = ["engine_id", "cycle", *READING_COLUMNS]
    types = {"engine_id": "text[]", "cycle": "int[]"}
    res = await conn.execute(
        text(
            f"INSERT INTO cycles ({', '.join(cols)}) SELECT * FROM "  # noqa: S608 - column names are module constants; values are bound parameters
            "unnest("
            + ", ".join(f"CAST(:{c} AS {types.get(c, 'float8[]')})" for c in cols)
            + ") ON CONFLICT (engine_id, cycle) DO NOTHING RETURNING engine_id, cycle"
        ),
        {c: [int(r[c]) if c == "cycle" else (r[c] if c == "engine_id" else float(r[c])) for r in rows] for c in cols},
    )
    new = pd.DataFrame(res.fetchall(), columns=["engine_id", "cycle"])
    CYCLES_INGESTED.inc(len(new))
    if new.empty:
        return {"inserted": 0, "engines": []}
    ids = sorted(new["engine_id"].unique())
    await conn.execute(
        text(
            "UPDATE engines e SET last_cycle = m.c, updated_at = now() FROM "
            "(SELECT engine_id, max(cycle) c FROM cycles WHERE engine_id = ANY(:ids) GROUP BY engine_id) m "
            "WHERE e.id = m.engine_id"
        ),
        {"ids": ids},
    )
    hist = await history(conn, ids)
    scores = store.score(hist[["unit", *COLUMNS[1:]]], last_only=False, path="ingest")
    codes = hist.drop_duplicates("unit").set_index("unit")["engine_id"]
    latest: dict[str, float] = {}
    for alias, scored in scores.items():
        version, kind = scored.attrs.get("version", "?"), scored.attrs.get("kind", "?")
        per_engine_ms = float(scored["latency_ms"].iloc[0]) / len(ids) if len(scored) else None
        pred = scored.assign(engine_id=scored["unit"].map(codes)).merge(new, on=["engine_id", "cycle"])
        if pred.empty:
            continue
        await conn.execute(
            text(
                "INSERT INTO predictions (engine_id, cycle, alias, model_version, model_kind, rul, latency_ms) "
                "SELECT e, c, :alias, :v, :k, r, :ms FROM unnest(CAST(:e AS text[]), CAST(:c AS int[]), "
                "CAST(:r AS float8[])) AS t(e, c, r) ON CONFLICT DO NOTHING"
            ),
            {
                "alias": alias,
                "v": version,
                "k": kind,
                "ms": per_engine_ms,
                "e": pred["engine_id"].tolist(),
                "c": [int(c) for c in pred["cycle"]],
                "r": [float(r) for r in pred["rul"]],
            },
        )
        if alias == "champion":
            last = pred.sort_values("cycle").groupby("engine_id").tail(1)
            latest = dict(zip(last["engine_id"], last["rul"].astype(float), strict=True))
    alerts = await low_rul_alerts(conn, latest, store, settings)
    return {
        "inserted": len(new),
        "engines": [{"engine_id": e, "rul": round(r, 1)} for e, r in latest.items()],
        "alerts": alerts,
    }


async def low_rul_alerts(conn: AsyncConnection, latest: dict[str, float], store: ModelStore, settings: Settings) -> int:
    champ = store.current().champion
    rows = [
        {
            "e": e,
            "sev": "critical" if r <= settings.maintenance_threshold / 2 else "warning",
            "title": f"{e}: about {r:.0f} cycles of life left",
            "details": json.dumps(
                {
                    "rul": round(r, 1),
                    "threshold": settings.maintenance_threshold,
                    "model_version": champ.version if champ else None,
                }
            ),
        }
        for e, r in latest.items()
        if r <= settings.maintenance_threshold
    ]
    if not rows:
        return 0
    created = 0
    for row in rows:
        res = await conn.execute(
            text(
                "INSERT INTO alerts (kind, severity, engine_id, title, details) "
                "SELECT 'low_rul', :sev, :e, :title, CAST(:details AS jsonb) FROM engines "
                "WHERE id = :e AND status = 'in_service' "
                "ON CONFLICT (engine_id) WHERE kind = 'low_rul' AND acknowledged_at IS NULL DO NOTHING RETURNING id"
            ),
            row,
        )
        created += len(res.fetchall())
    return created


async def record_outcome(
    conn: AsyncConnection, eid: str, removed_cycle: int, failure_cycle: int | None, actor: str
) -> dict[str, Any]:
    """An engine left service: removed at a shop visit (failure cycle estimated at teardown) or ran to failure."""
    status = "failed" if failure_cycle is not None and failure_cycle <= removed_cycle else "removed"
    res = await conn.execute(
        text(
            "UPDATE engines SET status = :s, removed_cycle = :r, failure_cycle = :f, updated_at = now() "
            "WHERE id = :e RETURNING id"
        ),
        {"s": status, "r": removed_cycle, "f": failure_cycle, "e": eid},
    )
    if res.first() is None:
        raise KeyError(eid)
    await conn.execute(
        text(
            "UPDATE alerts SET acknowledged_by = :a, acknowledged_at = now() "
            "WHERE engine_id = :e AND kind = 'low_rul' AND acknowledged_at IS NULL"
        ),
        {"a": actor, "e": eid},
    )
    await audit(
        conn,
        actor,
        "engine_outcome",
        eid,
        {"status": status, "removed_cycle": removed_cycle, "failure_cycle": failure_cycle},
    )
    return {"engine_id": eid, "status": status}


# --- views -----------------------------------------------------------------------------------------------
LATEST = """
SELECT DISTINCT ON (engine_id, alias) engine_id, alias, cycle, rul, model_version
FROM predictions ORDER BY engine_id, alias, cycle DESC
"""


async def fleet(conn: AsyncConnection, settings: Settings) -> dict[str, Any]:
    engines = (
        (
            await conn.execute(
                text(
                    "SELECT id, aircraft, position, status, last_cycle, source, removed_cycle, failure_cycle "
                    "FROM engines ORDER BY id"
                )
            )
        )
        .mappings()
        .all()
    )
    preds = (await conn.execute(text(LATEST))).mappings().all()
    trend = (
        (
            await conn.execute(
                text(
                    "SELECT p.engine_id, p.rul FROM predictions p JOIN engines e ON e.id = p.engine_id "
                    "WHERE p.alias = 'champion' AND p.cycle = greatest(e.last_cycle - 20, 1)"
                )
            )
        )
        .mappings()
        .all()
    )
    open_alerts = (
        (
            await conn.execute(
                text(
                    "SELECT engine_id, count(*) n FROM alerts WHERE acknowledged_at IS NULL AND engine_id IS NOT NULL "
                    "GROUP BY engine_id"
                )
            )
        )
        .mappings()
        .all()
    )
    by = {(p["engine_id"], p["alias"]): p for p in preds}
    ago = {t["engine_id"]: t["rul"] for t in trend}
    alerts = {a["engine_id"]: a["n"] for a in open_alerts}
    out = []
    for e in engines:
        c, s = by.get((e["id"], "champion")), by.get((e["id"], "challenger"))
        rul = float(c["rul"]) if c else None
        out.append(
            {
                **dict(e),
                "rul": None if rul is None else round(rul, 1),
                "challenger_rul": None if s is None else round(float(s["rul"]), 1),
                "rul_20_cycles_ago": None if e["id"] not in ago else round(float(ago[e["id"]]), 1),
                "band": risk_band(rul, settings.maintenance_threshold)
                if e["status"] in ("in_service", "maintenance_scheduled")
                else e["status"],
                "open_alerts": int(alerts.get(e["id"], 0)),
                "model_version": c["model_version"] if c else None,
            }
        )
    active = [e for e in out if e["status"] in ("in_service", "maintenance_scheduled")]
    counts = {b: sum(e["band"] == b for e in active) for b in ("critical", "plan", "watch", "healthy")}
    return {
        "threshold": settings.maintenance_threshold,
        "engines": out,
        "counts": counts,
        "in_service": len(active),
        "retired": len(out) - len(active),
    }


async def engine_detail(
    conn: AsyncConnection, eid: str, store: ModelStore, settings: Settings
) -> dict[str, Any] | None:
    e = (await conn.execute(text("SELECT * FROM engines WHERE id = :e"), {"e": eid})).mappings().first()
    if e is None:
        return None
    hist = await history(conn, [eid])
    preds = (
        (
            await conn.execute(
                text("SELECT cycle, alias, rul, model_version FROM predictions WHERE engine_id = :e ORDER BY cycle"),
                {"e": eid},
            )
        )
        .mappings()
        .all()
    )
    actions = (
        (
            await conn.execute(
                text(
                    "SELECT action, planned_cycle, note, rul_at_decision, model_version, actor, created_at "
                    "FROM maintenance_actions WHERE engine_id = :e ORDER BY id DESC"
                ),
                {"e": eid},
            )
        )
        .mappings()
        .all()
    )
    alerts = (
        (
            await conn.execute(
                text(
                    "SELECT id, kind, severity, title, created_at, acknowledged_by, acknowledged_at FROM alerts "
                    "WHERE engine_id = :e ORDER BY id DESC LIMIT 20"
                ),
                {"e": eid},
            )
        )
        .mappings()
        .all()
    )
    loaded = store.current()
    explanation: list[dict[str, Any]] = []
    sensors = loaded.champion.preprocessor.sensors if loaded.champion else []
    if loaded.champion is not None and not hist.empty:
        explanation = loaded.champion.explain(hist[["unit", *COLUMNS[1:]]])
    truth = None
    if e["failure_cycle"] is not None:
        truth = [
            {"cycle": int(c), "rul": min(int(e["failure_cycle"]) - int(c), settings.rul_cap)} for c in hist["cycle"]
        ]
    latest = next((p for p in reversed(preds) if p["alias"] == "champion"), None)
    return {
        "engine": dict(e),
        "sensors": sensors,
        "band": risk_band(latest["rul"] if latest else None, settings.maintenance_threshold),
        "history": {"cycle": hist["cycle"].tolist(), **{s: hist[s].round(4).tolist() for s in sensors}},
        "predictions": [dict(p) for p in preds],
        "truth": truth,
        "explanation": explanation,
        "explained_by": loaded.champion.kind if loaded.champion else None,
        "actions": [dict(a) for a in actions],
        "alerts": [dict(a) for a in alerts],
        "threshold": settings.maintenance_threshold,
        "cap": settings.rul_cap,
    }


async def shadow_report(conn: AsyncConnection, settings: Settings) -> dict[str, Any]:
    """Champion vs challenger on the same cycles. Accuracy only where the outcome is known (engine left service
    with a failure cycle); agreement everywhere."""
    rows = (
        (
            await conn.execute(
                text(
                    "SELECT p.engine_id, p.cycle, p.alias, p.model_version, p.rul, e.failure_cycle, e.status "
                    "FROM predictions p JOIN engines e ON e.id = p.engine_id"
                )
            )
        )
        .mappings()
        .all()
    )
    df = pd.DataFrame([dict(r) for r in rows])
    if df.empty:
        return {"pairs": [], "agreement": None}
    pairs = []
    for (cv, sv), _ in (
        df.pivot_table(index=["engine_id", "cycle"], columns="alias", values="model_version", aggfunc="first")
        .dropna()
        .groupby(["champion", "challenger"])
    ):
        champ = df[(df["alias"] == "champion") & (df["model_version"] == cv)]
        chall = df[(df["alias"] == "challenger") & (df["model_version"] == sv)]
        both = champ.merge(chall[["engine_id", "cycle", "rul"]], on=["engine_id", "cycle"], suffixes=("", "_ch"))
        known = both[both["failure_cycle"].notna()].copy()
        entry: dict[str, Any] = {
            "champion": cv,
            "challenger": sv,
            "cycles": len(both),
            "engines": int(both["engine_id"].nunique()),
            "mean_abs_diff": round(float((both["rul"] - both["rul_ch"]).abs().mean()), 2),
            "band_disagreement": round(
                float(
                    (
                        (both["rul"] <= settings.maintenance_threshold)
                        != (both["rul_ch"] <= settings.maintenance_threshold)
                    ).mean()
                ),
                4,
            ),
        }
        if len(known):
            y = np.minimum(known["failure_cycle"].to_numpy(float) - known["cycle"].to_numpy(float), settings.rul_cap)
            near = y <= settings.maintenance_threshold * 2  # the decisions that matter
            entry["outcomes"] = {
                "engines": int(known["engine_id"].nunique()),
                "cycles": len(known),
                "champion": {
                    "rmse": rmse(y, known["rul"]),
                    "rmse_near_failure": rmse(y[near], known["rul"][near]) if near.any() else None,
                    "late_share": late_share(y, known["rul"]),
                },
                "challenger": {
                    "rmse": rmse(y, known["rul_ch"]),
                    "rmse_near_failure": rmse(y[near], known["rul_ch"][near]) if near.any() else None,
                    "late_share": late_share(y, known["rul_ch"]),
                },
            }
            last = known.sort_values("cycle").groupby("engine_id").tail(1)
            y_last = np.minimum(last["failure_cycle"].to_numpy(float) - last["cycle"].to_numpy(float), 10**6)
            entry["outcomes"]["champion"]["nasa_score_at_removal"] = nasa_score(y_last, last["rul"])
            entry["outcomes"]["challenger"]["nasa_score_at_removal"] = nasa_score(y_last, last["rul_ch"])
        pairs.append(entry)
    return {"pairs": pairs, "threshold": settings.maintenance_threshold, "cap": settings.rul_cap}
