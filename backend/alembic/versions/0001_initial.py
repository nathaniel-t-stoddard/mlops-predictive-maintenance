"""Initial schema: engines, sensor cycles, predictions (champion and shadow), drift reports, alerts,
retraining requests, maintenance actions, and a hash-chained audit log.

Revision ID: 0001
"""

from __future__ import annotations

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

SENSOR_COLUMNS = ",\n".join(f"    s{i} double precision NOT NULL" for i in range(1, 22))

SCHEMA = f"""
CREATE TABLE engines (
    id              text PRIMARY KEY,
    source_unit     integer NOT NULL,
    source          text NOT NULL,
    aircraft        text NOT NULL,
    position        smallint NOT NULL,
    status          text NOT NULL DEFAULT 'in_service',
    installed_at    timestamptz NOT NULL DEFAULT now(),
    last_cycle      integer NOT NULL DEFAULT 0,
    removed_cycle   integer,
    failure_cycle   integer,
    updated_at      timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT engine_status CHECK (status IN ('in_service', 'maintenance_scheduled', 'removed', 'failed'))
);

CREATE TABLE cycles (
    engine_id   text NOT NULL REFERENCES engines(id),
    cycle       integer NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now(),
    setting1    double precision NOT NULL,
    setting2    double precision NOT NULL,
    setting3    double precision NOT NULL,
{SENSOR_COLUMNS},
    PRIMARY KEY (engine_id, cycle)
);
CREATE INDEX cycles_received_idx ON cycles (received_at DESC);

CREATE TABLE predictions (
    id              bigserial PRIMARY KEY,
    engine_id       text NOT NULL REFERENCES engines(id),
    cycle           integer NOT NULL,
    alias           text NOT NULL,
    model_version   text NOT NULL,
    model_kind      text NOT NULL,
    rul             double precision NOT NULL,
    latency_ms      double precision,
    created_at      timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT prediction_alias CHECK (alias IN ('champion', 'challenger')),
    UNIQUE (engine_id, cycle, alias, model_version)
);
CREATE INDEX predictions_engine_idx ON predictions (engine_id, alias, cycle DESC);

CREATE TABLE drift_reports (
    id              bigserial PRIMARY KEY,
    created_at      timestamptz NOT NULL DEFAULT now(),
    model_version   text NOT NULL,
    status          text NOT NULL,
    rows            integer NOT NULL,
    max_psi         double precision NOT NULL,
    outside_envelope double precision NOT NULL,
    report          jsonb NOT NULL
);

CREATE TABLE alerts (
    id              bigserial PRIMARY KEY,
    created_at      timestamptz NOT NULL DEFAULT now(),
    kind            text NOT NULL,
    severity        text NOT NULL,
    engine_id       text REFERENCES engines(id),
    title           text NOT NULL,
    details         jsonb NOT NULL DEFAULT '{{}}',
    acknowledged_by text,
    acknowledged_at timestamptz,
    CONSTRAINT alert_kind CHECK (kind IN ('low_rul', 'drift', 'envelope', 'retrain', 'promotion')),
    CONSTRAINT alert_severity CHECK (severity IN ('info', 'warning', 'critical'))
);
CREATE INDEX alerts_open_idx ON alerts (acknowledged_at, created_at DESC);
-- one open low-RUL alert per engine
CREATE UNIQUE INDEX alerts_one_open_low_rul ON alerts (engine_id) WHERE kind = 'low_rul' AND acknowledged_at IS NULL;

CREATE TABLE retrain_requests (
    id              bigserial PRIMARY KEY,
    created_at      timestamptz NOT NULL DEFAULT now(),
    requested_by    text NOT NULL,
    reason          text NOT NULL,
    status          text NOT NULL DEFAULT 'pending',
    started_at      timestamptz,
    finished_at     timestamptz,
    result          jsonb,
    CONSTRAINT retrain_status CHECK (status IN ('pending', 'running', 'done', 'failed'))
);
-- at most one retraining queued or running at a time
CREATE UNIQUE INDEX retrain_one_active ON retrain_requests ((true)) WHERE status IN ('pending', 'running');

CREATE TABLE maintenance_actions (
    id              bigserial PRIMARY KEY,
    engine_id       text NOT NULL REFERENCES engines(id),
    action          text NOT NULL,
    planned_cycle   integer,
    note            text NOT NULL DEFAULT '',
    rul_at_decision double precision,
    model_version   text,
    actor           text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT maintenance_action CHECK (action IN ('schedule', 'cancel', 'remove'))
);

-- Append-only, hash-chained audit log: each row's hash covers the previous row's hash, so editing or deleting
-- history breaks the chain. The app role can insert and read; a trigger refuses UPDATE and DELETE for everyone.
CREATE TABLE audit_log (
    id          bigserial PRIMARY KEY,
    at          timestamptz NOT NULL DEFAULT now(),
    actor       text NOT NULL,
    action      text NOT NULL,
    subject     text,
    details     jsonb NOT NULL DEFAULT '{{}}',
    prev_hash   text NOT NULL,
    hash        text NOT NULL
);

CREATE FUNCTION audit_log_immutable() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only';
END $$;
CREATE TRIGGER audit_log_no_update BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_immutable();
CREATE TRIGGER audit_log_no_truncate BEFORE TRUNCATE ON audit_log
    FOR EACH STATEMENT EXECUTE FUNCTION audit_log_immutable();

CREATE FUNCTION audit_append(p_actor text, p_action text, p_subject text, p_details jsonb)
RETURNS bigint LANGUAGE plpgsql AS $$
DECLARE
    prev text;
    new_id bigint;
    ts timestamptz := clock_timestamp();
BEGIN
    PERFORM pg_advisory_xact_lock(5405);
    SELECT hash INTO prev FROM audit_log ORDER BY id DESC LIMIT 1;
    prev := coalesce(prev, 'genesis');
    INSERT INTO audit_log (at, actor, action, subject, details, prev_hash, hash)
    VALUES (ts, p_actor, p_action, p_subject, p_details, prev,
            encode(sha256(convert_to(prev || '|' || p_actor || '|' || p_action || '|' || coalesce(p_subject, '')
                   || '|' || p_details::text || '|' || to_char(ts AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US'),
                   'UTF8')), 'hex'))
    RETURNING id INTO new_id;
    RETURN new_id;
END $$;
"""

GRANTS = """
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pdm_app') THEN
        GRANT USAGE ON SCHEMA public TO pdm_app;
        GRANT SELECT, INSERT, UPDATE ON engines, cycles, predictions, drift_reports, alerts, retrain_requests,
            maintenance_actions TO pdm_app;
        GRANT SELECT, INSERT ON audit_log TO pdm_app;
        GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO pdm_app;
        GRANT EXECUTE ON FUNCTION audit_append(text, text, text, jsonb) TO pdm_app;
    END IF;
END $$;
"""

TABLES = (
    "audit_log",
    "maintenance_actions",
    "retrain_requests",
    "alerts",
    "drift_reports",
    "predictions",
    "cycles",
    "engines",
)


def split_sql(script: str) -> list[str]:
    """Split on semicolons outside dollar-quoted bodies and comments (asyncpg runs one statement at a time)."""
    statements, buf, in_dollar, i = [], [], False, 0
    while i < len(script):
        if script.startswith("$$", i):
            in_dollar = not in_dollar
            buf.append("$$")
            i += 2
            continue
        if not in_dollar and script.startswith("--", i):
            end = script.find("\n", i)
            i = len(script) if end == -1 else end
            continue
        ch = script[i]
        if ch == ";" and not in_dollar:
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def upgrade() -> None:
    for statement in [*split_sql(SCHEMA), GRANTS]:
        op.execute(statement)


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS audit_log_no_update ON audit_log")
    op.execute("DROP TRIGGER IF EXISTS audit_log_no_truncate ON audit_log")
    for table in TABLES:
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    op.execute("DROP FUNCTION IF EXISTS audit_log_immutable()")
    op.execute("DROP FUNCTION IF EXISTS audit_append(text, text, text, jsonb)")
