"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { PsiBars } from "@/components/charts/Bars";
import { Empty, ErrorState, Loading, PageHeader, Panel } from "@/components/ui/States";
import { api } from "@/lib/api";
import { hasRole, useAuth } from "@/lib/auth";
import { pct, SENSOR_NAME, when } from "@/lib/format";
import type { Alert, DriftSummary, RetrainRequest, Role } from "@/lib/types";

const STATUS_COLOR = { ok: "var(--color-green)", warn: "var(--color-amber)", alert: "var(--color-red)" };
const STATUS_TEXT = { ok: "No drift", warn: "Watch", alert: "Drift" };
const ACK_ROLES: Record<Alert["kind"], Role[]> = {
  low_rul: ["planner"],
  drift: ["reliability", "ml_engineer"],
  envelope: ["ml_engineer"],
  retrain: ["ml_engineer"],
  promotion: ["ml_engineer"],
};

export default function MonitoringPage() {
  const { ready, username, user } = useAuth();
  const qc = useQueryClient();
  const drift = useQuery({
    queryKey: ["drift", username],
    queryFn: () => api<DriftSummary>("/api/drift"),
    enabled: ready,
    refetchInterval: 10_000,
  });
  const alerts = useQuery({
    queryKey: ["alerts", username],
    queryFn: () => api<Alert[]>("/api/alerts"),
    enabled: ready,
    refetchInterval: 10_000,
  });
  const retrain = useQuery({
    queryKey: ["retrain", username],
    queryFn: () => api<RetrainRequest[]>("/api/retrain"),
    enabled: ready,
    refetchInterval: 10_000,
  });
  const run = useMutation({
    mutationFn: () => api("/api/drift/run", { body: {} }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["drift"] }),
  });
  if (!ready || drift.isLoading) return <Loading label="Loading monitoring" />;
  if (drift.error) return <ErrorState error={drift.error} />;
  const latest = drift.data?.latest;
  const modelAlerts = (alerts.data ?? []).filter((a) => a.kind !== "low_rul");
  return (
    <>
      <PageHeader title="Model monitoring">
        The latest cycles from the whole fleet, compared with what the champion was trained on. A breach of the
        operating envelope queues retraining automatically; drifting sensors go to a reliability engineer, because
        retraining on a faulty sensor would teach the model the fault.
      </PageHeader>

      <div className="mb-6 grid gap-6 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <Panel
          title="Sensor drift"
          aside={
            hasRole(user, "reliability", "ml_engineer") ? (
              <button type="button" className="btn" onClick={() => run.mutate()} disabled={run.isPending}>
                Check now
              </button>
            ) : undefined
          }
        >
          {latest ? (
            <>
              <div className="mb-4 flex flex-wrap items-baseline gap-x-8 gap-y-2">
                <span className="num text-xl" style={{ color: STATUS_COLOR[latest.status] }}>
                  {STATUS_TEXT[latest.status]}
                </span>
                <span className="text-sm">
                  <span className="num">{pct(latest.outside_envelope, 1)}</span>{" "}
                  <span className="text-muted">of cycles outside the training conditions</span>
                </span>
                <span className="text-muted text-sm">
                  {latest.rows.toLocaleString()} cycles from {latest.engines} engines
                </span>
              </div>
              <PsiBars sensors={latest.sensors} names={SENSOR_NAME} />
              <p className="mt-3 text-muted text-xs">
                Population stability index against training data with the same mix of engine ages. Thin marks: the warn
                (amber) and alert (red) levels, calibrated per sensor on held-out engines with no drift.
              </p>
            </>
          ) : (
            <Empty>No drift checks yet. The monitor runs every 20 seconds once telemetry arrives.</Empty>
          )}
          {run.error ? <p className="mt-2 text-red text-sm">{(run.error as Error).message}</p> : null}
        </Panel>

        <div className="flex flex-col gap-6">
          <Panel title="Open model alerts">
            {modelAlerts.length === 0 ? (
              <p className="text-muted text-sm">None.</p>
            ) : (
              <ul className="flex flex-col gap-3">
                {modelAlerts.map((a) => (
                  <AlertItem key={a.id} a={a} canAck={hasRole(user, ...ACK_ROLES[a.kind])} />
                ))}
              </ul>
            )}
          </Panel>
          <RetrainPanel requests={retrain.data ?? []} canRequest={hasRole(user, "ml_engineer")} />
        </div>
      </div>

      <Panel title="Drift history" aside="Oldest to newest">
        <History h={drift.data?.history ?? []} />
      </Panel>
    </>
  );
}

function AlertItem({ a, canAck }: { a: Alert; canAck: boolean }) {
  const qc = useQueryClient();
  const ack = useMutation({
    mutationFn: () => api(`/api/alerts/${a.id}/ack`, { body: {} }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["alerts"] }),
  });
  const color = a.severity === "critical" ? "text-red" : a.severity === "warning" ? "text-amber" : "text-text";
  return (
    <li className="text-sm">
      <p className={color}>{a.title}</p>
      <p className="flex items-center gap-3 text-muted text-xs">
        {when(a.created_at)}
        {canAck ? (
          <button type="button" className="text-cyan hover:underline" onClick={() => ack.mutate()}>
            Acknowledge
          </button>
        ) : null}
      </p>
    </li>
  );
}

function RetrainPanel({ requests, canRequest }: { requests: RetrainRequest[]; canRequest: boolean }) {
  const qc = useQueryClient();
  const [reason, setReason] = useState("");
  const m = useMutation({
    mutationFn: () => api("/api/retrain", { body: { reason } }),
    onSuccess: () => {
      setReason("");
      qc.invalidateQueries({ queryKey: ["retrain"] });
    },
  });
  const active = requests.find((r) => r.status === "pending" || r.status === "running");
  return (
    <Panel title="Retraining">
      {requests.length === 0 ? <p className="text-muted text-sm">No retraining runs yet.</p> : null}
      <ul className="flex flex-col gap-2 text-sm">
        {requests.slice(0, 4).map((r) => (
          <li key={r.id}>
            <span className="num">#{r.id}</span>{" "}
            <span className={r.status === "failed" ? "text-red" : r.status === "done" ? "text-green" : "text-amber"}>
              {r.status}
            </span>{" "}
            <span className="text-muted">
              {r.requested_by}, {when(r.created_at)}
            </span>
            <span className="block text-muted text-xs">{r.reason}</span>
            {r.result && typeof r.result.action === "string" ? (
              <span className="block text-xs">
                {r.result.action}.{" "}
                <Link href="/models" className="text-cyan hover:underline">
                  Review in Models
                </Link>
              </span>
            ) : null}
          </li>
        ))}
      </ul>
      {canRequest && !active ? (
        <form
          className="mt-3 flex gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            m.mutate();
          }}
        >
          <input
            className="field min-w-0 flex-1"
            placeholder="Reason, e.g. new routes added"
            value={reason}
            minLength={3}
            maxLength={300}
            required
            onChange={(e) => setReason(e.target.value)}
            aria-label="Reason for retraining"
          />
          <button type="submit" className="btn" disabled={m.isPending}>
            Retrain
          </button>
        </form>
      ) : null}
      {m.error ? <p className="mt-2 text-red text-xs">{(m.error as Error).message}</p> : null}
    </Panel>
  );
}

function History({ h }: { h: DriftSummary["history"] }) {
  if (h.length === 0) return <p className="text-muted text-sm">No checks yet.</p>;
  const w = 900;
  const ht = 90;
  const maxPsi = Math.max(...h.map((r) => r.max_psi), 0.5);
  const step = w / Math.max(h.length, 1);
  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${w} ${ht + 20}`} className="block w-full" role="img" aria-label="Largest PSI per drift check">
        {h.map((r, i) => {
          const bh = Math.max(2, (r.max_psi / maxPsi) * ht);
          return (
            <rect
              key={r.id}
              x={i * step + 1}
              y={ht - bh}
              width={Math.max(step - 2, 1)}
              height={bh}
              fill={STATUS_COLOR[r.status]}
              opacity={r.outside_envelope > 0.05 ? 1 : 0.75}
            >
              <title>{`${when(r.created_at)}: largest PSI ${r.max_psi.toFixed(2)}, ${pct(r.outside_envelope, 0)} outside envelope`}</title>
            </rect>
          );
        })}
        <text x={0} y={ht + 16} fontSize={12} fill="var(--color-muted)">
          {when(h[0]?.created_at)}
        </text>
        <text x={w} y={ht + 16} fontSize={12} fill="var(--color-muted)" textAnchor="end">
          {when(h[h.length - 1]?.created_at)}
        </text>
      </svg>
      <figcaption className="text-muted text-xs">Bar height: the largest sensor PSI in each check.</figcaption>
    </figure>
  );
}
