"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { ContributionBars } from "@/components/charts/Bars";
import { Sparkline, TrendPlot } from "@/components/charts/TrendPlot";
import { ErrorState, Loading, Panel, Swatch } from "@/components/ui/States";
import { api } from "@/lib/api";
import { hasRole, useAuth } from "@/lib/auth";
import { BAND_COLOR, BAND_LABEL, cycles, kindName, SENSOR_NAME, when } from "@/lib/format";
import type { EngineDetail } from "@/lib/types";

export default function EnginePage() {
  const { id } = useParams<{ id: string }>();
  const { ready, username, user } = useAuth();
  const q = useQuery({
    queryKey: ["engine", id, username],
    queryFn: () => api<EngineDetail>(`/api/engines/${id}`),
    enabled: ready,
    refetchInterval: 10_000,
  });
  if (!ready || q.isLoading) return <Loading label={`Loading ${id}`} />;
  if (q.error) return <ErrorState error={q.error} />;
  const d = q.data!;
  const e = d.engine;
  const champ = d.predictions.filter((p) => p.alias === "champion");
  const chall = d.predictions.filter((p) => p.alias === "challenger");
  const latest = champ[champ.length - 1];
  const latestCh = chall[chall.length - 1];
  const showShadow = hasRole(user, "ml_engineer", "reliability");
  const versions = [...new Set(champ.map((p) => p.model_version))];
  return (
    <>
      <nav aria-label="Breadcrumb" className="mb-2 text-muted text-sm">
        <Link href="/fleet" className="hover:text-text">
          Fleet
        </Link>{" "}
        / <span className="num">{e.id}</span>
      </nav>
      <header className="mb-6 flex flex-wrap items-end justify-between gap-6">
        <div>
          <h1 className="num text-xl">{e.id}</h1>
          <p className="text-muted text-sm">
            {e.aircraft}, engine {e.position} · {e.last_cycle} cycles flown · source {e.source} unit {e.source_unit}
          </p>
        </div>
        <div className="flex items-end gap-8">
          <div>
            <div className="text-muted text-xs">Remaining life (champion v{latest?.model_version ?? "–"})</div>
            <div className="num text-2xl leading-none" style={{ color: BAND_COLOR[d.band] }}>
              {latest ? cycles(latest.rul) : "–"}
              <span className="ml-2 text-base text-muted">cycles</span>
            </div>
          </div>
          <div className="pb-1">
            <Swatch color={BAND_COLOR[d.band]} label={BAND_LABEL[d.band]} />
          </div>
        </div>
      </header>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="flex min-w-0 flex-col gap-6">
          <Panel
            title="Remaining life, cycle by cycle"
            aside={versions.length > 1 ? `Champion changed: v${versions.join(" → v")}` : undefined}
          >
            <TrendPlot
              yMax={d.cap + 10}
              threshold={d.threshold}
              series={[
                {
                  label: `Champion estimate (v${latest?.model_version ?? "–"})`,
                  color: "var(--color-cyan)",
                  points: champ.map((p) => ({ x: p.cycle, y: p.rul })),
                },
                ...(showShadow
                  ? [
                      {
                        label: `Challenger in shadow (v${latestCh?.model_version ?? "–"})`,
                        color: "var(--color-magenta)",
                        dash: "5 4",
                        width: 1.6,
                        points: chall.map((p) => ({ x: p.cycle, y: p.rul })),
                      },
                    ]
                  : []),
                ...(d.truth
                  ? [
                      {
                        label: "Actual remaining life (known after removal)",
                        color: "#ffffff",
                        width: 1.4,
                        points: d.truth.map((t) => ({ x: t.cycle, y: t.rul })),
                      },
                    ]
                  : []),
              ]}
            />
            {!showShadow ? (
              <p className="mt-2 text-muted text-xs">
                A challenger model is scored in shadow on every cycle; reliability and ML engineers can see it here.
              </p>
            ) : null}
          </Panel>

          <Panel title="Sensor trends" aside="Raw readings, every cycle">
            <div className="grid grid-cols-2 gap-x-6 gap-y-4 md:grid-cols-3 2xl:grid-cols-4">
              {d.sensors.map((s) => (
                <Sparkline key={s} values={d.history[s] ?? []} label={`${s} ${SENSOR_NAME[s] ?? ""}`} />
              ))}
            </div>
          </Panel>
        </div>

        <div className="flex flex-col gap-6">
          <MaintenancePanel d={d} canPlan={hasRole(user, "planner")} />
          <Panel title="Why this estimate" aside={d.explained_by ? kindName(d.explained_by) : undefined}>
            {d.explanation.length ? (
              <ContributionBars items={d.explanation} cap={d.cap} />
            ) : (
              <p className="text-muted text-sm">
                The serving model has no faithful per-feature attribution, so none is shown.
              </p>
            )}
          </Panel>
          {d.actions.length ? (
            <Panel title="Decisions on this engine">
              <ul className="flex flex-col gap-2 text-sm">
                {d.actions.map((a, i) => (
                  <li key={i}>
                    <span className="text-text">
                      {a.action === "schedule" ? "Shop visit scheduled" : "Shop visit cancelled"}
                      {a.planned_cycle ? ` for cycle ${a.planned_cycle}` : ""}
                    </span>
                    <span className="block text-muted text-xs">
                      {a.actor}, {when(a.created_at)} · estimate then {cycles(a.rul_at_decision)} cycles (v
                      {a.model_version}){a.note ? ` · ${a.note}` : ""}
                    </span>
                  </li>
                ))}
              </ul>
            </Panel>
          ) : null}
        </div>
      </div>
    </>
  );
}

function MaintenancePanel({ d, canPlan }: { d: EngineDetail; canPlan: boolean }) {
  const qc = useQueryClient();
  const e = d.engine;
  const latest = [...d.predictions].reverse().find((p) => p.alias === "champion");
  const suggested = latest ? e.last_cycle + Math.max(1, Math.floor(latest.rul - 10)) : e.last_cycle + 1;
  const [planned, setPlanned] = useState<number>(suggested);
  const [note, setNote] = useState("");
  const m = useMutation({
    mutationFn: (action: "schedule" | "cancel") =>
      api(`/api/engines/${e.id}/maintenance`, {
        body: { action, planned_cycle: action === "schedule" ? planned : null, note },
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["engine"] });
      qc.invalidateQueries({ queryKey: ["fleet"] });
      qc.invalidateQueries({ queryKey: ["alerts"] });
    },
  });
  if (e.status === "removed" || e.status === "failed") {
    return (
      <Panel title="Out of service">
        <p className="text-sm">
          {e.status === "failed" ? "Ran to failure" : "Removed for a shop visit"} at cycle{" "}
          <span className="num">{e.removed_cycle}</span>.
          {e.failure_cycle && e.status === "removed" ? (
            <>
              {" "}
              Teardown put failure at cycle <span className="num">{e.failure_cycle}</span>, so it had{" "}
              <span className="num">{e.failure_cycle - (e.removed_cycle ?? 0)}</span> cycles left. The white line on the
              plot is that truth.
            </>
          ) : null}
        </p>
      </Panel>
    );
  }
  return (
    <Panel title="Shop visit">
      {e.status === "maintenance_scheduled" ? (
        <div className="flex flex-col gap-3 text-sm">
          <p>A shop visit is scheduled for this engine.</p>
          {canPlan ? (
            <button type="button" className="btn self-start" disabled={m.isPending} onClick={() => m.mutate("cancel")}>
              Cancel shop visit
            </button>
          ) : null}
        </div>
      ) : canPlan ? (
        <form
          className="flex flex-col gap-3 text-sm"
          onSubmit={(ev) => {
            ev.preventDefault();
            m.mutate("schedule");
          }}
        >
          <label className="flex flex-col gap-1">
            <span className="text-muted text-xs">Remove at cycle (suggested: estimate minus a 10-cycle margin)</span>
            <input
              type="number"
              className="field num"
              min={e.last_cycle + 1}
              value={planned}
              onChange={(ev) => setPlanned(Number(ev.target.value))}
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-muted text-xs">Note (optional)</span>
            <input className="field" maxLength={500} value={note} onChange={(ev) => setNote(ev.target.value)} />
          </label>
          <button type="submit" className="btn btn-commit self-start" disabled={m.isPending}>
            Schedule shop visit
          </button>
        </form>
      ) : (
        <p className="text-muted text-sm">Maintenance planners schedule shop visits. Switch persona to try it.</p>
      )}
      {m.error ? <p className="mt-2 text-red text-sm">{(m.error as Error).message}</p> : null}
      {m.isSuccess ? (
        <p className="mt-2 text-green text-sm" role="status">
          Saved.
        </p>
      ) : null}
    </Panel>
  );
}
