"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useMemo, useState } from "react";
import { RulTape } from "@/components/charts/RulTape";
import { Empty, ErrorState, Loading, PageHeader, Panel, Swatch } from "@/components/ui/States";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { BAND_COLOR, BAND_LABEL, cycles, kindName } from "@/lib/format";
import type { Band, Fleet, FleetEngine, Registry } from "@/lib/types";

const CAP = 125;
type Filter = "active" | "window" | "retired";

export default function FleetPage() {
  const { ready, username } = useAuth();
  const fleet = useQuery({
    queryKey: ["fleet", username],
    queryFn: () => api<Fleet>("/api/fleet"),
    enabled: ready,
    refetchInterval: 10_000,
  });
  const registry = useQuery({
    queryKey: ["registry", username],
    queryFn: () => api<Registry>("/api/registry"),
    enabled: ready,
  });
  const [filter, setFilter] = useState<Filter>("window");

  const rows = useMemo(() => {
    const all = fleet.data?.engines ?? [];
    const active = all.filter((e) => e.status === "in_service" || e.status === "maintenance_scheduled");
    const list =
      filter === "retired"
        ? all.filter((e) => e.status === "removed" || e.status === "failed")
        : filter === "window"
          ? active.filter((e) => (e.rul ?? CAP) <= (fleet.data?.threshold ?? 30) * 2)
          : active;
    return [...list].sort((a, b) => (a.rul ?? 1e9) - (b.rul ?? 1e9));
  }, [fleet.data, filter]);

  if (fleet.isLoading || !ready) return <Loading label="Loading the fleet" />;
  if (fleet.error) return <ErrorState error={fleet.error} />;
  const data = fleet.data;
  if (!data || data.engines.length === 0) {
    return (
      <Empty>
        No engines yet. Load the demo fleet with <code>make seed</code>, or stream telemetry with{" "}
        <code>make simulate</code>.
      </Empty>
    );
  }
  const active = data.engines.filter((e) => e.status === "in_service" || e.status === "maintenance_scheduled");
  const champ = registry.data?.serving.champion;
  return (
    <>
      <PageHeader title="Fleet remaining life">
        {data.in_service} engines in service. Estimates from model v{champ?.version ?? "?"} ({kindName(champ?.kind)}),
        updated as each flight cycle arrives.
      </PageHeader>

      <section className="panel mb-6 px-5 pt-4 pb-4" aria-labelledby="tape-title">
        <div className="mb-1 flex flex-wrap items-baseline justify-between gap-4">
          <h2 id="tape-title" className="text-base">
            Who needs a shop visit, and when
          </h2>
          <div className="flex gap-5 text-sm">
            {(["critical", "plan", "watch", "healthy"] as const).map((b) => (
              <span key={b} className="inline-flex items-baseline gap-2">
                <Swatch color={BAND_COLOR[b]} label={BAND_LABEL[b]} />
                <span className="num text-lg">{data.counts[b]}</span>
              </span>
            ))}
          </div>
        </div>
        <RulTape engines={active} threshold={data.threshold} cap={CAP} />
      </section>

      <Panel
        title="Engines"
        aside={
          <fieldset className="m-0 flex gap-1 border-0 p-0">
            <legend className="sr-only">Show</legend>
            {(
              [
                ["window", `Inside ${data.threshold * 2} cycles`],
                ["active", "All in service"],
                ["retired", `Retired (${data.retired})`],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                aria-pressed={filter === value}
                onClick={() => setFilter(value)}
                className={`rounded-md px-2.5 py-1 text-sm ${filter === value ? "bg-panel-2 text-text" : "text-muted hover:text-text"}`}
              >
                {label}
              </button>
            ))}
          </fieldset>
        }
      >
        {rows.length === 0 ? (
          <Empty>No engines in this view.</Empty>
        ) : (
          <table className="data-table w-full">
            <thead>
              <tr>
                <th>Engine</th>
                <th>Aircraft</th>
                <th className="text-right!">Cycles flown</th>
                <th className="text-right!">Remaining life</th>
                <th className="text-right!">Change, last 20</th>
                <th>Band</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((e) => (
                <EngineRow key={e.id} e={e} />
              ))}
            </tbody>
          </table>
        )}
      </Panel>
    </>
  );
}

function EngineRow({ e }: { e: FleetEngine }) {
  const delta = e.rul !== null && e.rul_20_cycles_ago !== null ? e.rul - e.rul_20_cycles_ago : null;
  return (
    <tr>
      <td>
        <Link href={`/engines/${e.id}`} className="num text-cyan hover:underline">
          {e.id}
        </Link>
      </td>
      <td className="num">
        {e.aircraft} <span className="text-muted">#{e.position}</span>
      </td>
      <td className="num text-right">{e.last_cycle}</td>
      <td className="num text-right">{e.rul === null ? "–" : `${cycles(e.rul)}${e.rul >= CAP ? "+" : ""}`}</td>
      <td className="num text-right text-muted">
        {delta === null ? "–" : `${delta > 0 ? "+" : ""}${delta.toFixed(0)}`}
      </td>
      <td>
        <Swatch color={BAND_COLOR[e.band as Band]} label={BAND_LABEL[e.band as Band]} />
      </td>
      <td className="text-muted">
        {e.status === "maintenance_scheduled"
          ? "Shop visit scheduled"
          : e.status === "in_service"
            ? e.open_alerts
              ? "Needs a decision"
              : "On wing"
            : e.status === "failed"
              ? `Ran to failure at ${e.removed_cycle}`
              : `Removed at ${e.removed_cycle}${e.failure_cycle ? `, failure due ${e.failure_cycle}` : ""}`}
      </td>
    </tr>
  );
}
