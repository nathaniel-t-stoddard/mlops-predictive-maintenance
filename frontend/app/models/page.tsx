"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Empty, ErrorState, Loading, PageHeader, Panel, PassFail } from "@/components/ui/States";
import { api } from "@/lib/api";
import { hasRole, useAuth } from "@/lib/auth";
import { kindName, pct, when } from "@/lib/format";
import type { GateCheck, Registry, RegistryVersion, ShadowPair } from "@/lib/types";

const CHECK_NAME: Record<string, string> = {
  rmse: "Error (RMSE)",
  nasa_score: "NASA score",
  late_share: "Dangerously late",
  regimes: "Worst operating condition",
  latency_p95_ms: "Latency, p95",
  sanity: "Sane output",
};

function fmtCheck(c: GateCheck, v: number | null): string {
  if (v === null) return "–";
  if (c.name === "late_share") return pct(v, 1);
  if (c.name === "regimes") return `${pct(v, 1)} worse`;
  if (c.name === "latency_p95_ms") return `${v.toFixed(1)} ms`;
  if (c.name === "sanity") return v ? "yes" : "no";
  return v.toFixed(c.name === "nasa_score" ? 0 : 2);
}

export default function ModelsPage() {
  const { ready, username, user } = useAuth();
  const reg = useQuery({
    queryKey: ["registry", username],
    queryFn: () => api<Registry>("/api/registry"),
    enabled: ready,
    refetchInterval: 15_000,
  });
  const shadow = useQuery({
    queryKey: ["shadow", username],
    queryFn: () => api<{ pairs: ShadowPair[]; threshold: number }>("/api/shadow"),
    enabled: ready,
    refetchInterval: 30_000,
  });
  if (!ready || reg.isLoading) return <Loading label="Loading the model registry" />;
  if (reg.error) return <ErrorState error={reg.error} />;
  const r = reg.data!;
  const versions = [...(r.versions ?? [])].reverse();
  const champion = versions.find((v) => v.stage === "champion");
  const challenger = versions.find((v) => v.stage === "challenger");
  const pair = shadow.data?.pairs.find((p) => p.champion === champion?.version && p.challenger === challenger?.version);
  return (
    <>
      <PageHeader title="Models">
        Every trained candidate is a version of <span className="num text-text">{r.name}</span> in the MLflow registry.
        The champion answers; the challenger is scored on the same cycles in shadow and can replace the champion only if
        it passed the promotion gate.{" "}
        {r.mlflow_ui ? (
          <a className="text-cyan underline" href={r.mlflow_ui} target="_blank" rel="noreferrer">
            Open MLflow
          </a>
        ) : (
          "This deployment serves a read-only snapshot of the registry."
        )}
      </PageHeader>

      <div className="mb-6 grid gap-6 lg:grid-cols-2">
        <ServingCard title="Champion" color="var(--color-cyan)" v={champion} r={r} />
        <ServingCard title="Challenger, in shadow" color="var(--color-magenta)" v={challenger} r={r}>
          {challenger ? (
            <PromoteButton v={challenger} enabled={hasRole(user, "ml_engineer") && r.mode === "mlflow"} r={r} />
          ) : null}
        </ServingCard>
      </div>

      {pair ? <ShadowPanel pair={pair} threshold={shadow.data!.threshold} /> : null}

      <Panel title="Version history" aside="Newest first. Gate results are on the held-out engines.">
        {versions.length === 0 ? (
          <Empty>No versions yet. Train with make train.</Empty>
        ) : (
          <ol className="flex flex-col divide-y divide-rule/60">
            {versions.map((v) => (
              <VersionRow key={v.version} v={v} />
            ))}
          </ol>
        )}
      </Panel>
    </>
  );
}

function ServingCard({
  title,
  color,
  v,
  r,
  children,
}: {
  title: string;
  color: string;
  v: RegistryVersion | undefined;
  r: Registry;
  children?: React.ReactNode;
}) {
  return (
    <section className="panel border-l-4 p-4" style={{ borderLeftColor: color }} aria-label={title}>
      <h2 className="text-base">{title}</h2>
      {v ? (
        <>
          <p className="mt-1 text-sm">
            <span className="num text-lg" style={{ color }}>
              v{v.version}
            </span>{" "}
            {kindName(v.kind)}
            <span className="text-muted"> · trained {when(v.created_at)}</span>
          </p>
          <dl className="mt-3 grid grid-cols-4 gap-3 text-sm">
            <Metric label="RMSE" value={v.metrics.rmse?.toFixed(2)} />
            <Metric label="NASA score" value={v.metrics.nasa_score?.toFixed(0)} />
            <Metric label="Late > 10 cycles" value={pct(v.metrics.late_share, 1)} />
            <Metric label="p95 latency" value={`${v.metrics.latency_p95_ms?.toFixed(1)} ms`} />
          </dl>
          {v.gate ? (
            <p className="mt-3 text-muted text-xs">
              Gate against {v.gate.against}: <PassFail passed={v.gate.passed} />
            </p>
          ) : null}
          {children}
        </>
      ) : (
        <p className="mt-2 text-muted text-sm">
          {title.startsWith("Champion") ? "No champion yet." : "No challenger. The next training run will add one."}
        </p>
      )}
      {r.serving && v && r.serving[title.startsWith("Champion") ? "champion" : "challenger"]?.version !== v.version ? (
        <p className="mt-2 text-amber text-xs">Serving is still loading this version.</p>
      ) : null}
    </section>
  );
}

function Metric({ label, value }: { label: string; value: string | undefined }) {
  return (
    <div>
      <dt className="text-muted text-xs">{label}</dt>
      <dd className="num">{value ?? "–"}</dd>
    </div>
  );
}

function PromoteButton({ v, enabled, r }: { v: RegistryVersion; enabled: boolean; r: Registry }) {
  const qc = useQueryClient();
  const [confirming, setConfirming] = useState(false);
  const m = useMutation({
    mutationFn: () => api("/api/registry/promote", { body: { version: v.version } }),
    onSuccess: () => {
      setConfirming(false);
      qc.invalidateQueries();
    },
  });
  const blocked = !v.gate?.passed;
  return (
    <div className="mt-4 text-sm">
      {!confirming ? (
        <button
          type="button"
          className="btn"
          disabled={!enabled || blocked}
          onClick={() => setConfirming(true)}
          aria-describedby="promote-why"
        >
          Promote v{v.version} to champion
        </button>
      ) : (
        <div className="flex flex-wrap items-center gap-3">
          <span>v{v.version} will answer every request from now on.</span>
          <button type="button" className="btn btn-commit" disabled={m.isPending} onClick={() => m.mutate()}>
            Promote
          </button>
          <button type="button" className="text-muted hover:text-text" onClick={() => setConfirming(false)}>
            Keep current champion
          </button>
        </div>
      )}
      <p id="promote-why" className="mt-2 text-muted text-xs">
        {blocked
          ? "It failed the promotion gate, so it stays in shadow."
          : r.mode !== "mlflow"
            ? "Promotion needs the compose stack with MLflow."
            : !enabled
              ? "ML engineers promote models."
              : "Passed the gate against the current champion."}
      </p>
      {m.error ? <p className="mt-1 text-red text-xs">{(m.error as Error).message}</p> : null}
    </div>
  );
}

function ShadowPanel({ pair, threshold }: { pair: ShadowPair; threshold: number }) {
  const o = pair.outcomes;
  return (
    <Panel
      title={`Shadow: v${pair.champion} and v${pair.challenger} on the same cycles`}
      aside={`${pair.cycles.toLocaleString()} cycles from ${pair.engines} engines`}
      className="mb-6"
    >
      <div className="grid gap-6 md:grid-cols-[1fr_1.6fr]">
        <dl className="grid grid-cols-2 gap-3 text-sm">
          <Metric label="Mean gap between estimates" value={`${pair.mean_abs_diff.toFixed(1)} cycles`} />
          <Metric label={`Disagree on the ${threshold}-cycle window`} value={pct(pair.band_disagreement, 1)} />
        </dl>
        {o ? (
          <table className="data-table w-full">
            <caption className="mb-2 text-left text-muted text-xs">
              Against what happened: {o.engines} engines have left service with a known failure cycle.
            </caption>
            <thead>
              <tr>
                <th />
                <th className="text-right!">RMSE</th>
                <th className="text-right!">RMSE, last {threshold * 2} cycles</th>
                <th className="text-right!">Late &gt; 10</th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["Champion", "var(--color-cyan)", o.champion, pair.champion],
                  ["Challenger", "var(--color-magenta)", o.challenger, pair.challenger],
                ] as const
              ).map(([name, color, s, ver]) => (
                <tr key={name}>
                  <td style={{ color }}>
                    {name} v{ver}
                  </td>
                  <td className="num text-right">{s.rmse.toFixed(2)}</td>
                  <td className="num text-right">{s.rmse_near_failure?.toFixed(2) ?? "–"}</td>
                  <td className="num text-right">{pct(s.late_share, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="text-muted text-sm">No engine has left service since shadow scoring began.</p>
        )}
      </div>
    </Panel>
  );
}

function VersionRow({ v }: { v: RegistryVersion }) {
  const [open, setOpen] = useState(v.stage !== null);
  return (
    <li className="py-3">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex w-full flex-wrap items-baseline gap-x-4 gap-y-1 text-left"
      >
        <span className="num w-10 text-lg">v{v.version}</span>
        <span className="w-48">{kindName(v.kind)}</span>
        <span className="num w-28 text-sm">RMSE {v.metrics.rmse?.toFixed(2) ?? "–"}</span>
        <span className="text-sm">{v.gate ? <PassFail passed={v.gate.passed} /> : "–"}</span>
        <span className="text-muted text-sm">
          {v.stage === "champion"
            ? "Champion"
            : v.stage === "challenger"
              ? "Challenger"
              : v.promoted_at
                ? "Retired champion"
                : ""}
        </span>
        <span className="ml-auto text-muted text-xs">{when(v.created_at)}</span>
      </button>
      {open && v.gate ? (
        <table className="data-table mt-3 w-full">
          <caption className="mb-1 text-left text-muted text-xs">Gate against {v.gate.against}</caption>
          <thead>
            <tr>
              <th>Rule</th>
              <th className="text-right!">This version</th>
              <th className="text-right!">Bar</th>
              <th>Result</th>
              <th>Why it matters</th>
            </tr>
          </thead>
          <tbody>
            {v.gate.checks.map((c) => (
              <tr key={c.name}>
                <td>{CHECK_NAME[c.name] ?? c.name}</td>
                <td className="num text-right">{fmtCheck(c, c.candidate)}</td>
                <td className="num text-right">
                  {c.name === "regimes" && c.reference !== null
                    ? `at most ${pct(c.reference, 0)}`
                    : fmtCheck(c, c.reference)}
                </td>
                <td>
                  <PassFail passed={c.passed} />
                </td>
                <td className="text-muted">{c.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </li>
  );
}
