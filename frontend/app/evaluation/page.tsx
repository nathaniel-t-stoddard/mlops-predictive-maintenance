"use client";

import { useQuery } from "@tanstack/react-query";
import { Empty, ErrorState, Loading, PageHeader, Panel, PassFail } from "@/components/ui/States";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { kindName, pct, when } from "@/lib/format";
import type { BenchReport, EvalReport } from "@/lib/types";

const MODEL_ORDER = ["naive", "linear", "lgbm", "cnn"];
const modelLabel = (k: string) => (k === "naive" ? "Naive (predict the mean)" : kindName(k));

export default function EvaluationPage() {
  const { ready, username } = useAuth();
  const q = useQuery({
    queryKey: ["evaluation", username],
    queryFn: () => api<{ latest: EvalReport | null; bench: BenchReport | null }>("/api/evaluation"),
    enabled: ready,
  });
  if (!ready || q.isLoading) return <Loading label="Loading evaluation" />;
  if (q.error) return <ErrorState error={q.error} />;
  const report = q.data?.latest;
  const bench = q.data?.bench;
  return (
    <>
      <PageHeader title="Evaluation">
        Measured, not claimed. Accuracy is scored the official C-MAPSS way: one estimate per test engine at its last
        recorded cycle, against the true remaining life. The test sets are never used for tuning or for the promotion
        gate.
      </PageHeader>
      {!report ? (
        <Empty>
          No evaluation report yet. Run <code className="num">make eval</code> to write docs/eval/latest.json.
        </Empty>
      ) : (
        <Report report={report} />
      )}
      <div className="mt-6">{bench ? <Bench bench={bench} /> : null}</div>
    </>
  );
}

function Report({ report }: { report: EvalReport }) {
  const subsets = Object.entries(report.accuracy);
  const lit = report.literature?.rows.filter((r) => r.dataset in report.accuracy) ?? [];
  return (
    <div className="grid gap-6">
      <Panel title="Accuracy on the official test sets" aside={`${report.data}, ${when(report.generated_at)}`}>
        <div className="overflow-x-auto">
          <table className="data-table w-full">
            <thead>
              <tr>
                <th scope="col">Subset</th>
                <th scope="col">Model</th>
                <th scope="col" className="text-right">
                  RMSE (cycles)
                </th>
                <th scope="col" className="text-right">
                  NASA score
                </th>
                <th scope="col" className="text-right">
                  Late by more than 10
                </th>
              </tr>
            </thead>
            <tbody>
              {subsets.flatMap(([name, sub]) => {
                const models = MODEL_ORDER.flatMap((k) => {
                  const m = sub.models[k];
                  return m ? [{ k, m }] : [];
                });
                const best = Math.min(...models.filter(({ k }) => k !== "naive").map(({ m }) => m.rmse));
                return models.map(({ k, m }, i) => {
                  return (
                    <tr key={`${name}-${k}`}>
                      {i === 0 ? (
                        <th scope="rowgroup" rowSpan={models.length} className="align-top">
                          <span className="num">{name}</span>
                          <span className="block text-muted text-xs">
                            {sub.test_engines} test engines, {sub.regimes} operating{" "}
                            {sub.regimes === 1 ? "condition" : "conditions"}
                          </span>
                        </th>
                      ) : null}
                      <td className={k === "naive" ? "text-muted" : ""}>{modelLabel(k)}</td>
                      <td className={`num text-right ${m.rmse === best ? "text-cyan" : ""}`}>{m.rmse.toFixed(2)}</td>
                      <td className="num text-right">{Math.round(m.nasa_score).toLocaleString()}</td>
                      <td className="num text-right">{pct(m.late_share)}</td>
                    </tr>
                  );
                });
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-muted text-xs">
          NASA score penalises late estimates more than early ones (lower is better). Best RMSE per subset in cyan.
        </p>
      </Panel>

      {lit.length ? (
        <Panel title="Published results on the same test sets" aside="for context, not a leaderboard">
          <table className="data-table w-full">
            <thead>
              <tr>
                <th scope="col">Method</th>
                <th scope="col">Subset</th>
                <th scope="col" className="text-right">
                  RMSE
                </th>
                <th scope="col" className="text-right">
                  NASA score
                </th>
              </tr>
            </thead>
            <tbody>
              {lit.map((r) => (
                <tr key={`${r.method}-${r.dataset}`}>
                  <td>{r.method}</td>
                  <td className="num">{r.dataset}</td>
                  <td className="num text-right">{r.rmse.toFixed(2)}</td>
                  <td className="num text-right">{r.nasa_score.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-muted text-xs">
            As tabulated in {report.literature?.source}. Papers differ in preprocessing and in how many runs they
            average.
          </p>
        </Panel>
      ) : null}

      {report.drift ? <Drift d={report.drift} /> : null}

      <Panel title="Release gates" aside={`${report.seconds}s on ${report.hardware}`}>
        <ul className="grid gap-1.5 text-sm">
          {report.gates.map((g) => (
            <li key={g.name} className="flex flex-wrap items-baseline gap-x-3">
              <PassFail passed={g.passed} />
              <span>{g.name}</span>
              <span className="num text-muted text-xs">{g.detail}</span>
            </li>
          ))}
        </ul>
        <p className="mt-3 text-muted text-xs">
          Reproduce with <code className="num">{report.command}</code>
        </p>
      </Panel>
    </div>
  );
}

function RateRow({ label, value }: { label: string; value: number }) {
  return (
    <tr>
      <td>{label}</td>
      <td className="w-1/2">
        <div className="flex items-center gap-2">
          <div className="h-2 flex-1 rounded-[2px] bg-panel-2" aria-hidden>
            <div className="h-2 rounded-[2px] bg-cyan" style={{ width: `${value * 100}%` }} />
          </div>
          <span className="num w-12 text-right">{pct(value)}</span>
        </div>
      </td>
    </tr>
  );
}

function Drift({ d }: { d: NonNullable<EvalReport["drift"]> }) {
  return (
    <Panel title="Drift detection" aside={`${d.dataset}, ${d.windows} windows of ${d.engines_per_window} test engines`}>
      <p className="mb-4 text-sm">
        False alarms on clean windows:{" "}
        <span className={`num ${d.clean.alert_rate <= 0.05 ? "text-green" : "text-red"}`}>
          {pct(d.clean.alert_rate)}
        </span>
        <span className="text-muted"> (warn or alert: {pct(d.clean.warn_or_alert_rate)})</span>
      </p>
      <div className="grid gap-6 md:grid-cols-2">
        <table className="data-table w-full">
          <caption className="mb-2 text-left text-muted text-xs">
            Sensor bias on 30% of engines, in training standard deviations
          </caption>
          <tbody>
            {Object.entries(d.bias).map(([k, v]) => (
              <RateRow key={k} label={`${k} SD`} value={v} />
            ))}
          </tbody>
        </table>
        <table className="data-table w-full">
          <caption className="mb-2 text-left text-muted text-xs">
            Share of cycles flown at conditions the model never saw
          </caption>
          <tbody>
            {Object.entries(d.new_conditions).map(([k, v]) => (
              <RateRow key={k} label={pct(Number(k))} value={v} />
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

function Bench({ bench }: { bench: BenchReport }) {
  return (
    <Panel title="Latency and throughput" aside={`${bench.hardware}, ${when(bench.generated_at)}`}>
      <table className="data-table w-full">
        <thead>
          <tr>
            <th scope="col">Path</th>
            <th scope="col" className="text-right">
              p50
            </th>
            <th scope="col" className="text-right">
              p95
            </th>
            <th scope="col" className="text-right">
              Throughput
            </th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(bench.models).map(([alias, m]) => (
            <tr key={alias}>
              <td>
                Score one engine, {alias} v{m.version} ({kindName(m.kind)})
              </td>
              <td className="num text-right">{m.single_engine.p50_ms} ms</td>
              <td className="num text-right">{m.single_engine.p95_ms} ms</td>
              <td className="num text-right">{m.batch_100.engines_per_s} engines/s</td>
            </tr>
          ))}
          {bench.http ? (
            <tr>
              <td>POST /api/predict, champion plus shadow</td>
              <td className="num text-right">{bench.http.sequential.p50_ms} ms</td>
              <td className="num text-right">{bench.http.sequential.p95_ms} ms</td>
              <td className="num text-right">
                {bench.http.concurrent.requests_per_s} req/s ({bench.http.concurrent.clients} clients)
              </td>
            </tr>
          ) : null}
          {bench.ingest ? (
            <tr>
              <td>Telemetry ingest, {bench.ingest.fleet} engines per tick</td>
              <td className="num text-right">{bench.ingest.per_tick.p50_ms} ms</td>
              <td className="num text-right">{bench.ingest.per_tick.p95_ms} ms</td>
              <td className="num text-right">{bench.ingest.cycles_per_s} cycles/s</td>
            </tr>
          ) : null}
        </tbody>
      </table>
      <p className="mt-3 text-muted text-xs">
        Reproduce with <code className="num">{bench.command}</code>
      </p>
    </Panel>
  );
}
