import { featureLabel } from "@/lib/format";
import type { Contribution, SensorDrift } from "@/lib/types";

/** Why the estimate is what it is: each feature's push up (more life) or down (less life) from the baseline. */
export function ContributionBars({ items, cap }: { items: Contribution[]; cap: number }) {
  const base = items.find((i) => i.feature === "baseline");
  const other = items.find((i) => i.feature === "other");
  const parts = items.filter((i) => i.feature !== "baseline" && i.feature !== "other");
  const max = Math.max(...parts.map((p) => Math.abs(p.contribution)), 1);
  const total =
    (base?.contribution ?? 0) + (other?.contribution ?? 0) + parts.reduce((s, p) => s + p.contribution, 0);
  return (
    <div>
      <p className="mb-3 text-muted text-xs">
        Starts from the fleet average of <span className="num text-text">{(base?.contribution ?? 0).toFixed(0)}</span>{" "}
        cycles. Bars pointing left take life away, bars pointing right add it.
      </p>
      <ul className="flex flex-col gap-1.5">
        {parts.map((p) => {
          const w = (Math.abs(p.contribution) / max) * 50;
          const neg = p.contribution < 0;
          return (
            <li key={p.feature} className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)_3.5rem] items-center gap-3">
              <span className="truncate text-sm" title={p.feature}>
                {featureLabel(p.feature)}
              </span>
              <span className="relative h-3.5" aria-hidden>
                <span className="absolute inset-y-0 left-1/2 w-px bg-rule" />
                <span
                  className="absolute inset-y-0 rounded-[2px]"
                  style={{
                    left: neg ? `${50 - w}%` : "50%",
                    width: `${w}%`,
                    background: neg ? "var(--color-amber)" : "var(--color-green)",
                  }}
                />
              </span>
              <span className={`num text-right text-sm ${neg ? "text-amber" : "text-green"}`}>
                {p.contribution > 0 ? "+" : ""}
                {p.contribution.toFixed(1)}
              </span>
            </li>
          );
        })}
      </ul>
      <p className="mt-3 text-muted text-xs">
        Shown: the {parts.length} largest effects.
        {other?.value ? (
          <>
            {" "}
            The other <span className="num">{other.value}</span> features add{" "}
            <span className="num">{other.contribution.toFixed(1)}</span>.
          </>
        ) : null}{" "}
        All effects together give{" "}
        <span className="num text-text">{Math.min(Math.max(total, 0), cap).toFixed(0)}</span> cycles.
      </p>
    </div>
  );
}

/** Population stability per sensor against the age-matched training reference, with calibrated thresholds. */
export function PsiBars({ sensors, names }: { sensors: SensorDrift[]; names: Record<string, string> }) {
  const max = Math.max(...sensors.map((s) => Math.max(s.psi, s.psi_alert ?? 0.25)), 0.3) * 1.08;
  const color = { ok: "var(--color-green)", warn: "var(--color-amber)", alert: "var(--color-red)" };
  return (
    <ul className="flex flex-col gap-2">
      {[...sensors]
        .sort((a, b) => a.sensor.localeCompare(b.sensor, undefined, { numeric: true }))
        .map((s) => (
          <li key={s.sensor} className="grid grid-cols-[11rem_minmax(0,1fr)_7rem] items-center gap-3 text-sm">
            <span className="truncate" title={names[s.sensor] ?? s.sensor}>
              <span className="num">{s.sensor}</span> <span className="text-muted">{names[s.sensor] ?? ""}</span>
            </span>
            <span className="relative h-3" aria-hidden>
              <span className="absolute inset-0 rounded-[2px] bg-panel-2" />
              <span
                className="absolute inset-y-0 left-0 rounded-[2px]"
                style={{ width: `${(s.psi / max) * 100}%`, background: color[s.status] }}
              />
              {s.psi_warn !== undefined ? (
                <span
                  className="absolute -inset-y-0.5 w-px bg-amber"
                  style={{ left: `${(s.psi_warn / max) * 100}%` }}
                />
              ) : null}
              {s.psi_alert !== undefined ? (
                <span className="absolute -inset-y-0.5 w-px bg-red" style={{ left: `${(s.psi_alert / max) * 100}%` }} />
              ) : null}
            </span>
            <span className="text-right">
              <span className="num">{s.psi.toFixed(2)}</span>{" "}
              <span style={{ color: color[s.status] }}>{s.status === "ok" ? "ok" : s.status}</span>
            </span>
          </li>
        ))}
    </ul>
  );
}
