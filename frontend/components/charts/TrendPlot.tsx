/** Engine-trend plot: remaining life against cycles flown, in trend-monitoring colours (DESIGN.md). */

export interface Series {
  label: string;
  points: { x: number; y: number }[];
  color: string;
  dash?: string;
  width?: number;
}

const W = 900;
const H = 300;
const M = { l: 44, r: 16, t: 14, b: 34 };

export function TrendPlot({
  series,
  yMax,
  threshold,
  xLabel = "Cycles flown",
  yLabel = "Remaining cycles",
}: {
  series: Series[];
  yMax: number;
  threshold?: number;
  xLabel?: string;
  yLabel?: string;
}) {
  const xs = series.flatMap((s) => s.points.map((p) => p.x));
  const x0 = Math.min(...xs, 1);
  const x1 = Math.max(...xs, x0 + 1);
  const sx = (v: number) => M.l + ((v - x0) / (x1 - x0)) * (W - M.l - M.r);
  const sy = (v: number) => M.t + (1 - Math.min(v, yMax) / yMax) * (H - M.t - M.b);
  const xTicks = niceTicks(x0, x1, 6);
  const yTicks = niceTicks(0, yMax, 5);
  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label={describe(series)}>
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} stroke="var(--color-rule)" strokeOpacity={0.6} />
            <text x={M.l - 8} y={sy(t) + 4} textAnchor="end" fontSize={12} fill="var(--color-muted)" className="num">
              {t}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text
            key={`x${t}`}
            x={sx(t)}
            y={H - M.b + 18}
            textAnchor="middle"
            fontSize={12}
            fill="var(--color-muted)"
            className="num"
          >
            {t}
          </text>
        ))}
        <text x={W - M.r} y={H - 4} textAnchor="end" fontSize={12} fill="var(--color-muted)">
          {xLabel}
        </text>
        <text x={M.l} y={10} fontSize={12} fill="var(--color-muted)">
          {yLabel}
        </text>
        {threshold !== undefined ? (
          <line
            x1={M.l}
            x2={W - M.r}
            y1={sy(threshold)}
            y2={sy(threshold)}
            stroke="var(--color-amber)"
            strokeDasharray="2 4"
          />
        ) : null}
        {series.map((s) =>
          s.points.length ? (
            <polyline
              key={s.label}
              points={s.points.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}
              fill="none"
              stroke={s.color}
              strokeWidth={s.width ?? 2}
              strokeDasharray={s.dash}
              strokeLinejoin="round"
            />
          ) : null,
        )}
      </svg>
      <figcaption className="mt-1 flex flex-wrap gap-x-5 gap-y-1 text-muted text-xs">
        {series
          .filter((s) => s.points.length)
          .map((s) => (
            <span key={s.label} className="inline-flex items-center gap-2">
              <svg width="22" height="6" aria-hidden>
                <line x1="0" x2="22" y1="3" y2="3" stroke={s.color} strokeWidth={2} strokeDasharray={s.dash} />
              </svg>
              {s.label}
            </span>
          ))}
        {threshold !== undefined ? (
          <span className="inline-flex items-center gap-2">
            <svg width="22" height="6" aria-hidden>
              <line x1="0" x2="22" y1="3" y2="3" stroke="var(--color-amber)" strokeDasharray="2 4" strokeWidth={2} />
            </svg>
            Planning window ({threshold} cycles)
          </span>
        ) : null}
      </figcaption>
    </figure>
  );
}

export function Sparkline({ values, label, unit }: { values: number[]; label: string; unit?: string }) {
  const w = 220;
  const h = 44;
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo || 1;
  const pts = values
    .map(
      (v, i) =>
        `${((i / Math.max(values.length - 1, 1)) * w).toFixed(1)},${(h - 3 - ((v - lo) / span) * (h - 6)).toFixed(1)}`,
    )
    .join(" ");
  const last = values[values.length - 1];
  return (
    <figure className="m-0">
      <figcaption className="flex items-baseline justify-between gap-2 text-xs">
        <span className="text-muted">{label}</span>
        <span className="num">
          {last === undefined ? "–" : last.toFixed(Math.abs(last) >= 100 ? 1 : 3)}
          {unit ? ` ${unit}` : ""}
        </span>
      </figcaption>
      <svg viewBox={`0 0 ${w} ${h}`} className="mt-1 block w-full" role="img" aria-label={`${label} trend`}>
        <polyline points={pts} fill="none" stroke="var(--color-text)" strokeOpacity={0.8} strokeWidth={1.4} />
      </svg>
    </figure>
  );
}

function niceTicks(lo: number, hi: number, n: number): number[] {
  const raw = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(raw || 1));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v * 100) / 100);
  return out;
}

function describe(series: Series[]): string {
  return series
    .filter((s) => s.points.length)
    .map((s) => {
      const last = s.points[s.points.length - 1];
      return `${s.label}: ${last ? `${Math.round(last.y)} at cycle ${last.x}` : "no data"}`;
    })
    .join("; ");
}
